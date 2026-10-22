"""The MoE layer: a drop-in replacement for the dense MLP.

It wires together the three pieces of a mixture of experts:

    hidden ─► router ─► dispatch ─► experts ─► combine ─► output
              (gate)    (permute)   (MLPs)    (unpermute)

The contract matches :class:`~model.mlp.MLP` exactly — it takes ``(batch, seq,
d_model)`` and returns the same shape — so a transformer block can swap one for
the other without any other change. The only extra behavior is the router's
load-balancing loss, whose gradient is injected during the normal backward (see
:class:`~model.moe.moe_utils.MoEAuxLossAutoScaler`).

**Sequence parallelism.** Between transformer blocks the activation is sharded
along the sequence dimension across the tensor-parallel group, so this layer
receives a ``(batch, seq/tp, d_model)`` *shard*. The experts, though, each end
in a row-parallel all-reduce sized by the number of tokens they received — so
every rank must route the *same* tokens or the collectives mismatch and NCCL
deadlocks. We solve this exactly like Megatron's **all-gather dispatcher**:
all-gather the sequence shards so every rank holds the whole token set (identical
routing, matching per-expert counts), run the experts, then scatter the output
back to a sequence shard. See :meth:`forward`.

This mirrors ``MoELayer`` in ``megatron/core/transformer/moe/moe_layer.py`` with
all expert-parallel / inference / fp8 paths removed.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from .. import parallel_state as mpu
from ..config import TransformerConfig
from ..mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from ..nvtx import nvtx_range
from .experts import build_experts
from .moe_utils import compiled_pack_routing, compiled_unpack_routing
from .router import TopKRouter
from .token_dispatcher import MoETokenDispatcher


class MoELayer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.router = TopKRouter(config)
        self.token_dispatcher = MoETokenDispatcher(
            num_experts=config.num_moe_experts,
            topk=config.moe_router_topk,
            compiled=config.moe_compile_routing,
        )
        # Sequential per-expert MLPs, or one grouped GEMM over the whole bank.
        self.experts = build_experts(config)

    def _sync_routing_across_tp(
        self, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Force the routing decision to be identical across the TP group.

        Every TP rank sees the same tokens and (thanks to the replicated-param
        broadcast at startup) the same router, so in exact arithmetic they route
        identically. On real hardware, though, bf16 matmuls / attention kernels
        can differ in the last bit across GPUs, and a single near-tie in the
        top-k is enough to send one token to a different expert on one rank. That
        makes the per-expert token counts disagree, and since each expert ends in
        a row-parallel all-reduce sized by its token count, the TP ranks then post
        mismatched collectives and NCCL deadlocks.

        Broadcasting the routing decision from the group's first rank removes that
        failure mode entirely. ``routing_map`` (a discrete mask) is copied as-is;
        ``probs`` is overwritten with the source rank's values via a
        straight-through estimator so every rank's router still receives the
        combine-weight gradient and stays in sync.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return probs, routing_map
        if not mpu.model_parallel_is_initialized():
            return probs, routing_map
        if mpu.get_tensor_model_parallel_world_size() <= 1:
            return probs, routing_map

        group = mpu.get_tensor_model_parallel_group()
        src = dist.get_rank() - mpu.get_tensor_model_parallel_rank()

        if self.config.moe_compile_routing:
            # Mask and probs travel in one buffer: one broadcast, and the
            # pack/unpack each fuse into a single kernel.
            packed = compiled_pack_routing(probs, routing_map)
            dist.broadcast(packed, src=src, group=group)
            return compiled_unpack_routing(probs, packed)

        map_int = routing_map.int().contiguous()
        dist.broadcast(map_int, src=src, group=group)
        routing_map = map_int.bool()

        probs_src = probs.detach().contiguous()
        dist.broadcast(probs_src, src=src, group=group)
        # Straight-through: value comes from the source rank, gradient flows to
        # this rank's own router.
        probs = probs + (probs_src - probs).detach()
        return probs, routing_map

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        sequence_parallel = self.config.sequence_parallel_enabled

        # --- All-gather dispatcher (sequence parallelism) -------------------- #
        # Under SP the input is a sequence *shard*; gather the shards across the
        # TP group so every rank sees the whole token set. This makes routing
        # identical on every rank (so each expert's row-parallel all-reduce is the
        # same size everywhere) and reduces to the plain, non-SP MoE computation.
        #
        # ``tensor_parallel_output_grad=False``: the experts' ``fc1`` runs with
        # ``sequence_parallel=False``, so its ``copy_to_tensor_model_parallel``
        # already all-reduces the input gradient across the TP group. The gather
        # therefore receives the *full* (already-summed) gradient and only needs
        # to take this rank's shard (a plain split), not reduce-scatter it.
        if sequence_parallel:
            with nvtx_range("sp-all-gather"):
                hidden_states = gather_from_sequence_parallel_region(
                    hidden_states, tensor_parallel_output_grad=False
                )

        batch, seq_len, d_model = hidden_states.shape
        # The router and dispatcher work on a flat list of tokens.
        tokens = hidden_states.reshape(-1, d_model)

        with nvtx_range("router"):
            probs, routing_map = self.router(tokens)
        with nvtx_range("routing-sync"):
            probs, routing_map = self._sync_routing_across_tp(probs, routing_map)
        with nvtx_range("dispatch"):
            dispatched_tokens, tokens_per_expert = self.token_dispatcher.dispatch(
                tokens, probs, routing_map
            )
        with nvtx_range("experts"):
            expert_output = self.experts(dispatched_tokens, tokens_per_expert)
        with nvtx_range("combine"):
            output = self.token_dispatcher.combine(expert_output)

        output = output.reshape(batch, seq_len, d_model)

        # Scatter the (now replicated) full-sequence output back to a shard, so
        # the region between blocks stays sequence-parallel. This is a plain split
        # (backward all-gathers): the experts already all-reduced their outputs, so
        # the tensor is identical across the TP group here — we do not want to
        # reduce again.
        if sequence_parallel:
            with nvtx_range("sp-scatter"):
                output = scatter_to_sequence_parallel_region(output)

        return output
