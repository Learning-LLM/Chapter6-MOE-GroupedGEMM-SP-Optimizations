"""Top-k MoE router (the "gate").

The router is a single small linear layer ``logits = x @ W_routerᵀ`` followed by
a top-k selection. It decides, per token, which experts run and with what
combine weight. It is **replicated** across the tensor-parallel group (every TP
rank holds the full gate and, without sequence parallelism, sees identical
tokens, so it produces identical routing) — only the experts themselves are
sharded.

The router also owns the load-balancing machinery: the auxiliary loss and the
optional z-loss. Their gradients are injected during the main backward via
:class:`MoEAuxLossAutoScaler`, so the router learns to spread tokens evenly
without the aux loss ever being added to the scalar training loss.

Trimmed from ``megatron/core/transformer/moe/router.py``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TransformerConfig
from ..nvtx import nvtx_range
from .moe_utils import (
    MoEAuxLossAutoScaler,
    compiled_route,
    compute_aux_loss_scores,
    save_aux_loss_for_logging,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
    z_loss_func,
)


class TopKRouter(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.num_experts = config.num_moe_experts
        self.topk = config.moe_router_topk
        self.score_function = config.moe_router_score_function
        self.use_pre_softmax = config.moe_router_pre_softmax
        self.aux_loss_coeff = config.moe_aux_loss_coeff
        self.z_loss_coeff = config.moe_z_loss_coeff

        # Gate weight kept in fp32 for stable routing; replicated on every rank.
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.d_model))
        nn.init.normal_(self.weight, mean=0.0, std=config.init_std)

    def gating(self, x: torch.Tensor) -> torch.Tensor:
        """Router logits, computed in fp32 regardless of the activation dtype."""
        return F.linear(x.float(), self.weight.float())

    def _apply_z_loss(self, logits: torch.Tensor) -> torch.Tensor:
        if self.z_loss_coeff is not None and self.z_loss_coeff > 0 and self.training:
            z_loss = z_loss_func(logits, self.z_loss_coeff)
            logits = MoEAuxLossAutoScaler.apply(logits, z_loss)
        return logits

    def _apply_aux_loss(
        self, probs: torch.Tensor, logits: torch.Tensor, routing_map: torch.Tensor
    ) -> torch.Tensor:
        """Attach the load-balancing loss's gradient to ``probs``.

        ``probs`` is returned to the MoE layer and used to combine the expert
        outputs, so it is on the path to the model output. Routing the aux-loss
        gradient through it (via the autoscaler) means the aux loss trains the
        gate during the ordinary backward pass.
        """
        if not (self.training and self.aux_loss_coeff > 0):
            return probs

        scores, aux_routing_map = compute_aux_loss_scores(
            logits, self.topk, self.score_function
        )
        tokens_per_expert = aux_routing_map.sum(dim=0)
        num_tokens = logits.shape[0]
        aux_loss = switch_load_balancing_loss_func(
            probs=scores,
            tokens_per_expert=tokens_per_expert,
            total_num_tokens=num_tokens,
            topk=self.topk,
            num_experts=self.num_experts,
            moe_aux_loss_coeff=self.aux_loss_coeff,
        )
        save_aux_loss_for_logging(aux_loss / self.aux_loss_coeff)
        probs = MoEAuxLossAutoScaler.apply(probs, aux_loss)
        return probs

    def _forward_compiled(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Same routing as the eager path, traced into one fused graph."""
        aux_coeff = self.aux_loss_coeff if self.training else 0.0
        z_coeff = (self.z_loss_coeff or 0.0) if self.training else 0.0
        with nvtx_range("route-compiled"):
            probs, routing_map, side_loss, aux_loss_unscaled = compiled_route(
                x,
                self.weight,
                self.topk,
                self.score_function,
                self.use_pre_softmax,
                aux_coeff,
                z_coeff,
            )
        if aux_loss_unscaled is not None:
            save_aux_loss_for_logging(aux_loss_unscaled)
        if side_loss is not None:
            probs = MoEAuxLossAutoScaler.apply(probs, side_loss)
        return probs, routing_map

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route a ``(num_tokens, d_model)`` batch of tokens.

        Returns ``(probs, routing_map)`` both shaped ``(num_tokens, num_experts)``:
        the sparse combine weights and the boolean expert-selection mask.
        """
        if self.config.moe_compile_routing:
            return self._forward_compiled(x)
        with nvtx_range("gating"):
            logits = self.gating(x)
        with nvtx_range("z-loss"):
            logits = self._apply_z_loss(logits)
        with nvtx_range("topk"):
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.use_pre_softmax,
                score_function=self.score_function,
            )
        with nvtx_range("aux-loss"):
            probs = self._apply_aux_loss(probs, logits, routing_map)
        return probs, routing_map
