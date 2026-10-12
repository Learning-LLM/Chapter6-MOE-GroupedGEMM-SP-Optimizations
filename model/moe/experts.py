"""The experts: a bank of MLPs, run either one at a time or as a grouped GEMM.

Two interchangeable implementations live here. They compute the *same* function —
each expert is a feed-forward network tensor-parallel-sharded exactly like the
dense :class:`~model.mlp.MLP` (column-parallel ``fc1`` → activation →
row-parallel ``fc2``) — but they differ in how many kernels it takes:

:class:`Experts`
    The ``SequentialMLP`` strategy from
    ``megatron/core/transformer/moe/experts.py``: hold ``num_experts`` separate
    :class:`ExpertMLP` modules and loop over them in Python. Simple and exact,
    but the cost per expert is *per-invocation overhead*, not work — an expert
    with 3 tokens costs as much CPU as one with 1200.

:class:`GroupedExperts`
    The grouped-GEMM strategy (Megatron's ``TEGroupedMLP``): hold the expert
    weights **stacked** into 3-D parameters and run all experts in two calls to
    :func:`torch.nn.functional.grouped_mm`, a batched GEMM that shares weight
    shapes across experts but allows a different (jagged) row count per expert.

Because we do **not** use expert parallelism in this chapter, every rank holds
all experts; the token dispatcher hands over the already-permuted tokens along
with the per-expert row counts, which are the group boundaries.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import parallel_state as mpu
from ..config import TransformerConfig
from ..mappings import (
    copy_to_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
)
from ..nvtx import nvtx_range
from ..tp_layers import ColumnParallelLinear, RowParallelLinear

# ``F.grouped_mm`` is the public spelling (torch >= 2.14); ``torch._grouped_mm``
# is the underlying op and exists a little further back. Either is fine.
_grouped_mm = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)

# grouped_mm needs 16-byte-aligned strides on the last two dims of both
# operands, which for a 2-byte dtype means the matrix dims must be multiples
# of 8. See ``check_valid_strides`` in torch's grouped-mm meta function.
_GROUPED_MM_ALIGNMENT = 8

# ``torch.segment_reduce`` is the public spelling; the underscored op exists
# further back. Either gives us a sorted-segment sum in one pass.
_segment_reduce = getattr(torch, "segment_reduce", None) or getattr(
    torch, "_segment_reduce", None
)


class _SegmentBroadcast(torch.autograd.Function):
    """``bias[row_expert]`` where ``row_expert`` is known to be non-decreasing.

    The dispatcher hands over tokens already sorted by expert, so each expert
    owns one contiguous run of rows and ``offs`` holds the run boundaries.
    Autograd cannot know that. From a plain gather it infers a general
    accumulating scatter and picks ``indexing_backward_kernel``, which sorts the
    indices before reducing. With ``num_rows / num_experts`` duplicates landing
    on every slot that is brutally slow: in a batch-128 profile it ran 8 times a
    step for 114 ms, more than half the step's GPU time and more than grouped
    GEMM had saved in the first place.

    Knowing the index is sorted turns the backward into a segment sum — one
    linear pass, no sort, no atomic contention — which measured 7.7x faster at
    65536 rows and widens further with batch size.

    Accumulating in fp32 fixes a second, quieter problem. Summing thousands of
    bf16 values in bf16 left the bias gradient ~19% away from a float64
    reference; in fp32 it lands within 0.3%.
    """

    @staticmethod
    def forward(ctx, bias, row_expert, offs):
        ctx.save_for_backward(row_expert, offs)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, row_expert)

    @staticmethod
    def backward(ctx, grad_out):
        row_expert, offs = ctx.saved_tensors
        grad = grad_out.contiguous().float()
        if _segment_reduce is not None:
            # segment_reduce wants num_experts+1 boundaries starting at zero,
            # while offs holds cumulative *ends*. initial=0 is what makes an
            # expert that received no tokens yield a zero gradient rather than
            # an empty reduction. unsafe=True skips the bounds check, which
            # would otherwise copy the offsets to the host once per call.
            bounds = torch.cat([offs.new_zeros(1), offs]).to(torch.int64)
            summed = _segment_reduce(
                grad, "sum", offsets=bounds, axis=0, initial=0, unsafe=True
            )
        else:
            # Same reduction by atomics: slower, but keeps the fp32 accumulation
            # and works wherever segment_reduce does not.
            summed = grad.new_zeros(ctx.num_experts, grad.shape[-1])
            summed.index_add_(0, row_expert, grad)
        return summed.to(grad_out.dtype), None, None


class ExpertMLP(nn.Module):
    """A single expert: a 2-layer MLP sharded across the tensor-parallel group."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        ffn = config.moe_ffn_hidden_size
        # sequence_parallel=False: experts always operate on a plain (tokens,
        # hidden) block, so fc2 reduces partial sums across TP with a plain
        # all-reduce (sequence parallelism is handled outside the experts).
        self.fc1 = ColumnParallelLinear(config.d_model, ffn, bias=True, sequence_parallel=False)
        self.fc2 = RowParallelLinear(
            ffn, config.d_model, bias=True, input_is_parallel=True, sequence_parallel=False
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Experts(nn.Module):
    """A bank of ``num_experts`` :class:`ExpertMLP`s executed sequentially."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.local_experts = nn.ModuleList(
            [ExpertMLP(config) for _ in range(self.num_experts)]
        )

    def forward(
        self, permuted_tokens: torch.Tensor, tokens_per_expert: torch.Tensor
    ) -> torch.Tensor:
        """Run each expert on its slice of the permuted tokens.
        e.g tokens_per_expert = [2, 3] (2 tokens for expert 0, 3 tokens for expert 1)
        permuted_tokens = [5,hidden_size] dimension tensor

        expert 0 will process first 2 tokens 
        expert 1 will process next 3 tokens 

        NOTE : The tokens are already permuted by the token dispatcher before they arrive here. 

        return [expert 0 output, expert 1 output]
        

        Args:
            permuted_tokens: ``(num_routed_tokens, hidden)``, grouped by expert.
            tokens_per_expert: ``(num_experts,)`` rows owned by each expert, in
                order — i.e. the split sizes of ``permuted_tokens``.
        """
        # .tolist() is a device->host copy, so it blocks until the router's
        # kernels retire: on a timeline this range absorbs the routing work.
        with nvtx_range("tokens-per-expert sync"):
            counts = tokens_per_expert.tolist()
        outputs = []
        offset = 0
        for i, (expert, count) in enumerate(zip(self.local_experts, counts)):
            # The token count is in the label so expert imbalance (the thing the
            # aux loss fights) is visible straight off the timeline.
            with nvtx_range(f"expert {i} ({count} tokens)"):
                chunk = permuted_tokens[offset : offset + count]
                outputs.append(expert(chunk))
            offset += count
        with nvtx_range("concat expert outputs"):
            return torch.cat(outputs, dim=0)


class GroupedExperts(nn.Module):
    """All experts as stacked 3-D weights driven by two grouped GEMMs.

    The parameters are the same numbers as :class:`Experts` holds, only stacked
    along a leading expert dimension (and therefore *four* tensors instead of
    ``4 * num_experts``)::

        fc1_weight  (E, ffn_per_partition, d_model)     column-parallel shard
        fc1_bias    (E, ffn_per_partition)              column-parallel shard
        fc2_weight  (E, d_model, ffn_per_partition)     row-parallel shard
        fc2_bias    (E, d_model)                        replicated across TP

    :func:`torch.nn.functional.grouped_mm` takes a 2-D ``(rows, K)`` activation,
    a 3-D ``(E, K, N)`` weight, and a 1-D int32 ``offs`` of *cumulative* row
    counts that says where each expert's rows end. Since the dispatcher already
    hands us tokens sorted by expert, those cumulative counts are exactly the
    group boundaries and no data movement is needed.

    Three things this buys over the Python loop, all visible on an Nsight
    timeline:

    * **~9 kernels per expert become ~3 for the whole bank.** The per-expert
      Python/dispatch overhead — which dominated the old timeline regardless of
      token count — disappears.
    * **One TP all-reduce instead of ``num_experts``.** Each ``ExpertMLP.fc2``
      was row-parallel and ended in its own all-reduce; here the whole bank
      reduces once. Likewise the backward all-reduce of ``fc1``'s input.
    * **No device->host sync.** ``offs`` is computed and consumed on the device,
      so the ``tokens_per_expert.tolist()`` stall in :class:`Experts` is gone.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.d_model = config.d_model
        ffn = config.moe_ffn_hidden_size
        self.ffn_per_partition = ffn // mpu.get_tensor_model_parallel_world_size()
        self.act = nn.GELU()

        # Build the weights by instantiating the very layers :class:`Experts`
        # would have used and stacking their initialized tensors. This keeps the
        # (tp-rank-aware, RNG-tracked) init logic in exactly one place, and makes
        # the stacked weights bit-identical to the sequential path for a given
        # seed — which is what ``tools/check_grouped_experts.py`` leans on.
        fc1_w, fc1_b, fc2_w, fc2_b = [], [], [], []
        for _ in range(self.num_experts):
            expert = ExpertMLP(config)
            fc1_w.append(expert.fc1.weight.detach().clone())
            fc1_b.append(expert.fc1.bias.detach().clone())
            fc2_w.append(expert.fc2.weight.detach().clone())
            fc2_b.append(expert.fc2.bias.detach().clone())
        self.fc1_weight = nn.Parameter(torch.stack(fc1_w))
        self.fc1_bias = nn.Parameter(torch.stack(fc1_b))
        self.fc2_weight = nn.Parameter(torch.stack(fc2_w))
        self.fc2_bias = nn.Parameter(torch.stack(fc2_b))

        # Which of these are TP *shards* is obvious for Column/RowParallelLinear
        # from the module type, but not here — this one module holds both kinds.
        # Mark the shards (Megatron's convention) so consistency checks know they
        # are *expected* to differ across the TP group. fc2_bias stays unmarked:
        # like RowParallelLinear's bias it is replicated and must match.
        for shard in (self.fc1_weight, self.fc1_bias, self.fc2_weight):
            shard.tensor_model_parallel = True

        self._warned_fallback = False

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _grouped_mm_dtype(self, x: torch.Tensor) -> torch.dtype | None:
        """The dtype to run the grouped GEMM in, or ``None`` if unavailable.

        ``grouped_mm`` is CUDA-only, needs SM >= 80, and accepts only bfloat16
        (float16 additionally requires cuBLASLt grouped-GEMM support, so we do
        not use the fast path for it). It is also *not* registered with autocast,
        so unlike ``F.linear`` it will not cast for us — we resolve the dtype
        here and cast explicitly.
        """
        if _grouped_mm is None or not x.is_cuda:
            return None
        if torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
        else:
            dtype = x.dtype
        if dtype is not torch.bfloat16:
            return None
        if torch.cuda.get_device_capability(x.device)[0] < 8:
            return None
        # Alignment: mat_a is (rows, K) row-major and mat_b is a transposed
        # (E, N, K) -> (E, K, N) view, so the strides that must be 16-byte
        # aligned are K for fc1's input and N for the weights.
        for dim in (self.d_model, self.ffn_per_partition):
            if dim % _GROUPED_MM_ALIGNMENT != 0:
                return None
        return dtype

    def _row_expert_ids(self, offs: torch.Tensor, num_rows: int) -> torch.Tensor:
        """Which expert owns each row of ``permuted_tokens``, computed on device.

        ``grouped_mm`` does not support a ``bias`` argument (it raises "Bias
        tensor provided, but it is not supported yet"), and our biases are
        per-expert, so we add them by gathering one bias row per token. A
        ``searchsorted`` over the cumulative offsets does that without ever
        moving the counts to the host.

        The gather itself is cheap; its *backward* is not, unless autograd is
        told the index is sorted — see :class:`_SegmentBroadcast`.
        """
        rows = torch.arange(num_rows, device=offs.device, dtype=offs.dtype)
        # right=True: row i belongs to the first expert whose end offset exceeds
        # i, which is also correct for experts that received zero tokens.
        return torch.searchsorted(offs, rows, right=True)

    # ------------------------------------------------------------------ #
    def forward(
        self, permuted_tokens: torch.Tensor, tokens_per_expert: torch.Tensor
    ) -> torch.Tensor:
        """Run the whole expert bank on ``permuted_tokens``.

        Args:
            permuted_tokens: ``(num_routed_tokens, d_model)`` sorted by expert.
            tokens_per_expert: ``(num_experts,)`` rows owned by each expert.
        """
        with nvtx_range("group-offsets"):
            # Cumulative row counts = the group boundaries grouped_mm wants.
            # ``offs[-1] == num_routed_tokens``: the dispatcher emits exactly
            # ``num_tokens * topk`` rows and every one of them is routed, so the
            # input is *compact*. That matters — grouped_mm leaves rows beyond
            # ``offs[-1]`` unwritten (in the output *and* in the input gradient),
            # so a padded input would need those tail rows masked before use.
            offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
            row_expert = self._row_expert_ids(offs, permuted_tokens.shape[0])

        # Same as ColumnParallelLinear(sequence_parallel=False): identity in
        # forward, all-reduce of the input gradient across TP in backward.
        # Doing it once for the whole bank replaces num_experts collectives.
        x = copy_to_tensor_model_parallel_region(permuted_tokens)

        dtype = self._grouped_mm_dtype(x)
        if dtype is None:
            return self._forward_reference(x, tokens_per_expert, row_expert, offs)

        with nvtx_range("grouped fc1"):
            # Weights are stored (E, N, K) like nn.Linear; grouped_mm wants
            # (E, K, N), hence the transpose. The activation must be row-major
            # (.contiguous() is free when it already is), and the casts are
            # explicit because grouped_mm is not an autocast op.
            h = _grouped_mm(
                x.to(dtype).contiguous(),
                self.fc1_weight.to(dtype).transpose(-2, -1),
                offs=offs,
            )
            h = h + _SegmentBroadcast.apply(self.fc1_bias.to(dtype), row_expert, offs)
        with nvtx_range("activation"):
            h = self.act(h)
        with nvtx_range("grouped fc2"):
            out = _grouped_mm(
                h, self.fc2_weight.to(dtype).transpose(-2, -1), offs=offs
            )
        return self._finish(out, row_expert, offs, permuted_tokens)

    def _finish(
        self,
        out: torch.Tensor,
        row_expert: torch.Tensor,
        offs: torch.Tensor,
        like: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce fc2's partial sums across TP, then add the replicated bias."""
        with nvtx_range("expert all-reduce"):
            # One all-reduce for the entire expert bank, where the sequential
            # path posted one per expert.
            out = reduce_from_tensor_model_parallel_region(out.contiguous())
        # fc2's bias is replicated across the TP group, so — exactly as in
        # RowParallelLinear — it is added *after* the reduce. Adding it before
        # would scale it by the TP world size. Widen first so the add happens in
        # the same precision RowParallelLinear's `out + self.bias` would use.
        out = out.type_as(like)
        return out + _SegmentBroadcast.apply(
            self.fc2_bias.to(out.dtype), row_expert, offs
        )

    def _forward_reference(
        self,
        x: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        row_expert: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        """Loop-over-experts equivalent, for CPU / non-bf16 / pre-SM80 runs.

        Numerically the same function as the grouped path (up to accumulation
        order) using the same stacked parameters, so the model still trains
        anywhere — it just gives up the kernel-count win, and needs a
        device->host sync to slice the groups.
        """
        if not self._warned_fallback:
            self._warned_fallback = True
            print(
                "[moe] grouped_mm unavailable for this device/dtype "
                "(needs CUDA SM>=80 + bfloat16); falling back to a per-expert loop.",
                flush=True,
            )
        counts = tokens_per_expert.tolist()
        outputs = []
        offset = 0
        for i, count in enumerate(counts):
            chunk = x[offset : offset + count]
            h = self.act(F.linear(chunk, self.fc1_weight[i], self.fc1_bias[i]))
            outputs.append(F.linear(h, self.fc2_weight[i], None))
            offset += count
        out = torch.cat(outputs, dim=0)
        return self._finish(out, row_expert, offs, x)


def build_experts(config: TransformerConfig) -> nn.Module:
    """Pick the expert implementation named by ``config.moe_grouped_gemm``."""
    if config.moe_grouped_gemm:
        return GroupedExperts(config)
    return Experts(config)
