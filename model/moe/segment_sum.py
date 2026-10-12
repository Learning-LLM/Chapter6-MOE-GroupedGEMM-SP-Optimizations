"""The sorted-segment sum behind :class:`~model.moe.experts._SegmentBroadcast`.

The backward of a per-expert bias broadcast is: given a ``(rows, N)`` gradient
whose rows are already grouped by expert, produce one summed row per expert.
Three interchangeable backends live here, selected by
``TransformerConfig.moe_segment_sum_backend``.

``torch``
    ``torch.segment_reduce`` (with ``index_add_`` as a fallback). Correct, and
    the only option without CUDA — but it parallelises over *output* elements,
    of which there are only ``num_experts * N``. At 8 experts and 512 columns
    that is 4096 work items on a GPU with room for ~270k, so it streams the
    input at a flat ~35 GB/s no matter how large it gets.

``triton_split``
    A Triton kernel that parallelises over *rows*. Each expert's rows are cut
    into ``SPLITS`` chunks and each (expert, chunk, column block) is summed by
    an independent program into a small ``(E, SPLITS, N)`` buffer, which a
    second pass reduces. No atomics, fixed reduction order, so the result is
    bitwise reproducible. ~37x faster than ``torch`` at 65536 rows.

``triton_atomic``
    The same row-parallel idea, but each program commits its tile sum with
    ``tl.atomic_add`` straight into the output instead of going through a
    partial buffer. Marginally faster (~40x) and marginally simpler, at the
    cost of reproducibility: float addition is not associative and atomics do
    not commit in a fixed order.

Both Triton paths read the bf16 gradient once and accumulate in fp32 registers,
which also deletes the ``.float()`` cast the torch path needs — a 67 MB
materialised copy at 32768x512.

See ``optimization2-TritonKernelSegmentBroadcast.md`` for the derivation, the
tuning data, and what each Triton primitive is doing.
"""

from __future__ import annotations

import torch

try:  # Triton ships with CUDA builds of torch, but is not guaranteed present.
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised only on CPU-only installs
    _HAS_TRITON = False

_segment_reduce = getattr(torch, "segment_reduce", None) or getattr(
    torch, "_segment_reduce", None
)

BACKENDS = ("torch", "triton_split", "triton_atomic")

# Winners of the sweep in tools/bench_segment_sum.py on an H100 at
# (65536 rows, 8 experts, 512 columns). The surface is flat near the optimum —
# most configs land within 15% — but large tiles with too few warps fall off a
# cliff when the tile stops fitting in the register file, so these are pinned
# rather than guessed.
_BLOCK_M = 128
_BLOCK_N = 128
_NUM_WARPS = 4
_SPLITS = 32


if _HAS_TRITON:

    @triton.jit
    def _segment_sum_atomic_kernel(
        grad_ptr,        # (M, N) — any float dtype, row-major
        row_expert_ptr,  # (M,) integer, non-decreasing
        out_ptr,         # (E, N) fp32, pre-zeroed
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Sum each row into its expert's slot, parallelising over rows."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < M
        col_mask = cols < N

        # other=0.0 zeroes out-of-range rows, so they contribute nothing.
        tile = tl.load(
            grad_ptr + rows[:, None] * N + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        eid = tl.load(row_expert_ptr + rows, mask=row_mask, other=0)

        # Rows are sorted by expert, so the experts in this block form a
        # contiguous range — usually a single one, making the loop run once.
        # Out-of-range rows are pushed past both ends so they cannot widen it.
        e_lo = tl.min(tl.where(row_mask, eid, 0x7FFFFFFF), axis=0)
        e_hi = tl.max(tl.where(row_mask, eid, -1), axis=0)

        for e in range(e_lo, e_hi + 1):
            keep = row_mask & (eid == e)
            part = tl.sum(tl.where(keep[:, None], tile, 0.0), axis=0)
            tl.atomic_add(out_ptr + e * N + cols, part, mask=col_mask)

    @triton.jit
    def _segment_sum_split_kernel(
        grad_ptr,      # (M, N)
        offs_ptr,      # (E,) cumulative row *ends*
        partial_ptr,   # (E, SPLITS, N) fp32
        N,
        SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """The same sum over disjoint slices, so no atomics are needed."""
        e = tl.program_id(0)
        s = tl.program_id(1)
        pid_n = tl.program_id(2)

        # offs holds cumulative ends, so expert e owns [offs[e-1], offs[e]).
        start = tl.load(offs_ptr + e - 1, mask=e > 0, other=0).to(tl.int32)
        end = tl.load(offs_ptr + e).to(tl.int32)

        # Ceiling-divide so the chunks cover the segment. An expert with no
        # rows gives lo >= hi, the loop never runs, and acc stays zero — which
        # is how empty segments come out as exact zeros.
        chunk = (end - start + SPLITS - 1) // SPLITS
        lo = start + s * chunk
        hi = tl.minimum(lo + chunk, end)

        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        for r0 in range(lo, hi, BLOCK_M):
            rows = r0 + tl.arange(0, BLOCK_M)
            row_mask = rows < hi
            tile = tl.load(
                grad_ptr + rows[:, None] * N + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(tile, axis=0)

        tl.store(partial_ptr + (e * SPLITS + s) * N + cols, acc, mask=col_mask)


def _block_n(cols: int, requested: int) -> int:
    """A power-of-two column tile that does not overshoot a narrow tensor."""
    return min(requested, triton.next_power_of_2(cols))


def segment_sum_triton_atomic(
    grad, row_expert, offs, num_experts, block_m=_BLOCK_M, block_n=_BLOCK_N,
    num_warps=_NUM_WARPS, **_,
):
    M, N = grad.shape
    out = torch.zeros(num_experts, N, device=grad.device, dtype=torch.float32)
    bn = _block_n(N, block_n)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, bn))
    _segment_sum_atomic_kernel[grid](
        grad, row_expert, out, M, N,
        BLOCK_M=block_m, BLOCK_N=bn, num_warps=num_warps,
    )
    return out


def segment_sum_triton_split(
    grad, row_expert, offs, num_experts, block_m=_BLOCK_M, block_n=_BLOCK_N,
    num_warps=_NUM_WARPS, splits=_SPLITS, **_,
):
    M, N = grad.shape
    partial = torch.empty(
        num_experts, splits, N, device=grad.device, dtype=torch.float32
    )
    bn = _block_n(N, block_n)
    grid = (num_experts, splits, triton.cdiv(N, bn))
    _segment_sum_split_kernel[grid](
        grad, offs, partial, N,
        SPLITS=splits, BLOCK_M=block_m, BLOCK_N=bn, num_warps=num_warps,
    )
    return partial.sum(dim=1)


def segment_sum_torch(grad, row_expert, offs, num_experts, **_):
    """``segment_reduce`` over an fp32 copy, with an ``index_add_`` fallback.

    Accumulating in fp32 is not optional: summing thousands of bf16 values in
    bf16 left the bias gradient ~19% away from an fp64 reference.
    """
    g = grad.contiguous().float()
    if _segment_reduce is not None:
        # segment_reduce wants num_experts+1 boundaries starting at zero, while
        # offs holds cumulative ends. initial=0 is what makes an expert that
        # received no tokens yield a zero gradient rather than an empty
        # reduction. unsafe=True skips a bounds check that would otherwise copy
        # the offsets to the host once per call.
        bounds = torch.cat([offs.new_zeros(1), offs]).to(torch.int64)
        return _segment_reduce(
            g, "sum", offsets=bounds, axis=0, initial=0, unsafe=True
        )
    out = g.new_zeros(num_experts, g.shape[-1])
    out.index_add_(0, row_expert, g)
    return out


_IMPLS = {
    "torch": segment_sum_torch,
    "triton_split": segment_sum_triton_split,
    "triton_atomic": segment_sum_triton_atomic,
}


def segment_sum(grad, row_expert, offs, num_experts, backend="torch"):
    """Sum ``grad``'s rows into per-expert slots; returns ``(num_experts, N)`` fp32.

    ``row_expert`` must be non-decreasing and ``offs`` its cumulative row ends;
    both invariants come free from the dispatcher's expert-ordered permutation.
    Falls back to the torch backend wherever Triton cannot run, so a config
    asking for a Triton backend still trains on CPU.
    """
    if backend != "torch" and (not _HAS_TRITON or not grad.is_cuda):
        backend = "torch"
    if backend not in _IMPLS:
        raise ValueError(f"unknown segment-sum backend {backend!r}; pick one of {BACKENDS}")
    if backend != "torch":
        grad = grad.contiguous()
    return _IMPLS[backend](grad, row_expert, offs, num_experts)
