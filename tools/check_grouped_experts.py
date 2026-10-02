"""Check that GroupedExperts matches the sequential Experts loop, and time both.

``--moe-grouped-gemm`` swaps a Python loop over ``num_experts`` MLPs for two
calls to ``grouped_mm``. That is only a *performance* change if the two compute
the same function, so this script builds both from the same seed (their weights
are then bit-identical, just stacked differently) and compares them.

The comparison is against an **fp32 sequential reference**, not against each
other, because both fast paths run in bfloat16 and "grouped != sequential" in
the last bit is expected and harmless. What we actually want to know is that
grouped-bf16 is no further from the fp32 truth than sequential-bf16 is.

Single process (no tensor parallelism)::

    python -m tools.check_grouped_experts

With tensor parallelism, which also exercises the collective restructuring
(one all-reduce for the bank instead of one per expert)::

    torchrun --standalone --nproc-per-node 2 -m tools.check_grouped_experts \
        --tensor-model-parallel-size 2
"""

from __future__ import annotations

import argparse
import time

import torch

from model import parallel_state as mpu
from model.config import TransformerConfig
from model.moe.experts import Experts, GroupedExperts
from model.random import model_parallel_manual_seed
from train.distributed import get_rank, is_distributed, setup

SEED = 1234


def _build(cls, config: TransformerConfig, device: torch.device):
    """Construct an expert bank with a fixed seed so weights are reproducible."""
    model_parallel_manual_seed(SEED)
    return cls(config).to(device)


def _random_counts(num_experts: int, total: int, device: torch.device) -> torch.Tensor:
    """Token counts summing to ``total``, deliberately including hard cases.

    Expert 0 gets zero tokens and expert 1 gets three: both are the degenerate
    groups that grouped-GEMM kernels have historically mishandled, and both show
    up for real in a trace of an unbalanced router.
    """
    g = torch.Generator().manual_seed(7)
    counts = torch.zeros(num_experts, dtype=torch.long)
    counts[0] = 0
    counts[1] = 3
    remaining = total - int(counts.sum())
    weights = torch.rand(num_experts - 2, generator=g)
    share = (weights / weights.sum() * remaining).long()
    share[-1] += remaining - int(share.sum())
    counts[2:] = share
    assert int(counts.sum()) == total, (counts, total)
    return counts.to(device)


def _seq_forward(mod: Experts, x: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return mod(x, counts)


def _max_rel_err(a: torch.Tensor, ref: torch.Tensor) -> float:
    """Max elementwise error relative to the scale of the reference tensor."""
    denom = ref.abs().max().clamp_min(1e-12)
    return ((a.float() - ref.float()).abs().max() / denom).item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--num-moe-experts", type=int, default=8)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--num-tokens", type=int, default=4096, help="rows of permuted tokens")
    p.add_argument("--iters", type=int, default=20, help="timed fwd+bwd iterations")
    args = p.parse_args()

    if is_distributed():
        device = setup(tensor_model_parallel_size=args.tensor_model_parallel_size)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = get_rank()

    def log(*a):
        if rank == 0:
            print(*a, flush=True)

    config = TransformerConfig(
        vocab_size=1024,
        d_model=args.d_model,
        num_heads=8,
        num_layers=1,
        d_ff=args.d_ff,
        dropout=0.0,
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        num_moe_experts=args.num_moe_experts,
        moe_router_topk=2,
    )

    tp = mpu.get_tensor_model_parallel_world_size()
    log(f"device={device} tp={tp} experts={config.num_moe_experts} "
        f"d_model={config.d_model} ffn={config.moe_ffn_hidden_size} "
        f"rows={args.num_tokens}")
    if device.type == "cuda":
        log(f"gpu={torch.cuda.get_device_name(device)} "
            f"sm={torch.cuda.get_device_capability(device)} torch={torch.__version__}")

    seq = _build(Experts, config, device)
    grp = _build(GroupedExperts, config, device)

    # Same seed => the stacked weights must be exactly the per-expert weights.
    for i in range(config.num_moe_experts):
        assert torch.equal(grp.fc1_weight[i], seq.local_experts[i].fc1.weight)
        assert torch.equal(grp.fc1_bias[i], seq.local_experts[i].fc1.bias)
        assert torch.equal(grp.fc2_weight[i], seq.local_experts[i].fc2.weight)
        assert torch.equal(grp.fc2_bias[i], seq.local_experts[i].fc2.bias)
    log("[ok] stacked weights are bit-identical to the per-expert weights")

    counts = _random_counts(config.num_moe_experts, args.num_tokens, device)
    log(f"tokens per expert: {counts.tolist()}")

    torch.manual_seed(0)
    x0 = torch.randn(args.num_tokens, config.d_model, device=device) * 0.1
    grad_out = torch.randn_like(x0)

    def run(mod, autocast: bool):
        x = x0.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = mod(x, counts)
        out.float().backward(grad_out)
        return out.detach().float(), x.grad.detach().float()

    # fp32 sequential = ground truth.
    ref_out, ref_dx = run(seq, autocast=False)
    ref_dw = [e.fc1.weight.grad.detach().float().clone() for e in seq.local_experts]

    seq_out, seq_dx = run(seq, autocast=True)
    seq_dw = [e.fc1.weight.grad.detach().float().clone() for e in seq.local_experts]

    grp_out, grp_dx = run(grp, autocast=True)
    grp_dw = [grp.fc1_weight.grad[i].detach().float().clone()
              for i in range(config.num_moe_experts)]

    log("\n=== error vs the fp32 sequential reference (bf16 autocast) ===")
    log(f"{'quantity':<22}{'sequential':>14}{'grouped':>14}")
    rows = [
        ("output", _max_rel_err(seq_out, ref_out), _max_rel_err(grp_out, ref_out)),
        ("d(input)", _max_rel_err(seq_dx, ref_dx), _max_rel_err(grp_dx, ref_dx)),
        ("d(fc1_weight)",
         max(_max_rel_err(a, b) for a, b in zip(seq_dw, ref_dw)),
         max(_max_rel_err(a, b) for a, b in zip(grp_dw, ref_dw))),
    ]
    ok = True
    for name, s, g in rows:
        # Grouped is allowed to be a little worse than sequential, but not
        # qualitatively worse: 4x the sequential error, floored for tiny values.
        budget = max(4 * s, 5e-3)
        flag = "ok" if g <= budget else "FAIL"
        ok &= g <= budget
        log(f"{name:<22}{s:>14.2e}{g:>14.2e}   [{flag}]")

    # The zero-token expert must receive exactly zero weight gradient.
    zero_grad = grp.fc1_weight.grad[0].abs().max().item()
    log(f"\nzero-token expert 0 weight-grad max = {zero_grad:.3e} "
        f"[{'ok' if zero_grad == 0.0 else 'FAIL'}]")
    ok &= zero_grad == 0.0

    if device.type == "cuda":
        log("\n=== timing: forward + backward, per call ===")

        def bench(mod):
            for _ in range(5):
                run(mod, autocast=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                run(mod, autocast=True)
            cpu = (time.perf_counter() - t0) / args.iters
            torch.cuda.synchronize()
            return cpu * 1e3

        seq_ms = bench(seq)
        grp_ms = bench(grp)
        log(f"  sequential loop : {seq_ms:7.2f} ms")
        log(f"  grouped GEMM    : {grp_ms:7.2f} ms   ({seq_ms/grp_ms:.2f}x faster)")

    log(f"\n{'PASS' if ok else 'FAIL'}")
    if is_distributed():
        torch.distributed.destroy_process_group()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
