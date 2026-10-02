"""Sweep --batch-size and report measured peak memory + step time per rank.

Answers "how large a batch can I comfortably run?" empirically, using the real
model / parallel config but synthetic tokens (so it needs no dataset download).

    torchrun --standalone --nproc-per-node 4 -m tools.mem_probe \
        --tensor-model-parallel-size 2 --sequence-parallel \
        --num-moe-experts 8 --moe-router-topk 2 \
        --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
        --seq-len 256 --batch-sizes 8,16,32,64,128,256

For each batch size it runs a few real fwd/bwd/grad-sync/optimizer steps and
reports:

  allocated  peak of tensors actually live      -> what the model needs
  reserved   peak the caching allocator held    -> what the driver sees; this
                                                   is the number that OOMs
  headroom   fraction of the card still free at the peak

A batch size is "comfortable" when peak *reserved* leaves headroom for the
allocator to absorb fragmentation and for a bad-luck long sequence. Aim for
<=80-85% of the card, not 99%.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from model.config import TransformerConfig
from model.nvtx import set_nvtx_enabled
from model.random import model_parallel_manual_seed
from model.transformer import Transformer
from train.distributed import (
    cleanup,
    get_data_parallel_world_size,
    is_main_process,
    setup,
    sync_gradients,
)

GB = 1024 ** 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-sizes", default="8,16,32,64,128,256")
    p.add_argument("--steps-per-size", type=int, default=6)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=50257,
                   help="gpt2 tokenizer size; matches the real training run")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--pipeline-model-parallel-size", type=int, default=1)
    p.add_argument("--sequence-parallel", action="store_true")
    p.add_argument("--num-moe-experts", type=int, default=None)
    p.add_argument("--moe-router-topk", type=int, default=2)
    p.add_argument("--moe-ffn-hidden-size", type=int, default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def any_rank_failed(flag: bool, device: torch.device) -> bool:
    """OOM on one rank must stop every rank, or the next collective hangs."""
    if not (dist.is_available() and dist.is_initialized()):
        return flag
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


def main() -> None:
    args = parse_args()
    set_nvtx_enabled(False)  # profiling annotation off; this is a memory probe

    device = setup(
        tensor_model_parallel_size=args.tensor_model_parallel_size,
        pipeline_model_parallel_size=args.pipeline_model_parallel_size,
        sequence_parallel=args.sequence_parallel,
    )
    if device.type != "cuda":
        print("mem_probe needs CUDA", file=sys.stderr)
        return

    try:
        config = TransformerConfig(
            vocab_size=args.vocab_size,
            max_seq_len=args.seq_len,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            tensor_model_parallel_size=args.tensor_model_parallel_size,
            pipeline_model_parallel_size=args.pipeline_model_parallel_size,
            sequence_parallel=args.sequence_parallel,
            num_moe_experts=args.num_moe_experts,
            moe_router_topk=args.moe_router_topk,
            moe_ffn_hidden_size=args.moe_ffn_hidden_size,
        )
        model_parallel_manual_seed(args.seed)
        model = Transformer(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        total = torch.cuda.get_device_properties(device).total_memory
        amp = not args.no_amp

        if is_main_process():
            print(f"\ndevice        : {torch.cuda.get_device_name(device)} "
                  f"({total/GB:.1f} GB)")
            print(f"local params  : {sum(p.numel() for p in model.parameters()):,}")
            print(f"tp={args.tensor_model_parallel_size} "
                  f"sp={args.sequence_parallel} dp={get_data_parallel_world_size()} "
                  f"seq_len={args.seq_len} vocab={config.vocab_size} amp={amp}")
            print(f"\n{'batch':>7} {'tok/step':>9} {'alloc GB':>9} {'resvd GB':>9} "
                  f"{'% card':>7} {'ms/step':>9} {'tok/s':>10}  status")
            print("-" * 78)

        warmup = min(2, args.steps_per_size - 1)
        for bs in [int(x) for x in args.batch_sizes.split(",")]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            oom = False
            per_step = float("nan")
            logits = loss = ids = labels = None
            t_start = None
            try:
                ids = torch.randint(0, config.vocab_size, (bs, args.seq_len),
                                    device=device)
                labels = torch.randint(0, config.vocab_size, (bs, args.seq_len),
                                       device=device)
                for step in range(args.steps_per_size):
                    if step == warmup:  # let allocator + autotuner settle first
                        torch.cuda.synchronize()
                        t_start = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                            enabled=amp):
                        logits = model(ids)
                        loss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)), labels.reshape(-1)
                        )
                    loss.backward()
                    sync_gradients(model)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                torch.cuda.synchronize()
                per_step = 1000 * (time.perf_counter() - t_start) / (
                    args.steps_per_size - warmup)
            except torch.OutOfMemoryError:
                oom = True

            # Drop references before measuring/continuing, or the next size
            # inherits this one's live tensors and OOMs early.
            alloc = torch.cuda.max_memory_allocated() / GB
            resvd = torch.cuda.max_memory_reserved() / GB
            logits = loss = ids = labels = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

            oom = any_rank_failed(oom, device)
            if is_main_process():
                tok = bs * args.seq_len * get_data_parallel_world_size()
                if oom:
                    print(f"{bs:>7} {tok:>9} {'-':>9} {'-':>9} {'-':>7} "
                          f"{'-':>9} {'-':>10}  OOM")
                else:
                    print(f"{bs:>7} {tok:>9} {alloc:9.2f} {resvd:9.2f} "
                          f"{100*resvd*GB/total:7.1f} {per_step:9.1f} "
                          f"{tok/(per_step/1000):10.0f}  ok")
            if oom:
                break

        if is_main_process():
            print("-" * 78)
            print("alloc = peak live tensors; resvd = peak allocator reservation "
                  "(this is what OOMs).")
            print("Pick the largest size whose 'resvd' stays under ~80-85% of the "
                  "card, then keep\nglobal batch constant with "
                  "--num-microbatches if you need a specific token budget.")
    finally:
        cleanup()


if __name__ == "__main__":
    main()
