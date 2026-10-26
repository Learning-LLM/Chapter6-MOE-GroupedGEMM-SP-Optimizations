"""Training loop with tensor, sequence, pipeline, and data parallelism.

Megatron-style training does not wrap the model in ``DistributedDataParallel``
when model parallelism is enabled — TP layers already insert the correct
collectives in backward, the pipeline schedule handles cross-stage gradients,
and we manually average gradients across the **data parallel** group after each
step.

* **TP/SP** — each TP group processes the same micro-batch but owns a shard of
  the weights (and, with sequence parallelism, a shard of the sequence).
* **PP** — the model is split by depth across stages; the 1F1B schedule in
  ``model/pipeline_parallel.py`` streams micro-batches through the stages.
* **DP** — different DP ranks see different batch shards via ``DistributedSampler``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from model import parallel_state as mpu
from model.moe import MoEAuxLossAutoScaler, collect_aux_losses_for_logging
from model.nvtx import nvtx_range
from model.pipeline_parallel import forward_backward_pipelining_without_interleaving
from model.transformer import Transformer

from .distributed import (
    DEFAULT_GRAD_BUCKET_SIZE_MB,
    all_reduce_mean,
    clip_grad_norm,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_pipeline_model_parallel_world_size,
    get_world_size,
    grad_buckets_for_impl,
    is_distributed,
    is_main_process,
    resolve_grad_sync_impl,
    sync_gradients,
    verify_initial_parameter_consistency,
    zero_gradients,
)
from .cuda_graph import GraphedForwardBackward
from .profiling import CaptureRange


@dataclass
class TrainArgs:
    output_dir: str = "checkpoints"
    num_steps: int = 1000
    batch_size: int = 8
    num_microbatches: int = 1
    seq_len: int = 256
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 20
    save_every: int = 500
    seed: int = 0
    use_amp: bool = True
    # How the data-parallel gradient all-reduce is issued; see GRAD_SYNC_IMPLS
    # in train/distributed.py. Every choice computes the same gradients.
    grad_sync_impl: str = "serial"
    # Flat-buffer size for the bucketing impls; ignored by the others.
    grad_bucket_size_mb: int = DEFAULT_GRAD_BUCKET_SIZE_MB
    # Take the gradient-clipping norm over the flat buckets instead of over
    # every parameter. Needs a grad_sync_impl that owns the gradients.
    clip_from_buckets: bool = False
    # AdamW's fused multi-tensor CUDA kernel instead of the foreach path.
    fused_optimizer: bool = False
    # Capture forward + loss + backward as one CUDA graph after this many eager
    # warmup steps, and replay it for every later step. See train/cuda_graph.py.
    cuda_graph: bool = False
    cuda_graph_warmup_steps: int = 3
    # Nsight capture window (1-based, inclusive). None disables it; see
    # train/profiling.py for the matching nsys flags.
    profile_start_step: int | None = None
    profile_stop_step: int | None = None
    profile_ranks: tuple[int, ...] | None = None


def _lr_at(step: int, args: TrainArgs) -> float:
    if step < args.warmup_steps:
        return args.learning_rate * (step + 1) / max(1, args.warmup_steps)
    progress = (step - args.warmup_steps) / max(1, args.num_steps - args.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = args.learning_rate * args.min_lr_ratio
    return min_lr + 0.5 * (args.learning_rate - min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _build_optimizer(model: torch.nn.Module, args: TrainArgs) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    # The fused kernel does the whole update for every parameter in one launch
    # instead of one per tensor per operation. It needs every parameter on CUDA,
    # so a CPU run silently keeps the default path rather than raising.
    fused = args.fused_optimizer and all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(
        groups, lr=args.learning_rate, betas=(args.beta1, args.beta2), fused=fused
    )


def _log(msg: str) -> None:
    if is_main_process():
        print(msg, flush=True)


def _log_peak_memory(device: torch.device) -> None:
    """Peak allocation on this rank, which the grad-sync impls differ on.

    Reserved as well as allocated: the staging buffers a copying grad-sync holds
    are a real allocation, but whether they push the *reserved* total up depends
    on what the caching allocator already had.
    """
    if device.type != "cuda":
        return
    mib = 1024**2
    print(
        f"peak CUDA memory: {torch.cuda.max_memory_allocated(device) / mib:.1f} MiB "
        f"allocated, {torch.cuda.max_memory_reserved(device) / mib:.1f} MiB reserved",
        flush=True,
    )


def _save_checkpoint(model: Transformer, path: Path, step: int) -> None:
    """Write this rank's model shard (one piece of the TP x PP grid).

    With model parallelism the full model is partitioned two ways:

    * **TP** splits each layer's weights across the tensor-parallel group, so a
      rank's ``state_dict()`` holds only its column/row slice of every parallel
      ``Linear`` (LayerNorms etc. are replicated).
    * **PP** splits the model by depth, so each pipeline stage owns a different
      *set* of layers entirely.

    A single rank therefore holds only the ``(pp_rank, tp_rank)`` block of the
    model. Saving just global rank 0 would drop every other shard. We tag each
    file with both indices so the grid of shards can be reassembled.
    """
    tp_rank = mpu.get_tensor_model_parallel_rank()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    pp_rank = mpu.get_pipeline_model_parallel_rank()
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    torch.save(
        {
            "model": model.state_dict(),
            "step": step,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "pp_rank": pp_rank,
            "pp_size": pp_size,
        },
        path,
    )


def _cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # logits: (B, S, V) ; labels: (B, S)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


def _build_loader(dataset, args, device, dp_rank, dp_world_size):
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=dp_world_size,
            rank=dp_rank,
            shuffle=True,
            drop_last=True,
        )
        if is_distributed()
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    return loader, sampler


def _infinite_microbatches(loader, sampler):
    """Yield (input_ids, labels) micro-batches forever, advancing epochs.

    All pipeline stages in a DP replica share the same sampler seed/shard, so
    micro-batch ``m`` is identical across stages — the first stage embeds its
    tokens, the last stage scores its labels, and they line up.
    """
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            yield batch


def train(
    model: Transformer,
    dataset: torch.utils.data.Dataset,
    args: TrainArgs,
    device: torch.device,
) -> None:
    pp_size = get_pipeline_model_parallel_world_size()
    # Resolve the grad-sync choice before either loop starts. Only the pipeline
    # path runs backward more than once per optimizer step: the single-stage
    # loop treats each batch as one micro-batch regardless of
    # ``num_microbatches``, which is a pipeline-only knob.
    args = replace(
        args,
        grad_sync_impl=resolve_grad_sync_impl(
            args.grad_sync_impl,
            backward_passes_per_step=args.num_microbatches if pp_size > 1 else 1,
        ),
    )
    if pp_size > 1:
        _train_pipeline(model, dataset, args, device)
    else:
        _train_single_stage(model, dataset, args, device)


def _train_single_stage(
    model: Transformer,
    dataset: torch.utils.data.Dataset,
    args: TrainArgs,
    device: torch.device,
) -> None:
    """TP/SP/DP training with the whole model on every (TP) rank (pp == 1)."""
    dp_rank = get_data_parallel_rank()
    dp_world_size = get_data_parallel_world_size()
    world_size = get_world_size()
    # NOTE: RNG is seeded once at startup via model_parallel_manual_seed() (in
    # train.main, before the model is built). We deliberately do NOT call
    # torch.manual_seed() here: it would clobber the tracker's default stream and
    # desync replicated-region dropout across the TP group.

    loader, sampler = _build_loader(dataset, args, device, dp_rank, dp_world_size)

    model.to(device)
    model.train()

    # Seeding (model_parallel_manual_seed, in train.main) already makes init
    # consistent by construction; this *verifies* that contract rather than
    # repairing it, and raises on any mismatch. Runs after .to(device) because the
    # equality check broadcasts over the (NCCL) process group on-device.
    verify_initial_parameter_consistency(model)

    optimizer = _build_optimizer(model, args)

    amp_enabled = args.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    capture = CaptureRange.from_args(args, device)

    output_dir = Path(args.output_dir)
    # pp == 1 here, but TP can still be > 1: every TP rank owns a distinct shard
    # and must save. DP replicas are identical, so only dp_rank 0 writes.
    tp_rank = mpu.get_tensor_model_parallel_rank()
    save_this_rank = get_data_parallel_rank() == 0
    if save_this_rank:
        output_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    epoch = 0
    t0 = time.time()
    running_loss = torch.zeros((), device=device)
    running_aux = 0.0
    running_tokens = 0

    # The scale MoEAuxLossAutoScaler multiplies the aux-loss gradient by: the
    # fp16 GradScaler scale, or 1.0 for bf16/fp32. One tensor for the whole run,
    # updated in place. A captured backward reads it at a fixed address, and
    # building a fresh one each step with torch.tensor(..., device=...) was a
    # pageable host-to-device copy, which synchronizes the stream.
    aux_scale = torch.ones((), device=device)
    MoEAuxLossAutoScaler.set_loss_scale(aux_scale)

    graphed = (
        GraphedForwardBackward(
            model,
            _cross_entropy,
            amp_dtype=amp_dtype,
            amp_enabled=amp_enabled,
            warmup_steps=args.cuda_graph_warmup_steps,
        )
        if args.cuda_graph
        else None
    )
    # Once captured, the graph writes the gradients into tensors it allocated
    # itself, overwriting them on every replay; resetting .grad to None would
    # detach them. Bucket-owned gradients are the exception: the graph adds
    # into the bucket views, so those still need zeroing (in place) each step.
    grads_in_buckets = (
        grad_buckets_for_impl(model, args.grad_sync_impl, args.grad_bucket_size_mb)
        is not None
    )

    while step < args.num_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for input_ids, labels in loader:
            if step >= args.num_steps:
                break

            capture.step_begin(step)

            # One NVTX range per optimizer step, so an Nsight timeline reads
            # "train-step 1", "train-step 2", ... at the top level. Logging and
            # checkpointing stay outside it to keep the step width honest.
            with nvtx_range(f"train-step {step + 1}"):
                with nvtx_range("data-to-device"):
                    input_ids = input_ids.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)

                lr = _lr_at(step, args)
                _set_lr(optimizer, lr)

                if graphed is None or not graphed.captured or grads_in_buckets:
                    zero_gradients(
                        model,
                        optimizer,
                        args.grad_sync_impl,
                        bucket_size_mb=args.grad_bucket_size_mb,
                    )

                if graphed is not None:
                    # Forward, loss and backward: eager while warming up, then
                    # captured once, then a single graph launch per step.
                    loss = graphed(input_ids, labels)
                else:
                    with nvtx_range("forward"):
                        with torch.amp.autocast(
                            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
                        ):
                            # input_ids: (B, S)  ->  logits: (B, S, V)
                            # B = batch size, S = seq_len, V = vocab_size
                            logits = model(input_ids)
                            loss = _cross_entropy(logits, labels)

                # The MoE aux loss is not added to `loss`; its gradient is injected
                # during backward by MoEAuxLossAutoScaler. The scale it injects must
                # match the gradient the main loss starts backward with.
                if scaler.is_enabled():
                    aux_scale.fill_(scaler.get_scale())

                # Autograd replays the graph from C++, so the module-level ranges
                # do not nest under here: everything backward launches lands in
                # this one range.
                if scaler.is_enabled():
                    with nvtx_range("backward"):
                        scaler.scale(loss).backward()
                    with nvtx_range("grad-sync"):
                        sync_gradients(
                            model,
                            impl=args.grad_sync_impl,
                            bucket_size_mb=args.grad_bucket_size_mb,
                        )
                        # Unscale *after* the reduce, not before. An overlapping
                        # impl has collectives in flight from inside backward, so
                        # there is no "before" left to unscale in. Averaging and
                        # scaling commute, so the result is the same either way,
                        # and overflow is still caught: unscale_ sets found_inf
                        # from whatever it sees here.
                        scaler.unscale_(optimizer)
                    with nvtx_range("optimizer"):
                        clip_grad_norm(
                            model,
                            args.grad_clip,
                            args.grad_sync_impl,
                            bucket_size_mb=args.grad_bucket_size_mb,
                            from_buckets=args.clip_from_buckets,
                        )
                        scaler.step(optimizer)
                        scaler.update()
                else:
                    if graphed is None:
                        with nvtx_range("backward"):
                            loss.backward()
                    with nvtx_range("grad-sync"):
                        sync_gradients(
                            model,
                            impl=args.grad_sync_impl,
                            bucket_size_mb=args.grad_bucket_size_mb,
                        )
                    with nvtx_range("optimizer"):
                        clip_grad_norm(
                            model,
                            args.grad_clip,
                            args.grad_sync_impl,
                            bucket_size_mb=args.grad_bucket_size_mb,
                            from_buckets=args.clip_from_buckets,
                        )
                        optimizer.step()

            capture.step_end(step)

            aux_losses = collect_aux_losses_for_logging()
            if aux_losses:
                running_aux += torch.stack(aux_losses).mean().item()

            running_loss += loss.detach() * labels.numel()
            running_tokens += labels.numel()

            if (step + 1) % args.log_every == 0:
                global_loss = all_reduce_mean(running_loss.clone())
                global_tokens = running_tokens * dp_world_size
                avg_loss = (global_loss / max(1, running_tokens)).item()
                elapsed = time.time() - t0
                tok_per_sec = global_tokens / max(elapsed, 1e-6)
                aux_str = (
                    f"aux {running_aux / args.log_every:.4f} | " if running_aux else ""
                )
                _log(
                    f"step {step + 1:>6d}/{args.num_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"ppl {math.exp(min(avg_loss, 20)):.2f} | "
                    f"{aux_str}"
                    f"lr {lr:.2e} | "
                    f"{tok_per_sec:,.0f} tok/s (global, {dp_world_size} DP × "
                    f"{world_size // dp_world_size} TP = {world_size} ranks)"
                )
                running_loss.zero_()
                running_aux = 0.0
                running_tokens = 0
                t0 = time.time()

            if (step + 1) % args.save_every == 0 and save_this_rank:
                ckpt = output_dir / f"step_{step + 1}_pp0_tp{tp_rank}.pt"
                _save_checkpoint(model, ckpt, step + 1)
                _log(f"  saved {mpu.get_tensor_model_parallel_world_size()} TP shard(s) at step {step + 1}")

            step += 1

    capture.close()

    if save_this_rank:
        final = output_dir / f"final_pp0_tp{tp_rank}.pt"
        _save_checkpoint(model, final, step)
    _log("training done; final checkpoint shards written (one per TP rank)")
    _log_peak_memory(device)


def _train_pipeline(
    model: Transformer,
    dataset: torch.utils.data.Dataset,
    args: TrainArgs,
    device: torch.device,
) -> None:
    """Pipeline-parallel training driven by the 1F1B schedule (pp > 1)."""
    dp_rank = get_data_parallel_rank()
    dp_world_size = get_data_parallel_world_size()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    pp_rank = mpu.get_pipeline_model_parallel_rank()
    # NOTE: RNG is seeded once at startup via model_parallel_manual_seed() (in
    # train.main, before the model is built). We deliberately do NOT call
    # torch.manual_seed() here: it would clobber the tracker's default stream and
    # desync replicated-region dropout across the TP group.

    loader, sampler = _build_loader(dataset, args, device, dp_rank, dp_world_size)
    data_iter = _infinite_microbatches(loader, sampler)

    model.to(device)
    model.train()

    # Seeding (model_parallel_manual_seed, in train.main) already makes init
    # consistent by construction; this *verifies* that contract rather than
    # repairing it, and raises on any mismatch. Runs after .to(device) because the
    # equality check broadcasts over the (NCCL) process group on-device.
    verify_initial_parameter_consistency(model)

    optimizer = _build_optimizer(model, args)

    amp_enabled = args.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    # Pipeline p2p tensors travel in the activation (autocast) dtype; bf16 needs
    # no loss scaler, which keeps cross-micro-batch accumulation simple.
    pp_dtype = amp_dtype if amp_enabled else torch.float32

    # Inter-stage hidden state shape. With sequence parallelism the sequence is
    # already sharded across the TP group, so stages exchange (B, S/tp, D).
    seq_local = args.seq_len // tp_size if mpu.sequence_parallel_is_enabled() else args.seq_len
    tensor_shape = (args.batch_size, seq_local, model.config.d_model)

    num_microbatches = args.num_microbatches
    if num_microbatches < pp_size:
        _log(
            f"warning: num_microbatches ({num_microbatches}) < pipeline stages "
            f"({pp_size}); some GPUs will idle. Use >= {pp_size}."
        )

    output_dir = Path(args.output_dir)
    tp_rank = mpu.get_tensor_model_parallel_rank()
    # The model is sharded across the full TP x PP grid, so a shard must be saved
    # for *every* (pp_rank, tp_rank) pair — not just tp_rank 0. DP replicas are
    # identical, so only dp_rank 0 writes. That leaves tp_size x pp_size ranks
    # writing, each its own block of the model.
    save_this_rank = dp_rank == 0
    if save_this_rank:
        output_dir.mkdir(parents=True, exist_ok=True)

    # The loss only exists on the last stage; log from the last-stage rank that
    # owns DP/TP index 0. This avoids a cross-stage collective for logging — the
    # pipeline group is busy carrying p2p activations, and folding a loss
    # all-reduce onto the same communicator is fragile.
    is_logger = mpu.is_pipeline_last_stage() and dp_rank == 0 and tp_rank == 0
    tokens_per_step = args.batch_size * num_microbatches * args.seq_len * dp_world_size

    t0 = time.time()
    running_loss = torch.zeros(1, device=device)
    logged_steps = 0

    # The pipeline path uses bf16 (no GradScaler) and scales each micro-batch
    # loss by 1/num_microbatches, so the main backward starts with that grad.
    # The MoE aux loss gradient (injected by MoEAuxLossAutoScaler) must match.
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0 / num_microbatches, device=device))
    capture = CaptureRange.from_args(args, device)

    for step in range(args.num_steps):
        capture.step_begin(step)

        with nvtx_range(f"train-step {step + 1}"):
            lr = _lr_at(step, args)
            _set_lr(optimizer, lr)
            zero_gradients(
                model,
                optimizer,
                args.grad_sync_impl,
                bucket_size_mb=args.grad_bucket_size_mb,
            )

            # The schedule pushes its own warmup / 1F1B / cooldown and
            # per-micro-batch ranges inside this one.
            losses = forward_backward_pipelining_without_interleaving(
                model=model,
                data_iterator=data_iter,
                loss_func=_cross_entropy,
                num_microbatches=num_microbatches,
                tensor_shape=tensor_shape,
                device=device,
                pp_dtype=pp_dtype,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )

            with nvtx_range("grad-sync"):
                sync_gradients(
                    model,
                    impl=args.grad_sync_impl,
                    bucket_size_mb=args.grad_bucket_size_mb,
                )
            with nvtx_range("optimizer"):
                clip_grad_norm(
                    model,
                    args.grad_clip,
                    args.grad_sync_impl,
                    bucket_size_mb=args.grad_bucket_size_mb,
                    from_buckets=args.clip_from_buckets,
                )
                optimizer.step()

        capture.step_end(step)

        # Drain the per-step MoE aux-loss values so the tracker does not grow.
        collect_aux_losses_for_logging()

        # Average the per-micro-batch loss, then average across DP replicas (a
        # collective over the *data-parallel* communicator, separate from the
        # pipeline p2p). Only last-stage ranks reach this.
        if mpu.is_pipeline_last_stage():
            step_loss = torch.stack(losses).mean().reshape(1)
            step_loss = all_reduce_mean(step_loss)
            running_loss += step_loss
            logged_steps += 1

        if (step + 1) % args.log_every == 0:
            elapsed = time.time() - t0
            if is_logger:
                avg_loss = (running_loss / max(1, logged_steps)).item()
                tok_per_sec = tokens_per_step * logged_steps / max(elapsed, 1e-6)
                print(
                    f"step {step + 1:>6d}/{args.num_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"ppl {math.exp(min(avg_loss, 20)):.2f} | "
                    f"lr {lr:.2e} | "
                    f"{tok_per_sec:,.0f} tok/s (global, {dp_world_size} DP × "
                    f"{tp_size} TP × {pp_size} PP = {get_world_size()} ranks, "
                    f"{num_microbatches} micro-batches)",
                    flush=True,
                )
            running_loss.zero_()
            logged_steps = 0
            t0 = time.time()

        if (step + 1) % args.save_every == 0 and save_this_rank:
            ckpt = output_dir / f"step_{step + 1}_pp{pp_rank}_tp{tp_rank}.pt"
            _save_checkpoint(model, ckpt, step + 1)
            if is_logger:
                print(
                    f"  saved {pp_size}x{tp_size} = {pp_size * tp_size} model shards "
                    f"at step {step + 1}",
                    flush=True,
                )

    capture.close()

    if save_this_rank:
        final = output_dir / f"final_pp{pp_rank}_tp{tp_rank}.pt"
        _save_checkpoint(model, final, args.num_steps)
    if is_logger:
        print(f"training done ({pp_size}-stage pipeline)", flush=True)
        _log_peak_memory(device)
