"""Distributed helpers: process group setup, model parallel, and gradient sync."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from model import parallel_state as mpu


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


def setup(
    *,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    sequence_parallel: bool = False,
) -> torch.device:
    """Initialise distributed training and model-parallel groups."""
    if is_distributed():
        local_rank = get_local_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
            device = torch.device("cuda", local_rank)
        else:
            backend = "gloo"
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)
        if (
            tensor_model_parallel_size > 1
            or pipeline_model_parallel_size > 1
            or sequence_parallel
        ):
            mpu.initialize_model_parallel(
                tensor_model_parallel_size,
                pipeline_model_parallel_size,
                sequence_parallel=sequence_parallel,
            )
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cleanup() -> None:
    if mpu.model_parallel_is_initialized():
        mpu.destroy_model_parallel()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_data_parallel_rank() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_rank()
    return get_rank()


def get_data_parallel_world_size() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_data_parallel_world_size()
    return get_world_size()


def get_pipeline_model_parallel_world_size() -> int:
    if mpu.model_parallel_is_initialized():
        return mpu.get_pipeline_model_parallel_world_size()
    return 1


def is_pipeline_last_stage() -> bool:
    if mpu.model_parallel_is_initialized():
        return mpu.is_pipeline_last_stage()
    return True


def all_reduce_mean(tensor: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        if group is None and mpu.model_parallel_is_initialized():
            group = mpu.get_data_parallel_group()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        size = dist.get_world_size(group) if group is not None else dist.get_world_size()
        tensor /= size
    return tensor


def verify_initial_parameter_consistency(model: torch.nn.Module) -> None:
    """Assert that params which *must* match across ranks actually do.

    Because :func:`model.random.model_parallel_manual_seed` seeds the RNG streams
    *before* the model is built, initialization is consistent **by construction**:
    replicated params are drawn from the shared default stream (identical on every
    rank) and sharded weights from the tp-rank-offset stream (identical across DP
    replicas at the same TP rank, distinct across a TP group). Rather than silently
    *repair* the weights with a broadcast, this function *verifies* that contract —
    a mismatch means a real seeding/init bug, so we raise instead of masking it.

    Two invariants are checked, each by broadcasting the group source's copy into a
    scratch tensor and comparing bit-for-bit against the local param:

      1. **DP** — *every* param is identical across the data-parallel group (the
         standard DDP invariant; this includes sharded weights, which must agree
         across replicas at the same TP rank).
      2. **TP** — the *replicated* params (token embedding, LayerNorms,
         row-parallel biases) are identical across the tensor-parallel group. The
         column-/row-parallel *shards* are expected to differ and are skipped.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return

    from model.tp_layers import ColumnParallelLinear, RowParallelLinear

    rank = dist.get_rank()
    mp_ready = mpu.model_parallel_is_initialized()

    def _assert_matches_src(param, name, src, group, axis):
        """Broadcast ``src``'s copy of ``param`` and assert this rank equals it."""
        ref = param.data.clone()
        dist.broadcast(ref, src=src, group=group)
        if not torch.equal(param.data, ref):
            max_diff = (param.data.float() - ref.float()).abs().max().item()
            raise RuntimeError(
                f"[verify] parameter '{name}' differs across the {axis} group "
                f"(rank {rank}, src {src}, max|delta|={max_diff:.3e}). Initialization "
                f"is not consistent — check model_parallel_manual_seed() / seeding order."
            )

    # --- 1. DP: every param identical across data-parallel replicas ---------- #
    dp_size = get_data_parallel_world_size()
    if dp_size > 1:
        if mp_ready:
            dp_group = mpu.get_data_parallel_group()
            tp_size = mpu.get_tensor_model_parallel_world_size()
            # DP-group members are strided by tp_size; its first rank is:
            dp_src = rank - mpu.get_data_parallel_rank() * tp_size
        else:
            # Pure data parallelism (mpu never initialized): the DP group is the
            # whole world and rank 0 is its source.
            dp_group = dist.group.WORLD
            dp_src = 0
        for name, param in model.named_parameters():
            _assert_matches_src(param, name, dp_src, dp_group, "DP")
        if is_main_process():
            print(f"[verify] initial params identical across the DP group (size {dp_size})", flush=True)

    # --- 2. TP: replicated params identical across the tensor-parallel group -- #
    if mp_ready and mpu.get_tensor_model_parallel_world_size() > 1:
        tp_group = mpu.get_tensor_model_parallel_group()
        # TP ranks are consecutive, so the group's first rank is:
        tp_src = rank - mpu.get_tensor_model_parallel_rank()
        checked = 0
        for module_name, module in model.named_modules():
            if isinstance(module, ColumnParallelLinear):
                continue  # weight + bias are sharded along the output dim
            if isinstance(module, RowParallelLinear):
                if module.bias is not None:  # weight is sharded; the bias is replicated
                    _assert_matches_src(module.bias, f"{module_name}.bias", tp_src, tp_group, "TP")
                    checked += 1
                continue
            # Everything else holds only replicated params (embedding, LayerNorm,
            # ...); recurse=False so each param is checked once.
            for pname, param in module.named_parameters(recurse=False):
                # A module can hold both kinds at once — GroupedExperts stacks
                # column-parallel, row-parallel, and replicated tensors side by
                # side — so shards flag themselves instead of being inferred
                # from the module type. They are meant to differ across TP.
                if getattr(param, "tensor_model_parallel", False):
                    continue
                name = f"{module_name}.{pname}" if module_name else pname
                _assert_matches_src(param, name, tp_src, tp_group, "TP")
                checked += 1
        if is_main_process():
            print(f"[verify] {checked} replicated params identical across the TP group", flush=True)


def sync_gradients(model: torch.nn.Module) -> None:
    """Average grads across DP; sum replicated-weight grads across TP when using SP."""
    if not dist.is_available() or not dist.is_initialized():
        return

    dp_group = (
        mpu.get_data_parallel_group()
        if mpu.model_parallel_is_initialized()
        else dist.group.WORLD
    )
    dp_size = get_data_parallel_world_size()

    for param in model.parameters():
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=dp_group)
        param.grad.div_(dp_size)

    if mpu.sequence_parallel_is_enabled():
        tp_group = mpu.get_tensor_model_parallel_group()
        for param in model.parameters_for_sequence_parallel_allreduce():
            if param.grad is None:
                continue
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=tp_group)
