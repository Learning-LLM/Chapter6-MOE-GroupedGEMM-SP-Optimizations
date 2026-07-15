"""Model-parallel process groups (simplified Megatron-style ``parallel_state``).

This chapter supports **tensor parallelism (TP)**, **pipeline parallelism (PP)**,
and **data parallelism (DP)** (plus optional sequence parallelism on top of TP).

Ranks are laid out with TP **innermost**, DP in the middle, and PP
**outermost** — matching Megatron's ``tp-dp-pp`` ordering. For a process with
indices ``(pp, dp, tp)`` the global rank is::

    rank = pp * (dp_size * tp_size) + dp * tp_size + tp

Example — ``world_size=8``, ``tp=2``, ``pp=2`` (so ``dp=2``):

* TP groups (split each layer's weights):
  ``[0,1] [2,3] [4,5] [6,7]``
* DP groups (shard the batch; gradient all-reduce):
  ``[0,2] [1,3] [4,6] [5,7]``
* PP groups (consecutive stages of the model):
  ``[0,4] [1,5] [2,6] [3,7]``

Call ``initialize_model_parallel()`` once after ``dist.init_process_group()``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

# Process groups (Megatron naming).
_TENSOR_MODEL_PARALLEL_GROUP = None
_DATA_PARALLEL_GROUP = None
_PIPELINE_MODEL_PARALLEL_GROUP = None

# Global-rank lists for the pipeline this process belongs to (ordered by stage).
_PIPELINE_GLOBAL_RANKS: list[int] | None = None

# Cached sizes / ranks for the current process.
_TENSOR_MODEL_PARALLEL_WORLD_SIZE: int | None = None
_TENSOR_MODEL_PARALLEL_RANK: int | None = None
_DATA_PARALLEL_WORLD_SIZE: int | None = None
_DATA_PARALLEL_RANK: int | None = None
_PIPELINE_MODEL_PARALLEL_WORLD_SIZE: int | None = None
_PIPELINE_MODEL_PARALLEL_RANK: int | None = None

# Whether sequence parallelism is enabled (activations split along sequence).
_SEQUENCE_PARALLEL: bool = False


def initialize_model_parallel(
    tensor_model_parallel_size: int,
    pipeline_model_parallel_size: int = 1,
    *,
    sequence_parallel: bool = False,
) -> None:
    """Build TP, PP, and DP groups from the default world process group."""
    global _TENSOR_MODEL_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP
    global _PIPELINE_MODEL_PARALLEL_GROUP
    global _PIPELINE_GLOBAL_RANKS
    global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
    global _TENSOR_MODEL_PARALLEL_RANK
    global _DATA_PARALLEL_WORLD_SIZE
    global _DATA_PARALLEL_RANK
    global _PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    global _PIPELINE_MODEL_PARALLEL_RANK
    global _SEQUENCE_PARALLEL

    if not dist.is_initialized():
        raise RuntimeError("Call dist.init_process_group() before initialize_model_parallel().")

    if _TENSOR_MODEL_PARALLEL_GROUP is not None:
        raise RuntimeError("Model parallel groups are already initialized.")

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    tp = tensor_model_parallel_size
    pp = pipeline_model_parallel_size
    if tp < 1 or pp < 1:
        raise ValueError("tensor/pipeline model parallel sizes must be >= 1")
    if world_size % (tp * pp) != 0:
        raise RuntimeError(
            f"world_size ({world_size}) must be divisible by "
            f"tensor_model_parallel_size * pipeline_model_parallel_size ({tp * pp})"
        )

    dp = world_size // (tp * pp)

    def global_rank(pp_idx: int, dp_idx: int, tp_idx: int) -> int:
        return pp_idx * (dp * tp) + dp_idx * tp + tp_idx

    # TP groups: consecutive ranks (same micro-batch, split model).
    my_tp_group = None
    for pp_idx in range(pp):
        for dp_idx in range(dp):
            ranks = [global_rank(pp_idx, dp_idx, t) for t in range(tp)]
            group = dist.new_group(ranks)
            if rank in ranks:
                my_tp_group = group

    # DP groups: same (pp, tp) index across DP replicas (different batch shards).
    my_dp_group = None
    for pp_idx in range(pp):
        for tp_idx in range(tp):
            ranks = [global_rank(pp_idx, d, tp_idx) for d in range(dp)]
            group = dist.new_group(ranks)
            if rank in ranks:
                my_dp_group = group

    # PP groups: same (dp, tp) index across pipeline stages (consecutive layers).
    my_pp_group = None
    my_pp_ranks = None
    for dp_idx in range(dp):
        for tp_idx in range(tp):
            ranks = [global_rank(p, dp_idx, tp_idx) for p in range(pp)]
            group = dist.new_group(ranks)
            if rank in ranks:
                my_pp_group = group
                my_pp_ranks = ranks

    assert my_tp_group is not None
    assert my_dp_group is not None
    assert my_pp_group is not None

    _TENSOR_MODEL_PARALLEL_GROUP = my_tp_group
    _DATA_PARALLEL_GROUP = my_dp_group
    _PIPELINE_MODEL_PARALLEL_GROUP = my_pp_group
    _PIPELINE_GLOBAL_RANKS = my_pp_ranks
    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = tp
    _TENSOR_MODEL_PARALLEL_RANK = dist.get_rank(my_tp_group)
    _DATA_PARALLEL_WORLD_SIZE = dp
    _DATA_PARALLEL_RANK = dist.get_rank(my_dp_group)
    _PIPELINE_MODEL_PARALLEL_WORLD_SIZE = pp
    _PIPELINE_MODEL_PARALLEL_RANK = dist.get_rank(my_pp_group)
    _SEQUENCE_PARALLEL = sequence_parallel and tp > 1


def destroy_model_parallel() -> None:
    """Reset global parallel state (does not destroy underlying process groups)."""
    global _TENSOR_MODEL_PARALLEL_GROUP
    global _DATA_PARALLEL_GROUP
    global _PIPELINE_MODEL_PARALLEL_GROUP
    global _PIPELINE_GLOBAL_RANKS
    global _TENSOR_MODEL_PARALLEL_WORLD_SIZE
    global _TENSOR_MODEL_PARALLEL_RANK
    global _DATA_PARALLEL_WORLD_SIZE
    global _DATA_PARALLEL_RANK
    global _PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    global _PIPELINE_MODEL_PARALLEL_RANK
    global _SEQUENCE_PARALLEL

    _TENSOR_MODEL_PARALLEL_GROUP = None
    _DATA_PARALLEL_GROUP = None
    _PIPELINE_MODEL_PARALLEL_GROUP = None
    _PIPELINE_GLOBAL_RANKS = None
    _TENSOR_MODEL_PARALLEL_WORLD_SIZE = None
    _TENSOR_MODEL_PARALLEL_RANK = None
    _DATA_PARALLEL_WORLD_SIZE = None
    _DATA_PARALLEL_RANK = None
    _PIPELINE_MODEL_PARALLEL_WORLD_SIZE = None
    _PIPELINE_MODEL_PARALLEL_RANK = None
    _SEQUENCE_PARALLEL = False


def model_parallel_is_initialized() -> bool:
    return _TENSOR_MODEL_PARALLEL_GROUP is not None


def get_tensor_model_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _TENSOR_MODEL_PARALLEL_GROUP


def get_data_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _DATA_PARALLEL_GROUP


def get_pipeline_model_parallel_group() -> dist.ProcessGroup:
    _assert_initialized()
    return _PIPELINE_MODEL_PARALLEL_GROUP


def get_tensor_model_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _TENSOR_MODEL_PARALLEL_WORLD_SIZE


def get_tensor_model_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _TENSOR_MODEL_PARALLEL_RANK


def get_data_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _DATA_PARALLEL_WORLD_SIZE


def get_data_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _DATA_PARALLEL_RANK


def get_pipeline_model_parallel_world_size() -> int:
    if not model_parallel_is_initialized():
        return 1
    return _PIPELINE_MODEL_PARALLEL_WORLD_SIZE


def get_pipeline_model_parallel_rank() -> int:
    if not model_parallel_is_initialized():
        return 0
    return _PIPELINE_MODEL_PARALLEL_RANK


def is_pipeline_first_stage() -> bool:
    """True on the stage that owns the embedding (consumes input_ids)."""
    return get_pipeline_model_parallel_rank() == 0


def is_pipeline_last_stage() -> bool:
    """True on the stage that owns the LM head (produces logits / loss)."""
    return get_pipeline_model_parallel_rank() == get_pipeline_model_parallel_world_size() - 1


def get_pipeline_model_parallel_next_rank() -> int:
    """Global rank of the stage that follows us (receives our forward output)."""
    _assert_initialized()
    pp_rank = get_pipeline_model_parallel_rank()
    pp_size = get_pipeline_model_parallel_world_size()
    return _PIPELINE_GLOBAL_RANKS[(pp_rank + 1) % pp_size]


def get_pipeline_model_parallel_prev_rank() -> int:
    """Global rank of the stage that precedes us (sends us its forward output)."""
    _assert_initialized()
    pp_rank = get_pipeline_model_parallel_rank()
    pp_size = get_pipeline_model_parallel_world_size()
    return _PIPELINE_GLOBAL_RANKS[(pp_rank - 1) % pp_size]


def get_pipeline_model_parallel_last_rank() -> int:
    """Global rank of the last stage in this process's pipeline."""
    _assert_initialized()
    return _PIPELINE_GLOBAL_RANKS[-1]


def get_sequence_parallel_world_size() -> int:
    """Sequence parallel uses the TP group to shard the sequence dimension."""
    return get_tensor_model_parallel_world_size()


def get_sequence_parallel_rank() -> int:
    return get_tensor_model_parallel_rank()


def sequence_parallel_is_enabled() -> bool:
    return _SEQUENCE_PARALLEL


def _assert_initialized() -> None:
    if not model_parallel_is_initialized():
        raise RuntimeError(
            "Model parallel groups are not initialized. "
            "Call initialize_model_parallel() first."
        )
