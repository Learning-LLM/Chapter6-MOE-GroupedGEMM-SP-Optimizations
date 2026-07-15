"""Model-parallel RNG tracker (simplified Megatron ``tensor_parallel/random.py``).

Tensor parallelism needs *two* independent random-number streams, because some
regions of the network are **replicated** across a TP group and some are
**sharded**:

* the **default** stream — seeded identically for every rank in a TP group — is
  used for anything that operates on a *replicated* activation (dropout right
  after the embedding, or after a row-parallel all-reduce). Identical draws keep
  the replicated activation bit-identical across the group.
* the **model-parallel** stream — offset by ``tp_rank`` so it differs across the
  group — is used for dropout (and weight init) in *tensor-parallel* regions
  (the per-partition attention heads, the split ``d_ff`` hidden state, the
  column/row weight shards). Different draws make the mask over the *full* hidden
  dimension i.i.d. instead of the same per-partition mask tiled ``tp`` times, and
  make each weight shard distinct instead of a repeated block.

Usage::

    model_parallel_manual_seed(seed)          # once, after groups are built
    ...
    with tensor_model_parallel_rng():         # inside a sharded region
        x = dropout(x)

The tracker is device-aware: it forks both the CPU and (if present) CUDA
generators, so it behaves correctly whether the model is built/run on CPU
(``gloo``) or GPU (``nccl``).
"""

from __future__ import annotations

import contextlib

import torch

from . import parallel_state as mpu

# Name of the tp-rank-offset stream tracked for parallel regions.
_MODEL_PARALLEL_RNG_TRACKER_NAME = "model-parallel-rng"


def _get_rng_states() -> tuple[torch.Tensor, torch.Tensor | None]:
    """Snapshot the CPU and (if available) CUDA generator states."""
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    return cpu_state, cuda_state


def _set_rng_states(states: tuple[torch.Tensor, torch.Tensor | None]) -> None:
    """Restore CPU and CUDA generator states captured by ``_get_rng_states``."""
    cpu_state, cuda_state = states
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_state)


class RNGStatesTracker:
    """Tracks named RNG states and lets callers ``fork`` into one temporarily.

    A named state is created with :meth:`add` from a seed; :meth:`fork` swaps the
    live generators to that state, runs the ``with`` body, then restores whatever
    was live before (advancing the forked state so successive forks keep drawing
    fresh numbers).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Drop all tracked states (used on re-seed)."""
        self.states_: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
        self.seeds_: set[int] = set()

    def is_initialized(self) -> bool:
        """True once at least one named state has been added."""
        return len(self.states_) > 0

    def add(self, name: str, seed: int) -> None:
        """Seed a fresh generator and store its state under ``name``."""
        if seed in self.seeds_:
            raise ValueError(f"seed {seed} already exists")
        if name in self.states_:
            raise ValueError(f"rng state {name} already exists")
        self.seeds_.add(seed)
        # Seed on a throwaway of the current state, capture, then put it back so
        # adding a tracked state never disturbs the default stream.
        orig = _get_rng_states()
        torch.manual_seed(seed)  # seeds both CPU and all CUDA devices
        self.states_[name] = _get_rng_states()
        _set_rng_states(orig)

    @contextlib.contextmanager
    def fork(self, name: str = _MODEL_PARALLEL_RNG_TRACKER_NAME):
        """Temporarily switch the live generators to the tracked state ``name``."""
        if name not in self.states_:
            raise ValueError(f"rng state {name} is not added")
        orig = _get_rng_states()
        _set_rng_states(self.states_[name])
        try:
            yield
        finally:
            # Persist how far this stream advanced, then restore the outer state.
            self.states_[name] = _get_rng_states()
            _set_rng_states(orig)


_RNG_TRACKER = RNGStatesTracker()


def get_rng_tracker() -> RNGStatesTracker:
    """Return the process-global RNG tracker."""
    return _RNG_TRACKER


def model_parallel_manual_seed(seed: int) -> None:
    """Seed the default and model-parallel RNG streams.

    Call this once, *after* the parallel groups exist and *before* the model is
    constructed (so sharded weight init happens under the right stream). No
    ``torch.manual_seed`` should be called afterward — this replaces it.

    * default stream  -> ``seed`` (identical across the whole world, so replicated
      params/dropout match across TP *and* DP).
    * model-parallel stream -> ``seed + 2718 + tp_rank`` (differs across a TP
      group, identical across DP replicas at the same TP rank).
    """
    tp_rank = mpu.get_tensor_model_parallel_rank()
    default_seed = seed
    tensor_model_parallel_seed = seed + 2718 + tp_rank

    _RNG_TRACKER.reset()
    # Set the live/default stream (used for replicated regions).
    torch.manual_seed(default_seed)
    # Track the tp-rank-offset stream (used for parallel regions).
    _RNG_TRACKER.add(_MODEL_PARALLEL_RNG_TRACKER_NAME, tensor_model_parallel_seed)


def tensor_model_parallel_rng():
    """Context manager for RNG inside a tensor-parallel (sharded) region.

    Returns the tracker's ``fork`` when TP is active and the tracker has been
    seeded; otherwise a no-op context. This keeps single-process runs (and code
    paths that never seed the tracker, e.g. ``model.example``) behaving exactly as
    they did with the plain global RNG.
    """
    if mpu.get_tensor_model_parallel_world_size() > 1 and _RNG_TRACKER.is_initialized():
        return _RNG_TRACKER.fork(_MODEL_PARALLEL_RNG_TRACKER_NAME)
    return contextlib.nullcontext()
