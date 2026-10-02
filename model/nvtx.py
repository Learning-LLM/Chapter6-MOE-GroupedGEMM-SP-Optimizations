"""NVTX range annotations for Nsight Systems timelines.

Wrap a region of Python in :func:`nvtx_range` and it becomes a labelled,
nested range on the profiler timeline, next to the CUDA kernels the region
launched::

    nsys profile -o moe --trace cuda,nvtx,osrt \\
        python -m train.train --num-moe-experts 4 ...

    train-step 1
      forward
        layer 0
          attention
          moe-layer
            router
              gating
              topk
            dispatch
            experts
              expert 0
            combine
      backward
      optimizer

Ranges are pushed on the calling CPU thread, so they bracket *kernel launches*,
not kernel execution — a range's width on the timeline is CPU time, and the
kernels it queued show up underneath it (or later, if the GPU is behind).

Two consequences worth knowing when reading a profile:

* Because autograd replays the graph from C++, the module-level ranges below
  only cover the **forward** pass. Backward kernels land inside the single
  ``backward`` range in the training loop; to attribute them per-op use
  ``torch.autograd.profiler.emit_nvtx``.
* A range that looks suspiciously cheap may just be an async launch. Ranges
  that end in a collective or a ``.item()`` are the ones that actually block.

Annotation is on by default and costs a no-op library call when nothing is
profiling; pass ``--no-nvtx`` to ``train.train`` to compile it out entirely.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

# The NVTX bindings ship with the CUDA build of torch; a CPU-only wheel raises
# on range_push, so treat annotation as unavailable there.
_available = torch.version.cuda is not None
_enabled = _available


def set_nvtx_enabled(enabled: bool) -> None:
    """Turn annotation on/off process-wide (call before training starts)."""
    global _enabled
    _enabled = enabled and _available


def nvtx_enabled() -> bool:
    return _enabled


@contextmanager
def nvtx_range(name: str) -> Iterator[None]:
    """Push an NVTX range named ``name`` for the duration of the block."""
    if not _enabled:
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()
