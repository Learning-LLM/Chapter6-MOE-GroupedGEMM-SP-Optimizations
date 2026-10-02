"""Nsight Systems capture-range control: profile a window of steps, not the run.

Almost all of a profiled run's device time lands in step 1 — cuBLAS/cuDNN
autotuning, the NCCL rendezvous, and the caching allocator's first carve-up of
its arena. In one 8-step MoE run step 1 held 85 ms of GPU work against 14.6 ms
for a steady-state step, so a whole-run report is mostly a picture of startup,
and the steps you actually care about are a few percent of a 24 MB file.

The training loop therefore tells the profiler when to start collecting.
``cudaProfilerStart`` / ``cudaProfilerStop`` are the hooks (torch exposes them as
:func:`torch.cuda.profiler.start` / :func:`~torch.cuda.profiler.stop`), and
Nsight honours them when launched with::

    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop ...

``--capture-range-end=stop`` ends *collection* at the first ``cudaProfilerStop``
but lets the process run on, so the final checkpoint still gets written; use
``stop-shutdown`` instead to have nsys tear the run down as soon as the window
closes.

Two details that decide whether the window is honest:

* We ``torch.cuda.synchronize()`` on both edges. Without it the tail of the
  previous step (still queued) lands inside the capture and the tail of the last
  captured step lands outside it.
* We ``dist.barrier()`` on both edges so every rank opens and closes its window
  around the same steps. Ranks not selected by ``--profile-ranks`` still take
  part in the barrier — skipping it would deadlock the group.

Under ``torchrun`` every rank is a child of the profiled launcher, and each keeps
its own capture range. A rank that never calls ``start()`` contributes nothing to
the report, which is what makes ``--profile-ranks 0`` a clean way to cut a
4-rank report down to one — useful because a launch-bound step looks identical on
every rank.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .distributed import get_rank, is_distributed


class CaptureRange:
    """Starts/stops CUDA profile collection around an inclusive window of steps.

    Steps are numbered the way the NVTX ranges and the logs number them: 1-based,
    so ``first_step=3, last_step=6`` captures ``train-step 3`` through
    ``train-step 6``. The loop drives it with 0-based indices::

        capture = CaptureRange.from_args(args, device)
        for step in range(num_steps):
            capture.step_begin(step)
            with nvtx_range(f"train-step {step + 1}"):
                ...
            capture.step_end(step)
        capture.close()

    A disabled range (the default) makes every method a no-op, so the loop does
    not need to branch.
    """

    def __init__(
        self,
        first_step: int | None,
        last_step: int | None,
        ranks: frozenset[int] | None = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled and first_step is not None)
        self.first_step = first_step or 0
        # Default to a single step when only a start was given.
        self.last_step = last_step if last_step is not None else self.first_step
        self.ranks = ranks
        self._active = False

    @classmethod
    def from_args(cls, args, device: torch.device) -> "CaptureRange":
        """Build from :class:`~train.trainer.TrainArgs`; disabled off-CUDA."""
        ranks = getattr(args, "profile_ranks", None)
        return cls(
            first_step=getattr(args, "profile_start_step", None),
            last_step=getattr(args, "profile_stop_step", None),
            ranks=frozenset(ranks) if ranks else None,
            enabled=device.type == "cuda",
        )

    # -- internals ---------------------------------------------------------- #

    def _collects(self) -> bool:
        """Does *this* rank hand its data to the profiler?"""
        return self.ranks is None or get_rank() in self.ranks

    def _quiesce(self) -> None:
        """Drain the GPU and line the ranks up, so the window edge is sharp."""
        torch.cuda.synchronize()
        if is_distributed() and dist.is_initialized():
            dist.barrier()

    # -- loop hooks --------------------------------------------------------- #

    def step_begin(self, step: int) -> None:
        """Call before step ``step`` (0-based) runs."""
        if not self.enabled or self._active or step + 1 != self.first_step:
            return
        self._quiesce()
        self._active = True
        if self._collects():
            torch.cuda.profiler.start()
            print(
                f"[rank {get_rank()}] nsys capture started at step {self.first_step} "
                f"(through step {self.last_step})",
                flush=True,
            )

    def step_end(self, step: int) -> None:
        """Call after step ``step`` (0-based) finishes, before any logging."""
        if not self.enabled or not self._active or step + 1 != self.last_step:
            return
        self._quiesce()
        self._active = False
        if self._collects():
            torch.cuda.profiler.stop()
            print(
                f"[rank {get_rank()}] nsys capture stopped after step {self.last_step}",
                flush=True,
            )

    def close(self) -> None:
        """Close the window if the run ended inside it (num_steps < last_step)."""
        if not self.enabled or not self._active:
            return
        torch.cuda.synchronize()
        self._active = False
        if self._collects():
            torch.cuda.profiler.stop()
