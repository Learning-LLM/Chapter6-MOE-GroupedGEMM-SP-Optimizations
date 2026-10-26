"""Forward, loss and backward of a training step, captured once as a CUDA graph.

A CUDA graph is a recording of GPU work. While a stream is *capturing*, kernel
launches, memcpys and NCCL collectives issued to it are not executed; they are
appended to a graph instead, with their arguments — pointers included — frozen
as they were at capture time. ``graph.replay()`` then submits the whole thing
with one ``cudaGraphLaunch``: no Python, no autograd, no dispatcher, no
per-kernel launch call.

Everything below follows from "the pointers are frozen":

* **Static inputs.** The graph reads ``input_ids`` and ``labels`` from the
  addresses it saw at capture. A new batch has to be *copied into* those
  tensors, never rebound.
* **Static outputs.** The loss, the aux losses logged by the routers, and every
  ``param.grad`` live wherever the capture allocated them, in the graph's
  private memory pool. Each replay overwrites them in place. Holding a reference
  to them is how they are read; letting autograd reset ``.grad`` to ``None``
  would orphan the tensor the graph keeps writing.
* **Static shapes and control flow.** Python runs once, at capture. A shape
  derived from the data, a ``.item()``, or a branch on a GPU value would either
  fail to capture (a sync is illegal mid-capture) or be baked in forever. The
  MoE layer qualifies only with grouped GEMM and compiled routing, because that
  is the configuration where every shape is ``num_tokens * topk`` regardless of
  routing and the per-expert counts stay on the device.
* **State read by kernels must be updated in place.** The aux-loss scale that
  :class:`~model.moe.moe_utils.MoEAuxLossAutoScaler` multiplies by in backward
  is one such tensor: the trainer allocates it once and never replaces it.

What stays outside the graph is everything that changes between steps in ways
a frozen recording cannot follow: the learning rate (a Python float), the data
loader, the gradient all-reduce across data-parallel ranks, clipping and the
optimizer. Those still launch eagerly after each replay.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from model.moe.moe_utils import collect_aux_losses_for_logging, save_aux_loss_for_logging
from model.nvtx import nvtx_range


class GraphedForwardBackward:
    """Run ``warmup_steps`` eager steps, capture the next, replay all later ones.

    Call it once per training step with that step's batch; it returns the loss.
    The gradients are left in ``param.grad`` exactly as ``loss.backward()``
    would leave them, so whatever runs after (gradient sync, clipping,
    optimizer) is unchanged.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        amp_dtype: torch.dtype,
        amp_enabled: bool,
        warmup_steps: int,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.amp_dtype = amp_dtype
        self.amp_enabled = amp_enabled
        self.warmup_steps = warmup_steps
        self.graph: torch.cuda.CUDAGraph | None = None
        self._eager_steps_done = 0
        self._side_stream = torch.cuda.Stream()
        self.static_input_ids: torch.Tensor | None = None
        self.static_labels: torch.Tensor | None = None
        self.static_loss: torch.Tensor | None = None
        self._static_aux_losses: list[torch.Tensor] = []

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def _forward_backward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # cache_enabled=False: autocast's weight-cast cache is freed when the
        # context exits, which would leave the graph reading freed memory. It is
        # also off for the warmup steps so torch.compile's guards see the same
        # autocast state at capture as when it compiled, and do not recompile
        # in the middle of a capture.
        with torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled,
            cache_enabled=False,
        ):
            logits = self.model(input_ids)
            loss = self.loss_fn(logits, labels)
        loss.backward()
        return loss

    def __call__(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.graph is not None:
            return self._replay(input_ids, labels)
        if self._eager_steps_done < self.warmup_steps:
            self._eager_steps_done += 1
            return self._warmup(input_ids, labels)
        self._capture(input_ids, labels)
        return self._replay(input_ids, labels)

    def _warmup(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """An ordinary eager step, on the side stream the PyTorch docs prescribe.

        These steps are what makes capture possible at all: they compile the
        torch.compile'd regions and both Triton segment-sum kernels, pick the
        cuBLAS algorithms, and create the NCCL communicators. Each of those does
        something on its first call (a sync, a host-side allocation, a
        benchmark run) that is illegal inside a capture.
        """
        stream = self._side_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), nvtx_range("graph-warmup"):
            loss = self._forward_backward(input_ids, labels)
        torch.cuda.current_stream().wait_stream(stream)
        return loss

    def _capture(self, input_ids: torch.Tensor, labels: torch.Tensor) -> None:
        self.static_input_ids = input_ids.clone()
        self.static_labels = labels.clone()
        # The caller has just reset every .grad to None (or, for impls whose
        # buckets own the gradients, zeroed the buckets in place). In the first
        # case AccumulateGrad allocates each gradient inside the capture, so the
        # gradients become graph outputs that every replay overwrites; in the
        # second the graph accumulates into the bucket views, which the caller
        # keeps zeroing between replays.
        self.graph = torch.cuda.CUDAGraph()
        with nvtx_range("graph-capture"), torch.cuda.graph(self.graph):
            self.static_loss = self._forward_backward(self.static_input_ids, self.static_labels)
        # The routers appended their aux losses while being captured. Those
        # tensors are graph outputs too: keep them and re-log them after every
        # replay, when they hold that replay's values.
        self._static_aux_losses = collect_aux_losses_for_logging()

    def _replay(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with nvtx_range("graph-replay"):
            self.static_input_ids.copy_(input_ids)
            self.static_labels.copy_(labels)
            self.graph.replay()
        for aux_loss in self._static_aux_losses:
            save_aux_loss_for_logging(aux_loss)
        return self.static_loss
