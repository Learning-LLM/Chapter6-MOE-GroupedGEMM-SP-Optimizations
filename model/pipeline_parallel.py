"""Pipeline parallelism: point-to-point comms + the 1F1B schedule.

This is a teaching-scale version of Megatron-LM's
``megatron/core/pipeline_parallel/{p2p_communication,schedules}.py``.

The model is split *by depth* across pipeline stages (see
``model/transformer.py``). A micro-batch flows forward stage-by-stage; its
gradient flows backward the same way. To keep all GPUs busy we interleave the
forward of new micro-batches with the backward of old ones — the **1F1B**
(one-forward-one-backward) schedule.

Two ideas make this work:

1. **p2p of activations.** Stage ``i`` sends its output hidden state to stage
   ``i+1`` (``send_forward`` / ``recv_forward``); during backward stage ``i+1``
   sends the gradient w.r.t. that hidden state back to stage ``i``
   (``send_backward`` / ``recv_backward``).
2. **autograd across the boundary.** The received hidden state is a leaf with
   ``requires_grad=True``. After we backprop through this stage's sub-graph with
   the *incoming* gradient, ``input_tensor.grad`` is exactly what the previous
   stage needs — no hand-written gradient math.
"""

from __future__ import annotations

from typing import Callable, Iterator

import torch
import torch.distributed as dist

from . import parallel_state as mpu
from .nvtx import nvtx_range


# --------------------------------------------------------------------------- #
# Point-to-point communication between adjacent pipeline stages.
# --------------------------------------------------------------------------- #
def _communicate(
    *,
    tensor_send_next: torch.Tensor | None,
    tensor_send_prev: torch.Tensor | None,
    recv_from_next_pipeline_stage: bool,
    recv_from_prev_pipeline_stage: bool,
    tensor_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Batched isend/irecv with the previous and next pipeline stage.

    This is the single low-level primitive every higher-level helper
    (``send_forward``, ``recv_backward``, the fused ``send_*_recv_*`` ops, …)
    funnels through. Each call can move up to four tensors at once — send to the
    previous and/or next stage, and receive from the previous and/or next stage
    — and issues them as one ``batch_isend_irecv`` so NCCL can match them
    without the classic "everyone sends, nobody receives" ordering deadlock.

    Direction convention: **"next"** is the stage one step *deeper* in the
    pipeline (where activations flow during forward); **"prev"** is the stage one
    step *shallower* (where gradients flow during backward). So a forward hand-off
    is ``send_next`` on the producer + ``recv_from_prev_pipeline_stage`` on the
    consumer, and a backward hand-off is ``send_prev`` +
    ``recv_from_next_pipeline_stage``.

    Args:
        tensor_send_next: Tensor to send to the **next** stage (the activation
            produced by this stage's forward), or ``None`` to send nothing in
            this direction. Sent as a contiguous copy.
        tensor_send_prev: Tensor to send to the **previous** stage (the input
            gradient produced by this stage's backward), or ``None`` to send
            nothing in this direction. Sent as a contiguous copy.
        recv_from_next_pipeline_stage: If ``True``, allocate a buffer and receive
            a tensor from the **next** stage (a gradient w.r.t. this stage's
            output). The result is returned as ``tensor_recv_next``.
        recv_from_prev_pipeline_stage: If ``True``, allocate a buffer and receive
            a tensor from the **previous** stage (an activation to use as this
            stage's input). The result is returned as ``tensor_recv_prev``.
        tensor_shape: Shape of every tensor exchanged. p2p has no metadata
            handshake, so the receiver must pre-allocate an exactly-sized buffer;
            sender and receiver must agree on this shape (e.g.
            ``(seq, batch, d_model)``, sequence-sharded under SP).
        dtype: Dtype of the exchanged tensors (e.g. ``torch.bfloat16``). Must
            match on both ends for the same reason as ``tensor_shape``.
        device: CUDA device on which to allocate the receive buffer(s), typically
            this rank's current device.

    Returns:
        ``(tensor_recv_prev, tensor_recv_next)`` — the tensor received from the
        previous stage (or ``None`` if ``recv_from_prev_pipeline_stage`` was
        ``False``) and the tensor received from the next stage (or ``None`` if
        ``recv_from_next_pipeline_stage`` was ``False``). Received tensors are
        created with ``requires_grad=True`` so
        they act as autograd leaves stitching the per-stage graphs together.
    """
    tensor_recv_prev = None
    tensor_recv_next = None
    if recv_from_prev_pipeline_stage:
        tensor_recv_prev = torch.empty(tensor_shape, dtype=dtype, device=device, requires_grad=True)
    if recv_from_next_pipeline_stage:
        tensor_recv_next = torch.empty(tensor_shape, dtype=dtype, device=device, requires_grad=True)

    prev_rank = mpu.get_pipeline_model_parallel_prev_rank()
    next_rank = mpu.get_pipeline_model_parallel_next_rank()
    # Run p2p on the *pipeline* communicator (the peers are global ranks). Using
    # the pipeline group — not the default WORLD group — keeps p2p and the
    # sub-group collectives (DP grad all-reduce, loss reduce) on consistent NCCL
    # communicators; mixing WORLD-group p2p with sub-group collectives corrupts
    # NCCL state.
    pp_group = mpu.get_pipeline_model_parallel_group()

    ops: list[dist.P2POp] = []
    if tensor_send_prev is not None:
        ops.append(dist.P2POp(dist.isend, tensor_send_prev.contiguous(), prev_rank, pp_group))
    if tensor_recv_prev is not None:
        ops.append(dist.P2POp(dist.irecv, tensor_recv_prev, prev_rank, pp_group))
    if tensor_send_next is not None:
        ops.append(dist.P2POp(dist.isend, tensor_send_next.contiguous(), next_rank, pp_group))
    if tensor_recv_next is not None:
        ops.append(dist.P2POp(dist.irecv, tensor_recv_next, next_rank, pp_group))

    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        # Make sure the comm kernels are visible to subsequent compute.
        torch.cuda.synchronize()

    return tensor_recv_prev, tensor_recv_next


def recv_forward(tensor_shape, dtype, device) -> torch.Tensor | None:
    if mpu.is_pipeline_first_stage():
        return None
    recv_from_prev_pipeline_stage, _ = _communicate(
        tensor_send_next=None,
        tensor_send_prev=None,
        recv_from_next_pipeline_stage=False,
        recv_from_prev_pipeline_stage=True,
        tensor_shape=tensor_shape,
        dtype=dtype,
        device=device,
    )
    return recv_from_prev_pipeline_stage


def send_forward(output_tensor, tensor_shape, dtype, device) -> None:
    if mpu.is_pipeline_last_stage():
        return
    _communicate(
        tensor_send_next=output_tensor,
        tensor_send_prev=None,
        recv_from_next_pipeline_stage=False,
        recv_from_prev_pipeline_stage=False,
        tensor_shape=tensor_shape,
        dtype=dtype,
        device=device,
    )


def recv_backward(tensor_shape, dtype, device) -> torch.Tensor | None:
    if mpu.is_pipeline_last_stage():
        return None
    _, recv_from_next_pipeline_stage = _communicate(
        tensor_send_next=None,
        tensor_send_prev=None,
        recv_from_next_pipeline_stage=True,
        recv_from_prev_pipeline_stage=False,
        tensor_shape=tensor_shape,
        dtype=dtype,
        device=device,
    )
    return recv_from_next_pipeline_stage


def send_backward(input_tensor_grad, tensor_shape, dtype, device) -> None:
    if mpu.is_pipeline_first_stage():
        return
    _communicate(
        tensor_send_next=None,
        tensor_send_prev=input_tensor_grad,
        recv_from_next_pipeline_stage=False,
        recv_from_prev_pipeline_stage=False,
        tensor_shape=tensor_shape,
        dtype=dtype,
        device=device,
    )


def send_output_tensor_fwd_recv_grad_bkwd(output_tensor, tensor_shape, dtype, device) -> torch.Tensor | None:
    """Send our forward output to the next stage and receive its grad (fused)."""
    if mpu.is_pipeline_last_stage():
        return None
    _, recv_from_next_pipeline_stage = _communicate(
        tensor_send_next=output_tensor,
        tensor_send_prev=None,
        recv_from_next_pipeline_stage=True,
        recv_from_prev_pipeline_stage=False,
        tensor_shape=tensor_shape,
        dtype=dtype,
        device=device,
    )
    return recv_from_next_pipeline_stage


def send_grad_bkwd_recv_input_tensor_fwd(input_tensor_grad, tensor_shape, dtype, device) -> torch.Tensor | None:
    """Send a grad to the previous stage and receive the next forward input (fused)."""
    if mpu.is_pipeline_first_stage():
        return None
    recv_from_prev_pipeline_stage, _ = _communicate(
        tensor_send_next=None,
        tensor_send_prev=input_tensor_grad,
        recv_from_next_pipeline_stage=False,
        recv_from_prev_pipeline_stage=True,
        tensor_shape=tensor_shape,
        dtype=dtype,
        device=device,
    )
    return recv_from_prev_pipeline_stage


# --------------------------------------------------------------------------- #
# Per-micro-batch forward / backward.
# --------------------------------------------------------------------------- #
def forward_step(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    input_tensor: torch.Tensor | None,
    loss_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    num_microbatches: int,
    device: torch.device,
    *,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    pp_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run one micro-batch forward on this stage.

    Returns ``(output_tensor, loss_detached)`` where ``output_tensor`` is the
    hidden state to send onward (intermediate stages) or the loss to backprop
    from (last stage). ``loss_detached`` is the unscaled per-micro-batch loss
    for logging, only on the last stage.
    """
    input_ids, labels = batch
    input_ids = input_ids.to(device, non_blocking=True)

    model.set_input_tensor(input_tensor)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        output = model(input_ids)

    if mpu.is_pipeline_last_stage():
        labels = labels.to(device, non_blocking=True)
        loss = loss_func(output, labels)
        # Scale so the gradient accumulated over all micro-batches is the mean.
        return loss / num_microbatches, loss.detach()

    # Intermediate / first stage: hand the hidden state forward in the comm dtype.
    return output.to(pp_dtype), None


def backward_step(
    input_tensor: torch.Tensor | None,
    output_tensor: torch.Tensor,
    output_tensor_grad: torch.Tensor | None,
) -> torch.Tensor | None:
    """Backprop one micro-batch through this stage.

    ``output_tensor_grad is None`` means we are the last stage and
    ``output_tensor`` is the scalar loss (implicit grad 1.0). Otherwise we seed
    autograd with the gradient received from the next stage. The gradient w.r.t.
    ``input_tensor`` is returned for the previous stage.
    """
    if output_tensor_grad is None:
        torch.autograd.backward(output_tensor)
    else:
        torch.autograd.backward(output_tensor, grad_tensors=output_tensor_grad)

    input_tensor_grad = None
    if input_tensor is not None and input_tensor.grad is not None:
        input_tensor_grad = input_tensor.grad
    return input_tensor_grad


# --------------------------------------------------------------------------- #
# The 1F1B schedule (non-interleaved), mirroring Megatron's default.
# --------------------------------------------------------------------------- #
def forward_backward_pipelining_without_interleaving(
    *,
    model: torch.nn.Module,
    data_iterator: Iterator,
    loss_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    num_microbatches: int,
    tensor_shape: tuple[int, ...],
    device: torch.device,
    pp_dtype: torch.dtype,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    forward_only: bool = False,
) -> list[torch.Tensor]:
    """Run num_microbatches through the pipeline with the 1F1B schedule.

    Phases on stage ``p`` of ``P`` (``warmup = P - p - 1``):

    * **warmup**  — ``warmup`` forwards, filling the pipe.
    * **steady**  — alternate 1 forward + 1 backward (bounded activation memory).
    * **cooldown** — ``warmup`` backwards, draining the pipe.

    Gradients accumulate into ``model.parameters()``; the caller syncs them
    across the data-parallel group and steps the optimizer. Returns the list of
    per-micro-batch losses (non-empty only on the last stage).
    """
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    pp_rank = mpu.get_pipeline_model_parallel_rank()

    num_warmup = min(pp_size - pp_rank - 1, num_microbatches)
    num_remaining = num_microbatches - num_warmup

    input_tensors: list[torch.Tensor | None] = []
    output_tensors: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []

    # Micro-batch counters, used only to label the NVTX ranges. Forward and
    # backward run out of lockstep under 1F1B, so they are counted separately —
    # on the timeline you see "forward 3" sitting next to "backward 0".
    fwd_index = 0
    bwd_index = 0

    def _fwd(input_tensor):
        nonlocal fwd_index
        with nvtx_range(f"forward {fwd_index}"):
            fwd_index += 1
            batch = next(data_iterator)
            output_tensor, loss = forward_step(
                model,
                batch,
                input_tensor,
                loss_func,
                num_microbatches,
                device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                pp_dtype=pp_dtype,
            )
            if loss is not None:
                losses.append(loss)
            return output_tensor

    def _bwd(input_tensor, output_tensor, output_tensor_grad):
        nonlocal bwd_index
        with nvtx_range(f"backward {bwd_index}"):
            bwd_index += 1
            return backward_step(input_tensor, output_tensor, output_tensor_grad)

    # ---- warmup: forwards only -------------------------------------------- #
    with nvtx_range(f"warmup ({num_warmup} fwd)"):
        for _ in range(num_warmup):
            with nvtx_range("recv-forward"):
                input_tensor = recv_forward(tensor_shape, pp_dtype, device)
            output_tensor = _fwd(input_tensor)
            with nvtx_range("send-forward"):
                send_forward(output_tensor, tensor_shape, pp_dtype, device)
            if not forward_only:
                input_tensors.append(input_tensor)
                output_tensors.append(output_tensor)

    if num_remaining > 0:
        with nvtx_range("recv-forward"):
            input_tensor = recv_forward(tensor_shape, pp_dtype, device)

    # ---- steady state: 1 forward + 1 backward ----------------------------- #
    with nvtx_range(f"1f1b ({num_remaining} fwd+bwd)"):
        for i in range(num_remaining):
            last_iteration = i == num_remaining - 1
            output_tensor = _fwd(input_tensor)

            if forward_only:
                with nvtx_range("send-forward"):
                    send_forward(output_tensor, tensor_shape, pp_dtype, device)
                if not last_iteration:
                    with nvtx_range("recv-forward"):
                        input_tensor = recv_forward(tensor_shape, pp_dtype, device)
                continue

            with nvtx_range("send-fwd-recv-bwd"):
                output_tensor_grad = send_output_tensor_fwd_recv_grad_bkwd(
                    output_tensor, tensor_shape, pp_dtype, device
                )

            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)

            # Backprop the oldest in-flight micro-batch (1F1B keeps memory bounded).
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)
            input_tensor_grad = _bwd(input_tensor, output_tensor, output_tensor_grad)

            if last_iteration:
                input_tensor = None
                with nvtx_range("send-backward"):
                    send_backward(input_tensor_grad, tensor_shape, pp_dtype, device)
            else:
                with nvtx_range("send-bwd-recv-fwd"):
                    input_tensor = send_grad_bkwd_recv_input_tensor_fwd(
                        input_tensor_grad, tensor_shape, pp_dtype, device
                    )

    # ---- cooldown: backwards only ----------------------------------------- #
    if not forward_only:
        with nvtx_range(f"cooldown ({num_warmup} bwd)"):
            for _ in range(num_warmup):
                input_tensor = input_tensors.pop(0)
                output_tensor = output_tensors.pop(0)
                with nvtx_range("recv-backward"):
                    output_tensor_grad = recv_backward(tensor_shape, pp_dtype, device)
                input_tensor_grad = _bwd(input_tensor, output_tensor, output_tensor_grad)
                with nvtx_range("send-backward"):
                    send_backward(input_tensor_grad, tensor_shape, pp_dtype, device)

    return losses
