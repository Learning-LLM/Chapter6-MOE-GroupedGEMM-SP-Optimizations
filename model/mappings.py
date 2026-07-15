"""Collective communication helpers for tensor and sequence parallelism.

Adapted from ``megatron/core/tensor_parallel/mappings.py``. Autograd
functions encode the forward/backward communication pattern so backward
passes stay consistent without hand-written grad hooks.

Tensor layout in this codebase is ``(batch, seq, hidden)``. Sequence-parallel
ops transpose to ``(seq, batch, hidden)`` internally because Megatron splits
along the first dimension.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import parallel_state as mpu


def _get_tp_group(group):
    if group is not None:
        return group
    if mpu.model_parallel_is_initialized():
        return mpu.get_tensor_model_parallel_group()
    return None


def _divide(n: int, m: int) -> int:
    if n % m != 0:
        raise ValueError(f"{n} is not divisible by {m}")
    return n // m


def split_tensor_along_last_dim(
    tensor: torch.Tensor, num_partitions: int
) -> tuple[torch.Tensor, ...]:
    last_dim_size = _divide(tensor.size(-1), num_partitions)
    return tuple(tensor.split(last_dim_size, dim=-1))


def _reduce(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    dist.all_reduce(input_, group=group)
    return input_


def _split_along_last_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    parts = split_tensor_along_last_dim(input_, group.size())
    return parts[group.rank()].contiguous()


def _gather_along_last_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    world_size = group.size()
    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size
    output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
    dist.all_gather_into_tensor(output, input_.contiguous(), group=group)
    chunks = output.chunk(world_size, dim=0)
    return torch.cat(chunks, dim=-1).contiguous()


def _split_along_first_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    dim_size = input_.size(0)
    local_size = _divide(dim_size, group.size())
    start = group.rank() * local_size
    return input_[start : start + local_size].contiguous()


def _gather_along_first_dim(input_: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    if group.size() == 1:
        return input_
    world_size = group.size()
    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size
    output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
    dist.all_gather_into_tensor(output, input_.contiguous(), group=group)
    return output


def _reduce_scatter_along_first_dim(
    input_: torch.Tensor, group: dist.ProcessGroup
) -> torch.Tensor:
    if group.size() == 1:
        return input_
    dim_size = list(input_.size())
    assert dim_size[0] % group.size() == 0
    dim_size[0] = dim_size[0] // group.size()
    output = torch.empty(dim_size, dtype=input_.dtype, device=input_.device)
    dist.reduce_scatter_tensor(output, input_.contiguous(), group=group)
    return output


def _to_seq_first(x: torch.Tensor) -> torch.Tensor:
    """(batch, seq, hidden) -> (seq, batch, hidden)."""
    return x.transpose(0, 1).contiguous()


def _from_seq_first(x: torch.Tensor) -> torch.Tensor:
    """(seq, batch, hidden) -> (batch, seq, hidden)."""
    return x.transpose(0, 1).contiguous()


class _CopyToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce(grad_output, ctx.group), None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        return _reduce(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class _ScatterToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _split_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_last_dim(grad_output, ctx.group), None


class _GatherFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _gather_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        return _split_along_last_dim(grad_output, ctx.group), None


class _ScatterToSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _from_seq_first(_split_along_first_dim(_to_seq_first(input_), group))

    @staticmethod
    def backward(ctx, grad_output):
        gathered = _from_seq_first(
            _gather_along_first_dim(_to_seq_first(grad_output), ctx.group)
        )
        return gathered, None


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group, tensor_parallel_output_grad: bool):
        ctx.group = group
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        return _from_seq_first(
            _gather_along_first_dim(_to_seq_first(input_), group)
        )

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.tensor_parallel_output_grad:
            scattered = _from_seq_first(
                _reduce_scatter_along_first_dim(_to_seq_first(grad_output), ctx.group)
            )
        else:
            scattered = _from_seq_first(
                _split_along_first_dim(_to_seq_first(grad_output), ctx.group)
            )
        return scattered, None, None


class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return _from_seq_first(
            _reduce_scatter_along_first_dim(_to_seq_first(input_), group)
        )

    @staticmethod
    def backward(ctx, grad_output):
        gathered = _from_seq_first(
            _gather_along_first_dim(_to_seq_first(grad_output), ctx.group)
        )
        return gathered, None


def copy_to_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _CopyToModelParallelRegion.apply(input_, group)


def reduce_from_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ReduceFromModelParallelRegion.apply(input_, group)


def scatter_to_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ScatterToModelParallelRegion.apply(input_, group)


def gather_from_tensor_model_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _GatherFromModelParallelRegion.apply(input_, group)


def scatter_to_sequence_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ScatterToSequenceParallelRegion.apply(input_, group)


def gather_from_sequence_parallel_region(
    input_,
    tensor_parallel_output_grad: bool = True,
    group=None,
):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _GatherFromSequenceParallelRegion.apply(
        input_, group, tensor_parallel_output_grad
    )


def reduce_scatter_to_sequence_parallel_region(input_, group=None):
    group = _get_tp_group(group)
    if group is None or group.size() == 1:
        return input_
    return _ReduceScatterToSequenceParallelRegion.apply(input_, group)
