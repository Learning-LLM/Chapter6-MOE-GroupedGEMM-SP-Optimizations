"""Megatron-style column- and row-parallel linear layers."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import parallel_state as mpu
from .mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_tensor_model_parallel_region,
)
from .random import tensor_model_parallel_rng


def _tp_world_size() -> int:
    return mpu.get_tensor_model_parallel_world_size()


def _tp_rank() -> int:
    return mpu.get_tensor_model_parallel_rank()


class ColumnParallelLinear(nn.Module):
    """Linear layer with the weight matrix split along its output dimension.

    ``Y = X @ A^T + b`` where ``A = [A_1 | A_2 | ... | A_p]`` and each rank
    owns one ``A_i``. When ``gather_output=False`` (the usual case inside a
    block), every rank keeps its slice ``Y_i = X @ A_i^T``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        gather_output: bool = False,
        sequence_parallel: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gather_output = gather_output
        if sequence_parallel is None:
            sequence_parallel = mpu.sequence_parallel_is_enabled()
        self.sequence_parallel = sequence_parallel and _tp_world_size() > 1

        world_size = _tp_world_size()
        if out_features % world_size != 0:
            raise ValueError(
                f"out_features ({out_features}) must be divisible by "
                f"tensor parallel world size ({world_size})"
            )
        self.out_features_per_partition = out_features // world_size

        self.weight = nn.Parameter(
            torch.empty(self.out_features_per_partition, in_features)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features_per_partition))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Both weight and bias are sharded along the output dim, so each rank
        # owns a distinct slice: draw them from the tp-rank-offset RNG so the
        # concatenated (full) tensor is a single i.i.d. init, not a tiled block.
        with tensor_model_parallel_rng():
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            if self.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sequence_parallel or _tp_world_size() == 1:
            input_parallel = x
        else:
            input_parallel = copy_to_tensor_model_parallel_region(x)

        out = F.linear(input_parallel, self.weight, self.bias)
        if self.gather_output:
            out = gather_from_tensor_model_parallel_region(out)
        return out


class RowParallelLinear(nn.Module):
    """Linear layer with the weight matrix split along its input dimension.

    Each rank computes a partial matmul; outputs are all-reduced (or
    reduce-scattered when ``sequence_parallel`` is enabled).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        input_is_parallel: bool = True,
        sequence_parallel: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.input_is_parallel = input_is_parallel
        if sequence_parallel is None:
            sequence_parallel = mpu.sequence_parallel_is_enabled()
        self.sequence_parallel = sequence_parallel and _tp_world_size() > 1

        if self.sequence_parallel and not self.input_is_parallel:
            raise RuntimeError(
                "sequence_parallel requires input_is_parallel=True on RowParallelLinear"
            )

        world_size = _tp_world_size()
        if in_features % world_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by "
                f"tensor parallel world size ({world_size})"
            )
        self.in_features_per_partition = in_features // world_size

        self.weight = nn.Parameter(
            torch.empty(out_features, self.in_features_per_partition)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # The weight is sharded along the input dim -> fork so each rank's slice
        # differs. The bias is *replicated* (full ``out_features``), so it is
        # initialized on the default stream to stay identical across the TP group.
        with tensor_model_parallel_rng():
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_is_parallel:
            input_parallel = x
        else:
            input_parallel = scatter_to_tensor_model_parallel_region(x)

        out = F.linear(input_parallel, self.weight, None)

        if self.sequence_parallel:
            out = reduce_scatter_to_sequence_parallel_region(out)
        else:
            out = reduce_from_tensor_model_parallel_region(out)

        if self.bias is not None:
            out = out + self.bias
        return out


class SequenceParallelLayerNorm(nn.LayerNorm):
    """LayerNorm on a sequence shard; weights are replicated across TP ranks."""

    def __init__(self, normalized_shape: int, *, eps: float = 1e-5) -> None:
        super().__init__(normalized_shape, eps=eps)
        self.sequence_parallel = mpu.sequence_parallel_is_enabled()
