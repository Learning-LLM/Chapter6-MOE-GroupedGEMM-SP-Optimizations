"""Tensor-parallel position-wise feed-forward network."""

import torch
import torch.nn as nn

from . import parallel_state as mpu
from .mappings import gather_from_sequence_parallel_region
from .random import tensor_model_parallel_rng
from .tp_layers import ColumnParallelLinear, RowParallelLinear


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = ColumnParallelLinear(d_model, d_ff, bias=True)
        # With sequence parallelism the fc2 (row-parallel) reduce-scatters its
        # output back to a sequence shard instead of all-reducing; leaving the
        # default lets it follow the global SP setting (mirrors attention.out_proj).
        self.fc2 = RowParallelLinear(
            d_ff,
            d_model,
            bias=True,
            input_is_parallel=True,
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.sequence_parallel = mpu.sequence_parallel_is_enabled()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Under sequence parallelism the input is a sequence shard. The
        # column-parallel fc1 needs every token, so all-gather along the sequence
        # first (same pattern as MultiHeadAttention). fc2 reduce-scatters back to a
        # shard, keeping the region between blocks sequence-parallel.
        if self.sequence_parallel:
            x = gather_from_sequence_parallel_region(x)
        x = self.fc1(x)
        x = self.act(x)
        # fc1 output is the column-parallel (split ``d_ff``) hidden state: use the
        # tp-rank-offset RNG so the dropout mask over the full d_ff is i.i.d.
        with tensor_model_parallel_rng():
            x = self.dropout(x)
        x = self.fc2(x)
        # After fc2 the activation is outside the tensor-parallel region (all-reduced
        # to a replicated tensor, or reduce-scattered to a sequence shard under SP),
        # so this dropout stays on the default (TP-group-shared) RNG — matching
        # attention.resid_dropout.
        x = self.dropout(x)
        return x
