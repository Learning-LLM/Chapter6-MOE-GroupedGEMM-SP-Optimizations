"""Multi-head self-attention with RoPE and Megatron-style tensor parallelism."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import parallel_state as mpu
from .mappings import gather_from_sequence_parallel_region
from .nvtx import nvtx_range
from .random import tensor_model_parallel_rng
from .rotary_embedding import apply_rotary_emb
from .tp_layers import ColumnParallelLinear, RowParallelLinear


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        *,
        sequence_parallel: bool | None = None,
    ) -> None:
        super().__init__()
        tp = mpu.get_tensor_model_parallel_world_size()
        if d_model % tp != 0 or num_heads % tp != 0:
            raise ValueError("d_model and num_heads must be divisible by TP world size")

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_heads_per_partition = num_heads // tp
        self.d_head = d_model // num_heads
        self.sequence_parallel = (
            mpu.sequence_parallel_is_enabled()
            if sequence_parallel is None
            else sequence_parallel
        )

        self.q_proj = ColumnParallelLinear(d_model, d_model, bias=True)
        self.k_proj = ColumnParallelLinear(d_model, d_model, bias=True)
        self.v_proj = ColumnParallelLinear(d_model, d_model, bias=True)
        self.out_proj = RowParallelLinear(
            d_model, d_model, bias=True, input_is_parallel=True
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads_per_partition, self.d_head)
        return x.transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.num_heads_per_partition * self.d_head)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Self-attention on ``x`` of shape ``(batch, seq, d_model)`` or a sequence shard."""
        if self.sequence_parallel:
            with nvtx_range("sp-all-gather"):
                x = gather_from_sequence_parallel_region(x)

        with nvtx_range("qkv-proj"):
            q = self._split_heads(self.q_proj(x))
            k = self._split_heads(self.k_proj(x))
            v = self._split_heads(self.v_proj(x))

        with nvtx_range("rope"):
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        with nvtx_range("qk-scores"):
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
            if attn_mask is not None:
                scores = scores + attn_mask

        with nvtx_range("softmax+dropout"):
            attn = F.softmax(scores, dim=-1)
            # attn is over this rank's *own* heads (num_heads_per_partition), a
            # tensor-parallel region: fork to the tp-rank-offset RNG so the mask over
            # the full head set is i.i.d. rather than the same pattern on every rank.
            # p == 0 draws nothing, so skip the fork: swapping generator states is
            # a host-side read of the CUDA RNG, which a CUDA graph capture forbids.
            if self.attn_dropout.p > 0:
                with tensor_model_parallel_rng():
                    attn = self.attn_dropout(attn)

        with nvtx_range("attn-v"):
            context = torch.matmul(attn, v)
        with nvtx_range("out-proj"):
            out = self.out_proj(self._merge_heads(context))
        # out_proj (row-parallel) all-reduces -> replicated output, so this
        # dropout stays on the default RNG to stay identical across the TP group.
        out = self.resid_dropout(out)
        return out
