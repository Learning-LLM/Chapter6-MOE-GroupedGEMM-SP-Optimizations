"""A single pre-norm transformer block with TP, optional SP, and optional MoE."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .config import TransformerConfig
from .mlp import MLP
from .moe import MoELayer
from .nvtx import nvtx_range
from .tp_layers import SequenceParallelLayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig, *, is_moe: bool = False) -> None:
        super().__init__()
        self.norm1 = SequenceParallelLayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config.d_model, config.num_heads, dropout=config.dropout)
        self.norm2 = SequenceParallelLayerNorm(config.d_model)
        # The MoE layer is a drop-in replacement for the dense MLP: same input
        # and output shape, so only the feed-forward sublayer changes.
        self.mlp = MoELayer(config) if is_moe else MLP(config.d_model, config.d_ff, dropout=config.dropout)
        self._mlp_nvtx_name = "moe-layer" if is_moe else "mlp"

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with nvtx_range("attention"):
            x = x + self.attn(self.norm1(x), cos=cos, sin=sin, attn_mask=attn_mask)
        with nvtx_range(self._mlp_nvtx_name):
            x = x + self.mlp(self.norm2(x))
        return x
