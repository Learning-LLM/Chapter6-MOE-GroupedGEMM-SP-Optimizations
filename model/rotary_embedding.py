"""Rotary positional embeddings (RoPE).

RoPE encodes absolute positions by rotating pairs of features in Q and K
by an angle proportional to the token's position. The dot product
between a query at position ``m`` and a key at position ``n`` then
depends only on the relative offset ``m - n`` (plus the content of the
two vectors), giving us "relative positional information for free."

This module precomputes the ``cos`` / ``sin`` lookup tables once and
exposes a free function ``apply_rotary_emb`` to be applied to Q and K
inside attention.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """For ``x = [x1 | x2]`` along the last dim, return ``[-x2 | x1]``.

    Combined with ``x * cos + rotate_half(x) * sin`` this implements the
    2-D rotation applied to every (x[i], x[i + d/2]) feature pair.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate the last dim of ``x`` by the per-position angles in ``cos``/``sin``.

    Args:
        x: Tensor of shape ``(B, H, S, Dh)`` (Q or K after head split).
        cos: Tensor of shape ``(S, Dh)`` (or broadcastable to ``x``).
        sin: Same shape as ``cos``.

    Returns:
        Rotated tensor of the same shape as ``x``.
    """
    return x * cos + _rotate_half(x) * sin


class RotaryEmbedding(nn.Module):
    """Precomputes (cos, sin) tables of shape ``(max_seq_len, d_head)``.

    The frequency for the i-th pair is ``theta^(-2i/d_head)``. Following
    the LLaMA / HF convention, the ``cos``/``sin`` tables duplicate each
    frequency across the two halves of the last dimension so that the
    ``rotate_half`` trick implements the per-pair 2-D rotation in a
    single elementwise multiply.
    """

    def __init__(
        self,
        d_head: int,
        max_seq_len: int,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError(f"RoPE requires even d_head, got {d_head}")
        self.d_head = d_head
        self.max_seq_len = max_seq_len
        self.theta = theta

        half = d_head // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        emb = torch.cat((angles, angles), dim=-1)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]
