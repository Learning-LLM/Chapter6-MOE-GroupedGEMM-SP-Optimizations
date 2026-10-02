"""Decoder-only transformer with RoPE, tensor, sequence, and pipeline parallelism.

The model is **sharded along its depth** across pipeline stages. Each stage owns
``config.num_layers_per_stage`` contiguous transformer blocks. Only the **first**
stage holds the token embedding (``pre_process``); only the **last** stage holds
the final norm and LM head (``post_process``). Intermediate stages receive a
hidden state from the previous stage and emit one to the next.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import parallel_state as mpu
from .config import TransformerConfig
from .mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from .nvtx import nvtx_range
from .rotary_embedding import RotaryEmbedding
from .tp_layers import ColumnParallelLinear, SequenceParallelLayerNorm
from .transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        pre_process: bool | None = None,
        post_process: bool | None = None,
    ) -> None:
        super().__init__()
        self.config = config

        # Which pipeline stage are we? First stage embeds tokens, last produces logits.
        if pre_process is None:
            pre_process = mpu.is_pipeline_first_stage()
        if post_process is None:
            post_process = mpu.is_pipeline_last_stage()
        self.pre_process = pre_process
        self.post_process = post_process

        # Hidden state received from the previous pipeline stage (set each step).
        self.input_tensor: torch.Tensor | None = None

        # RoPE tables are cheap and needed on every stage (for attention).
        self.rotary = RotaryEmbedding(
            d_head=config.d_head,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        if self.pre_process:
            self.token_embedding = nn.Embedding(
                config.vocab_size, config.d_model, padding_idx=config.pad_token_id
            )
            self.embed_dropout = nn.Dropout(config.dropout)

        # This stage owns a contiguous slice of the global layer stack; offset by
        # the pipeline rank so MoE-layer placement (config.is_moe_layer) is
        # computed against the *global* layer index.
        layer_offset = mpu.get_pipeline_model_parallel_rank() * config.num_layers_per_stage
        # Kept for profiling labels, so a range reads "layer 5" (global index)
        # rather than "layer 1" (this stage's index).
        self.layer_offset = layer_offset
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config,
                    is_moe=config.is_moe_layer(layer_offset + i),
                )
                for i in range(config.num_layers_per_stage)
            ]
        )

        if self.post_process:
            self.final_norm = SequenceParallelLayerNorm(config.d_model)
            self.lm_head = ColumnParallelLinear(
                config.d_model,
                config.vocab_size,
                bias=False,
                gather_output=True,
            )

        self.apply(self._init_weights)

    def set_input_tensor(self, input_tensor: torch.Tensor | None) -> None:
        """Stash the hidden state received from the previous pipeline stage.

        The pipeline schedule calls this before ``forward()`` on every
        non-first stage; the tensor becomes the block stack's input.
        """
        self.input_tensor = input_tensor

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask.unsqueeze(0).unsqueeze(0)

    def _maybe_shard_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.sequence_parallel_enabled:
            # Replicated embedding output — split, do not sum across TP ranks.
            return scatter_to_sequence_parallel_region(x)
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run this stage's slice of the model.

        * First stage: embed ``input_ids`` (and optionally scatter the sequence).
        * Other stages: start from ``self.input_tensor`` (received over p2p).

        ``input_ids`` is passed to every stage but only used for the embedding
        (first stage) and for deriving ``seq_len`` / device / the causal mask.
        """
        batch, seq_len = input_ids.shape
        device = input_ids.device

        if self.pre_process:
            with nvtx_range("embedding"):
                x = self.token_embedding(input_ids)
                x = self.embed_dropout(x)
                x = self._maybe_shard_sequence(x)
        else:
            assert self.input_tensor is not None, "non-first stage needs set_input_tensor()"
            x = self.input_tensor

        with nvtx_range("rotary+mask"):
            cos, sin = self.rotary(seq_len)

            attn_mask = self._causal_mask(seq_len, device)
            if attention_mask is not None:
                key_padding = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2)
                key_padding = key_padding.masked_fill(key_padding.bool(), float("-inf"))
                attn_mask = attn_mask + key_padding

        for i, block in enumerate(self.blocks):
            with nvtx_range(f"layer {self.layer_offset + i}"):
                x = block(x, cos=cos, sin=sin, attn_mask=attn_mask)

        if not self.post_process:
            # Hand the hidden state to the next pipeline stage.
            return x

        with nvtx_range("final-norm"):
            x = self.final_norm(x)
            if self.config.sequence_parallel_enabled:
                x = gather_from_sequence_parallel_region(x)
        with nvtx_range("lm-head"):
            logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Greedy / top-k sampling (single-process or TP rank 0 with gathered logits)."""
        self.eval()
        for _ in range(max_new_tokens):
            ids = input_ids[:, -self.config.max_seq_len :]
            logits = self.forward(ids)[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, k=top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.pre_process:
            n -= self.token_embedding.weight.numel()
        return n

    def parameters_for_sequence_parallel_allreduce(self):
        """Replicated params (LayerNorm) need a TP all-reduce when SP is on."""
        for module in self.modules():
            if isinstance(module, SequenceParallelLayerNorm):
                for param in module.parameters():
                    if param.requires_grad:
                        yield param
