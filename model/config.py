"""Configuration for the transformer model (V6: TP + SP + pipeline + MoE).

MoE now composes with sequence parallelism: the :class:`~model.moe.moe_layer.MoELayer`
all-gathers the sequence shards so the experts see whole tokens (see its module
docstring), so ``sequence_parallel`` and ``num_moe_experts`` can be set together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import parallel_state as mpu

# Kept here rather than imported from model.moe.segment_sum: model.moe's
# __init__ pulls in experts, which imports this module, so reaching the other
# way would close an import cycle.
SEGMENT_SUM_BACKENDS = ("torch", "triton_split", "triton_atomic")


def padded_vocab_size(vocab_size: int, tensor_model_parallel_size: int) -> int:
    """Round vocab up so column-parallel lm_head shards evenly across TP ranks."""
    if tensor_model_parallel_size <= 1:
        return vocab_size
    return math.ceil(vocab_size / tensor_model_parallel_size) * tensor_model_parallel_size


@dataclass
class TransformerConfig:
    vocab_size: int = 10000
    max_seq_len: int = 512
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    pad_token_id: int = 0
    rope_theta: float = 10000.0
    init_std: float = 0.02
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    sequence_parallel: bool = False

    # --- Mixture of experts (no expert parallelism in this chapter) --------- #
    # When ``num_moe_experts`` is None the model is dense (the original MLP).
    num_moe_experts: int | None = None
    moe_router_topk: int = 2
    # Hidden size of each expert's FFN. Defaults to ``d_ff`` (set in __post_init__).
    moe_ffn_hidden_size: int | None = None
    moe_router_score_function: str = "softmax"  # "softmax" or "sigmoid"
    moe_router_pre_softmax: bool = False
    moe_aux_loss_coeff: float = 1e-2
    moe_z_loss_coeff: float | None = None
    # Run the whole expert bank as two grouped GEMMs instead of a Python loop
    # over per-expert MLPs. Same math, far fewer kernel launches.
    moe_grouped_gemm: bool = False
    # Which sorted-segment sum backs the per-expert bias gradient. The default
    # is the Triton kernel in model/moe/segment_sum.py that keeps a fixed
    # reduction order (~37x faster than "torch", and bitwise reproducible,
    # unlike "triton_atomic"); it falls back to "torch" wherever Triton cannot
    # run. Only consulted when moe_grouped_gemm is on.
    moe_segment_sum_backend: str = "triton_split"
    # Run the router, the TP routing sync and dispatch/combine through
    # torch.compile, fusing ~60 tiny kernels per layer into a handful.
    moe_compile_routing: bool = False
    # 1 -> every layer is MoE; N -> every Nth layer is MoE (the rest stay dense).
    moe_layer_freq: int = 1

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        pp = self.pipeline_model_parallel_size
        if pp < 1:
            raise ValueError("pipeline_model_parallel_size must be >= 1")
        if self.num_layers % pp != 0:
            raise ValueError(
                f"num_layers ({self.num_layers}) must be divisible by "
                f"pipeline_model_parallel_size ({pp})"
            )
        if self.d_head % 2 != 0:
            raise ValueError(
                f"RoPE requires even d_head; d_model/num_heads = {self.d_head}"
            )
        tp = self.tensor_model_parallel_size
        if tp < 1:
            raise ValueError("tensor_model_parallel_size must be >= 1")
        if self.d_model % tp != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by tensor_model_parallel_size ({tp})"
            )
        if self.num_heads % tp != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"tensor_model_parallel_size ({tp})"
            )
        if self.d_ff % tp != 0:
            raise ValueError(
                f"d_ff ({self.d_ff}) must be divisible by tensor_model_parallel_size ({tp})"
            )
        padded = padded_vocab_size(self.vocab_size, tp)
        if padded != self.vocab_size:
            self.vocab_size = padded
        elif self.vocab_size % tp != 0:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be divisible by "
                f"tensor_model_parallel_size ({tp})"
            )

        if self.num_moe_experts is not None:
            if self.num_moe_experts < 1:
                raise ValueError("num_moe_experts must be >= 1 (or None for a dense model)")
            if self.moe_ffn_hidden_size is None:
                self.moe_ffn_hidden_size = self.d_ff
            if not 1 <= self.moe_router_topk <= self.num_moe_experts:
                raise ValueError(
                    f"moe_router_topk ({self.moe_router_topk}) must be in "
                    f"[1, num_moe_experts ({self.num_moe_experts})]"
                )
            if self.moe_ffn_hidden_size % tp != 0:
                raise ValueError(
                    f"moe_ffn_hidden_size ({self.moe_ffn_hidden_size}) must be divisible "
                    f"by tensor_model_parallel_size ({tp})"
                )
            if self.moe_layer_freq < 1:
                raise ValueError("moe_layer_freq must be >= 1")
            if self.moe_segment_sum_backend not in SEGMENT_SUM_BACKENDS:
                raise ValueError(
                    f"moe_segment_sum_backend ({self.moe_segment_sum_backend!r}) "
                    f"must be one of {SEGMENT_SUM_BACKENDS}"
                )

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads

    @property
    def num_heads_per_partition(self) -> int:
        tp = mpu.get_tensor_model_parallel_world_size()
        return self.num_heads // tp

    @property
    def d_model_per_partition(self) -> int:
        tp = mpu.get_tensor_model_parallel_world_size()
        return self.d_model // tp

    @property
    def sequence_parallel_enabled(self) -> bool:
        return mpu.sequence_parallel_is_enabled()

    @property
    def num_layers_per_stage(self) -> int:
        """Transformer blocks built on the current pipeline stage."""
        pp = mpu.get_pipeline_model_parallel_world_size()
        return self.num_layers // pp

    def is_moe_layer(self, global_layer_idx: int) -> bool:
        """Whether the layer at ``global_layer_idx`` (0-based) uses experts."""
        if self.num_moe_experts is None:
            return False
        return global_layer_idx % self.moe_layer_freq == 0
