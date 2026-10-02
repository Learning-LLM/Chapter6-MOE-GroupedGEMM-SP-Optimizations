"""The experts: a bank of independent MLPs, run one at a time.

Each expert is an ordinary feed-forward network, tensor-parallel-sharded exactly
like the dense :class:`~model.mlp.MLP` (column-parallel ``fc1`` → activation →
row-parallel ``fc2``). Because we do **not** use expert parallelism in this
chapter, every rank holds *all* experts; the token dispatcher hands each expert
the (already permuted) block of tokens routed to it and we loop over them.

This is the ``SequentialMLP`` strategy from
``megatron/core/transformer/moe/experts.py`` — simple and exact, at the cost of
a Python loop over experts (no grouped GEMM).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import TransformerConfig
from ..nvtx import nvtx_range
from ..tp_layers import ColumnParallelLinear, RowParallelLinear


class ExpertMLP(nn.Module):
    """A single expert: a 2-layer MLP sharded across the tensor-parallel group."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        ffn = config.moe_ffn_hidden_size
        # sequence_parallel=False: experts always operate on a plain (tokens,
        # hidden) block, so fc2 reduces partial sums across TP with a plain
        # all-reduce (sequence parallelism is handled outside the experts).
        self.fc1 = ColumnParallelLinear(config.d_model, ffn, bias=True, sequence_parallel=False)
        self.fc2 = RowParallelLinear(
            ffn, config.d_model, bias=True, input_is_parallel=True, sequence_parallel=False
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Experts(nn.Module):
    """A bank of ``num_experts`` :class:`ExpertMLP`s executed sequentially."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.num_experts = config.num_moe_experts
        self.local_experts = nn.ModuleList(
            [ExpertMLP(config) for _ in range(self.num_experts)]
        )

    def forward(
        self, permuted_tokens: torch.Tensor, tokens_per_expert: torch.Tensor
    ) -> torch.Tensor:
        """Run each expert on its slice of the permuted tokens.
        e.g tokens_per_expert = [2, 3] (2 tokens for expert 0, 3 tokens for expert 1)
        permuted_tokens = [5,hidden_size] dimension tensor

        expert 0 will process first 2 tokens 
        expert 1 will process next 3 tokens 

        NOTE : The tokens are already permuted by the token dispatcher before they arrive here. 

        return [expert 0 output, expert 1 output]
        

        Args:
            permuted_tokens: ``(num_routed_tokens, hidden)``, grouped by expert.
            tokens_per_expert: ``(num_experts,)`` rows owned by each expert, in
                order — i.e. the split sizes of ``permuted_tokens``.
        """
        # .tolist() is a device->host copy, so it blocks until the router's
        # kernels retire: on a timeline this range absorbs the routing work.
        with nvtx_range("tokens-per-expert sync"):
            counts = tokens_per_expert.tolist()
        outputs = []
        offset = 0
        for i, (expert, count) in enumerate(zip(self.local_experts, counts)):
            # The token count is in the label so expert imbalance (the thing the
            # aux loss fights) is visible straight off the timeline.
            with nvtx_range(f"expert {i} ({count} tokens)"):
                chunk = permuted_tokens[offset : offset + count]
                outputs.append(expert(chunk))
            offset += count
        with nvtx_range("concat expert outputs"):
            return torch.cat(outputs, dim=0)
