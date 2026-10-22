"""The token dispatcher: reorder tokens so each expert gets a dense matmul.

A router produces a *scattered* assignment — token 0 might go to experts {2, 5},
token 1 to {2, 7}, etc. The experts, though, want a contiguous block of "all my
tokens" to run a single matmul. The dispatcher bridges the two:

* ``dispatch``  — flatten ``(batch, seq, hidden)`` to ``(tokens, hidden)``,
  replicate each token once per selected expert, and sort by expert so the
  experts can ``split`` the result into per-expert chunks.
* ``combine``   — scatter the expert outputs back to their original token
  positions, weighting each by the router probability and summing a token's
  top-k contributions.

In a full Megatron run this is also where the cross-device **All-to-All** (expert
parallelism) lives. We deliberately leave that out — this is a purely *local*
dispatcher — and add it in the next chapter.

With ``compiled=True`` both halves run as ``torch.compile``'d graphs (see
:func:`~model.moe.moe_utils.permute_indexed`); the result is the same.
"""

from __future__ import annotations

import torch

from .moe_utils import (
    compiled_permute_indexed,
    compiled_unpermute_indexed,
    permute,
    unpermute,
)


class MoETokenDispatcher:
    """Local (no expert-parallel) permute/unpermute around the experts."""

    def __init__(self, num_experts: int, topk: int, compiled: bool = False) -> None:
        self.num_experts = num_experts
        self.topk = topk
        self.compiled = compiled
        # Saved between dispatch() and combine() for one forward pass.
        self._routing_map: torch.Tensor | None = None
        self._probs: torch.Tensor | None = None
        self._permuted_probs: torch.Tensor | None = None
        self._sorted_indices: torch.Tensor | None = None
        self._restore_shape: torch.Size | None = None

    def dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Permute ``(num_tokens, hidden)`` tokens into expert-contiguous order.

        Returns ``(permuted_tokens, tokens_per_expert)`` where
        ``tokens_per_expert[i]`` is how many rows expert ``i`` owns (the split
        sizes the :class:`~model.moe.experts.Experts` loop consumes).
        """
        self._restore_shape = hidden_states.shape
        num_out_tokens = hidden_states.shape[0] * self.topk

        if self.compiled:
            permuted_tokens, self._permuted_probs, self._sorted_indices, tokens_per_expert = (
                compiled_permute_indexed(hidden_states, probs, routing_map, num_out_tokens)
            )
            return permuted_tokens, tokens_per_expert

        self._routing_map = routing_map
        self._probs = probs
        tokens_per_expert = routing_map.sum(dim=0)
        permuted_tokens, sorted_indices = permute(
            hidden_states, routing_map, num_out_tokens=num_out_tokens
        )
        self._sorted_indices = sorted_indices
        return permuted_tokens, tokens_per_expert

    def combine(self, expert_output: torch.Tensor) -> torch.Tensor:
        """Scatter expert outputs back to token order, weighted by router probs."""
        if self.compiled:
            output = compiled_unpermute_indexed(
                expert_output,
                self._permuted_probs,
                self._sorted_indices,
                self._restore_shape[0],
            )
        else:
            output = unpermute(
                expert_output,
                self._sorted_indices,
                restore_shape=self._restore_shape,
                probs=self._probs,
                routing_map=self._routing_map,
            )
        self._routing_map = self._probs = self._permuted_probs = None
        self._sorted_indices = self._restore_shape = None
        return output
