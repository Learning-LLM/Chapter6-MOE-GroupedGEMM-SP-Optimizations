"""Helper ops for the mixture-of-experts layer.

Everything here is **expert-parallel-free**: tokens are permuted, run through the
experts, and unpermuted entirely on the local rank. The pieces are:

* ``topk_routing_with_score_function`` — turn router logits into a per-token
  top-k expert assignment (``routing_map``) and the matching combine weights
  (``probs``).
* ``permute`` / ``unpermute`` — gather the tokens routed to each expert into one
  contiguous block (so each expert sees a dense matmul) and scatter the expert
  outputs back, weighted by the router probabilities.
* ``switch_load_balancing_loss_func`` / ``z_loss_func`` — the auxiliary losses
  that keep the router from collapsing onto a few experts.
* ``MoEAuxLossAutoScaler`` — the trick that lets the aux loss train the router
  *without* being added to the scalar training loss (see below).

Adapted (and heavily trimmed) from
``megatron/core/transformer/moe/moe_utils.py``.
"""

from __future__ import annotations

import torch

# --------------------------------------------------------------------------- #
# Aux-loss logging tracker.
#
# The aux loss does not flow through the scalar training loss (its gradient is
# injected by MoEAuxLossAutoScaler below). We still want to *see* it, so each
# MoE layer records its (detached) value here and the trainer drains the list
# once per step for logging.
# --------------------------------------------------------------------------- #
_AUX_LOSS_VALUES: list[torch.Tensor] = []


def save_aux_loss_for_logging(value: torch.Tensor) -> None:
    _AUX_LOSS_VALUES.append(value.detach())


def collect_aux_losses_for_logging() -> list[torch.Tensor]:
    values = list(_AUX_LOSS_VALUES)
    _AUX_LOSS_VALUES.clear()
    return values


def topk_routing_with_score_function(
    logits: torch.Tensor,
    topk: int,
    *,
    use_pre_softmax: bool = False,
    score_function: str = "softmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the top-k experts per token and compute their combine weights.

    Args:
        logits: ``(num_tokens, num_experts)`` raw router scores.
        topk: number of experts each token is routed to.
        use_pre_softmax: softmax over *all* experts before top-k (vs. softmax
            over only the top-k logits, the Switch-Transformer default).
        score_function: ``"softmax"`` or ``"sigmoid"``.

    Returns:
        ``(routing_probs, routing_map)`` both shaped ``(num_tokens, num_experts)``.
        ``routing_probs`` is a sparse tensor of combine weights (0 for unselected
        experts); ``routing_map`` is the boolean selection mask.
    """
    num_tokens, num_experts = logits.shape

    if score_function == "softmax":
        if use_pre_softmax:
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            probs, top_indices = torch.topk(scores, k=topk, dim=1)
        else:
            top_scores, top_indices = torch.topk(logits, k=topk, dim=1)
            probs = torch.softmax(top_scores, dim=-1, dtype=torch.float32).type_as(logits)
    elif score_function == "sigmoid":
        scores = torch.sigmoid(logits.float())
        top_scores, top_indices = torch.topk(scores, k=topk, dim=1)
        if topk > 1:
            probs = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            probs = top_scores
        probs = probs.type_as(logits)
    else:
        raise ValueError(f"Unknown score_function: {score_function!r}")

    # Scatter the dense (num_tokens, topk) results into sparse (num_tokens,
    # num_experts) tensors so downstream ops can index per expert.
    routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
    routing_map = torch.zeros_like(logits, dtype=torch.int).scatter(1, top_indices, 1).bool()
    return routing_probs, routing_map


def compute_aux_loss_scores(
    logits: torch.Tensor, topk: int, score_function: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense per-token expert scores + selection mask used for the aux loss.

    The aux loss uses the probability mass assigned to *every* expert (not just
    the top-k combine weights), so we recompute a dense score here.
    """
    if score_function == "softmax":
        scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
    else:
        scores = torch.sigmoid(logits.float())
    _, top_indices = torch.topk(logits, k=topk, dim=1)
    routing_map = torch.zeros_like(logits, dtype=torch.int).scatter(1, top_indices, 1).bool()
    return scores, routing_map


def switch_load_balancing_loss_func(
    probs: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    total_num_tokens: int,
    topk: int,
    num_experts: int,
    moe_aux_loss_coeff: float,
) -> torch.Tensor:
    """Switch-Transformer load-balancing loss (https://arxiv.org/abs/2101.03961).

    ``loss = coeff * E * Σ_i f_i * P_i`` where ``f_i`` is the fraction of tokens
    dispatched to expert ``i`` and ``P_i`` is the mean router probability mass
    given to expert ``i``. It is minimized when both are uniform (``1/E``), which
    pushes the router toward an even split across experts.

    Args:
        probs: ``(num_tokens, num_experts)`` dense router probabilities.
        tokens_per_expert: ``(num_experts,)`` token counts (``f_i`` numerator).
        total_num_tokens: number of tokens (``T``); ``f_i = tokens_i / (T*topk)``.
        topk: experts per token.
        num_experts: ``E``.
        moe_aux_loss_coeff: scaling coefficient.
    """
    aggregated_probs_per_expert = probs.sum(dim=0)
    scale = num_experts * moe_aux_loss_coeff / (topk * total_num_tokens * total_num_tokens)
    aux_loss = torch.sum(aggregated_probs_per_expert * tokens_per_expert) * scale
    return aux_loss


def z_loss_func(logits: torch.Tensor, z_loss_coeff: float) -> torch.Tensor:
    """Router z-loss (ST-MoE, https://arxiv.org/abs/2202.08906).

    Penalizes large logits (``mean(logsumexp(logits)^2)``) to keep routing
    numerically stable.
    """
    return torch.mean(torch.square(torch.logsumexp(logits, dim=-1))) * z_loss_coeff


class MoEAuxLossAutoScaler(torch.autograd.Function):
    """Inject the aux-loss gradient during the *main* loss backward.

    The aux loss is not added to the scalar training loss. Instead we attach it
    to a tensor that *is* on the path to the output (the router ``probs``). In the
    forward pass this is an identity on ``output``; in the backward pass it emits
    a gradient of ``main_loss_backward_scale`` for ``aux_loss``, which kicks off
    ``aux_loss``'s own backward (training the router gate). Because ``probs``
    feeds the layer output on every pipeline stage, this works for DP/TP/PP alike
    without ever touching the pipeline schedule.

    ``main_loss_backward_scale`` must match the gradient the main loss starts its
    backward with (1.0 for plain mean loss, ``1/num_microbatches`` for the
    pipeline path, or the GradScaler scale under fp16).
    """

    main_loss_backward_scale: torch.Tensor | None = None

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(aux_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (aux_loss,) = ctx.saved_tensors
        if MoEAuxLossAutoScaler.main_loss_backward_scale is None:
            MoEAuxLossAutoScaler.main_loss_backward_scale = torch.ones(1, device=aux_loss.device)
        scaled_aux_loss_grad = torch.ones_like(aux_loss) * MoEAuxLossAutoScaler.main_loss_backward_scale
        return grad_output, scaled_aux_loss_grad

    @staticmethod
    def set_loss_scale(scale: torch.Tensor) -> None:
        MoEAuxLossAutoScaler.main_loss_backward_scale = scale


def permute(
    tokens: torch.Tensor,
    routing_map: torch.Tensor,
    num_out_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group tokens by their assigned expert.

    Args:
        tokens: ``(num_tokens, hidden)``.
        routing_map: ``(num_tokens, num_experts)`` boolean selection mask.
        num_out_tokens: total routed slots ``= num_tokens * topk``.

    Returns:
        ``(permuted_tokens, sorted_indices)`` where ``permuted_tokens`` is
        ``(num_out_tokens, hidden)`` ordered expert-0 tokens, then expert-1, …,
        and ``sorted_indices`` maps each permuted row back to its source token
        (used by :func:`unpermute`).
    """
    num_tokens = tokens.shape[0]
    # (num_tokens, num_experts) -> (num_experts, num_tokens): a stable argsort of
    # the flattened mask puts all of expert 0's tokens first, then expert 1's, …
    routing_map = routing_map.bool().T.contiguous()
    token_indices = torch.argsort(routing_map.reshape(-1).int(), descending=True, stable=True)
    sorted_indices = (token_indices[:num_out_tokens] % num_tokens).contiguous()
    permuted_tokens = tokens.index_select(0, sorted_indices)
    return permuted_tokens, sorted_indices


def unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    restore_shape: torch.Size,
    probs: torch.Tensor,
    routing_map: torch.Tensor,
) -> torch.Tensor:
    """Scatter expert outputs back to token order, weighted by combine probs.

    The inverse of :func:`permute`. Each token that selected ``k`` experts has
    its ``k`` expert outputs summed with the router probabilities as weights.

    Args:
        permuted_tokens: ``(num_out_tokens, hidden)`` expert outputs.
        sorted_indices: mapping from :func:`permute`.
        restore_shape: ``(num_tokens, hidden)``.
        probs: ``(num_tokens, num_experts)`` dense combine weights.
        routing_map: ``(num_tokens, num_experts)`` boolean selection mask.
    """
    hidden = restore_shape[1]
    # Combine weights in the same (expert-major) order as permuted_tokens.
    permuted_probs = probs.T.contiguous().masked_select(routing_map.T.contiguous())
    permuted_tokens = permuted_tokens * permuted_probs.unsqueeze(-1).type_as(permuted_tokens)

    output_tokens = torch.zeros(
        restore_shape, dtype=permuted_tokens.dtype, device=permuted_tokens.device
    )
    output_tokens.scatter_add_(
        0, sorted_indices.unsqueeze(1).expand(-1, hidden), permuted_tokens
    )
    return output_tokens


# --------------------------------------------------------------------------- #
# Compiled routing (``--moe-compile-routing``).
#
# The router, the TP routing sync and the permute/unpermute pair are a long
# chain of tiny elementwise / reduction ops on (num_tokens, num_experts)-sized
# tensors: ~60 kernel launches per layer for a fraction of a millisecond of GPU
# work, so the step is bound by Python and launch overhead, not by the GPU.
# The functions below restate the same math as *pure* functions — no autograd
# Functions, no logging side effects, no data-dependent output shapes — so that
# ``torch.compile(fullgraph=True)`` can trace each one into a single graph and
# Inductor can fuse it (forward and backward) into a handful of kernels. The
# side effects (aux-loss autoscaler, logging, the broadcast) stay in eager
# around them.
#
# The one rewrite that is not a plain transcription is the combine weights:
# ``unpermute`` gathers them with ``masked_select``, whose output length depends
# on the data. Here they are gathered by index instead. ``permute``'s stable
# descending argsort of the (expert, token) mask lists the selected slots in
# exactly the row-major order ``masked_select`` would, and every token selects
# exactly ``topk`` experts, so the first ``num_out_tokens`` sorted positions are
# precisely the selected slots: ``flat // T`` is the expert and ``flat % T`` the
# token of each permuted row.
# --------------------------------------------------------------------------- #


def route(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk: int,
    score_function: str,
    use_pre_softmax: bool,
    aux_loss_coeff: float,
    z_loss_coeff: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Gate, top-k and both load-balancing losses as one side-effect-free graph.

    Pass a coefficient of 0 to skip that loss (e.g. in eval). Returns
    ``(probs, routing_map, side_loss, aux_loss_unscaled)``: ``side_loss`` is the
    sum of the enabled losses, to be attached to ``probs`` with
    :class:`MoEAuxLossAutoScaler` (both losses only ever reach the gate through
    ``logits``, so one autoscaler on ``probs`` injects the same gradient as the
    eager path's two), and ``aux_loss_unscaled`` is the value to log. Either is
    ``None`` when no loss is enabled.
    """
    logits = torch.nn.functional.linear(x.float(), weight.float())
    probs, routing_map = topk_routing_with_score_function(
        logits, topk, use_pre_softmax=use_pre_softmax, score_function=score_function
    )

    side_loss = None
    aux_loss_unscaled = None
    if aux_loss_coeff > 0:
        scores, aux_routing_map = compute_aux_loss_scores(logits, topk, score_function)
        aux_loss = switch_load_balancing_loss_func(
            probs=scores,
            tokens_per_expert=aux_routing_map.sum(dim=0),
            total_num_tokens=logits.shape[0],
            topk=topk,
            num_experts=logits.shape[1],
            moe_aux_loss_coeff=aux_loss_coeff,
        )
        side_loss = aux_loss
        aux_loss_unscaled = (aux_loss / aux_loss_coeff).detach()
    if z_loss_coeff > 0:
        z_loss = z_loss_func(logits, z_loss_coeff)
        side_loss = z_loss if side_loss is None else side_loss + z_loss
    return probs, routing_map, side_loss, aux_loss_unscaled


def pack_routing(probs: torch.Tensor, routing_map: torch.Tensor) -> torch.Tensor:
    """``(T, 2E)`` buffer holding ``probs`` and the 0/1 mask, for one broadcast."""
    return torch.cat([probs.detach(), routing_map.to(probs.dtype)], dim=1)


def unpack_routing(
    probs: torch.Tensor, packed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Take the broadcast routing, keeping the gradient on this rank's ``probs``."""
    num_experts = probs.shape[1]
    probs_src = packed[:, :num_experts]
    routing_map = packed[:, num_experts:].bool()
    return probs + (probs_src - probs).detach(), routing_map


def permute_indexed(
    tokens: torch.Tensor,
    probs: torch.Tensor,
    routing_map: torch.Tensor,
    num_out_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`permute`, also gathering the combine weights in permuted order.

    Returns ``(permuted_tokens, permuted_probs, sorted_indices,
    tokens_per_expert)``; ``permuted_probs`` is what :func:`unpermute` would
    have computed with ``masked_select``.
    """
    num_tokens = tokens.shape[0]
    tokens_per_expert = routing_map.sum(dim=0)
    flat = torch.argsort(
        routing_map.bool().T.reshape(-1).int(), descending=True, stable=True
    )[:num_out_tokens]
    sorted_indices = flat % num_tokens
    permuted_probs = probs[sorted_indices, flat // num_tokens]
    permuted_tokens = tokens.index_select(0, sorted_indices)
    return permuted_tokens, permuted_probs, sorted_indices, tokens_per_expert


def unpermute_indexed(
    permuted_tokens: torch.Tensor,
    permuted_probs: torch.Tensor,
    sorted_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """:func:`unpermute` with the combine weights already in permuted order."""
    weighted = permuted_tokens * permuted_probs.unsqueeze(-1).type_as(permuted_tokens)
    output = weighted.new_zeros(num_tokens, weighted.shape[1])
    return output.index_add(0, sorted_indices, weighted)


# ``torch.compile`` is lazy: nothing is traced until the first call, so building
# these at import costs nothing for runs that leave the flag off.
compiled_route = torch.compile(route, fullgraph=True)
compiled_pack_routing = torch.compile(pack_routing, fullgraph=True)
compiled_unpack_routing = torch.compile(unpack_routing, fullgraph=True)
compiled_permute_indexed = torch.compile(permute_indexed, fullgraph=True)
compiled_unpermute_indexed = torch.compile(unpermute_indexed, fullgraph=True)
