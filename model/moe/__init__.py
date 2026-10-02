"""Mixture-of-experts building blocks (no expert parallelism — that comes next).

A MoE layer replaces the dense MLP with many expert MLPs plus a router that sends
each token to only its top-k experts, so model capacity grows without growing
per-token FLOPs.
"""

from .experts import Experts, ExpertMLP, GroupedExperts, build_experts
from .moe_layer import MoELayer
from .moe_utils import (
    MoEAuxLossAutoScaler,
    collect_aux_losses_for_logging,
)
from .router import TopKRouter
from .token_dispatcher import MoETokenDispatcher

__all__ = [
    "Experts",
    "ExpertMLP",
    "GroupedExperts",
    "MoEAuxLossAutoScaler",
    "MoELayer",
    "MoETokenDispatcher",
    "TopKRouter",
    "build_experts",
    "collect_aux_losses_for_logging",
]
