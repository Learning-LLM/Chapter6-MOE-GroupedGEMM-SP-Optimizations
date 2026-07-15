"""Mixture-of-experts building blocks (no expert parallelism — that comes next).

A MoE layer replaces the dense MLP with many expert MLPs plus a router that sends
each token to only its top-k experts, so model capacity grows without growing
per-token FLOPs.
"""

from .experts import Experts, ExpertMLP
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
    "MoEAuxLossAutoScaler",
    "MoELayer",
    "MoETokenDispatcher",
    "TopKRouter",
    "collect_aux_losses_for_logging",
]
