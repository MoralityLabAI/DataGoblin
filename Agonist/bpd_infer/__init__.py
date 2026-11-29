"""Agonist BPD-INFER-01: Reusable BPD-assisted adaptive looped inference backend."""

from __future__ import annotations

from .algebra import (
    BlockOperatorSpec,
    ComponentSelectionSpec,
    LoopScheduleAlgebra,
    OptimizationClass,
    ResidualGateSpec,
    RoutingSpec,
    SpeculativePolicySpec,
    StateSpaceSpec,
    StoppingSpec,
)
from .fuse_audit import FUSE_MECHANISM_REGISTRY, audit_fuse_inference_applicability
from .watchdog import RAMWatchdog, ResourceLimitExceeded

SCHEMA = "bpd.infer.01.v1"

__all__ = [
    "FUSE_MECHANISM_REGISTRY",
    "SCHEMA",
    "BlockOperatorSpec",
    "ComponentSelectionSpec",
    "LoopScheduleAlgebra",
    "OptimizationClass",
    "RAMWatchdog",
    "ResidualGateSpec",
    "ResourceLimitExceeded",
    "RoutingSpec",
    "SpeculativePolicySpec",
    "StateSpaceSpec",
    "StoppingSpec",
    "audit_fuse_inference_applicability",
]
