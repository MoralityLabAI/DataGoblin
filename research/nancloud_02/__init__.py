"""NANCLOUD-02 — Pass-Conditioned Specialists (256-512 Roots/Role) & 3 Consecutive Wake/Sleep Cycles."""

from __future__ import annotations

FOUNDRY_SCHEMA_VERSION = "nancloud.foundry.v2"
REGISTRY_SCHEMA_VERSION = "nancloud.registry.v2"

SPECIALIST_ROLES: tuple[str, ...] = (
    "research",
    "tool_execution",
    "retrieval",
    "curation",
    "navigation",
    "verification",
)
C1_SPECIALIST_NAMES: tuple[str, ...] = tuple(f"rei_c1_{r}" for r in SPECIALIST_ROLES)
C1_ROUTER_ARMS: tuple[str, ...] = ("base", *C1_SPECIALIST_NAMES)

C2_FAMILIES: tuple[str, ...] = ("retrieve_then_verify", "navigate_then_curate", "research_then_tool")
C2_SPECIALIST_NAMES: tuple[str, ...] = tuple(f"rei_c2_{f}" for f in C2_FAMILIES)

C3_FAMILIES: tuple[str, ...] = ("retrieve_navigate_verify", "research_curate_tool", "audit_repair_certify")
C3_SPECIALIST_NAMES: tuple[str, ...] = tuple(f"rei_c3_{f}" for f in C3_FAMILIES)
