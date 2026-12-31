"""NANCLOUD-01 — Unified Rei Specialist Foundry on Frozen Nanbeige4.3-3B."""

from __future__ import annotations

FOUNDRY_SCHEMA_VERSION = "nancloud.foundry.v1"
REGISTRY_SCHEMA_VERSION = "nancloud.registry.v1"

SPECIALIST_ROLES: tuple[str, ...] = (
    "research",
    "tool_execution",
    "retrieval",
    "curation",
    "navigation",
    "verification",
)

SPECIALIST_ADAPTER_NAMES: tuple[str, ...] = tuple(f"rei_{r}" for r in SPECIALIST_ROLES)
ALL_ROUTER_ARMS: tuple[str, ...] = ("base", *SPECIALIST_ADAPTER_NAMES)
