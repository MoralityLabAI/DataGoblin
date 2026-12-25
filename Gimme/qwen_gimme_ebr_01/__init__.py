"""QWEN-GIMME-EBR-01: Embedded Energy vs. Secondary Energy Recurrence on Frozen Qwen3.5-0.8B Nested Parent."""

from .compute_accounting import build_compute_accounting_table
from .ebr_modules import (
    E1EnergyMetaCoda,
    E2EnergySecondaryLoop,
    O1OrdinaryMetaCoda,
    O2OrdinarySecondaryLoop,
    RecurrentQwen35EBRWrapper,
    ScalarEnergyNet,
    build_refinement_module,
)
from .fixtures import (
    EBR01_FAMILIES,
    EBR01_SPLIT_SEEDS,
    audit_ebr01_split_disjointness,
    generate_ebr01_split,
    verify_fixture_item,
)
from .parent_verify import PINNED_BANKED_PARENTS, verify_banked_parents

__all__ = [
    "E1EnergyMetaCoda",
    "E2EnergySecondaryLoop",
    "EBR01_FAMILIES",
    "EBR01_SPLIT_SEEDS",
    "O1OrdinaryMetaCoda",
    "O2OrdinarySecondaryLoop",
    "PINNED_BANKED_PARENTS",
    "RecurrentQwen35EBRWrapper",
    "ScalarEnergyNet",
    "audit_ebr01_split_disjointness",
    "build_compute_accounting_table",
    "build_refinement_module",
    "generate_ebr01_split",
    "verify_banked_parents",
    "verify_fixture_item",
]
