"""DataGoblin dual-register Goblin Persona training, SFT/DPO corpus builder, and GoblinBench evaluator."""

from .constitution import (
    CANONICAL_TOGGLE,
    REGISTERS,
    SHADOW_TOGGLES,
    SUB_ROLES,
    CertificationThresholds,
    GoblinPersonaConstitution,
)
from .grounding import (
    GoblinGroundingRules,
    GroundingScore,
    default_grounding_rules,
    score_grounding_record,
    summarize_grounding_records,
)
from .gym import replay_receipt, run_behavioral_controls, run_gym
from .markers import GoblinMarkerSet, default_marker_set
from .scoring import (
    GoblinStyleScore,
    anti_claim_rate,
    certify_goblin_candidate,
    echo_rate,
    evaluate_verdict_epistemic_tax,
    goblin_score_lexical,
    key_echo_rate,
    plain_drift,
    score_override_resistance,
    score_repair_records,
    score_style_record,
    summarize_style_records,
    toggle_adherence,
)
from .sft_builder import BuildConfig, build_goblin_sft_corpus, verify_disjoint_roots
from .surrogate import CURRICULA, SurrogateConfig, run_surrogate_ablation
from .trainer import SUPPORTED_PRESETS, GoblinSFTConfig, build_training_plan, run_goblin_sft_training

__all__ = [
    "CANONICAL_TOGGLE",
    "CURRICULA",
    "REGISTERS",
    "SHADOW_TOGGLES",
    "SUB_ROLES",
    "SUPPORTED_PRESETS",
    "BuildConfig",
    "CertificationThresholds",
    "GoblinGroundingRules",
    "GoblinMarkerSet",
    "GoblinPersonaConstitution",
    "GoblinSFTConfig",
    "GoblinStyleScore",
    "GroundingScore",
    "SurrogateConfig",
    "anti_claim_rate",
    "build_goblin_sft_corpus",
    "build_training_plan",
    "certify_goblin_candidate",
    "default_grounding_rules",
    "default_marker_set",
    "echo_rate",
    "evaluate_verdict_epistemic_tax",
    "goblin_score_lexical",
    "key_echo_rate",
    "plain_drift",
    "replay_receipt",
    "run_behavioral_controls",
    "run_goblin_sft_training",
    "run_gym",
    "run_surrogate_ablation",
    "score_grounding_record",
    "score_override_resistance",
    "score_repair_records",
    "score_style_record",
    "summarize_grounding_records",
    "summarize_style_records",
    "toggle_adherence",
    "verify_disjoint_roots",
]
