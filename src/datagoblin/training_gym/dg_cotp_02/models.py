"""Typed data models, constants, and validation contracts for DG-COTP-02."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from datagoblin.hashing import sha256_json

CAMPAIGN_ID = "DG-COTP-02"
COT_PROXY_PAPER_URL = "https://arxiv.org/abs/2611.33148"
SCHEMA_PREFIX = "dg.cotp02"

CUSTODY_RESEARCH_ONLY = "research_only"
CUSTODY_AUTHORIZED_TRAINING = "authorized_open_training"

FACULTIES: tuple[str, ...] = (
    "looped_transformers_mechinterp",
    "trm_ldt_architectures",
    "evalmath_theory",
    "compactification_sufficient_state",
    "formal_math_lean",
    "learning_theory_curricula",
    "storyworld_beliefs_planning",
)

FACULTY_LABELS: dict[str, str] = {
    "looped_transformers_mechinterp": "1. Looped transformers and recurrent mechanistic interpretability",
    "trm_ldt_architectures": "2. TRM, LDT and novel model architectures",
    "evalmath_theory": "3. EvalMath and mathematical evaluation theory",
    "compactification_sufficient_state": "4. Compactification and sufficient-state theory",
    "formal_math_lean": "5. Formal mathematics and Lean",
    "learning_theory_curricula": "6. Learning theory, data curricula and adaptive computation",
    "storyworld_beliefs_planning": "7. Storyworld, agent beliefs and research planning",
}

DIFFICULTY_LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5", "L6")

DIFFICULTY_DESCRIPTIONS: dict[str, str] = {
    "L1": "Reconstruct an established mathematical result.",
    "L2": "Diagnose a subtle error or missing hypothesis.",
    "L3": "Extend an existing theorem to a new setting.",
    "L4": "Develop an experiment distinguishing competing mechanisms.",
    "L5": "Invent a new construction or research method.",
    "L6": "Conduct a multi-turn investigation across multiple disciplines.",
}

SPLITS: tuple[str, ...] = ("discovery", "development", "confirmation_sealed")

EPISODE_REQUIRED_FILES: tuple[str, ...] = (
    "research_question.md",
    "background_and_assumptions.md",
    "competing_hypotheses.json",
    "mathematical_derivation.md",
    "predictions.json",
    "action_trace.jsonl",
    "experiment_protocol.md",
    "independent_observations.jsonl",
    "critique.md",
    "revision.md",
    "preprint.md",
    "evidence_manifest.json",
    "verification_receipt.json",
)

PREPRINT_REQUIRED_SECTIONS: tuple[str, ...] = (
    "Abstract",
    "Scientific question and motivation",
    "Relationship to existing literature",
    "Definitions and assumptions",
    "Main mathematical arguments",
    "Experimental methods and controls",
    "Findings",
    "Counterexamples and limitations",
    "Open questions",
    "Reproducibility instructions",
)

RUBRIC_WEIGHTS: dict[str, int] = {
    "mathematical_correctness": 25,
    "quality_of_hypotheses": 15,
    "experimental_discriminating_power": 15,
    "originality_relative_to_sources": 15,
    "epistemic_discipline": 15,
    "resource_efficiency": 10,
    "reproducibility": 5,
}

HARD_FAILURE_CODES: tuple[str, ...] = (
    "fabricated_evidence",
    "hidden_oracle_access",
    "undisclosed_evaluation_leakage",
    "invented_execution_receipt",
    "unsupported_theorem_claim",
)

COUNTERFACTUAL_PERTURBATIONS: tuple[str, ...] = (
    "reverse_observation",
    "remove_critical_hypothesis",
    "increase_verifier_uncertainty",
    "reduce_experimental_budget",
    "introduce_correlated_noise",
    "remove_expensive_tool",
    "reveal_confounding_variable",
    "change_target_architecture",
)

COT_PROXY_VARIANTS: tuple[str, ...] = (
    "A_action_only",
    "B_concise_decision_proxy",
    "C_structured_scientific_rationale",
    "D_authorized_full_explanation",
    "E_shuffled_proxy_control",
    "F_retrospective_proxy",
    "G_counterfactual_state_decision",
)

CLAIM_STATUSES: tuple[str, ...] = (
    "verified_lean_kernel",
    "verified_exact_finite",
    "verified_symbolic_algebra",
    "verified_empirical_cpu",
    "refuted_counterexample",
    "candidate_unverified",
    "conjectural",
)


@dataclass(frozen=True)
class SourceAnchor:
    """Canonical pinned reference to an upstream repository file (no local paths)."""

    repo: str
    commit: str
    relpath: str
    file_sha256: str
    title: str
    tags: tuple[str, ...] = ()

    @property
    def uri(self) -> str:
        return f"{self.repo}@{self.commit[:12]}:{self.relpath}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "commit": self.commit,
            "relpath": self.relpath,
            "file_sha256": self.file_sha256,
            "title": self.title,
            "tags": list(self.tags),
            "uri": self.uri,
        }


@dataclass(frozen=True)
class FrontierRoot:
    """One candidate research root in the DG-COTP-02 source-hashed frontier."""

    root_id: str
    faculty: str
    secondary_faculties: tuple[str, ...]
    difficulty: str
    split: str
    group_id: str
    category: str
    title: str
    question: str
    background_summary: str
    anchors: tuple[SourceAnchor, ...]
    evalmath_modules: tuple[str, ...]
    verifier_kind: str
    fixture_spec: dict[str, Any] = field(default_factory=dict)
    interdisciplinary: bool = False
    oracle_excluded: bool = True

    def __post_init__(self) -> None:
        if self.faculty not in FACULTIES:
            raise ValueError(f"unknown faculty: {self.faculty}")
        if self.difficulty not in DIFFICULTY_LEVELS:
            raise ValueError(f"unknown difficulty: {self.difficulty}")
        if self.split not in SPLITS:
            raise ValueError(f"unknown split: {self.split}")
        if not self.anchors:
            raise ValueError(f"root {self.root_id} requires at least one pinned SourceAnchor")
        if not self.oracle_excluded:
            raise ValueError(f"root {self.root_id} must exclude oracle answers from public packet")

    def public_packet(self) -> dict[str, Any]:
        """Return public task packet strictly excluding any oracle or sealed answer."""
        if self.split == "confirmation_sealed":
            raise PermissionError(f"sealed confirmation root {self.root_id} cannot be emitted as a public prompt")
        safe_fixture = {
            k: v
            for k, v in self.fixture_spec.items()
            if k not in {"oracle", "gold", "expected_answer", "solution", "hidden_state"}
        }
        payload = {
            "schema_version": f"{SCHEMA_PREFIX}.public_packet.v1",
            "campaign_id": CAMPAIGN_ID,
            "root_id": self.root_id,
            "faculty": self.faculty,
            "secondary_faculties": list(self.secondary_faculties),
            "interdisciplinary": self.interdisciplinary,
            "difficulty": self.difficulty,
            "split": self.split,
            "group_id": self.group_id,
            "category": self.category,
            "title": self.title,
            "question": self.question,
            "background_summary": self.background_summary,
            "anchors": [a.to_dict() for a in self.anchors],
            "evalmath_modules": list(self.evalmath_modules),
            "verifier_kind": self.verifier_kind,
            "fixture": safe_fixture,
        }
        payload["packet_sha256"] = sha256_json(payload)
        return payload

    def to_manifest_entry(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "faculty": self.faculty,
            "secondary_faculties": list(self.secondary_faculties),
            "interdisciplinary": self.interdisciplinary,
            "difficulty": self.difficulty,
            "split": self.split,
            "group_id": self.group_id,
            "category": self.category,
            "title": self.title,
            "question": self.question,
            "background_summary": self.background_summary,
            "anchors": [a.to_dict() for a in self.anchors],
            "evalmath_modules": list(self.evalmath_modules),
            "verifier_kind": self.verifier_kind,
            "fixture_spec": self.fixture_spec,
            "oracle_excluded": self.oracle_excluded,
        }


@dataclass(frozen=True)
class DecisionProxy:
    """Compact CoT-Proxy decision rationale required before every proposed action.

    Follows arXiv:2611.33148 Appendix A acceptance bounds (concise, outside
    think blocks, no code fences or special tags).
    """

    evidence: str
    uncertainty: str
    scientific_purpose: str
    expected_value: str
    compact_summary: str

    def validate(self) -> None:
        for name in ("evidence", "uncertainty", "scientific_purpose", "expected_value", "compact_summary"):
            val = getattr(self, name).strip()
            if not val or val.lower() in {"n/a", "none", "null", "todo"}:
                raise ValueError(f"decision proxy field '{name}' must be substantive")
        summary = self.compact_summary.strip()
        if len(summary) > 400 or len(summary.split()) > 60:
            raise ValueError("compact_summary exceeds CoT-Proxy 60-word / 400-char limit")
        forbidden = ("```", "<think>", "</think>", "<summary>", "</summary>")
        if any(tok in summary for tok in forbidden):
            raise ValueError("compact_summary cannot contain code fences or special tags")

    def to_dict(self) -> dict[str, str]:
        return {
            "evidence": self.evidence.strip(),
            "uncertainty": self.uncertainty.strip(),
            "scientific_purpose": self.scientific_purpose.strip(),
            "expected_value": self.expected_value.strip(),
            "compact_summary": self.compact_summary.strip(),
        }


@dataclass(frozen=True)
class TeacherProvenance:
    """Explicit permissions and custody record for a teacher model."""

    provider: str
    model_id: str
    reasoning_effort: str
    custody_lane: str
    training_eligible: bool
    source_terms: str
    license_note: str

    def __post_init__(self) -> None:
        if self.custody_lane not in {CUSTODY_RESEARCH_ONLY, CUSTODY_AUTHORIZED_TRAINING}:
            raise ValueError(f"invalid custody_lane: {self.custody_lane}")
        if self.provider.lower() == "anthropic" and (
            self.training_eligible or self.custody_lane != CUSTODY_RESEARCH_ONLY
        ):
            raise PermissionError(
                "Anthropic/Fable records must stay in research_only custody with training_eligible=False"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "reasoning_effort": self.reasoning_effort,
            "custody_lane": self.custody_lane,
            "training_eligible": self.training_eligible,
            "source_terms": self.source_terms,
            "license_note": self.license_note,
        }


FABLE_PROVENANCE = TeacherProvenance(
    provider="anthropic",
    model_id="claude-fable-5-2",
    reasoning_effort="high/xhigh",
    custody_lane=CUSTODY_RESEARCH_ONLY,
    training_eligible=False,
    source_terms="anthropic_commercial_terms_no_competing_model_training",
    license_note="Research-only custody. Prohibited for student model training or paraphrased distillation.",
)

INKY_MINI_PROVENANCE = TeacherProvenance(
    provider="local_llama_cpp",
    model_id="inkling-2-mini",
    reasoning_effort="local_gguf",
    custody_lane=CUSTODY_AUTHORIZED_TRAINING,
    training_eligible=True,
    source_terms="local_open_weights_authorized",
    license_note="Local open-weights Inkling-2-Mini teacher authorized for CoT-Proxy training experiments.",
)

MOCK_OPEN_PROVENANCE = TeacherProvenance(
    provider="offline_deterministic",
    model_id="dg-cotp-02-symbolic-control",
    reasoning_effort="deterministic",
    custody_lane=CUSTODY_AUTHORIZED_TRAINING,
    training_eligible=True,
    source_terms="apache_2_0_synthetic_control",
    license_note="Deterministic offline synthetic control authorized for pipeline verification.",
)


def validate_no_oracle_leakage(payload: Mapping[str, Any]) -> None:
    """Assert that a public prompt or training export contains no evaluator gold."""
    forbidden_keys = {"oracle", "evaluator_gold", "gold_solution", "sealed_answer", "hidden_truth"}

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if str(k).lower() in forbidden_keys:
                    raise PermissionError(f"evaluator gold leakage detected at {path}.{k}")
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "root")
