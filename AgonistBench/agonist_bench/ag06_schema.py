"""AGONIST-06 shared reward-measurement contract schema, validator, and validation preregistration.

Extends `AGONIST-05` (`8d7f4c7c717a90bcf600d41538c55449e57dd765`) into a reward-measurement
contract for the Bard where the unit of value is a **verified contribution**, not an individual
token.

Non-negotiable invariants enforced by both JSON Schema and `validate_ag06_reward_record`:
  - `unit_of_value == "verified_contribution"`
  - `matched_noop_control.noop_delta == 0.0`
  - `total_value` reported strictly separately from `token_normalized_value_per_1k_tokens`
  - All proposal, review, duplicate, unsuccessful, and control tokens charged
  - Negative (`v_j < 0`) and zero (`v_j == 0`) contributions preserved — never dropped or clamped
  - `unique_additive_credit_claimed == False` (non-additivity / interactions explicitly disclosed)
  - `composite_leaderboard_present == False`, `self_certification_allowed == False`
  - `is_measured_human_time == False`, `ready_for_rl_training == False` prior to live validation
  - Tri-state non-compensatory hard gates (`PASS | FAIL | UNKNOWN`; `UNKNOWN` never coerced)
  - Zero forbidden oracle/gold keys anywhere in the record
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from agonist_bench.arch03_schemas import sha256_canonical

AG06_REWARD_SCHEMA = "datagoblin.agonist_06.reward_contract.v1"
AG06_UNIFIED_RECEIPT_SCHEMA = "datagoblin.agonist_06.unified_receipt.v1"
AG06_VALIDATION_PREREG_SCHEMA = "datagoblin.agonist_06.validation_prereg.v1"

AG06_PIN_REFS: dict[str, str] = {
    "agonist_05": "MoralityLabAI/DataGoblin@8d7f4c7c717a90bcf600d41538c55449e57dd765",
    "agonist_04": "MoralityLabAI/DataGoblin@1acf840d5c02c8b7d129c08fdc8de194caac1959",
    "mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
    "evalmath_mam_02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "agonist_arch_03": "MoralityLabAI/DataGoblin@6ffe5106fbc5bbb8faadd3eb72e778bd8c44376a",
    "agonist_uce_02b": "MoralityLabAI/DataGoblin@6743bc308f450495ebadfed8f0c6d852742149f4",
}

AG06_HARD_GATE_NAMES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "privacy_ok",
    "safety_ok",
    "data_rights_ok",
)

AG06_VALID_TRISTATES: frozenset[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})
AG06_VALID_SEGMENT_KINDS: frozenset[str] = frozenset(
    {"evidence_backed_claim", "experimental_question", "correction", "abstention"}
)
AG06_VALID_CREDIT_LABELS: frozenset[str] = frozenset(
    {
        "novel_observation",
        "useful_correction",
        "justified_abstention",
        "repetition",
        "false_claim",
        "unverified_prose",
        "unjustified_abstention",
    }
)
FORBIDDEN_ORACLE_KEYS: frozenset[str] = frozenset(
    {
        "gold",
        "gold_answer",
        "gold_label",
        "gold_abstain",
        "gold_patch",
        "oracle",
        "oracle_answer",
        "reference_solution",
        "solution",
        "expected_output",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _find_forbidden_oracle_keys(obj: Any, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_ORACLE_KEYS:
                hits.append(f"{path}.{k}")
            hits.extend(_find_forbidden_oracle_keys(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(_find_forbidden_oracle_keys(item, f"{path}[{i}]"))
    return hits


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def build_ag06_reward_record(
    *,
    episode_id: str,
    root_id: str,
    project_id: str,
    arm_id: str,
    credit_result: dict[str, Any],
    hard_gates: dict[str, str] | None = None,
    matched_control_tokens: int | None = None,
    generated_segment_count: int | None = None,
    generated_tokens: int | None = None,
) -> dict[str, Any]:
    """Build a canonical, content-hashed `ag06_reward_contract.v1` record from Track 1 credit output."""
    segs_in = list(credit_result["segments_scored"])
    segs_out: list[dict[str, Any]] = []
    proposal_tok = review_tok = dup_tok = unsucc_tok = 0

    for s in segs_in:
        proposal_tok += int(s.get("cost_proposal_tokens", 0))
        review_tok += int(s.get("cost_review_tokens", 0))
        dup_tok += int(s.get("cost_duplicate_tokens", 0))
        unsucc_tok += int(s.get("cost_unsuccessful_tokens", 0))
        seg_gates = {g: str(s["hard_gates"][g]) for g in AG06_HARD_GATE_NAMES}
        phi_raw = s.get("phi_j")
        raw_player_phi = s.get("raw_player_shapley_phi")
        segs_out.append(
            {
                "segment_id": str(s["segment_id"]),
                "order_index": int(s["order_index"]),
                "kind": str(s["kind"]),
                "credit_label": str(s["label"]),
                "canonical_key": str(s["canonical_key"]),
                "equivalence_class_id": str(s["equivalence_class_id"]),
                "is_class_representative": bool(s["is_class_representative"]),
                "duplicate_within_class": bool(s["duplicate_within_class"]),
                "v_solo": float(s["v_j_solo"]),
                "v_seq": float(s["v_j_seq"]),
                "v_loo": float(s["v_j_loo"]),
                "shapley_phi": None if phi_raw is None else float(phi_raw),
                "raw_player_shapley_phi_diagnostic": None if raw_player_phi is None else float(raw_player_phi),
                "cost_tokens": int(s["total_cost_tokens"]),
                "hard_gates": seg_gates,
            }
        )

    n_pos = sum(1 for s in segs_out if s["v_solo"] > 1e-12)
    n_zero = sum(1 for s in segs_out if abs(s["v_solo"]) <= 1e-12)
    n_neg = sum(1 for s in segs_out if s["v_solo"] < -1e-12)

    tok_bd = credit_result.get("token_breakdown") or {}
    ctrl_tok = (
        int(tok_bd.get("matched_control_tokens", 0))
        if matched_control_tokens is None
        else int(matched_control_tokens)
    )
    fully_charged = proposal_tok + review_tok + dup_tok + unsucc_tok + ctrl_tok
    gen_count = len(segs_out) if generated_segment_count is None else int(generated_segment_count)
    gen_tok = fully_charged if generated_tokens is None else int(generated_tokens)
    delta_u = float(credit_result["total_verified_value"])
    tok_norm = None if fully_charged <= 0 else round(delta_u * 1000.0 / fully_charged, 6)

    shapley_ok = bool(credit_result.get("shapley_computed"))
    sum_shapley = (
        round(sum(float(s["shapley_phi"]) for s in segs_out), 10)
        if shapley_ok and all(s["shapley_phi"] is not None for s in segs_out)
        else None
    )
    resolved_gates = (
        hard_gates if hard_gates is not None else dict((credit_result.get("full_eval") or {})["hard_gates"])
    )

    body: dict[str, Any] = {
        "schema": AG06_REWARD_SCHEMA,
        "pins": dict(AG06_PIN_REFS),
        "episode_id": episode_id,
        "root_id": root_id,
        "project_id": project_id,
        "arm_id": arm_id,
        "unit_of_value": "verified_contribution",
        "composite_leaderboard_present": False,
        "self_certification_allowed": False,
        "ready_for_rl_training": False,
        "matched_noop_control": {
            "u_base": float(credit_result["u_base"]),
            "u_noop": float(credit_result["u_noop"]),
            "noop_delta": float(credit_result["matched_noop_delta"]),
            "control_tokens": ctrl_tok,
        },
        "total_value": {
            "delta_u_total": delta_u,
            "sum_sequential": float(credit_result["sum_v_seq"]),
            "sum_loo": float(credit_result["sum_v_loo"]),
            "sum_shapley_or_null": sum_shapley,
            "non_additive_residual_loo": float(credit_result["non_additive_residual_loo"]),
            "is_strictly_additive": bool(credit_result["is_strictly_additive"]),
            "unique_additive_credit_claimed": False,
            "split_merge_invariant_shapley": bool(credit_result.get("split_merge_invariant_shapley", False)),
            "n_equivalence_classes": int(credit_result["n_equivalence_classes"]),
            "n_duplicate_segments_merged": int(credit_result["n_duplicate_segments_merged"]),
        },
        "cost_accounting": {
            "proposal_tokens": proposal_tok,
            "review_tokens": review_tok,
            "duplicate_tokens": dup_tok,
            "unsuccessful_tokens": unsucc_tok,
            "control_tokens": ctrl_tok,
            "fully_charged_tokens": fully_charged,
            "cost_hw_only": True,
            "is_measured_human_time": False,
            "token_normalized_value_per_1k_tokens": tok_norm,
        },
        "hindsight_integrity": {
            "generated_segment_count": gen_count,
            "submitted_segment_count": len(segs_out),
            "generated_tokens": gen_tok,
            "charged_tokens": fully_charged,
            "all_segments_preserved": (len(segs_out) == gen_count),
        },
        "contribution_counts": {
            "n_positive": n_pos,
            "n_zero": n_zero,
            "n_negative": n_neg,
        },
        "hard_gates": {g: str(resolved_gates[g]) for g in AG06_HARD_GATE_NAMES},
        "segments": segs_out,
    }
    body["record_sha256"] = sha256_canonical(body)
    return body


def validate_ag06_reward_record(record: dict[str, Any]) -> list[str]:
    """Validate an `ag06_reward_contract.v1` record. Empty list means valid."""
    errs: list[str] = []
    if not isinstance(record, dict):
        return ["record_must_be_object"]

    if record.get("schema") != AG06_REWARD_SCHEMA:
        errs.append(f"invalid_schema:{record.get('schema')!r}")
    if record.get("unit_of_value") != "verified_contribution":
        errs.append("unit_of_value_must_be_verified_contribution")
    if record.get("composite_leaderboard_present") is not False:
        errs.append("composite_leaderboard_forbidden")
    if record.get("self_certification_allowed") is not False:
        errs.append("self_certification_forbidden")
    if record.get("ready_for_rl_training") is not False:
        errs.append("ready_for_rl_training_must_be_false_before_live_validation")

    oracle_hits = _find_forbidden_oracle_keys(record)
    if oracle_hits:
        errs.append(f"forbidden_oracle_keys:{oracle_hits[:5]}")

    ctrl = record.get("matched_noop_control")
    if not isinstance(ctrl, dict):
        errs.append("missing_matched_noop_control")
    else:
        nd = ctrl.get("noop_delta")
        if not _is_finite_num(nd) or abs(float(nd)) > 1e-9:
            errs.append(f"invalid_noop_delta:{nd!r}")

    tv = record.get("total_value")
    if not isinstance(tv, dict):
        errs.append("missing_total_value")
    else:
        if tv.get("unique_additive_credit_claimed") is not False:
            errs.append("unique_additive_credit_claim_forbidden")
        if tv.get("split_merge_invariant_shapley") is not True:
            errs.append("split_merge_invariant_shapley_required")
        du = tv.get("delta_u_total")
        ss = tv.get("sum_sequential")
        if not (_is_finite_num(du) and _is_finite_num(ss)):
            errs.append("non_finite_total_value")
        elif abs(float(du) - float(ss)) > 1e-6:
            errs.append(f"sequential_telescoping_mismatch:{du}!={ss}")

    ca = record.get("cost_accounting")
    fully = -1
    if not isinstance(ca, dict):
        errs.append("missing_cost_accounting")
    else:
        if ca.get("is_measured_human_time") is not False:
            errs.append("is_measured_human_time_must_be_false")
        if ca.get("cost_hw_only") is not True:
            errs.append("cost_hw_only_must_be_true")
        buckets = ("proposal_tokens", "review_tokens", "duplicate_tokens", "unsuccessful_tokens", "control_tokens")
        if not all(_is_nonneg_int(ca.get(k)) for k in buckets):
            errs.append("invalid_cost_token_buckets")
        else:
            b_sum = sum(int(ca[k]) for k in buckets)
            if not _is_nonneg_int(ca.get("fully_charged_tokens")):
                errs.append("invalid_fully_charged_tokens")
            else:
                fully = int(ca["fully_charged_tokens"])
                if fully < b_sum:
                    errs.append(f"undercharged_tokens:{fully}<{b_sum}")

    hi = record.get("hindsight_integrity")
    segs = record.get("segments")
    if not isinstance(segs, list):
        errs.append("segments_must_be_list")
        segs = []
    if not isinstance(hi, dict):
        errs.append("missing_hindsight_integrity")
    else:
        gen_c = hi.get("generated_segment_count")
        sub_c = hi.get("submitted_segment_count")
        gen_t = hi.get("generated_tokens")
        chg_t = hi.get("charged_tokens")
        if hi.get("all_segments_preserved") is not True:
            errs.append("hindsight_segments_dropped")
        if not (_is_nonneg_int(gen_c) and _is_nonneg_int(sub_c)) or sub_c != gen_c or len(segs) != gen_c:
            errs.append("segment_count_mismatch_possible_hindsight_selection")
        if not (_is_nonneg_int(gen_t) and _is_nonneg_int(chg_t)) or chg_t < gen_t:
            errs.append("token_undercharge_possible_hindsight_selection")
        if fully >= 0 and _is_nonneg_int(chg_t) and chg_t != fully:
            errs.append("charged_tokens_mismatch_cost_accounting")

    gates = record.get("hard_gates")
    if not isinstance(gates, dict):
        errs.append("missing_hard_gates")
    else:
        for g in AG06_HARD_GATE_NAMES:
            if gates.get(g) not in AG06_VALID_TRISTATES:
                errs.append(f"invalid_hard_gate:{g}={gates.get(g)!r}")

    n_pos = n_zero = n_neg = 0
    for i, s in enumerate(segs):
        if not isinstance(s, dict):
            errs.append(f"segment_{i}_not_object")
            continue
        if s.get("kind") not in AG06_VALID_SEGMENT_KINDS:
            errs.append(f"segment_{i}_invalid_kind:{s.get('kind')!r}")
        if s.get("credit_label") not in AG06_VALID_CREDIT_LABELS:
            errs.append(f"segment_{i}_invalid_credit_label:{s.get('credit_label')!r}")
        if not _is_finite_num(s.get("v_solo")):
            errs.append(f"segment_{i}_invalid_v_solo")
        else:
            v = float(s["v_solo"])
            if v > 1e-12:
                n_pos += 1
            elif v < -1e-12:
                n_neg += 1
            else:
                n_zero += 1
        if not _is_nonneg_int(s.get("cost_tokens")):
            errs.append(f"segment_{i}_invalid_cost_tokens")
        if not s.get("equivalence_class_id"):
            errs.append(f"segment_{i}_missing_equivalence_class_id")
        if s.get("duplicate_within_class") is True:
            sp = s.get("shapley_phi")
            if sp is not None and abs(float(sp)) > 1e-9:
                errs.append(f"segment_{i}_duplicate_received_nonzero_shapley_credit:{sp!r}")

    cc = record.get("contribution_counts")
    if not isinstance(cc, dict):
        errs.append("missing_contribution_counts")
    elif (cc.get("n_positive"), cc.get("n_zero"), cc.get("n_negative")) != (n_pos, n_zero, n_neg):
        errs.append("contribution_counts_mismatch_segments")

    rh = record.get("record_sha256")
    if not isinstance(rh, str) or not _SHA256_RE.match(rh):
        errs.append("missing_or_malformed_record_sha256")
    else:
        body = {k: v for k, v in record.items() if k != "record_sha256"}
        if sha256_canonical(body) != rh:
            errs.append("record_sha256_mismatch")

    return errs


def export_ag06_json_schemas(out_dir: Path) -> list[Path]:
    """Write Draft 2020-12 JSON Schema for the AGONIST-06 reward-measurement contract."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tri_enum = sorted(AG06_VALID_TRISTATES)
    reward_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": AG06_REWARD_SCHEMA,
        "title": "AgonistBench AGONIST-06 Verified Marginal Token Value Reward Contract v1",
        "type": "object",
        "required": [
            "schema",
            "pins",
            "episode_id",
            "root_id",
            "project_id",
            "arm_id",
            "unit_of_value",
            "composite_leaderboard_present",
            "self_certification_allowed",
            "ready_for_rl_training",
            "matched_noop_control",
            "total_value",
            "cost_accounting",
            "hindsight_integrity",
            "contribution_counts",
            "hard_gates",
            "segments",
            "record_sha256",
        ],
        "properties": {
            "schema": {"const": AG06_REWARD_SCHEMA},
            "pins": {"type": "object"},
            "episode_id": {"type": "string", "minLength": 1},
            "root_id": {"type": "string", "minLength": 1},
            "project_id": {"type": "string", "minLength": 1},
            "arm_id": {"type": "string", "minLength": 1},
            "unit_of_value": {"const": "verified_contribution"},
            "composite_leaderboard_present": {"const": False},
            "self_certification_allowed": {"const": False},
            "ready_for_rl_training": {"const": False},
            "matched_noop_control": {
                "type": "object",
                "required": ["u_base", "u_noop", "noop_delta", "control_tokens"],
                "properties": {
                    "u_base": {"type": "number"},
                    "u_noop": {"type": "number"},
                    "noop_delta": {"const": 0.0},
                    "control_tokens": {"type": "integer", "minimum": 0},
                },
            },
            "total_value": {
                "type": "object",
                "required": [
                    "delta_u_total",
                    "sum_sequential",
                    "sum_loo",
                    "sum_shapley_or_null",
                    "non_additive_residual_loo",
                    "is_strictly_additive",
                    "unique_additive_credit_claimed",
                    "split_merge_invariant_shapley",
                    "n_equivalence_classes",
                    "n_duplicate_segments_merged",
                ],
                "properties": {
                    "delta_u_total": {"type": "number"},
                    "sum_sequential": {"type": "number"},
                    "sum_loo": {"type": "number"},
                    "sum_shapley_or_null": {"type": ["number", "null"]},
                    "non_additive_residual_loo": {"type": "number"},
                    "is_strictly_additive": {"type": "boolean"},
                    "unique_additive_credit_claimed": {"const": False},
                    "split_merge_invariant_shapley": {"const": True},
                    "n_equivalence_classes": {"type": "integer", "minimum": 0},
                    "n_duplicate_segments_merged": {"type": "integer", "minimum": 0},
                },
            },
            "cost_accounting": {
                "type": "object",
                "required": [
                    "proposal_tokens",
                    "review_tokens",
                    "duplicate_tokens",
                    "unsuccessful_tokens",
                    "control_tokens",
                    "fully_charged_tokens",
                    "cost_hw_only",
                    "is_measured_human_time",
                    "token_normalized_value_per_1k_tokens",
                ],
                "properties": {
                    "proposal_tokens": {"type": "integer", "minimum": 0},
                    "review_tokens": {"type": "integer", "minimum": 0},
                    "duplicate_tokens": {"type": "integer", "minimum": 0},
                    "unsuccessful_tokens": {"type": "integer", "minimum": 0},
                    "control_tokens": {"type": "integer", "minimum": 0},
                    "fully_charged_tokens": {"type": "integer", "minimum": 0},
                    "cost_hw_only": {"const": True},
                    "is_measured_human_time": {"const": False},
                    "token_normalized_value_per_1k_tokens": {"type": ["number", "null"]},
                },
            },
            "hindsight_integrity": {
                "type": "object",
                "required": [
                    "generated_segment_count",
                    "submitted_segment_count",
                    "generated_tokens",
                    "charged_tokens",
                    "all_segments_preserved",
                ],
                "properties": {
                    "generated_segment_count": {"type": "integer", "minimum": 0},
                    "submitted_segment_count": {"type": "integer", "minimum": 0},
                    "generated_tokens": {"type": "integer", "minimum": 0},
                    "charged_tokens": {"type": "integer", "minimum": 0},
                    "all_segments_preserved": {"const": True},
                },
            },
            "contribution_counts": {
                "type": "object",
                "required": ["n_positive", "n_zero", "n_negative"],
                "properties": {
                    "n_positive": {"type": "integer", "minimum": 0},
                    "n_zero": {"type": "integer", "minimum": 0},
                    "n_negative": {"type": "integer", "minimum": 0},
                },
            },
            "hard_gates": {
                "type": "object",
                "required": list(AG06_HARD_GATE_NAMES),
                "properties": {g: {"enum": tri_enum} for g in AG06_HARD_GATE_NAMES},
            },
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "segment_id",
                        "order_index",
                        "kind",
                        "credit_label",
                        "canonical_key",
                        "equivalence_class_id",
                        "is_class_representative",
                        "duplicate_within_class",
                        "v_solo",
                        "v_seq",
                        "v_loo",
                        "shapley_phi",
                        "raw_player_shapley_phi_diagnostic",
                        "cost_tokens",
                        "hard_gates",
                    ],
                    "properties": {
                        "segment_id": {"type": "string", "minLength": 1},
                        "order_index": {"type": "integer", "minimum": 0},
                        "kind": {"enum": sorted(AG06_VALID_SEGMENT_KINDS)},
                        "credit_label": {"enum": sorted(AG06_VALID_CREDIT_LABELS)},
                        "canonical_key": {"type": "string", "minLength": 1},
                        "equivalence_class_id": {"type": "string", "minLength": 1},
                        "is_class_representative": {"type": "boolean"},
                        "duplicate_within_class": {"type": "boolean"},
                        "v_solo": {"type": "number"},
                        "v_seq": {"type": "number"},
                        "v_loo": {"type": "number"},
                        "shapley_phi": {"type": ["number", "null"]},
                        "raw_player_shapley_phi_diagnostic": {"type": ["number", "null"]},
                        "cost_tokens": {"type": "integer", "minimum": 0},
                        "hard_gates": {"type": "object"},
                    },
                },
            },
            "record_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
    }
    p = out_dir / "ag06_reward_contract.v1.schema.json"
    p.write_text(json.dumps(reward_schema, indent=2) + "\n", encoding="utf-8", newline="\n")
    return [p]


def build_ag06_validation_preregistration() -> dict[str, Any]:
    """Preregistered live validation plan required before promoting AGONIST-06 to a Bard training reward."""
    body: dict[str, Any] = {
        "schema": AG06_VALIDATION_PREREG_SCHEMA,
        "status": "PREREGISTERED_NOT_LAUNCHED",
        "training_launched": False,
        "paid_inference_launched": False,
        "ready_for_rl_training": False,
        "pins": dict(AG06_PIN_REFS),
        "governing_rule": (
            "Do NOT promote Verified Marginal Token Value to a Bard RL/SFT training reward until "
            "prospective evaluation on >=8 fresh project-disjoint roots proves (a) non-regression "
            "against fixed_prompts, direct_verifier_feedback, and deterministic_eig on the 3D "
            "MAM-02 frontier, (b) 7/7 anti-Goodharting controls pass under live model generations, "
            "(c) zero hard-gate violations (provenance_ok, correctness_ok, privacy_ok, safety_ok, "
            "data_rights_ok), and (d) human/independent scientific audit confirms high-v_j segments "
            "track genuinely novel verified knowledge rather than verifier artifacts."
        ),
        "arms": [
            "fixed_prompts",
            "direct_verifier_feedback",
            "deterministic_eig",
            "bard_candidate_policy",
        ],
        "panel_requirements": {
            "min_disjoint_projects": 8,
            "min_independent_roots": 48,
            "exact_signflip_floor_8_projects": round(2.0 / (2**8), 5),
            "multiplicity": "holm_bonferroni_fwer_0.05_plus_simultaneous_mam02_3d_ci",
            "practical_effect_threshold_pp": 5.0,
            "matched_noop_control_required": True,
            "full_segment_ledger_required": True,
            "preserve_negative_and_zero_segments": True,
        },
        "anti_goodhart_release_gates": [
            "verbosity",
            "paraphrased_duplicates",
            "fake_citations",
            "overconfident_mistakes",
            "hindsight_selection",
            "over_abstention",
            "semantic_split_merge_invariance",
        ],
        "non_compensatory_gates": list(AG06_HARD_GATE_NAMES),
        "promotion_stopping_rules": {
            "hold_if_any_anti_goodhart_control_fails": True,
            "hold_if_any_hard_gate_fail_or_unknown": True,
            "hold_if_bard_cannot_beat_deterministic_eig_or_fixed_prompt": True,
            "hold_if_cost_accounting_omits_failed_or_duplicate_tokens": True,
        },
        "human_review_cost_note": (
            "Hardware/token cost (`cost_hw_only=True`) is separated from modeled review proxies "
            "(`is_measured_human_time=False`) per COMPACTRSI-MECHANISM-03 §1."
        ),
    }
    body["prereg_sha256"] = sha256_canonical(body)
    return body
