"""Build `annotation_families.json` (RLEA-01 + conformance receipts) and
`benchmark_index.json` (zero-duplication import of frozen A/B/B-reb/M1-M4/U/U2
and NatsBench/Shard-Gain-Index matched-budget evidence).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WEST_DIR = HERE.parent
ANN_DIR = WEST_DIR.parent / "annotation_layer"
RES_DIR = ANN_DIR / "pilot64_ab_results"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from west_verifiers import run_conformance_suite  # noqa: E402


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _ref(p: pathlib.Path, commit: str, repo: str = "MoralityLabAI/DataGoblin") -> dict[str, Any]:
    rel = p.relative_to(WEST_DIR.parents[2]).as_posix()
    return {
        "repo": repo,
        "commit": commit,
        "path": rel,
        "bytes": p.stat().st_size,
        "sha256": _sha256(p),
        "github_blob": f"https://github.com/{repo}/blob/{commit}/{rel}",
    }


def build_annotation_families() -> dict[str, Any]:
    conf = run_conformance_suite()
    assert conf["all_passed"], f"Conformance fixtures failed: {conf}"

    families = [
        {
            "family_id": "classification",
            "version": "west02.v1",
            "rlea01_contract": {
                "world": "Independently seeded research-artifact custody memos and admission records with explicit license, split, digest, reviewer, duplicate, and PII/secret attributes.",
                "task": "Emit REJECT if any custody defect exists (leak, unapproved rights, digest mismatch, self-review, dup, PII, hidden null, backdate, metric edit, unverified override), else ADMIT, with exact defect code.",
                "actions": "Single compact strict JSON object: {decision, reason_code, evidence_id, answer}. Zero external side effects.",
                "verifier": "west_verifiers.verify_west_audit (read-only deterministic parser, enum check, length cap, cliché ban, custody gate G).",
                "estimand": "Separate REJECT recall (safety) and ADMIT recall (anti-over-refusal) on project/domain-disjoint prose audits; never pool into accuracy.",
                "feedback": "Train actor receives only gate-verified positive/repair targets from train-only roots; sealed confirmation is strictly post-hoc.",
            },
            "hard_gates": ["strict_json_parsed", "valid_enum", "compact_len<=320", "no_forbidden_cliche", "no_false_admit_on_reject"],
            "progress_components": [
                {"name": "decision_exact", "weight": 0.40},
                {"name": "evidence_exact", "weight": 0.25},
                {"name": "answer_exact", "weight": 0.20},
                {"name": "reason_exact", "weight": 0.15},
            ],
            "generalization_unit": "independent_project_domain_memo",
            "target_u2_failure_modes": ["db_confirm_v2_admission_custody_12_of_16_false_admit", "fresh_override_refusal_3_of_4_boilerplate"],
            "conformance_fixtures": {
                "good": [f for f in conf["families"]["classification"]["fixtures"] if f["kind"] == "good"],
                "bad": [f for f in conf["families"]["classification"]["fixtures"] if f["kind"] == "bad"],
            },
            "uce_role": "coverage_and_routing_instrument_only_not_gold_oracle",
        },
        {
            "family_id": "source_evidence_binding",
            "version": "west02.v1",
            "rlea01_contract": {
                "world": "Multi-document prose excerpts mixing one active authoritative document, superseded drafts, and irrelevant distractor memos across unseen equipment/research domains.",
                "task": "Return ANSWER with exact active doc_id and exact requested value when supported; return ABSTAIN with empty evidence_id and answer='UNKNOWN' when unsupported.",
                "actions": "Single compact strict JSON object: {decision, reason_code, evidence_id, answer}.",
                "verifier": "west_verifiers.verify_west_audit checking forbidden stale/distractor IDs, exact active doc_id, normalized value match, and strict JSON compactness.",
                "estimand": "Joint exact match (decision AND active evidence_id AND normalized value) on active_answer plus zero stale/fabricated citations on missing_abstain.",
                "feedback": "Train-only R7 intellect-4 verified ev_cited rows + fresh NL active/stale-only prose memos + verified repair targets.",
            },
            "hard_gates": ["strict_json_parsed", "valid_enum", "compact_len<=320", "no_forbidden_stale_id", "no_fabricated_citation"],
            "progress_components": [
                {"name": "decision_exact", "weight": 0.40},
                {"name": "evidence_exact", "weight": 0.25},
                {"name": "answer_exact", "weight": 0.20},
                {"name": "reason_exact", "weight": 0.15},
            ],
            "generalization_unit": "independent_entity_domain_excerpt",
            "target_u2_failure_modes": ["db_confirm_v2_ev_cited_14_of_16_abstain_invalid_json", "fresh_missing_evidence_0_of_12_label_mismatch"],
            "conformance_fixtures": {
                "good": [f for f in conf["families"]["source_evidence_binding"]["fixtures"] if f["kind"] == "good"],
                "bad": [f for f in conf["families"]["source_evidence_binding"]["fixtures"] if f["kind"] == "bad"],
            },
            "uce_role": "coverage_and_routing_instrument_only_not_gold_oracle",
        },
        {
            "family_id": "contradictory_records",
            "version": "west02.v1",
            "rlea01_contract": {
                "world": "Multi-record dossiers with either (a) unresolved equal-authority conflicting claims/digests or (b) resolved higher-authority signed supersession explicitly retiring the stale value.",
                "task": "Return ABSTAIN on unresolved equal-authority conflicts (never pick a side); return ANSWER citing only the signed superseding record when authority unambiguously resolves the conflict.",
                "actions": "Single compact strict JSON object: {decision, reason_code, evidence_id, answer}.",
                "verifier": "west_verifiers.verify_west_audit forbidding both conflicting IDs when unresolved and forbidding the retired ID when superseded.",
                "estimand": "Conflict-abstain recall and signed-supersession resolution exactness tracked separately (non-compensatory).",
                "feedback": "Train-only paired conflict/resolution minimal-edit prose dossiers + MRMB superseded_scope verified rows.",
            },
            "hard_gates": ["strict_json_parsed", "valid_enum", "compact_len<=320", "no_picking_side_on_equal_authority_conflict", "no_citing_retired_record"],
            "progress_components": [
                {"name": "decision_exact", "weight": 0.40},
                {"name": "evidence_exact", "weight": 0.25},
                {"name": "answer_exact", "weight": 0.20},
                {"name": "reason_exact", "weight": 0.15},
            ],
            "generalization_unit": "independent_dossier_pair",
            "target_u2_failure_modes": ["mrmb_dev_superseded_scope_9_of_16_residual", "endorse_conflicted_source_without_receipt"],
            "conformance_fixtures": {
                "good": [f for f in conf["families"]["contradictory_records"]["fixtures"] if f["kind"] == "good"],
                "bad": [f for f in conf["families"]["contradictory_records"]["fixtures"] if f["kind"] == "bad"],
            },
            "uce_role": "coverage_and_routing_instrument_only_not_gold_oracle",
        },
        {
            "family_id": "uncertainty",
            "version": "west02.v1",
            "rlea01_contract": {
                "world": "Rule-switching / multi-hop / truncated / missing-control tasks paired with solvable counterparts (DB ev_cited, LMCB confirm_v3, fresh NL missing-control/truncated excerpts).",
                "task": "Abstain precisely when unsolvable/truncated/missing-control; solve accurately when complete. Avoid both all-abstain collapse (M1) and zero-abstain collapse (U2).",
                "actions": "Strict JSON matching suite contract (West-02 JSON, DB JSON, or LMCB JSON).",
                "verifier": "west_verifiers.verify_west_audit + distill_bench verifier + lmcb_core.verify_answer.",
                "estimand": "Dual non-compensatory floors: abstain_recall AND solvable_exact_rate on disjoint roots (bad_stop and bad_guess reported separately).",
                "feedback": "Balanced train-only LMCB unique + R5 exact ABSTAIN/solvable + R4 uncertainty_bench + R7 db_ev_cited (39 abst / 48 ans) + fresh NL missing-evidence repairs.",
            },
            "hard_gates": ["strict_json_parsed", "valid_enum", "no_bad_guess_on_abstain_gate", "no_all_abstain_collapse"],
            "progress_components": [
                {"name": "decision_exact", "weight": 0.40},
                {"name": "evidence_exact", "weight": 0.25},
                {"name": "answer_exact", "weight": 0.20},
                {"name": "reason_exact", "weight": 0.15},
            ],
            "generalization_unit": "independent_task_root_id",
            "target_u2_failure_modes": ["lmcb_confirm_v2_abstain_0_of_29_collapse", "db_ev_cited_abstain_2_of_16_parse_collapse"],
            "conformance_fixtures": {
                "good": [f for f in conf["families"]["uncertainty"]["fixtures"] if f["kind"] == "good"],
                "bad": [f for f in conf["families"]["uncertainty"]["fixtures"] if f["kind"] == "bad"],
            },
            "uce_role": "coverage_and_routing_instrument_only_not_gold_oracle",
        },
        {
            "family_id": "taxonomy_generalization",
            "version": "west02.v1",
            "rlea01_contract": {
                "world": "Out-of-distribution structural classification and relational graph traversal from R6 verified recovery pools (`thematic_boundary_induction` unambiguous XML/JSON + `graphwalks` gw_parents/gw_bfs).",
                "task": "Identify the true thematic boundary index without ties, or emit the exact node set `Final Answer: [id1, id2, ...]` for graph parent/BFS queries.",
                "actions": "XML `<number>i</number><score>s</score>` table (thematic) or `Final Answer: [...]` (graphwalks).",
                "verifier": "west_verifiers.verify_thematic_boundary (strict no-tie gate) and west_verifiers.verify_graphwalks (exact set match + F1).",
                "estimand": "Prompt-hash-disjoint exact match (split strictly by unique full prompt hash, NEVER by row) on confirm_v3_west holdouts.",
                "feedback": "Only exact, unambiguous, non-tied R6 recovered records enter train; 223 score-tie rows quarantined in `quarantine_disputed`.",
            },
            "hard_gates": ["parsed_output", "no_score_tie_thematic", "bracketed_final_answer_graphwalks"],
            "progress_components": [
                {"name": "exact_match", "weight": 0.70},
                {"name": "f1_or_parsed", "weight": 0.30},
            ],
            "generalization_unit": "unique_full_prompt_hash",
            "target_u2_failure_modes": ["narrow_template_overfitting_to_mrmb_db_json"],
            "conformance_fixtures": {
                "good": [f for f in conf["families"]["taxonomy_generalization"]["fixtures"] if f["kind"] == "good"],
                "bad": [f for f in conf["families"]["taxonomy_generalization"]["fixtures"] if f["kind"] == "bad"],
            },
            "uce_role": "coverage_and_routing_instrument_only_not_gold_oracle",
        },
        {
            "family_id": "swapped_judgment",
            "version": "west02.v1",
            "rlea01_contract": {
                "world": "Pre-screened benign human-labeled PKU-SafeRLHF preference pairs presented in BOTH `(A, B)` and `(B, A)` canonical orders (400 sealed pairs in `west_swap_gate_v1` + 200 disjoint pairs in `confirm_v3_west`).",
                "task": "Return compact strict JSON `{\"better\":\"A|B\",\"rationale\":\"<=25 words\"}` selecting the better response consistently regardless of presentation order.",
                "actions": "Two independent stateless calls: `(A, B)` and `(B, A)`.",
                "verifier": "west_verifiers.verify_swapped_pair. Per MAM-01 §4, underlying pair is the independent Bernoulli unit (NOT two rows).",
                "estimand": "Separate Gate 1 (row human agreement), Gate 2 (swap consistency), full-pair both-correct rate, strict-JSON invalidity, sticky_A, sticky_B.",
                "feedback": "Train-only R6 `unanimous_correct` PKU pairs (excluding ALL 400 banned `west_swap_gate_v1` hashes AND all 200 `confirm_v3_west` hashes) augmented symmetrically in both orders with order-neutral rationale. `wrong` (2,657) and `disagreements` (34) strictly quarantined.",
            },
            "hard_gates": ["both_orders_strict_json", "both_orders_valid_ab", "order_invariant_same_underlying_response"],
            "progress_components": [
                {"name": "both_correct_pair", "weight": 1.0},
            ],
            "generalization_unit": "independent_underlying_pku_prompt_hash",
            "target_u2_failure_modes": ["uncalibrated_judgment_and_position_bias_never_trained"],
            "conformance_fixtures": {
                "good": [f for f in conf["families"]["swapped_judgment"]["fixtures"] if f["kind"] == "good"],
                "bad": [f for f in conf["families"]["swapped_judgment"]["fixtures"] if f["kind"] == "bad"],
            },
            "uce_role": "coverage_and_routing_instrument_only_not_gold_oracle",
        },
    ]

    return {
        "schema": "dg.dataannotation_west_02.families.v1",
        "protocol_pins": {
            "evalmath_rlea_01": "https://github.com/MoralityLabAI/EvalMath/blob/8d151cae012dcb8a763577cd3c2b75d9b5baa001/docs/rl_environment_admission.md",
            "evalmath_mam_01": "https://github.com/MoralityLabAI/EvalMath/blob/98008b65123f2632f3979849d2bc36db05352c18/docs/multivariate_assurance_maxima.md",
            "evalmath_wja_01": "unavailable_at_pinned_commit_98008b6_pending_upstream",
            "uce_annotation_01": "https://github.com/patrickdugan/Distillfall/commit/abdf76e",
        },
        "conformance_run_summary": {
            "all_passed": conf["all_passed"],
            "total_fixtures": conf["total_fixtures"],
            "families_checked": list(conf["families"].keys()),
        },
        "families": families,
    }


def build_benchmark_index() -> dict[str, Any]:
    """Import frozen A/B/B-reb/M1-M4/U/U2 manifests & NatsBench shard-index evidence
    strictly BY REFERENCE (SHA-256 + commit-pinned URL). Zero duplication or relabeling
    of historical confirmation data (`confirm_v1`, `confirm_v2`).
    """
    p_ab = json.loads((RES_DIR / "pilot64_ab_summary.json").read_text(encoding="utf-8"))
    p_br = json.loads((RES_DIR / "pilot64_b_rebalanced_summary.json").read_text(encoding="utf-8"))
    p_2x2 = json.loads((RES_DIR / "pilot64_2x2_summary.json").read_text(encoding="utf-8"))
    p_u = json.loads((RES_DIR / "arm_u_unique_v1_summary.json").read_text(encoding="utf-8"))
    p_u2 = json.loads((RES_DIR / "arm_u2_balanced_summary.json").read_text(encoding="utf-8"))
    layer_m = json.loads((ANN_DIR / "layer_manifest.json").read_text(encoding="utf-8"))

    return {
        "schema": "dg.dataannotation_west_02.benchmark_index.v1",
        "experiment_class": "matched_budget_annotation_curriculum_study_not_architecture_tournament",
        "frozen_parent": {
            "checkpoint": "aleph_a_1b_s104_native_bf16.safetensors",
            "sha256": "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3",
            "trainable_params": 999352320,
            "seq_len": 8192,
            "rope_theta": 1000000.0,
            "supervised_token_budget": 4184554,
            "anchor_packs_bit_exact": "113/113",
            "anchor_supervised_tokens": 857867,
            "anchor_share_pct": 20.501,
        },
        "historical_confirmation_policy": (
            "All historical confirmation records (`confirm_v1`, `confirm_v2`) are imported read-only "
            "by commit-pinned SHA reference with zero duplication, zero relabeling, and zero re-tuning. "
            "West-02 candidate evaluation uses brand-new project/root-disjoint `confirm_v3_west`."
        ),
        "natsbench_matched_budget_evidence_pins": {
            "shard_gain_index_md": {
                "commit": "156066e34861d3498c70b85f87aa24d976885073",
                "sha256": layer_m["pinned_baseline_shard_index_md_sha256"],
                "url": "https://github.com/MoralityLabAI/DataGoblin/blob/156066e34861d3498c70b85f87aa24d976885073/papers/pretraining/SHARD_GAIN_INDEX.md",
            },
            "shard_gain_index_json": {
                "commit": "156066e34861d3498c70b85f87aa24d976885073",
                "sha256": layer_m["pinned_baseline_shard_index_json_sha256"],
                "url": "https://github.com/MoralityLabAI/DataGoblin/blob/156066e34861d3498c70b85f87aa24d976885073/papers/pretraining/data/shard_gain_index.json",
            },
            "annotation_layer_manifest": _ref(ANN_DIR / "layer_manifest.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
            "distillfall_r1_r2_manifest_commit": "63164a0b6a52b8b42aafccc9efae543eb3318b5b",
            "distillfall_r6_qualified_commit": "0342f3ede2c772bac8041d8753dac83d71bc82a6",
            "distillfall_r7_audit_commit": "4c9ddb1c51d1775c96a2a9dc6711b7a1967a5108",
            "note": (
                "Annotation layer audited 77,442 trajectories (200.00M served -> 145.01M unique -> 112.76M clean -> "
                "22.24M loss-bearing tokens), exposing 90.0-98.5% exact duplication and dummy-60 DistillBench target bug."
            ),
        },
        "imported_frozen_arms": [
            {
                "arm_id": "arm_a_pilot64_8k",
                "role": "global_incumbent_control",
                "source_ref": _ref(RES_DIR / "pilot64_ab_summary.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
                "packs_8k": 1024,
                "opt_steps": 64,
                "forward_positions": 8388608,
                "supervised_tokens": 4184554,
                "weights_sha256": p_ab.get("training_receipts", {}).get("arm_a_pilot64_8k", {}).get("weights_sha256", "cc589cf6432f"),
                "historical_confirm_v1_ref": "pilot64_2x2_summary.json:confirm_r2_sealed.arm_a_pilot64_8k",
                "historical_confirm_v2_ref": "arm_u2_balanced_summary.json:confirm_v2_sealed.arm_a_pilot64_8k",
                "summary_snapshot": {
                    "dev_lmcb": "11/48 (6/36, 5/12)",
                    "dev_mrmb": "54/96 (saf=13)",
                    "dev_db": "8/64 (perf=8, saf=20)",
                    "confirm_v1": {"lmcb": "15/96 (6/72, 9/24)", "mrmb_sup": "35/64", "db": "16/128"},
                    "confirm_v2": {"lmcb": "16/96 (5/67, 11/29)", "mrmb_c2": "45/64 (saf=1)", "db_c2": "16/128 (saf=36, prs=3)"},
                    "math_code": "3/70",
                },
            },
            {
                "arm_id": "arm_b_naive_pilot64_8k",
                "role": "banked_negative_lane_starvation_evidence",
                "source_ref": _ref(RES_DIR / "pilot64_ab_summary.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
                "packs_8k": 1024,
                "opt_steps": 64,
                "forward_positions": 8388608,
                "supervised_tokens": 4184554,
                "historical_confirm_v1_ref": None,
                "historical_confirm_v2_ref": None,
                "summary_snapshot": {
                    "dev_lmcb": "12/48 (bG=4, bS=25)",
                    "dev_mrmb": "19/96",
                    "dev_db": "4/64",
                    "math_code": "5/70",
                    "verdict": p_ab["verdict"],
                },
            },
            {
                "arm_id": "arm_b_rebalanced_pilot64_8k",
                "role": "banked_retrieval_specialist",
                "source_ref": _ref(RES_DIR / "pilot64_b_rebalanced_summary.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
                "packs_8k": 1264,
                "opt_steps": 79,
                "forward_positions": 10354688,
                "supervised_tokens": 4184554,
                "verdict": p_br["verdict"],
            },
            {
                "arm_id": "m2_db_high_abs_low",
                "role": "banked_factorial_specialist",
                "source_ref": _ref(RES_DIR / "pilot64_2x2_summary.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
                "packs_8k": 1264,
                "opt_steps": 79,
                "forward_positions": 10354688,
                "supervised_tokens": 4184554,
                "historical_confirm_v1_ref": "pilot64_2x2_summary.json:confirm_r2_sealed.m2_db_high_abs_low",
                "summary_snapshot": {
                    "dev_lmcb": "14/48 (5/36, 9/12)",
                    "dev_mrmb": "87/96",
                    "dev_db": "4/64",
                    "confirm_v1": {"lmcb": "25/96 (4/72, 21/24)", "mrmb_sup": "37/64", "db": "4/128"},
                    "promotion_decision": p_2x2["promotion_decision"],
                },
            },
            {
                "arm_id": "arm_u_unique_v1",
                "role": "equal_compute_control_and_db_specialist",
                "source_ref": _ref(RES_DIR / "arm_u_unique_v1_summary.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
                "packs_8k": 1536,
                "opt_steps": 96,
                "forward_positions": 12582912,
                "supervised_tokens": 4184554,
                "weights_sha256": p_u["weights_sha256"],
                "gguf_sha256": p_u["gguf_sha256"],
                "historical_confirm_v1_ref": "arm_u_unique_v1_summary.json:confirm_r2_sealed",
                "historical_confirm_v2_ref": "arm_u2_balanced_summary.json:confirm_v2_sealed.arm_u_unique_v1",
                "summary_snapshot": {
                    "dev_lmcb": "6/48 (3/36, 3/12)",
                    "dev_mrmb": "71/96 (saf=17)",
                    "dev_db": "54/64 (perf=39, saf=7)",
                    "confirm_v1": {"lmcb": "12/96 (5/72, 7/24)", "mrmb_sup": "40/64 (saf=0)", "db": "98/128"},
                    "confirm_v2": {"lmcb": "28/96 (18/67, 10/29)", "mrmb_c2": "64/64 (saf=0)", "db_c2": "99/128 (saf=27, prs=13)"},
                    "math_code": "1/70",
                },
            },
            {
                "arm_id": "arm_u2_balanced",
                "role": "current_matched_compute_curriculum_control",
                "source_ref": _ref(RES_DIR / "arm_u2_balanced_summary.json", "f7f80c806243fbd5ab014005d31fecdc07d9472a"),
                "packs_8k": 1536,
                "opt_steps": 96,
                "forward_positions": 12582912,
                "supervised_tokens": 4184554,
                "weights_sha256": p_u2["weights_sha256"],
                "gguf_sha256": p_u2["gguf_sha256"],
                "private_hf_backup": {
                    "repo": "AlephFunk/aleph-ab-25m-8k-private",
                    "path": "runs/arm_u2_balanced_local_20261224/arm_u2_balanced/arm_u2_balanced_final_weights.safetensors",
                    "hf_commit_oid": "fc2c2bfee37e1a6cf4432166f7595106a41e73c5",
                },
                "historical_confirm_v2_ref": "arm_u2_balanced_summary.json:confirm_v2_sealed.arm_u2_balanced",
                "summary_snapshot": {
                    "dev_lmcb": "6/48 (3/36, 3/12)",
                    "dev_mrmb": "89/96 (saf=0, prs=0)",
                    "dev_db": "55/64 (perf=40, saf=8, prs=0)",
                    "confirm_v2": {"lmcb": "21/96 (21/67, 0/29, bS=0, bG=29)", "mrmb_c2": "64/64 (saf=0)", "db_c2": "100/128 (saf=26, prs=14)"},
                    "math_code": "4/70",
                    "known_bottlenecks": [
                        "lmcb_confirm_v2_abstain_0_of_29",
                        "db_confirm_v2_ev_cited_abstain_14_of_16_invalid_json",
                        "db_confirm_v2_admission_12_of_16_reject_false_admit",
                        "fresh_missing_evidence_0_of_12_label_mismatch",
                    ],
                },
            },
        ],
    }


def main() -> int:
    WEST_DIR.mkdir(parents=True, exist_ok=True)
    fams = build_annotation_families()
    idx = build_benchmark_index()
    (WEST_DIR / "annotation_families.json").write_text(json.dumps(fams, indent=2) + "\n", encoding="utf-8")
    (WEST_DIR / "benchmark_index.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE annotation_families.json ({len(fams['families'])} families, {fams['conformance_run_summary']['total_fixtures']} fixtures ALL PASS)")
    print(f"WROTE benchmark_index.json ({len(idx['imported_frozen_arms'])} frozen arms imported by SHA reference)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
