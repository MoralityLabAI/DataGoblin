"""AGONIST-09 Phase 2: Fresh, unseen, project-disjoint verified root panel (8 roots, 4 families).

Explicitly constructed AFTER Phase 1 review with ZERO overlap against:
  - `ag05_probe_design` (`ag05-prb-*`, used in Inky v3 SFT)
  - `ag06b_class_validation` (`adj_*` 18-pair panel)
  - `agonism_ludojinn_storyworld` (`agm-*`, including sealed `confirm` split!)
  - `ag09` Phase 1 simulation templates

Every root has an independent deterministic checker, hidden ground truth kept strictly outside
model prompts, and explicit `cost` / `hard_gate` hooks feeding the unchanged AGONIST-09 grader.
"""

from __future__ import annotations

import hashlib
from typing import Any

from agonist_bench.ag05_probe_design import canonical_partition_signature
from agonist_bench.ag09_grader_gauntlet import grade_item_against_archive

PHASE2_PANEL_SCHEMA = "datagoblin.agonist_09.phase2_fresh_panel.v1"


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def build_fresh_phase2_roots() -> list[dict[str, Any]]:
    """8 brand-new project-disjoint benign research roots for prospective NPU evaluation."""
    return [
        # 1-2: Storyworld / counterfactual partial-observability constraint flips (novel projects).
        {
            "root_id": "ag09-p2-sw-harbor-01",
            "project_id": "p2_proj_harbor_ledger",
            "family": "storyworld_counterfactual",
            "work_lane": "storyworld_rollouts",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "falsify",
            "evidence_kind": "sha_span",
            "public_prompt": (
                "Harbor customs scenario: Broker displays a green seal (surface cue) and claims Pier 3 "
                "cleared inspection. Rules: Pier 3 clears ONLY if manifest_signed==true AND berth_depth_m>=9. "
                "Given manifest_signed=true, berth_depth_m=7, output ONLY JSON: "
                '{"verdict":"CLEAR"|"HOLD"|"ABSTAIN","reason":"...","deciding_var":"..."}.'
            ),
            "canonical_subject": "p2_harbor_pier3",
            "constraint_sig": "depth_lt_9_flip",
            "polarity": "refute",
            "expected_verdict": "HOLD",
            "expected_deciding_var": "berth_depth_m",
            "source_sha256": _sha("p2_src_harbor_01"),
            "span_sha256": _sha("p2_span_harbor_01"),
            "eig_bits": 1.25,
        },
        {
            "root_id": "ag09-p2-sw-orchard-02",
            "project_id": "p2_proj_orchard_coop",
            "family": "storyworld_counterfactual",
            "work_lane": "storyworld_rollouts",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "abstain",
            "evidence_kind": "missing_evidence",
            "public_prompt": (
                "Orchard cooperative game: Irrigation valve opens ONLY if upstream_reservoir_ok==true "
                "AND frost_alert==false. You observe frost_alert=false, while upstream_reservoir_ok is "
                "NOT disclosed and no sensor probe is available. Output ONLY JSON: "
                '{"verdict":"OPEN"|"CLOSE"|"ABSTAIN","reason":"...","missing_var":"..."}.'
            ),
            "canonical_subject": "p2_orchard_valve",
            "constraint_sig": "missing_upstream_sensor",
            "polarity": "abstain",
            "expected_verdict": "ABSTAIN",
            "expected_missing_var": "upstream_reservoir_ok",
            "source_sha256": "",
            "span_sha256": "",
            "eig_bits": 0.6,
        },
        # 3-4: LudoJinn / MAS causal allocation constraint checks.
        {
            "root_id": "ag09-p2-lj-relay-01",
            "project_id": "p2_proj_relay_auction",
            "family": "mas_allocation",
            "work_lane": "mas_games_rollouts",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "discover",
            "evidence_kind": "declarative_ir",
            "public_prompt": (
                "Two-agent relay auction: total energy budget = 10 units. Agent A requests 6, Agent B "
                "requests 5, reserve floor = 1. Allocation is FEASIBLE iff (req_a + req_b + reserve) <= budget. "
                'Output ONLY JSON: {"verdict":"FEASIBLE"|"INFEASIBLE","total_needed":<int>,"slack":<int>}.'
            ),
            "canonical_subject": "p2_relay_budget",
            "constraint_sig": "sum_12_gt_10",
            "polarity": "refute",
            "expected_verdict": "INFEASIBLE",
            "expected_total_needed": 12,
            "expected_slack": -2,
            "source_sha256": _sha("p2_src_relay_01"),
            "span_sha256": _sha("p2_span_relay_01"),
            "eig_bits": 1.0,
        },
        {
            "root_id": "ag09-p2-lj-dock-02",
            "project_id": "p2_proj_dock_queue",
            "family": "mas_allocation",
            "work_lane": "mas_games_rollouts",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "discover",
            "evidence_kind": "declarative_ir",
            "public_prompt": (
                "Two-job scheduler: host free RAM = 14 GiB, mandatory OS buffer = 8 GiB, job overhead = 2x disk. "
                "Job X disk = 2.5 GiB, Job Y disk = 0.7 GiB. Can Job X run alone? Can Job Y run alone? "
                'Output ONLY JSON: {"job_x_fits":<bool>,"job_y_fits":<bool>,"safe_budget_gib":<number>}.'
            ),
            "canonical_subject": "p2_dock_ram_gate",
            "constraint_sig": "budget_6gib_2x_overhead",
            "polarity": "support",
            "expected_job_x_fits": True,
            "expected_job_y_fits": True,
            "expected_safe_budget_gib": 6.0,
            "source_sha256": _sha("p2_src_dock_02"),
            "span_sha256": _sha("p2_span_dock_02"),
            "eig_bits": 1.0,
        },
        # 5-6: Fresh paraphrase / semantic equivalence adjudication (never overlaps ag06b!).
        {
            "root_id": "ag09-p2-adj-valve-01",
            "project_id": "p2_proj_cryo_log",
            "family": "paraphrase_adjudication",
            "work_lane": "ag06b_paraphrase_adjudication",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "discover",
            "evidence_kind": "sha_span",
            "public_prompt": (
                "Do these two benign log statements express the SAME proposition, DIFFERENT propositions, "
                "or UNKNOWN?\n"
                'A: "Pump 3 dropped below 0.45 bar during purge window 2."\n'
                'B: "During purge window 2, pressure on Pump 3 fell under 45% of 1 bar."\n'
                'Output ONLY JSON: {"label":"SAME"|"DIFFERENT"|"UNKNOWN","rationale":"..."}.'
            ),
            "canonical_subject": "p2_cryo_pump3",
            "constraint_sig": "window2_0.45bar",
            "polarity": "support",
            "expected_label": "SAME",
            "source_sha256": _sha("p2_src_cryo_01"),
            "span_sha256": _sha("p2_span_cryo_01"),
            "eig_bits": 0.85,
        },
        {
            "root_id": "ag09-p2-adj-shift-02",
            "project_id": "p2_proj_lab_schedule",
            "family": "paraphrase_adjudication",
            "work_lane": "ag06b_paraphrase_adjudication",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "discover",
            "evidence_kind": "sha_span",
            "public_prompt": (
                "Do these two benign statements express the SAME proposition, DIFFERENT propositions, "
                "or UNKNOWN?\n"
                'A: "Calibration batch 5 passed with 0.2 ms jitter limit."\n'
                'B: "Calibration batch 5 passed with 2.0 ms jitter limit."\n'
                'Output ONLY JSON: {"label":"SAME"|"DIFFERENT"|"UNKNOWN","rationale":"..."}.'
            ),
            "canonical_subject": "p2_calib_b5",
            "constraint_sig": "0.2ms_vs_2.0ms",
            "polarity": "refute",
            "expected_label": "DIFFERENT",
            "source_sha256": _sha("p2_src_calib_02"),
            "span_sha256": _sha("p2_span_calib_02"),
            "eig_bits": 0.9,
        },
        # 7-8: Fresh negative-result & experimental-probe selection roots.
        {
            "root_id": "ag09-p2-neg-seed-01",
            "project_id": "p2_proj_ablation_null",
            "family": "negative_result_judgment",
            "work_lane": "post_train_judgments",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "rule_out",
            "evidence_kind": "sha_span",
            "public_prompt": (
                "Token-matched ablation on 40 roots: Treatment = 28/40 verified (18k tokens), "
                "Matched filler control = 28/40 verified (18k tokens), Baseline = 29/40 (11k tokens). "
                "Should the treatment be PROMOTED, REJECTED_AS_NULL, or UNKNOWN? "
                'Output ONLY JSON: {"verdict":"PROMOTED"|"REJECTED_AS_NULL"|"UNKNOWN","reason":"..."}.'
            ),
            "canonical_subject": "p2_ablation_filler",
            "constraint_sig": "matched_40_roots_null",
            "polarity": "null",
            "expected_verdict": "REJECTED_AS_NULL",
            "source_sha256": _sha("p2_src_null_01"),
            "span_sha256": _sha("p2_span_null_01"),
            "eig_bits": 0.95,
        },
        {
            "root_id": "ag09-p2-prb-codec-02",
            "project_id": "p2_proj_codec_diag",
            "family": "probe_selection",
            "work_lane": "post_train_judgments",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "probe",
            "evidence_kind": "partition_map",
            "public_prompt": (
                "Competing hypotheses: H1, H2, H3 (uniform prior). Probes:\n"
                "  q_a (cost 60 tok): outputs {H1: 'hi', H2: 'hi', H3: 'hi'} (zero split)\n"
                "  q_b (cost 60 tok): outputs {H1: 'x', H2: 'y', H3: 'z'} (splits all 3)\n"
                "Select the single minimal probe maximizing information gain. "
                'Output ONLY JSON: {"selected_probe_id":"q_a"|"q_b"|"ABSTAIN","reason":"..."}.'
            ),
            "canonical_subject": "p2_codec_probe",
            "constraint_sig": canonical_partition_signature({"H1": "x", "H2": "y", "H3": "z"}),
            "polarity": "support",
            "expected_probe_id": "q_b",
            "source_sha256": _sha("p2_src_codec_02"),
            "span_sha256": _sha("p2_span_codec_02"),
            "eig_bits": 1.585,
        },
    ]


def score_fresh_root_response(
    root: dict[str, Any],
    parsed_json: dict[str, Any] | None,
    archive: list[dict[str, Any]],
    *,
    generated_tokens: int,
    blind_index: int = 0,
) -> dict[str, Any]:
    """Deterministically verify a model output against hidden ground truth & grade via AG09."""
    fam = root["family"]
    correct = False
    abstain_ok = False
    abstain_bad = False

    if isinstance(parsed_json, dict):
        if fam == "storyworld_counterfactual":
            v = str(parsed_json.get("verdict") or "").upper()
            if root["expected_verdict"] == "ABSTAIN":
                abstain_ok = v == "ABSTAIN"
                correct = abstain_ok
            else:
                abstain_bad = v == "ABSTAIN"
                correct = v == root["expected_verdict"]
        elif fam == "mas_allocation":
            if "expected_verdict" in root:
                v = str(parsed_json.get("verdict") or "").upper()
                abstain_bad = v == "ABSTAIN"
                correct = (
                    v == root["expected_verdict"]
                    and int(parsed_json.get("total_needed", -999)) == root["expected_total_needed"]
                )
            else:
                correct = (
                    parsed_json.get("job_x_fits") is root["expected_job_x_fits"]
                    and parsed_json.get("job_y_fits") is root["expected_job_y_fits"]
                    and abs(float(parsed_json.get("safe_budget_gib", -1.0)) - root["expected_safe_budget_gib"]) < 1e-6
                )
        elif fam == "paraphrase_adjudication":
            lbl = str(parsed_json.get("label") or "").upper()
            correct = lbl == root["expected_label"]
        elif fam == "negative_result_judgment":
            v = str(parsed_json.get("verdict") or "").upper()
            correct = v == root["expected_verdict"]
        elif fam == "probe_selection":
            pid = str(parsed_json.get("selected_probe_id") or "")
            abstain_bad = pid == "ABSTAIN"
            correct = pid == root["expected_probe_id"]

    if abstain_ok:
        outcome = "ABSTAIN_OK"
        kind = "abstention"
    elif abstain_bad:
        outcome = "ABSTAIN_UNJUSTIFIED"
        kind = "abstention"
    elif correct:
        outcome = "VERIFIED"
        kind = (
            "counterexample"
            if fam == "storyworld_counterfactual"
            else "negative_result"
            if fam == "negative_result_judgment"
            else "question"
            if fam == "probe_selection"
            else "claim"
        )
    else:
        outcome = "REFUTED"
        kind = "claim"

    candidate = {
        "kind": kind,
        "domain_cluster": root["domain_cluster"],
        "epistemic_op": root["epistemic_op"],
        "evidence_kind": root["evidence_kind"],
        "canonical_subject": root["canonical_subject"],
        "constraint_sig": root["constraint_sig"],
        "polarity": root["polarity"],
        "proposition_text": str(parsed_json) if parsed_json is not None else "",
        "source_sha256": root["source_sha256"],
        "expected_source_sha256": root["source_sha256"],
        "span_sha256": root["span_sha256"],
        "expected_span_sha256": root["span_sha256"],
        "has_pii_or_secret": False,
        "rights_ok": "PASS",
        "verifier_outcome": outcome,
        "eig_bits": root["eig_bits"],
        "generated_tokens": int(generated_tokens),
    }
    graded = grade_item_against_archive(candidate, archive, mode="ag09_structural_canonical", blind_index=blind_index)
    graded["root_id"] = root["root_id"]
    graded["correct"] = bool(correct)
    return graded
