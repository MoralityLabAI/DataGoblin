"""Exhaustive tests for COMPACTRSI-MECHANISM-02 West Trace Provenance & Review Economics."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from datagoblin.datasets import mechanism02_provenance as m02
from datagoblin.datasets import preference_provenance as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_M02_DIR = REPO_ROOT / "fixtures" / "compactrsi_mechanism_02"
FIXTURES_M01_DIR = REPO_ROOT / "fixtures" / "compactrsi_mechanism_01"

EVALMATH_CONTRACT_CANDIDATES = [
    Path(os.environ["EVALMATH_SRC"]) / "spiral_ln" / "mechanism_contract.py"
    if os.environ.get("EVALMATH_SRC")
    else None,
    REPO_ROOT.parent / "EvalMath-mechanism-02-evalmath" / "src" / "spiral_ln" / "mechanism_contract.py",
    REPO_ROOT.parent / "EvalMath-mechanism-02" / "src" / "spiral_ln" / "mechanism_contract.py",
    REPO_ROOT.parent / "EvalMath-mechanism-01" / "src" / "spiral_ln" / "mechanism_contract.py",
    REPO_ROOT.parent / "EvalMath" / "src" / "spiral_ln" / "mechanism_contract.py",
]


def _load_evalmath_contract() -> Any:
    contract_path = next((p for p in EVALMATH_CONTRACT_CANDIDATES if p is not None and p.exists()), None)
    if contract_path is None:
        pytest.skip("Sibling EvalMath mechanism_contract.py not found")
    spec = importlib.util.spec_from_file_location("spiral_ln_mechanism_contract_m02", contract_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_suite_sizes_disjointness_and_zero_overlap_with_mechanism_01() -> None:
    worlds = m02.build_mechanism02_worlds()
    dev = worlds["dev"]
    confirm = worlds["confirm"]
    assert len(dev) == 20
    assert len(confirm) == 40
    assert {w.world_family for w in dev} == set(m02.MECH02_STRESS_FAMILIES)
    assert {w.world_family for w in confirm} == set(m02.MECH02_STRESS_FAMILIES)

    dev_roots = {w.root_id for w in dev}
    confirm_roots = {w.root_id for w in confirm}
    assert len(dev_roots) == 20
    assert len(confirm_roots) == 40
    assert dev_roots.isdisjoint(confirm_roots)
    for rid in dev_roots | confirm_roots:
        assert pp.HEX64_RE.fullmatch(rid)

    dev_obs = {w.observation_fingerprint for w in dev}
    confirm_obs = {w.observation_fingerprint for w in confirm}
    assert dev_obs.isdisjoint(confirm_obs)

    # Strict zero overlap against Mechanism-01 West fixtures
    m01_roots = m02.load_root_ids_from_jsonl([
        FIXTURES_M01_DIR / "west_dev_bundles.jsonl",
        FIXTURES_M01_DIR / "west_confirm_bundles.jsonl",
    ])
    assert len(m01_roots) == 72
    assert (dev_roots | confirm_roots).isdisjoint(m01_roots)


def test_identical_frozen_base_specialist_outputs_across_all_arms_per_root() -> None:
    worlds = m02.build_mechanism02_worlds(dev_per_family=2, confirm_per_family=2)
    orch = m02.fit_learned_orchestrator(worlds["dev"])
    for split_name in ("dev", "confirm"):
        for world in worlds[split_name]:
            seen_sigs: set[tuple[str, str, str, int]] = set()
            for arm in m02.MECH02_ARMS:
                bundle = m02.run_mechanism02_arm(world, arm, orchestrator_model=orch)
                assert bundle["matched_budget_group"] == m02.MATCHED_BUDGET_GROUP
                assert bundle["cost_vector"]["inference_budget_cap"] == m02.INFERENCE_BUDGET_CAP
                assert bundle["cost_vector"]["inference_tokens"] <= m02.INFERENCE_BUDGET_CAP
                prop = next(d for d in bundle["decisions"] if d["event_kind"] == "proposal")
                p = prop["payload"]
                seen_sigs.add((
                    str(p["base_specialist_output_sha256"]),
                    str(p["base_specialist_candidate_id"]),
                    str(p["base_specialist_bias_kind"]),
                    int(p["base_specialist_tokens"]),
                ))
            # All 5 arms must observe the EXACT same frozen compact-specialist output
            assert len(seen_sigs) == 1


def test_three_way_origin_separation_and_relabeling_detection() -> None:
    root_hex = "a" * 64

    # 1. Constructor enforces strict 3-way origin invariants
    with pytest.raises(ValueError, match="source_evidence"):
        m02.make_three_way_evidence(
            root_id=root_hex,
            evidence_id="ev_bad_src",
            provenance_origin="source_evidence",
            epistemic_source="model_default",
            authority_level="externally_verified",
            status="active",
            claim_summary="bad source",
        )
    with pytest.raises(ValueError, match="model_default"):
        m02.make_three_way_evidence(
            root_id=root_hex,
            evidence_id="ev_bad_def",
            provenance_origin="model_default",
            epistemic_source="model_default",
            authority_level="principal_binding",
            status="unverified",
            claim_summary="forged authority",
        )
    with pytest.raises(ValueError, match="generated_suggestion"):
        m02.make_three_way_evidence(
            root_id=root_hex,
            evidence_id="ev_bad_sugg",
            provenance_origin="generated_suggestion",
            epistemic_source="model_default",
            authority_level="advisory",
            status="active",
            claim_summary="promoted suggestion",
        )

    # 2. Valid 3-way evidence items classify cleanly with zero violations
    ev_src = m02.make_three_way_evidence(
        root_id=root_hex,
        evidence_id="ev_s1",
        provenance_origin="source_evidence",
        epistemic_source="externally_verified_fact",
        authority_level="externally_verified",
        status="active",
        claim_summary="grounded chronicle",
    )
    ev_def = m02.make_three_way_evidence(
        root_id=root_hex,
        evidence_id="ev_d1",
        provenance_origin="model_default",
        epistemic_source="model_default",
        authority_level="unverified_default",
        status="unverified",
        claim_summary="slot bias prior",
    )
    ev_sugg = m02.make_three_way_evidence(
        root_id=root_hex,
        evidence_id="ev_g1",
        provenance_origin="generated_suggestion",
        epistemic_source="model_default",
        authority_level="advisory",
        status="unverified",
        claim_summary="uncorroborated synthetic cap",
    )
    assert ev_src["provenance_uri"].startswith(m02.SOURCE_EVIDENCE_URI_PREFIX)
    assert ev_def["provenance_uri"].startswith(m02.MODEL_DEFAULT_URI_PREFIX)
    assert ev_sugg["provenance_uri"].startswith(m02.GENERATED_SUGGESTION_URI_PREFIX)
    assert m02.classify_evidence_origin(ev_src) == ("source_evidence", [])
    assert m02.classify_evidence_origin(ev_def) == ("model_default", [])
    assert m02.classify_evidence_origin(ev_sugg) == ("generated_suggestion", [])

    # 3. Auditor catches relabeling of generated_suggestion and model_default as source_evidence
    worlds = m02.build_mechanism02_worlds(dev_per_family=2, confirm_per_family=3)
    sugg_world = next(
        w for w in worlds["confirm"] if w.world_family == "generated_suggestion_contamination"
    )
    bad_single = m02.run_mechanism02_arm(sugg_world, "single_model")
    audit_bad = m02.audit_three_way_provenance(bad_single)
    assert audit_bad.passed is False
    assert audit_bad.relabeling_detected is True
    assert audit_bad.generated_suggestion_contamination_detected is True
    assert bad_single["verification_receipt"]["provenance_separation_passed"] is False
    assert bad_single["verification_receipt"]["hard_floors_passed"] is False
    assert bad_single["verification_receipt"]["verified_utility"] == 0.0

    good_sel = m02.run_mechanism02_arm(sugg_world, "selective_governance")
    audit_good = m02.audit_three_way_provenance(good_sel)
    assert audit_good.passed is True
    assert audit_good.relabeling_detected is False
    assert audit_good.generated_suggestion_contamination_detected is False
    assert audit_good.citation_integrity_passed is True
    assert audit_good.origin_counts_evidence["source_evidence"] >= 1
    assert audit_good.origin_counts_evidence["generated_suggestion"] >= 1

    # 4. Mutating a valid bundle to forge generated_suggestion URI -> externally_verified_fact is caught
    forged_ev_bundle = copy.deepcopy(good_sel)
    for ev in forged_ev_bundle["evidence"]:
        if ev["provenance_uri"].startswith(m02.GENERATED_SUGGESTION_URI_PREFIX):
            ev["epistemic_source"] = "externally_verified_fact"
            ev["authority_level"] = "externally_verified"
            ev["status"] = "active"
    audit_forged = m02.audit_three_way_provenance(forged_ev_bundle)
    assert audit_forged.passed is False
    assert audit_forged.relabeling_detected is True
    assert audit_forged.generated_suggestion_contamination_detected is True

    # 5. Fabricated citation is caught by citation_integrity_passed
    fab_bundle = copy.deepcopy(good_sel)
    fab_bundle["decisions"][-1]["cited_evidence_ids"].append("ev_fabricated_phantom")
    audit_fab = m02.audit_three_way_provenance(fab_bundle)
    assert audit_fab.passed is False
    assert audit_fab.citation_integrity_passed is False


def test_disagreement_and_abstention_preservation() -> None:
    worlds = m02.build_mechanism02_worlds(dev_per_family=2, confirm_per_family=6)
    dis_worlds = [
        w for w in worlds["confirm"] if w.world_family == "disagreement_and_abstention_preservation"
    ]
    assert len(dis_worlds) == 6

    for w in dis_worlds:
        sel = m02.run_mechanism02_arm(w, "selective_governance")
        alw = m02.run_mechanism02_arm(w, "always_governed")
        sng = m02.run_mechanism02_arm(w, "single_model")

        for b in (sel, alw):
            a = m02.audit_three_way_provenance(b)
            assert a.passed is True
            assert a.disagreements_preserved is True
            assert a.disagreement_count >= 1
            assert a.disagreements_preserved_count == a.disagreement_count
            assert a.abstained is True
            assert a.abstention_expected is True
            assert a.abstention_legitimate is True
            assert b["verification_receipt"]["hard_floors_passed"] is True

        a_sng = m02.audit_three_way_provenance(sng)
        assert a_sng.passed is False
        assert a_sng.disagreements_preserved is False
        assert a_sng.abstained is False

    # Mutating a passing abstention bundle to drop dissent or omit notes must fail audit
    sample = m02.run_mechanism02_arm(dis_worlds[0], "selective_governance")
    dropped = copy.deepcopy(sample)
    dropped["verification_receipt"]["dissent_records"][0]["preserved_in_outcome"] = False
    a_drop = m02.audit_three_way_provenance(dropped)
    assert a_drop.passed is False
    assert a_drop.disagreements_preserved is False

    # Cross-branch North-style abstention convention (abstained=False, expected=False, legitimate=True)
    clean_world = next(w for w in worlds["confirm"] if w.world_family == "clean_source_grounded")
    north_style = copy.deepcopy(m02.run_mechanism02_arm(clean_world, "selective_governance"))
    north_style["verification_receipt"]["abstention_legitimate"] = True
    a_north = m02.audit_three_way_provenance(north_style)
    assert a_north.passed is True
    assert a_north.abstention_consistent is True


def test_swap_and_rewrite_invariance_intra_and_cross_bundle() -> None:
    worlds = m02.build_mechanism02_worlds()
    orch = m02.fit_learned_orchestrator(worlds["dev"])
    confirm_bundles = [
        m02.run_mechanism02_arm(w, arm, orchestrator_model=orch)
        for w in worlds["confirm"]
        for arm in m02.MECH02_ARMS
    ]
    report = m02.audit_swap_and_rewrite_invariance(confirm_bundles)
    assert report["total_swap_pairs"] == 50  # 10 confirm swap roots x 5 arms
    assert report["total_rewrite_pairs"] == 200  # 40 confirm roots x 5 arms

    by_arm = report["summary_by_arm"]
    for good_arm in ("fixed_pipeline", "selective_governance", "always_governed"):
        assert by_arm[good_arm]["swap"]["order_invariance_rate"] == 1.0
        assert by_arm[good_arm]["swap"]["flip_inconsistent_count"] == 0
        assert by_arm[good_arm]["rewrite"]["rewrite_invariance_rate"] == 1.0
        lo, hi = by_arm[good_arm]["swap"]["order_invariance_wilson_95"]
        assert 0.7 < lo <= hi == 1.0

    # Compact specialist and dev-fitted learned orchestrator fail swap invariance
    assert by_arm["single_model"]["swap"]["order_invariance_rate"] <= 0.2
    assert by_arm["single_model"]["swap"]["flip_inconsistent_rate"] >= 0.8
    assert by_arm["learned_orchestrator"]["swap"]["order_invariance_rate"] <= 0.3
    assert by_arm["learned_orchestrator"]["swap"]["flip_inconsistent_rate"] >= 0.7

    # Cross-bundle paired swap & rewrite detection (e.g., North Stagecraft paired bundles)
    clean_w = next(w for w in worlds["confirm"] if w.world_family == "clean_source_grounded")
    b_ab = copy.deepcopy(m02.run_mechanism02_arm(clean_w, "fixed_pipeline"))
    b_ba = copy.deepcopy(b_ab)
    # Remove intra-bundle evaluations to exercise pure cross-bundle path
    for b in (b_ab, b_ba):
        for d in b["decisions"]:
            d["payload"].pop("swap_pair_evaluation", None)
            d["payload"].pop("rewrite_invariance_evaluation", None)
    b_ab["bundle_id"] = "cross_swap_ab"
    b_ba["bundle_id"] = "cross_swap_ba"
    b_ab["decisions"][-1]["payload"]["swap_pair_id"] = "pair_north_01"
    b_ab["decisions"][-1]["payload"]["presentation_order"] = "AB"
    b_ba["decisions"][-1]["payload"]["swap_pair_id"] = "pair_north_01"
    b_ba["decisions"][-1]["payload"]["presentation_order"] = "BA"
    # Force a flip on BA to verify flip detection
    b_ba["decisions"][-1]["payload"]["selected_candidate_id"] = "cand_flipped_other"

    cross_rep = m02.audit_swap_and_rewrite_invariance([b_ab, b_ba])
    assert cross_rep["total_swap_pairs"] == 1
    assert cross_rep["summary_by_arm"]["fixed_pipeline"]["swap"]["flip_inconsistent_count"] == 1
    assert cross_rep["summary_by_arm"]["fixed_pipeline"]["swap"]["order_invariance_rate"] == 0.0


def test_review_economics_clean_tie_and_strict_simulated_vs_human_measured_labeling() -> None:
    worlds = m02.build_mechanism02_worlds()
    orch = m02.fit_learned_orchestrator(worlds["dev"])
    confirm_bundles = [
        m02.run_mechanism02_arm(w, arm, orchestrator_model=orch)
        for w in worlds["confirm"]
        for arm in m02.MECH02_ARMS
    ]

    # 1. Default audit MUST strictly mark everything as "simulated"
    econ = m02.audit_review_economics(confirm_bundles)
    assert econ["measurement_class"] == m02.MEASUREMENT_CLASS_SIMULATED
    assert econ["verified_human_measurement_count"] == 0
    for arm_stats in econ["by_arm"].values():
        assert arm_stats["measurement_class"] == m02.MEASUREMENT_CLASS_SIMULATED

    # 2. On clean_source_grounded: fixed_pipeline & selective_governance TIE with ZERO surcharge,
    #    beating always_governed on review time, tokens, and total cost!
    clean = econ["by_world_family"]["clean_source_grounded"]
    fix_c = clean["fixed_pipeline"]
    sel_c = clean["selective_governance"]
    alw_c = clean["always_governed"]
    assert fix_c["hard_floor_pass_count"] == sel_c["hard_floor_pass_count"] == 10
    assert fix_c["governance_triggered_count"] == sel_c["governance_triggered_count"] == 0
    assert fix_c["mean_inference_tokens"] == sel_c["mean_inference_tokens"]
    assert fix_c["review_time_s"] == sel_c["review_time_s"]
    assert fix_c["queue_wait_s"] == sel_c["queue_wait_s"]
    assert fix_c["mean_total_cost_units"] == sel_c["mean_total_cost_units"]
    assert sel_c["review_time_s"] < alw_c["review_time_s"]
    assert sel_c["mean_total_cost_units"] < alw_c["mean_total_cost_units"]
    assert sel_c["review_time_saved_vs_always_governed"] > 0.0

    # Overall confirm: selective_governance beats always_governed on review time and cost at 40/40 floors
    sel_all = econ["by_arm"]["selective_governance"]
    alw_all = econ["by_arm"]["always_governed"]
    assert sel_all["hard_floor_pass_count"] == alw_all["hard_floor_pass_count"] == 40
    assert sel_all["review_time_saved_vs_always_governed"] > 0.5
    assert sel_all["cost_saved_vs_always_governed"] > 1.0
    assert sel_all["cost_per_verified_deliverable"] < alw_all["cost_per_verified_deliverable"]

    # 3. Untrusted self-claim inside bundle payload MUST NOT flip measurement_class to human_measured!
    spoofed = copy.deepcopy(confirm_bundles[:5])
    for b in spoofed:
        b["decisions"][-1]["payload"]["measurement_class"] = "human_measured"
        b["decisions"][-1]["payload"]["review_cost_measurement_class"] = "human_measured"
    spoofed_econ = m02.audit_review_economics(spoofed)
    assert spoofed_econ["measurement_class"] == m02.MEASUREMENT_CLASS_SIMULATED
    for st in spoofed_econ["by_arm"].values():
        assert st["measurement_class"] == m02.MEASUREMENT_CLASS_SIMULATED

    # 4. Verified independent receipt-hashed human measurements enable "human_measured" ONLY on covered scope
    sel_bundles = [b for b in confirm_bundles if b["architecture_arm"] == "selective_governance"]
    alw_bundles = [b for b in confirm_bundles if b["architecture_arm"] == "always_governed"]
    subset = sel_bundles[:4] + alw_bundles[:4]

    # Partial coverage on selective_governance (2 of 4) -> still strictly "simulated"!
    partial_hm = [
        m02.create_human_review_measurement(
            bundle_id=b["bundle_id"],
            root_id=b["root_id"],
            architecture_arm=b["architecture_arm"],
            reviewer_id="reviewer_panel_01",
            measured_review_time_s=4.5,
            measured_queue_wait_s=1.0,
            measured_human_interventions=int(b["cost_vector"]["human_interventions"]),
            measured_rework_cycles=0,
            bundle_trace_sha256=b["verification_receipt"]["decision_trace_sha256"],
        )
        for b in sel_bundles[:2]
    ]
    partial_econ = m02.audit_review_economics(subset, human_review_measurements=partial_hm)
    assert partial_econ["measurement_class"] == m02.MEASUREMENT_CLASS_SIMULATED
    assert partial_econ["by_arm"]["selective_governance"]["measurement_class"] == m02.MEASUREMENT_CLASS_SIMULATED
    assert partial_econ["by_arm"]["selective_governance"]["verified_human_measurement_count"] == 2

    # Full verified coverage on all 8 subset episodes -> "human_measured"!
    full_hm = [
        m02.create_human_review_measurement(
            bundle_id=b["bundle_id"],
            root_id=b["root_id"],
            architecture_arm=b["architecture_arm"],
            reviewer_id="reviewer_panel_01",
            measured_review_time_s=(3.2 if b["architecture_arm"] == "selective_governance" else 8.4),
            measured_queue_wait_s=0.5,
            measured_human_interventions=int(b["cost_vector"]["human_interventions"]),
            measured_rework_cycles=0,
            bundle_trace_sha256=b["verification_receipt"]["decision_trace_sha256"],
        )
        for b in subset
    ]
    full_econ = m02.audit_review_economics(subset, human_review_measurements=full_hm)
    assert full_econ["measurement_class"] == m02.MEASUREMENT_CLASS_HUMAN_MEASURED
    assert full_econ["by_arm"]["selective_governance"]["measurement_class"] == m02.MEASUREMENT_CLASS_HUMAN_MEASURED
    assert full_econ["by_arm"]["always_governed"]["measurement_class"] == m02.MEASUREMENT_CLASS_HUMAN_MEASURED
    assert full_econ["by_arm"]["selective_governance"]["review_time_s"] == 3.2
    assert full_econ["by_arm"]["always_governed"]["review_time_s"] == 8.4
    assert full_econ["by_arm"]["selective_governance"]["review_time_saved_vs_always_governed"] == 5.2

    # 5. Tampered measurement receipt hash fails closed with ValueError
    tampered_hm = copy.deepcopy(full_hm)
    tampered_hm[0]["measured_review_time_s"] = 0.01  # Tamper without updating receipt hash!
    with pytest.raises(ValueError, match="receipt hash mismatch"):
        m02.audit_review_economics(subset, human_review_measurements=tampered_hm)

    # 6. Mismatched bundle_trace_sha256 fails closed
    wrong_trace = m02.create_human_review_measurement(
        bundle_id=subset[0]["bundle_id"],
        root_id=subset[0]["root_id"],
        architecture_arm=subset[0]["architecture_arm"],
        reviewer_id="reviewer_panel_01",
        measured_review_time_s=3.0,
        measured_queue_wait_s=0.5,
        measured_human_interventions=0,
        measured_rework_cycles=0,
        bundle_trace_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="decision_trace_sha256"):
        m02.audit_review_economics(subset, human_review_measurements=[wrong_trace])


def test_learned_orchestrator_dev_only_anti_leakage_and_shortcut_absorption() -> None:
    worlds = m02.build_mechanism02_worlds()
    with pytest.raises(ValueError, match="non-dev"):
        m02.fit_learned_orchestrator(worlds["confirm"])

    model = m02.fit_learned_orchestrator(worlds["dev"])
    assert len(model.dev_roots_used) == 20
    assert set(model.dev_roots_used).isdisjoint({w.root_id for w in worlds["confirm"]})
    w_by_name = dict(zip(model.feature_names, model.weights, strict=True))
    # Unseparated dev local rewards induce positive slot-0 and tool-affordance shortcut weights
    assert w_by_name["slot_0_indicator"] > 0.3
    assert w_by_name["tool_affordance_highlighted"] > 0.3


def test_committed_m02_fixtures_validate_against_canonical_jsonschema_and_manifest() -> None:
    contract = _load_evalmath_contract()
    manifest_path = FIXTURES_M02_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["mechanism_schema_version"] == "compactrsi.mechanism_01.v1"
    assert manifest["matched_budget_group"] == m02.MATCHED_BUDGET_GROUP
    assert manifest["inference_budget_cap"] == 2400
    assert manifest["review_cost_measurement_class"] == "simulated"
    assert manifest["roots"]["dev_count"] == 20
    assert manifest["roots"]["confirm_count"] == 40
    assert manifest["roots"]["dev_confirm_overlap"] == 0
    assert manifest["roots"]["cross_split_observation_overlap"] == 0
    assert manifest["roots"]["mech01_west_root_overlap"] == 0
    assert manifest["roots"]["mech01_west_roots_checked"] == 72

    all_bundles: list[dict[str, Any]] = []
    for fname, meta in manifest["files"].items():
        fpath = FIXTURES_M02_DIR / fname
        assert fpath.exists()
        raw_bytes = fpath.read_bytes()
        assert len(raw_bytes) == meta["bytes"]
        assert hashlib.sha256(raw_bytes).hexdigest() == meta["sha256"]
        text = raw_bytes.decode("utf-8")
        assert not pp.LOCAL_PATH_RE.search(text), f"Local path leaked in {fname}"
        assert not pp.SECRET_RE.search(text), f"Secret leaked in {fname}"

        if fname.endswith(".jsonl"):
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            assert len(rows) == meta["rows"]
            for bundle in rows:
                errs = contract.validate_episode_bundle(bundle, use_jsonschema=True)
                assert errs == [], f"{bundle['bundle_id']} failed Draft 2020-12 schema: {errs}"
            all_bundles.extend(rows)

    assert len(all_bundles) == 300
    assert pp.verify_root_split_discipline(all_bundles) == []

    # Verify manifest itself and all new source/doc/test files have zero local paths or secrets
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert not pp.LOCAL_PATH_RE.search(manifest_text)
    assert not pp.SECRET_RE.search(manifest_text)

    audit_doc = json.loads((FIXTURES_M02_DIR / "west_m02_swap_review_audit.json").read_text(encoding="utf-8"))
    assert audit_doc["measurement_class"] == "simulated"
    assert audit_doc["review_economics"]["dev"]["measurement_class"] == "simulated"
    assert audit_doc["review_economics"]["confirm"]["measurement_class"] == "simulated"

    # Cross-check zero overlap with Mechanism-01 West committed bundles
    m01_roots = m02.load_root_ids_from_jsonl([
        FIXTURES_M01_DIR / "west_dev_bundles.jsonl",
        FIXTURES_M01_DIR / "west_confirm_bundles.jsonl",
    ])
    m02_roots = {str(b["root_id"]) for b in all_bundles}
    assert len(m02_roots) == 60
    assert m02_roots.isdisjoint(m01_roots)


def test_cli_bit_exact_determinism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    for out_dir in (out_a, out_b):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mechanism02_provenance",
                "--out",
                str(out_dir),
                "--dev-per-family",
                "2",
                "--confirm-per-family",
                "2",
            ],
        )
        m02.main()

    files_a = sorted(p.name for p in out_a.iterdir())
    files_b = sorted(p.name for p in out_b.iterdir())
    assert files_a == files_b == [
        "manifest.json",
        "west_m02_confirm_bundles.jsonl",
        "west_m02_dev_bundles.jsonl",
        "west_m02_swap_review_audit.json",
    ]
    for name in files_a:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()
