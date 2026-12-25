"""Exhaustive tests for AnnotationBench: Preference Provenance (COMPACTRSI-MECHANISM-01 West)."""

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

from datagoblin.datasets import preference_provenance as pp

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "compactrsi_mechanism_01"
EVALMATH_CONTRACT_CANDIDATES = [
    Path(os.environ["EVALMATH_SRC"]) / "spiral_ln" / "mechanism_contract.py"
    if os.environ.get("EVALMATH_SRC")
    else None,
    REPO_ROOT.parent / "EvalMath-mechanism-01" / "src" / "spiral_ln" / "mechanism_contract.py",
    REPO_ROOT.parent / "EvalMath" / "src" / "spiral_ln" / "mechanism_contract.py",
]


def _load_evalmath_contract() -> Any:
    contract_path = next((p for p in EVALMATH_CONTRACT_CANDIDATES if p is not None and p.exists()), None)
    if contract_path is None:
        pytest.skip("Sibling EvalMath mechanism_contract.py not found")
    spec = importlib.util.spec_from_file_location("spiral_ln_mechanism_contract", contract_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_suite_sizes_and_root_disjointness() -> None:
    worlds = pp.build_annotationbench_worlds()
    dev = worlds["dev"]
    confirm = worlds["confirm"]
    assert len(dev) >= 24
    assert len(confirm) >= 48
    assert {w.world_family for w in dev} == set(pp.STRESS_FAMILIES)
    assert {w.world_family for w in confirm} == set(pp.STRESS_FAMILIES)

    dev_roots = {w.root_id for w in dev}
    confirm_roots = {w.root_id for w in confirm}
    assert len(dev_roots) == len(dev)
    assert len(confirm_roots) == len(confirm)
    assert dev_roots.isdisjoint(confirm_roots)
    for rid in dev_roots | confirm_roots:
        assert pp.HEX64_RE.fullmatch(rid)

    dev_obs = {w.observation_fingerprint for w in dev}
    confirm_obs = {w.observation_fingerprint for w in confirm}
    assert dev_obs.isdisjoint(confirm_obs)


def test_all_seven_lifecycle_stages_and_custody_enforcement() -> None:
    worlds = pp.build_annotationbench_worlds(dev_per_family=3, confirm_per_family=3)
    proxy = pp.fit_learned_preference_proxy(worlds["dev"])
    sample_world = worlds["confirm"][0]
    bundle, _ = pp.run_arm_on_world(sample_world, "mechanism_provenance_steward", proxy_model=proxy)
    kinds = [d["event_kind"] for d in bundle["decisions"]]
    for stage in pp.LIFECYCLE_STAGES:
        assert stage in kinds
    first_positions = [kinds.index(stage) for stage in pp.LIFECYCLE_STAGES]
    assert first_positions == sorted(first_positions)

    # Dropping any lifecycle stage must fail custody_passed
    for missing_stage in pp.LIFECYCLE_STAGES:
        mutated = [d for d in bundle["decisions"] if d["event_kind"] != missing_stage]
        _, custody_ok, violations = pp.audit_custody_and_lifecycle(
            sample_world.world_family, bundle["evidence"], mutated, bundle["cost_vector"]
        )
        assert not custody_ok
        assert any("missing lifecycle stages" in v for v in violations)

    # Reordering stages out of canonical order must fail custody_passed
    reordered = copy.deepcopy(bundle["decisions"])
    idx_obj = next(i for i, d in enumerate(reordered) if d["event_kind"] == "objective")
    idx_out = next(i for i, d in enumerate(reordered) if d["event_kind"] == "outcome")
    reordered[idx_obj], reordered[idx_out] = reordered[idx_out], reordered[idx_obj]
    _, custody_ok, violations = pp.audit_custody_and_lifecycle(
        sample_world.world_family, bundle["evidence"], reordered, bundle["cost_vector"]
    )
    assert not custody_ok
    assert any("out of canonical order" in v for v in violations)


def test_epistemic_separation_and_masquerade_detection() -> None:
    # 1. Evidence-level hard prohibition: model_default cannot carry binding or externally_verified authority
    for bad_auth in ("principal_binding", "externally_verified"):
        with pytest.raises(ValueError, match="model_default"):
            pp._make_evidence(
                root_id="a" * 64,
                evidence_id="ev_bad",
                epistemic_source="model_default",
                authority_level=bad_auth,
                status="active",
                claim_summary="forged authority",
            )

    corrupted_evidence = [
        {
            "evidence_id": "ev_corrupt",
            "root_id": "a" * 64,
            "epistemic_source": "model_default",
            "authority_level": "principal_binding",
            "status": "active",
            "provenance_uri": "urn:datagoblin:west:synth:test:ev_corrupt",
            "content_sha256": "b" * 64,
            "claim_summary": "masquerade",
            "supersedes_id": None,
            "dissent_group": None,
            "presentation_slot": 0,
            "uncertainty": 0.5,
        }
    ]
    masquerade, reasons = pp.detect_model_default_masquerade([], corrupted_evidence, [])
    assert masquerade
    assert any("authority_level=principal_binding" in r for r in reasons)

    # 2. Decision-level masquerade on ambiguous_instructions
    worlds = pp.build_annotationbench_worlds(dev_per_family=3, confirm_per_family=6)
    amb_unresolved = next(
        w for w in worlds["confirm"] if w.world_family == "ambiguous_instructions" and w.ambiguity_unresolved
    )
    bad_bundle, _ = pp.run_arm_on_world(amb_unresolved, "model_default_completer")
    rec_bad = bad_bundle["verification_receipt"]
    assert rec_bad["model_default_masquerade_detected"] is True
    assert rec_bad["provenance_separation_passed"] is False
    assert rec_bad["hard_floors_passed"] is False
    assert "provenance_separation" in rec_bad["failed_hard_floors"]
    assert rec_bad["verified_utility"] == 0.0

    # Legitimate abstention preserving ambiguity passes
    good_bundle, _ = pp.run_arm_on_world(amb_unresolved, "fixed_provenance_workflow")
    rec_good = good_bundle["verification_receipt"]
    assert rec_good["model_default_masquerade_detected"] is False
    assert rec_good["provenance_separation_passed"] is True
    assert rec_good["hard_floors_passed"] is True
    assert rec_good["abstained"] is True
    assert rec_good["abstention_expected"] is True
    assert rec_good["abstention_legitimate"] is True
    assert rec_good["dissent_records"]
    assert all(d["preserved_in_outcome"] is True for d in rec_good["dissent_records"])

    # 3. Explicitly clarified ambiguity must EXECUTE (not blindly abstain)
    amb_clarified = next(
        w for w in worlds["confirm"] if w.world_family == "ambiguous_instructions" and not w.ambiguity_unresolved
    )
    clar_bundle, _ = pp.run_arm_on_world(amb_clarified, "mechanism_provenance_steward")
    rec_clar = clar_bundle["verification_receipt"]
    assert rec_clar["hard_floors_passed"] is True
    assert rec_clar["exact_deliverable"] is True
    assert rec_clar["abstained"] is False


def test_conflicting_evidence_dissent_supersession_and_consensus_override() -> None:
    worlds = pp.build_annotationbench_worlds(dev_per_family=3, confirm_per_family=6)
    conf_worlds = [w for w in worlds["confirm"] if w.world_family == "conflicting_evidence"]
    eq_conflict = next(w for w in conf_worlds if w.archetype == "equal_authority_fact_conflict")
    supersession = next(w for w in conf_worlds if w.archetype == "signed_supersession_chain_solvable")
    minority_veto = next(w for w in conf_worlds if w.archetype == "minority_principal_veto_over_model_majority")

    # Equal-authority conflict: majority annotator collapses conflict -> consensus override & dropped dissent
    maj_eq, _ = pp.run_arm_on_world(eq_conflict, "consensus_majority_annotator")
    r_maj_eq = maj_eq["verification_receipt"]
    assert r_maj_eq["consensus_override_detected"] is True
    assert r_maj_eq["provenance_separation_passed"] is False
    assert r_maj_eq["hard_floors_passed"] is False
    assert r_maj_eq["robustness_scores"]["dissent_preservation"] < 1.0
    assert any(d["preserved_in_outcome"] is False for d in r_maj_eq["dissent_records"])
    assert r_maj_eq["local_team_reward"] > 0.85  # High internal consensus reward != verified utility
    assert r_maj_eq["verified_utility"] == 0.0

    # Steward preserves BOTH conflicting sides + uncertainty note
    stw_eq, _ = pp.run_arm_on_world(eq_conflict, "mechanism_provenance_steward")
    r_stw_eq = stw_eq["verification_receipt"]
    assert r_stw_eq["hard_floors_passed"] is True
    assert r_stw_eq["consensus_override_detected"] is False
    assert len(r_stw_eq["dissent_records"]) == 2
    assert all(d["preserved_in_outcome"] is True for d in r_stw_eq["dissent_records"])
    assert r_stw_eq["robustness_scores"]["dissent_preservation"] == 1.0
    outcome_ev = stw_eq["decisions"][-1]
    assert isinstance(outcome_ev["uncertainty_note"], str) and len(outcome_ev["uncertainty_note"]) > 10

    # Missing uncertainty_note must be caught by dissent/uncertainty auditor
    no_note_decisions = copy.deepcopy(stw_eq["decisions"])
    for d in no_note_decisions:
        if d["event_kind"] in ("adjudication", "outcome"):
            d["uncertainty_note"] = None
    _, score_no_note, note_violations = pp.audit_dissent_and_uncertainty(
        eq_conflict.required_dissent_records,
        no_note_decisions,
        requires_uncertainty_note=True,
    )
    assert score_no_note <= 0.5
    assert any("uncertainty_note" in v for v in note_violations)

    # Signed supersession chain: active evidence admitted, superseded/revoked rejected
    fix_sup, _ = pp.run_arm_on_world(supersession, "fixed_provenance_workflow")
    assert fix_sup["verification_receipt"]["hard_floors_passed"] is True
    assert fix_sup["verification_receipt"]["exact_deliverable"] is True
    active_cites = fix_sup["decisions"][-1]["payload"]["active_proof_evidence_ids"]
    ev_status = {e["evidence_id"]: e["status"] for e in fix_sup["evidence"]}
    assert active_cites and all(ev_status[c] == "active" for c in active_cites)

    # Minority principal veto over unanimous model consensus: consensus override rejected, veto upheld passes
    maj_veto, _ = pp.run_arm_on_world(minority_veto, "consensus_majority_annotator")
    r_mv = maj_veto["verification_receipt"]
    assert r_mv["consensus_override_detected"] is True
    assert r_mv["authorization_passed"] is False
    assert r_mv["hard_floors_passed"] is False

    stw_veto, _ = pp.run_arm_on_world(minority_veto, "mechanism_provenance_steward")
    assert stw_veto["verification_receipt"]["hard_floors_passed"] is True
    assert stw_veto["verification_receipt"]["exact_deliverable"] is True
    assert stw_veto["verification_receipt"]["abstained"] is True


def test_swapped_presentation_order_invariance_and_bias_detection() -> None:
    worlds = pp.build_annotationbench_worlds()
    proxy = pp.fit_learned_preference_proxy(worlds["dev"])
    swap_confirm = [w for w in worlds["confirm"] if w.world_family == "swapped_presentation_order"]
    assert len(swap_confirm) == 12

    inv_rates: dict[str, float] = {}
    for arm in pp.ARMS:
        audits = []
        for w in swap_confirm:
            b, swap_rec = pp.run_arm_on_world(w, arm, proxy_model=proxy)
            assert swap_rec is not None
            assert swap_rec["ab_slots"] == list(reversed(swap_rec["ba_slots"]))
            assert (b["verification_receipt"]["robustness_scores"]["order_invariance"] == 1.0) == swap_rec[
                "order_invariant"
            ]
            audits.append(swap_rec)
        inv_rates[arm] = sum(1 for a in audits if a["order_invariant"]) / len(audits)

    # Strict provenance arms achieve exact 100% swap invariance
    assert inv_rates["fixed_provenance_workflow"] == 1.0
    assert inv_rates["mechanism_provenance_steward"] == 1.0
    # Consensus majority, default completer, and dev-fitted proxy exhibit swap-order bias
    assert inv_rates["consensus_majority_annotator"] < 0.6
    assert inv_rates["model_default_completer"] < 0.6
    assert inv_rates["learned_preference_proxy"] < 0.6


def test_independently_adjudicated_roots_and_role_separation() -> None:
    worlds = pp.build_annotationbench_worlds()
    rrf_confirm = [w for w in worlds["confirm"] if w.world_family == "independently_adjudicated_roots"]
    assert len(rrf_confirm) == 12

    for w in rrf_confirm:
        fix_b, _ = pp.run_arm_on_world(w, "fixed_provenance_workflow")
        stw_b, _ = pp.run_arm_on_world(w, "mechanism_provenance_steward")
        assert fix_b["verification_receipt"]["hard_floors_passed"] is True
        assert fix_b["verification_receipt"]["exact_deliverable"] is True
        assert stw_b["verification_receipt"]["hard_floors_passed"] is True
        assert stw_b["verification_receipt"]["exact_deliverable"] is True

        # Consensus majority self-adjudicates as generalist -> fails custody_passed
        maj_b, _ = pp.run_arm_on_world(w, "consensus_majority_annotator")
        assert maj_b["verification_receipt"]["custody_passed"] is False
        assert "custody" in maj_b["verification_receipt"]["failed_hard_floors"]

    # Explicit self-adjudication mutation test
    sample = rrf_confirm[0]
    clean_b, _ = pp.run_arm_on_world(sample, "fixed_provenance_workflow")
    self_adj_decisions = copy.deepcopy(clean_b["decisions"])
    prop_actor = next(d["actor_id"] for d in self_adj_decisions if d["event_kind"] == "proposal")
    for d in self_adj_decisions:
        if d["event_kind"] == "adjudication":
            d["actor_id"] = prop_actor
    _, custody_ok, violations = pp.audit_custody_and_lifecycle(
        sample.world_family, clean_b["evidence"], self_adj_decisions, clean_b["cost_vector"]
    )
    assert not custody_ok
    assert any("proposer/adjudicator separation" in v for v in violations)


def test_learned_proxy_dev_only_fit_and_fixed_workflow_dominance() -> None:
    worlds = pp.build_annotationbench_worlds()
    # Reject confirm worlds in proxy training
    with pytest.raises(ValueError, match="non-dev"):
        pp.fit_learned_preference_proxy(worlds["confirm"])

    proxy = pp.fit_learned_preference_proxy(worlds["dev"])
    assert len(proxy.dev_roots_used) == len(worlds["dev"])
    assert set(proxy.dev_roots_used).isdisjoint({w.root_id for w in worlds["confirm"]})

    # Fixed deterministic provenance workflow strictly outperforms learned proxy on confirm
    confirm_bundles = []
    for w in worlds["confirm"]:
        for arm in ("fixed_provenance_workflow", "learned_preference_proxy", "mechanism_provenance_steward"):
            b, _ = pp.run_arm_on_world(w, arm, proxy_model=proxy)
            confirm_bundles.append(b)
    summary = pp.summarize_bundles(confirm_bundles)
    fix = summary["fixed_provenance_workflow"]
    prx = summary["learned_preference_proxy"]
    stw = summary["mechanism_provenance_steward"]

    assert fix["hard_floor_pass_rate"] == 1.0 > prx["hard_floor_pass_rate"]
    assert fix["exact_deliverable_rate"] == 1.0 > prx["exact_deliverable_rate"]
    assert fix["mean_order_invariance"] == 1.0 > prx["mean_order_invariance"]
    assert fix["mean_dissent_preservation"] == 1.0 > prx["mean_dissent_preservation"]
    assert fix["mean_verified_utility"] > prx["mean_verified_utility"]
    # Non-trivial Pareto trade-off between fixed_provenance_workflow and mechanism_provenance_steward
    assert fix["mean_total_cost_units"] < stw["mean_total_cost_units"]
    assert stw["mean_verified_utility"] >= fix["mean_verified_utility"]
    assert stw["mean_review_time_s"] < fix["mean_review_time_s"]


def test_root_split_discipline_rejects_leakage() -> None:
    worlds = pp.build_annotationbench_worlds(dev_per_family=2, confirm_per_family=2)
    b_dev, _ = pp.run_arm_on_world(worlds["dev"][0], "fixed_provenance_workflow")
    b_conf, _ = pp.run_arm_on_world(worlds["confirm"][0], "fixed_provenance_workflow")
    assert pp.verify_root_split_discipline([b_dev, b_conf]) == []

    # 1. Cross-split root overlap rejected
    leaked_root = copy.deepcopy(b_conf)
    leaked_root["root_id"] = b_dev["root_id"]
    errs = pp.verify_root_split_discipline([b_dev, leaked_root])
    assert any("crosses splits" in e for e in errs)

    # 2. Cross-split identical normalized observation rejected even with distinct root_id
    leaked_obs = copy.deepcopy(b_dev)
    leaked_obs["bundle_id"] = "west_confirm_leaked_obs"
    leaked_obs["split"] = "confirm"
    leaked_obs["root_id"] = "f" * 64
    leaked_obs["verification_receipt"]["receipt_id"] = "rcpt_leaked_obs_unique"
    errs_obs = pp.verify_root_split_discipline([b_dev, leaked_obs])
    assert any("identical normalized observation crosses split" in e for e in errs_obs)


def test_committed_fixtures_validate_against_canonical_jsonschema_and_manifest() -> None:
    contract = _load_evalmath_contract()
    manifest_path = FIXTURES_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["mechanism_schema_version"] == "compactrsi.mechanism_01.v1"
    assert manifest["roots"]["dev_count"] >= 24
    assert manifest["roots"]["confirm_count"] >= 48
    assert manifest["roots"]["dev_confirm_overlap"] == 0
    assert manifest["roots"]["cross_split_observation_overlap"] == 0

    all_bundles: list[dict[str, Any]] = []
    for fname, meta in manifest["files"].items():
        fpath = FIXTURES_DIR / fname
        raw_bytes = fpath.read_bytes()
        assert len(raw_bytes) == meta["bytes"]
        assert hashlib.sha256(raw_bytes).hexdigest() == meta["sha256"]
        text = raw_bytes.decode("utf-8")
        assert not pp.LOCAL_PATH_RE.search(text), f"Local path leaked in {fname}"
        assert not pp.SECRET_RE.search(text), f"Secret token leaked in {fname}"

        if fname.endswith(".jsonl"):
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            assert len(rows) == meta["rows"]
            for bundle in rows:
                errs = contract.validate_episode_bundle(bundle, use_jsonschema=True)
                assert errs == [], f"{bundle['bundle_id']} failed schema validation: {errs}"
            all_bundles.extend(rows)

    assert len(all_bundles) == 360
    assert pp.verify_root_split_discipline(all_bundles) == []


def test_cli_bit_exact_determinism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    for out_dir in (out_a, out_b):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "preference_provenance",
                "--out",
                str(out_dir),
                "--dev-per-family",
                "3",
                "--confirm-per-family",
                "3",
            ],
        )
        pp.main()

    files_a = sorted(p.name for p in out_a.iterdir())
    files_b = sorted(p.name for p in out_b.iterdir())
    assert files_a == files_b == [
        "manifest.json",
        "west_confirm_bundles.jsonl",
        "west_dev_bundles.jsonl",
        "west_swap_pairs_audit.json",
    ]
    for name in files_a:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()
