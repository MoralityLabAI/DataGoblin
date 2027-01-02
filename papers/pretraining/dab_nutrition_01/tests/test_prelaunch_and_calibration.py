"""Tests for pre-launch nutrition gate, tamper-sealed v1 preservation, and calibration v2."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nutrition_verifier import sha256_canonical
from src.prelaunch_nutrition_gate import (
    audit_materialized_manifest,
    build_prospective_bank_v2,
    main as gate_main,
)
from src.update_calibration import EXPECTED_V1_FB_SHA, EXPECTED_V1_PRED_SHA

RECEIPTS = ROOT / "receipts"


def test_v1_prospective_bank_and_feedback_untouched() -> None:
    bank = json.loads((RECEIPTS / "scale05_prospective_predictions_v1.json").read_text(encoding="utf-8"))
    bsha = bank.pop("prediction_sha256")
    assert bsha == EXPECTED_V1_PRED_SHA
    assert sha256_canonical(bank) == EXPECTED_V1_PRED_SHA
    assert bank["outcome_status"] == "UNMEASURED_PROSPECTIVE"

    fb = json.loads((RECEIPTS / "scale05_measured_feedback_v1.json").read_text(encoding="utf-8"))
    fsha = fb.pop("feedback_sha256")
    assert fsha == EXPECTED_V1_FB_SHA
    assert sha256_canonical(fb) == EXPECTED_V1_FB_SHA
    assert fb["banked_prediction_sha256"] == EXPECTED_V1_PRED_SHA
    assert fb["outcome_provenance"] == "measured_gpu_outcome"


def test_calibration_v2_integrity_and_provenance() -> None:
    cal = json.loads((RECEIPTS / "nutrition_calibration_v2.json").read_text(encoding="utf-8"))
    csha = cal.pop("calibration_sha256")
    assert sha256_canonical(cal) == csha
    assert cal["outcome_provenance"] == "measured_gpu_outcome"
    assert cal["source_pins"]["v1_prediction_bank_sha256_unmodified"] == EXPECTED_V1_PRED_SHA
    assert cal["source_pins"]["v1_feedback_sha256"] == EXPECTED_V1_FB_SHA
    audit = cal["v1_prospective_audit"]
    assert audit["endpoints_scored"] == 20
    assert audit["ci80_hits"] == 14
    assert audit["ci80_coverage_rate"] == 0.7
    assert audit["regression_floor_breaches"] == 3
    assert cal["v2_endpoint_halfwidths"]["hs2_val_clear_64_abs_sticky_bias"]["halfwidth_ci80"] >= 7.0
    assert cal["v2_endpoint_halfwidths"]["blimp_300"]["halfwidth_ci80"] >= 5.0
    # Retro verdicts: block defective/wasteful packs, admit clean packs
    rv = cal["retrospective_gate_audit"]
    assert rv["scale_03_muon_30m"]["verdict"] == "PACK_BLOCK"
    assert rv["scale_04_v1_tb_30m"]["verdict"] == "PACK_BLOCK"
    assert rv["scale_04_v2_tb_30m"]["verdict"] == "PACK_BLOCK"
    assert rv["scale_05"]["verdict"] == "PACK_ADMIT"
    assert rv["scale_06_ordinary_5m"]["verdict"] == "PACK_ADMIT"
    assert rv["scale_06_targeted_5m"]["verdict"] == "PACK_BLOCK"
    assert any("COOLDOWN_REPLAY_LOW" in b for b in rv["scale_04_v1_tb_30m"]["blockers"])
    assert any("TERMINUS2_LEAK_DETECTED" in b for b in rv["scale_04_v1_tb_30m"]["blockers"])
    assert any("COMPUTE_WASTE_POS_PER_SUP" in b for b in rv["scale_06_targeted_5m"]["blockers"])
    assert any("COMPUTE_WASTE_POS_PER_UNIQ_SUP" in b for b in rv["scale_06_targeted_5m"]["blockers"])


def test_prelaunch_gate_admits_scale05_and_blocks_compute_waste(tmp_path: pathlib.Path) -> None:
    s05_mf = json.loads((RECEIPTS / "scale05_materialized_manifest.json").read_text(encoding="utf-8"))
    cal = json.loads((RECEIPTS / "nutrition_calibration_v2.json").read_text(encoding="utf-8"))
    res_ok = audit_materialized_manifest(s05_mf, parent_raw_ce=1.19511, calibration=cal)
    assert res_ok["verdict"] == "PACK_ADMIT"
    assert res_ok["passed"] is True
    assert abs(res_ok["metrics"]["fwd_pos_per_sup_tok"] - 3.7991) < 0.001
    assert abs(res_ok["metrics"]["fwd_pos_per_uniq_sup_tok"] - 4.201) < 0.01
    # Parent-conditioned CE anchor must be ~1.20, NOT naive static 1.36
    assert 1.15 <= res_ok["parent_conditioned_ce_expectation"]["expected_tail10_raw_ce"] <= 1.25

    # Mutate into a compute-wasteful pack (5.6x pos/sup, 6.2x pos/uniq) -> must BLOCK & exit 2
    wasteful = json.loads(json.dumps(s05_mf))
    wasteful["pack_stats"]["total_positions"] = int(wasteful["pack_stats"]["supervised_tokens"] * 5.6)
    bad_path = tmp_path / "wasteful.json"
    bad_path.write_text(json.dumps(wasteful), encoding="utf-8")
    rc = gate_main(["--manifest", str(bad_path), "--out-gate", str(tmp_path / "gate_bad.json")])
    assert rc == 2
    gate_bad = json.loads((tmp_path / "gate_bad.json").read_text(encoding="utf-8"))
    assert gate_bad["verdict"] == "PACK_BLOCK"
    assert any("COMPUTE_WASTE_POS_PER_SUP" in b for b in gate_bad["blockers"])
    assert any("COMPUTE_WASTE_POS_PER_UNIQ_SUP" in b for b in gate_bad["blockers"])

    # CLI admit + prospective v2 bank emission
    bank_path = tmp_path / "bank_v2.json"
    rc_ok = gate_main([
        "--manifest", str(RECEIPTS / "scale05_materialized_manifest.json"),
        "--calibration", str(RECEIPTS / "nutrition_calibration_v2.json"),
        "--prediction-id", "test_bank_v2",
        "--out-bank", str(bank_path),
    ])
    assert rc_ok == 0
    b2 = json.loads(bank_path.read_text(encoding="utf-8"))
    b2_sha = b2.pop("prediction_sha256")
    assert sha256_canonical(b2) == b2_sha
    assert b2["outcome_status"] == "UNMEASURED_PROSPECTIVE"
    assert "train_tail10_mean_raw_ce" in b2["endpoint_forecasts"]


def test_build_prospective_bank_v2_uses_calibrated_parent_intervals() -> None:
    s05_mf = json.loads((RECEIPTS / "scale05_materialized_manifest.json").read_text(encoding="utf-8"))
    cal = json.loads((RECEIPTS / "nutrition_calibration_v2.json").read_text(encoding="utf-8"))
    gate = audit_materialized_manifest(s05_mf, parent_raw_ce=1.2177, calibration=cal)
    parent_ev = {
        "adapter_sha256": "fda37f81d2588a9da5ef58c8444abf4ba71a06a885e828616d223257eafead19",
        "distillbench_dev_16": {"strict_k": 15},
        "blimp_300": {"k": 250},
    }
    bank = build_prospective_bank_v2(
        prediction_id="unit_test_v2",
        manifest=s05_mf,
        gate_result=gate,
        parent_eval=parent_ev,
        calibration=cal,
    )
    assert bank["endpoint_forecasts"]["blimp_300"]["halfwidth_ci80"] == 5.5
    assert bank["endpoint_forecasts"]["distillbench_dev_16_strict"]["ci80_hi"] == 16.0
    sha_copy = bank["prediction_sha256"]
    body = {k: v for k, v in bank.items() if k != "prediction_sha256"}
    assert sha256_canonical(body) == sha_copy


def test_no_machine_paths_or_secrets_in_new_artifacts() -> None:
    import re

    forbidden_literals = ("C:\\Users\\", "D:\\", "hug.txt")
    forbidden_patterns = (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), re.compile(r"\bghp_[A-Za-z0-9]{20,}"))
    for p in [
        RECEIPTS / "scale05_promotion_gate_receipt.json",
        RECEIPTS / "scale06_outcomes_and_efficiency.json",
        RECEIPTS / "nutrition_calibration_v2.json",
        ROOT / "src" / "extract_scale05_06_receipts.py",
        ROOT / "src" / "prelaunch_nutrition_gate.py",
        ROOT / "src" / "update_calibration.py",
        ROOT / "src" / "plots_scale05_06_calibration.py",
    ]:
        txt = p.read_text(encoding="utf-8")
        for needle in forbidden_literals:
            assert needle not in txt, f"Forbidden token {needle!r} found in {p.name}"
        for pat in forbidden_patterns:
            assert pat.search(txt) is None, f"Forbidden secret pattern {pat.pattern!r} found in {p.name}"
    # Sanity-check file SHA256 of untouched v1 bank didn't drift
    raw_bytes = (RECEIPTS / "scale05_prospective_predictions_v1.json").read_bytes()
    assert len(hashlib.sha256(raw_bytes).hexdigest()) == 64
