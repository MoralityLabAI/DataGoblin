"""Regression tests for BASIL-GAUNTLET-02 think-cap & specialist router receipts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
G02_DIR = REPO_ROOT / "research" / "basil_gauntlet_02"


def test_basil_gauntlet_02_receipt_and_invariants() -> None:
    p = G02_DIR / "basil_gauntlet_02_results.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    exp = data.pop("sha256")
    act = hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
    assert act == exp
    assert data["schema"] == "basil_gauntlet_02.results.v1"
    arms = data["arms"]
    assert len(arms) == 6

    # Think cap60 strictly improves BOTH base Basil-1B (over nothink) and Basil-1B-TSD (over unbounded think)
    assert arms["basil_1b_gated_of_R4_think_cap60"]["overall_accuracy"] > arms["basil_1b_gated_of_R4_nothink"]["overall_accuracy"]
    assert arms["basil_1b_tsd_gated_of_R4_think_cap60"]["overall_accuracy"] > arms["basil_1b_tsd_gated_of_R4_think_unbounded"]["overall_accuracy"]
    # Base Basil-1B think_cap60 hits 100% on varchain with 0 repetition loops overall
    assert arms["basil_1b_gated_of_R4_think_cap60"]["benchmarks"]["varchain"]["accuracy"] == 1.0
    assert sum(b["repetition_loops"] for b in arms["basil_1b_gated_of_R4_think_cap60"]["benchmarks"].values()) == 0
    # Calibrated Specialist Router beats best standalone arm on strict 50/50 holdout
    reval = data["specialist_router_eval"]
    best_sa = max(v["accuracy"] for v in reval["holdout_standalone"].values())
    assert reval["holdout_calibrated_router"]["accuracy"] > best_sa

    with (G02_DIR / "basil_gauntlet_02_table.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6


def test_basil_gauntlet_02_sha256_manifest() -> None:
    manifest = json.loads((G02_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        actual = hashlib.sha256((G02_DIR / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Manifest hash mismatch for {rel}"
