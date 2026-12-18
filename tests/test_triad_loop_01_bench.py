"""Regression tests for TRIAD-LOOP-01 Track 3 (TRIAD-BENCH-01) receipts and Aleph-A-1B model."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRIAD_DIR = REPO_ROOT / "research" / "triad_loop_01"
if str(TRIAD_DIR) not in sys.path:
    sys.path.insert(0, str(TRIAD_DIR))


def _verify_embedded_sha(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = data.pop("sha256")
    actual = hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
    assert actual == expected, f"SHA-256 mismatch in {path.name}"
    return data


def test_triad_public_benchmarks_and_frontier_csv():
    data = _verify_embedded_sha(TRIAD_DIR / "triad_public_benchmarks.json")
    assert data["schema"] == "triad_loop_01.triad_public_benchmarks.v1"
    arms = data["arms"]
    assert len(arms) == 13
    for required in (
        "aleph_a_1b_s90_zero_shot",
        "aleph_a_1b_s90_short_prompted",
        "basil_1b_gated_of_R4_nothink",
        "basil_1b_tsd_gated_of_R1_nothink",
        "basil_1b_tsd_gated_of_R4_nothink",
        "basil_1b_tsd_gated_of_R4_think",
        "huginn_0125_npu_r8_compress_anchor_4",
        "huginn_0125_npu_r32_compress_anchor_4",
    ):
        assert required in arms

    # Verify exact Aleph-A-1B dev_panel_gold 4-lane NLL receipt
    nll = arms["aleph_a_1b_s90_zero_shot"]["dev_panel_gold_nll"]
    assert abs(nll["overall"]["nll"] - 2.10931) < 1e-4
    assert nll["overall"]["tokens"] == 266264

    with (TRIAD_DIR / "compute_frontier.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 13


def test_disagreement_pack_and_dyad_eval():
    dyad = _verify_embedded_sha(TRIAD_DIR / "dyad_router_eval.json")
    assert dyad["schema"] == "triad_loop_01.dyad_router_eval.v1"
    pack_path = TRIAD_DIR / "ar_vs_diff_disagreement_pack.jsonl"
    pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    assert pack_sha == dyad["disagreement_contingency"]["pack_sha256"]
    rows = [json.loads(l) for l in pack_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == dyad["disagreement_contingency"]["exported_short_verified_pack_count"]
    assert len(rows) > 50
    for r in rows:
        assert r["winner"] != r["loser"]
        assert isinstance(r["verified_solution"], str) and len(r["verified_solution"]) > 0

    # Secondary Basil-TSD dyad beats all standalone models on held-out split
    sec = dyad["secondary_basil_tsd_comparison"]["holdout_comparison"]
    assert sec["calibrated_npu_dyad_router"]["accuracy"] > sec["standalone_basil_npu"]["accuracy"]
    assert sec["calibrated_npu_dyad_router"]["accuracy"] > sec["standalone_huginn_npu"]["accuracy"]


def test_aleph_1b_interleaved_rope_smoke():
    import torch
    from aleph_1b_model import _apply_rope_interleaved

    x = torch.randn(1, 2, 4, 8)
    cos = torch.ones(1, 1, 4, 4)
    sin = torch.zeros(1, 1, 4, 4)
    y = _apply_rope_interleaved(x, cos, sin)
    assert torch.allclose(x, y, atol=1e-6)


def test_data_goblin_sha256_manifest():
    manifest = json.loads((TRIAD_DIR / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        actual = hashlib.sha256((TRIAD_DIR / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Manifest hash mismatch for {rel}"
