"""Unit and CPU fixture tests for FG-GPU-04 (Phases A-G)."""
from __future__ import annotations

import pytest

from training.fg_gpu_04.telemetry import paired_root_bootstrap, percentile


def test_telemetry_bootstrap_and_percentile():
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) == 5.0
    arm = {"r1": {"tokens": 64.0, "seconds": 0.5}, "r2": {"tokens": 64.0, "seconds": 0.5}}
    base = {"r1": {"tokens": 64.0, "seconds": 1.0}, "r2": {"tokens": 64.0, "seconds": 1.0}}
    res = paired_root_bootstrap(arm, base, resamples=500, seed=42)
    assert res["point"] == pytest.approx(2.0)
    assert res["lo95"] == pytest.approx(2.0)
    assert res["hi95"] == pytest.approx(2.0)


def test_fg_gpu_04_x6_suffix_index():
    pytest.importorskip("torch")
    from training.fg_gpu_04.policies import SuffixIndex

    idx = SuffixIndex()
    idx.update([10, 20, 30, 40, 10, 20, 30])
    order, prev = idx.match()
    assert order == 3
    assert prev == 3
    cands = idx.candidates(6)
    assert any(c.source == "copy" and c.ids[0] == 40 for c in cands)
    assert any(c.source == "periodic" and len(c.ids) == 6 for c in cands)


def test_fg_gpu_04_full_cpu_fixture_and_audit(tmp_path):
    pytest.importorskip("torch")
    from training.fg_gpu_04.runner import audit_receipts, run_campaign

    out = tmp_path / "fg-gpu-04-fixture"
    rec = run_campaign(out, fixture=True, max_wall_seconds=600.0)
    assert rec["status"] == "complete"
    assert rec["phases"]["A"]["passed"] is True
    assert rec["phases"]["A"]["pass1_vs_pass2_kv_max_abs"] > 0.0
    assert rec["phases"]["G"]["verifier_weights_unchanged"] is True
    assert len(rec["phases"]["D"]["arms"]) == 5
    # Verify equal processed tokens & optimizer updates across all 5 Phase D arms
    arms = rec["phases"]["D"]["arms"]
    assert len({a["processed_tokens"] for a in arms.values()}) == 1
    assert len({a["optimizer_updates"] for a in arms.values()}) == 1
    assert all(a["optimizer_updates"] <= 256 for a in arms.values())
    # Parameter-matched learned_transport budget <= ordinary
    assert arms["learned_transport"]["trainable_params"] <= arms["ordinary"]["trainable_params"]

    audit = audit_receipts(out)
    assert audit["status"] == "audited"
    assert audit["all_exact_greedy_parity"] is True
