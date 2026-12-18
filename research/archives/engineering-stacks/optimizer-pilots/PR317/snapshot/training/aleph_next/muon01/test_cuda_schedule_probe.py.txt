"""CPU-only checks for the DG-MUON-02D qualification harness."""
import sys

import pytest
import torch

import cuda_schedule_probe as probe


def test_cpu_transport_and_oracle():
    assert probe.self_test() == 15


def test_full_geometry():
    for width, expected in ((2048, 898629632), (3072, 1844969472)):
        actual = sum(m*n*c for (m, n), c in zip(probe.geometry(width), probe.COUNTS, strict=True))
        assert actual == expected


def fake_cases():
    rows = []
    for shape in probe.geometry(2048):
        for kind in ("dense", "rank4"):
            for arm in probe.LIVE_ARMS:
                error = .4 if arm == "native" else .05
                sample = {"relative_l2": error, "outside_energy": error**2, "roundtrip_s": 1.0}
                rows.append(dict(shape=shape, kind=kind, arm=arm,
                                 median=sample, repeats=[sample]*3))
    return rows


def test_qualification_inventory_and_gates():
    rows = fake_cases()
    result = probe.qualify(rows, 2048, 3)
    assert not result["native"]["accuracy_gate"]
    assert result["default_fp16"]["accuracy_gate"]
    assert result["default_fp16"]["projected_dense_roundtrip_s"] == 98
    assert result["default_fp16"]["projected_time_ratio_to_native"] == 1
    with pytest.raises(ValueError):
        probe.qualify(rows[:-1], 2048, 3)
    with pytest.raises(ValueError):
        probe.qualify(rows[:-1]+rows[:1], 2048, 3)
    with pytest.raises(ValueError):
        probe.qualify(rows, 2048, 5)


@pytest.mark.parametrize("flags", [[], ["--execute"], ["--self-test", "--execute"],
                                   ["--host-screen", "--self-test"]])
def test_unsafe_invocations_fail(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["probe", *flags])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2


def test_cpu_runtime_rejects_execution(monkeypatch, tmp_path):
    out = tmp_path / "receipt.jsonl"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["probe", "--execute", "--lease-confirmed",
                                     "--outer-watchdog-confirmed", "--host-cap-confirmed", "--out", str(out)])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and not out.exists()
