"""Offline tests for the Windows host evidence gate; no candidate is launched."""
import json

import pytest

from Agonist.cpu_runner.rsi_confirm import SCHEMA
from Agonist.cpu_runner.rsi_handoff import pin
from Agonist.cpu_runner.rsi_host_run import HOST_SCHEMA, cap_ok, review_pair
from Agonist.cpu_runner.rsi_runtime import Profile


def _write(path, value):
    path.write_text(json.dumps(value))
    return pin(path)


def _resource():
    return {"platform": "win32", "admitted": True, "limit_mib": 4096,
            "peak_mib": 1536, "limit_hit": False, "exit_code": 0}


def test_windows_job_report_gate():
    good = _resource()
    assert cap_ok(good, 4096)
    for bad in ({"platform": "linux"}, {"limit_hit": None}, {"admitted": False},
                {"limit_hit": True}, {"peak_mib": 4097}, {"peak_mib": 0}, {"exit_code": 1}):
        assert not cap_ok({**good, **bad}, 4096)


def _receipt(phase, dev_sha=None):
    profile = vars(Profile("avx2", 2))
    contract = {"profile": profile, "rounds": 4, "candidate": "k02"}
    rows = []
    for i in range(4):
        arms = {name: {"complete": True, "rows": [{"profile": profile, "restored": True,
                "trial": {"parity": True, "decode_s": seconds, "decode_tokens": 4}}]}
                for name, seconds in (("control", 2.0), ("candidate", 1.0))}
        rows.append({"round": i, "order": ["control", "candidate"] if i % 2 == 0
                     else ["candidate", "control"], "arms": arms})
    return {"schema": SCHEMA, "fixture": False, "phase": phase, "contract": contract,
            "rounds": rows, "root_hashes": ["a" if phase == "dev" else "b"],
            "dev_receipt_sha256": dev_sha, "median_speedup": 2.0, "minimum_speedup": 2.0,
            "status": "eligible_confirmation" if phase == "dev" else "eligible_independent_review"}


def _host(tmp_path, phase, receipt):
    report = _write(tmp_path / f"{phase}-ram.json", _resource())
    return {"schema": HOST_SCHEMA, "timeout": False, "exit_code": 0, "manifest_unchanged": True,
            "limit_mib": 4096, "priority": "below_normal", "wall_limit_s": 2500,
            "host": {"platform": "win32"}, "resource_report": report, "campaign_receipt": receipt}


def test_review_pair_pins_both_campaigns_and_cap_reports(tmp_path):
    dev = _write(tmp_path / "dev.json", _receipt("dev"))
    confirm = _write(tmp_path / "confirm.json", _receipt("confirm", dev["sha256"]))
    a, b = _host(tmp_path, "dev", dev), _host(tmp_path, "confirm", confirm)
    ap, bp = _write(tmp_path / "dev-host.json", a), _write(tmp_path / "confirm-host.json", b)
    result = review_pair(ap, bp)
    assert result["status"] == "eligible_independent_review"
    assert result["confirm_median_speedup"] == 2
    assert result["confirm_peak_commit_mib"] == 1536
    for change in ({"timeout": True}, {"priority": "normal"}, {"wall_limit_s": 3000}):
        bad = _write(tmp_path / "bad-host.json", {**b, **change})
        with pytest.raises(ValueError):
            review_pair(ap, bad)
    _write(tmp_path / "confirm-ram.json", {**_resource(), "limit_hit": True})
    with pytest.raises(ValueError):
        review_pair(ap, bp)
