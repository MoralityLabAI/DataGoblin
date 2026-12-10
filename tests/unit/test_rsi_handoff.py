"""Handoff staging is an offline fixture; no model or candidate binary is loaded."""
import json
import struct
from types import SimpleNamespace

import pytest

from Agonist.cpu_runner.rsi_confirm import SCHEMA
from Agonist.cpu_runner.rsi_handoff import finalize, stage
from Agonist.cpu_runner.rsi_runtime import file_sha256


def _json(path, value):
    path.write_text(json.dumps(value))
    return path


def _args(tmp_path):
    header = bytearray(256)
    header[:8] = b"ALEPHP03"
    struct.pack_into("<I", header, 8, 1)
    header[12:28] = b"cpu-loop-03.v1\0\0"
    header[28:60] = bytes.fromhex("a" * 64)
    struct.pack_into("<8I", header, 60, 2048, 49152, 16, 4, 2048, 14, 3, 2)
    packed = tmp_path / "fixture.alephp"
    packed.write_bytes(header)
    control, candidate = tmp_path / "control.bin", tmp_path / "candidate.bin"
    control.write_bytes(b"offline-control")
    candidate.write_bytes(b"offline-candidate")
    dev = _json(tmp_path / "dev-cases.json", [
        {"prompt": [[1, 2]], "continuation": [[3, 4]]},
        {"prompt": [[5, 6]], "continuation": [[7, 8]]},
    ])
    confirm = _json(tmp_path / "confirm-cases.json", [
        {"prompt": [[11, 12]], "continuation": [[13, 14]]},
        {"prompt": [[15, 16]], "continuation": [[17, 18]]},
    ])
    return SimpleNamespace(out=tmp_path / "private", packed=packed, control_library=control,
                           candidate_library=candidate, dev_cases=dev, confirm_cases=confirm,
                           train_roots=None, source_sha256="a" * 64, source_commit="b" * 40,
                           host_tag="offline-fixture", candidate="k02", profile="avx2:1:os_default",
                           threads_cap=1, rounds=4, timeout_s=30, budget_s=120)


def test_stage_and_finalize(tmp_path):
    args = _args(tmp_path)
    stage(args)
    plan_path = args.out / "confirm-plan.json"
    plan = json.loads(plan_path.read_text())
    contract = plan["contract"]
    profile = contract["profile"]
    custody = json.loads((args.out / "custody.json").read_text())
    rounds = []
    for i in range(4):
        arms = {arm: {"complete": True, "rows": [{"profile": profile, "restored": True,
                  "trial": {"parity": True, "decode_tokens": 4, "decode_s": seconds}}]}
                for arm, seconds in (("control", 2.0), ("candidate", 1.0))}
        rounds.append({"round": i, "order": ["control", "candidate"] if i % 2 == 0
                       else ["candidate", "control"], "arms": arms})
    receipt = _json(tmp_path / "mock-dev.json", {
        "schema": SCHEMA, "fixture": False, "phase": "dev", "contract": contract,
        "root_hashes": custody["dev"], "rounds": rounds,
    })
    out = args.out / "confirm.json"
    with pytest.raises(ValueError):
        finalize(plan_path, "0" * 64, receipt, out)
    finalize(plan_path, file_sha256(plan_path), receipt, out)
    value = json.loads(out.read_text())
    assert value["phase"] == "confirm"
    assert value["dev_receipt"]["sha256"] == file_sha256(receipt)
    assert value["cases"]["sha256"] == file_sha256(args.confirm_cases)


def test_stage_rejects_root_overlap(tmp_path):
    args = _args(tmp_path)
    args.confirm_cases = args.dev_cases
    with pytest.raises(ValueError, match="overlapping custody"):
        stage(args)
    assert not args.out.exists()
