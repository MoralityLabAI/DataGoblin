"""Public synthetic fixtures, never a native rollout or hidden evaluation."""
import copy
import json

import pytest

from datagoblin.ldt.rollout_audit import (
    SCHEMA,
    AuditError,
    export,
    inventory,
    replay_receipt,
    semantic_fingerprint,
    sha,
)
from datagoblin.ldt.server import Service
from datagoblin.ldt.service import Investigation

TEACHER = {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0}
COVER = {"representatives": [[], [1]], "suffixes": [[]]}
CONFIG = {"task_id": "private-train-demo", "version": "1", "split": "train", "teacher": TEACHER,
          "state_bound": 2, "alphabet": 2}


def receipt(config, path, *, rejected=False, reuse=False):
    inv = Investigation(config, path)
    svc = Service(inv)
    calls = []

    def call(name, args):
        answer = svc.call(name, args)
        calls.append({"id": str(len(calls)), "name": name, "arguments": args, "ok": True,
                      "result": json.dumps(answer)})
        return answer

    call("ldt_status", {})
    prior = call("ldt_reuse", {})
    if reuse:
        assert prior["verified"]
    else:
        assert not prior["verified"]
        call("ldt_query", {"words": [[], [1]]})
        call("ldt_certify_partial", COVER)
        assert call("ldt_execute", {"words": [[0], [1]]})["rows"][0]["output"] is None
        if rejected:
            assert not call("ldt_submit_cover", COVER)["verified"]
        call("ldt_query", {"words": [[0], [1, 0], [1, 1]]})
        assert call("ldt_submit_cover", COVER)["verified"]
    call("ldt_execute", {"words": [[1, 1], [1]]})
    return {"profile": "ldt", "approve": "ledger", "error": None, "toolCalls": calls,
            "ldtOutcome": inv.status(), "answer": "UNTRUSTED PRIVATE PROSE", "prompt": "/private/secret.json",
            "transcript": [{"role": "assistant", "content": "UNTRUSTED PRIVATE PROSE"}]}


def entry(path, config, lineage="root-a"):
    row = {"task_id": config["task_id"], "version": config["version"], "split": config["split"],
           "lineage_id": lineage, "semantic_sha256": semantic_fingerprint(config)}
    if config["split"] == "train":
        name = config["task_id"] + ".json"
        raw = json.dumps(config).encode()
        (path / name).write_bytes(raw)
        row.update(config=name, config_sha256=sha(raw))
    else:
        row["config"] = "DO-NOT-OPEN.json"
    return row


def write_manifest(path, rows):
    p = path / "custody.json"
    p.write_text(json.dumps({"schema": SCHEMA, "split_inventory_complete": True, "tasks": rows}))
    return p


def write_receipts(path, rows):
    p = path / "receipts.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_verified_replay_and_deterministic_export(tmp_path):
    r = receipt(CONFIG, tmp_path / "worker")
    m = write_manifest(tmp_path, [entry(tmp_path, CONFIG)])
    rs = write_receipts(tmp_path, [r, r])
    first = export(m, rs, tmp_path / "out1")
    second = export(m, rs, tmp_path / "out2")
    assert first == second
    assert first["counts"] == {"read": 2, "accepted": 1, "duplicate": 1}
    raw = (tmp_path / "out1" / "sft.jsonl").read_text()
    assert "UNTRUSTED" not in raw and "/private/" not in raw and "private-train-demo" not in raw
    row = json.loads(raw)
    assert row["split"] == "train" and row["training_ready"] is False
    assert first["promotion_eligible"] is False
    assert row["messages"][-1]["role"] == "assistant"
    assert json.loads(row["messages"][-1]["content"])["verified"] is True
    assert any('"output":null' in m["content"] for m in row["messages"] if m["role"] == "tool")


def test_semantic_alias_and_lineage_collision(tmp_path):
    alias = {**CONFIG, "task_id": "heldout", "split": "test",
             "teacher": {"T": [[0, 1], [1, 0]], "Y": [1, 0], "start": 1}}
    assert semantic_fingerprint(alias) == semantic_fingerprint(CONFIG)
    # Same lineage but distinct behavior forms a transitive collision component.
    other = {**CONFIG, "task_id": "other", "teacher": {"T": [[0, 0], [1, 1]], "Y": [0, 1], "start": 0}}
    rows = [entry(tmp_path, CONFIG, "a"), entry(tmp_path, other, "a"), entry(tmp_path, alias, "b")]
    m = write_manifest(tmp_path, rows)
    _, groups, _ = inventory(m)
    assert len({r[0] for r in groups.values()}) == 1 and all(r[1] for r in groups.values())
    r = receipt(CONFIG, tmp_path / "worker")
    result = export(m, write_receipts(tmp_path, [r]), tmp_path / "out")
    assert result["counts"]["split_collision"] == 1 and result["candidate_rows"] == 0


def test_evaluation_config_not_opened(tmp_path):
    cfg = {**CONFIG, "split": "dev"}
    r = receipt(cfg, tmp_path / "worker")
    m = write_manifest(tmp_path, [entry(tmp_path, cfg)])
    result = export(m, write_receipts(tmp_path, [r]), tmp_path / "out")
    assert result["counts"]["non_train"] == 1
    assert not (tmp_path / "DO-NOT-OPEN.json").exists()


@pytest.mark.parametrize("case,reason", [
    ("reply", "observation_mismatch"), ("claim", "terminal_mismatch"),
    ("tool", "unknown_tool"), ("truncated", "truncated_result"), ("failed", "failed_call"),
    ("identity", "call_identity"), ("shape", "argument_shape"), ("open", "no_terminal_proof"),
    ("error", "ineligible_receipt"),
])
def test_tampered_receipt(tmp_path, case, reason):
    r = receipt(CONFIG, tmp_path / "worker")
    if case == "reply":
        c = next(c for c in r["toolCalls"] if c["name"] == "ldt_query")
        answer = json.loads(c["result"])
        answer["rows"][0]["reply"] ^= 1
        c["result"] = json.dumps(answer)
    elif case == "claim":
        r["ldtOutcome"]["symbols"] += 1
    elif case == "tool":
        r["toolCalls"][0]["name"] = "read_private_file"
    elif case == "truncated":
        r["toolCalls"][0]["result"] = '{"partial": ... [truncated]'
    elif case == "failed":
        r["toolCalls"][0]["ok"] = False
    elif case == "identity":
        r["toolCalls"][1]["id"] = r["toolCalls"][0]["id"]
    elif case == "shape":
        r["toolCalls"][0]["arguments"] = {"file": "/private/secret.json"}
    elif case == "open":
        r["ldtOutcome"]["state"] = "open"
    else:
        r["error"] = "model error"
    with pytest.raises(AuditError, match=reason):
        replay_receipt(r, CONFIG, "root", "custody")


def test_rejected_proof_and_memory_reuse_not_clean_sft(tmp_path):
    repaired = receipt(CONFIG, tmp_path / "repair", rejected=True)
    with pytest.raises(AuditError, match="rejected_submission"):
        replay_receipt(repaired, CONFIG, "root", "custody")
    receipt(CONFIG, tmp_path / "memory")
    reused = receipt(CONFIG, tmp_path / "memory", reuse=True)
    with pytest.raises(AuditError, match="memory_reuse_requires_packet"):
        replay_receipt(reused, CONFIG, "root", "custody")


def test_bad_inventory_and_config_digests(tmp_path):
    row = entry(tmp_path, CONFIG)
    for field, value, reason in (("config_sha256", "0" * 64, "config_digest"),
                                 ("semantic_sha256", "0" * 64, "semantic_digest"),
                                 ("config", "../outside.json", "config_path")):
        wrong = copy.deepcopy(row)
        wrong[field] = value
        m = write_manifest(tmp_path, [wrong])
        rs = write_receipts(tmp_path, [])
        with pytest.raises(AuditError, match=reason):
            export(m, rs, tmp_path / "out")
    assert not (tmp_path / "out").exists()
