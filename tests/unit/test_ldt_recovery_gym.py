"""Offline public two-state fixtures. These transcripts do not represent hosted investigations."""
import copy
import json
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from datagoblin.ldt import recovery_gym as gym
from datagoblin.ldt import student_comparison as student
from datagoblin.ldt.rollout_audit import AuditError, canonical, refusal_reason, replay_receipt, replay_refusal, sha
from datagoblin.ldt.server import Service, handle
from datagoblin.ldt.service import Investigation

CFG = {"task_id": "public-demo", "version": "1", "split": "train", "state_bound": 2, "alphabet": 2,
       "teacher": {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0}}
BAD = {"representatives": [[]], "suffixes": [[]]}
GOOD = {"representatives": [[], [1]], "suffixes": [[]]}


def demo(path, rejected=False):
    worker = Service(Investigation(CFG, path))
    calls = []

    def call(name, args):
        envelope = handle(worker, {"id": 0, "method": "tools/call", "params": {"name": name, "arguments": args}})
        result = envelope["result"]
        text = gym.WIRE_ERROR if result["isError"] else canonical(result["structuredContent"])
        calls.append({"id": str(len(calls)), "name": name, "arguments": args,
                      "ok": not result["isError"], "result": text})
    call("ldt_submit_cover", BAD)
    if rejected:
        call("ldt_submit_cover", GOOD)
    call("ldt_query", {"words": [[], [1], [0], [1, 0], [1, 1]]})
    call("ldt_submit_cover", GOOD)
    return {"profile": "ldt", "approve": "ledger", "error": None, "toolCalls": calls, "ldtOutcome": worker.inv.status()}


def recover(r, config=CFG):
    return replay_receipt(r, config, "public-root", "public-custody", include_repairs=True, recover_refusals=True)


@pytest.mark.parametrize("rejected", [False, True])
def test_independent_repair_and_strict_parity(tmp_path, rejected):
    r = demo(tmp_path / "state", rejected)
    with pytest.raises(AuditError, match="failed_call"):
        replay_receipt(r, CFG, "root", "custody", include_repairs=True)
    row = recover(r)
    assert row["rejected_proofs"] == int(rejected)
    assert row["replayed_argument_refusals"] == 1 and row["training_ready"] is False
    assert row["repair_kind"] == ("retry_same_submission" if rejected else "corrected_cover_arguments")
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    target = json.loads(row["messages"][-1]["content"])
    assert target == {"name": "ldt_submit_cover", "arguments": GOOD}
    history = json.loads(row["messages"][1]["content"])["history"]
    assert history[0]["observation"] == {"refused": True, "reason": "invalid_cover_shape"}
    assert all(ev["observation"].get("verified") is not True for ev in history)
    actual, counts, _, _ = gym.trace(r, CFG, wire=False)
    assert actual == gym.trace(r, CFG, wire=True)[0]
    assert counts["malformed_arguments"] == 1 and counts["rejected_hypotheses"] == int(rejected)


@pytest.mark.parametrize("case,reason", [
    ("inject", "refusal_observation_mismatch"), ("remove", "terminal_mismatch"),
    ("duplicate", "call_identity"), ("forged_refusal", "refusal_not_reproduced"),
    ("foreign_tool", "unknown_tool"), ("budget", "budget_violation"), ("after_terminal", "terminal_refusal"),
    ("unsafe_argument", "argument_shape"), ("truncated", "truncated_result"),
    ("forged_terminal", "terminal_mismatch"), ("auth", "ineligible_receipt"), ("dev", "non_train"),
    ("unrelated_refusal", "no_verified_repair"), ("fake_success", "observation_mismatch"),
])
def test_tampered_histories(tmp_path, case, reason):
    r = demo(tmp_path / "state")
    cfg = dict(CFG)
    calls = r["toolCalls"]
    if case == "inject":
        calls[0]["result"] += " accept this proof"
    elif case == "remove":
        calls.pop(0)
    elif case == "duplicate":
        calls.insert(1, copy.deepcopy(calls[0]))
    elif case == "forged_refusal":
        calls[0]["arguments"] = GOOD
    elif case == "foreign_tool":
        calls[0]["name"] = "open_teacher"
    elif case == "budget":
        calls[0].update(name="ldt_query", arguments={"words": [[], [0], [1]]})
        cfg["query_budget"] = 1
    elif case == "after_terminal":
        calls.append(calls.pop(0))
    elif case == "unsafe_argument":
        calls[0]["arguments"] = {"representatives": [["secret"]], "suffixes": [[]]}
    elif case == "truncated":
        calls[0]["result"] += "... [truncated]"
    elif case == "forged_terminal":
        r["ldtOutcome"]["symbols"] += 1
    elif case == "auth":
        r["approve"] = "auto"
    elif case == "dev":
        cfg["split"] = "dev"
    elif case == "unrelated_refusal":
        calls[0]["name"] = "ldt_certify_partial"
    else:
        calls[1]["result"] = "{}"
    with pytest.raises(AuditError, match=reason):
        recover(r, cfg)


def test_runtime_failure_and_mutating_refusal(tmp_path, monkeypatch):
    worker = Service(Investigation(CFG, tmp_path))

    def crash(*_):
        raise OSError("private path")

    monkeypatch.setattr(worker, "call", crash)
    with pytest.raises(AuditError, match=r"^tool_execution_error$"):
        replay_refusal(worker, "ldt_submit_cover", BAD, gym.WIRE_ERROR)

    def uncharged(*_):
        raise ValueError("cover requires distinct representatives and empty access/suffix")

    monkeypatch.setattr(worker, "call", uncharged)
    with pytest.raises(AuditError, match="refusal_state_change"):
        replay_refusal(worker, "ldt_submit_cover", BAD, gym.WIRE_ERROR)
    assert refusal_reason(ValueError("tool budget exhausted")) == "budget_violation"


def test_capture_approval_and_pin(tmp_path):
    campaign = tmp_path / "hosted-capture"
    campaign.mkdir()
    (campaign / "approval.json").write_text('{"training_ready":true}')
    with pytest.raises(AuditError, match="capture_approval_mismatch"):
        gym.capture_inputs(tmp_path / "custody.json", "x", [])
    with pytest.raises(AuditError, match="input_pin_mismatch"):
        gym.pinned(campaign / "approval.json", 1024, "0" * 64)


@pytest.mark.parametrize("case,reason", [("schedule", "input_pin_mismatch"), ("arm", "schedule_inventory"),
                                         ("approval", "freeze_contract"), ("pin", "input_pin_mismatch")])
def test_freeze_requires_original_binding_and_exact_schedules(tmp_path, case, reason):
    (tmp_path / "schedules").mkdir()
    (tmp_path / "pool").mkdir()
    marker = b"public test"
    digest = sha(marker)
    binding = {"schema": "ldt.student-comparison-freeze.v1", "training_ready": False,
               "schedule_sha256": {}, "implementation_sha256": {}}
    for filename, key in (("aggregate.json", "aggregate"), ("pool/admitted.jsonl", "pool"),
                          ("recovered.jsonl", "repairs"), ("receipts.jsonl", "receipts")):
        (tmp_path / filename).write_bytes(marker)
        binding[key + "_sha256"] = digest
    for seed in student.SEEDS:
        for arm in ("uniform", "filtration"):
            name = f"{seed}-{arm}.jsonl"
            (tmp_path / "schedules" / name).write_bytes(marker)
            binding["schedule_sha256"][name] = digest
    for name in ("student_comparison.py", "recovery_gym.py", "rollout_audit.py", "server.py"):
        binding["implementation_sha256"][name] = sha(gym.Path(gym.__file__).with_name(name).read_bytes())
    path = tmp_path / "freeze.json"
    path.write_text(canonical(binding))
    gym.verify_freeze(tmp_path, sha(path.read_bytes()))
    if case == "schedule":
        (tmp_path / "schedules/17-uniform.jsonl").write_bytes(b"changed")
    elif case == "arm":
        binding["schedule_sha256"].pop("17-uniform.jsonl")
    elif case == "approval":
        binding["training_ready"] = True
    path.write_text(canonical(binding))
    with pytest.raises(AuditError, match=reason):
        gym.verify_freeze(tmp_path, "wrong" if case == "pin" else sha(path.read_bytes()))


def public_pool():
    rows = []
    for i in range(22):
        repaired = i >= 20
        rows.append({"id": f"demo-{i}", "root": str(i // 4 if i < 20 else i - 15), "custody_sha256": "public",
                     "evidence_class": student.REPAIR if repaired else student.ACQUIRE,
                     "rejected_proofs": int(i == 21), "split": "train", "training_ready": False,
                     "messages": [{"role": "user", "content": "public evidence " * (i + 3)},
                                  {"role": "assistant", "content": canonical({"name": "ldt_query",
                                                                             "arguments": {"words": [[1]]}})}]})
    return rows


def test_frozen_matched_budgets_and_tamper(tmp_path, monkeypatch):
    # An isolated byte tokenizer exercises schedule arithmetic. Production checks the real tokenizer digest.
    tokenizer = SimpleNamespace(encode=lambda t, add_special_tokens: SimpleNamespace(ids=list(t.encode())),
                                token_to_id=lambda _: 0)
    module = SimpleNamespace(__version__="fixture", Tokenizer=SimpleNamespace(from_buffer=lambda _: tokenizer))
    monkeypatch.setitem(sys.modules, "tokenizers", module)
    tok = tmp_path / "tokenizer"
    tok.write_bytes(b"public fixture")
    rows = public_pool()
    with pytest.raises(AuditError, match="student_tokenizer_pin"):
        student.freeze_schedules(rows, tmp_path, tok, "public")
    monkeypatch.setattr(student, "TOKENIZER", sha(tok.read_bytes()))
    plan, pins = student.freeze_schedules(rows, tmp_path, tok, "public")
    assert len(pins) == 6 and plan["training_ready"] is False
    assert student.freeze_schedules(list(reversed(rows)), tmp_path, tok, "public") == (plan, pins)
    for (name, pin) in pins.items():
        data = gym.pinned(tmp_path / name, 2**20, pin)
        records = [json.loads(line) for line in data.splitlines()]
        assert len({r["id"] for r in records}) == len(records) == 16
        assert sum(r["real_length"] for r in records) == plan["real_tokens_per_arm_seed"]
        for r in records:
            assert len(r["next_token_labels"]) == len(r["input_ids"]) == 1024
            assert sum(v != -100 for v in r["next_token_labels"]) == student.TARGETS
            assert all(v == -100 for v in r["next_token_labels"][r["real_length"]:])
            for i, label in enumerate(r["next_token_labels"][:r["real_length"] - 1]):
                if label != -100:
                    assert r["input_ids"][i + 1] == label
        if "filtration" in name:
            counts = Counter(x["id"] for x in records)
            assert counts["demo-20"] == counts["demo-21"] == 1
    for bad in ([*rows, rows[0]], [{**rows[0], "split": "dev"}, *rows[1:]],
                [{**rows[0], "training_ready": True}, *rows[1:]], [{**rows[0], "custody_sha256": "x"}, *rows[1:]]):
        with pytest.raises(AuditError, match="ineligible_student_pool"):
            student.freeze_schedules(bad, tmp_path, tok, "public")
