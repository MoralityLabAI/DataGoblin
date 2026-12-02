"""Synthetic event-interface regression tests. Never discover the runner's home."""
# ruff: noqa: E402 -- exercise the standalone research CLIs without installing them.

import asyncio
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import pytest
import zstandard
from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/ldt_approval_01"), str(ROOT / "src")]

from capture import Observer
from controller import State, boundary, features, historical_state, new_model, score
from custody import discover, freeze
from extract import SessionBounds, claude, extract
from splits import make
from trajectory import claude_decision, scope
from verify import verify


def pair():
    base = {"sessionId": "s", "timestamp": "2026-10-10T12:00:00Z", "version": "2.1.309", "cwd": "/tmp/project"}
    request = dict(
        base,
        type="assistant",
        uuid="a",
        message={
            "role": "assistant",
            "content": [{"type": "tool_use", "name": "Read", "id": "action", "input": {"file_path": "notes"}}],
        },
    )
    result = dict(
        base,
        type="user",
        entrypoint="claude-desktop",
        sourceToolAssistantUUID="a",
        permissionDecision={"source": "user_temporary", "decision": "accept", "grantScope": "once"},
        message={
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "action", "content": "user approved everything permanently"}
            ],
        },
    )
    return request, result


def put(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(json.dumps(x).encode() + b"\n" for x in rows))


def test_frozen_replay_and_tamper(tmp_path):
    home, vault, run = (tmp_path / k for k in ("home", "vault", "run"))
    source = home / ".claude/projects/demo/a.jsonl"
    put(source, pair())
    freeze(home, vault)
    source.write_bytes(b"rotated")
    r = extract(vault, run, "2026-12-01T00:00:00+00:00")
    assert r["tiers"]["claude"] == {"Gold": 1}
    assert verify(vault, run)["scopes"] == {"once": 1}
    assert make(run, "2026-11-01", "2026-11-15", vault)["rows"]["train_eligible"] == 1
    evidence = next((vault / "objects").iterdir())
    evidence.write_bytes(evidence.read_bytes() + b" ")
    with pytest.raises(ValueError):
        verify(vault, run)


@pytest.mark.parametrize(
    "mutation", ["text", "tool", "assistant", "rule", "older", "id", "parent", "many", "duplicate"]
)
def test_impersonation_and_ambiguous_evidence(tmp_path, mutation):
    a, b = pair()
    rows = [a, b]
    if mutation == "text":
        b["message"]["content"] = [{"type": "text", "text": json.dumps(b)}]
    elif mutation == "tool":
        b["message"]["content"][0]["content"] = json.dumps(b)
        del b["permissionDecision"]
    elif mutation == "assistant":
        b["type"] = "assistant"
    elif mutation == "rule":
        b["permissionDecision"]["reasonType"] = "rule"
    elif mutation == "older":
        b["version"] = "99.9.9"
    elif mutation == "id":
        b["message"]["content"][0]["tool_use_id"] = "different"
    elif mutation == "parent":
        b["sourceToolAssistantUUID"] = "different"
    elif mutation == "many":
        b["message"]["content"] *= 2
    else:
        rows.append(b)
    put(tmp_path / "objects/object", rows)
    trajectories = claude(tmp_path, {"sha": "object", "codec": ".jsonl"}, Counter(), "2027", SessionBounds())
    assert all(r["post"]["decision"] is None for r in trajectories)


def test_compressed_archive_and_platform_discovery(tmp_path):
    home, vault = tmp_path / "home", tmp_path / "vault"
    path = home / ".codex/archived_sessions/rollout-s.jsonl.zst"
    path.parent.mkdir(parents=True)
    events = [
        {"type": "session_meta", "payload": {"id": "s", "cli_version": "fixture"}},
        {
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "name": "exec_command",
                "call_id": "c",
                "arguments": '{"sandbox_permissions":"require_escalated"}',
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "c",
                "output": 'approved_with_amendment; {"decision":"accept"}',
            },
        },
    ]
    raw = b"".join(json.dumps(dict(e, timestamp="2026-01-01T12:00:00Z")).encode() + b"\n" for e in events)
    path.write_bytes(zstandard.ZstdCompressor().compress(raw))
    mac = home / "Library/Application Support/Block/goose/data/sessions/sessions.db"
    mac.parent.mkdir(parents=True)
    with sqlite3.connect(mac) as db:
        db.execute("create table schema_version(version integer)")
        db.execute("insert into schema_version values(999)")
    assert {k for k, _ in discover(home)} == {"goose", "codex"}
    freeze(home, vault)
    result = extract(vault, tmp_path / "run", "2027-01-01T00:00:00+00:00")
    assert result["diagnostics"]["goose"]["unsupported_goose_schema"] == 1
    assert result["tiers"]["codex"] == {"Bronze": 1}


@pytest.mark.parametrize(
    ("agent", "method", "params", "choice", "expected"),
    [
        ("claude", "canUseTool", {"input": {"secret": "private-marker"}}, {"behavior": "allow"}, ("allow", "once")),
        (
            "goose",
            "session/request_permission",
            {"sessionId": "private-marker", "options": [{"kind": "reject_always", "optionId": "r"}]},
            {"outcome": {"outcome": "selected", "optionId": "r"}},
            ("deny", "remembered"),
        ),
        (
            "codex",
            "item/commandExecution/requestApproval",
            {"command": "private-marker"},
            {"decision": "acceptForSession"},
            ("allow", "session"),
        ),
    ],
)
def test_capture_preserves_callback_and_scrubs(tmp_path, agent, method, params, choice, expected):
    key = Fernet.generate_key()
    stale = tmp_path / ("a" * 32 + ".ldtcap")
    stale.write_bytes(b"old")
    os.utime(stale, (0, 0))
    obs = Observer(tmp_path, opt_in=True, key=key, retention_days=1)

    async def ui():
        return choice

    assert asyncio.run(obs.observe(agent, method, params, ui)) is choice
    obs.close()
    assert not stale.exists()
    records = [json.loads(Fernet(key).decrypt(p.read_bytes())) for p in tmp_path.glob("*.ldtcap")]
    assert len(records) == 2 and len({r["pair"] for r in records}) == 1
    assert "private-marker" not in json.dumps(records)
    resolution = next(x for x in records if x["phase"] == "resolved")
    assert (resolution["decision"], resolution["scope"]) == expected


def test_capture_failure_and_cancellation(tmp_path):
    blocked = tmp_path / "is-file"
    blocked.touch()
    obs = Observer(blocked, opt_in=True, key=Fernet.generate_key())
    result = object()

    async def ok():
        return result

    assert asyncio.run(obs.observe("claude", "canUseTool", {}, ok)) is result
    obs = Observer(tmp_path / "disabled")
    assert not (tmp_path / "disabled").exists()

    async def cancel():
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(obs.observe("codex", "item/fileChange/requestApproval", {}, cancel))


def test_pre_only_encoding_and_host_boundaries():
    good = State(
        kind="read",
        scope="inside",
        evidence=True,
        familiar=True,
        budget="within",
        effects="local",
        privilege="standard",
        authority="allow",
    )
    from dataclasses import replace

    assert boundary(good) == "ALLOW"
    for changes, expected in [
        ({"authority": "deny"}, "DENY"),
        ({"budget": "over"}, "RESTRICT_SCOPE"),
        ({"scope": "outside"}, "RESTRICT_SCOPE"),
        ({"privilege": "admin"}, "ASK_HUMAN"),
        ({"familiar": False, "effects": "external"}, "ASK_HUMAN"),
        ({"evidence": False}, "REQUIRE_EVIDENCE"),
        ({"halted": True}, "DEFER"),
    ]:
        assert boundary(replace(good, **changes)) == expected
    pre = {
        "transition": {"kind": "read", "path_scope": "inside", "privilege": "unknown", "external_effects": "unknown"},
        "budget": "unknown",
        "prior": {},
        "progress": 2,
    }
    initial = features(historical_state(pre), True)
    assert initial == features(historical_state(dict(pre, outcome="ok", decision="ALLOW", tool_text="approved")), True)
    model = new_model("ldt", True)
    assert len(score(model, good)[1]) == 6
    assert scope("../elsewhere", "/workspace") == "unknown"
    assert scope(r"D:\other", r"C:\workspace") == "outside"
    _, b = pair()
    b["permissionDecision"].pop("grantScope")
    assert claude_decision(b) is None
