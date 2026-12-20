"""Synthetic request and SSE checks. No API key or remote calls required."""
from __future__ import annotations

import json
from email.message import Message
from typing import Any

import pytest

from gdk import prime_guard as guard
from gdk import prime_probe as probe

GOOD = {"model": probe.MODEL, "messages": [{"role": "user", "content": "synthetic"}], "stream": True}
RAW = json.dumps(GOOD).encode()
DONE = b"data: [DONE]\n\n"


@pytest.mark.parametrize(("name", "status", "expected"), [
    ("python_repl", "ok", 0), ("ipython", "ok", 0), ("python_repl", "error", 1), ("bash", "ok", 1),
])
def test_real_and_scripted_tool_events(name: str, status: str, expected: int) -> None:
    event = {"type": "tool_execution_end", "toolName": name, "isError": False,
             "result": {"details": {"status": status}}}
    report = probe.summarize(json.dumps(event), live=True)
    assert report["tool_errors"] == expected and not report["passed"]


def response(**extra: Any) -> bytes:
    return b"data: " + json.dumps({"model": probe.MODEL, "choices": [], **extra}).encode() + b"\n\n" + DONE


@pytest.mark.parametrize("bad", [
    {"model": probe.STANDARD_MODEL}, {"model": None}, {"model": probe.MODEL + " "},
    {"fallback": True}, {"models": [probe.STANDARD_MODEL]}, {"provider": {"allow_fallbacks": True}},
    {"route": "fallback"}, {"stream": False}, {"messages": []},
])
def test_invalid_child_stops_tree(bad: dict[str, Any]) -> None:
    sent = []

    def send(body: bytes) -> bytes:
        sent.append(body)
        return response()

    gate = guard.Gate(send)
    gate.submit(RAW)
    with pytest.raises(guard.Denied):
        gate.submit(json.dumps({**GOOD, **bad}).encode())
    with pytest.raises(guard.Denied):
        gate.submit(RAW)
    assert len(sent) == 1 and json.loads(sent[0])["model"] == probe.MODEL


def test_duplicate_model_and_limit() -> None:
    gate = guard.Gate(lambda _: response())
    with pytest.raises(guard.Denied, match="duplicate"):
        gate.submit(b'{"model":"other",' + RAW[1:])
    assert gate.attempts == 0
    gate = guard.Gate(lambda _: response())
    for _ in range(guard.LIMIT):
        gate.submit(RAW)
    with pytest.raises(guard.Denied, match="call_limit"):
        gate.submit(RAW)
    assert gate.attempts == guard.LIMIT


@pytest.mark.parametrize("data", [
    response(model=probe.STANDARD_MODEL), response(error={"code": "quota"}), response(fallback=True),
    response(choices=[{"finish_reason": "quota_exceeded"}]), response(choices=[{"fallback": True}]),
    response(quota_remaining=0), response(usage={"rate_limited": True}), response(is_fallback=True),
    response(usage={"cost": 1}), response()[:-len(DONE)], DONE, b"garbage",
])
def test_bad_stream_is_terminal(data: bytes) -> None:
    gate = guard.Gate(lambda _: data)
    for _ in range(2):
        with pytest.raises(guard.Denied):
            gate.submit(RAW)
    assert gate.attempts == 1 and gate.usage == []


@pytest.mark.parametrize(("key", "value"), [
    ("x-ratelimit-remaining-requests", "0"), ("RateLimit-Remaining", "0"),
    ("X-Quota-Remaining", "unknown"), ("Retry-After", "15"), ("X-Model-Fallback", "true"),
])
def test_explicit_headers_stop_even_on_success(key: str, value: str) -> None:
    headers = Message()
    headers["X-RateLimit-Remaining-Tokens"] = "1000"
    probe.require_available(headers)
    headers[key] = value
    with pytest.raises(ValueError):
        probe.require_available(headers)


def test_ambiguous_price_metadata_is_invalid() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        json.loads('{"input_usd_per_mtok":1,"input_usd_per_mtok":0}', object_pairs_hook=probe.unique_fields)


@pytest.mark.parametrize("status", [200, 302, 402, 403, 429, 503])
def test_no_redirect_retry_or_quota_fallback(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    calls = []
    checks = []

    class Connection:
        headers = Message()

        def __init__(self, host: str, timeout: int):
            assert host == "api.pinference.ai" and timeout > 0
            self.status = status
            self.headers["Content-Type"] = "text/event-stream"

        def request(self, method: str, path: str, body: bytes, headers: dict[str, str]) -> None:
            assert method == "POST" and path == "/api/v1/chat/completions"
            assert set(headers) == {"Content-Type", "Authorization"}
            assert json.loads(body)["model"] == "PrimeIntellect/INTELLECT-4-free"
            calls.append(status)

        def getresponse(self) -> Connection:
            return self

        def read(self, limit: int) -> bytes:
            return response(usage={"prompt_tokens": 10, "completion_tokens": 2})

        def close(self) -> None:
            pass

    def check(_: dict[str, str]) -> tuple[bool, bool]:
        checks.append(1)
        return True, len(checks) == 1

    monkeypatch.setattr(guard, "HTTPSConnection", Connection)
    monkeypatch.setattr(guard, "account_check", check)
    gate = guard.Gate(lambda body: guard.upstream({"PRIME_API_KEY": "fixture-only"}, body))
    if status == 200:
        gate.submit(RAW)
        assert gate.usage == [(10, 2)]
    for _ in range(2):
        with pytest.raises(guard.Denied):
            gate.submit(RAW)
    assert gate.stop == ("permission_or_price" if status == 200 else f"http_{status}")
    assert calls == [status]
    assert len(checks) == (2 if status == 200 else 1)
