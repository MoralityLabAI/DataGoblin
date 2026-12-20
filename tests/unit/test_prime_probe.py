"""Price checks and an optional credential-free Prime Agent routing experiment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from gdk import prime_probe as probe


def test_free_model_requires_exact_flag_and_complete_zero_prices() -> None:
    rates = dict.fromkeys(probe.RATES, 0)
    free = {"id": "PrimeIntellect/INTELLECT-4-free", "is_free": True, "pricing": {**rates, "effective_at": None}}
    standard = {**free, "id": "PrimeIntellect/INTELLECT-4"}
    assert probe.zero_priced([standard, free])
    assert not probe.zero_priced([standard])
    assert not probe.zero_priced([free, free])
    assert not probe.zero_priced([{**free, "is_free": 1}])
    assert not probe.zero_priced([{**free, "pricing": {**rates, "request_fee": 1}}])
    for rate in rates:
        assert not probe.zero_priced([{**free, "pricing": {k: 0 for k in rates if k != rate}}])
        for bad in (0.01, False, None, "0"):
            assert not probe.zero_priced([{**free, "pricing": {**rates, rate: bad}}])


@pytest.mark.parametrize(("permission", "zero", "listed", "check"), [
    (False, True, True, False), (True, False, True, False), (True, True, False, False), (True, True, True, True),
])
def test_preflight_only_lists_models(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                    permission: bool, zero: bool, listed: bool, check: bool) -> None:
    flags = ["--check"] if check else ["--live", "--confirmed-free"]
    monkeypatch.setattr(sys, "argv", ["prime_probe.py", "--binary", sys.executable, *flags])
    monkeypatch.setattr(probe, "account_check", lambda _: (permission, zero))
    monkeypatch.setenv("PRIME_API_KEY", "fixture-only")

    def listing(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[1:] == ["model", "list", "INTELLECT-4"]
        assert kwargs["env"]["PRIME_AGENT_CODING_AGENT_DIR"] == str(Path(kwargs["cwd"]) / "agent")
        model = probe.MODEL if listed else probe.STANDARD_MODEL
        return subprocess.CompletedProcess(command, 0, f"prime-inference {model}\n")

    monkeypatch.setattr(subprocess, "run", listing)
    assert probe.main() == (0 if check else 2)
    output = json.loads(capsys.readouterr().out)
    assert output["model"] == "PrimeIntellect/INTELLECT-4-free"
    assert output["inference"] is output["price_verified"] is False
    assert "remaining_allowance" in output["unverified"]


def chunk(delta: dict[str, Any], reason: str | None = None) -> str:
    row = {"id": "fixture", "object": "chat.completion.chunk", "created": 1, "model": probe.MODEL,
           "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
    return "data: " + json.dumps(row) + "\n\n"


@pytest.mark.skipif(not (os.getenv("PRIME_TEST_BINARY") and os.getenv("PRIME_TEST_KERNEL")),
                    reason="Requires the pinned CLI and a preinstalled kernel")
@pytest.mark.parametrize("override", [False, True])
def test_prime_agent_loopback(tmp_path: Path, override: bool) -> None:
    """Use the real print host and model resolver, with no credentials or upstream connection."""
    steps = probe.script()["responses"]
    if override:
        args = steps[1]["content"][0]["arguments"]
        selector = f"{probe.PROVIDER}/{probe.STANDARD_MODEL}"
        args["code"] = args["code"].replace("name='sum'", f"name='sum', model='{selector}'")
    seen: list[tuple[bool, str]] = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = request["messages"]
            # The root gets the synthetic task, the child gets just the sum question.
            root = any("Use only the IPython tool on these synthetic values" in str(m["content"])
                       for m in messages if m["role"] == "user")
            seen.append((root, request["model"]))
            if self.path != "/v1/chat/completions" or request["model"] != probe.MODEL or len(seen) > 5:
                self.send_error(403)
                return
            turn = sum(m["role"] == "assistant" for m in messages)
            reply = steps[turn] if root else "55"
            if isinstance(reply, str):
                delta, reason = {"content": reply}, "stop"
            else:
                call = reply["content"][0]
                function = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
                delta = {"tool_calls": [{"index": 0, "id": f"call_{turn}", "type": "function", "function": function}]}
                reason = "tool_calls"
            body = (chunk({"role": "assistant", **delta}) + chunk({}, reason) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    agent = tmp_path / "agent"
    agent.mkdir()
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC") if key in os.environ}
    env.update(dict.fromkeys(("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMP", "TEMP"), str(tmp_path)))
    env.update(PRIME_AGENT_CODING_AGENT_DIR=str(agent), PI_OFFLINE="1", PI_SKIP_VERSION_CHECK="1",
               PRIME_AGENT_KERNEL_PYTHON=str(Path(os.environ["PRIME_TEST_KERNEL"]).absolute()),
               PRIME_AGENT_TELEMETRY="0", NO_PROXY="localhost,127.0.0.1",
               HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")
    binary = Path(os.environ["PRIME_TEST_BINARY"]).resolve()
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        models = [{"id": m, "name": m, "contextWindow": 1048576, "maxTokens": 131072}
                  for m in (probe.MODEL, probe.STANDARD_MODEL)]
        provider = {"baseUrl": f"http://127.0.0.1:{server.server_port}/v1", "apiKey": "fixture-only",
                    "api": "openai-completions", "models": models}
        (agent / "models.json").write_text(json.dumps({"providers": {probe.PROVIDER: provider}}), encoding="utf-8")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run([binary, "--mode", "json", "--no-context-files", "--no-skills",
                                     "--no-prompt-templates", "--provider", probe.PROVIDER, "--model", probe.MODEL,
                                     "--no-session", "-p", probe.TASK], env=env, cwd=tmp_path, capture_output=True,
                                    encoding="utf-8", timeout=180, check=True, stdin=subprocess.DEVNULL)
        finally:
            server.shutdown()
            thread.join()
    summary = probe.summarize(result.stdout, live=True)
    assert [model for root, model in seen if root] == [probe.MODEL] * 4
    assert [model for root, model in seen if not root] == [probe.STANDARD_MODEL if override else probe.MODEL]
    assert summary["matched"] and summary["answer_correct"]
    assert summary["tool_errors"] == int(override)
    assert summary["child_selector_matched"] == summary["passed"] == (not override)
