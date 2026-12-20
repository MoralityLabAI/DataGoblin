"""One-shot Linux Prime Agent sandbox and a serialized, free-model-only relay."""

from __future__ import annotations

import json
import socketserver
import subprocess
import tempfile
import threading
from collections.abc import Callable
from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

if __package__:
    from .prime_probe import MODEL, PROVIDER, TASK, account_check, require_available, summarize, unique_fields
else:
    from prime_probe import MODEL, PROVIDER, TASK, account_check, require_available, summarize, unique_fields

LIMIT = 10
MAX_BYTES = 2 << 20
PATH = "/v1/chat/completions"
FIELDS = {"model", "messages", "tools", "tool_choice", "stream", "stream_options", "temperature",
          "top_p", "max_tokens", "max_completion_tokens", "reasoning_effort", "parallel_tool_calls"}
Row = dict[str, Any]


class Denied(Exception):
    """Only fixed diagnostic codes are safe to report."""


def unique(pairs: list[tuple[str, Any]]) -> Row:
    try:
        return unique_fields(pairs)
    except ValueError:
        raise Denied("duplicate_key") from None


def constrain(raw: bytes) -> bytes:
    request = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(request, dict) or request.get("model") != MODEL:
        raise Denied("model")
    if request.keys() - FIELDS or request.get("stream") is not True:
        raise Denied("options")
    if not isinstance(request.get("messages"), list) or not request["messages"]:
        raise Denied("messages")
    # Rebuild the upstream envelope. No routing hints, user headers, provider lists or alternate URLs.
    body = {key: request[key] for key in ("messages", "tools") if key in request}
    body.update(model=MODEL, stream=True, stream_options={"include_usage": True},
                max_tokens=4096, reasoning_effort="low")
    return json.dumps(body, allow_nan=False).encode()


def inspect_stream(data: bytes) -> tuple[int, int]:
    """Hold each SSE response until the model, end marker and available usage have been checked."""
    seen = done = False
    usage = (0, 0)
    for line in data.decode().splitlines():
        if not line or line.startswith(":"):
            continue
        if done or not line.startswith("data:"):
            raise Denied("stream")
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            continue
        row = json.loads(payload, object_pairs_hook=unique)
        if row.get("model") != MODEL:
            raise Denied("upstream_error_or_model")
        choices = row["choices"]
        if any(choice.get("finish_reason") not in (None, "stop", "length", "tool_calls", "function_call")
               for choice in choices):
            raise Denied("stream_error")
        seen = True
        info = row.get("usage") or {}
        for obj in (row, info, *choices):
            if (obj.get("error") is not None or any(obj.get(k) for k in
                    ("fallback", "is_fallback", "fallback_model", "quota_exceeded", "rate_limited"))
                    or obj.get("quota_remaining", 1) <= 0):
                raise Denied("upstream_error_or_model")
            if any(obj.get(k) for k in ("cost", "cost_usd", "total_cost", "total_cost_usd")):
                raise Denied("unexpected_cost")
        if info:
            usage = int(info.get("prompt_tokens", 0)), int(info.get("completion_tokens", 0))
    if not (seen and done):
        raise Denied("incomplete_stream")
    return usage


def upstream(env: dict[str, str], body: bytes) -> bytes:
    if account_check(env) != (True, True):
        raise Denied("permission_or_price")
    headers = {"Authorization": "Bearer " + env["PRIME_API_KEY"], "Content-Type": "application/json"}
    if env.get("PRIME_TEAM_ID"):
        headers["X-Prime-Team-ID"] = env["PRIME_TEAM_ID"]
    conn = HTTPSConnection("api.pinference.ai", timeout=85)
    try:
        conn.request("POST", "/api" + PATH, body, headers)
        result = conn.getresponse()
        if result.status != 200:
            raise Denied(f"http_{result.status}")
        try:
            require_available(result.headers)
        except ValueError:
            raise Denied("quota_or_fallback") from None
        if result.headers.get_content_type() != "text/event-stream":
            raise Denied("content_type")
        data = result.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise Denied("response_size")
        return data
    finally:
        conn.close()


class Gate:
    """Single-request critical section. First refusal or upstream failure latches the relay shut."""

    def __init__(self, send: Callable[[bytes], bytes]) -> None:
        self.send = send
        self.stop: str | None = None
        self.attempts = 0
        self.usage: list[tuple[int, int]] = []
        self.roles: list[str] = []

    def submit(self, raw: bytes) -> bytes:
        if self.stop:
            raise Denied(self.stop)
        try:
            if self.attempts >= LIMIT:
                raise Denied("call_limit")
            body = constrain(raw)
            self.attempts += 1
            # Descriptive only. Every request is subject to identical controls.
            root = any(TASK.split(".")[0] in str(m.get("content"))
                       for m in json.loads(body)["messages"] if m.get("role") == "user")
            self.roles.append("root" if root else "other")
            data = self.send(body)
            self.usage.append(inspect_stream(data))
            return data
        except Denied as exc:
            self.stop = str(exc)
        except (Exception, SystemExit):
            self.stop = "metadata_transport_or_format"
        raise Denied(self.stop)


def handler(gate: Gate) -> type[BaseHTTPRequestHandler]:
    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def setup(self) -> None:
            self.request.settimeout(10)
            super().setup()

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
            gate.stop = gate.stop or "local_http"
            super().send_error(403, "Free-only relay stopped")

        def do_POST(self) -> None:
            try:
                lengths = self.headers.get_all("Content-Length") or []
                if (self.path != PATH or len(lengths) != 1 or not lengths[0].isdigit()
                        or not 0 < int(lengths[0]) <= MAX_BYTES or "Transfer-Encoding" in self.headers
                        or self.headers.get_content_type() != "application/json" or "Content-Encoding" in self.headers):
                    raise Denied("envelope")
                raw = self.rfile.read(int(lengths[0]))
                if len(raw) != int(lengths[0]):
                    raise Denied("truncated")
                result = gate.submit(raw)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)
            except (OSError, ValueError, Denied):
                self.send_error(403)
    return Local


def isolated(binary: Path, python: Path, gate: Gate) -> Row:
    """The unshared process sees a Unix socket, a disposable home and two read-only installations."""
    import os

    sandbox = Path(__file__).with_name("prime_sandbox.sh").resolve()
    binary = binary.resolve(strict=True)
    kernel = python.absolute().parent.parent
    if binary.name != "prime-agent" or not (kernel / "pyvenv.cfg").is_file():
        raise ValueError("Expected prime-agent and a dedicated kernel virtual environment")
    if not hasattr(socketserver, "UnixStreamServer"):
        raise ValueError("The guarded run requires Linux")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        root, relay = Path(tmp) / "root", Path(tmp) / "relay"
        root.mkdir()
        relay.mkdir()
        provider = {"api": "openai-completions", "apiKey": "local-only", "baseUrl": "http://127.0.0.1:17842/v1",
                    "models": [{"id": MODEL, "name": MODEL, "contextWindow": 1048576, "maxTokens": 4096}]}
        (relay / "models.json").write_text(json.dumps({"providers": {PROVIDER: provider}}), encoding="utf-8")
        (relay / "task").write_text(TASK, encoding="utf-8")
        with socketserver.UnixStreamServer(str(relay / "socket"), handler(gate)) as server:
            # No threads per request. A second request waits until the first was fully inspected.
            thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
            thread.start()
            try:
                result = subprocess.run(
                    ["unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork", "--kill-child",
                     "sh", str(sandbox), str(root), str(binary.parent), str(kernel), str(relay)],
                    cwd=tmp, env={"PATH": os.defpath + ":/usr/sbin:/sbin", "LANG": "C.UTF-8"},
                    stdin=subprocess.DEVNULL, capture_output=True, timeout=360, check=False,
                )
            finally:
                server.shutdown()
                thread.join()
    try:
        summary = summarize(result.stdout.decode(), live=True)
    except (ValueError, KeyError, TypeError, AttributeError):
        summary = {"passed": False}
    summary.update(guard_stop=gate.stop, attempts=gate.attempts, roles=gate.roles, verified_streams=len(gate.usage),
                   usage=gate.usage, exit_code=result.returncode)
    summary["passed"] = bool(summary["passed"] and not gate.stop and not result.returncode and gate.usage
                             and "other" in gate.roles and gate.roles.count("root") == summary["root_turns"])
    return summary
