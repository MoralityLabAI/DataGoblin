"""Short-lived, authenticated loopback transport for the free hosted Inkling model."""
from __future__ import annotations

import hmac
import http.client
import json
import os
import secrets
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
HOST = "tinker.thinkingmachines.dev"
ROUTE = "/v1/chat/completions"
UPSTREAM = "/services/tinker-prod/oai/api" + ROUTE
LIMIT = 512 * 1024
MAX_TURNS = 32


class ProviderError(Exception):
    """Only locally constructed errors may cross the adapter."""


def hosted_transport() -> Callable[[dict], dict]:
    key = os.environ.get("TINKER_API_KEY")
    if not key or any(c.isspace() for c in key):
        raise ValueError("valid TINKER_API_KEY required")

    def complete(payload: dict) -> dict:
        if payload.get("model") != MODEL:
            raise ValueError("only the pinned free model is allowed")
        conn = http.client.HTTPSConnection(HOST, timeout=60)
        try:
            conn.request("POST", UPSTREAM, json.dumps(payload).encode(),
                         {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ProviderError(f"provider_http_{response.status}")
            raw = response.read(LIMIT + 1)
            if len(raw) > LIMIT or key.encode() in raw:
                raise ProviderError("invalid_provider_response")
            result = json.loads(raw)
            if not isinstance(result, dict) or not result.get("choices"):
                raise ProviderError("missing_choices")
            return result
        finally:
            conn.close()

    return complete


@contextmanager
def adapter(complete: Callable[[dict], dict], *, limit: int) -> Iterator[tuple[int, str]]:
    """Only the launcher holds the token. No generic hosted proxy is exposed by the CLI."""
    if not 1 <= limit <= MAX_TURNS:
        raise ValueError("invalid call budget")
    token = secrets.token_urlsafe(32)
    calls = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(65)

        def reply(self, status: int, data: dict) -> None:
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            nonlocal calls
            if self.path != ROUTE or not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode(),
            ):
                self.reply(403, {"error": "refused"})
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 1 <= length <= LIMIT or self.headers.get("Transfer-Encoding"):
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or payload.get("model") != MODEL or payload.get("stream", False):
                    raise ValueError
                if not isinstance(payload.get("messages"), list) or not payload["messages"]:
                    raise ValueError
                # Preserve native tool definitions, choices, call IDs, arguments and tool results.
                forwarded = {k: payload[k] for k in ("model", "messages", "tools", "tool_choice", "temperature")
                             if k in payload}
                maximum = payload.get("max_tokens", payload.get("max_completion_tokens", 768))
                if type(maximum) is not int or not 1 <= maximum <= 768:
                    raise ValueError
                forwarded.update(max_tokens=maximum, reasoning_effort="low")
            except (ValueError, TypeError, RecursionError):
                self.reply(400, {"error": "invalid_request"})
                return
            if calls >= limit:
                self.reply(429, {"error": "local_call_budget"})
                return
            calls += 1
            try:
                result = complete(forwarded)
            except ProviderError as exc:
                self.reply(502, {"error": str(exc)})
                return
            except (OSError, http.client.HTTPException, ValueError, RecursionError):
                self.reply(502, {"error": "provider_unavailable"})
                return
            self.reply(200, result)

    # Serial dispatch makes the per-root limit atomic, including failed requests.
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield server.server_port, token
        finally:
            server.shutdown()
            thread.join()


def public_probe() -> dict:
    """Exercise both sides of the real adapter with a fixed public tool exchange."""
    with adapter(hosted_transport(), limit=2) as (port, token):
        def request(messages: list, tools: list) -> dict:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=70)
            try:
                body = {"model": MODEL, "messages": messages, "tools": tools, "max_tokens": 256, "temperature": 0}
                conn.request("POST", ROUTE, json.dumps(body), {"Authorization": "Bearer " + token})
                response = conn.getresponse()
                result = json.loads(response.read())
                if response.status != 200:
                    raise RuntimeError(result["error"])
                return result["choices"][0]["message"]
            finally:
                conn.close()

        messages = [{"role": "user", "content": "Call public_marker once, then repeat its returned marker verbatim."}]
        tools = [{"type": "function", "function": {"name": "public_marker", "description": "Get a public test marker.",
                  "parameters": {"type": "object", "properties": {}, "required": []}}}]
        answer = request(messages, tools)
        calls = answer.get("tool_calls", [])
        if (len(calls) != 1 or calls[0]["function"]["name"] != "public_marker"
                or json.loads(calls[0]["function"]["arguments"]) != {} or not calls[0].get("id")):
            raise RuntimeError("public native tool request failed")
        messages.extend([{"role": "assistant", "content": answer.get("content"), "tool_calls": calls},
                         {"role": "tool", "tool_call_id": calls[0]["id"], "content": "FILT17-PUBLIC-OK"}])
        final = request(messages, tools)
        if "FILT17-PUBLIC-OK" not in (final.get("content") or "") or final.get("tool_calls"):
            raise RuntimeError("public tool result was not consumed")
    return {"scope": "public scripted prompt", "native_tool_roundtrip": True, "model": MODEL, "hosted_calls": 2}


if __name__ == "__main__":
    print(json.dumps(public_probe()))
