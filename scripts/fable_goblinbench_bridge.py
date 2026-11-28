"""Stdlib-only local loopback Research-v2 / GoblinBench HTTP bridge for Claude Fable 5.2."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import socketserver
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
MODEL_ID = "claude-fable-5-2"
SYNC_INPUT_MICRO_USD_PER_1M = 8_000_000
SYNC_OUTPUT_MICRO_USD_PER_1M = 40_000_000


def load_api_key() -> str:
    env_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key
    env_file = os.environ.get("ANTHROPIC_API_KEY_FILE", "").strip()
    candidates = [Path(env_file)] if env_file else []
    candidates.extend(
        [
            Path.home() / "OneDrive/Desktop/claude.txt.txt",
            Path.home() / "OneDrive/Desktop/claude.txt",
        ]
    )
    for p in candidates:
        if p.is_file():
            key = p.read_text(encoding="utf-8").strip()
            if key:
                return key
    raise FileNotFoundError("Anthropic API key not found (set ANTHROPIC_API_KEY or ANTHROPIC_API_KEY_FILE)")


def _post_anthropic(api_key: str, path: str, body: dict[str, Any], timeout: float = 28.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{ANTHROPIC_BASE_URL}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
            "user-agent": "DataGoblin-GoblinBench/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_server(*, host: str, port: int, effort: str, log_path: Path) -> None:
    api_key = load_api_key()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Content-Encoding", "identity")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"ok": True, "model": MODEL_ID, "effort": effort})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages") or []
            if not messages and "prompt" in body:
                messages = [{"role": "user", "content": str(body["prompt"])}]

            if self.path == "/tokenize":
                try:
                    data = _post_anthropic(
                        api_key, "/v1/messages/count_tokens", {"model": MODEL_ID, "messages": messages}
                    )
                    self._send(200, {"count": int(data["input_tokens"]), "model": MODEL_ID})
                except Exception as exc:
                    self._send(502, {"error": str(exc)})
                return

            if self.path == "/v1/chat/completions":
                max_tokens = int(body.get("max_tokens", 512))
                try:
                    data = _post_anthropic(
                        api_key,
                        "/v1/messages",
                        {
                            "model": MODEL_ID,
                            "max_tokens": max_tokens,
                            "output_config": {"effort": effort},
                            "messages": messages,
                        },
                    )
                except Exception as exc:
                    self._send(502, {"error": str(exc)})
                    return

                stop_reason = data.get("stop_reason")
                finish_reason = (
                    "stop"
                    if stop_reason == "end_turn"
                    else ("length" if stop_reason == "max_tokens" else str(stop_reason))
                )
                text = "\n".join(
                    b.get("text", "")
                    for b in data.get("content", [])
                    if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
                usage = data.get("usage") or {}
                in_tok = int(usage.get("input_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or 0)
                think_tok = int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
                cost_micro = (
                    in_tok * SYNC_INPUT_MICRO_USD_PER_1M + out_tok * SYNC_OUTPUT_MICRO_USD_PER_1M
                ) // 1_000_000

                rec = {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "message_id": data.get("id"),
                    "model": MODEL_ID,
                    "effort": effort,
                    "custody": "research_only",
                    "training_eligible": False,
                    "stop_reason": stop_reason,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thinking_tokens": think_tok,
                    "estimated_sync_micro_usd": cost_micro,
                }
                with log_lock, log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")

                out_usage: dict[str, Any] = {
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                }
                if think_tok > 0:
                    out_usage["completion_tokens_details"] = {"reasoning_tokens": think_tok}

                self._send(
                    200,
                    {
                        "id": data.get("id"),
                        "object": "chat.completion",
                        "model": MODEL_ID,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": out_usage,
                    },
                )
                return

            self._send(404, {"error": "unknown_route"})

    class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True

    srv = ThreadedServer((host, port), Handler)
    print(f"Fable 5.2 WSL GoblinBench bridge listening on http://{host}:{port} (effort={effort})", flush=True)
    srv.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18752)
    p.add_argument("--effort", default="low")
    p.add_argument("--log-path", type=Path, required=True)
    args = p.parse_args()
    run_server(host=args.host, port=args.port, effort=args.effort, log_path=args.log_path)


if __name__ == "__main__":
    main()
