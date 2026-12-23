"""Local OpenAI-compatible HTTP proxy backed by live $0.00 Tinker Inkling-2-Mini.

Lets `driver_court.mjs` and `driver_theysing.mjs` drive `thinkingmachines/Inkling-2-Mini:peft:65536:free`
directly via standard `POST /v1/chat/completions` using `Thinking effort level: 0`
on `/completions` for fast, clean JSON output with zero thinking-token truncation.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import time
import uuid
from pathlib import Path

import aiohttp
from aiohttp import web

FREE_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def make_app(key: str, max_concurrent: int = 16) -> web.Application:
    sem = asyncio.Semaphore(max_concurrent)
    bg_tasks: set[asyncio.Task[None]] = set()
    stats = {"requests": 0, "errors": 0, "prompt_tokens": 0, "generated_tokens": 0, "total_tokens": 0}
    session_holder: dict[str, aiohttp.ClientSession] = {}

    async def on_startup(_app: web.Application) -> None:
        session_holder["s"] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=max_concurrent * 2))

    async def on_cleanup(_app: web.Application) -> None:
        if "s" in session_holder:
            await session_holder["s"].close()

    async def handle_health(_req: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "model_id": "inkling_2_mini", "stats": stats})

    async def handle_chat(req: web.Request) -> web.Response:
        body = await req.json()
        messages = body.get("messages") or []
        sys_txt = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        usr_txt = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") != "system")
        prompt = (
            "<|message_system|><|content_text|>Thinking effort level: 0\n"
            + sys_txt
            + "<|end_message|><|message_user|><|content_text|>"
            + usr_txt
            + "<|end_message|><|message_model|><|content_text|>"
        )
        max_tokens = max(32, min(int(body.get("max_tokens") or 384), 640))
        payload = {
            "model": FREE_MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": float(body.get("temperature", 0.7)),
            "top_p": float(body.get("top_p", 0.95)),
            "stop": ["<|end_message|>"],
        }
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        s = session_holder["s"]
        async with sem:
            last_err = None
            for attempt in range(4):
                try:
                    async with s.post(
                        FREE_BASE + "/completions",
                        headers=headers,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=90),
                    ) as resp:
                        if resp.status == 429 or resp.status >= 500:
                            last_err = f"HTTP {resp.status}"
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        data = await resp.json()
                        if resp.status != 200:
                            stats["errors"] += 1
                            return web.json_response({"error": str(data)[:300]}, status=resp.status)
                        txt = data["choices"][0].get("text") or ""
                        for stop_tok in ("<|end_message|>", "<|start_of_turn|>", "<|channel|>"):
                            if stop_tok in txt:
                                txt = txt.split(stop_tok, 1)[0]
                        txt = txt.strip()
                        u = data.get("usage") or {}
                        p_tok = int(u.get("prompt_tokens", 0))
                        g_tok = int(u.get("completion_tokens", 0))
                        stats["requests"] += 1
                        stats["prompt_tokens"] += p_tok
                        stats["generated_tokens"] += g_tok
                        stats["total_tokens"] += p_tok + g_tok
                        return web.json_response(
                            {
                                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": "inkling_2_mini",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": txt},
                                        "finish_reason": data["choices"][0].get("finish_reason", "stop"),
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": p_tok,
                                    "completion_tokens": g_tok,
                                    "total_tokens": p_tok + g_tok,
                                },
                                "telemetry": {"provider": "tinker_free", "cost_usd": 0.0},
                            }
                        )
                except Exception as exc:
                    last_err = str(exc)
                    await asyncio.sleep(1.5 * (attempt + 1))
            stats["errors"] += 1
            return web.json_response({"error": f"Failed: {last_err}"}, status=502)

    async def handle_shutdown(_req: web.Request) -> web.Response:
        async def _stop() -> None:
            await asyncio.sleep(0.2)
            raise SystemExit(0)

        task = asyncio.create_task(_stop())
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return web.json_response({"status": "shutting_down", "stats": stats})

    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/shutdown", handle_shutdown)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", default="", help="Optional path to Tinker API key file; defaults to TINKER_API_KEY")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--max-concurrent", type=int, default=16)
    args = ap.parse_args()
    if args.key_file:
        key = Path(args.key_file).read_text(encoding="utf-8").strip()
    else:
        key = os.environ.get("TINKER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing Tinker API key (set TINKER_API_KEY env var or pass --key-file)")
    print(f"[tinker_proxy] READY on http://127.0.0.1:{args.port}/v1/chat/completions", flush=True)
    with contextlib.suppress(SystemExit):
        web.run_app(make_app(key, args.max_concurrent), host="127.0.0.1", port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
