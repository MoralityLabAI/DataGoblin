"""Test Thinking Machines Inkling-2-Mini free Tinker speed with effort=0 & chat/completions."""

from __future__ import annotations

import os
import time

import requests

BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def main() -> None:
    key = os.environ.get("TINKER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set TINKER_API_KEY environment variable to run this smoke test.")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    # Test 1: /completions with Thinking effort level: 0 (zero reasoning waste, direct JSON!)
    prompt = (
        "<|message_system|><|content_text|>Thinking effort level: 0\n"
        "You are FRANCE in Diplomacy (S1901M). Return valid JSON only.<|end_message|>"
        "<|message_user|><|content_text|>"
        "Your units: A PAR, A MAR, F BRE. Legal orders: A PAR - BUR, A PAR - PIC, "
        "A MAR - SPA, F BRE - MAO, F BRE - ENG. "
        'Return JSON: {"orders":["..."],"reasoning":"...","messages":[{"to":"GERMANY","text":"..."}]}.'
        "<|end_message|><|message_model|><|content_text|>"
    )
    t0 = time.perf_counter()
    r = requests.post(
        f"{BASE}/completions",
        headers=headers,
        json={
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": 384,
            "temperature": 0.7,
            "top_p": 0.95,
            "stop": ["<|end_message|>"],
        },
        timeout=60,
    )
    dt = time.perf_counter() - t0
    print("COMPLETIONS effort=0 status=", r.status_code, f"elapsed={dt:.2f}s")
    if r.status_code == 200:
        d = r.json()
        txt = d["choices"][0]["text"]
        print("  usage=", d.get("usage"), "tok/s=", round(d["usage"]["completion_tokens"] / max(dt, 1e-6), 1))
        print("  text=", repr(txt[:400]))
    else:
        print("  err=", r.text[:300])

    # Test 2: /chat/completions with reasoning_effort=low and max_completion_tokens=768
    t0 = time.perf_counter()
    r2 = requests.post(
        f"{BASE}/chat/completions",
        headers=headers,
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "You are FRANCE in Diplomacy (S1901M). Return JSON only."},
                {
                    "role": "user",
                    "content": (
                        "Units: A PAR, A MAR, F BRE. Legal: A PAR - BUR, A MAR - SPA, F BRE - MAO. "
                        "Return orders, reasoning, messages."
                    ),
                },
            ],
            "max_completion_tokens": 768,
            "temperature": 0.7,
            "reasoning_effort": "low",
        },
        timeout=60,
    )
    dt2 = time.perf_counter() - t0
    print("CHAT low status=", r2.status_code, f"elapsed={dt2:.2f}s")
    if r2.status_code == 200:
        d = r2.json()
        ch = d["choices"][0]
        msg = ch["message"]
        tps = round(d["usage"]["completion_tokens"] / max(dt2, 1e-6), 1)
        print("  usage=", d.get("usage"), "tok/s=", tps, "finish=", ch.get("finish_reason"))
        print("  content=", repr((msg.get("content") or "")[:300]))
        print("  reasoning_chars=", len(msg.get("reasoning_content") or ""))
    else:
        print("  err=", r2.text[:300])


if __name__ == "__main__":
    main()
