"""Smoke test Thinking Machines Lab / Tinker OpenAI-compatible endpoint for Inkling 2 Mini."""

from __future__ import annotations

import os

import requests

BASE = "https://serving.thinkingmachines.dev/prod/oai/api/v1"


def main() -> None:
    key = (os.environ.get("TINKER_API_KEY") or os.environ.get("TML_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Set TINKER_API_KEY or TML_API_KEY environment variable to run this smoke test.")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    # Check /models if exposed
    try:
        mr = requests.get(f"{BASE}/models", headers=headers, timeout=15)
        print("/models status=", mr.status_code)
        if mr.status_code == 200:
            data = mr.json()
            ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
            print("models count=", len(ids), "sample=", ids[:20])
        else:
            print("models err=", mr.text[:200])
    except Exception as exc:
        print("/models exc=", exc)

    models = (
        "thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/inkling-2-mini",
        "thinkingmachines/Inkling-2-Small",
    )
    for model_id in models:
        try:
            r = requests.post(
                f"{BASE}/chat/completions",
                headers=headers,
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": 'Reply with JSON only: {"ok": true, "name": "inkling"}'}],
                    "max_tokens": 64,
                    "temperature": 0.2,
                },
                timeout=30,
            )
            print(model_id, "status=", r.status_code)
            if r.status_code == 200:
                d = r.json()
                content = d["choices"][0]["message"].get("content")
                print("  model=", d.get("model"), "usage=", d.get("usage"), "content=", repr(content))
                break
            print("  err=", r.text[:250])
        except Exception as exc:
            print(model_id, "exc=", exc)


if __name__ == "__main__":
    main()
