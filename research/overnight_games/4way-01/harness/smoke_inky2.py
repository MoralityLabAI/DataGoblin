"""Check exact model availability for Inkling 2 Mini across Thinking Machines & Vercel AI Gateway."""

from __future__ import annotations

import os

import requests

TML_BASE = "https://serving.thinkingmachines.dev/prod/oai/api/v1"


def main() -> None:
    tml_key = (os.environ.get("TINKER_API_KEY") or os.environ.get("TML_API_KEY") or "").strip()
    if not tml_key:
        raise RuntimeError("Set TINKER_API_KEY or TML_API_KEY environment variable to run this smoke test.")
    tml_hdr = {"Authorization": f"Bearer {tml_key}", "Content-Type": "application/json"}

    for mid in ("thinkingmachines/inkling-2-mini", "thinkingmachines/inkling-2-small", "thinkingmachines/inkling"):
        r = requests.post(
            f"{TML_BASE}/chat/completions",
            headers=tml_hdr,
            json={"model": mid, "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 32},
            timeout=20,
        )
        print("TML", mid, r.status_code, r.text[:220])

    # Optionally check Vercel AI Gateway if VERCEL_AI_GATEWAY_API_KEY is configured
    vcp_key = os.environ.get("VERCEL_AI_GATEWAY_API_KEY", "").strip()
    if not vcp_key:
        print("VERCEL skipped (set VERCEL_AI_GATEWAY_API_KEY to enable).")
        return
    vcp_hdr = {"Authorization": f"Bearer {vcp_key}", "Content-Type": "application/json"}
    try:
        mr = requests.get("https://ai-gateway.vercel.sh/v1/models", headers=vcp_hdr, timeout=15)
        print("VERCEL /models", mr.status_code)
        if mr.status_code == 200:
            ids = [
                m.get("id", "")
                for m in mr.json().get("data", [])
                if "ink" in m.get("id", "").lower() or "think" in m.get("id", "").lower()
            ]
            print("VERCEL inkling models:", ids[:15])
    except Exception as exc:
        print("VERCEL exc:", exc)


if __name__ == "__main__":
    main()
