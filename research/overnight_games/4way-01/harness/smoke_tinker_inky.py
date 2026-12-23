"""Smoke test live $0.00 hosted Inkling-2-Mini via Tinker endpoint."""
from __future__ import annotations

import pathlib
import time
import requests

key = pathlib.Path(r"C:\Users\patri\OneDrive\Desktop\thinky.txt.txt").read_text(encoding="utf-8").strip()
base = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

t0 = time.perf_counter()
r = requests.post(
    f"{base}/chat/completions",
    headers=headers,
    json={
        "model": model,
        "messages": [
            {"role": "system", "content": "You are FRANCE in Diplomacy (S1901M). Return JSON only."},
            {"role": "user", "content": 'Return {"orders":["A PAR - BUR"],"reasoning":"Opening push to Burgundy.","messages":[{"to":"GERMANY","text":"Let us DMZ Burgundy."}]}'},
        ],
        "max_completion_tokens": 192,
        "temperature": 0.7,
        "reasoning_effort": "low",
    },
    timeout=60,
)
dt = time.perf_counter() - t0
print("chat/completions status=", r.status_code, f"elapsed={dt:.2f}s")
if r.status_code == 200:
    d = r.json()
    ch = d["choices"][0]
    msg = ch["message"]
    print("model=", d.get("model"))
    print("usage=", d.get("usage"))
    print("finish_reason=", ch.get("finish_reason"))
    print("content=", repr((msg.get("content") or "")[:300]))
    print("reasoning_chars=", len(msg.get("reasoning_content") or ""))
else:
    print("err=", r.text[:400])
