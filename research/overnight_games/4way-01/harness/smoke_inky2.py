"""Check exact model availability for Inkling 2 Mini across Thinking Machines & Vercel AI Gateway."""
from __future__ import annotations

import pathlib
import requests

tml_key = pathlib.Path(r"C:\Users\patri\OneDrive\Desktop\thinky.txt.txt").read_text(encoding="utf-8").strip()
tml_base = "https://serving.thinkingmachines.dev/prod/oai/api/v1"
tml_hdr = {"Authorization": f"Bearer {tml_key}", "Content-Type": "application/json"}

for mid in ("thinkingmachines/inkling-2-mini", "thinkingmachines/inkling-2-small", "thinkingmachines/inkling"):
    r = requests.post(
        f"{tml_base}/chat/completions",
        headers=tml_hdr,
        json={"model": mid, "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 32},
        timeout=20,
    )
    print("TML", mid, r.status_code, r.text[:220])

# Also check Vercel AI Gateway if vcp_ key supports inkling
vcp_key = pathlib.Path(r"C:\Users\patri\OneDrive\Desktop\vercel.txt.txt").read_text(encoding="utf-8").strip()
vcp_hdr = {"Authorization": f"Bearer {vcp_key}", "Content-Type": "application/json"}
try:
    mr = requests.get("https://ai-gateway.vercel.sh/v1/models", headers=vcp_hdr, timeout=15)
    print("VERCEL /models", mr.status_code)
    if mr.status_code == 200:
        ids = [m.get("id", "") for m in mr.json().get("data", []) if "ink" in m.get("id", "").lower() or "think" in m.get("id", "").lower()]
        print("VERCEL inkling models:", ids[:15])
except Exception as exc:
    print("VERCEL exc:", exc)
