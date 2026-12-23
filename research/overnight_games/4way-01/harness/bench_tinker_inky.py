"""Benchmark parallel throughput of live $0.00 Inkling-2-Mini on Tinker API."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import pathlib
import time
import requests

key = pathlib.Path(r"C:\Users\patri\OneDrive\Desktop\thinky.txt.txt").read_text(encoding="utf-8").strip()
base = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

# Realistic ~600-token Diplomacy prompt
sys_msg = (
    "You are FRANCE in Diplomacy. Reply with valid JSON ONLY: "
    '{"orders": ["..."], "reasoning": "...", "messages": [{"to": "POWER", "text": "..."}]}.'
)
usr_msg = (
    "Phase: S1901M (Type: M)\nBoard:\n"
    "  - AUSTRIA: 3SC [BUD,TRI,VIE] | Units: A BUD, A VIE, F TRI\n"
    "  - ENGLAND: 3SC [EDI,LON,LVP] | Units: F EDI, F LON, A LVP\n"
    "  - FRANCE(YOU): 3SC [BRE,MAR,PAR] | Units: F BRE, A MAR, A PAR\n"
    "  - GERMANY: 3SC [BER,KIE,MUN] | Units: F KIE, A BER, A MUN\n"
    "  - ITALY: 3SC [NAP,ROM,VEN] | Units: F NAP, A ROM, A VEN\n"
    "  - RUSSIA: 4SC [MOS,SEV,STP,WAR] | Units: A WAR, A MOS, F SEV, F STP/SC\n"
    "  - TURKEY: 3SC [ANK,CON,SMY] | Units: F ANK, A CON, A SMY\n"
    "Exact legal orders:\n"
    "  BRE: F BRE - MAO | F BRE - ENG | F BRE - PIC | F BRE H\n"
    "  MAR: A MAR - SPA | A MAR - PIE | A MAR - BUR | A MAR H\n"
    "  PAR: A PAR - BUR | A PAR - PIC | A PAR - GAS | A PAR H\n"
    "Return JSON only."
)

def one_chat(i: int) -> dict:
    t0 = time.perf_counter()
    r = requests.post(
        f"{base}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
            "max_completion_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.95,
            "reasoning_effort": "low",
        },
        timeout=60,
    )
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return {"ok": False, "code": r.status_code, "err": r.text[:160], "dt": dt}
    d = r.json()
    u = d.get("usage", {})
    ch = d["choices"][0]
    msg = ch["message"]
    return {
        "ok": True,
        "dt": dt,
        "p": u.get("prompt_tokens", 0),
        "c": u.get("completion_tokens", 0),
        "t": u.get("total_tokens", 0),
        "content_len": len(msg.get("content") or ""),
        "reasoning_len": len(msg.get("reasoning_content") or ""),
        "sample": (msg.get("content") or "")[:160],
    }

def one_comp(i: int) -> dict:
    prompt = (
        "<|message_system|><|content_text|>Thinking effort level: 0\n"
        + sys_msg
        + "<|end_message|><|message_user|><|content_text|>"
        + usr_msg
        + "<|end_message|><|message_model|><|content_text|>"
    )
    t0 = time.perf_counter()
    r = requests.post(
        f"{base}/completions",
        headers=headers,
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": 288,
            "temperature": 0.7,
            "top_p": 0.95,
            "stop": ["<|end_message|>"],
        },
        timeout=60,
    )
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return {"ok": False, "code": r.status_code, "err": r.text[:160], "dt": dt}
    d = r.json()
    u = d.get("usage", {})
    txt = d["choices"][0]["text"]
    return {"ok": True, "dt": dt, "p": u.get("prompt_tokens", 0), "c": u.get("completion_tokens", 0), "t": u.get("total_tokens", 0), "content_len": len(txt), "sample": txt[:200]}

for name, fn, n in [("comp_effort0_w16", one_comp, 16), ("chat_low_w16", one_chat, 16)]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(fn, range(n)))
    wall = time.perf_counter() - t0
    ok = [r for r in rows if r["ok"]]
    err = [r for r in rows if not r["ok"]]
    tot_p = sum(r["p"] for r in ok)
    tot_c = sum(r["c"] for r in ok)
    tot_t = sum(r["t"] for r in ok)
    nonempty = sum(1 for r in ok if r["content_len"] > 0)
    print(f"{name}: ok={len(ok)}/{n} err={len(err)} nonempty={nonempty} wall={wall:.2f}s p={tot_p} c={tot_c} tot={tot_t} gen_tps={tot_c/wall:.1f} tot_tps={tot_t/wall:.1f}")
    if ok:
        print("  sample:", repr(ok[0]["sample"]))
    if err:
        print("  err0:", err[0])
