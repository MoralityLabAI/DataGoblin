"""Qualify Inkling 2 Mini (GGUF via llama-server) teacher headroom at 1, 2, 4, 8 attempts."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
from bank import LABELS, build_banks
from config import ProtocolConfig


def _req(port: int, path: str, body: dict | None = None, timeout: int = 120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _score(port: int, prompt: str) -> tuple[np.ndarray, int]:
    out = _req(port, "completion", {
        "prompt": prompt, "n_predict": 1, "temperature": 0.0, "n_probs": 64, "cache_prompt": True, "seed": 1234
    })
    top = out["completion_probabilities"][0].get("top_logprobs") or []
    scores = {}
    for t in top:
        tok = t["token"].strip()
        if tok in LABELS:
            scores[tok] = max(scores.get(tok, -1e9), t.get("logprob", math.log(max(t.get("prob", 1e-12), 1e-12))))
    raw = np.array([scores.get(lab, -30.0) for lab in LABELS])
    p = np.exp(raw - raw.max())
    return p / p.sum(), out.get("tokens_evaluated", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cal-roots", type=int, default=16)
    ap.add_argument("--port", type=int, default=18089)
    a = ap.parse_args()

    banks = build_banks(ProtocolConfig(train_roots=16, cal_roots=a.cal_roots, eval_roots=16), a.work / "banks")
    items = banks["calibration"]

    env = dict(os.environ, LD_LIBRARY_PATH=f"{a.server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}",
               CUDA_VISIBLE_DEVICES="")
    cmd = [str(a.server), "-m", str(a.gguf), "--host", "127.0.0.1", "--port", str(a.port),
           "-c", "512", "-t", "4", "-ngl", "0", "--parallel", "1", "--seed", "1234", "--no-warmup"]
    a.work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with (a.work / "inkling.log").open("w") as log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                                    env=env) as proc:
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited early")
                try:
                    if _req(a.port, "health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("llama-server health timeout")

            per_item = []
            tot_tok = 0
            for item in items:
                p, nt = _score(a.port, item.prompt)
                tot_tok += nt
                cur = int(np.argmax(p))
                ok = [item.verify_choice(cur)]
                for att in range(1, 8):
                    ref_p = (f"{item.prompt.rsplit('Answer:', 1)[0]}"
                             f"Previous attempt {att}: {LABELS[cur]}.\nVerify and give final letter.\nAnswer:")
                    p2, nt2 = _score(a.port, ref_p)
                    tot_tok += nt2
                    cur = int(np.argmax(p2))
                    ok.append(item.verify_choice(cur))
                per_item.append(ok)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    out = {"evidence_class": "inkling_2_mini_q3_k_xl_teacher_headroom", "cal_roots": len(items),
           "attempts": {}, "verifier_assisted": {}, "repair_rates": {}, "break_rates": {},
           "tokens_evaluated": tot_tok, "wall_seconds": time.monotonic() - t0}
    for k in (1, 2, 4, 8):
        out["attempts"][str(k)] = float(np.mean([ok[k - 1] for ok in per_item]))
        out["verifier_assisted"][str(k)] = float(np.mean([any(ok[:k]) for ok in per_item]))
        if k > 1:
            rep = [ok[k - 1] for ok in per_item if not ok[0]]
            brk = [not ok[k - 1] for ok in per_item if ok[0]]
            out["repair_rates"][f"1_to_{k}"] = float(np.mean(rep)) if rep else 0.0
            out["break_rates"][f"1_to_{k}"] = float(np.mean(brk)) if brk else 0.0
    out["gain_1_to_4_pp"] = 100.0 * (out["attempts"]["4"] - out["attempts"]["1"])
    a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
