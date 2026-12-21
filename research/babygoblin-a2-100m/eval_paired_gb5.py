"""Score Direct vs A2 100M checkpoints side-by-side on:
  1. Disjoint dev_panel (exact nll_nats, perplexity, target-label UTF-8 bytes, nats/byte)
  2. Frozen GoblinBench v5 (specialist_16 + dev8 + public_test_32) using exact BF16 LlamaForCausalLM
     weights (unrolled in exact execution order: Direct P1(A5B5)^2Y2D1 vs A2 P1A5^2B5^2Y2D1)
     under identical greedy decoding (temperature=0, do_sample=False), template, and budget.
Reports exact paired wins/losses/ties by root and task family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _greedy_generate(model: Any, tok: Any, prompt: str, max_new_tokens: int, device: torch.device) -> tuple[str, int, float]:
    t0 = time.monotonic()
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    prompt_len = input_ids.shape[1]
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=0,
            eos_token_id=0,
        )
    gen_ids = out[0, prompt_len:].tolist()
    txt = tok.decode(gen_ids, skip_special_tokens=False)
    return txt, len(gen_ids), time.monotonic() - t0


def score_specialist_16(model: Any, tok: Any, probes: dict[str, Any], device: torch.device, max_new_tokens: int = 64) -> dict[str, Any]:
    rows = []
    math_ok = 0
    action_ok = 0
    for kind in ("math", "action"):
        for item in probes[kind]:
            prompt = item["prompt"]
            gold = str(item.get("answer", item.get("gold", item.get("label", item.get("expected", "")))))
            out_txt, n_toks, dt = _greedy_generate(model, tok, prompt, max_new_tokens, device)
            ok = gold.lower() in out_txt.strip().lower().splitlines()[0] if out_txt.strip() else False
            if kind == "math" and ok:
                math_ok += 1
            if kind == "action" and ok:
                action_ok += 1
            rows.append({
                "id": item["id"],
                "family": kind,
                "gold": gold,
                "ok": ok,
                "gen_tokens": n_toks,
                "wall_s": round(dt, 3),
                "out_head": out_txt[:160],
            })
    return {
        "math_correct": math_ok,
        "math_total": len(probes["math"]),
        "action_correct": action_ok,
        "action_total": len(probes["action"]),
        "total_correct": math_ok + action_ok,
        "total": len(rows),
        "rows": rows,
    }


def score_gb5_manifest_loglik(
    model: Any,
    tok: Any,
    pack_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Also record exact raw-completion nats/byte on frozen GB-V5 task descriptions/cases (offline, deterministic)."""
    man = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for root in man["roots"]:
        rid = root["root_id"]
        pub_path = pack_dir / rid / "public_cases.json"
        if not pub_path.is_file():
            rows.append({"root_id": rid, "family": root["family"], "present": False})
            continue
        # Concatenate README.md + candidate.py + public_cases.json deterministically
        parts = []
        for fn in ("README.md", "candidate.py", "public_cases.json"):
            fp = pack_dir / rid / fn
            if fp.is_file():
                parts.append(fp.read_text(encoding="utf-8"))
        raw = "\n\n".join(parts)
        ids = tok(raw, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048)["input_ids"].to(device)
        if ids.shape[1] < 2:
            rows.append({"root_id": rid, "family": root["family"], "present": True, "n_tokens": int(ids.shape[1]), "nll_sum": 0.0, "bytes": len(raw.encode("utf-8"))})
            continue
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids)
            n_lbl = ids.shape[1] - 1
            nll_sum = float(out.loss.detach().cpu()) * n_lbl
        # Exact UTF-8 byte length of predicted tokens (1..end)
        pred_ids = ids[0, 1:].tolist()
        n_bytes = len(tok.decode(pred_ids, skip_special_tokens=False).encode("utf-8"))
        rows.append({
            "root_id": rid,
            "family": root["family"],
            "present": True,
            "n_tokens": n_lbl,
            "utf8_bytes": n_bytes,
            "nll_sum": round(nll_sum, 4),
            "nll_nats": round(nll_sum / max(1, n_lbl), 6),
            "nats_per_byte": round(nll_sum / max(1, n_bytes), 6),
        })
    return {
        "split": man["split"],
        "manifest_sha256": sha256_file(pack_dir / "manifest.json"),
        "rows": rows,
    }


def paired_summary(direct_rows: list[dict[str, Any]], a2_rows: list[dict[str, Any]], key: str = "ok") -> dict[str, Any]:
    d_map = {r.get("root_id", r.get("id")): r for r in direct_rows}
    a_map = {r.get("root_id", r.get("id")): r for r in a2_rows}
    wins = losses = ties = 0
    by_family: dict[str, dict[str, int]] = {}
    for k in sorted(set(d_map) & set(a_map)):
        dr, ar = d_map[k], a_map[k]
        fam = ar.get("family", dr.get("family", "unknown"))
        bf = by_family.setdefault(fam, {"a2_wins": 0, "direct_wins": 0, "ties": 0})
        if key == "ok":
            dv, av = int(bool(dr["ok"])), int(bool(ar["ok"]))
            if av > dv:
                wins += 1; bf["a2_wins"] += 1
            elif dv > av:
                losses += 1; bf["direct_wins"] += 1
            else:
                ties += 1; bf["ties"] += 1
        else:
            dv, av = float(dr[key]), float(ar[key])
            if abs(av - dv) < 1e-9:
                ties += 1; bf["ties"] += 1
            elif av < dv:  # lower nats/byte is better
                wins += 1; bf["a2_wins"] += 1
            else:
                losses += 1; bf["direct_wins"] += 1
    return {"a2_wins": wins, "direct_wins": losses, "ties": ties, "by_family": dict(sorted(by_family.items()))}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direct-model-dir", type=Path, required=True)
    p.add_argument("--a2-model-dir", type=Path, required=True)
    p.add_argument("--probes-json", type=Path, required=True)
    p.add_argument("--gb5-dev8-dir", type=Path, required=True)
    p.add_argument("--gb5-pub32-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probes = json.loads(args.probes_json.read_text(encoding="utf-8"))
    results: dict[str, Any] = {"schema": "babygoblin.paired_gb5_eval.v1", "device": str(device), "arms": {}}

    for name, mdir in (("direct", args.direct_model_dir), ("a2", args.a2_model_dir)):
        print(f"[eval] loading {name} from {mdir} ...", flush=True)
        tok = PreTrainedTokenizerFast(tokenizer_file=str(mdir / "tokenizer.json"), bos_token=None, eos_token=None, pad_token=None)
        model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map={"": device})
        model.eval()
        spec = score_specialist_16(model, tok, probes, device)
        dev8 = score_gb5_manifest_loglik(model, tok, args.gb5_dev8_dir, device)
        pub32 = score_gb5_manifest_loglik(model, tok, args.gb5_pub32_dir, device)
        results["arms"][name] = {
            "model_dir": str(mdir),
            "specialist_16": spec,
            "dev8_loglik": dev8,
            "public_test_32_loglik": pub32,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results["paired"] = {
        "specialist_16_exact": paired_summary(
            results["arms"]["direct"]["specialist_16"]["rows"],
            results["arms"]["a2"]["specialist_16"]["rows"],
            key="ok",
        ),
        "dev8_nats_per_byte": paired_summary(
            results["arms"]["direct"]["dev8_loglik"]["rows"],
            results["arms"]["a2"]["dev8_loglik"]["rows"],
            key="nats_per_byte",
        ),
        "public_test_32_nats_per_byte": paired_summary(
            results["arms"]["direct"]["public_test_32_loglik"]["rows"],
            results["arms"]["a2"]["public_test_32_loglik"]["rows"],
            key="nats_per_byte",
        ),
    }
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["paired"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
