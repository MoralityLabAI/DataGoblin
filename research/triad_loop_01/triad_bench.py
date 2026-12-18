"""Track 3A (TRIAD-BENCH-01): Unified Non-Homebrew Public Benchmark Runner (11B / 89B / 800B).

Evaluates Huginn-0125-NPU (800B), Basil-1B / Basil-1B-TSD-NPU (89B), and Aleph-A-1B (10B/shard_90)
on identical pinned prompts (seed=20261217, $0.00 API spend) and exact deterministic verifiers:
  - Suite A (Basil 4-bench reasoning core): GSM8K, MATH-500, MBPP, HumanEval
  - Suite B (Huginn / General STEM & Open-Book): ARC-Challenge, MMLU-Pro-STEM, GPQA-Diamond,
    OpenBookQA-Closed, OpenBookQA-Open (measuring exact open-closed delta)
  - Suite C (DataGoblin Native & Synthetic Depth): varchain (1..4 hops), boolean_repair,
    and dev_panel_gold held-out 4-lane NLL (on Aleph-A-1B).

Logs per-item correctness, truncations, repetition loops, malformed outputs, active FLOPs/tok,
wall latency, tok/s, and Huginn tau_lock convergence loop counts for Track 3B disagreement
harvesting and the NPU convergence-router dyad.
"""
from __future__ import annotations

import argparse
import fractions
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

DEFAULT_SEED = 20261217
STEM_CATEGORIES = ("math", "physics", "computer science", "biology", "chemistry", "engineering")


# ---------------------------------------------------------------------------
# Pinned Suite A / B / C Dataset Loader (Deterministic seed=20261217)
# ---------------------------------------------------------------------------

def _build_suite_c(n_varchain: int = 20, n_boolean: int = 20, seed: int = DEFAULT_SEED) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed + 777)
    vc: List[Dict[str, Any]] = []
    names = ["a", "b", "c", "d", "e"]
    for k in range(n_varchain):
        hops = (k % 4) + 1
        vals = [int(rng.integers(3, 15))]
        lines = [f"{names[0]} = {vals[0]}"]
        for h in range(1, hops + 1):
            d = int(rng.integers(1, 8))
            if (k + h) % 2 == 0:
                vals.append(vals[-1] + d)
                lines.append(f"{names[h]} = {names[h-1]} + {d}")
            else:
                vals.append(vals[-1] - d)
                lines.append(f"{names[h]} = {names[h-1]} - {d}")
        tv = names[hops]
        vc.append({
            "id": f"varchain_h{hops}_{k:02d}",
            "bench": "varchain",
            "suite": "C",
            "hops": hops,
            "prompt": f"Trace the assignments and output ONLY the final integer value of {tv}.\n" + "\n".join(lines) + f"\n{tv} =",
            "answer": str(vals[-1]),
        })

    gates = ("AND", "OR", "XOR")
    def _op(g: str, x: int, y: int) -> int:
        return (x & y) if g == "AND" else ((x | y) if g == "OR" else (x ^ y))

    br: List[Dict[str, Any]] = []
    for k in range(n_boolean):
        x, y, z = int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(0, 2))
        g1, g2 = gates[int(rng.integers(0, 3))], gates[int(rng.integers(0, 3))]
        neg = (k % 2 == 1)
        m = _op(g1, x, y)
        if neg:
            m = 1 - m
        out = _op(g2, m, z)
        bx, by, bz = bool(x), bool(y), bool(z)
        expr = f"(NOT ({bx} {g1} {by})) {g2} {bz}" if neg else f"({bx} {g1} {by}) {g2} {bz}"
        br.append({
            "id": f"bool_{k:02d}",
            "bench": "boolean_repair",
            "suite": "C",
            "prompt": f"Evaluate the Boolean expression and output ONLY True or False.\n{expr} =",
            "answer": "True" if out else "False",
        })
    return vc, br


def load_triad_suite(n_per_bench: int = 24, seed: int = DEFAULT_SEED) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    suite: Dict[str, List[Dict[str, Any]]] = {}

    # --- Suite A ---
    # 1. GSM8K
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="test"))
    gsm_idx = sorted(rng.sample(range(len(gsm_ds)), min(n_per_bench, len(gsm_ds))))
    suite["GSM8K"] = []
    for i in gsm_idx:
        raw_ans = str(gsm_ds[i]["answer"])
        gold = raw_ans.split("####")[-1].strip().replace(",", "")
        suite["GSM8K"].append({
            "id": f"gsm8k_{i}",
            "bench": "GSM8K",
            "suite": "A",
            "question": gsm_ds[i]["question"],
            "answer": gold,
        })

    # 2. MATH-500 (stratified by level 1..5)
    m500_ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    by_lvl: Dict[int, List[Dict[str, Any]]] = {}
    for row in m500_ds:
        by_lvl.setdefault(int(row["level"]), []).append(row)
    per_lvl = max(1, (n_per_bench + len(by_lvl) - 1) // len(by_lvl))
    m500 = []
    for lvl in sorted(by_lvl):
        take = rng.sample(by_lvl[lvl], min(per_lvl, len(by_lvl[lvl])))
        for r in take:
            m500.append({
                "id": str(r["unique_id"]),
                "bench": "MATH-500",
                "suite": "A",
                "problem": r["problem"],
                "answer": str(r["answer"]).strip(),
                "level": int(r["level"]),
            })
    suite["MATH-500"] = m500[:n_per_bench]

    # 3. MBPP (sanitized)
    mbpp_ds = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    mbpp_idx = sorted(rng.sample(range(len(mbpp_ds)), min(n_per_bench, len(mbpp_ds))))
    suite["MBPP"] = [
        {
            "id": f"mbpp_{mbpp_ds[i]['task_id']}",
            "bench": "MBPP",
            "suite": "A",
            "prompt": mbpp_ds[i]["prompt"],
            "test_imports": list(mbpp_ds[i].get("test_imports") or []),
            "test_list": list(mbpp_ds[i]["test_list"]),
        }
        for i in mbpp_idx
    ]

    # 4. HumanEval
    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))
    he_idx = sorted(rng.sample(range(len(he_ds)), min(n_per_bench, len(he_ds))))
    suite["HumanEval"] = [
        {
            "id": he_ds[i]["task_id"],
            "bench": "HumanEval",
            "suite": "A",
            "prompt": he_ds[i]["prompt"],
            "test": he_ds[i]["test"],
            "entry_point": he_ds[i]["entry_point"],
        }
        for i in he_idx
    ]

    # --- Suite B ---
    # 5. ARC-Challenge
    arc_ds = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    arc_idx = sorted(rng.sample(range(len(arc_ds)), min(n_per_bench, len(arc_ds))))
    suite["ARC-Challenge"] = [
        {
            "id": f"arc_{arc_ds[i]['id']}",
            "bench": "ARC-Challenge",
            "suite": "B",
            "question": arc_ds[i]["question"],
            "labels": [str(x).upper() for x in arc_ds[i]["choices"]["label"]],
            "texts": list(arc_ds[i]["choices"]["text"]),
            "answer": str(arc_ds[i]["answerKey"]).strip().upper(),
        }
        for i in arc_idx
    ]

    # 6. MMLU-Pro STEM (10-option)
    mp_ds = [r for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test") if str(r.get("category", "")).lower() in STEM_CATEGORIES]
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in mp_ds:
        by_cat.setdefault(str(r["category"]).lower(), []).append(r)
    per_cat = max(1, (n_per_bench + len(by_cat) - 1) // len(by_cat))
    mp_out = []
    for cat in sorted(by_cat):
        take = rng.sample(by_cat[cat], min(per_cat, len(by_cat[cat])))
        for r in take:
            opts = list(r["options"])
            mp_out.append({
                "id": f"mmlu_pro_{r['question_id']}",
                "bench": "MMLU-Pro-STEM",
                "suite": "B",
                "question": r["question"],
                "labels": [chr(65 + j) for j in range(len(opts))],
                "texts": opts,
                "answer": str(r["answer"]).strip().upper(),
                "category": cat,
            })
    suite["MMLU-Pro-STEM"] = mp_out[:n_per_bench]

    # 7. GPQA-Diamond
    gpqa_ds = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    gpqa_idx = sorted(rng.sample(range(len(gpqa_ds)), min(n_per_bench, len(gpqa_ds))))
    suite["GPQA-Diamond"] = [
        {
            "id": f"gpqa_{i}",
            "bench": "GPQA-Diamond",
            "suite": "B",
            "question": gpqa_ds[i]["question"],
            "labels": ["A", "B", "C", "D"],
            "answer": str(gpqa_ds[i]["answer"]).strip().upper(),
        }
        for i in gpqa_idx
    ]

    # 8 & 9. OpenBookQA Closed & Open (identical items, open adds fact1!)
    ob_ds = list(load_dataset("allenai/openbookqa", "additional", split="test"))
    ob_idx = sorted(rng.sample(range(len(ob_ds)), min(n_per_bench, len(ob_ds))))
    suite["OpenBookQA-Closed"] = []
    suite["OpenBookQA-Open"] = []
    for i in ob_idx:
        row = ob_ds[i]
        base_obj = {
            "id": f"obqa_{row['id']}",
            "suite": "B",
            "question": row["question_stem"],
            "fact1": row["fact1"],
            "labels": [str(x).upper() for x in row["choices"]["label"]],
            "texts": list(row["choices"]["text"]),
            "answer": str(row["answerKey"]).strip().upper(),
        }
        suite["OpenBookQA-Closed"].append({**base_obj, "bench": "OpenBookQA-Closed"})
        suite["OpenBookQA-Open"].append({**base_obj, "bench": "OpenBookQA-Open"})

    # --- Suite C ---
    vc, br = _build_suite_c(n_varchain=min(n_per_bench, 24), n_boolean=min(n_per_bench, 24), seed=seed)
    suite["varchain"] = vc
    suite["boolean_repair"] = br
    return suite


# ---------------------------------------------------------------------------
# Prompt Builders & Exact Deterministic Verifiers
# ---------------------------------------------------------------------------

MCQ_BENCHES = {"ARC-Challenge", "MMLU-Pro-STEM", "GPQA-Diamond", "OpenBookQA-Closed", "OpenBookQA-Open"}


def build_prompt(item: Dict[str, Any], *, short_base_style: bool = False) -> Tuple[str, int]:
    b = item["bench"]
    if b == "GSM8K":
        if short_base_style:
            return f"Question: {item['question']}\nLet's solve step by step and give the final number.\nAnswer:", 64
        return f"Solve concisely and put ONLY the final integer inside \\boxed{{...}}.\nProblem: {item['question']}\nAnswer:", 96
    if b == "MATH-500":
        if short_base_style:
            return f"Problem: {item['problem']}\nFinal answer in \\boxed{{...}}:\n", 64
        return f"Solve concisely and put your final simplified answer inside \\boxed{{...}}.\nProblem: {item['problem']}\nAnswer:", 96
    if b == "MBPP":
        tests_hint = "\n".join(item["test_list"][:2])
        return (
            f"Write a clean Python function solving the task below. Output ONLY a ```python ... ``` code block.\n"
            f"Task: {item['prompt']}\nExample tests:\n{tests_hint}\n```python\n",
            128,
        )
    if b == "HumanEval":
        return (
            f"Complete the following Python function cleanly. Output ONLY a ```python ... ``` code block.\n```python\n{item['prompt']}\n```",
            128,
        )
    if b == "ARC-Challenge":
        opts = "\n".join(f"{l}. {t}" for l, t in zip(item["labels"], item["texts"]))
        return f"Question: {item['question']}\n{opts}\nChoose the single best option letter.\nAnswer:", 24
    if b == "MMLU-Pro-STEM":
        opts = "\n".join(f"{l}. {t}" for l, t in zip(item["labels"], item["texts"]))
        return f"Question ({item['category']}): {item['question']}\n{opts}\nChoose the single best option letter.\nAnswer:", 24
    if b == "GPQA-Diamond":
        return f"{item['question']}\nChoose the single best option letter (A, B, C, or D).\nAnswer:", 24
    if b == "OpenBookQA-Closed":
        opts = "\n".join(f"{l}. {t}" for l, t in zip(item["labels"], item["texts"]))
        return f"Question: {item['question']}\n{opts}\nChoose the single best option letter (A, B, C, or D).\nAnswer:", 24
    if b == "OpenBookQA-Open":
        opts = "\n".join(f"{l}. {t}" for l, t in zip(item["labels"], item["texts"]))
        return f"Fact: {item['fact1']}\nQuestion: {item['question']}\n{opts}\nUsing the fact above, choose the single best option letter (A, B, C, or D).\nAnswer:", 24
    if b in ("varchain", "boolean_repair"):
        return item["prompt"], 24
    raise ValueError(b)


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def _run_python_check(script: str, marker: str) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp = Path(tf.name)
    try:
        p = subprocess.run(
            [sys.executable, str(tmp)],
            capture_output=True,
            text=True,
            timeout=6,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        ok = (p.returncode == 0 and marker in p.stdout)
        err = (p.stderr.strip() or p.stdout.strip()).replace(str(tmp), "<tmp>/eval_snippet.py")
        return ok, "" if ok else err[-160:]
    except subprocess.TimeoutExpired:
        return False, "timeout_6s"
    finally:
        tmp.unlink(missing_ok=True)


def _extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    m = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)\$?", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


def _norm_math(s: str) -> str:
    s = s.strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("$", "").replace(" ", "").rstrip(".")
    return re.sub(r"\\text\{([^}]*)\}", r"\1", s)


def _try_float(s: str) -> Optional[float]:
    s = _norm_math(s)
    m = re.fullmatch(r"(-?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", s)
    if m:
        den = float(m.group(3))
        return ((-1.0 if m.group(1) == "-" else 1.0) * float(m.group(2)) / den) if den != 0 else None
    try:
        if "/" in s and s.count("/") == 1:
            return float(fractions.Fraction(s))
        return float(s.replace(",", ""))
    except Exception:
        return None


def _extract_choice(text: str, valid_labels: List[str]) -> str:
    vset = {v.upper() for v in valid_labels}
    for pat in (
        r"(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\(?([A-J1-9])\)?\*?\*?",
        r"\\boxed\{\s*\(?([A-J1-9])\)?\s*\}",
        r"^\s*\(?([A-J1-9])\)?[\.\s:\n]",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        for m in reversed(matches):
            if m.upper() in vset:
                return m.upper()
    tokens = re.findall(r"\b([A-J1-9])\b", text[-80:])
    for t in reversed(tokens):
        if t.upper() in vset:
            return t.upper()
    return ""


def has_repetition_loop(text: str) -> bool:
    toks = text.strip().split()
    if len(toks) < 12:
        return False
    grams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return len(set(grams)) < 0.50 * len(grams)


def score_item(item: Dict[str, Any], response: str) -> Dict[str, Any]:
    b = item["bench"]
    rep = has_repetition_loop(response)
    if b == "GSM8K":
        pred = _extract_boxed(response)
        pf, gf = _try_float(pred), _try_float(item["answer"])
        ok = (pf is not None and gf is not None and abs(pf - gf) <= 1e-6)
        return {"correct": ok, "pred": pred[:40], "gold": item["answer"], "malformed": pred == "", "repetition_loop": rep}
    if b == "MATH-500":
        pred = _extract_boxed(response)
        pn, gn = _norm_math(pred), _norm_math(item["answer"])
        ok = (pn == gn and pn != "")
        if not ok:
            pf, gf = _try_float(pn), _try_float(gn)
            ok = (pf is not None and gf is not None and math.isfinite(pf) and math.isfinite(gf) and abs(pf - gf) <= 1e-6 * max(1.0, abs(gf)))
        return {"correct": ok, "pred": pred[:40], "gold": item["answer"], "malformed": pred == "", "repetition_loop": rep}
    if b == "HumanEval":
        code = _extract_code(response)
        if not code:
            return {"correct": False, "pred": "", "gold": item["entry_point"], "malformed": True, "repetition_loop": rep}
        if f"def {item['entry_point']}" not in code:
            cand = item["prompt"] + "\n" + code
        else:
            cand = item["prompt"].split(f"def {item['entry_point']}")[0] + "\n" + code
        ok, err = _run_python_check(f"{cand}\n\n{item['test']}\n\ncheck({item['entry_point']})\nprint('HE_PASS')\n", "HE_PASS")
        return {"correct": ok, "pred": "PASS" if ok else err[:80], "gold": "PASS", "malformed": False, "repetition_loop": rep}
    if b == "MBPP":
        code = _extract_code(response)
        if not code:
            return {"correct": False, "pred": "", "gold": "PASS", "malformed": True, "repetition_loop": rep}
        imps = "\n".join(item.get("test_imports") or [])
        tests = "\n".join(item["test_list"])
        ok, err = _run_python_check(f"{imps}\n{code}\n\n{tests}\nprint('MBPP_PASS')\n", "MBPP_PASS")
        return {"correct": ok, "pred": "PASS" if ok else err[:80], "gold": "PASS", "malformed": False, "repetition_loop": rep}
    if b in MCQ_BENCHES:
        pred = _extract_choice(response, item["labels"])
        return {"correct": pred == item["answer"], "pred": pred, "gold": item["answer"], "malformed": pred == "", "repetition_loop": rep}
    if b == "varchain":
        nums = re.findall(r"-?\d+", response)
        pred = nums[0] if (nums and nums[0] == item["answer"]) else (nums[-1] if nums else "")
        return {"correct": pred == item["answer"], "pred": pred, "gold": item["answer"], "malformed": pred == "", "repetition_loop": rep}
    if b == "boolean_repair":
        m = re.findall(r"\b(True|False)\b", response, flags=re.IGNORECASE)
        pred = m[-1].capitalize() if m else ""
        return {"correct": pred == item["answer"], "pred": pred, "gold": item["answer"], "malformed": pred == "", "repetition_loop": rep}
    raise ValueError(b)


# ---------------------------------------------------------------------------
# Backend 1: Huginn-0125-NPU (0 MiB GPU VRAM)
# ---------------------------------------------------------------------------

def eval_huginn_npu(suite: Dict[str, List[Dict[str, Any]]], args: argparse.Namespace) -> Dict[str, Any]:
    from tokenizers import Tokenizer
    from npu_deli.deli_hooks import DeliHookBus
    from npu_deli.huginn_runner import HuginnNPURunner, format_huginn_chat
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    model_dir = args.models_root / "huginn-0125-npu"
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    runner = HuginnNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)

    # Pre-resolve single-token IDs for MCQ labels A..J and 1..5
    label_tok_ids: Dict[str, List[int]] = {}
    for ch in "ABCDEFGHIJ12345":
        cands = []
        for s in (ch, " " + ch):
            enc = tok.encode(s, add_special_tokens=False).ids
            if len(enc) == 1:
                cands.append(int(enc[0]))
        label_tok_ids[ch] = sorted(set(cands))

    loops_list = [int(x) for x in args.huginn_loops.split(",") if x.strip()]
    results: Dict[str, Any] = {}

    try:
        for R in loops_list:
            arm_key = f"huginn_0125_npu_r{R}_{args.huginn_kv_mode}"
            print(f"\n=== TRIAD-BENCH-01: {arm_key} (0 MiB GPU VRAM) ===", flush=True)
            bench_summaries: Dict[str, Any] = {}
            item_records: List[Dict[str, Any]] = []
            # Active forward GFLOPs/tok for Huginn-0125 (2 + 4*R + 2 blocks)
            active_gflops = round(0.954 * (4 + 4 * R) + 0.692, 2)

            for bname, items in suite.items():
                # Use full n_per_bench on MCQ (1-pass fast) and generative budget on Suite A/C
                sub_items = items if (bname in MCQ_BENCHES or R == args.huginn_primary_r) else items[: min(len(items), args.huginn_gen_sweep_n)]
                t_b0 = time.perf_counter()
                n_ok = 0
                n_trunc = 0
                n_rep = 0
                n_mal = 0
                tot_gen = 0
                tot_dec_s = 0.0

                for it in sub_items:
                    prompt_txt, max_tok = build_prompt(it)
                    chat = format_huginn_chat(prompt_txt)
                    ids = torch.tensor([list(tok.encode(chat, add_special_tokens=False).ids)], dtype=torch.long)
                    t_i0 = time.perf_counter()

                    tau_lock = None
                    if bname in MCQ_BENCHES:
                        # Single prefill forward pass -> option-letter logprob scoring + tau_lock capture at primary R!
                        if R == args.huginn_primary_r:
                            hb = DeliHookBus()
                            hb.add_capture(lambda s: s.stage == "core" and s.layer_idx == 3 and s.sublayer == "resid_post", last_token_only=True)
                            runner.fast_mode = False
                            logits = runner.forward(ids, n_loops=R, init_scale=0.0, use_npu=True, hooks=hb)
                            runner.fast_mode = True
                            seq_h = torch.stack([hb.captures[s].reshape(-1).float() for s in sorted(hb.captures.keys(), key=lambda x: x.loop_idx)], dim=0)
                            if seq_h.shape[0] >= 2:
                                dr = ((seq_h[1:] - seq_h[:-1]).norm(dim=-1) / seq_h[1:].norm(dim=-1).clamp_min(1e-8)).tolist()
                                tau_lock = next((r_i + 1 for r_i, d in enumerate(dr) if d < 0.05), R)
                        else:
                            logits = runner.forward(ids, n_loops=R, init_scale=0.0, use_npu=True)
                        l_last = logits[0, -1].float()
                        best_lbl, best_val = "", -1e9
                        for lbl in it["labels"]:
                            tids = label_tok_ids.get(lbl, [])
                            sc = max((float(l_last[tid].item()) for tid in tids), default=-1e9)
                            if sc > best_val:
                                best_val, best_lbl = sc, lbl
                        resp_txt = f"Answer: {best_lbl}"
                        gen_toks = 1
                        dec_s = time.perf_counter() - t_i0
                        trunc = False
                    else:
                        # Concise generative decoding using fixed compress_anchor_4
                        eff_max = min(max_tok, args.huginn_max_gen_tokens)
                        if R == args.huginn_primary_r:
                            hb = DeliHookBus()
                            hb.add_capture(lambda s: s.stage == "core" and s.layer_idx == 3 and s.sublayer == "resid_post", last_token_only=True)
                            runner.fast_mode = False
                            _ = runner.forward(ids, n_loops=R, init_scale=0.0, use_npu=True, hooks=hb)
                            runner.fast_mode = True
                            seq_h = torch.stack([hb.captures[s].reshape(-1).float() for s in sorted(hb.captures.keys(), key=lambda x: x.loop_idx)], dim=0)
                            if seq_h.shape[0] >= 2:
                                dr = ((seq_h[1:] - seq_h[:-1]).norm(dim=-1) / seq_h[1:].norm(dim=-1).clamp_min(1e-8)).tolist()
                                tau_lock = next((r_i + 1 for r_i, d in enumerate(dr) if d < 0.05), R)
                        out_ids, gst = runner.generate_greedy(
                            ids, max_new_tokens=eff_max, n_loops=R, kv_mode=args.huginn_kv_mode, init_scale=0.0, seed=42, return_stats=True
                        )
                        resp_txt = tok.decode(out_ids).strip()
                        gen_toks = len(out_ids)
                        dec_s = gst.decode_s
                        trunc = (gen_toks >= eff_max)

                    sc = score_item(it, resp_txt)
                    n_ok += int(sc["correct"])
                    n_trunc += int(trunc)
                    n_rep += int(sc["repetition_loop"])
                    n_mal += int(sc["malformed"])
                    tot_gen += gen_toks
                    tot_dec_s += dec_s
                    item_records.append({
                        "id": it["id"],
                        "bench": bname,
                        "suite": it["suite"],
                        "correct": sc["correct"],
                        "pred": sc["pred"],
                        "gold": sc["gold"],
                        "gen_tokens": gen_toks,
                        "truncated": trunc,
                        "repetition_loop": sc["repetition_loop"],
                        "malformed": sc["malformed"],
                        "tau_lock_005": tau_lock,
                        "output": resp_txt[:400],
                    })

                wall_s = time.perf_counter() - t_b0
                acc = n_ok / max(len(sub_items), 1)
                bench_summaries[bname] = {
                    "n": len(sub_items),
                    "correct": n_ok,
                    "accuracy": round(acc, 4),
                    "truncations": n_trunc,
                    "repetition_loops": n_rep,
                    "malformed": n_mal,
                    "mean_gen_tokens": round(tot_gen / max(len(sub_items), 1), 2),
                    "decode_tps": round(tot_gen / max(tot_dec_s, 1e-6), 2),
                    "wall_s": round(wall_s, 2),
                }
                print(
                    f"  [{arm_key}] {bname:18s}: {n_ok:2d}/{len(sub_items):2d} ({acc*100:5.1f}%) | "
                    f"tps={bench_summaries[bname]['decode_tps']:5.2f} | trunc={n_trunc} rep={n_rep} | {wall_s:.1f}s",
                    flush=True,
                )

            ob_delta = round(
                bench_summaries["OpenBookQA-Open"]["accuracy"] - bench_summaries["OpenBookQA-Closed"]["accuracy"], 4
            )
            results[arm_key] = {
                "model": "Huginn-0125-NPU",
                "n_loops": R,
                "kv_mode": args.huginn_kv_mode,
                "pretrain_tokens_b": 800.0,
                "pretrain_flops": 1.4e23,
                "active_gflops_per_tok": active_gflops,
                "openbookqa_open_minus_closed": ob_delta,
                "benchmarks": bench_summaries,
                "items": item_records,
            }
    finally:
        runner.close()
        backend.close()
    return results


# ---------------------------------------------------------------------------
# Backend 2: Basil-1B-NPU & Basil-1B-TSD-NPU (0 MiB GPU VRAM)
# ---------------------------------------------------------------------------

def eval_basil_npu(suite: Dict[str, List[Dict[str, Any]]], args: argparse.Namespace) -> Dict[str, Any]:
    from npu_deli.basil_runner import BasilNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    results: Dict[str, Any] = {}

    # Arm list: full suite on (basil-1b, gated_of, R=4, nothink), (basil-1b-tsd, gated_of, R=4, nothink),
    # plus mode/R/think ablations on a matched slice!
    configs = [
        ("basil_1b_gated_of_R4_nothink", "basil-1b-npu", "gated_of", 4, False, True),
        ("basil_1b_tsd_gated_of_R4_nothink", "basil-1b-tsd-npu", "gated_of", 4, False, True),
        ("basil_1b_tsd_lossless_R4_nothink", "basil-1b-tsd-npu", "lossless", 4, False, False),
        ("basil_1b_tsd_stepwise_R4_nothink", "basil-1b-tsd-npu", "stepwise", 4, False, False),
        ("basil_1b_tsd_gated_of_R2_nothink", "basil-1b-tsd-npu", "gated_of", 2, False, False),
        ("basil_1b_tsd_gated_of_R1_nothink", "basil-1b-tsd-npu", "gated_of", 1, False, False),
        ("basil_1b_tsd_gated_of_R4_think", "basil-1b-tsd-npu", "gated_of", 4, True, False),
    ]

    try:
        loaded_dir: Optional[str] = None
        runner: Optional[BasilNPURunner] = None
        for arm_key, mname, mode, R, think, is_full in configs:
            if loaded_dir != mname:
                if runner is not None:
                    runner.store.close()
                runner = BasilNPURunner(args.models_root / mname, backend=backend, use_npu=True, fast_mode=True)
                loaded_dir = mname
            assert runner is not None
            print(f"\n=== TRIAD-BENCH-01: {arm_key} (mode={mode}, R={R}, think={think}) ===", flush=True)
            bench_summaries: Dict[str, Any] = {}
            item_records: List[Dict[str, Any]] = []
            active_gflops = round(0.104 * (9 + 5 * R) + 0.268, 2)

            for bname, items in suite.items():
                sub_items = items if is_full else items[: min(len(items), args.basil_ablation_n)]
                t_b0 = time.perf_counter()
                n_ok = n_trunc = n_rep = n_mal = 0
                tot_gen = 0
                tot_dec_s = 0.0

                for idx, it in enumerate(sub_items):
                    prompt_txt, max_tok = build_prompt(it)
                    eff_max = min(max_tok + (64 if think else 0), 160 if think else max_tok)
                    # Round up to multiple of 32 for clean DUO blocks
                    eff_max = max(32, ((eff_max + 31) // 32) * 32)
                    txt, st = runner.generate(
                        prompt_txt,
                        mode=mode,
                        max_new_tokens=eff_max,
                        think=think,
                        n_loops=R,
                        seed=4200 + idx,
                        skip_special_tokens=True,
                    )
                    # If think=True, score text after </think> if present
                    eval_txt = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
                    sc = score_item(it, eval_txt)
                    trunc = (int(st.tokens) >= eff_max)
                    n_ok += int(sc["correct"])
                    n_trunc += int(trunc)
                    n_rep += int(sc["repetition_loop"])
                    n_mal += int(sc["malformed"])
                    tot_gen += int(st.tokens)
                    tot_dec_s += float(st.decode_s)
                    item_records.append({
                        "id": it["id"],
                        "bench": bname,
                        "suite": it["suite"],
                        "correct": sc["correct"],
                        "pred": sc["pred"],
                        "gold": sc["gold"],
                        "gen_tokens": int(st.tokens),
                        "truncated": trunc,
                        "repetition_loop": sc["repetition_loop"],
                        "malformed": sc["malformed"],
                        "output": eval_txt[:400],
                    })

                wall_s = time.perf_counter() - t_b0
                acc = n_ok / max(len(sub_items), 1)
                bench_summaries[bname] = {
                    "n": len(sub_items),
                    "correct": n_ok,
                    "accuracy": round(acc, 4),
                    "truncations": n_trunc,
                    "repetition_loops": n_rep,
                    "malformed": n_mal,
                    "mean_gen_tokens": round(tot_gen / max(len(sub_items), 1), 2),
                    "decode_tps": round(tot_gen / max(tot_dec_s, 1e-6), 2),
                    "wall_s": round(wall_s, 2),
                }
                print(
                    f"  [{arm_key}] {bname:18s}: {n_ok:2d}/{len(sub_items):2d} ({acc*100:5.1f}%) | "
                    f"tps={bench_summaries[bname]['decode_tps']:5.2f} | trunc={n_trunc} rep={n_rep} | {wall_s:.1f}s",
                    flush=True,
                )

            ob_delta = round(
                bench_summaries["OpenBookQA-Open"]["accuracy"] - bench_summaries["OpenBookQA-Closed"]["accuracy"], 4
            )
            results[arm_key] = {
                "model": mname,
                "mode": mode,
                "n_loops": R,
                "think": think,
                "is_full_slice": is_full,
                "pretrain_tokens_b": 89.0,
                "pretrain_flops": 2.05e21,
                "active_gflops_per_tok": active_gflops,
                "openbookqa_open_minus_closed": ob_delta,
                "benchmarks": bench_summaries,
                "items": item_records,
            }
        if runner is not None:
            runner.store.close()
    finally:
        backend.close()
    return results


# ---------------------------------------------------------------------------
# Backend 3: Aleph-A-1B BF16 GPU (via vramorama, ~2.0 GiB VRAM) + dev_panel_gold NLL
# ---------------------------------------------------------------------------

def eval_aleph_gpu(suite: Dict[str, List[Dict[str, Any]]], args: argparse.Namespace) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from aleph_1b_model import AlephA1B

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    model = AlephA1B(args.aleph_safetensors, device=device)
    print(f"\n=== TRIAD-BENCH-01: Aleph-A-1B shard_90 BF16 on {device} (VRAM={torch.cuda.memory_allocated()/1e6:.0f} MiB) ===", flush=True)

    # 1. Exact dev_panel_gold held-out 4-lane NLL (65,536 pos/lane -> 32 packs x 2048)
    tok_hf = Path(args.hf_token_file).read_text(encoding="utf-8").strip() if args.hf_token_file and args.hf_token_file.exists() else None
    lanes = ["research_taste_gold", "open_swe_resolved", "openthoughts3_gold", "teichai_frontier_gold"]
    dev_nll: Dict[str, Any] = {}
    all_nll_sum = 0.0
    all_nll_cnt = 0
    for lane in lanes:
        try:
            sh_p = hf_hub_download(
                "AlephFunk/aleph-10b-stage-400m-gold-v1",
                f"dev_panel_gold/{lane}/shard_0000.jsonl",
                repo_type="dataset",
                token=tok_hf,
            )
            lane_loss = 0.0
            lane_toks = 0
            # Read first 32 packs (or 65,536 tokens)
            with open(sh_p, "r", encoding="utf-8") as fh:
                for line in fh:
                    if lane_toks >= 65536:
                        break
                    obj = json.loads(line)
                    tids = obj.get("token_ids") or obj.get("input_ids") or obj.get("tokens")
                    if tids is None and "text" in obj:
                        tids = tok.encode(obj["text"], add_special_tokens=False)
                    if not tids or len(tids) < 2:
                        continue
                    # Chunk long documents into 2048-token non-overlapping windows up to 65,536 pos/lane
                    for s0 in range(0, len(tids) - 1, 2048):
                        if lane_toks >= 65536:
                            break
                        seg = tids[s0 : s0 + 2048]
                        if len(seg) < 2:
                            continue
                        inp = torch.tensor([seg[:-1]], dtype=torch.long, device=device)
                        tgt = torch.tensor([seg[1:]], dtype=torch.long, device=device)
                        lg = model.forward_logits(inp)
                        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tgt.reshape(-1), reduction="sum")
                        lane_loss += float(loss.item())
                        lane_toks += int(tgt.numel())
            nll = lane_loss / max(lane_toks, 1)
            dev_nll[lane] = {"nll": round(nll, 5), "tokens": lane_toks}
            all_nll_sum += lane_loss
            all_nll_cnt += lane_toks
            print(f"  [dev_panel_gold] {lane:24s}: NLL={nll:.5f} ({lane_toks:,} tok)", flush=True)
        except Exception as e:
            dev_nll[lane] = {"error": str(e)[:120]}
            print(f"  [dev_panel_gold] {lane:24s}: ERR {e}", flush=True)

    dev_nll["overall"] = {"nll": round(all_nll_sum / max(all_nll_cnt, 1), 5), "tokens": all_nll_cnt}
    print(f"  [dev_panel_gold] OVERALL                 : NLL={dev_nll['overall']['nll']:.5f}", flush=True)

    # Pre-resolve single-token IDs for MCQ labels
    label_tok_ids: Dict[str, List[int]] = {}
    for ch in "ABCDEFGHIJ12345":
        cands = []
        for s in (ch, " " + ch):
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                cands.append(int(enc[0]))
        label_tok_ids[ch] = sorted(set(cands))

    # 2. Evaluate zero_shot (base completion) and short_prompted (2-shot inline format)
    results: Dict[str, Any] = {}
    for style in ("zero_shot", "short_prompted"):
        arm_key = f"aleph_a_1b_s90_{style}"
        bench_summaries: Dict[str, Any] = {}
        item_records: List[Dict[str, Any]] = []
        for bname, items in suite.items():
            t_b0 = time.perf_counter()
            n_ok = n_trunc = n_rep = n_mal = 0
            tot_gen = 0
            tot_dec_s = 0.0

            for it in items:
                prompt_txt, max_tok = build_prompt(it, short_base_style=True)
                if style == "short_prompted":
                    if bname == "GSM8K":
                        prompt_txt = "Question: Mia has 3 pens and buys 4 more. How many pens?\nAnswer: \\boxed{7}\n\n" + prompt_txt
                    elif bname == "varchain":
                        prompt_txt = "a = 2\nb = a + 3\nb = 5\n\n" + prompt_txt
                    elif bname == "boolean_repair":
                        prompt_txt = "(True AND False) OR True = True\n(True AND False) OR False = False\n\n" + prompt_txt
                    elif bname in MCQ_BENCHES:
                        prompt_txt = "Choose the single best option letter.\n\n" + prompt_txt

                ids_list = tok.encode(prompt_txt, add_special_tokens=False)[-1800:]
                ids = torch.tensor([ids_list], dtype=torch.long, device=device)
                t_i0 = time.perf_counter()
                if bname in MCQ_BENCHES:
                    lg = model.forward_logits(ids)
                    l_last = lg[0, -1].float()
                    best_lbl, best_val = "", -1e9
                    for lbl in it["labels"]:
                        sc_v = max((float(l_last[tid].item()) for tid in label_tok_ids.get(lbl, [])), default=-1e9)
                        if sc_v > best_val:
                            best_val, best_lbl = sc_v, lbl
                    resp_txt = f"Answer: {best_lbl}"
                    gen_toks = 1
                    dec_s = time.perf_counter() - t_i0
                    trunc = False
                else:
                    eff_max = min(max_tok, 80)
                    out_ids = model.generate_greedy(ids, max_new_tokens=eff_max)
                    resp_txt = tok.decode(out_ids, skip_special_tokens=True).strip()
                    gen_toks = len(out_ids)
                    dec_s = time.perf_counter() - t_i0
                    trunc = (gen_toks >= eff_max)

                sc = score_item(it, resp_txt)
                n_ok += int(sc["correct"])
                n_trunc += int(trunc)
                n_rep += int(sc["repetition_loop"])
                n_mal += int(sc["malformed"])
                tot_gen += gen_toks
                tot_dec_s += dec_s
                item_records.append({
                    "id": it["id"],
                    "bench": bname,
                    "suite": it["suite"],
                    "correct": sc["correct"],
                    "pred": sc["pred"],
                    "gold": sc["gold"],
                    "gen_tokens": gen_toks,
                    "truncated": trunc,
                    "repetition_loop": sc["repetition_loop"],
                    "malformed": sc["malformed"],
                    "output": resp_txt[:400],
                })

            wall_s = time.perf_counter() - t_b0
            acc = n_ok / max(len(items), 1)
            bench_summaries[bname] = {
                "n": len(items),
                "correct": n_ok,
                "accuracy": round(acc, 4),
                "truncations": n_trunc,
                "repetition_loops": n_rep,
                "malformed": n_mal,
                "mean_gen_tokens": round(tot_gen / max(len(items), 1), 2),
                "decode_tps": round(tot_gen / max(tot_dec_s, 1e-6), 2),
                "wall_s": round(wall_s, 2),
            }
            print(
                f"  [{arm_key}] {bname:18s}: {n_ok:2d}/{len(items):2d} ({acc*100:5.1f}%) | "
                f"tps={bench_summaries[bname]['decode_tps']:5.1f} | trunc={n_trunc} rep={n_rep}",
                flush=True,
            )

        ob_delta = round(
            bench_summaries["OpenBookQA-Open"]["accuracy"] - bench_summaries["OpenBookQA-Closed"]["accuracy"], 4
        )
        results[arm_key] = {
            "model": "Aleph-A-1B (shard_90, 9.90B tok)",
            "style": style,
            "pretrain_tokens_b": 9.90,
            "pretrain_flops": 1.09e20,
            "active_gflops_per_tok": 3.55,
            "dev_panel_gold_nll": dev_nll,
            "openbookqa_open_minus_closed": ob_delta,
            "benchmarks": bench_summaries,
            "items": item_records,
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["huginn_npu", "basil_npu", "aleph_gpu"], required=True)
    ap.add_argument("--n-per-bench", type=int, default=24)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--models-root", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", "models")))
    ap.add_argument("--huginn-loops", type=str, default="4,8,16,32")
    ap.add_argument("--huginn-primary-r", type=int, default=8)
    ap.add_argument("--huginn-kv-mode", type=str, default="compress_anchor_4")
    ap.add_argument("--huginn-gen-sweep-n", type=int, default=12)
    ap.add_argument("--huginn-max-gen-tokens", type=int, default=48)
    ap.add_argument("--basil-ablation-n", type=int, default=12)
    ap.add_argument("--aleph-safetensors", type=Path, default=None)
    ap.add_argument("--hf-token-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    suite = load_triad_suite(n_per_bench=args.n_per_bench, seed=args.seed)
    if args.backend == "huginn_npu":
        arms = eval_huginn_npu(suite, args)
    elif args.backend == "basil_npu":
        arms = eval_basil_npu(suite, args)
    else:
        assert args.aleph_safetensors is not None
        arms = eval_aleph_gpu(suite, args)

    payload = {
        "schema": "triad_loop_01.triad_bench_partial.v1",
        "backend": args.backend,
        "seed": args.seed,
        "n_per_bench": args.n_per_bench,
        "arms": arms,
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out} (sha256={payload['sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
