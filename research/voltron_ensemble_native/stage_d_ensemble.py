"""Stage D: GOBLIN-ENSEMBLE-01 native run across Arms A..J with frozen dev/eval split and router training."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_SIBLING_LT = str(Path(__file__).resolve().parents[3] / "LoopedTransformers" / "experiments" / "voltron_engram_native")
_LT_DIR = _SIBLING_LT if Path(_SIBLING_LT).exists() else r"\\wsl.localhost\Ubuntu-24.04\home\tester\voltron-native-01\repos\LoopedTransformers\experiments\voltron_engram_native"
if not Path(_LT_DIR).exists():
    _LT_DIR = "/home/tester/voltron-native-01/repos/LoopedTransformers/experiments/voltron_engram_native"
if _LT_DIR not in sys.path:
    sys.path.insert(0, _LT_DIR)

from stage_a_profile import fast_ngram_init, gpu_mem_info_mb, load_config_model, patch_lfm3_cache_kwarg  # noqa: E402
from stage_b_roster import VERIFIERS, build_roster, extract_final_text  # noqa: E402
from goblin_adapter import load_native_aleph  # noqa: E402


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def format_goblin_prompt(item: dict) -> str:
    """Native completion framing for base pretrained DataGoblin (no ChatML)."""
    dom = item["domain"]
    p = item["prompt"].strip()
    if dom == "python_code":
        return f"# Task:\n# {p.splitlines()[0]}\n# Solve concisely in Python.\n\n```python\ndef "
    if dom == "lean_proof":
        hdr = item["spec"].get("theorem_header", "")
        return f"-- Lean 4 proof\n{hdr} := by\n  "
    return f"Problem:\n{p}\n\nSolution:\n"


def format_voltron_prompt(tokenizer, prompt_text: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"


def measure_tokenizer_comparison(goblin_tok, voltron_tok, items: list[dict]) -> dict:
    ratios = []
    sample_prompts = [x["prompt"] for x in items[:20]]
    g_lens = [len(goblin_tok(p, add_special_tokens=False)["input_ids"]) for p in sample_prompts]
    v_lens = [len(voltron_tok(p, add_special_tokens=False)["input_ids"]) for p in sample_prompts]
    for gl, vl in zip(g_lens, v_lens):
        if vl > 0:
            ratios.append(gl / vl)
    return {
        "goblin_vocab_size": len(goblin_tok),
        "voltron_vocab_size": len(voltron_tok),
        "goblin_special_ids": {"bos": goblin_tok.bos_token_id, "eos": goblin_tok.eos_token_id, "pad": goblin_tok.pad_token_id},
        "voltron_special_ids": {"bos": voltron_tok.bos_token_id, "eos": voltron_tok.eos_token_id, "pad": voltron_tok.pad_token_id},
        "mean_goblin_tokens": round(sum(g_lens) / max(len(g_lens), 1), 2),
        "mean_voltron_tokens": round(sum(v_lens) / max(len(v_lens), 1), 2),
        "mean_token_ratio_goblin_over_voltron": round(sum(ratios) / max(len(ratios), 1), 4),
    }


def _goblin_infer_one(model, tok, prompt_text: str, domain: str, prefix_hack: str, max_new: int, r: int = 2, temperature: float = 0.0, seed: int = 0) -> dict:
    ids = tok(prompt_text, return_tensors="pt")["input_ids"].to("cuda")
    if ids.shape[1] > 1800:
        ids = ids[:, -1800:]
    t0 = time.perf_counter()
    with torch.inference_mode():
        # Capture pre-head entropy & norm at the prompt boundary
        logits0, _ = model.forward_with_trace(ids, r=r)
        probs0 = F.softmax(logits0[:, -1, :].float(), dim=-1)
        prompt_entropy = float(-(probs0 * (probs0 + 1e-12).log()).sum().item())
        out_ids = model.generate_greedy(
            ids, max_new_tokens=max_new, r=r, eos_token_id=tok.eos_token_id, temperature=temperature, seed=seed
        )
    dt = time.perf_counter() - t0
    gen_ids = out_ids[0, ids.shape[1]:]
    raw_tail = tok.decode(gen_ids, skip_special_tokens=True)
    full_text = (prefix_hack + raw_tail) if prefix_hack else raw_tail
    if domain == "python_code" and not full_text.rstrip().endswith("```") and "```python" in full_text:
        full_text = full_text.split("```", 2)[1] if full_text.count("```") >= 2 else full_text + "\n```"
    return {
        "text": full_text,
        "output_tokens": int(gen_ids.numel()),
        "latency_s": round(dt, 4),
        "prompt_entropy": round(prompt_entropy, 4),
        "prompt_tokens": int(ids.shape[1]),
    }


def _voltron_infer_one(model, tok, formatted_prompt: str, max_new: int, temperature: float = 0.0, seed: int = 0) -> dict:
    from voltron_ngram import reset_ngram_caches

    reset_ngram_caches(model)
    ids = tok(formatted_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
    t0 = time.perf_counter()
    with torch.inference_mode():
        if temperature > 0.0:
            torch.manual_seed(seed)
            out = model.generate(
                ids, max_new_tokens=max_new, do_sample=True, temperature=temperature, top_p=0.95, use_cache=True,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        else:
            out = model.generate(
                ids, max_new_tokens=max_new, do_sample=False, use_cache=True,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
    dt = time.perf_counter() - t0
    gen_ids = out[0, ids.shape[1]:]
    txt = tok.decode(gen_ids, skip_special_tokens=False)
    for sp in ("<|im_end|>", "<|endoftext|>", "<|startoftext|>"):
        txt = txt.replace(sp, "")
    return {"text": txt, "output_tokens": int(gen_ids.numel()), "latency_s": round(dt, 4), "prompt_tokens": int(ids.shape[1])}


def extract_router_features(item: dict, goblin_out: dict) -> list[float]:
    """Observable non-oracle features ONLY (prompt length, domain group, goblin confidence & output length)."""
    dom = item["domain"]
    return [
        1.0,
        min(goblin_out["prompt_tokens"] / 512.0, 4.0),
        goblin_out["prompt_entropy"] / 10.0,
        min(goblin_out["output_tokens"] / 128.0, 2.0),
        1.0 if dom in ("python_code", "lean_proof", "math", "sudoku") else 0.0,
        1.0 if dom in ("bpd_nullspace", "boolean_repair", "pointer_chasing") else 0.0,
    ]


def fit_router_on_dev(dev_items: list[dict], dev_goblin: dict[str, dict], dev_voltron: dict[str, dict], lam: float = 2.0) -> tuple[list[float], float]:
    """Predict utility gap P(voltron_pass) - P(goblin_pass) from non-oracle features; threshold selected on dev budget (~50% query rate)."""
    x_rows = []
    y_rows = []
    for it in dev_items:
        iid = it["id"]
        x_rows.append(extract_router_features(it, dev_goblin[iid]))
        y_rows.append(float(dev_voltron[iid]["passed"]) - float(dev_goblin[iid]["passed"]))
    x = torch.tensor(x_rows, dtype=torch.float64)
    y = torch.tensor(y_rows, dtype=torch.float64)
    eye = torch.eye(x.shape[1], dtype=torch.float64)
    eye[0, 0] = 0.0
    w = torch.linalg.solve(x.T @ x + lam * eye, x.T @ y)
    scores = (x @ w).tolist()
    # Freeze median dev score or 0.05 utility threshold (whichever guarantees balanced selective routing)
    sorted_s = sorted(scores)
    thr = float(sorted_s[len(sorted_s) // 2])
    return [round(float(v), 6) for v in w], round(thr, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goblin-weights", default=r"C:\Users\patri\.gemini\antigravity\scratch\aleph-step8751-2.29b\native_bf16.safetensors")
    ap.add_argument("--goblin-tok", default=r"C:\Users\patri\aleph-100m-export\llama24")
    ap.add_argument("--voltron-dir", default=r"D:\models\voltron-1.2-mini")
    ap.add_argument("--max-goblin-tokens", type=int, default=160)
    ap.add_argument("--max-voltron-tokens", type=int, default=768)
    ap.add_argument("--limit-per-split", type=int, default=20, help="dev items + eval items total")
    ap.add_argument("--per-domain-limit", type=int, default=2, help="max dev (and eval) items per domain; 1 -> 10 dev + 10 eval across all 10 domains")
    ap.add_argument("--table-device", default="cuda", choices=("cpu", "cuda"))
    ap.add_argument("--voltron-config", default="bf16_cuda_tables", choices=("bf16_cuda_tables", "bf16_cpu_mmap", "bnb_nf4_cpu_mmap"))
    ap.add_argument("--disable-triton-conv", action="store_true")
    ap.add_argument("--phase", default="all", choices=("all", "phase1", "phase2", "phase3"))
    ap.add_argument("--state-file", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.disable_triton_conv:
        sys.modules["triton"] = None  # type: ignore[assignment]

    state_path = Path(args.state_file) if args.state_file else Path(str(args.out) + ".state.json")
    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() and args.phase != "phase1" else {}

    roster = build_roster(seed=20261207)
    # Stratified odd/even split across all domains so both dev and eval cover every domain evenly
    by_dom: dict[str, list[dict]] = {}
    for x in roster:
        by_dom.setdefault(x["domain"], []).append(x)
    dev_items, eval_items = [], []
    for dom in sorted(by_dom):
        lst = by_dom[dom]
        dev_items.extend([lst[i] for i in range(0, len(lst), 2)][: args.per_domain_limit])
        eval_items.extend([lst[i] for i in range(1, len(lst), 2)][: args.per_domain_limit])
    dev_items = dev_items[: args.limit_per_split]
    eval_items = eval_items[: args.limit_per_split]
    all_items = dev_items + eval_items

    overhead_s = state.get("overhead_s", {"goblin_load_s": 0.0, "goblin_offload_s": 0.0, "voltron_load_s": 0.0, "voltron_offload_s": 0.0})

    # --- Phase 1: Load DataGoblin sequentially -> Arm A, Arm G (r=4 & best-of-2) ---
    if args.phase in ("all", "phase1"):
        t0 = time.perf_counter()
        goblin, g_tok = load_native_aleph(args.goblin_weights, tokenizer_dir=args.goblin_tok, device="cuda", dtype=torch.bfloat16)
        overhead_s["goblin_load_s"] = round(time.perf_counter() - t0, 3)

        arm_a: dict[str, dict] = {}
        arm_g: dict[str, dict] = {}
        for idx, it in enumerate(all_items):
            fp = format_goblin_prompt(it)
            prefix = "```python\ndef " if it["domain"] == "python_code" else (it["spec"].get("theorem_header", "") + " := by\n  " if it["domain"] == "lean_proof" else "")
            res_a = _goblin_infer_one(goblin, g_tok, fp, it["domain"], prefix, args.max_goblin_tokens, r=2, temperature=0.0, seed=0)
            ok_a, msg_a = VERIFIERS[it["domain"]](res_a["text"], it["spec"])
            arm_a[it["id"]] = {**res_a, "passed": bool(ok_a), "verify_msg": msg_a, "model_calls": 1}

            res_g1 = _goblin_infer_one(goblin, g_tok, fp, it["domain"], prefix, args.max_goblin_tokens, r=4, temperature=0.0, seed=1)
            ok_g1, _ = VERIFIERS[it["domain"]](res_g1["text"], it["spec"])
            res_g2 = _goblin_infer_one(goblin, g_tok, fp, it["domain"], prefix, args.max_goblin_tokens, r=2, temperature=0.6, seed=100 + idx)
            ok_g2, _ = VERIFIERS[it["domain"]](res_g2["text"], it["spec"])
            chosen_ok = bool(ok_a or ok_g1 or ok_g2)
            arm_g[it["id"]] = {
                "passed": chosen_ok,
                "r4_passed": bool(ok_g1),
                "sample_passed": bool(ok_g2),
                "output_tokens": res_a["output_tokens"] + res_g1["output_tokens"] + res_g2["output_tokens"],
                "latency_s": round(res_a["latency_s"] + res_g1["latency_s"] + res_g2["latency_s"], 4),
                "model_calls": 3,
            }
            print(f"[Goblin {idx+1}/{len(all_items)}] {it['id']}: A={ok_a}, G(extra)={chosen_ok}", flush=True)

        t_off = time.perf_counter()
        del goblin
        gc.collect()
        torch.cuda.empty_cache()
        overhead_s["goblin_offload_s"] = round(time.perf_counter() - t_off, 3)
        state.update({"arm_a": arm_a, "arm_g": arm_g, "overhead_s": overhead_s})
        if args.phase == "phase1":
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state), encoding="utf-8")
            print(f"Saved Phase 1 state to {state_path}", flush=True)
            return
    else:
        arm_a = state["arm_a"]
        arm_g = state["arm_g"]
        g_tok = AutoTokenizer.from_pretrained(str(args.goblin_tok))

    # --- Phase 2: Load Voltron 1.2 Mini -> Tokenizer compare, Arm B, Arm E (critique), Arm H (extra samples) ---
    if args.phase in ("all", "phase2"):
        v_dir = Path(args.voltron_dir)
        cfg_load = args.voltron_config
        if cfg_load == "bf16_cuda_tables" and args.table_device == "cpu":
            cfg_load = "bf16_cpu_mmap"
        t0 = time.perf_counter()
        v_tok, voltron, _, _ = load_config_model(v_dir, cfg_load, fast_init=True, min_free_mb=800.0)
        patch_lfm3_cache_kwarg(voltron)
        voltron.eval()
        overhead_s["voltron_load_s"] = round(time.perf_counter() - t0, 3)

        tok_cmp = measure_tokenizer_comparison(g_tok, v_tok, all_items)

        arm_b: dict[str, dict] = state.get("arm_b", {})
        arm_e: dict[str, dict] = state.get("arm_e", {})
        arm_h: dict[str, dict] = state.get("arm_h", {})
        for idx, it in enumerate(all_items):
            if it["id"] in arm_b and it["id"] in arm_e and it["id"] in arm_h:
                continue
            vp = format_voltron_prompt(v_tok, it["prompt"])
            res_b = _voltron_infer_one(voltron, v_tok, vp, args.max_voltron_tokens, temperature=0.0, seed=0)
            ok_b, msg_b = VERIFIERS[it["domain"]](res_b["text"], it["spec"])
            arm_b[it["id"]] = {**res_b, "passed": bool(ok_b), "verify_msg": msg_b, "model_calls": 1}

            g_tail = arm_a[it["id"]]["text"][:1000]
            crit_prompt = (
                f"Original Problem:\n{it['prompt']}\n\n"
                f"Draft Solution from Partner Model:\n{g_tail}\n\n"
                "Verify carefully whether the draft solution is valid. If it has any flaw or is incomplete, provide the corrected complete final answer following the exact output format required by the problem."
            )
            res_e = _voltron_infer_one(voltron, v_tok, format_voltron_prompt(v_tok, crit_prompt), args.max_voltron_tokens, temperature=0.0, seed=1)
            ok_e, msg_e = VERIFIERS[it["domain"]](res_e["text"], it["spec"])
            arm_e[it["id"]] = {**res_e, "passed": bool(ok_e), "verify_msg": msg_e, "model_calls": 2}

            res_h2 = _voltron_infer_one(voltron, v_tok, vp, args.max_voltron_tokens, temperature=0.6, seed=200 + idx)
            ok_h2, _ = VERIFIERS[it["domain"]](res_h2["text"], it["spec"])
            arm_h[it["id"]] = {
                "passed": bool(ok_b or ok_h2),
                "sample2_passed": bool(ok_h2),
                "output_tokens": res_b["output_tokens"] + res_h2["output_tokens"],
                "latency_s": round(res_b["latency_s"] + res_h2["latency_s"], 4),
                "model_calls": 2,
            }
            print(f"[Voltron {idx+1}/{len(all_items)}] {it['id']}: B={ok_b}, E(critique)={ok_e}, H(2x)={arm_h[it['id']]['passed']}", flush=True)
            if args.phase == "phase2" and ((idx + 1) % 4 == 0 or idx == len(all_items) - 1):
                state.update({"arm_b": arm_b, "arm_e": arm_e, "arm_h": arm_h, "tok_cmp": tok_cmp, "overhead_s": overhead_s, "voltron_config": cfg_load})
                state_path.write_text(json.dumps(state), encoding="utf-8")

        t_off = time.perf_counter()
        del voltron
        gc.collect()
        torch.cuda.empty_cache()
        overhead_s["voltron_offload_s"] = round(time.perf_counter() - t_off, 3)
        state.update({"arm_b": arm_b, "arm_e": arm_e, "arm_h": arm_h, "tok_cmp": tok_cmp, "overhead_s": overhead_s})
        if args.phase == "phase2":
            state_path.write_text(json.dumps(state), encoding="utf-8")
            print(f"Saved Phase 2 state to {state_path}", flush=True)
            return
    else:
        arm_b = state["arm_b"]
        arm_e = state["arm_e"]
        arm_h = state["arm_h"]
        tok_cmp = state["tok_cmp"]

    # --- Phase 3: Reload DataGoblin -> Arm F (DataGoblin repairs Voltron candidate) & finalize ---
    t0 = time.perf_counter()
    goblin, g_tok = load_native_aleph(args.goblin_weights, tokenizer_dir=args.goblin_tok, device="cuda", dtype=torch.bfloat16)
    overhead_s["goblin_reload_s"] = round(time.perf_counter() - t0, 3)

    arm_f: dict[str, dict] = {}
    for idx, it in enumerate(all_items):
        v_clean = extract_final_text(arm_b[it["id"]]["text"])[:900]
        rep_prompt = (
            f"Problem:\n{it['prompt']}\n\n"
            f"Candidate answer to verify/repair:\n{v_clean}\n\n"
            "Repaired exact final solution:\n"
        )
        prefix = "```python\ndef " if it["domain"] == "python_code" else ""
        res_f = _goblin_infer_one(goblin, g_tok, rep_prompt + prefix, it["domain"], prefix, args.max_goblin_tokens, r=2, temperature=0.0, seed=2)
        ok_f, msg_f = VERIFIERS[it["domain"]](res_f["text"], it["spec"])
        arm_f[it["id"]] = {
            "passed": bool(ok_f),
            "verify_msg": msg_f,
            "output_tokens": arm_b[it["id"]]["output_tokens"] + res_f["output_tokens"],
            "latency_s": round(arm_b[it["id"]]["latency_s"] + res_f["latency_s"], 4),
            "model_calls": 2,
        }
    del goblin
    gc.collect()
    torch.cuda.empty_cache()

    # --- Phase 4: Train lightweight router ONLY on dev_items -> Freeze -> Evaluate all 10 Arms on dev & fresh eval ---
    w_router, thr_router = fit_router_on_dev(dev_items, arm_a, arm_b)
    w_t = torch.tensor(w_router, dtype=torch.float64)

    def summarize_split(items: list[dict], split_name: str) -> dict:
        n = len(items)
        # Joint correctness table A vs B
        both_pass = sum(1 for x in items if arm_a[x["id"]]["passed"] and arm_b[x["id"]]["passed"])
        a_only = sum(1 for x in items if arm_a[x["id"]]["passed"] and not arm_b[x["id"]]["passed"])
        b_only = sum(1 for x in items if not arm_a[x["id"]]["passed"] and arm_b[x["id"]]["passed"])
        both_fail = n - both_pass - a_only - b_only

        # Phi correlation between A and B correctness
        denom = math.sqrt(max(1, (both_pass + a_only) * (both_fail + b_only) * (both_pass + b_only) * (both_fail + a_only)))
        phi = (both_pass * both_fail - a_only * b_only) / denom

        # Conditional repair & damage rates
        a_fail = [x for x in items if not arm_a[x["id"]]["passed"]]
        a_pass = [x for x in items if arm_a[x["id"]]["passed"]]
        b_fail = [x for x in items if not arm_b[x["id"]]["passed"]]
        b_pass = [x for x in items if arm_b[x["id"]]["passed"]]

        arms = {}
        # A: Goblin alone
        arms["A_goblin_alone"] = {
            "acc": round(sum(arm_a[x["id"]]["passed"] for x in items) / n, 4),
            "tokens": sum(arm_a[x["id"]]["output_tokens"] for x in items),
            "latency_s": round(sum(arm_a[x["id"]]["latency_s"] for x in items), 3),
            "calls": sum(arm_a[x["id"]]["model_calls"] for x in items),
        }
        # B: Voltron alone
        arms["B_voltron_alone"] = {
            "acc": round(sum(arm_b[x["id"]]["passed"] for x in items) / n, 4),
            "tokens": sum(arm_b[x["id"]]["output_tokens"] for x in items),
            "latency_s": round(sum(arm_b[x["id"]]["latency_s"] for x in items), 3),
            "calls": sum(arm_b[x["id"]]["model_calls"] for x in items),
        }
        # C: Both with exact verifier selection
        arms["C_both_verifier"] = {
            "acc": round(sum(bool(arm_a[x["id"]]["passed"] or arm_b[x["id"]]["passed"]) for x in items) / n, 4),
            "tokens": arms["A_goblin_alone"]["tokens"] + arms["B_voltron_alone"]["tokens"],
            "latency_s": round(arms["A_goblin_alone"]["latency_s"] + arms["B_voltron_alone"]["latency_s"], 3),
            "calls": 2 * n,
        }
        # D: Goblin selectively queries Voltron (heuristic entropy uncertainty trigger; non-oracle)
        d_hits = d_tok = d_calls = 0
        d_lat = 0.0
        for x in items:
            ga = arm_a[x["id"]]
            vb = arm_b[x["id"]]
            query_v = (ga["prompt_entropy"] > 5.0) or (len(ga["text"].strip()) < 16)
            d_tok += ga["output_tokens"] + (vb["output_tokens"] if query_v else 0)
            d_lat += ga["latency_s"] + (vb["latency_s"] if query_v else 0.0)
            d_calls += 1 + (1 if query_v else 0)
            d_hits += int(vb["passed"] if query_v else ga["passed"])
        arms["D_goblin_selective_voltron"] = {"acc": round(d_hits / n, 4), "tokens": d_tok, "latency_s": round(d_lat, 3), "calls": d_calls}
        # E: Voltron critiques Goblin
        arms["E_voltron_critiques_goblin"] = {
            "acc": round(sum(arm_e[x["id"]]["passed"] for x in items) / n, 4),
            "tokens": sum(arm_a[x["id"]]["output_tokens"] + arm_e[x["id"]]["output_tokens"] for x in items),
            "latency_s": round(sum(arm_a[x["id"]]["latency_s"] + arm_e[x["id"]]["latency_s"] for x in items), 3),
            "calls": 2 * n,
        }
        # F: Goblin repairs Voltron
        arms["F_goblin_repairs_voltron"] = {
            "acc": round(sum(arm_f[x["id"]]["passed"] for x in items) / n, 4),
            "tokens": sum(arm_f[x["id"]]["output_tokens"] for x in items),
            "latency_s": round(sum(arm_f[x["id"]]["latency_s"] for x in items), 3),
            "calls": 2 * n,
        }
        # G: Extra Goblin compute
        arms["G_goblin_extra_compute"] = {
            "acc": round(sum(arm_g[x["id"]]["passed"] for x in items) / n, 4),
            "tokens": sum(arm_g[x["id"]]["output_tokens"] for x in items),
            "latency_s": round(sum(arm_g[x["id"]]["latency_s"] for x in items), 3),
            "calls": sum(arm_g[x["id"]]["model_calls"] for x in items),
        }
        # H: Extra Voltron compute
        arms["H_voltron_extra_compute"] = {
            "acc": round(sum(arm_h[x["id"]]["passed"] for x in items) / n, 4),
            "tokens": sum(arm_h[x["id"]]["output_tokens"] for x in items),
            "latency_s": round(sum(arm_h[x["id"]]["latency_s"] for x in items), 3),
            "calls": sum(arm_h[x["id"]]["model_calls"] for x in items),
        }
        # I: Frozen learned router (trained only on dev_items)
        i_hits = i_tok = i_calls = 0
        i_lat = 0.0
        for x in items:
            ga = arm_a[x["id"]]
            vb = arm_b[x["id"]]
            feat = torch.tensor(extract_router_features(x, ga), dtype=torch.float64)
            route_v = float((feat @ w_t).item()) >= thr_router
            i_tok += ga["output_tokens"] + (vb["output_tokens"] if route_v else 0)
            i_lat += ga["latency_s"] + (vb["latency_s"] if route_v else 0.0)
            i_calls += 1 + (1 if route_v else 0)
            i_hits += int(vb["passed"] if route_v else ga["passed"])
        arms["I_learned_router_frozen"] = {"acc": round(i_hits / n, 4), "tokens": i_tok, "latency_s": round(i_lat, 3), "calls": i_calls}
        # J: Oracle upper bound (explicitly labeled)
        j_hits = sum(
            bool(arm_a[x["id"]]["passed"] or arm_b[x["id"]]["passed"] or arm_e[x["id"]]["passed"] or arm_f[x["id"]]["passed"])
            for x in items
        )
        arms["J_oracle_upper_bound"] = {"acc": round(j_hits / n, 4), "explicit_oracle": True}

        strongest_single = max(arms["A_goblin_alone"]["acc"], arms["B_voltron_alone"]["acc"])
        return {
            "split": split_name,
            "n_items": n,
            "joint_table": {"both_pass": both_pass, "goblin_only": a_only, "voltron_only": b_only, "both_fail": both_fail},
            "paired_error_phi": round(phi, 4),
            "conditional_repair": {
                "voltron_critique_repair_of_goblin_fail": round(sum(arm_e[x["id"]]["passed"] for x in a_fail) / max(len(a_fail), 1), 4),
                "voltron_critique_damage_of_goblin_pass": round(sum(not arm_e[x["id"]]["passed"] for x in a_pass) / max(len(a_pass), 1), 4),
                "goblin_repair_of_voltron_fail": round(sum(arm_f[x["id"]]["passed"] for x in b_fail) / max(len(b_fail), 1), 4),
                "goblin_damage_of_voltron_pass": round(sum(not arm_f[x["id"]]["passed"] for x in b_pass) / max(len(b_pass), 1), 4),
            },
            "arms": arms,
            "best_ensemble_minus_strongest_single_pp": round((max(arms["C_both_verifier"]["acc"], arms["E_voltron_critiques_goblin"]["acc"], arms["I_learned_router_frozen"]["acc"]) - strongest_single) * 100.0, 2),
        }

    report = {
        "schema": "voltron-native-01/stage-d-ensemble",
        "goblin_weights": args.goblin_weights,
        "voltron_dir": args.voltron_dir,
        "voltron_config": state.get("voltron_config", args.voltron_config),
        "tokenizer_comparison": tok_cmp,
        "residency_overhead_s": overhead_s,
        "frozen_router": {"weights": w_router, "threshold": thr_router, "trained_on": "dev_only"},
        "dev_summary": summarize_split(dev_items, "dev"),
        "eval_summary": summarize_split(eval_items, "eval"),
        "per_item_receipts": [
            {
                "id": x["id"],
                "split": "dev" if x in dev_items else "eval",
                "domain": x["domain"],
                "source_type": x["source"],
                "prompt_sha256": _hash(x["prompt"])[:16],
                "A": arm_a[x["id"]],
                "B": arm_b[x["id"]],
                "E": arm_e[x["id"]],
                "F": arm_f[x["id"]],
                "G": arm_g[x["id"]],
                "H": arm_h[x["id"]],
            }
            for x in all_items
        ],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("DONE Stage D eval_summary:", json.dumps(report["eval_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
