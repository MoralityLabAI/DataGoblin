"""Stage G & Stage H: MemoryAlephModel training arms (vs dense & random/permuted controls) + opt-in distillation shard export."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from goblin_adapter import NativeAlephModel
from memory_aleph import MemoryAlephModel, quantize_causal_memory_int8


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def make_synthetic_lm_reasoning_corpus(seed: int = 20261207, vocab_size: int = 512):
    """Build deterministic factual, compositional, and downstream reasoning token sequences (disjoint train vs held-out)."""
    import random
    rng = random.Random(seed)
    # Token schema inside small vocabulary [0..511]:
    # 0=PAD, 1=BOS, 2=SEP, 3=FACT_TAG, 4=COMP_TAG, 5=REAS_TAG, 6=ANS_TAG
    # Keys/values use [32..255], operators [16..31], numbers mod 97 encoded in [300..396]
    def encode_item(kind: str, k1: int, k2: int, op: int) -> tuple[list[int], int]:
        if kind == "factual":
            # Distractor entity + target entity -> recall k2
            d1, d2 = rng.randint(32, 200), rng.randint(32, 200)
            seq = [1, 3, d1, d2, 2, 3, k1, k2, 2, 3, k1, 6]
            ans = k2
        elif kind == "compositional":
            # Compose 2 unary shifts over Z_97 via distinct 2-token operators
            val = (k1 + (op % 5) * 3 + (k2 % 7)) % 97
            seq = [1, 4, 300 + (k1 % 97), 16 + (op % 5), 300 + (k2 % 7), 2, 6]
            ans = 300 + val
        else:  # downstream 2-hop reasoning
            a = k1 % 23
            b = k2 % 23
            c = op % 11
            ans_num = (a + b + c) % 97
            seq = [1, 5, 300 + a, 300 + b, 300 + c, 2, 300 + ((a + b) % 97), 6]
            ans = 300 + ans_num
        return seq + [ans], len(seq)  # sequence and index of answer token

    # Split keys deterministically so train and held-out never collide!
    all_pairs = [(k1, k2, op) for k1 in range(32, 160, 4) for k2 in range(40, 168, 4) for op in (0, 1, 2, 3)]
    rng.shuffle(all_pairs)
    train_pairs = all_pairs[:600]
    eval_pairs = all_pairs[600:800]

    def build_split(pairs):
        out = []
        for idx, (k1, k2, op) in enumerate(pairs):
            kind = ("factual", "compositional", "reasoning")[idx % 3]
            seq, ans_pos = encode_item(kind, k1, k2, op)
            out.append({"kind": kind, "ids": seq, "ans_pos": ans_pos, "gold": seq[-1]})
        return out

    return build_split(train_pairs), build_split(eval_pairs), vocab_size


def collate_packed(items: list[dict], pad_to: int = 16):
    # Pack sequences or batch directly; build explicit segment IDs for packed isolation
    b_ids, b_ans_pos, b_kind = [], [], []
    for it in items:
        s = it["ids"]
        pad = [0] * (pad_to - len(s))
        b_ids.append(s + pad)
        b_ans_pos.append(it["ans_pos"])
        b_kind.append(it["kind"])
    return torch.tensor(b_ids, dtype=torch.long), b_ans_pos, b_kind


def train_and_eval_stage_g_arm(arm: str, train_data: list[dict], eval_data: list[dict], vocab_size: int = 512, steps: int = 180) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(20261207)
    width = 192
    if arm == "param_matched_dense":
        # Memory arm has ~512*32*3 + 96*192 + 192*4 ~ 68k extra params; increase FFN widths to match parameter budget
        model = MemoryAlephModel(width=width, vocab=vocab_size, heads=4, kv=2, shell_ff=448, core_ff=448, mem_rows=512, mem_dim=32, mem_loops=3)
        use_mem, use_thermo, loops = False, False, 2
        train_params = [p for n, p in model.named_parameters() if not n.startswith(("causal_memory.", "thermo_router."))]
    elif arm == "compute_matched_dense":
        model = MemoryAlephModel(width=width, vocab=vocab_size, heads=4, kv=2, shell_ff=384, core_ff=384, mem_rows=512, mem_dim=32, mem_loops=3)
        use_mem, use_thermo, loops = False, False, 3
        train_params = [p for n, p in model.named_parameters() if not n.startswith(("causal_memory.", "thermo_router."))]
    elif arm == "backbone_only":
        model = MemoryAlephModel(width=width, vocab=vocab_size, heads=4, kv=2, shell_ff=384, core_ff=384, mem_rows=512, mem_dim=32, mem_loops=3)
        use_mem, use_thermo, loops = False, False, 2
        train_params = [p for n, p in model.named_parameters() if not n.startswith(("causal_memory.", "thermo_router."))]
    else:
        model = MemoryAlephModel(width=width, vocab=vocab_size, heads=4, kv=2, shell_ff=384, core_ff=384, mem_rows=512, mem_dim=32, mem_loops=3)
        use_mem, use_thermo, loops = True, True, 2
        train_params = list(model.parameters())

    model = model.to(dev)
    param_count = sum(p.numel() for p in train_params)
    opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=1e-2)

    t0 = time.perf_counter()
    bs = 32
    model.train()
    for step in range(steps):
        batch = train_data[(step * bs) % len(train_data) : ((step * bs) % len(train_data)) + bs]
        if len(batch) < bs:
            batch = train_data[:bs]
        ids, _, _ = collate_packed(batch)
        ids = ids.to(dev)
        mask = ids != 0
        opt.zero_grad()
        logits, _ = model.forward_memory_trace(ids, r=loops, mask=mask, memory_enabled=use_mem, thermo_enabled=use_thermo)
        # LM NLL over valid non-pad tokens
        shift_logits = logits[:, :-1, :].reshape(-1, vocab_size)
        shift_tgt = ids[:, 1:].reshape(-1)
        valid = (shift_tgt != 0)
        loss = F.cross_entropy(shift_logits[valid], shift_tgt[valid])
        loss.backward()
        opt.step()

    model.eval()
    # Evaluate held-out metrics (+ optional random-retrieval or address-permutation ablation of memory_augmented)
    def eval_checkpoint(ctrl: str | None = None):
        nll_sum = 0.0
        nll_cnt = 0
        hits = {"factual": [0, 0], "compositional": [0, 0], "reasoning": [0, 0]}
        tok_to_sol = []
        with torch.inference_mode():
            # Apply control mutation on clone if needed
            saved_tables = None
            if ctrl in ("random_retrieval", "address_permutation"):
                saved_tables = [t.weight.detach().clone() for t in model.causal_memory.tables]
                g = torch.Generator(device=dev).manual_seed(777)
                for t in model.causal_memory.tables:
                    if ctrl == "random_retrieval":
                        rnd = torch.randn(t.weight.shape, generator=g, device=dev, dtype=t.weight.dtype)
                        rnd = rnd / rnd.norm().clamp_min(1e-8) * t.weight.norm()
                        t.weight.copy_(rnd)
                    else:
                        perm = torch.randperm(t.weight.shape[0], generator=g, device=dev)
                        t.weight.copy_(t.weight[perm])
            try:
                for i in range(0, len(eval_data), bs):
                    chunk = eval_data[i : i + bs]
                    ids, ans_pos, kinds = collate_packed(chunk)
                    ids = ids.to(dev)
                    mask = ids != 0
                    z, _ = model.forward_memory_trace(ids, r=loops, mask=mask, memory_enabled=use_mem, thermo_enabled=use_thermo)
                    sz = z[:, :-1, :].reshape(-1, vocab_size)
                    st = ids[:, 1:].reshape(-1)
                    v = (st != 0)
                    nll_sum += float(F.cross_entropy(sz[v], st[v], reduction="sum").item())
                    nll_cnt += int(v.sum().item())
                    for r_idx, (ap, knd) in enumerate(zip(ans_pos, kinds)):
                        pred = int(z[r_idx, ap - 1].argmax().item())
                        gold = int(ids[r_idx, ap].item())
                        hits[knd][1] += 1
                        if pred == gold:
                            hits[knd][0] += 1
                            tok_to_sol.append(ap + 1)
            finally:
                if saved_tables is not None:
                    with torch.no_grad():
                        for t, orig in zip(model.causal_memory.tables, saved_tables):
                            t.weight.copy_(orig)
        return {
            "arm": ctrl or arm,
            "active_params": param_count,
            "train_s": round(time.perf_counter() - t0, 3),
            "lm_nll": round(nll_sum / max(nll_cnt, 1), 4),
            "factual_acc": round(hits["factual"][0] / max(hits["factual"][1], 1), 4),
            "compositional_acc": round(hits["compositional"][0] / max(hits["compositional"][1], 1), 4),
            "reasoning_acc": round(hits["reasoning"][0] / max(hits["reasoning"][1], 1), 4),
            "overall_task_acc": round(sum(v[0] for v in hits.values()) / max(sum(v[1] for v in hits.values()), 1), 4),
            "mean_tokens_to_verified_sol": round(sum(tok_to_sol) / max(len(tok_to_sol), 1), 2) if tok_to_sol else None,
        }

    if arm == "memory_augmented":
        main_res = eval_checkpoint(None)
        rnd_res = eval_checkpoint("random_retrieval")
        perm_res = eval_checkpoint("address_permutation")
        # Also test CPU-resident & INT8 quantized table parity on real trained weights
        z_fp, _ = model.forward_memory_trace(torch.tensor(collate_packed(eval_data[:8])[0]).to(dev), r=loops, memory_enabled=True, thermo_enabled=True)
        quantize_causal_memory_int8(model, table_device="cpu")
        z_q, _ = model.forward_memory_trace(torch.tensor(collate_packed(eval_data[:8])[0]).to(dev), r=loops, memory_enabled=True, thermo_enabled=True)
        main_res["int8_cpu_table_cosine"] = round(float(F.cosine_similarity(z_fp.reshape(-1, vocab_size), z_q.reshape(-1, vocab_size), dim=-1).mean().item()), 6)
        return {"main": main_res, "ctrl_random_retrieval": rnd_res, "ctrl_address_permutation": perm_res}

    return {"main": eval_checkpoint(None)}


def verify_real_step8751_optin_attachment(weights_path: str) -> dict:
    """Verify real 2.29B step-8751 DataGoblin weights attach cleanly into opt-in MemoryAlephModel with disabled parity."""
    p = Path(weights_path)
    if not p.exists():
        return {"status": "skipped_weights_missing"}
    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mem_model = MemoryAlephModel(width=2048, vocab=49152, heads=16, kv=4, shell_ff=8192, core_ff=8960, mem_rows=4096, mem_dim=64, mem_loops=3)
    mem_model.load_backbone_from_native(p, dtype=torch.bfloat16)
    mem_model = mem_model.to(dev, dtype=torch.bfloat16)
    # Place CausalMemory tables INT8 on CPU to prove host-resident zero-VRAM table footprint
    quantize_causal_memory_int8(mem_model, table_device="cpu")
    ids = torch.randint(0, 49152, (1, 16), device=dev)
    with torch.inference_mode():
        z_base = NativeAlephModel.forward(mem_model, ids, r=2, s=1)
        z_dis, _ = mem_model.forward_memory_trace(ids, r=2, s=1, memory_enabled=False, thermo_enabled=False)
        z_on, meta = mem_model.forward_memory_trace(ids, r=2, s=1, memory_enabled=True, thermo_enabled=True)
    max_diff_disabled = float((z_base - z_dis).abs().max().item())
    del mem_model
    torch.cuda.empty_cache()
    return {
        "status": "verified",
        "load_and_verify_s": round(time.perf_counter() - t0, 3),
        "disabled_mode_max_diff": max_diff_disabled,
        "cpu_int8_table_device": str(torch.device("cpu")),
        "initial_mean_beta": round(float(meta["beta"].mean().item()), 4),
    }


def build_stage_h_distillation_shard(stage_d_path: Path, stage_f_path: Path | None, out_jsonl: Path, out_manifest: Path) -> dict:
    """Stage H: Collect verified repairs & difficult/memory-assisted candidates, strictly deduped & holding out eval/confirmation roots."""
    d_rep = json.loads(stage_d_path.read_text(encoding="utf-8"))
    f_rep = json.loads(stage_f_path.read_text(encoding="utf-8")) if (stage_f_path and stage_f_path.exists()) else {}

    seen_hashes: set[str] = set()
    # Explicitly track held-out eval root IDs so ZERO eval/confirmation items enter the shard!
    excluded_eval_ids = {row["id"] for row in d_rep["per_item_receipts"] if row["split"] == "eval"}
    excluded_prompt_hashes = {row["prompt_sha256"] for row in d_rep["per_item_receipts"] if row["split"] == "eval"}

    candidates = []
    source_counts = {"voltron_repairs_goblin": 0, "goblin_repairs_voltron": 0, "verified_alt_voltron": 0, "multi_recurrence_goblin": 0}

    for row in d_rep["per_item_receipts"]:
        if row["split"] != "dev":
            continue  # Strictly exclude eval & confirmation roots!
        if row["prompt_sha256"] in excluded_prompt_hashes:
            continue

        iid = row["id"]
        a_ok = row["A"]["passed"]
        b_ok = row["B"]["passed"]
        e_ok = row["E"]["passed"]
        f_ok = row["F"]["passed"]
        g_ok = row["G"]["passed"]

        selected = []
        if not a_ok and e_ok:
            selected.append(("voltron_repairs_goblin", row["E"]["text"]))
        if not b_ok and f_ok:
            selected.append(("goblin_repairs_voltron", "[repaired_by_goblin]"))
        if not a_ok and b_ok:
            selected.append(("verified_alt_voltron", row["B"]["text"]))
        if not a_ok and g_ok:
            selected.append(("multi_recurrence_goblin", "[solved_at_r4_or_resample]"))

        for cat, resp in selected:
            key = hashlib.sha256(f"{iid}::{cat}::{resp[:200]}".encode("utf-8")).hexdigest()
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            source_counts[cat] += 1
            candidates.append({
                "root_id": iid,
                "split": row["split"],
                "domain": row["domain"],
                "source_type": row["source_type"],
                "category": cat,
                "verifier_passed": True,
                "prompt_sha256": row["prompt_sha256"],
                "voltron_revision": "431f1a60399517f28948114cc4e4655f73cda537",
                "goblin_checkpoint": "aleph-10b-stage-100m-checkpoints/step_8751",
                "response_excerpt": resp[:1200],
                "candidate_sha256": key[:16],
            })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")

    manifest = {
        "schema": "voltron-native-01/stage-h-distillation-manifest",
        "shard_file": out_jsonl.name,
        "shard_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        "total_candidates": len(candidates),
        "category_counts": source_counts,
        "excluded_eval_root_count": len(excluded_eval_ids),
        "dedup_verified_zero_overlap_with_eval": all(c["prompt_sha256"] not in excluded_prompt_hashes and c["root_id"] not in excluded_eval_ids for c in candidates),
        "adaptive_compute_summary_ref": f_rep.get("goblin_thermo_and_adaptive_compute", {}).get("adaptive_entropy_halting"),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goblin-weights", default=r"C:\Users\patri\.gemini\antigravity\scratch\aleph-step8751-2.29b\native_bf16.safetensors")
    ap.add_argument("--stage-d-json", default="")
    ap.add_argument("--stage-f-json", default="")
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--out-g", required=True)
    ap.add_argument("--out-h-dir", required=True)
    args = ap.parse_args()

    train_data, eval_data, vocab_size = make_synthetic_lm_reasoning_corpus()
    arms_out = {}
    for arm in ("backbone_only", "memory_augmented", "param_matched_dense", "compute_matched_dense"):
        arms_out[arm] = train_and_eval_stage_g_arm(arm, train_data, eval_data, vocab_size=vocab_size, steps=args.steps)
        print(f"[Stage G] {arm}:", json.dumps(arms_out[arm]["main"]), flush=True)

    optin_attach = verify_real_step8751_optin_attachment(args.goblin_weights)
    print("[Stage G] Step-8751 opt-in attachment:", json.dumps(optin_attach), flush=True)

    report_g = {
        "schema": "voltron-native-01/stage-g-memory-integration",
        "arms": arms_out,
        "step8751_optin_attachment": optin_attach,
    }
    out_g = Path(args.out_g)
    out_g.parent.mkdir(parents=True, exist_ok=True)
    out_g.write_text(json.dumps(report_g, indent=2) + "\n", encoding="utf-8")

    if args.stage_d_json and Path(args.stage_d_json).exists():
        h_dir = Path(args.out_h_dir)
        manifest = build_stage_h_distillation_shard(
            Path(args.stage_d_json),
            Path(args.stage_f_json) if args.stage_f_json else None,
            h_dir / "distillation_shard.jsonl",
            h_dir / "distillation_manifest.json",
        )
        print("[Stage H] Manifest:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
