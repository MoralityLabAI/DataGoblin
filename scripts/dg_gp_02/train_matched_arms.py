"""DG-GP-02 Stage 1: Matched Whole-Stack vs. Non-Looped Coda-Only Persona SFT Trainer.

Trains two parameter-matched adapters sequentially on the exact same native 14-block
instruction-tuned Aleph Arm A BF16 checkpoint (WITHOUT unrolling the recurrent core):
  - ``whole_stack_style_lora``: blocks.0..13 (tied across visits), r=12, alpha=24 (7,673,856 params)
  - ``coda_only_style_lora``:   blocks.11..13 only (non-looped coda), r=58, alpha=116 (7,661,568 params)

Strict experimental controls:
  - Identical prose-only v2.1 training rows (``goblin_sft_prose_train.jsonl``, 0 action/verdict, 0 DPO);
  - Fail-closed custody check asserting 0 eval overlap with frozen 22-row and fresh 36-row suites;
  - Identical token exposure, example ordering per paired seed, update count (422), AdamW & LR schedule;
  - Live pre-step-0 forward-hook proof that coda adapter has 0 invocations on visits 0..20;
  - Resumable per (arm, seed) so VRAMorama ``--guard-power`` restarts never lose completed arms;
  - Exports each arm to Q8_0 GGUF with identical ``chatml_tools.jinja`` template for llama-server eval.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.goblin_persona.coda_experiment import (  # noqa: E402
    ALEPH_PROJ_KEYS,
    compute_matched_lora_ranks,
    verify_prose_only_custody,
)
from datagoblin.goblin_persona.trainer import _render_prompt_and_completion  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_prose_rows(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    max_seq_len: int = 1536,
) -> tuple[list[tuple[list[int], list[int], str]], dict[str, int]]:
    encoded: list[tuple[list[int], list[int], str]] = []
    total_tokens = 0
    supervised_tokens = 0
    truncated = 0
    max_len_seen = 0
    for row in rows:
        prompt_text, completion_text = _render_prompt_and_completion(row, strip_system_prompt=False)
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        c_ids = tokenizer.encode(completion_text, add_special_tokens=False)
        ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + list(c_ids)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            labels = labels[:max_seq_len]
            truncated += 1
        sup_n = sum(1 for y in labels if y != -100)
        if sup_n == 0:
            raise ValueError(f"Zero supervised completion tokens in row {row.get('record_id')}")
        total_tokens += len(ids)
        supervised_tokens += sup_n
        max_len_seen = max(max_len_seen, len(ids))
        encoded.append((ids, labels, str(row.get("record_id", ""))))
    stats = {
        "rows": len(encoded),
        "total_tokens_per_epoch": total_tokens,
        "supervised_tokens_per_epoch": supervised_tokens,
        "max_seq_len_seen": max_len_seen,
        "truncated_rows": truncated,
    }
    return encoded, stats


def _verify_coda_runtime_isolation(model: Any, device: torch.device) -> dict[str, Any]:
    """Quick pre-step-0 runtime check proving coda LoRA is never touched on visits 0..20."""
    invocations: list[tuple[int, int, str]] = []
    orig_visit = model._visit_fn
    orig_lin = model._lin
    cur_visit = [-1]

    def traced_visit(x, step_idx, blk_idx, cos, sin):
        cur_visit[0] = step_idx
        return orig_visit(x, step_idx, blk_idx, cos, sin)

    def traced_lin(x, blk_idx, slot, pk):
        if model.lora_enabled and f"s{slot}_{pk}" in model.loras:
            invocations.append((cur_visit[0], blk_idx, f"s{slot}_{pk}"))
        return orig_lin(x, blk_idx, slot, pk)

    model._visit_fn = traced_visit
    model._lin = traced_lin
    try:
        model.eval()
        probe_ids = torch.tensor([[1, 42, 108, 314, 2]], dtype=torch.long, device=device)
        with torch.no_grad():
            model.forward_hidden(probe_ids, return_visit_anchors=False)
    finally:
        model._visit_fn = orig_visit
        model._lin = orig_lin
        model.train()

    early = [x for x in invocations if x[0] <= 20]
    coda = [x for x in invocations if x[0] >= 21]
    if early:
        raise RuntimeError(f"Coda isolation violation: invoked on early visits {early[:5]}")
    if len(coda) != 21:
        raise RuntimeError(f"Expected 21 coda invocations (3 blocks x 7 projs), got {len(coda)}")
    return {"early_visit_invocations": 0, "coda_visit_invocations": len(coda), "verified": True}


def train_one_arm_seed(
    *,
    arm: str,
    seed: int,
    rank: int,
    blocks: tuple[int, ...],
    merged_armA_native: Path,
    tokenizer_dir: Path,
    bpd_gym_dir: Path,
    encoded_train: list[tuple[list[int], list[int], str]],
    enc_stats: dict[str, int],
    chat_template_jinja: str,
    out_dir: Path,
    epochs: int,
    micro_bs: int,
    grad_accum: int,
    grad_checkpoint: bool,
    lr: float,
    min_lr: float,
    weight_decay: float,
    warmup_ratio: float,
    grad_clip: float,
    alpha_mult: float,
    max_seq_len: int,
    convert_script: Path,
) -> dict[str, Any]:
    sys.path.insert(0, str(bpd_gym_dir))
    from bpd_aleph_model import BPDAlephA1B

    run_tag = f"{arm}_s{seed}"
    receipt_path = out_dir / f"{run_tag}_train_receipt.json"
    adapter_path = out_dir / f"{run_tag}_lora.safetensors"
    gguf_path = out_dir / f"{run_tag}_q8_0.gguf"

    if receipt_path.is_file() and adapter_path.is_file() and gguf_path.is_file():
        print(f"[SKIP] Completed artifacts already exist for {run_tag}: {gguf_path.name}", flush=True)
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    print(f"\n==================== DG-GP-02 TRAIN {run_tag} ====================", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5080 not available")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.zeros(1, device=device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # Identical RNG seed before LoRA initialization AND separate deterministic data shuffler
    # so data order is bit-for-bit identical between whole_stack and coda_only for the same seed!
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    data_rng = random.Random(seed)

    rank_map = {(b, pk): (rank if b in blocks else 0) for b in range(14) for pk in ALEPH_PROJ_KEYS}
    model = BPDAlephA1B(
        merged_armA_native,
        device=device,
        decouple_visits=False,
        default_rank=0,
        alpha_mult=alpha_mult,
        rank_map=rank_map,
        grad_checkpoint=grad_checkpoint,
        train_special_embeds=0,  # Frozen: Arm A already merged its special_embed_delta!
        max_seq_len=max_seq_len,
    )

    trainable_named = [(n, list(p.shape), p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in model.named_parameters() if p.requires_grad]
    n_trainable = sum(x[2] for x in trainable_named)
    print(
        f"  [{run_tag}] blocks={list(blocks)} rank={rank} tensors={len(trainable_named)} params={n_trainable:,}",
        flush=True,
    )

    coda_check = None
    if arm == "coda_only":
        coda_check = _verify_coda_runtime_isolation(model, device)
        print(f"  [{run_tag}] Pre-step-0 coda isolation check: {coda_check}", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)

    # Precompute exact effective-batch chunk schedule across epochs (identical across arms for identical seed!)
    eff_bs = micro_bs * grad_accum
    chunks: list[list[int]] = []
    n_rows = len(encoded_train)
    for _ep in range(epochs):
        order = list(range(n_rows))
        data_rng.shuffle(order)
        for start in range(0, n_rows, eff_bs):
            chunks.append(order[start : start + eff_bs])

    total_updates = len(chunks)
    warmup_steps = max(1, round(total_updates * warmup_ratio))
    order_hash = hashlib.sha256(json.dumps(chunks).encode("utf-8")).hexdigest()[:16]

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return lr * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_updates - warmup_steps))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.perf_counter()
    tokens_seen = 0
    sup_tokens_seen = 0
    loss_history: list[dict[str, Any]] = []
    model.train()

    for upd_idx, chunk in enumerate(chunks, start=1):
        cur_lr = _lr_for_step(upd_idx - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        chunk_loss_sum = 0.0
        chunk_len = len(chunk)
        for mb_start in range(0, chunk_len, micro_bs):
            mb_indices = chunk[mb_start : mb_start + micro_bs]
            mb_len = len(mb_indices)
            # Right-pad to max length in this microbatch: causal SDPA guarantees real tokens
            # NEVER attend to right-padding, and pad labels=-100 contribute 0 loss/gradient!
            max_l = max(len(encoded_train[i][0]) for i in mb_indices)
            x_rows, y_rows = [], []
            for row_idx in mb_indices:
                ids, labels, _rid = encoded_train[row_idx]
                pad_n = max_l - len(ids)
                x_rows.append(ids + [0] * pad_n)
                y_rows.append(labels + [-100] * pad_n)
                tokens_seen += len(ids)
                sup_tokens_seen += sum(1 for t in labels if t != -100)
            x = torch.tensor(x_rows, dtype=torch.long, device=device)
            y = torch.tensor(y_rows, dtype=torch.long, device=device)
            sw = torch.ones((mb_len,), dtype=torch.float32, device=device)
            mb_loss = model.forward_loss(x, y, sample_weights=sw)
            # Exact per-sequence unbiased weighting across the effective chunk
            (mb_loss * (float(mb_len) / float(chunk_len))).backward()
            chunk_loss_sum += float(mb_loss.item()) * float(mb_len)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip).item())
        opt.step()

        mean_chunk_loss = chunk_loss_sum / float(chunk_len)
        if upd_idx in (1, 10, 25, 50) or upd_idx % 50 == 0 or upd_idx == total_updates:
            elapsed = time.perf_counter() - t0
            tok_s = tokens_seen / max(1e-6, elapsed)
            peak_mib = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
            entry = {
                "update": upd_idx,
                "loss": round(mean_chunk_loss, 5),
                "lr": round(cur_lr, 8),
                "grad_norm": round(grad_norm, 4),
                "tokens_seen": tokens_seen,
                "tok_s": round(tok_s, 1),
                "peak_vram_mib": round(peak_mib, 1),
                "elapsed_s": round(elapsed, 1),
            }
            loss_history.append(entry)
            print(
                f"  [{run_tag}] upd {upd_idx:3d}/{total_updates} | loss={mean_chunk_loss:.4f} | "
                f"lr={cur_lr:.2e} | gnorm={grad_norm:.2f} | {tok_s:.0f} tok/s | peak={peak_mib:.0f} MiB",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)

    # Save LoRA adapter safetensors
    model.save_lora_adapter(adapter_path)
    adapter_sha = sha256_file(adapter_path)

    # Export merged 24-visit Llama HF -> Q8_0 GGUF (exact same exporter as Arm A)
    print(f"  [{run_tag}] Exporting merged Q8_0 GGUF -> {gguf_path.name}...", flush=True)
    t_exp = time.perf_counter()
    hf_tmp = out_dir / f"_tmp_hf_{run_tag}"
    exp_meta = model.export_merged_hf_and_gguf(
        hf_tmp,
        gguf_path,
        tokenizer_src=tokenizer_dir,
        convert_script=convert_script,
        chat_template_jinja=chat_template_jinja,
        cleanup_hf_dir=True,
    )
    export_wall_s = time.perf_counter() - t_exp
    gguf_sha = sha256_file(gguf_path)

    del opt, model
    gc.collect()
    torch.cuda.empty_cache()

    receipt = {
        "schema_version": "datagoblin.dg_gp_02.train_receipt.v1",
        "arm": arm,
        "seed": seed,
        "run_tag": run_tag,
        "starting_weights_sha256": sha256_file(merged_armA_native),
        "physical_blocks": list(blocks),
        "rank": rank,
        "alpha": float(rank * alpha_mult),
        "scale": float(alpha_mult),
        "special_embed_trainable": False,
        "trainable_tensor_count": len(trainable_named),
        "trainable_params": n_trainable,
        "coda_pre_step0_isolation": coda_check,
        "training_data_stats": enc_stats,
        "epochs": epochs,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "grad_checkpoint": grad_checkpoint,
        "optimizer": "AdamW",
        "lr": lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "warmup_steps": warmup_steps,
        "grad_clip": grad_clip,
        "exact_optimizer_updates": total_updates,
        "example_order_sha256_16": order_hash,
        "total_tokens_seen": tokens_seen,
        "supervised_tokens_seen": sup_tokens_seen,
        "initial_loss": loss_history[0]["loss"],
        "final_loss": loss_history[-1]["loss"],
        "train_wall_s": round(train_wall_s, 2),
        "train_tok_s": round(tokens_seen / max(1e-6, train_wall_s), 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "export_wall_s": round(export_wall_s, 2),
        "adapter_file": adapter_path.name,
        "adapter_sha256": adapter_sha,
        "gguf_file": gguf_path.name,
        "gguf_bytes": int(exp_meta["gguf_q8_bytes"]),
        "gguf_sha256": gguf_sha,
        "loss_history": loss_history,
        "no_action_or_verdict_rows": True,
        "no_dpo": True,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"  [{run_tag}] DONE in {train_wall_s:.1f}s ({receipt['train_tok_s']} tok/s, peak={peak_vram_mib:.0f} MiB) "
        f"| loss {receipt['initial_loss']:.4f} -> {receipt['final_loss']:.4f} | gguf={gguf_sha[:12]}",
        flush=True,
    )
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="DG-GP-02 Matched Whole-Stack vs. Coda-Only Persona SFT")
    ap.add_argument("--merged-armA-native", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--bpd-gym-dir", type=Path, required=True)
    ap.add_argument("--convert-script", type=Path, required=True)
    ap.add_argument("--chat-template-file", type=Path, required=True)
    ap.add_argument("--prose-train-jsonl", type=Path, required=True)
    ap.add_argument("--frozen-eval-jsonl", type=Path, required=True)
    ap.add_argument("--unseen-eval-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", type=str, default="17,41")
    ap.add_argument("--whole-rank", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.08)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # 1. Fail-closed custody check (0 action/verdict rows, 0 eval overlap)
    train_rows = load_jsonl(args.prose_train_jsonl)
    frozen_rows = load_jsonl(args.frozen_eval_jsonl)
    unseen_rows = load_jsonl(args.unseen_eval_jsonl)
    custody = verify_prose_only_custody(
        train_rows,
        {"frozen_22": frozen_rows, "fresh_36": unseen_rows},
    )
    custody["prose_train_sha256"] = sha256_file(args.prose_train_jsonl)
    custody["frozen_eval_sha256"] = sha256_file(args.frozen_eval_jsonl)
    custody["unseen_eval_sha256"] = sha256_file(args.unseen_eval_jsonl)
    print("Custody verified:", json.dumps(custody, indent=2), flush=True)

    # 2. Matched rank specification
    spec = compute_matched_lora_ranks(whole_rank=args.whole_rank, alpha_mult=2.0)
    print("Matched LoRA spec:", json.dumps(spec.to_jsonable(), indent=2), flush=True)

    # 3. Tokenize prose train ONCE so both arms see bit-for-bit identical token IDs & masks
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    encoded_train, enc_stats = encode_prose_rows(tok, train_rows, max_seq_len=args.max_seq_len)
    print("Tokenized prose train:", json.dumps(enc_stats), flush=True)

    chat_tpl = args.chat_template_file.read_text(encoding="utf-8")

    # 4. Train sequentially across paired seeds and arms (whole_stack then coda_only per seed)
    receipts: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        for arm, rank, blocks in (
            ("whole_stack", spec.whole_rank, spec.whole_blocks),
            ("coda_only", spec.coda_rank, spec.coda_blocks),
        ):
            rec = train_one_arm_seed(
                arm=arm,
                seed=seed,
                rank=rank,
                blocks=blocks,
                merged_armA_native=args.merged_armA_native,
                tokenizer_dir=args.tokenizer_dir,
                bpd_gym_dir=args.bpd_gym_dir,
                encoded_train=encoded_train,
                enc_stats=enc_stats,
                chat_template_jinja=chat_tpl,
                out_dir=args.out_dir,
                epochs=args.epochs,
                micro_bs=args.micro_bs,
                grad_accum=args.grad_accum,
                grad_checkpoint=not args.no_grad_checkpoint,
                lr=args.lr,
                min_lr=args.min_lr,
                weight_decay=args.weight_decay,
                warmup_ratio=args.warmup_ratio,
                grad_clip=args.grad_clip,
                alpha_mult=spec.alpha_mult,
                max_seq_len=args.max_seq_len,
                convert_script=args.convert_script,
            )
            receipts[rec["run_tag"]] = rec

    # Verify exact parity across matched arms for every seed
    for seed in seeds:
        w = receipts[f"whole_stack_s{seed}"]
        c = receipts[f"coda_only_s{seed}"]
        assert w["total_tokens_seen"] == c["total_tokens_seen"], "Token exposure mismatch!"
        assert w["supervised_tokens_seen"] == c["supervised_tokens_seen"], "Supervised token mismatch!"
        assert w["exact_optimizer_updates"] == c["exact_optimizer_updates"], "Update count mismatch!"
        assert w["example_order_sha256_16"] == c["example_order_sha256_16"], "Example order mismatch!"

    summary = {
        "schema_version": "datagoblin.dg_gp_02.train_summary.v1",
        "custody": custody,
        "matched_lora_spec": spec.to_jsonable(),
        "seeds": seeds,
        "runs": receipts,
    }
    (args.out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\nSaved DG-GP-02 training summary:", args.out_dir / "train_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
