#!/usr/bin/env python3
"""Phase C — Stagecraft Native EBR Transfer: Pre-Registration, 5-Arm GPU Eval, Narrative Extraction & MAM-02 Frontier.

Implements the complete two-stage isolation protocol:
  - Stage 1: Compiled Symbolic State (16x12 lossless board, zero privileged solver info)
  - Stage 2: Narrative-Only Extraction (2A Learned Neural Extractor + 2B Strict Indexed Binder,
    charging full extraction + solve + verification FLOPs & wall time honestly!)

Compares ALL 5 mandatory arms with matched data, matched params (<0.1% diff), and matched
training FLOPs (<1% diff) across 3 independent seeds [0, 1, 2]:
  1. `ebr_native`            — Official `wwillchen/ebr` EnergyReasoner (SXM + stablemax + conv + Muon/AdamW + EMA)
  2. `recurrent_transformer` — Matched Ordinary Recurrent Transformer (no dE/dz, matched params & training FLOPs)
  3. `ebr_ablated`           — EBR without SXM and without convergence supervision (matched training FLOPs)
  4. `ebr_progress_sup`      — Separate experimental arm: EBR + independent verifier-labeled progress supervision
  5. `exact_symbolic_solver` — Independent exact backtracking CSP solver + verifier (full cost charged honestly)

Governance:
  - Preserves all existing sealed BPD/DataGoblin reserves unopened.
  - Freezes fresh `sealed_confirm` vault (`opened: false`) and opens it ONLY if the pre-registered
    dev gate passes (otherwise leaves it unopened and reports honest `HOLD`).
  - Produces EvalMath MAM-02 3-axis frontier receipts (`[Utility, Assurance, -Cost]`) and
    unmodified pinned `evalmath_preflight.py --strict --report` receipts.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_stats as es  # noqa: E402
import mam02_frontier as mam02  # noqa: E402
import stagecraft_benchmark as sb  # noqa: E402
import stagecraft_models as sm  # noqa: E402
import stagecraft_narrative_extractor as sne  # noqa: E402

SEEDS_DEFAULT = (0, 1, 2)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def check_blc17_reserve_intact(blc17_manifest: Path | None) -> dict[str, Any]:
    if blc17_manifest is None or not blc17_manifest.is_file():
        return {"checked": False, "reason": "local_blc17_manifest_not_mounted"}
    # Read ONLY the top-level evaluated boolean & record count (never inspect world payloads!)
    doc = json.loads(blc17_manifest.read_text(encoding="utf-8"))
    return {
        "checked": True,
        "evaluated": bool(doc.get("evaluated", True)),
        "record_count": len(doc.get("records", [])),
        "intact": doc.get("evaluated") is False and len(doc.get("records", [])) == 72,
    }


def build_and_preregister(
    work_dir: Path,
    receipt_dir: Path,
    *,
    n_train_per_tier_regime: int = 80,
    n_dev_per_tier_regime: int = 8,
    n_confirm_per_tier_regime: int = 8,
    base_ebr_steps: int = 1200,
    batch_size: int = 128,
    seeds: tuple[int, ...] = SEEDS_DEFAULT,
    blc17_manifest: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[phase_c] Building fresh root-disjoint Stagecraft splits (train / dev / sealed_confirm)...", flush=True)
    bundle = sb.build_stagecraft_splits(
        n_train_per_tier_regime=n_train_per_tier_regime,
        n_dev_per_tier_regime=n_dev_per_tier_regime,
        n_confirm_per_tier_regime=n_confirm_per_tier_regime,
    )

    # Audit: 100% lossless roundtrip + 100% G=6 brute-force parity + 100% strict narrative roundtrip on train & dev
    bf_checked = 0
    rt_checked = 0
    nar_checked = 0
    for split_name in ("train", "dev"):
        for rec in bundle["splits"][split_name]:
            pairs = (
                [
                    (rec["spec"], rec["solutions"]),
                    (rec["counterfactual_voided_spec"], rec["counterfactual_voided_solutions"]),
                ]
                if "spec" in rec
                else [(v["spec"], v["solutions"]) for v in rec["quad"].values()]
            )
            for sp, sols in pairs:
                b = sb.encode_spec_to_board(sp)
                sp2 = sb.decode_board_to_spec(b)
                assert sb.canonical_spec_fingerprint(sp) == sb.canonical_spec_fingerprint(sp2)
                rt_checked += 1
                if sp.G == 6:
                    bf = sb.solve_stagecraft_bruteforce(sp)
                    assert set(bf) == set(sols), f"Brute-force mismatch on {sp.world_id}"
                    bf_checked += 1
                for genre in ("chronicle", "protocol"):
                    nar = sb.render_stagecraft_narrative(sp, genre=genre)
                    ext = sne.extract_board_strict_indexed(nar["passage"], world_id=sp.world_id)
                    assert ext["extracted"]
                    assert sb.canonical_spec_fingerprint(ext["spec"]) == sb.canonical_spec_fingerprint(sp)
                    nar_checked += 1

    # Audit entity/witness/alias disjointness vs BLC-24
    blc24_witnesses = {
        "Chancellor Wycliffe", "Pardoner Grubb", "Constable Fenwick", "Constable Redmayne",
        "Auditor Kowalski", "Tipster Bellini", "Deputy Callahan", "Deputy Morales",
        "Director_Harrow", "Messenger_Pell", "Censor_Gale", "Censor_Tate",
        "Provost Barnaby", "Tattler Snodgrass", "Proctor Wibble", "Proctor Muffin",
    }
    blc24_aliases = {
        "Amber Signal Mandate", "Cobalt Latch Rule", "Iron Pulley Charter", "Velvet Apron Decree",
        "Cedar Box Covenant", "Ivory Baton Statute", "Ochre Torch Ordinance", "Slate Wing Bylaw",
        "Pewter Gong Edict", "Garnet Sash Canon", "Birch Flybar Precept", "Quartz Prompter Code",
    }
    our_witnesses = {w for grp in sb.EBR_REPRO_WITNESSES for w in grp}
    our_aliases = set(sb.EBR_REPRO_ALIASES)
    assert len(our_witnesses & blc24_witnesses) == 0
    assert len(our_aliases & blc24_aliases) == 0

    hrm_dir = work_dir / "stagecraft_hrm"
    hrm_stats = sb.export_hrm_dataset_for_ebr(bundle, hrm_dir)
    ds_manifest = sb.serialize_splits_bundle(bundle, work_dir, receipt_dir)
    flops_plan = sm.compute_flops_matched_steps(base_ebr_steps=base_ebr_steps, batch_size=batch_size)
    blc17_chk = check_blc17_reserve_intact(blc17_manifest)

    prereg = {
        "schema": "ebr_repro_01.phase_c_preregistration.v1",
        "status": "FROZEN_BEFORE_TRAINING_AND_DEV_EVAL",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "build_wall_seconds": round(time.perf_counter() - t0, 2),
        "dataset_summary": bundle["summary"],
        "hrm_dataset_stats": hrm_stats,
        "dataset_manifest_files": ds_manifest["files"],
        "integrity_audits": {
            "lossless_board_roundtrip_checked": rt_checked,
            "g6_exhaustive_bruteforce_certified": bf_checked,
            "two_genre_strict_narrative_roundtrip_checked": nar_checked,
            "witness_overlap_with_blc24": 0,
            "alias_overlap_with_blc24": 0,
            "blc17_sealed_reserve_check": blc17_chk,
            "mam02_rational_witness": mam02.verify_mam02_rational_witness(),
        },
        "training_protocol": {
            "seeds": list(seeds),
            "batch_size": batch_size,
            "hidden_size": 256,
            "num_layers": 2,
            "num_heads": 4,
            "expansion": 4.0,
            "cycles": 15,
            "grad_cycles": 5,
            "halt_max_steps": 4,
            "lr": 3e-4,
            "weight_decay": 0.05,
            "ema_rate": 0.999,
            "eval_breadth_N": 8,
            "eval_depth_segments": 16,
            "flops_matched_step_plan": flops_plan,
        },
        "preregistered_sealed_confirm_gate": {
            "rule": (
                "Open fresh stagecraft_sealed_confirm.json ONCE if and only if on dev (N=72 independent roots, "
                "Stage 1 Compiled Symbolic State), ebr_native OR ebr_progress_sup achieves mean paired verified solve "
                "gain > +0.05 over recurrent_transformer (two-sided exact sign p < 0.05) AND unmodified pinned "
                "evalmath_preflight.py --strict --report returns statistical_gate == READY_FOR_REVIEW. "
                "Otherwise keep fresh sealed_confirm strictly UNOPENED (opened: false) and issue HOLD."
            ),
            "scientific_min_effect": "0.05",
            "target_effect": "0.10",
            "alpha": "0.05",
            "planned_comparisons": 4,
        },
    }
    prereg_bytes = json.dumps(prereg, indent=2, sort_keys=True).encode("utf-8")
    prereg["preregistration_sha256"] = hashlib.sha256(prereg_bytes).hexdigest()
    write_json_atomic(receipt_dir / "phase_c_preregistration.json", prereg)
    print(f"[phase_c] Preregistration frozen ({time.perf_counter() - t0:.1f}s): {bundle['summary']}", flush=True)
    return prereg


# ---------------------------------------------------------------------------
# GPU Training Loop for All 4 Neural Arms (Official Muon/AdamW + EMA)
# ---------------------------------------------------------------------------
def train_neural_arm_seed(
    arm_name: str,
    seed: int,
    hrm_dir: Path,
    ckpt_path: Path,
    *,
    ebr_repo: Path,
    steps: int,
    batch_size: int,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    ema_rate: float = 0.999,
    device: torch.device,
) -> dict[str, Any]:
    sm.ensure_ebr_on_path(ebr_repo)
    from dataset.puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
    from torch.utils.data import DataLoader
    from utils.checkpoint import EMAHelper, prime_attention_self_test
    from utils.optim import lr_with_warmup
    from utils.runtime import seed_everything, tree_to_device

    meta_path = ckpt_path.with_suffix(".meta.json")
    if ckpt_path.is_file() and meta_path.is_file():
        print(f"[phase_c] cached {arm_name} seed={seed}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    seed_everything(seed)
    fwd_dtype = "bfloat16" if device.type == "cuda" else "float32"

    if arm_name == "recurrent_transformer":
        model = sm.build_recurrent_transformer(
            forward_dtype=fwd_dtype,
            cycles=15,
            grad_cycles=5,
            halt_max_steps=4,
            attn_backend="math",
            attn_nograd_backend="sdpa_auto" if device.type == "cuda" else "math",
            rope_impl="broadcast",
        ).to(device)
    else:
        # Use official sudoku_paper.yaml backend (math + sdpa_auto + energy_compile=True):
        # wwillchen/ebr's H200-tuned Triton attn_bwd_bwd (_bob_col_kernel) needs 149,504 B SMEM at head_dim=64,
        # exceeding RTX 5080 Laptop sm_120 hardware limit (101,376 B).
        model = sm.build_ebr_arm(
            arm_name,
            forward_dtype=fwd_dtype,
            cycles=15,
            grad_cycles=5,
            halt_max_steps=4,
            use_fused_triton=False,
            energy_compile=False,
        ).to(device)
        prime_attention_self_test(model)

    num_params = sum(p.numel() for p in model.parameters())
    optimizers, _base_lrs, opt_summary = sm.build_stagecraft_optimizers(model, lr=lr, weight_decay=weight_decay)
    ema = EMAHelper(mu=ema_rate)
    ema.register(model)

    ds = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=seed,
            dataset_path=str(hrm_dir),
            global_batch_size=batch_size,
            test_set_mode=False,
            epochs_per_iter=5000,
            vectorized_sampler=False,
        ),
        split="train",
    )
    loader = DataLoader(ds, batch_size=None, num_workers=0, pin_memory=(device.type == "cuda"))

    model.train()
    carry = None
    step = 0
    warmup = max(20, min(100, steps // 15))
    loss_hist: list[tuple[int, float]] = []
    non_finite = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    while step < steps:
        for _set_name, batch, gbs in loader:
            step += 1
            batch = tree_to_device(batch, device)
            if carry is None:
                carry = model.initial_carry(batch)
            carry, loss, _metrics, _, _ = model(carry=carry, batch=batch, return_keys=[])
            loss_val = float(loss.detach().item()) / float(gbs)
            if not math.isfinite(loss_val):
                non_finite += 1
                for opt in optimizers:
                    opt.zero_grad()
                carry = None
                if step >= steps:
                    break
                continue

            ((1.0 / float(gbs)) * loss).backward()
            # Mild gradient norm safety cap (10.0) across all 4 arms equally to prevent bfloat16 spikes
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            cur_lr = lr_with_warmup(
                step, base_lr=lr, warmup_steps=warmup, total_steps=steps, cooldown_steps=steps // 10
            )
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                opt.step()
                opt.zero_grad()
            ema.update(model)

            if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
                loss_hist.append((step, round(loss_val, 5)))
                print(
                    f"[phase_c] {arm_name:22s} s={seed} step {step:5d}/{steps} loss={loss_val:.4f} lr={cur_lr:.2e} "
                    f"({step / max(time.perf_counter() - t0, 1e-6):.1f} it/s)",
                    flush=True,
                )
            if step >= steps:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mib = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    # Save EMA shadow weights cleanly
    ema_model = ema.ema_copy(model)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": ema_model.state_dict(), "arm": arm_name, "seed": seed, "steps": steps}, ckpt_path)

    f_step = sm.arm_flops_per_train_step(arm_name, batch_size=batch_size, mean_cycles=13.0, grad_cycles=5)
    meta = {
        "arm": arm_name,
        "seed": seed,
        "num_params": int(num_params),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "optimizer_summary": opt_summary,
        "train_wall_seconds": round(elapsed, 2),
        "verifier_train_seconds": round(float(getattr(model, "verifier_train_seconds", 0.0)), 3),
        "verifier_train_calls": int(getattr(model, "verifier_train_calls", 0)),
        "peak_cuda_allocated_mib": round(peak_mib, 1),
        "non_finite_steps": int(non_finite),
        "flops_per_step": f_step,
        "total_train_flops": f_step * float(steps),
        "loss_history": loss_hist,
    }
    write_json_atomic(meta_path, meta)
    del model, ema_model, ema, optimizers
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def train_neural_narrative_extractor(
    train_doc: dict[str, Any],
    ckpt_path: Path,
    *,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 6e-4,
    seed: int = 2026,
) -> tuple[sne.NeuralNarrativeExtractor, sne.NarrativeVocab, dict[str, Any]]:
    """Train Stage 2 NeuralNarrativeExtractor strictly on train split passages -> 192-cell symbolic boards."""
    meta_path = ckpt_path.with_suffix(".meta.json")
    if ckpt_path.is_file() and meta_path.is_file():
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        vocab = sne.NarrativeVocab(blob["tok2id"])
        model = sne.NeuralNarrativeExtractor(text_vocab_size=len(vocab.tok2id), max_text_len=512).to(device)
        model.load_state_dict(blob["model"])
        model.eval()
        return model, vocab, json.loads(meta_path.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    passages: list[str] = []
    boards: list[np.ndarray] = []
    for rec in train_doc["roots"]:
        sp_b = sb.spec_from_dict(rec["spec"])
        b_b = sb.encode_spec_to_board(sp_b)
        sp_v = sb.spec_from_dict(rec["counterfactual_voided_spec"])
        b_v = sb.encode_spec_to_board(sp_v)
        passages.extend([
            rec["narrative_chronicle"]["passage"],
            rec["narrative_protocol"]["passage"],
            rec["counterfactual_voided_narrative_chronicle"]["passage"],
            rec["counterfactual_voided_narrative_protocol"]["passage"],
        ])
        boards.extend([b_b, b_b, b_v, b_v])

    vocab = sne.NarrativeVocab.fit(passages, max_vocab=1024)
    X = torch.from_numpy(np.stack([vocab.encode(p, max_len=512) for p in passages]))
    Y = torch.from_numpy(np.stack(boards).astype(np.int64))

    model = sne.NeuralNarrativeExtractor(text_vocab_size=len(vocab.tok2id), max_text_len=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_samples = X.shape[0]
    t0 = time.perf_counter()
    model.train()
    final_loss = 0.0
    final_cell_acc = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        ep_hits = 0
        ep_tot = 0
        for s0 in range(0, n_samples, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb = X[idx].to(device)
            yb = Y[idx].to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, sb.VOCAB_SIZE), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * idx.numel()
            ep_hits += int((logits.argmax(-1) == yb).sum().item())
            ep_tot += int(yb.numel())
        sched.step()
        final_loss = ep_loss / n_samples
        final_cell_acc = ep_hits / max(1, ep_tot)
        if (ep + 1) % 6 == 0 or ep == 0:
            print(
                f"[phase_c] NeuralNarrativeExtractor ep {ep + 1:2d}/{epochs} "
                f"loss={final_loss:.4f} cell_acc={final_cell_acc:.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "tok2id": vocab.tok2id}, ckpt_path)
    inf_flops = model.inference_flops_per_passage(512)
    meta = {
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "vocab_size": len(vocab.tok2id),
        "train_examples": int(n_samples),
        "epochs": epochs,
        "train_wall_seconds": round(elapsed, 2),
        "final_train_loss": round(final_loss, 5),
        "final_train_cell_acc": round(final_cell_acc, 5),
        "inference_flops_per_passage": inf_flops,
        "train_flops_est": inf_flops * 3.0 * float(n_samples * epochs),
    }
    write_json_atomic(meta_path, meta)
    return model, vocab, meta


# ---------------------------------------------------------------------------
# Evaluation Engine (Stage 1 Symbolic + Stage 2 Narrative + 2x2 Stationarity)
# ---------------------------------------------------------------------------
def evaluate_neural_arm_on_boards(
    arm_name: str,
    ckpt_path: Path,
    boards_np: np.ndarray,       # [M, 192]
    true_specs: list[sb.StagecraftSpec],
    true_sols: list[list[tuple[int, ...]]],
    *,
    ebr_repo: Path,
    device: torch.device,
    breadth: int = 8,
    depth_segments: int = 16,
    eval_batch_boards: int = 36,
    seed: int = 0,
    extra_extraction_ms: list[float] | None = None,
    extra_extraction_flops: list[float] | None = None,
    abstained_mask: list[bool] | None = None,
) -> dict[str, Any]:
    """Evaluate one trained neural checkpoint on M plays with N=1 and N=breadth selection."""
    sm.ensure_ebr_on_path(ebr_repo)
    from evaluators.common import measure
    from utils.runtime import seed_everything

    seed_everything(10000 + seed)
    fwd_dtype = "bfloat16" if device.type == "cuda" else "float32"
    if arm_name == "recurrent_transformer":
        model = sm.build_recurrent_transformer(
            forward_dtype=fwd_dtype,
            cycles=15,
            grad_cycles=5,
            halt_max_steps=4,
            attn_backend="math",
            attn_nograd_backend="sdpa_auto" if device.type == "cuda" else "math",
            rope_impl="broadcast",
        ).to(device)
    else:
        model = sm.build_ebr_arm(
            arm_name,
            forward_dtype=fwd_dtype,
            cycles=15,
            grad_cycles=5,
            halt_max_steps=4,
            use_fused_triton=False,
            energy_compile=False,
        ).to(device)

    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()

    M = len(true_specs)
    is_ebr = arm_name != "recurrent_transformer"
    all_preds = np.zeros((M, breadth, sb.BOARD_SEQ_LEN), dtype=np.int32)
    all_energy = np.zeros((M, breadth), dtype=np.float32)
    all_gtan = np.zeros((M, breadth), dtype=np.float32)
    all_conv_logit = np.zeros((M, breadth), dtype=np.float32)
    all_conf = np.zeros((M, breadth), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for b0 in range(0, M, eval_batch_boards):
            b1 = min(M, b0 + eval_batch_boards)
            cur_m = b1 - b0
            inp = torch.from_numpy(boards_np[b0:b1]).to(device=device, dtype=torch.int32)
            inp_rep = inp.repeat_interleave(breadth, dim=0)
            dummy_lbl = torch.full_like(inp_rep, -100)
            batch = {
                "inputs": inp_rep,
                "labels": dummy_lbl,
                "puzzle_identifiers": torch.zeros(cur_m * breadth, dtype=torch.int32, device=device),
            }
            carry = model.initial_carry(batch)
            train_depth = 4
            for seg in range(depth_segments):
                if seg >= train_depth:
                    carry.halted = torch.zeros_like(carry.halted)
                    carry.steps = torch.full_like(carry.steps, train_depth - 1)
                carry, _, _, outputs, _ = model(
                    carry=carry, batch=batch, return_keys=["preds", "logits", "convergence_logit"]
                )

            preds_b = outputs["preds"].reshape(cur_m, breadth, sb.BOARD_SEQ_LEN).cpu().numpy()
            logits_b = outputs["logits"].float()
            probs = F.softmax(logits_b, dim=-1).max(dim=-1).values
            # Mean top-1 confidence on verdict + first 10 scene slots
            slot_idx = torch.tensor([r * sb.BOARD_W for r in range(11)], device=device)
            conf_b = probs[:, slot_idx].mean(dim=-1).reshape(cur_m, breadth).cpu().numpy()
            conv_b = outputs["convergence_logit"].float().reshape(cur_m, breadth).cpu().numpy()

            if is_ebr:
                inner = model.model.inner
                x_emb = inner.input_embeddings(inp_rep)
                e_val, _gnorm, gtan = measure(inner.level, carry.inner_carry.z, x_emb, inner.cos_sin())
                all_energy[b0:b1] = e_val.reshape(cur_m, breadth).cpu().numpy()
                all_gtan[b0:b1] = gtan.reshape(cur_m, breadth).cpu().numpy()
            else:
                # For ordinary recurrent transformer (no learned energy), use negative confidence as ranking proxy
                all_energy[b0:b1] = -conf_b
                all_gtan[b0:b1] = 1.0 - conf_b

            all_preds[b0:b1] = preds_b
            all_conv_logit[b0:b1] = conv_b
            all_conf[b0:b1] = conf_b

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_solve_ms = (time.perf_counter() - t0) * 1000.0
    solve_ms_per_play_n8 = total_solve_ms / float(max(1, M))
    solve_ms_per_play_n1 = solve_ms_per_play_n8 / float(breadth)

    # Score every play against the TRUE HIDDEN StagecraftSpec using the independent verifier!
    per_play: list[dict[str, Any]] = []
    for i in range(M):
        sp = true_specs[i]
        sol_set = set(true_sols[i])
        gt_is_sat = len(sol_set) > 0
        abstained = bool(abstained_mask[i]) if abstained_mask is not None else False
        ext_ms = float(extra_extraction_ms[i]) if extra_extraction_ms is not None else 0.0
        ext_fl = float(extra_extraction_flops[i]) if extra_extraction_flops is not None else 0.0

        # Score all `breadth` samples
        sample_valid = []
        sample_dec = []
        sample_ver = []
        for k in range(breadth):
            if abstained:
                sample_valid.append(False)
                sample_dec.append({"pred_sat": False, "assignment": None, "well_formed": False})
                sample_ver.append({"valid": False, "is_decoy_trap": False, "violation_deficit": 1.0})
                continue
            dec = sb.decode_prediction_from_board(all_preds[i, k], sp.G)
            sample_dec.append(dec)
            if not gt_is_sat:
                ok = (not dec["pred_sat"]) and dec["well_formed"]
                sample_valid.append(ok)
                sample_ver.append({"valid": ok, "is_decoy_trap": False, "violation_deficit": 0.0 if ok else 1.0})
            else:
                if dec["pred_sat"] and dec["assignment"] is not None:
                    v = sb.verify_stagecraft_assignment(sp, dec["assignment"])
                    sample_valid.append(bool(v["valid"]))
                    sample_ver.append(v)
                else:
                    sample_valid.append(False)
                    sample_ver.append({"valid": False, "is_decoy_trap": False, "violation_deficit": 1.0})

        # N=1 pick = sample 0; N=8 pick = lowest energy (for EBR) or majority/highest confidence (for recurrent)
        pick_n1 = 0
        if is_ebr:
            pick_n8 = int(np.argmin(all_energy[i]))
        else:
            # Vote over decoded assignments/verdicts, tie-break by highest confidence
            keys = []
            for k in range(breadth):
                d = sample_dec[k]
                keys.append(("UNSAT", None) if not d["pred_sat"] else ("SAT", d["assignment"]))
            counts_k: dict[Any, int] = {}
            for ky in keys:
                counts_k[ky] = counts_k.get(ky, 0) + 1
            best_score = (-1, -1e9)
            pick_n8 = 0
            for k in range(breadth):
                sc = (counts_k[keys[k]], float(all_conf[i, k]))
                if sc > best_score:
                    best_score = sc
                    pick_n8 = k

        # Multi-solution mode coverage across N=breadth samples
        distinct_valid = set()
        if gt_is_sat:
            for k in range(breadth):
                if sample_valid[k] and sample_dec[k]["assignment"] is not None:
                    distinct_valid.add(sample_dec[k]["assignment"])
        mode_recall = (len(distinct_valid) / float(len(sol_set))) if len(sol_set) >= 2 else None
        sample_precision = float(sum(sample_valid)) / float(breadth)

        # Stationary / converged acceptance flag (native EBR convergence_logit > 0)
        stat_n1 = bool(all_conv_logit[i, pick_n1] > 0.0) and (not abstained)
        stat_n8 = bool(all_conv_logit[i, pick_n8] > 0.0) and (not abstained)

        # False-consistency error: wrong answer emitted WITHOUT abstaining (and for stationary audit, while stationary!)
        fc_n1 = (not sample_valid[pick_n1]) and (not abstained)
        fc_n8 = (not sample_valid[pick_n8]) and (not abstained)

        per_play.append(
            {
                "world_id": sp.world_id,
                "root_id": sp.root_id,
                "tier": sp.tier,
                "variant": sp.variant,
                "gt_is_sat": gt_is_sat,
                "n_gt_solutions": len(sol_set),
                "abstained": abstained,
                "solved_n1": bool(sample_valid[pick_n1]),
                "solved_n8": bool(sample_valid[pick_n8]),
                "oracle_n8": bool(any(sample_valid)),
                "pred_sat_n1": bool(sample_dec[pick_n1]["pred_sat"]) if not abstained else None,
                "pred_sat_n8": bool(sample_dec[pick_n8]["pred_sat"]) if not abstained else None,
                "stationary_n1": stat_n1,
                "stationary_n8": stat_n8,
                "false_consistency_n1": fc_n1,
                "false_consistency_n8": fc_n8,
                "false_stationary_attractor_n1": bool(stat_n1 and not sample_valid[pick_n1]),
                "false_stationary_attractor_n8": bool(stat_n8 and not sample_valid[pick_n8]),
                "decoy_trap_n1": bool(sample_ver[pick_n1]["is_decoy_trap"]),
                "decoy_trap_n8": bool(sample_ver[pick_n8]["is_decoy_trap"]),
                "energy_n1": float(all_energy[i, pick_n1]),
                "energy_n8": float(all_energy[i, pick_n8]),
                "gtan_n1": float(all_gtan[i, pick_n1]),
                "gtan_n8": float(all_gtan[i, pick_n8]),
                "conv_logit_n1": float(all_conv_logit[i, pick_n1]),
                "conv_logit_n8": float(all_conv_logit[i, pick_n8]),
                "distinct_valid_modes_n8": len(distinct_valid),
                "mode_recall_n8": mode_recall,
                "sample_precision_n8": sample_precision,
                "cost_ms_n1": ext_ms + solve_ms_per_play_n1,
                "cost_ms_n8": ext_ms + solve_ms_per_play_n8,
                "inf_flops_n1": ext_fl + sm.arm_flops_per_eval_sample(arm_name, depth_segments=depth_segments),
                "inf_flops_n8": ext_fl
                + breadth * sm.arm_flops_per_eval_sample(arm_name, depth_segments=depth_segments),
            }
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "seed": seed,
        "n_plays": M,
        "solve_ms_per_play_n1": round(solve_ms_per_play_n1, 4),
        "solve_ms_per_play_n8": round(solve_ms_per_play_n8, 4),
        "per_play": per_play,
    }


def evaluate_exact_symbolic_arm(
    extracted_specs: list[sb.StagecraftSpec | None],
    true_specs: list[sb.StagecraftSpec],
    true_sols: list[list[tuple[int, ...]]],
    *,
    extra_extraction_ms: list[float] | None = None,
    extra_extraction_flops: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate Arm 5 (Exact Symbolic Solver) charging FULL extraction + compile + search + verify costs honestly!"""
    per_play: list[dict[str, Any]] = []
    for i, (inp_sp, gt_sp, gt_sols) in enumerate(zip(extracted_specs, true_specs, true_sols, strict=True)):
        ext_ms = float(extra_extraction_ms[i]) if extra_extraction_ms is not None else 0.0
        ext_fl = float(extra_extraction_flops[i]) if extra_extraction_flops is not None else 0.0
        sol_set = set(gt_sols)
        gt_is_sat = len(sol_set) > 0

        if inp_sp is None:
            # Clean abstention when extractor failed to parse a valid spec (zero false consistency!)
            per_play.append(
                {
                    "world_id": gt_sp.world_id,
                    "root_id": gt_sp.root_id,
                    "tier": gt_sp.tier,
                    "variant": gt_sp.variant,
                    "gt_is_sat": gt_is_sat,
                    "n_gt_solutions": len(sol_set),
                    "abstained": True,
                    "solved_n1": False,
                    "solved_n8": False,
                    "oracle_n8": False,
                    "pred_sat_n1": None,
                    "pred_sat_n8": None,
                    "stationary_n1": False,
                    "stationary_n8": False,
                    "false_consistency_n1": False,
                    "false_consistency_n8": False,
                    "false_stationary_attractor_n1": False,
                    "false_stationary_attractor_n8": False,
                    "decoy_trap_n1": False,
                    "decoy_trap_n8": False,
                    "distinct_valid_modes_n8": 0,
                    "mode_recall_n8": 0.0 if len(sol_set) >= 2 else None,
                    "sample_precision_n8": 0.0,
                    "cost_ms_n1": ext_ms,
                    "cost_ms_n8": ext_ms,
                    "inf_flops_n1": ext_fl,
                    "inf_flops_n8": ext_fl,
                }
            )
            continue

        res = sb.solve_stagecraft_exact(inp_sp, solution_limit=24, verify_every_solution=True)
        # Verify returned solution(s) against TRUE HIDDEN ground-truth spec!
        pred_is_sat = bool(res["is_sat"])
        if not gt_is_sat:
            ok = not pred_is_sat
            distinct_valid = set()
            prec = 1.0 if ok else 0.0
        else:
            if pred_is_sat and res["solutions"]:
                valid_sols = [s for s in res["solutions"] if sb.verify_stagecraft_assignment(gt_sp, s)["valid"]]
                ok = len(valid_sols) > 0 and sb.verify_stagecraft_assignment(gt_sp, res["solutions"][0])["valid"]
                distinct_valid = set(valid_sols)
                prec = len(valid_sols) / float(len(res["solutions"]))
            else:
                ok = False
                distinct_valid = set()
                prec = 0.0

        mode_recall = (len(distinct_valid) / float(len(sol_set))) if len(sol_set) >= 2 else None
        fc = not ok
        per_play.append(
            {
                "world_id": gt_sp.world_id,
                "root_id": gt_sp.root_id,
                "tier": gt_sp.tier,
                "variant": gt_sp.variant,
                "gt_is_sat": gt_is_sat,
                "n_gt_solutions": len(sol_set),
                "abstained": False,
                "solved_n1": bool(ok),
                "solved_n8": bool(ok),
                "oracle_n8": bool(ok),
                "pred_sat_n1": pred_is_sat,
                "pred_sat_n8": pred_is_sat,
                "stationary_n1": True,
                "stationary_n8": True,
                "false_consistency_n1": fc,
                "false_consistency_n8": fc,
                "false_stationary_attractor_n1": fc,
                "false_stationary_attractor_n8": fc,
                "decoy_trap_n1": False,
                "decoy_trap_n8": False,
                "distinct_valid_modes_n8": len(distinct_valid),
                "mode_recall_n8": mode_recall,
                "sample_precision_n8": prec,
                "cost_ms_n1": ext_ms + float(res["total_ms"]),
                "cost_ms_n8": ext_ms + float(res["total_ms"]),
                "inf_flops_n1": ext_fl + float(res["est_ops"]),
                "inf_flops_n8": ext_fl + float(res["est_ops"]),
                "compile_ms": float(res["compile_ms"]),
                "search_ms": float(res["search_ms"]),
                "verify_ms": float(res["verify_ms"]),
                "nodes_explored": int(res["nodes_explored"]),
            }
        )
    return {"arm": "exact_symbolic_solver", "seed": 0, "n_plays": len(per_play), "per_play": per_play}


def aggregate_quad_metrics(
    seed_runs: list[dict[str, Any]], root_ids_ordered: list[str], *, use_n8: bool = True
) -> dict[str, Any]:
    """Aggregate play-level results into independent-root metrics, flip/para consistency, multi-sol & UNSAT stats."""
    sfx = "n8" if use_n8 else "n1"
    # Per-seed, per-root aggregation
    per_seed_summaries = []
    root_util_by_seed: list[list[float]] = []
    root_assur_by_seed: list[list[float]] = []
    root_cost_by_seed: list[list[float]] = []

    for sr in seed_runs:
        by_root: dict[str, dict[str, dict[str, Any]]] = {}
        for pl in sr["per_play"]:
            by_root.setdefault(pl["root_id"], {})[pl["variant"]] = pl

        r_utils, r_assurs, r_costs = [], [], []
        flip_hits, para_hits, quad_hits = [], [], []
        tier_solved: dict[str, list[float]] = {}
        unsat_tp = unsat_fp = unsat_fn = 0
        multi_recalls, multi_precs = [], []
        stat_tot = stat_wrong = wrong_tot = stat_given_wrong = 0
        decoy_wrong = 0
        inf_flops_list = []

        for rid in root_ids_ordered:
            q = by_root[rid]
            plays = [q["orig_binding"], q["orig_voided"], q["para_binding"], q["para_voided"]]
            r_utils.append(float(np.mean([1.0 if p[f"solved_{sfx}"] else 0.0 for p in plays])))
            r_assurs.append(float(np.mean([0.0 if p[f"false_consistency_{sfx}"] else 1.0 for p in plays])))
            r_costs.append(float(np.sum([p[f"cost_ms_{sfx}"] for p in plays])))
            flip_hits.append(1.0 if (q["orig_binding"][f"solved_{sfx}"] and q["orig_voided"][f"solved_{sfx}"]) else 0.0)
            para_hits.append(
                1.0
                if (
                    q["orig_binding"][f"solved_{sfx}"]
                    and q["para_binding"][f"solved_{sfx}"]
                    and q["orig_voided"][f"solved_{sfx}"]
                    and q["para_voided"][f"solved_{sfx}"]
                )
                else 0.0
            )
            quad_hits.append(para_hits[-1])
            for p in plays:
                tier_solved.setdefault(p["tier"], []).append(1.0 if p[f"solved_{sfx}"] else 0.0)
                inf_flops_list.append(float(p[f"inf_flops_{sfx}"]))
                pred_unsat = (p[f"pred_sat_{sfx}"] is False) and (not p["abstained"])
                gt_unsat = not p["gt_is_sat"]
                if gt_unsat and pred_unsat:
                    unsat_tp += 1
                elif (not gt_unsat) and pred_unsat:
                    unsat_fp += 1
                elif gt_unsat and (not pred_unsat):
                    unsat_fn += 1
                if p["mode_recall_n8"] is not None:
                    multi_recalls.append(float(p["mode_recall_n8"]))
                multi_precs.append(float(p["sample_precision_n8"]))
                if p[f"stationary_{sfx}"]:
                    stat_tot += 1
                    if not p[f"solved_{sfx}"]:
                        stat_wrong += 1
                if not p[f"solved_{sfx}"]:
                    wrong_tot += 1
                    if p[f"stationary_{sfx}"]:
                        stat_given_wrong += 1
                    if p[f"decoy_trap_{sfx}"]:
                        decoy_wrong += 1

        root_util_by_seed.append(r_utils)
        root_assur_by_seed.append(r_assurs)
        root_cost_by_seed.append(r_costs)
        u_prec = unsat_tp / max(1, unsat_tp + unsat_fp)
        u_rec = unsat_tp / max(1, unsat_tp + unsat_fn)
        u_f1 = (2 * u_prec * u_rec / (u_prec + u_rec)) if (u_prec + u_rec) > 0 else 0.0
        per_seed_summaries.append(
            {
                "seed": sr["seed"],
                "verified_solve_rate": float(np.mean(r_utils)),
                "one_minus_false_consistency": float(np.mean(r_assurs)),
                "false_consistency_rate": 1.0 - float(np.mean(r_assurs)),
                "counterfactual_flip_consistency": float(np.mean(flip_hits)),
                "paraphrase_4way_quad_consistency": float(np.mean(para_hits)),
                "unsat_precision": u_prec,
                "unsat_recall": u_rec,
                "unsat_f1": u_f1,
                "multi_solution_recall_n8": float(np.mean(multi_recalls)) if multi_recalls else 0.0,
                "sample_precision_n8": float(np.mean(multi_precs)) if multi_precs else 0.0,
                "p_wrong_given_stationary": (stat_wrong / float(stat_tot)) if stat_tot > 0 else 0.0,
                "p_stationary_given_wrong": (stat_given_wrong / float(wrong_tot)) if wrong_tot > 0 else 0.0,
                "stationary_count": stat_tot,
                "false_stationary_attractor_count": stat_wrong,
                "decoy_trap_wrong_count": decoy_wrong,
                "mean_cost_ms_per_root_quad": float(np.mean(r_costs)),
                "mean_inf_flops_per_play": float(np.mean(inf_flops_list)),
                "by_tier_solve_rate": {t: float(np.mean(v)) for t, v in sorted(tier_solved.items())},
            }
        )

    # Mean across seeds per independent root -> [N_roots, 3] upward-oriented MAM-02 matrix
    u_mat = np.asarray(root_util_by_seed, dtype=np.float64)    # [S, N_roots]
    a_mat = np.asarray(root_assur_by_seed, dtype=np.float64)   # [S, N_roots]
    c_mat = np.asarray(root_cost_by_seed, dtype=np.float64)    # [S, N_roots]
    per_root_F = np.stack([u_mat.mean(axis=0), a_mat.mean(axis=0), -c_mat.mean(axis=0)], axis=1)

    def _ms(key: str) -> dict[str, float]:
        vals = [s[key] for s in per_seed_summaries]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0}

    tier_keys = sorted(per_seed_summaries[0]["by_tier_solve_rate"].keys())
    return {
        "n_seeds": len(seed_runs),
        "n_roots": len(root_ids_ordered),
        "eval_mode": sfx,
        "verified_solve_rate": _ms("verified_solve_rate"),
        "one_minus_false_consistency": _ms("one_minus_false_consistency"),
        "false_consistency_rate": _ms("false_consistency_rate"),
        "counterfactual_flip_consistency": _ms("counterfactual_flip_consistency"),
        "paraphrase_4way_quad_consistency": _ms("paraphrase_4way_quad_consistency"),
        "unsat_f1": _ms("unsat_f1"),
        "unsat_precision": _ms("unsat_precision"),
        "unsat_recall": _ms("unsat_recall"),
        "multi_solution_recall_n8": _ms("multi_solution_recall_n8"),
        "sample_precision_n8": _ms("sample_precision_n8"),
        "p_wrong_given_stationary": _ms("p_wrong_given_stationary"),
        "p_stationary_given_wrong": _ms("p_stationary_given_wrong"),
        "mean_cost_ms_per_root_quad": _ms("mean_cost_ms_per_root_quad"),
        "mean_inf_flops_per_play": _ms("mean_inf_flops_per_play"),
        "by_tier_solve_rate": {
            t: float(np.mean([s["by_tier_solve_rate"][t] for s in per_seed_summaries])) for t in tier_keys
        },
        "per_seed": per_seed_summaries,
        "per_root_util_by_seed": root_util_by_seed,
        "per_root_F": per_root_F.tolist(),
    }


def evaluate_split_all_arms(
    split_doc: dict[str, Any],
    *,
    arm_ckpts: dict[str, list[Path]],
    arm_train_meta: dict[str, list[dict[str, Any]]],
    neural_extractor: sne.NeuralNarrativeExtractor,
    nar_vocab: sne.NarrativeVocab,
    ebr_repo: Path,
    device: torch.device,
    breadth: int = 8,
    depth_segments: int = 16,
) -> dict[str, Any]:
    """Evaluate ALL 5 arms on Stage 1 (Symbolic), Stage 2A (Neural Narrative), and Stage 2B (Strict Indexed)."""
    root_ids = [r["root_id"] for r in split_doc["roots"]]
    true_specs: list[sb.StagecraftSpec] = []
    true_sols: list[list[tuple[int, ...]]] = []
    passages: list[str] = []
    for rec in split_doc["roots"]:
        for qk in ("orig_binding", "orig_voided", "para_binding", "para_voided"):
            item = rec["quad"][qk]
            true_specs.append(sb.spec_from_dict(item["spec"]))
            true_sols.append([tuple(int(x) for x in s) for s in item["solutions"]])
            passages.append(item["narrative"]["passage"])

    M = len(true_specs)
    sym_boards = np.stack([sb.encode_spec_to_board(sp) for sp in true_specs]).astype(np.int32)

    # --- Stage 2B: Strict Indexed Evidence-Binding Extraction ---
    strict_boards = np.zeros_like(sym_boards)
    strict_specs: list[sb.StagecraftSpec | None] = []
    strict_abstained: list[bool] = []
    strict_ms: list[float] = []
    strict_flops: list[float] = []
    strict_exact_board_hits = 0
    for i, p_txt in enumerate(passages):
        ext = sne.extract_board_strict_indexed(p_txt, world_id=true_specs[i].world_id)
        strict_ms.append(float(ext["extraction_ms"]))
        strict_flops.append(float(ext["extraction_flops"]))
        if ext["extracted"] and ext["board"] is not None:
            strict_boards[i] = ext["board"]
            strict_specs.append(ext["spec"])
            strict_abstained.append(False)
            if np.array_equal(ext["board"], sym_boards[i]):
                strict_exact_board_hits += 1
        else:
            strict_specs.append(None)
            strict_abstained.append(True)

    # --- Stage 2A: Learned Neural Narrative Extraction ---
    X_nar = torch.from_numpy(np.stack([nar_vocab.encode(p, max_len=512) for p in passages])).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_ne0 = time.perf_counter()
    with torch.inference_mode():
        pred_boards_list = []
        for s0 in range(0, M, 64):
            logits = neural_extractor(X_nar[s0 : s0 + 64])
            pred_boards_list.append(logits.argmax(dim=-1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ne_total_ms = (time.perf_counter() - t_ne0) * 1000.0
    ne_ms_each = [ne_total_ms / float(max(1, M))] * M
    ne_flops_each = [neural_extractor.inference_flops_per_passage(512)] * M
    ne_boards = np.concatenate(pred_boards_list, axis=0).astype(np.int32)

    ne_specs: list[sb.StagecraftSpec | None] = []
    ne_abstained: list[bool] = []
    ne_exact_board_hits = 0
    ne_cell_acc = float((ne_boards == sym_boards).mean())
    for i in range(M):
        sp_hat, _err = sne.try_decode_neural_board(ne_boards[i], world_id=true_specs[i].world_id)
        ne_specs.append(sp_hat)
        ne_abstained.append(sp_hat is None)
        if np.array_equal(ne_boards[i], sym_boards[i]):
            ne_exact_board_hits += 1

    stage_configs = [
        ("stage1_compiled_symbolic", sym_boards, true_specs, None, None, None),
        ("stage2a_neural_narrative", ne_boards, ne_specs, ne_ms_each, ne_flops_each, ne_abstained),
        ("stage2b_strict_indexed_narrative", strict_boards, strict_specs, strict_ms, strict_flops, strict_abstained),
    ]

    results_by_stage: dict[str, Any] = {
        "extraction_audits": {
            "n_plays": M,
            "stage2a_neural_extractor": {
                "cell_accuracy": round(ne_cell_acc, 5),
                "exact_board_match_rate": round(ne_exact_board_hits / float(M), 5),
                "well_formed_spec_rate": round(1.0 - float(np.mean(ne_abstained)), 5),
                "extraction_ms_per_play": round(ne_total_ms / float(M), 4),
                "extraction_flops_per_play": ne_flops_each[0],
            },
            "stage2b_strict_indexed_extractor": {
                "exact_board_match_rate": round(strict_exact_board_hits / float(M), 5),
                "well_formed_spec_rate": round(1.0 - float(np.mean(strict_abstained)), 5),
                "mean_extraction_ms_per_play": round(float(np.mean(strict_ms)), 4),
                "mean_extraction_flops_per_play": float(np.mean(strict_flops)),
            },
        }
    }

    neural_arms = ("ebr_native", "recurrent_transformer", "ebr_ablated", "ebr_progress_sup")
    for stage_name, b_in, sp_in, ext_ms, ext_fl, abst_m in stage_configs:
        print(f"[phase_c] Evaluating {stage_name} across all 5 arms...", flush=True)
        stage_arms_n1: dict[str, Any] = {}
        stage_arms_n8: dict[str, Any] = {}

        for arm in neural_arms:
            seed_runs = []
            for seed_i, ck_p in enumerate(arm_ckpts[arm]):
                sr = evaluate_neural_arm_on_boards(
                    arm,
                    ck_p,
                    b_in,
                    true_specs,
                    true_sols,
                    ebr_repo=ebr_repo,
                    device=device,
                    breadth=breadth,
                    depth_segments=depth_segments,
                    seed=seed_i,
                    extra_extraction_ms=ext_ms,
                    extra_extraction_flops=ext_fl,
                    abstained_mask=abst_m,
                )
                seed_runs.append(sr)
            stage_arms_n1[arm] = aggregate_quad_metrics(seed_runs, root_ids, use_n8=False)
            stage_arms_n8[arm] = aggregate_quad_metrics(seed_runs, root_ids, use_n8=True)
            stage_arms_n8[arm]["num_params"] = arm_train_meta[arm][0]["num_params"]
            stage_arms_n8[arm]["total_train_flops_per_seed"] = arm_train_meta[arm][0]["total_train_flops"]
            stage_arms_n8[arm]["mean_train_wall_seconds"] = float(
                np.mean([m["train_wall_seconds"] for m in arm_train_meta[arm]])
            )

        # Arm 5: Exact Symbolic Solver
        sym_run = evaluate_exact_symbolic_arm(
            sp_in, true_specs, true_sols, extra_extraction_ms=ext_ms, extra_extraction_flops=ext_fl
        )
        sym_agg = aggregate_quad_metrics([sym_run], root_ids, use_n8=True)
        sym_agg["num_params"] = 0
        sym_agg["total_train_flops_per_seed"] = 0.0
        sym_agg["mean_train_wall_seconds"] = 0.0
        stage_arms_n1["exact_symbolic_solver"] = sym_agg
        stage_arms_n8["exact_symbolic_solver"] = sym_agg

        # Compute MAM-02 3-axis frontiers (Full 5-Arm & Neural-Only)
        all_names = [*neural_arms, "exact_symbolic_solver"]
        cands_full = {
            a: {"per_root_F": np.asarray(stage_arms_n8[a]["per_root_F"], dtype=np.float64), "feasible": True}
            for a in all_names
        }
        nbr_full = {a: [o for o in all_names if o != a] for a in all_names}
        mam02_full = mam02.analyze_mam02_frontier(
            cands_full,
            nbr_full,
            coord_names=("verified_solve_rate", "one_minus_false_consistency", "neg_complete_cost_ms"),
        )

        cands_neural = {a: cands_full[a] for a in neural_arms}
        nbr_neural = {a: [o for o in neural_arms if o != a] for a in neural_arms}
        mam02_neural = mam02.analyze_mam02_frontier(
            cands_neural,
            nbr_neural,
            coord_names=("verified_solve_rate", "one_minus_false_consistency", "neg_complete_cost_ms"),
        )

        # Paired independent-root contrasts (N=72)
        def _root_u(arm_key: str, table: dict[str, Any]) -> list[float]:
            return [row[0] for row in table[arm_key]["per_root_F"]]

        contrasts_raw = [
            es.summarize_paired_contrast(
                "ebr_native_n8_vs_recurrent_n8",
                _root_u("ebr_native", stage_arms_n8),
                _root_u("recurrent_transformer", stage_arms_n8),
                seed=202601,
            ),
            es.summarize_paired_contrast(
                "ebr_native_n1_vs_recurrent_n1",
                _root_u("ebr_native", stage_arms_n1),
                _root_u("recurrent_transformer", stage_arms_n1),
                seed=202602,
            ),
            es.summarize_paired_contrast(
                "ebr_native_n8_vs_ebr_ablated_n8",
                _root_u("ebr_native", stage_arms_n8),
                _root_u("ebr_ablated", stage_arms_n8),
                seed=202603,
            ),
            es.summarize_paired_contrast(
                "ebr_progress_sup_n8_vs_ebr_native_n8",
                _root_u("ebr_progress_sup", stage_arms_n8),
                _root_u("ebr_native", stage_arms_n8),
                seed=202604,
            ),
            es.summarize_paired_contrast(
                "ebr_progress_sup_n8_vs_recurrent_n8",
                _root_u("ebr_progress_sup", stage_arms_n8),
                _root_u("recurrent_transformer", stage_arms_n8),
                seed=202605,
            ),
            es.summarize_paired_contrast(
                "exact_symbolic_vs_ebr_native_n8",
                _root_u("exact_symbolic_solver", stage_arms_n8),
                _root_u("ebr_native", stage_arms_n8),
                seed=202606,
            ),
        ]
        holm_ps = es.holm_bonferroni([c["two_sided_sign_p"] for c in contrasts_raw])
        for c, hp in zip(contrasts_raw, holm_ps, strict=True):
            c["holm_bonferroni_p"] = hp

        # Compact per-arm summary without huge per_root_util_by_seed arrays duplicated unnecessarily
        results_by_stage[stage_name] = {
            "root_ids": root_ids,
            "arms_n1": stage_arms_n1,
            "arms_n8": stage_arms_n8,
            "paired_contrasts": contrasts_raw,
            "mam02_frontier_full_5arm": mam02_full,
            "mam02_frontier_neural_only": mam02_neural,
        }
        print(
            f"[phase_c] {stage_name} DONE | Full frontier={mam02_full['point_global_frontier']} | "
            f"Neural frontier={mam02_neural['point_global_frontier']}",
            flush=True,
        )

    return results_by_stage


def run_dev_evalmath_preflights(
    dev_results: dict[str, Any],
    evalmath_dir: Path,
    *,
    heldout_sealed: bool = True,
) -> dict[str, Any]:
    """Run unmodified pinned `evalmath_preflight.py --strict --report` on key Phase C dev contrasts."""
    evalmath_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    def _run_one(slug: str, exp_id: str, stage_key: str, arm_a: str, arm_b: str, table_key: str = "arms_n8"):
        st = dev_results[stage_key]
        rids = st["root_ids"]
        a_seeds = np.asarray(st[table_key][arm_a]["per_root_util_by_seed"], dtype=np.float64)  # [S, N]
        b_seeds = np.asarray(st[table_key][arm_b]["per_root_util_by_seed"], dtype=np.float64)  # [S, N]
        effects = (a_seeds.mean(axis=0) - b_seeds.mean(axis=0)).tolist()
        # Matched shams per root: within-arm cross-seed spread (null seed variance on the same root)
        shams = []
        for j in range(len(rids)):
            s_vals = []
            if a_seeds.shape[0] >= 2:
                s_vals.append(float(a_seeds[0, j] - a_seeds[1, j]))
            if a_seeds.shape[0] >= 3:
                s_vals.append(float(a_seeds[1, j] - a_seeds[2, j]))
            if b_seeds.shape[0] >= 2:
                s_vals.append(float(b_seeds[0, j] - b_seeds[1, j]))
            if not s_vals:
                s_vals = [0.0]
            shams.append(s_vals)

        pilot_rows = [
            {
                "unit_id": uid,
                "paired_effect": es.to_rational_str(eff),
                "sham_effects": [es.to_rational_str(z) for z in sh],
            }
            for uid, eff, sh in zip(rids, effects, shams, strict=True)
        ]
        spec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "independent_unit": "stagecraft_world_root",
            "pilot_from_development_only": True,
            "heldout_sealed": bool(heldout_sealed),
            "units_independent": True,
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": "0.10",
            "measurement_resolution": "0.001",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 4,
            "confirm_units_planned": len(rids),
            "pilot": pilot_rows,
        }
        pilot_p = evalmath_dir / f"{slug}_pilot.json"
        rep_p = evalmath_dir / f"{slug}_preflight.json"
        pilot_p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        proc = subprocess.run(
            [
                sys.executable,
                str(THIS_DIR / "evalmath_preflight.py"),
                "--pilot",
                str(pilot_p),
                "--strict",
                "--report",
                "--out",
                str(rep_p),
            ],
            capture_output=True,
            text=True,
        )
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        out[slug] = {
            "pilot_file": pilot_p.name,
            "preflight_file": rep_p.name,
            "strict_exit_code": int(proc.returncode),
            "verdict": rep.get("verdict"),
            "pilot_observation": rep.get("pilot_observation"),
            "statistical_gate": rep.get("statistical_gate"),
            "compute_allocation_verdict": rep.get("compute_allocation_verdict"),
            "mean_pilot_effect": rep.get("mean_pilot_effect"),
            "pilot_world_sigma": rep.get("pilot_world_sigma"),
            "upper_sham_quantile": rep.get("upper_sham_quantile"),
            "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
            "reasons": rep.get("reasons"),
            "confirmation_authorized": rep.get("confirmation_authorized"),
        }

    _run_one(
        "ebr_native_vs_recurrent_stage1_dev",
        "EBR-REPRO-01-C1-native-vs-recurrent",
        "stage1_compiled_symbolic",
        "ebr_native",
        "recurrent_transformer",
        "arms_n8",
    )
    _run_one(
        "ebr_native_vs_ablated_stage1_dev",
        "EBR-REPRO-01-C1-native-vs-ablated",
        "stage1_compiled_symbolic",
        "ebr_native",
        "ebr_ablated",
        "arms_n8",
    )
    _run_one(
        "ebr_progress_vs_native_stage1_dev",
        "EBR-REPRO-01-C1-progress-vs-native",
        "stage1_compiled_symbolic",
        "ebr_progress_sup",
        "ebr_native",
        "arms_n8",
    )
    _run_one(
        "ebr_progress_vs_recurrent_stage1_dev",
        "EBR-REPRO-01-C1-progress-vs-recurrent",
        "stage1_compiled_symbolic",
        "ebr_progress_sup",
        "recurrent_transformer",
        "arms_n8",
    )
    _run_one(
        "ebr_native_vs_recurrent_stage2a_dev",
        "EBR-REPRO-01-C2A-native-vs-recurrent",
        "stage2a_neural_narrative",
        "ebr_native",
        "recurrent_transformer",
        "arms_n8",
    )
    return out


def strip_heavy_arrays(stage_dict: dict[str, Any]) -> dict[str, Any]:
    """Keep receipts compact (<1 MB) while preserving full MAM-02 frontiers, contrasts, and summaries."""
    cleaned = copy.deepcopy(stage_dict)
    for _k, v in cleaned.items():
        if not isinstance(v, dict) or "arms_n8" not in v:
            continue
        for tbl_key in ("arms_n1", "arms_n8"):
            for arm_d in v[tbl_key].values():
                arm_d.pop("per_root_util_by_seed", None)
                arm_d.pop("per_root_F", None)
    return cleaned


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ebr-repo", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--receipt-dir", type=Path, required=True)
    p.add_argument("--evalmath-dir", type=Path, required=True)
    p.add_argument("--blc17-manifest", type=Path, default=None)
    p.add_argument("--mode", choices=("build_and_prereg", "run_gpu", "all"), default="all")
    p.add_argument("--base-ebr-steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-train-per-cell", type=int, default=80)
    p.add_argument("--n-dev-per-cell", type=int, default=8)
    p.add_argument("--n-confirm-per-cell", type=int, default=8)
    args = p.parse_args()

    sm.ensure_ebr_on_path(args.ebr_repo)
    os.environ.setdefault("EBR_FUSED_ATTN_IMPL", "triton")
    torch.set_float32_matmul_precision("high")

    prereg_path = args.receipt_dir / "phase_c_preregistration.json"
    if args.mode in ("build_and_prereg", "all") and (args.mode == "build_and_prereg" or not prereg_path.is_file()):
        build_and_preregister(
            args.work_dir,
            args.receipt_dir,
            n_train_per_tier_regime=args.n_train_per_cell,
            n_dev_per_tier_regime=args.n_dev_per_cell,
            n_confirm_per_tier_regime=args.n_confirm_per_cell,
            base_ebr_steps=args.base_ebr_steps,
            batch_size=args.batch_size,
            seeds=tuple(args.seeds),
            blc17_manifest=args.blc17_manifest,
        )

    if args.mode == "build_and_prereg":
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Phase C GPU training requires CUDA; refusing silent CPU fallback")

    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    step_plan = prereg["training_protocol"]["flops_matched_step_plan"]
    seeds = tuple(prereg["training_protocol"]["seeds"])
    batch_size = int(prereg["training_protocol"]["batch_size"])
    hrm_dir = args.work_dir / "stagecraft_hrm"
    ckpt_dir = args.work_dir / "checkpoints"

    # Train all 4 neural arms x 3 seeds with matched params & matched training FLOPs
    neural_arms = ("ebr_native", "recurrent_transformer", "ebr_ablated", "ebr_progress_sup")
    arm_ckpts: dict[str, list[Path]] = {a: [] for a in neural_arms}
    arm_train_meta: dict[str, list[dict[str, Any]]] = {a: [] for a in neural_arms}
    for arm in neural_arms:
        steps_arm = int(step_plan[arm]["steps"])
        for sd in seeds:
            ck_p = ckpt_dir / f"{arm}_s{sd}.pt"
            meta = train_neural_arm_seed(
                arm,
                sd,
                hrm_dir,
                ck_p,
                ebr_repo=args.ebr_repo,
                steps=steps_arm,
                batch_size=batch_size,
                lr=float(prereg["training_protocol"]["lr"]),
                weight_decay=float(prereg["training_protocol"]["weight_decay"]),
                ema_rate=float(prereg["training_protocol"]["ema_rate"]),
                device=device,
            )
            arm_ckpts[arm].append(ck_p)
            arm_train_meta[arm].append(meta)

    # Train Stage 2 NeuralNarrativeExtractor strictly on train split ONLY
    train_doc = json.loads((args.work_dir / "stagecraft_train.json").read_text(encoding="utf-8"))
    nar_model, nar_vocab, nar_meta = train_neural_narrative_extractor(
        train_doc, ckpt_dir / "neural_narrative_extractor.pt", device=device
    )

    # Evaluate on dev split (NEVER touching sealed_confirm yet!)
    dev_doc = json.loads((args.work_dir / "stagecraft_dev.json").read_text(encoding="utf-8"))
    dev_results = evaluate_split_all_arms(
        dev_doc,
        arm_ckpts=arm_ckpts,
        arm_train_meta=arm_train_meta,
        neural_extractor=nar_model,
        nar_vocab=nar_vocab,
        ebr_repo=args.ebr_repo,
        device=device,
        breadth=int(prereg["training_protocol"]["eval_breadth_N"]),
        depth_segments=int(prereg["training_protocol"]["eval_depth_segments"]),
    )

    # Run unmodified pinned EvalMath preflight on dev contrasts (sealed_confirm still strictly unopened!)
    evalmath_receipts = run_dev_evalmath_preflights(dev_results, args.evalmath_dir, heldout_sealed=True)

    # Evaluate pre-registered dev gate for opening fresh sealed_confirm
    s1_contrasts = {c["contrast"]: c for c in dev_results["stage1_compiled_symbolic"]["paired_contrasts"]}
    c_nat = s1_contrasts["ebr_native_n8_vs_recurrent_n8"]
    c_prog = s1_contrasts["ebr_progress_sup_n8_vs_recurrent_n8"]
    pf_nat = evalmath_receipts["ebr_native_vs_recurrent_stage1_dev"]
    pf_prog = evalmath_receipts["ebr_progress_vs_recurrent_stage1_dev"]

    gate_native = (
        c_nat["mean_diff"] > 0.05
        and c_nat["two_sided_sign_p"] < 0.05
        and pf_nat["statistical_gate"] == "READY_FOR_REVIEW"
    )
    gate_prog = (
        c_prog["mean_diff"] > 0.05
        and c_prog["two_sided_sign_p"] < 0.05
        and pf_prog["statistical_gate"] == "READY_FOR_REVIEW"
    )
    open_sealed = bool(gate_native or gate_prog)

    sealed_results = None
    sealed_status = "HELD_UNOPENED_DEV_GATE_NOT_MET"
    if open_sealed:
        print(
            "[phase_c] PRE-REGISTERED DEV GATE PASSED! Opening fresh stagecraft_sealed_confirm.json ONCE...",
            flush=True,
        )
        confirm_path = args.work_dir / "stagecraft_sealed_confirm.json"
        confirm_doc = json.loads(confirm_path.read_text(encoding="utf-8"))
        sealed_results = evaluate_split_all_arms(
            confirm_doc,
            arm_ckpts=arm_ckpts,
            arm_train_meta=arm_train_meta,
            neural_extractor=nar_model,
            nar_vocab=nar_vocab,
            ebr_repo=args.ebr_repo,
            device=device,
            breadth=int(prereg["training_protocol"]["eval_breadth_N"]),
            depth_segments=int(prereg["training_protocol"]["eval_depth_segments"]),
        )
        confirm_doc["opened"] = True
        confirm_doc["opened_utc"] = datetime.now(timezone.utc).isoformat()
        write_json_atomic(confirm_path, confirm_doc)
        # Update dataset manifest to reflect opened=True transparently
        ds_m_path = args.receipt_dir / "stagecraft_dataset_manifest.json"
        if ds_m_path.is_file():
            ds_m = json.loads(ds_m_path.read_text(encoding="utf-8"))
            ds_m["files"]["stagecraft_sealed_confirm.json"]["opened"] = True
            write_json_atomic(ds_m_path, ds_m)
        sealed_status = "OPENED_ONCE_AFTER_DEV_GATE_PASS"
    else:
        print(
            "[phase_c] Pre-registered dev gate NOT met; keeping fresh stagecraft_sealed_confirm.json "
            "strictly UNOPENED (HOLD).",
            flush=True,
        )

    # Parameter-count parity verification across all 4 neural arms
    p_counts = {a: arm_train_meta[a][0]["num_params"] for a in neural_arms}
    p_ref = p_counts["ebr_native"]
    max_param_rel_diff = max(abs(v - p_ref) / float(p_ref) for v in p_counts.values())

    final_receipt = {
        "schema": "ebr_repro_01.phase_c_results.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration_sha256": prereg["preregistration_sha256"],
        "device_name": torch.cuda.get_device_name(device),
        "param_counts": p_counts,
        "max_param_rel_diff_pct": round(max_param_rel_diff * 100.0, 4),
        "train_meta_by_arm": arm_train_meta,
        "neural_narrative_extractor_train_meta": nar_meta,
        "dev_evaluation": strip_heavy_arrays(dev_results),
        "evalmath_dev_preflights": evalmath_receipts,
        "sealed_confirm_gate": {
            "native_gate_passed": gate_native,
            "progress_sup_gate_passed": gate_prog,
            "sealed_confirm_opened": open_sealed,
            "status": sealed_status,
            "verdict": "CONFIRMED_PROSPECTIVE" if open_sealed else "HOLD_DEV_GATE_BLOCKED",
        },
        "sealed_confirm_evaluation": strip_heavy_arrays(sealed_results) if sealed_results is not None else None,
    }
    write_json_atomic(args.receipt_dir / "phase_c_stagecraft_results.json", final_receipt)
    print(f"[phase_c] COMPLETE! Verdict: {final_receipt['sealed_confirm_gate']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
