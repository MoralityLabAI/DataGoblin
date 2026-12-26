"""Exact matched-compute, restart-resumable local RTX 5080 trainer for `arm_w1_west_annot_v1`.

Zero architecture or BPD changes; exact hyperparameter parity with `arm_u2_balanced`:
  - Parent: aleph_a_1b_s104_native_bf16.safetensors (c7b02853409f...)
  - 1,536 x 8K = 12,582,912 forward positions (96 steps @ 16 pps)
  - 4,184,554 supervised tokens (113/113 bit-exact anchor = 857,867 = 20.501%)
  - bf16_kahan, q_chunk=512, ce_chunk=256, micro_bs=1, lr=1.5e-5, start/min_lr=2e-6, warmup=6, seed=20261222.
  - Saves atomic rolling resume checkpoint (`latest_resume_*`) every 16 steps (weights + full Kahan/AdamW
    optimizer + scheduler state + log) so restarts never lose more than <=15 steps. Also banks `mid` (step 48)
    and `final` (step 96) weights + receipt matching `dg.full_tied_8k.tpu_train_receipt.v1`.
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

AB = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-ab-25m-8k")
P6 = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-tpu-prime-logic-overnight")
PARENT = pathlib.Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_native_bf16.safetensors")
PARENT_SHA = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"
ARM = "arm_w1_west_annot_v1"
OUT = pathlib.Path(r"D:\w02_out_w1") if pathlib.Path(r"D:\\").exists() else (AB / "out_w1_west_local")
OUT.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 8192
ROPE_THETA = 1_000_000.0
Q_CHUNK = 512
CE_CHUNK = 256
OPT_PRECISION = "bf16_kahan"
LR = 1.5e-5
START_LR = 2.0e-6
MIN_LR = 2.0e-6
WARMUP_STEPS = 6
PACKS_PER_STEP = 16
MICRO_BS = 1
SEED = 20261222
SAVE_EVERY = 16


def _verify_pack(arm_dir: pathlib.Path, expected_packs: int) -> tuple[dict[str, object], set[bytes]]:
    m = json.loads((arm_dir / "pack_manifest.json").read_text(encoding="utf-8"))
    ids = np.load(arm_dir / "input_ids.npy")
    msk = np.load(arm_dir / "loss_mask.npy")
    n_p = int(m["total_packs"])
    assert n_p == expected_packs, f"{arm_dir.name} packs {n_p} != {expected_packs}"
    assert ids.shape == msk.shape == (n_p, SEQ_LEN)
    doc0_viol = sup_sum = 0
    anc_hashes: set[bytes] = set()
    with (arm_dir / "pack_index.jsonl").open("r", encoding="utf-8") as f:
        for pid, ln in enumerate(f):
            o = json.loads(ln)
            pos = 0
            for dl in o["doc_lengths"]:
                if int(msk[pid, pos]) != 0:
                    doc0_viol += 1
                pos += int(dl)
            sup_sum += int(msk[pid].sum())
            if o["is_anchor"]:
                anc_hashes.add(hashlib.sha256(ids[pid].tobytes() + msk[pid].tobytes()).digest())
    assert doc0_viol == 0 and sup_sum == m["supervised_tokens"] == int(msk[:, 1:].sum())
    return {
        "arm_name": m["arm_name"],
        "packs": n_p,
        "total_positions": n_p * SEQ_LEN,
        "supervised_tokens": sup_sum,
        "anchor_share_pct": m["anchor_share_pct"],
        "doc0_violations": doc0_viol,
    }, anc_hashes


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required!"
    print(f"[w1-local] {torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB OUT={OUT}", flush=True)

    ra, ha = _verify_pack(AB / "packs" / "arm_a_pilot64_8k", 1024)
    ru2, hu2 = _verify_pack(AB / "packs" / "arm_u2_balanced", 1536)
    rw1, hw1 = _verify_pack(AB / "packs" / ARM, 1536)
    assert ha == hu2 == hw1 and len(hw1) == 113, "Anchor NOT bit-exact 113/113!"
    assert ra["supervised_tokens"] == ru2["supervised_tokens"] == rw1["supervised_tokens"] == 4184554
    assert ru2["total_positions"] == rw1["total_positions"] == 12582912
    ver = {
        "verified": True,
        "anchor_bit_exact_113_of_113": True,
        "equal_compute_vs_U2": True,
        "equal_sup_vs_A_U2": True,
        "A": ra, "U2": ru2, "W1": rw1,
    }
    (OUT / "w1_batch_verification.json").write_text(json.dumps(ver, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ver, indent=2), flush=True)

    arm_out = OUT / ARM
    arm_out.mkdir(parents=True, exist_ok=True)
    final_w = arm_out / f"{ARM}_final_weights.safetensors"
    final_r = arm_out / f"{ARM}_tpu_train_receipt.json"
    if final_w.is_file() and final_r.is_file():
        print(f"[w1-local] SKIP {ARM}: already completed", flush=True)
        return 0

    if str(P6) not in sys.path:
        sys.path.insert(0, str(P6))
    import aleph_full_tied_8k_tpu_train as trainer
    importlib.reload(trainer)

    dev, backend_str, is_tpu = trainer._detect_device()
    got_parent_sha = trainer._sha256_file(PARENT)
    assert got_parent_sha == PARENT_SHA, f"Base weight SHA mismatch: {got_parent_sha}"

    arm_dir = AB / "packs" / ARM
    ids_np = np.load(arm_dir / "input_ids.npy")
    msk_np = np.load(arm_dir / "loss_mask.npy")
    n_packs, seq_len = ids_np.shape
    pos_np, doc_np = trainer.build_pos_doc_arrays(arm_dir / "pack_index.jsonl", n_packs, seq_len)
    total_steps = n_packs // PACKS_PER_STEP
    msk_clean = msk_np.copy()
    msk_clean[:, 0] = 0
    msk_clean[pos_np == 0] = 0

    # Check rolling atomic resume checkpoint
    res_meta_p = arm_out / "latest_resume.json"
    res_w_p = arm_out / "latest_resume_weights.safetensors"
    res_opt_p = arm_out / "latest_resume_opt.pt"
    start_step = 1
    sup_toks_seen = 0
    log: list[dict[str, Any]] = []
    banked: dict[str, Any] = {}
    resumed_from = "NONE"

    load_w_path = PARENT
    if res_meta_p.is_file() and res_w_p.is_file() and res_opt_p.is_file():
        rm = json.loads(res_meta_p.read_text(encoding="utf-8"))
        assert rm["weights_sha256"] == trainer._sha256_file(res_w_p), "Corrupt resume weights SHA!"
        assert rm["opt_sha256"] == trainer._sha256_file(res_opt_p), "Corrupt resume opt SHA!"
        load_w_path = res_w_p
        start_step = int(rm["step"]) + 1
        sup_toks_seen = int(rm["sup_toks_seen"])
        log = list(rm["log"])
        banked = dict(rm["banked"])
        resumed_from = f"step_{rm['step']} ({rm['weights_sha256'][:12]})"
        print(f"[w1-resume] Resuming {ARM} at step {start_step}/{total_steps} from {resumed_from} (sup={sup_toks_seen:,})", flush=True)

    base_sd = load_file(str(load_w_path), device="cpu")
    random.seed(SEED)
    torch.manual_seed(SEED)
    model = trainer.FullTiedAlephLongCtx(
        base_sd, dev, max_seq_len=seq_len, rope_theta=ROPE_THETA,
        q_chunk=Q_CHUNK, ce_chunk=CE_CHUNK, param_dtype=torch.bfloat16,
    )
    del base_sd
    gc.collect()
    model.train()

    opt = trainer._build_optimizer(model, OPT_PRECISION, lr=LR)
    start_ratio = START_LR / max(1e-12, LR)
    min_ratio = MIN_LR / max(1e-12, LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: trainer._lr_mult(s + 1, total_steps, WARMUP_STEPS, start_ratio, min_ratio),
    )

    if start_step > 1:
        ckpt = torch.load(str(res_opt_p), map_location="cpu", weights_only=False)
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        trainer._move_state_to_device(opt, dev)
        sched.load_state_dict(ckpt["scheduler_state_dict"])
        del ckpt
        gc.collect()
        print(f"[w1-resume] Optimizer + scheduler restored cleanly; next lr={float(opt.param_groups[0]['lr']):.2e}", flush=True)

    def _save_atomic_resume(step: int) -> None:
        wt = arm_out / "latest_resume_weights.safetensors.tmp"
        ot = arm_out / "latest_resume_opt.pt.tmp"
        mt = arm_out / "latest_resume.json.tmp"
        w_sha = model.save_tied_bf16(wt)
        torch.save({
            "step": step,
            "sup_toks_seen": sup_toks_seen,
            "weights_sha256": w_sha,
            "optimizer_state_dict": trainer._cpu_state_dict(opt.state_dict()),
            "scheduler_state_dict": sched.state_dict(),
        }, str(ot))
        o_sha = trainer._sha256_file(ot)
        os.replace(wt, res_w_p)
        os.replace(ot, res_opt_p)
        mt.write_text(json.dumps({
            "arm_name": ARM, "step": step, "sup_toks_seen": sup_toks_seen,
            "weights_sha256": w_sha, "opt_sha256": o_sha, "log": log, "banked": banked,
        }, indent=2) + "\n", encoding="utf-8")
        os.replace(mt, res_meta_p)
        print(f"[resume-save:{ARM}] step={step}/{total_steps} sup={sup_toks_seen:,} w={w_sha[:12]} opt={o_sha[:12]}", flush=True)

    def _bank(tag: str, step: int, save_opt: bool) -> None:
        w_p = arm_out / f"{ARM}_{tag}_weights.safetensors"
        w_sha = model.save_tied_bf16(w_p)
        entry: dict[str, Any] = {
            "step": step, "sup_toks_seen": sup_toks_seen,
            "weights_file": w_p.name, "weights_bytes": w_p.stat().st_size, "weights_sha256": w_sha,
        }
        if save_opt:
            opt_p = arm_out / f"{ARM}_{tag}_optimizer.pt"
            torch.save({
                "schema": "dg.full_tied_8k.banked_optimizer.v1",
                "arm_name": ARM, "tag": tag, "step": step, "sup_toks_seen": sup_toks_seen,
                "weights_sha256": w_sha, "opt_precision": OPT_PRECISION, "fp32_master": None,
                "optimizer_state_dict": trainer._cpu_state_dict(opt.state_dict()),
                "scheduler_state_dict": sched.state_dict(),
            }, str(opt_p))
            entry["optimizer_file"] = opt_p.name
            entry["optimizer_bytes"] = opt_p.stat().st_size
            entry["optimizer_sha256"] = trainer._sha256_file(opt_p)
        banked[tag] = entry
        print(f"[bank:{ARM}:{tag}] step={step} sup={sup_toks_seen:,} w={w_p.stat().st_size:,}B ({w_sha[:12]})", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t_tr0 = time.time()
    print(
        f"[{ARM}] Full-Tied BF16 S={seq_len} theta={ROPE_THETA:.0f} opt={OPT_PRECISION} "
        f"steps={start_step}..{total_steps} packs={n_packs} pps={PACKS_PER_STEP} mbs={MICRO_BS} "
        f"lr={START_LR:.1e}->{LR:.1e}->{MIN_LR:.1e} base={got_parent_sha[:12]} resumed={resumed_from}",
        flush=True,
    )

    for step_idx in range(start_step, total_steps + 1):
        p0 = (step_idx - 1) * PACKS_PER_STEP
        p1 = p0 + PACKS_PER_STEP
        step_ids = ids_np[p0:p1].astype(np.int64)
        step_msk = msk_clean[p0:p1]
        step_pos = pos_np[p0:p1].astype(np.int64)
        step_doc = doc_np[p0:p1].astype(np.int64)
        step_lbl = np.where(step_msk == 1, step_ids, -100)
        denom = float(max(1, int((step_lbl[:, 1:] != -100).sum())))

        opt.zero_grad(set_to_none=True)
        lsum_acc = torch.zeros((), dtype=torch.float32, device=dev)
        tcnt_acc = torch.zeros((), dtype=torch.float32, device=dev)
        for i0 in range(0, PACKS_PER_STEP, MICRO_BS):
            sl = slice(i0, i0 + MICRO_BS)
            t_in = torch.from_numpy(step_ids[sl]).to(dev)
            t_lb = torch.from_numpy(step_lbl[sl]).to(dev)
            t_pos = torch.from_numpy(step_pos[sl]).to(dev)
            t_doc = torch.from_numpy(step_doc[sl]).to(dev)
            lsum, tcnt = model.forward_loss(t_in, t_lb, t_pos, t_doc)
            (lsum / denom).backward()
            lsum_acc = lsum_acc + lsum.detach()
            tcnt_acc = tcnt_acc + tcnt.detach()
            trainer._sync(dev, is_tpu)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        sched.step()
        trainer._sync(dev, is_tpu)

        st_loss = float(lsum_acc.item())
        st_toks = float(tcnt_acc.item())
        sup_toks_seen += int(round(st_toks))
        nll = st_loss / max(1.0, st_toks)
        cur_lr = float(opt.param_groups[0]["lr"])
        if not math.isfinite(nll):
            raise RuntimeError(f"Non-finite NLL at {ARM} step {step_idx}: {nll}")

        log.append({"step": step_idx, "nll": round(nll, 4), "sup_toks": int(round(st_toks)), "gnorm": round(gnorm, 4), "lr": round(cur_lr, 8)})
        if step_idx <= 4 or step_idx % 16 == 0 or step_idx == total_steps:
            el = time.time() - t_tr0
            done_now = step_idx - start_step + 1
            pos_s = (done_now * PACKS_PER_STEP * seq_len) / max(0.1, el)
            eta_s = (total_steps - step_idx) * (el / done_now)
            print(f"[{ARM}] step {step_idx:3d}/{total_steps} nll={nll:.4f} tok={int(round(st_toks)):,d} gnorm={gnorm:.3f} lr={cur_lr:.2e} pos/s={pos_s:,.0f} el={el:.0f}s eta={eta_s:.0f}s", flush=True)

        if step_idx == total_steps // 2 and "mid" not in banked:
            _bank("mid", step_idx, save_opt=False)
        if step_idx % SAVE_EVERY == 0 and step_idx < total_steps:
            _save_atomic_resume(step_idx)

    _bank("final", total_steps, save_opt=True)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tr_wall = round(time.time() - t_tr0, 2)
    receipt = {
        "schema": "dg.full_tied_8k.tpu_train_receipt.v1",
        "backend": backend_str,
        "arm_name": ARM,
        "trainable_params": trainer.EXPECTED_PARAMS,
        "training_mode": "full_tied_bf16",
        "opt_precision": OPT_PRECISION,
        "base_weights": PARENT.name,
        "base_weights_sha256": got_parent_sha,
        "resumed_from": resumed_from,
        "seq_len": seq_len,
        "rope_theta": ROPE_THETA,
        "q_chunk": Q_CHUNK,
        "ce_chunk": CE_CHUNK,
        "lr": LR, "start_lr": START_LR, "min_lr": MIN_LR, "warmup_steps": WARMUP_STEPS,
        "packs": n_packs, "packs_per_step": PACKS_PER_STEP, "micro_bs": MICRO_BS,
        "opt_steps": total_steps, "total_positions": int(n_packs * seq_len),
        "supervised_tokens_seen": sup_toks_seen,
        "train_wall_s_this_leg": tr_wall,
        "peak_alloc_gib": round(peak_gb, 2),
        "mean_first8_nll": round(sum(r["nll"] for r in log[:8]) / min(8, len(log)), 4),
        "mean_last8_nll": round(sum(r["nll"] for r in log[-8:]) / min(8, len(log)), 4),
        "banked": banked,
        "steps_log": log,
    }
    final_r.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    # Clean rolling resume files once final is safely banked
    for p in (res_meta_p, res_w_p, res_opt_p):
        if p.exists():
            p.unlink()
    print(f"[w1-local] === FINISHED {ARM} | final={banked['final']['weights_sha256'][:12]} | peak_alloc={peak_gb:.2f} GiB ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
