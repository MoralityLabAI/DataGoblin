"""BG-STEP0-REPL-01: Paired Step-0 Pretraining Replication (Direct vs A2 x {uniform_base, traj_all}).

Replicates the n=5 post-training-seed comparison across INDEPENDENT fresh step-0 pretraining
initializations on the exact 14-physical-block SharedCoreBabyGoblin topology:
  - Direct: P1(A5B5)^2 Y2 D1  (visit_distances == {10})
  - A2:     P1 A5^2 B5^2 Y2 D1 (visit_distances == {5})

Scale disclosure (transparently recorded in receipts & STEP0_REPL_PREREG.md):
  - Width scaled to d=512 (exact proportional GQA 8h/2kv head_dim=64, ff=2240 = 4.375*d,
    vocab=49,152 tied, ~82.5M unique params, 14 physical blocks / 24 executed visits).
  - Pretraining corpus: local babygoblin_mix_10m_v2 (all 5 lanes, deterministic packed
    seq_len=2048 stream, ~9.8M train tokens + disjoint ~200K held-out val_10m_mix tail).
  - n=3 balanced paired step-0 seeds: [20270101, 20270102, 20270103]
    (Direct first on odd seeds, A2 first on even seeds).
  - Post-training arms ONLY: uniform_base vs traj_all (lambda=0.05 on all 20 core visits),
    exact same LoRA r=24 alpha=48 recipe & bg_fit_atlas -> bg_dev_select split as PAIRED_N5.
  - Seals strictly intact: bg_confirm_local, [56001..56064], GRPO, and all BPD #438 cohorts.

Resume-safe: saves per-(seed, arch) JSON + rolling summary_step0_n3.json, and caches a
temporary 165 MB CPU/disk .pt snapshot while post-training runs (deleted once both arms finish).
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_babylm_and_devgb import (  # noqa: E402
    score_blimp_ewok,
    score_dev_gb,
    score_exact_dev_panel,
    score_procedural,
    score_shifted_loop_depths,
)
from eval_suite_nested import (  # noqa: E402
    eval_bpd_suite_diagnostics,
    eval_npz_split,
    generate_bg_split,
)
from run_adamw_noninv_bpd import apply_custom_rank_lora  # noqa: E402
from shared_core_bg import SharedCoreBabyGoblin  # noqa: E402

MIX_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\babygoblin_mix_10m_v2")
DATA_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")
OUT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\step0_repl")
PACK_DIR = OUT_DIR / "packs"
LANES = ("general", "custom_research", "verified", "procedural", "failure_directed")
SEQ_LEN = 2048
DEFAULT_SEEDS = (20270101, 20270102, 20270103)

STEP0_CFG: dict[str, Any] = {
    "hidden_size": 512,
    "intermediate_size": 2240,  # exact 4.375 * hidden_size matching 1B ratio (8960/2048)
    "num_attention_heads": 8,
    "num_key_value_heads": 2,   # exact 4:1 GQA matching 1B
    "head_dim": 64,
    "vocab_size": 49152,
    "rms_norm_eps": 1.1920928955078125e-7,
    "rope_theta": 10000.0,
    "max_position_embeddings": SEQ_LEN,
    "tie_word_embeddings": True,
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def visit_distances(order: tuple[int, ...]) -> set[int]:
    seen: dict[int, list[int]] = {}
    for idx, bid in enumerate(order):
        if 1 <= bid <= 10:
            seen.setdefault(bid, []).append(idx)
    dists: set[int] = set()
    for bid in range(1, 11):
        idxs = seen[bid]
        assert len(idxs) == 2, f"Core block {bid} visited {len(idxs)} times (expected 2)"
        dists.add(idxs[1] - idxs[0])
    return dists


def build_or_load_packs(
    mix_dir: Path,
    pack_dir: Path,
    *,
    seq_len: int = SEQ_LEN,
    val_frac_per_lane: float = 0.02,
    pack_seed: int = 20270001,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build deterministic, SHA-256 hashed train & disjoint tail val packs from babygoblin_mix_10m_v2."""
    npz_path = pack_dir / f"mix10m_seq{seq_len}.npz"
    man_path = pack_dir / f"mix10m_seq{seq_len}_manifest.json"
    if npz_path.is_file() and man_path.is_file():
        data = np.load(npz_path)
        return {k: data[k] for k in data.files}, json.loads(man_path.read_text(encoding="utf-8"))

    pack_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((mix_dir / "index.json").read_text(encoding="utf-8"))

    train_rows: list[tuple[str, list[int], list[bool]]] = []
    val_rows: list[tuple[str, list[int], list[bool]]] = []
    lane_stats: dict[str, Any] = {}
    max_tid = 0
    min_tid = 10**9

    for lane in LANES:
        rows_path = mix_dir / lane / "rows.jsonl"
        assert rows_path.is_file(), f"Missing {rows_path}"
        parsed: list[tuple[str, list[int], list[bool]]] = []
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tids = r["token_ids"]
            tmsk = r["target_mask"]
            if len(tids) < 2 or len(tids) != len(tmsk):
                continue
            max_tid = max(max_tid, max(tids))
            min_tid = min(min_tid, min(tids))
            parsed.append((lane, tids, tmsk))

        # Deterministic per-lane split by fixed hash order (disjoint roots for val_10m_mix)
        rng = random.Random(pack_seed + LANES.index(lane) * 97)
        idxs = list(range(len(parsed)))
        rng.shuffle(idxs)
        n_val = max(2, int(round(len(parsed) * val_frac_per_lane)))
        val_set = set(idxs[:n_val])
        tr_lane = [parsed[i] for i in idxs[n_val:]]
        va_lane = [parsed[i] for i in idxs[:n_val]]
        train_rows.extend(tr_lane)
        val_rows.extend(va_lane)
        lane_stats[lane] = {
            "total_rows": len(parsed),
            "train_rows": len(tr_lane),
            "val_rows": len(va_lane),
            "train_positions": sum(len(x[1]) for x in tr_lane),
            "val_positions": sum(len(x[1]) for x in va_lane),
            "train_labels": sum(sum(x[2]) for x in tr_lane),
            "val_labels": sum(sum(x[2]) for x in va_lane),
        }

    assert min_tid >= 0 and max_tid < STEP0_CFG["vocab_size"], f"Token ID out of range: [{min_tid}, {max_tid}]"

    # Interleave all 5 lanes deterministically (exact same order for every arch & seed pair)
    rng_all = random.Random(pack_seed)
    rng_all.shuffle(train_rows)

    def pack_stream(rows: list[tuple[str, list[int], list[bool]]]) -> tuple[np.ndarray, np.ndarray, int]:
        ids_buf: list[int] = []
        msk_buf: list[bool] = []
        for _, tids, tmsk in rows:
            ids_buf.extend(tids)
            # Enforce target_mask[0] = False at every document start to prevent cross-doc target leakage
            m = list(tmsk)
            m[0] = False
            msk_buf.extend(m)
        n_packs = len(ids_buf) // seq_len
        usable = n_packs * seq_len
        ids_arr = np.asarray(ids_buf[:usable], dtype=np.uint16).reshape(n_packs, seq_len)
        msk_arr = np.asarray(msk_buf[:usable], dtype=np.bool_).reshape(n_packs, seq_len)
        return ids_arr, msk_arr, len(ids_buf) - usable

    tr_ids, tr_msk, tr_rem = pack_stream(train_rows)
    va_ids, va_msk, va_rem = pack_stream(val_rows)

    # Also store val lane arrays for per-lane breakdown
    arrays = {
        "train_ids": tr_ids,
        "train_mask": tr_msk,
        "val_ids": va_ids,
        "val_mask": va_msk,
    }
    np.savez(npz_path, **arrays)

    manifest = {
        "schema": "bg_step0_repl.pack_manifest.v1",
        "source_schema": index.get("schema"),
        "source_recipe_sha256": index.get("recipe_sha256"),
        "seq_len": seq_len,
        "pack_seed": pack_seed,
        "val_frac_per_lane": val_frac_per_lane,
        "token_id_range": [int(min_tid), int(max_tid)],
        "train_packs": int(tr_ids.shape[0]),
        "train_positions": int(tr_ids.size),
        "train_active_labels": int(tr_msk[:, 1:].sum()),
        "train_dropped_tail_positions": int(tr_rem),
        "val_packs": int(va_ids.shape[0]),
        "val_positions": int(va_ids.size),
        "val_active_labels": int(va_msk[:, 1:].sum()),
        "val_dropped_tail_positions": int(va_rem),
        "train_ids_sha256": sha256_bytes(tr_ids.tobytes()),
        "train_mask_sha256": sha256_bytes(tr_msk.tobytes()),
        "val_ids_sha256": sha256_bytes(va_ids.tobytes()),
        "val_mask_sha256": sha256_bytes(va_msk.tobytes()),
        "lanes": lane_stats,
    }
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return arrays, manifest


def init_step0_pair(cfg: dict[str, Any], seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Create deterministic step-0 BF16 state_dict shared identically by Direct & A2 for a given seed."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    m = SharedCoreBabyGoblin(cfg, arch="direct")
    n_exec_layers = len(m.order)  # 24
    res_std = 0.02 / math.sqrt(2.0 * n_exec_layers)
    with torch.no_grad():
        nn.init.normal_(m.embed_tokens.weight, mean=0.0, std=0.02)
        m.norm.fill_(1.0)
        for blk in m.blocks:
            blk.input_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            for pn in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                nn.init.normal_(getattr(blk, pn).weight, mean=0.0, std=0.02)
            for pn in ("o_proj", "down_proj"):
                nn.init.normal_(getattr(blk, pn).weight, mean=0.0, std=res_std)
    # Verify exact bitwise parameter parity when loaded into A2
    sd = {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}
    m_a2 = SharedCoreBabyGoblin(cfg, arch="a2")
    m_a2.load_state_dict(sd, strict=True)
    max_diff = 0.0
    for (k1, p1), (k2, p2) in zip(m.named_parameters(), m_a2.named_parameters()):
        assert k1 == k2, f"Param name mismatch: {k1} vs {k2}"
        d = float((p1.detach().float() - p2.detach().float()).abs().max())
        max_diff = max(max_diff, d)
    assert max_diff == 0.0, f"Step-0 init mismatch: {max_diff}"

    d_dist = visit_distances(m.order)
    a2_dist = visit_distances(m_a2.order)
    assert d_dist == {10}, f"Direct visit distance expected {{10}}, got {d_dist}"
    assert a2_dist == {5}, f"A2 visit distance expected {{5}}, got {a2_dist}"

    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode("utf-8"))
        h.update(sd[k].view(torch.uint8).numpy().tobytes())
    meta = {
        "seed": seed,
        "unique_params": sum(p.numel() for p in m.parameters()),
        "init_state_sha256": h.hexdigest(),
        "direct_vs_a2_init_max_abs_diff": max_diff,
        "direct_visit_distances": sorted(d_dist),
        "a2_visit_distances": sorted(a2_dist),
    }
    del m, m_a2
    return sd, meta


def chunked_masked_ce(
    hidden_bf16: torch.Tensor,
    norm_gain: torch.Tensor,
    lm_head_w: torch.Tensor,
    eps: float,
    targets: torch.Tensor,
    tmask: torch.Tensor,
    *,
    chunk_tokens: int = 512,
) -> tuple[torch.Tensor, int]:
    """Exact masked cross-entropy computed in sequence chunks to cap logits VRAM well below 500 MB."""
    b, t, d = hidden_bf16.shape
    total_loss = torch.zeros((), dtype=torch.float32, device=hidden_bf16.device)
    total_tok = 0
    for s in range(0, t, chunk_tokens):
        e = min(t, s + chunk_tokens)
        mc = tmask[:, s:e]
        nt = int(mc.sum().item())
        if nt == 0:
            continue
        hc = hidden_bf16[:, s:e, :]
        xf = hc.float()
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        zc = ((xf * r) * norm_gain.float()).to(torch.bfloat16)
        lc = F.linear(zc, lm_head_w).float()
        tc = targets[:, s:e]
        total_loss = total_loss + F.cross_entropy(lc[mc], tc[mc], reduction="sum")
        total_tok += nt
    return total_loss, total_tok


@torch.no_grad()
def eval_val_mix(
    model: SharedCoreBabyGoblin,
    val_ids: np.ndarray,
    val_mask: np.ndarray,
    tok,
    device: torch.device,
    *,
    batch_size: int = 1,
) -> dict[str, Any]:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    tot_bytes = 0
    n = val_ids.shape[0]
    for i in range(0, n, batch_size):
        b_ids = torch.tensor(val_ids[i:i + batch_size].astype(np.int64), dtype=torch.long, device=device)
        b_msk = torch.tensor(val_mask[i:i + batch_size], dtype=torch.bool, device=device)
        h, _ = model.forward_hidden(b_ids, grad_ckpt=False)
        lsum, nt = chunked_masked_ce(
            h[:, :-1, :], model.norm, model.embed_tokens.weight, model.eps,
            b_ids[:, 1:], b_msk[:, 1:], chunk_tokens=512,
        )
        if nt == 0:
            continue
        tot_loss += float(lsum.detach().cpu())
        tot_tok += nt
        for ri in range(b_ids.shape[0]):
            tids = b_ids[ri, 1:][b_msk[ri, 1:]].detach().cpu().tolist()
            if tids:
                tot_bytes += len(tok.decode(tids, skip_special_tokens=False).encode("utf-8"))
    nll = tot_loss / max(1, tot_tok)
    return {
        "packs": int(n),
        "sup_tokens": int(tot_tok),
        "utf8_target_bytes": int(tot_bytes),
        "nll_nats": round(nll, 6),
        "nats_per_byte": round(tot_loss / max(1, tot_bytes), 6),
        "ppl": round(math.exp(min(nll, 20.0)), 4),
    }


def pretrain_one(
    arch: str,
    seed: int,
    init_sd: dict[str, torch.Tensor],
    arrays: dict[str, np.ndarray],
    tok,
    device: torch.device,
    *,
    lr: float = 6.0e-4,
    min_lr_frac: float = 0.10,
    warmup_frac: float = 0.05,
    weight_decay: float = 0.10,
    micro_bs: int = 2,
    grad_accum: int = 16,
    max_steps: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    import bitsandbytes as bnb

    model = SharedCoreBabyGoblin(STEP0_CFG, arch=arch)
    model.load_state_dict(init_sd, strict=True)
    model.to(device)
    assert visit_distances(model.order) == ({10} if arch == "direct" else {5})

    decay_ps, nodecay_ps = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed_tokens" not in name:
            decay_ps.append(p)
        else:
            nodecay_ps.append(p)
    opt = bnb.optim.AdamW8bit(
        [
            {"params": decay_ps, "weight_decay": weight_decay, "lr": lr},
            {"params": nodecay_ps, "weight_decay": 0.0, "lr": lr},
        ],
        betas=(0.9, 0.95),
    )

    tr_ids = arrays["train_ids"]
    tr_msk = arrays["train_mask"]
    va_ids = arrays["val_ids"]
    va_msk = arrays["val_mask"]
    n_packs = tr_ids.shape[0]
    eff_bs = micro_bs * grad_accum

    # Identical pack permutation within each seed pair
    rng = random.Random(seed + 17)
    perm = list(range(n_packs))
    rng.shuffle(perm)
    total_steps = n_packs // eff_bs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    perm_sha = sha256_bytes(np.asarray(perm[: total_steps * eff_bs], dtype=np.int32).tobytes())

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    loss_curve: list[dict[str, float]] = []
    tot_positions = 0
    tot_labels = 0
    trainable = decay_ps + nodecay_ps

    # Record step-0 baseline val_10m_mix before update 1
    val0 = eval_val_mix(model, va_ids, va_msk, tok, device, batch_size=1)
    model.train()
    loss_curve.append({"step": 0, "val_nll": val0["nll_nats"], "val_nats_per_byte": val0["nats_per_byte"]})
    torch.cuda.empty_cache()

    mid_step = max(1, total_steps // 2)
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr_cur = lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr_cur = lr * (min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        opt.zero_grad(set_to_none=True)
        step_base = (step - 1) * eff_bs
        # Exact token-weighted loss sum over full effective batch (no microbatch size bias!)
        batch_idxs = perm[step_base: step_base + eff_bs]
        batch_active = int(tr_msk[batch_idxs, 1:].sum())
        if batch_active == 0:
            continue
        inv_tok = 1.0 / float(batch_active)
        step_loss_sum = 0.0

        for ai in range(grad_accum):
            mb_idxs = batch_idxs[ai * micro_bs: (ai + 1) * micro_bs]
            b_ids = torch.tensor(tr_ids[mb_idxs].astype(np.int64), dtype=torch.long, device=device)
            b_msk = torch.tensor(tr_msk[mb_idxs], dtype=torch.bool, device=device)
            h, _ = model.forward_hidden(b_ids, grad_ckpt=True)
            # Chunked CE over sequence dim avoids allocating full [B, T, 49152] fp32 logits
            lsum, nt = chunked_masked_ce(
                h[:, :-1, :], model.norm, model.embed_tokens.weight, model.eps,
                b_ids[:, 1:], b_msk[:, 1:], chunk_tokens=512,
            )
            if nt > 0:
                (lsum * inv_tok).backward()
                step_loss_sum += float(lsum.detach().cpu())
            tot_positions += int(b_ids.numel())
            tot_labels += nt

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 25 == 0 or step == total_steps:
            step_nll = step_loss_sum / max(1, batch_active)
            print(
                f"  [pretrain {arch} s={seed}] step {step}/{total_steps} "
                f"loss={step_nll:.4f} lr={lr_cur:.2e} tok/s={tot_positions / max(1e-3, time.monotonic() - t0):.0f}",
                flush=True,
            )
            loss_curve.append({"step": step, "train_nll": round(step_nll, 5), "lr": round(lr_cur, 8)})

        if step == mid_step:
            vm = eval_val_mix(model, va_ids, va_msk, tok, device, batch_size=1)
            loss_curve.append({"step": step, "val_nll": vm["nll_nats"], "val_nats_per_byte": vm["nats_per_byte"]})
            model.train()
            torch.cuda.empty_cache()

    train_wall_s = round(time.monotonic() - t0, 2)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)

    # Raw pretrained checkpoint evals
    torch.cuda.empty_cache()
    val_final = eval_val_mix(model, va_ids, va_msk, tok, device, batch_size=1)
    torch.cuda.empty_cache()
    ret_cd = eval_npz_split(model, DATA_DIR / "exp1_retention_cooldown.npz", tok, device, batch_size=1, max_packs=16)
    torch.cuda.empty_cache()
    ret_dp = score_exact_dev_panel(model, tok, device, max_records_per_lane=24)
    torch.cuda.empty_cache()
    bm = score_blimp_ewok(model, tok, DATA_DIR / "babylm_blimp_ewok.json", device)
    dg = score_dev_gb(model, tok, DATA_DIR / "dev_gb_pairs.json", device)
    pr = score_procedural(model, tok, DATA_DIR / "procedural_state_items.json", device)
    torch.cuda.empty_cache()
    shifted = score_shifted_loop_depths(model, arch, tok, device, depths=(1, 2, 3))
    torch.cuda.empty_cache()
    peak_res_gb = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)

    trained_sd = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    receipt = {
        "arch": arch,
        "seed": seed,
        "visit_distances": sorted(visit_distances(model.order)),
        "steps": total_steps,
        "eff_batch_packs": eff_bs,
        "eff_batch_tokens": eff_bs * SEQ_LEN,
        "packed_positions": tot_positions,
        "active_labels": tot_labels,
        "perm_sha256": perm_sha,
        "lr": lr,
        "min_lr_frac": min_lr_frac,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "train_wall_s": train_wall_s,
        "positions_per_s": round(tot_positions / max(1e-3, train_wall_s), 1),
        "peak_alloc_gb": peak_alloc_gb,
        "peak_reserved_with_eval_gb": peak_res_gb,
        "loss_curve": loss_curve,
        "raw_eval": {
            "val_10m_mix": val_final,
            "retention_cooldown": ret_cd,
            "retention_dev_panel": ret_dp,
            "babylm": bm,
            "dev_gb": dg,
            "procedural_state": pr,
            "shifted_depths": shifted,
        },
    }
    print(
        f"  [DONE pretrain {arch} s={seed}] val_nB={val_final['nats_per_byte']:.4f} "
        f"dp_nB={ret_dp.get('overall_nats_per_byte')} ret_cd={ret_cd['nats_per_byte']:.4f} "
        f"blimp={bm['blimp']['acc']:.4f} peak_res={peak_res_gb:.2f}GB ({train_wall_s:.1f}s)",
        flush=True,
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return trained_sd, receipt


def run_posttrain_arm(
    base_sd: dict[str, torch.Tensor],
    arch: str,
    arm: str,
    pretrain_seed: int,
    fit_items: list,
    dev_items: list,
    arrays: dict[str, np.ndarray],
    tok,
    device: torch.device,
    *,
    base_lr: float = 3.0e-4,
    epochs: int = 3,
    batch_size: int = 8,
    traj_lambda: float = 0.05,
    post_seed: int = 20261223,
) -> dict[str, Any]:
    """Identical uniform_base / traj_all LoRA post-training recipe matching run_paired_seed_confirm.py."""
    import bitsandbytes as bnb

    t0 = time.monotonic()
    model = SharedCoreBabyGoblin(STEP0_CFG, arch=arch)
    model.load_state_dict(base_sd, strict=True)
    model.to(device)

    rank_map = {b: 24 for b in range(14)}
    by_blk, n_lora = apply_custom_rank_lora(model, rank_map, alpha_mult=2.0, seed=post_seed)

    emb_param = model.embed_tokens.weight
    emb_param.requires_grad_(True)
    special_ids = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=device)
    row_mask[special_ids] = 1.0
    hook_handle = emb_param.register_hook(lambda g: g * row_mask)

    param_groups = [{"params": [emb_param], "lr": 1.0e-3, "weight_decay": 0.0, "base_lr": 1.0e-3}]
    trainable = [emb_param]
    for bid in range(14):
        param_groups.append({"params": by_blk[bid], "lr": base_lr, "weight_decay": 0.01, "base_lr": base_lr})
        trainable.extend(by_blk[bid])

    opt = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95))

    traj_blocks = list(range(1, 11)) if arm == "traj_all" else []
    pos_map: dict[int, list[int]] = {}
    for vi, bid in enumerate(model.order):
        if 1 <= bid <= 10:
            pos_map.setdefault(bid, []).append(vi)
    traj_visits = sorted({vi for b in traj_blocks for vi in pos_map[b]}) if traj_blocks else []
    init_traj: dict[int, dict[int, torch.Tensor]] = {}
    if traj_visits:
        model.eval()
        with torch.no_grad():
            for idx, it in enumerate(fit_items):
                p_ids = tok(it.prompt, add_special_tokens=False)["input_ids"]
                inp = torch.tensor(p_ids, dtype=torch.long, device=device)[None]
                _, cap = model(inp, grad_ckpt=False, collect_visits=traj_visits)
                init_traj[idx] = {v: cap[v][0, -1, :].detach().to(torch.bfloat16).cpu() for v in traj_visits}

    rng = random.Random(post_seed)
    order_all = []
    for _ in range(epochs):
        idxs = list(range(len(fit_items)))
        rng.shuffle(idxs)
        order_all.extend(idxs)
    steps = [order_all[i:i + batch_size] for i in range(0, len(order_all), batch_size)]
    total_steps = len(steps)

    model.train()
    ce_hist, traj_hist = [], []
    torch.cuda.reset_peak_memory_stats(device)
    for si, idxs in enumerate(steps, 1):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (si - 1) / max(1, total_steps - 1)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult
        opt.zero_grad(set_to_none=True)

        batch_ce_val = 0.0
        batch_tr_val = 0.0
        inv_bs = 1.0 / len(idxs)
        for k in idxs:
            it = fit_items[k]
            p_ids = tok(it.prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(it.gold_json + "<|im_end|>", add_special_tokens=False)["input_ids"]
            full = torch.tensor(p_ids + c_ids, dtype=torch.long, device=device)[None]
            lg, cap = model(full, grad_ckpt=True, collect_visits=traj_visits if traj_visits else None)
            p_len = len(p_ids)
            ce_i = F.cross_entropy(lg[0, p_len - 1:-1, :].float(), full[0, p_len:], reduction="mean")
            loss_i = ce_i
            batch_ce_val += float(ce_i.detach().cpu()) * inv_bs
            if traj_visits:
                tr_i = torch.zeros((), dtype=torch.float32, device=device)
                for v in traj_visits:
                    ref_h = init_traj[k][v].to(device, dtype=torch.float32)
                    cur_h = cap[v][0, p_len - 1, :].float()
                    tr_i = tr_i + (1.0 - F.cosine_similarity(cur_h[None], ref_h[None]).squeeze()) / len(traj_visits)
                loss_i = loss_i + traj_lambda * tr_i
                batch_tr_val += float(tr_i.detach().cpu()) * inv_bs
            (loss_i * inv_bs).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        ce_hist.append(batch_ce_val)
        if traj_visits:
            traj_hist.append(batch_tr_val)

    train_wall_s = round(time.monotonic() - t0, 2)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    hook_handle.remove()

    # Eval on ALL developmental axes
    torch.cuda.empty_cache()
    dev_bpd = eval_bpd_suite_diagnostics(model, dev_items, tok, device, do_greedy=True, max_new_tokens=20, collect_floodgates=True, batch_greedy=8)
    dev_bpd.pop("_per_item_em", None)
    torch.cuda.empty_cache()
    val_mix = eval_val_mix(model, arrays["val_ids"], arrays["val_mask"], tok, device, batch_size=1)
    torch.cuda.empty_cache()
    ret_cd = eval_npz_split(model, DATA_DIR / "exp1_retention_cooldown.npz", tok, device, batch_size=1, max_packs=16)
    torch.cuda.empty_cache()
    ret_dp = score_exact_dev_panel(model, tok, device, max_records_per_lane=24)
    torch.cuda.empty_cache()
    bm = score_blimp_ewok(model, tok, DATA_DIR / "babylm_blimp_ewok.json", device)
    dg = score_dev_gb(model, tok, DATA_DIR / "dev_gb_pairs.json", device)
    pr = score_procedural(model, tok, DATA_DIR / "procedural_state_items.json", device)
    torch.cuda.empty_cache()
    peak_res_gb = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)

    res = {
        "arch": arch,
        "arm": arm,
        "pretrain_seed": pretrain_seed,
        "post_seed": post_seed,
        "n_lora_params": n_lora,
        "traj_blocks": traj_blocks,
        "ce_first10": round(float(np.mean(ce_hist[:10])), 5),
        "ce_last10": round(float(np.mean(ce_hist[-10:])), 5),
        "traj_last10": round(float(np.mean(traj_hist[-10:])), 5) if traj_hist else 0.0,
        "train_wall_s": train_wall_s,
        "peak_alloc_gb": peak_alloc_gb,
        "peak_reserved_with_eval_gb": peak_res_gb,
        "bpd_dev_select": dev_bpd,
        "val_10m_mix": val_mix,
        "retention_cooldown": ret_cd,
        "retention_dev_panel": ret_dp,
        "babylm": bm,
        "dev_gb": dg,
        "procedural_state": pr,
    }
    print(
        f"  [post {arch}/{arm} s={pretrain_seed}] ce={res['ce_first10']:.3f}->{res['ce_last10']:.3f} "
        f"em={dev_bpd['greedy']['exact_match']:.3f} schema={dev_bpd['greedy']['json_schema_validity']:.3f} "
        f"val_nB={val_mix['nats_per_byte']:.4f} dp_nB={ret_dp.get('overall_nats_per_byte')} "
        f"blimp={bm['blimp']['acc']:.4f} peak_res={peak_res_gb:.2f}GB ({train_wall_s:.1f}s)",
        flush=True,
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _paired_stats(xs: list[float]) -> dict[str, Any]:
    from scipy import stats

    n = len(xs)
    mean = float(np.mean(xs))
    std = float(np.std(xs, ddof=1)) if n > 1 else 0.0
    p_val = None
    if n >= 2:
        if std == 0.0:
            p_val = 1.0 if mean == 0.0 else 0.0
        else:
            p_val = float(stats.ttest_1samp(xs, 0.0).pvalue)
    return {
        "n": n,
        "mean": round(mean, 5),
        "std": round(std, 5),
        "wins_pos": sum(1 for x in xs if x > 0),
        "wins_neg": sum(1 for x in xs if x < 0),
        "ties": sum(1 for x in xs if x == 0),
        "p_two_sided": round(p_val, 6) if p_val is not None else None,
    }


def summarize_step0(all_runs: dict[tuple[int, str], dict[str, Any]], seeds: list[int], manifest: dict[str, Any]) -> dict[str, Any]:
    def extract_post(arm_rec: dict[str, Any]) -> dict[str, float]:
        bd = arm_rec["bpd_dev_select"]
        fam = bd["greedy"]["by_family_em"]
        fg = bd.get("floodgates_readonly", {}).get("strata", {}).get("non_arithmetic", {}).get("mean_cross_visit_cos", float("nan"))
        return {
            "em": float(bd["greedy"]["exact_match"]),
            "schema": float(bd["greedy"]["json_schema_validity"]),
            "fc_acc": float(bd["forced_choice_acc"]),
            "dec_nll": float(bd["decision_answer_only_nll"]),
            "margin": float(bd["pref_margin_mean"]),
            "strict_json_em": float(fam["strict_json_selection"]),
            "dep_graph_em": float(fam["dependency_graph_reasoning"]),
            "state_em": float(fam["state_tracking_counterfactual"]),
            "stale_em": float(fam["evidence_staleness_custody"]),
            "alloc_em": float(fam["allocation_feasibility"]),
            "val_10m_nB": float(arm_rec["val_10m_mix"]["nats_per_byte"]),
            "dp_nB": float(arm_rec["retention_dev_panel"]["overall_nats_per_byte"]),
            "ret_cd_nB": float(arm_rec["retention_cooldown"]["nats_per_byte"]),
            "blimp": float(arm_rec["babylm"]["blimp"]["acc"]),
            "proc_fc": float(arm_rec["procedural_state"]["forced_choice_acc"]),
            "dev_gb_triple": float(arm_rec["dev_gb"]["strict_triple_acc"]),
            "fg_cos": float(fg),
        }

    def extract_raw(rec: dict[str, Any]) -> dict[str, float]:
        re = rec["pretrain"]["raw_eval"]
        sh = re["shifted_depths"]
        return {
            "val_10m_nB": float(re["val_10m_mix"]["nats_per_byte"]),
            "dp_nB": float(re["retention_dev_panel"]["overall_nats_per_byte"]),
            "ret_cd_nB": float(re["retention_cooldown"]["nats_per_byte"]),
            "blimp": float(re["babylm"]["blimp"]["acc"]),
            "proc_fc": float(re["procedural_state"]["forced_choice_acc"]),
            "dev_gb_triple": float(re["dev_gb"]["strict_triple_acc"]),
            "shift_k1_dp": float(sh["k1"]["dev_panel_nats_per_byte"]),
            "shift_k2_dp": float(sh["k2"]["dev_panel_nats_per_byte"]),
            "shift_k3_dp": float(sh["k3"]["dev_panel_nats_per_byte"]),
        }

    out: dict[str, Any] = {
        "schema": "bg_step0_repl.summary.v1",
        "experiment_id": "BG-STEP0-REPL-01",
        "scale_disclosure": {
            "hidden_size": STEP0_CFG["hidden_size"],
            "intermediate_size": STEP0_CFG["intermediate_size"],
            "num_attention_heads": STEP0_CFG["num_attention_heads"],
            "num_key_value_heads": STEP0_CFG["num_key_value_heads"],
            "physical_blocks": 14,
            "executed_visits": 24,
            "train_positions": manifest["train_positions"],
            "train_active_labels": manifest["train_active_labels"],
            "note": "Scaled-width step-0 replication (d=512, ~82.5M unique params, 10M-token mix). Not a full 1B/100M rerun.",
        },
        "completed_runs": len(all_runs),
        "target_runs": len(seeds) * 2,
        "contrasts": {},
    }

    paired_seeds = [s for s in seeds if (s, "direct") in all_runs and (s, "a2") in all_runs]
    if paired_seeds:
        raw_metrics = list(extract_raw(all_runs[(paired_seeds[0], "direct")]).keys())
        out["contrasts"]["raw_a2_minus_direct"] = {
            m: _paired_stats([extract_raw(all_runs[(s, "a2")])[m] - extract_raw(all_runs[(s, "direct")])[m] for s in paired_seeds])
            for m in raw_metrics
        }
        post_metrics = list(extract_post(all_runs[(paired_seeds[0], "direct")]["post"]["uniform_base"]).keys())
        for arch in ("direct", "a2"):
            arch_seeds = [s for s in seeds if (s, arch) in all_runs]
            out["contrasts"][f"traj_all_minus_uniform__{arch}"] = {
                m: _paired_stats([
                    extract_post(all_runs[(s, arch)]["post"]["traj_all"])[m]
                    - extract_post(all_runs[(s, arch)]["post"]["uniform_base"])[m]
                    for s in arch_seeds
                ])
                for m in post_metrics
            }
        for arm in ("uniform_base", "traj_all"):
            out["contrasts"][f"a2_minus_direct__{arm}"] = {
                m: _paired_stats([
                    extract_post(all_runs[(s, "a2")]["post"][arm])[m]
                    - extract_post(all_runs[(s, "direct")]["post"][arm])[m]
                    for s in paired_seeds
                ])
                for m in post_metrics
            }
    return out


def selftest_cpu(mix_dir: Path, pack_dir: Path) -> None:
    print("=== BG-STEP0-REPL-01 CPU SELFTEST ===", flush=True)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(mix_dir / "general" / "tokenizer.json"))
    print(f"Tokenizer vocab_size={tok.vocab_size}, im_end={tok.convert_tokens_to_ids('<|im_end|>')}, ids_012={[tok.decode([i]) for i in (0, 1, 2)]}", flush=True)
    arrays, manifest = build_or_load_packs(mix_dir, pack_dir)
    print(
        f"Packs built: train={arrays['train_ids'].shape} ({manifest['train_active_labels']:,} labels), "
        f"val={arrays['val_ids'].shape} ({manifest['val_active_labels']:,} labels), "
        f"id_range={manifest['token_id_range']}",
        flush=True,
    )
    _, meta = init_step0_pair(STEP0_CFG, DEFAULT_SEEDS[0])
    print("Init parity:", json.dumps(meta, indent=2), flush=True)

    # Check forward shape & chunked CE exactness vs full CE on tiny CPU batch
    m = SharedCoreBabyGoblin(STEP0_CFG, arch="a2")
    x = torch.tensor(arrays["val_ids"][:1, :64].astype(np.int64), dtype=torch.long)
    mk = torch.tensor(arrays["val_mask"][:1, :64], dtype=torch.bool)
    with torch.no_grad():
        lg, _ = m(x, grad_ckpt=False)
        ref = float(F.cross_entropy(lg[:, :-1, :].float()[mk[:, 1:]], x[:, 1:][mk[:, 1:]], reduction="sum"))
        h, _ = m.forward_hidden(x, grad_ckpt=False)
        chk, nt = chunked_masked_ce(h[:, :-1, :], m.norm, m.embed_tokens.weight, m.eps, x[:, 1:], mk[:, 1:], chunk_tokens=17)
    diff = abs(ref - float(chk))
    print(f"Chunked CE exactness check: ref={ref:.6f} chunked={float(chk):.6f} diff={diff:.2e} nt={nt}", flush=True)
    assert diff < 1e-3, f"Chunked CE mismatch: {diff}"
    print("CPU SELFTEST PASSED!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mix-dir", type=Path, default=MIX_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--micro-bs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=6.0e-4)
    p.add_argument("--max-steps", type=int, default=None, help="Optional cap for fast smoke tests")
    p.add_argument("--selftest-cpu", action="store_true")
    args = p.parse_args()

    pack_dir = args.out_dir / "packs"
    if args.selftest_cpu:
        selftest_cpu(args.mix_dir, pack_dir)
        return

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.mix_dir / "general" / "tokenizer.json"))
    arrays, manifest = build_or_load_packs(args.mix_dir, pack_dir)
    fit_items = generate_bg_split("bg_fit_atlas", allow_sealed=False, items_per_family=1)
    dev_items = generate_bg_split("bg_dev_select", allow_sealed=False, items_per_family=1)

    print(
        f"=== BG-STEP0-REPL-01 | seeds={seeds} | d={STEP0_CFG['hidden_size']} ff={STEP0_CFG['intermediate_size']} "
        f"| train={manifest['train_positions']:,} pos ({manifest['train_active_labels']:,} labels) "
        f"| micro_bs={args.micro_bs} accum={args.grad_accum} ===",
        flush=True,
    )
    print("Seals intact: bg_confirm_local SEALED, GRPO NOT launched.", flush=True)

    all_runs: dict[tuple[int, str], dict[str, Any]] = {}
    for si, seed in enumerate(seeds):
        # Balanced run order: Direct first on odd index 0 (seed 20270101), A2 first on even index 1, etc.
        arch_order = ("direct", "a2") if (seed % 2 == 1) else ("a2", "direct")
        init_sd, init_meta = init_step0_pair(STEP0_CFG, seed)

        for arch in arch_order:
            run_p = args.out_dir / f"step0_{arch}_s{seed}.json"
            if run_p.is_file():
                print(f"  [skip] {run_p.name}", flush=True)
                all_runs[(seed, arch)] = json.loads(run_p.read_text(encoding="utf-8"))
                continue

            tmp_ckpt = args.out_dir / f"_tmp_{arch}_s{seed}.pt"
            tmp_meta = args.out_dir / f"_tmp_{arch}_s{seed}_pretrain.json"
            if tmp_ckpt.is_file() and tmp_meta.is_file():
                print(f"  [resume pretrain] {tmp_ckpt.name}", flush=True)
                trained_sd = torch.load(tmp_ckpt, map_location="cpu")
                pre_rec = json.loads(tmp_meta.read_text(encoding="utf-8"))
            else:
                trained_sd, pre_rec = pretrain_one(
                    arch, seed, init_sd, arrays, tok, dev,
                    lr=args.lr, micro_bs=args.micro_bs, grad_accum=args.grad_accum,
                    max_steps=args.max_steps,
                )
                torch.save(trained_sd, tmp_ckpt)
                tmp_meta.write_text(json.dumps(pre_rec, indent=2), encoding="utf-8")

            post_res: dict[str, Any] = {}
            for arm in ("uniform_base", "traj_all"):
                arm_p = args.out_dir / f"_tmp_{arch}_s{seed}_{arm}.json"
                if arm_p.is_file():
                    post_res[arm] = json.loads(arm_p.read_text(encoding="utf-8"))
                    continue
                r = run_posttrain_arm(
                    trained_sd, arch, arm, seed, fit_items, dev_items, arrays, tok, dev,
                )
                arm_p.write_text(json.dumps(r, indent=2), encoding="utf-8")
                post_res[arm] = r

            full_rec = {
                "experiment_id": "BG-STEP0-REPL-01",
                "seed": seed,
                "arch": arch,
                "arch_order_in_pair": list(arch_order),
                "init_meta": init_meta,
                "pack_manifest_sha256": manifest["train_ids_sha256"],
                "pretrain": pre_rec,
                "post": post_res,
            }
            run_p.write_text(json.dumps(full_rec, indent=2), encoding="utf-8")
            all_runs[(seed, arch)] = full_rec

            # Clean up temp 165 MB checkpoint immediately to keep C: spacious
            for tp in (tmp_ckpt, tmp_meta, args.out_dir / f"_tmp_{arch}_s{seed}_uniform_base.json", args.out_dir / f"_tmp_{arch}_s{seed}_traj_all.json"):
                if tp.exists():
                    tp.unlink()
            del trained_sd
            gc.collect()
            (args.out_dir / "summary_step0_n3.json").write_text(
                json.dumps(summarize_step0(all_runs, seeds, manifest), indent=2), encoding="utf-8"
            )
        del init_sd
        gc.collect()

    summ = summarize_step0(all_runs, seeds, manifest)
    (args.out_dir / "summary_step0_n3.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved {args.out_dir / 'summary_step0_n3.json'} ({summ['completed_runs']}/{summ['target_runs']} runs)", flush=True)


if __name__ == "__main__":
    main()
