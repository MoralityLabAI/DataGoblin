"""End-to-end 7-arm Paired Multi-Seed Runner for the Nested Meta-Coda 100M Tournament.

Arms (all 14 unique blocks, 24 logical visits, exact same initial weights per seed):
  1. direct                  P1(A5B5)^2Y2D1         ordinary CE
  2. a2                      P1A5^2B5^2Y2D1         ordinary CE
  3. flat_matched            P1A2^4B3^2M1^2C7       ordinary CE (exact matched parameter ownership & visits)
  4. nested_ce               P1((A2)^2B3M1)^2C7     ordinary CE
  5. nested_generic_aux      P1((A2)^2B3M1)^2C7     generic uniform stage CE (matched lambda_aux)
  6. nested_bpd_metacoda     P1((A2)^2B3M1)^2C7     BPD visit credit + explicit observable M1 summary
  7. nested_shuffled_credit  P1((A2)^2B3M1)^2C7     wrong-visit / shuffled-credit control (exact same aux budget)

Supports three clean data modes:
  - `smoke`:       fast deterministic synthetic corpus + byte-256 encoder (CPU or GPU verification)
  - `zip10m`:      pinned `Aleph-10M-replacement-v2.zip` (10M positions, SmolLM2 49,152 tokenizer)
  - `stage100m`:   pinned `AlephFunk/aleph-10b-stage-100m-v1` (100M positions, SmolLM2 49,152 tokenizer)

Always records exact monotonic wall time, peak memory, GPU contention telemetry, active FLOPs,
schedule trace SHA-256, aux-loss budget parity, pre-SFT & post-SFT 6-axis metrics, depth-shift
checks (k_outer in {1,2,3,4}, k_inner in {1,2,3}), observable M1 meta-coda calibration, and
EvalMath preflight planning receipts on `nmc_dev_pilot` (strictly preserving `nmc_confirm_sealed`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_benchmarks import (  # noqa: E402
    TextEncoder,
    build_text_encoder,
    evaluate_metacoda_and_floodgates,
    generate_dev_reasoning_triples,
    generate_minimal_pairs,
    generate_state_tracking_triples,
    run_depth_shift_checks,
    score_counterfactual_triples,
    score_dev_panel_4lane,
    score_minimal_pairs,
    score_token_batches_likelihood,
)
from evalmath_gates import (  # noqa: E402
    PREDECLARED_EFFECT_FLOORS,
    PREDECLARED_SECONDARY_MARGINS,
    build_preflight_manifest,
    run_evalmath_preflight,
)
from lsa_schedules import (  # noqa: E402
    ARM_NAMES,
    assert_and_trace,
    get_arm_spec,
)
from model_nested import (  # noqa: E402
    build_arm_model,
    estimate_active_flops_per_token,
    get_preset,
    init_shared_backbone_state,
)
from supervision_bpd import (  # noqa: E402
    DEFAULT_ALPHA_OBS,
    DEFAULT_LAMBDA_AUX,
    DEFAULT_META_OBS_GAIN,
    BPDVisitCreditTracker,
    compute_arm_loss,
    fit_sft_bpd_atlas,
)

SMOLLM2_TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def _gpu_telemetry(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": str(device), "gpu_contention_detected": False}
    info: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device),
        "gpu_contention_detected": False,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,power.draw,power.limit,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        mem_used = float(parts[0])
        info.update({
            "nvml_mem_used_mib": mem_used,
            "nvml_mem_total_mib": float(parts[1]),
            "nvml_power_draw_w": float(parts[2]),
            "nvml_power_limit_w": float(parts[3]),
            "nvml_util_pct": float(parts[4]),
            "gpu_contention_detected": mem_used > 1024.0,
        })
    except Exception as exc:
        info["nvml_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _build_smoke_corpus(
    enc: TextEncoder,
    *,
    n_pretrain_steps: int,
    batch_size: int,
    seq_len: int,
    corpus_seed: int = 20261223,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor, int]], str]:
    """Deterministic ordered pretraining + held-out retention stream for smoke/CPU verification."""
    rng = random.Random(corpus_seed)
    # Build rich structured text containing algorithmic state transitions, prose, and counterfactual patterns
    templates = [
        "S3 machine Start={s0}. Ops={o1} {o2} {o3}. State progression tracks permutation parity cleanly.\n",
        "Graph map: N0-east->N1, N1-east->N2, N2-west->N0. Start N{s0}. Step {o1} moves along edge.\n",
        "Iter mod 7: Init x={x0}. Apply x=({a}*x+{b})%7 then check residue {r}.\n",
        "Memo Alpha is {d1} days old and active; Memo Beta is {d2} days old. Select newest active memo.\n",
        "The engineers near the river were verifying the formal proof while the analyst checked the ledger.\n",
    ]
    ops = ("R", "S", "T")

    def sample_ids(target_tokens: int) -> tuple[list[int], int]:
        buf: list[int] = []
        tot_bytes = 0
        while len(buf) < target_tokens:
            tpl = rng.choice(templates)
            txt = tpl.format(
                s0=rng.randrange(6),
                o1=rng.choice(ops),
                o2=rng.choice(ops),
                o3=rng.choice(ops),
                x0=rng.randrange(7),
                a=rng.randint(1, 6),
                b=rng.randrange(7),
                r=rng.randrange(7),
                d1=rng.randint(1, 5),
                d2=rng.randint(8, 20),
            )
            tot_bytes += len(txt.encode("utf-8"))
            buf.extend(enc.encode(txt))
        return buf[:target_tokens], tot_bytes

    train_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    h = hashlib.sha256()
    for _ in range(n_pretrain_steps):
        xs, ys = [], []
        for _ in range(batch_size):
            seq, _ = sample_ids(seq_len + 1)
            x = torch.tensor(seq[:-1], dtype=torch.long)
            y = torch.tensor(seq[1:], dtype=torch.long)
            xs.append(x)
            ys.append(y)
            h.update(x.numpy().tobytes())
        train_batches.append((torch.stack(xs, dim=0), torch.stack(ys, dim=0)))

    # Disjoint held-out retention stream (seeded independently)
    ret_rng = random.Random(corpus_seed + 99991)
    ret_batches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for _ in range(6):
        xs, ys = [], []
        b_bytes = 0
        for _ in range(batch_size):
            buf: list[int] = []
            while len(buf) < seq_len + 1:
                txt = (
                    f"Heldout record {ret_rng.randint(100, 999)}: "
                    f"Start={ret_rng.randrange(6)} Ops={ret_rng.choice(ops)} {ret_rng.choice(ops)} "
                    f"Budget {ret_rng.randint(5, 25)} GB verified.\n"
                )
                buf.extend(enc.encode(txt))
            seq = buf[: seq_len + 1]
            b_bytes += len(enc.decode(seq[1:]).encode("utf-8"))
            xs.append(torch.tensor(seq[:-1], dtype=torch.long))
            ys.append(torch.tensor(seq[1:], dtype=torch.long))
        ret_batches.append((torch.stack(xs, dim=0), torch.stack(ys, dim=0), b_bytes))

    return train_batches, ret_batches, h.hexdigest()


def _load_zip10m_batches(
    zip_path: Path,
    enc: TextEncoder,
    *,
    max_tokens: int,
    batch_size: int,
    seq_len: int,
    reserve_retention: bool = True,
    cache_path: Path | None = None,
    corpus_seed: int = 20261223,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor, int]], str]:
    """Load exact ordered packs from pinned Aleph-10M-replacement-v2.zip (verified tokenizer + REPLAY SHA)."""
    if enc.tokenizer_sha256 != SMOLLM2_TOKENIZER_SHA256:
        raise ValueError(f"Expected pinned SmolLM2 tokenizer SHA {SMOLLM2_TOKENIZER_SHA256}, got {enc.tokenizer_sha256}")

    if cache_path is not None and cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached.get("max_tokens") == max_tokens
            and cached.get("batch_size") == batch_size
            and cached.get("seq_len") == seq_len
            and cached.get("reserve_retention") == reserve_retention
            and cached.get("corpus_seed") == corpus_seed
        ):
            print(f"[zip10m] loaded cached packs ({len(cached['train_batches'])} batches, sha={cached['corpus_sha'][:12]})", flush=True)
            return cached["train_batches"], cached["ret_batches"], cached["corpus_sha"]

    t0 = time.monotonic()
    rows: list[tuple[list[int], list[bool]]] = []
    tot_used = 0
    tot_targets = 0
    with zipfile.ZipFile(zip_path) as zf:
        index = json.loads(zf.read("index.json"))
        replay = json.loads(zf.read("REPLAY.json"))
        quotas = index["first_checkpoint"]
        for lane, limit in sorted(quotas.items()):
            lane_tok_sha = hashlib.sha256(zf.read(f"{lane}/tokenizer.json")).hexdigest()
            if lane_tok_sha != SMOLLM2_TOKENIZER_SHA256:
                raise ValueError(f"Lane {lane} tokenizer SHA mismatch: {lane_tok_sha}")
            used = 0
            lane_t = 0
            for line in zf.open(f"{lane}/rows.jsonl"):
                if used >= limit:
                    break
                r = json.loads(line)
                ids, mask = r["token_ids"], r["target_mask"]
                start = 0
                while start < len(ids) and used < limit:
                    n = min(len(ids) - start, 2048 - (used % 2048), limit - used)
                    seg_ids = ids[start: start + n]
                    seg_mask = list(mask[start: start + n])
                    if seg_mask:
                        seg_mask[0] = False
                    lane_t += sum(1 for m in seg_mask if m)
                    if len(seg_ids) >= 8:
                        rows.append((seg_ids, seg_mask))
                    used += n
                    start += n
            expected_lane = replay["lanes"][lane]
            if used != int(expected_lane["processed"]) or lane_t != int(expected_lane["targets"]):
                raise ValueError(f"Lane {lane} replay mismatch: ({used}, {lane_t}) != {expected_lane}")
            tot_used += used
            tot_targets += lane_t
    if tot_used != int(replay["full_positions"]) or tot_targets != int(replay["total_targets"]):
        raise ValueError(f"10M replay mismatch: ({tot_used}, {tot_targets})")

    rng = random.Random(corpus_seed)
    rng.shuffle(rows)

    if reserve_retention:
        n_ret = max(16, len(rows) // 20)
        ret_rows = rows[-n_ret:]
        train_rows = rows[:-n_ret]
    else:
        ret_rows = rows[-16:]
        train_rows = rows

    def pack_rows(src: list[tuple[list[int], list[bool]]], cap_tokens: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor, int]], str]:
        batches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        h = hashlib.sha256()
        cur_x: list[torch.Tensor] = []
        cur_y: list[torch.Tensor] = []
        cur_bytes = 0
        seen_toks = 0
        idx = 0
        while seen_toks < cap_tokens and idx < len(src):
            buf_ids: list[int] = []
            buf_tgt: list[int] = []
            while len(buf_ids) < seq_len and idx < len(src):
                r_ids, r_msk = src[idx]
                idx += 1
                if len(r_ids) < 2:
                    continue
                for k in range(len(r_ids) - 1):
                    if len(buf_ids) >= seq_len:
                        break
                    buf_ids.append(int(r_ids[k]))
                    buf_tgt.append(int(r_ids[k + 1]) if r_msk[k + 1] else -100)
            if len(buf_ids) < seq_len:
                pad_n = seq_len - len(buf_ids)
                buf_ids.extend([0] * pad_n)
                buf_tgt.extend([-100] * pad_n)
            tx = torch.tensor(buf_ids[:seq_len], dtype=torch.long)
            ty = torch.tensor(buf_tgt[:seq_len], dtype=torch.long)
            h.update(tx.numpy().tobytes())
            valid_tids = [t for t in buf_tgt[:seq_len] if t != -100]
            cur_bytes += len(enc.decode(valid_tids).encode("utf-8")) if valid_tids else 0
            cur_x.append(tx)
            cur_y.append(ty)
            seen_toks += seq_len
            if len(cur_x) == batch_size:
                batches.append((torch.stack(cur_x, dim=0), torch.stack(cur_y, dim=0), cur_bytes))
                cur_x, cur_y, cur_bytes = [], [], 0
        return batches, h.hexdigest()

    tr_full, corpus_sha = pack_rows(train_rows, max_tokens)
    ret_full, _ = pack_rows(ret_rows, min(max_tokens // 10, batch_size * seq_len * 8))
    train_batches = [(x, y) for x, y, _ in tr_full]
    print(
        f"[zip10m] verified 10M replay ({tot_used:,} pos / {tot_targets:,} tgt), "
        f"packed {len(train_batches)} microbatches in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "max_tokens": max_tokens,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "reserve_retention": reserve_retention,
                "corpus_seed": corpus_seed,
                "corpus_sha": corpus_sha,
                "train_batches": train_batches,
                "ret_batches": ret_full,
            },
            cache_path,
        )
    return train_batches, ret_full, corpus_sha


class PackedCorpusBatchSequence:
    """Memory-compact (~2.125 B/tok) sequence of pre-packed (x, y) microbatches decoded on the fly."""

    SENTINEL_IGNORE = 65535

    def __init__(
        self,
        input_ids: np.ndarray,
        mask_bits: np.ndarray,
        last_target: np.ndarray,
        *,
        batch_size: int,
    ) -> None:
        self.input_ids = np.ascontiguousarray(input_ids, dtype=np.uint16)
        self.mask_bits = np.ascontiguousarray(mask_bits, dtype=np.uint8)
        self.last_target = np.ascontiguousarray(last_target, dtype=np.uint16)
        self.batch_size = int(batch_size)
        self.seq_len = int(self.input_ids.shape[1])
        self.n_batches = int(self.input_ids.shape[0] // self.batch_size)

    def __len__(self) -> int:
        return self.n_batches

    def _decode_batch(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0:
            idx += self.n_batches
        if idx < 0 or idx >= self.n_batches:
            raise IndexError(idx)
        s = idx * self.batch_size
        e = s + self.batch_size
        x_np = self.input_ids[s:e].astype(np.int64)
        m_np = np.unpackbits(self.mask_bits[s:e], axis=1)[:, : self.seq_len].astype(bool)
        y_np = np.full((self.batch_size, self.seq_len), -100, dtype=np.int64)
        y_np[:, :-1] = np.where(m_np[:, :-1], x_np[:, 1:], -100)
        lt = self.last_target[s:e]
        last_valid = m_np[:, -1] & (lt != self.SENTINEL_IGNORE)
        if np.any(last_valid):
            y_np[last_valid, -1] = lt[last_valid].astype(np.int64)
        return torch.from_numpy(x_np), torch.from_numpy(y_np)

    def __getitem__(self, key: int | slice) -> Any:
        if isinstance(key, slice):
            return [self._decode_batch(i) for i in range(*key.indices(self.n_batches))]
        return self._decode_batch(int(key))


def _load_packed_corpus_npz(
    npz_path: Path,
    enc: TextEncoder,
    *,
    max_tokens: int,
    batch_size: int,
    seq_len: int,
    start_pack: int = 0,
    reserve_retention: bool = True,
) -> tuple[PackedCorpusBatchSequence, list[tuple[torch.Tensor, torch.Tensor, int]], str, dict[str, int]]:
    """Load pre-verified compact packed binary corpus (e.g. 60M Aleph-10M + stage_100m) with exact pack slicing."""
    t0 = time.monotonic()
    arr = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(arr["meta_json"].item()))
    expected_tok_sha = str(meta.get("tokenizer_sha256", SMOLLM2_TOKENIZER_SHA256))
    if enc.tokenizer_sha256 != expected_tok_sha:
        raise ValueError(f"Tokenizer SHA mismatch: encoder={enc.tokenizer_sha256} != corpus={expected_tok_sha}")
    input_ids = arr["input_ids"]
    mask_bits = arr["mask_bits"]
    last_target = arr["last_target"]
    if int(input_ids.shape[1]) != int(seq_len):
        raise ValueError(f"Packed corpus seq_len={input_ids.shape[1]} != requested seq_len={seq_len}")

    total_packs = int(input_ids.shape[0])
    start_pack = max(0, int(start_pack))
    end_pack = total_packs if max_tokens <= 0 else min(total_packs, int(max_tokens // seq_len))
    if end_pack <= start_pack:
        raise ValueError(f"Empty packed corpus slice: start_pack={start_pack} >= end_pack={end_pack}")

    avail = end_pack - start_pack
    if reserve_retention and avail > 32:
        ret_n = min(16, max(batch_size, avail // 50))
        tr_count = ((avail - ret_n) // batch_size) * batch_size
        ret_start = start_pack + tr_count
        ret_slice = slice(ret_start, ret_start + (ret_n // batch_size) * batch_size)
    else:
        tr_count = (avail // batch_size) * batch_size
        ret_end = start_pack + tr_count
        ret_slice = slice(max(start_pack, ret_end - batch_size * 4), ret_end)
    if tr_count < batch_size:
        raise ValueError(f"Packed corpus slice has too few packs ({avail}) for batch_size={batch_size}")

    tr_end = start_pack + tr_count
    tr_ids = np.ascontiguousarray(input_ids[start_pack:tr_end], dtype=np.uint16)
    tr_msk = np.ascontiguousarray(mask_bits[start_pack:tr_end], dtype=np.uint8)
    tr_lt = np.ascontiguousarray(last_target[start_pack:tr_end], dtype=np.uint16)

    h = hashlib.sha256()
    h.update(f"{start_pack}:{tr_end}:".encode("ascii"))
    h.update(tr_ids.tobytes())
    h.update(tr_msk.tobytes())
    h.update(tr_lt.tobytes())
    corpus_sha = h.hexdigest()

    train_seq = PackedCorpusBatchSequence(tr_ids, tr_msk, tr_lt, batch_size=batch_size)
    ret_seq = PackedCorpusBatchSequence(
        input_ids[ret_slice], mask_bits[ret_slice], last_target[ret_slice], batch_size=batch_size
    )
    ret_batches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for ri in range(len(ret_seq)):
        rx, ry = ret_seq[ri]
        valid_tids = [int(v) for v in ry.reshape(-1).tolist() if v != -100]
        n_bytes = len(enc.decode(valid_tids).encode("utf-8")) if valid_tids else 0
        ret_batches.append((rx, ry, n_bytes))

    slice_info = {
        "start_pack": start_pack,
        "end_pack": tr_end,
        "packs_count": tr_count,
        "total_packs_available": total_packs,
        "packs_10m_boundary": int(meta.get("packs_10m_count", 0)),
    }
    print(
        f"[packed_npz] loaded packs[{start_pack}:{tr_end}] ({tr_count:,} packs / {tr_count * seq_len:,} pos, "
        f"{len(train_seq):,} microbatches, sha={corpus_sha[:12]}) in {time.monotonic() - t0:.2f}s",
        flush=True,
    )
    return train_seq, ret_batches, corpus_sha, slice_info


def _load_retention_npz(npz_path: Path, enc: TextEncoder, *, batch_size: int = 2, max_packs: int = 16) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    arr = np.load(npz_path)
    inp_arr = arr["input_ids"][:max_packs]
    lbl_arr = arr["labels"][:max_packs] if "labels" in arr else None
    msk_arr = arr["loss_mask"][:max_packs] if "loss_mask" in arr else None
    out: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    for i in range(0, len(inp_arr), batch_size):
        chunk_x = inp_arr[i: i + batch_size]
        xs, ys = [], []
        n_bytes = 0
        for j in range(len(chunk_x)):
            seq = chunk_x[j].astype(np.int64)
            x = torch.tensor(seq[:-1], dtype=torch.long)
            if lbl_arr is not None:
                lbl = lbl_arr[i + j].astype(np.int64)
                y = torch.tensor(lbl[1:], dtype=torch.long)
            elif msk_arr is not None:
                lm = msk_arr[i + j][1:] > 0
                y_np = np.where(lm, seq[1:], -100)
                y = torch.tensor(y_np, dtype=torch.long)
            else:
                y = torch.tensor(seq[1:], dtype=torch.long)
            valid_tids = [int(v) for v in y.tolist() if v != -100]
            n_bytes += len(enc.decode(valid_tids).encode("utf-8")) if valid_tids else 0
            xs.append(x)
            ys.append(y)
        out.append((torch.stack(xs, dim=0), torch.stack(ys, dim=0), n_bytes))
    return out


def _build_sft_batches_from_fit_atlas(
    enc: TextEncoder,
    *,
    max_roots: int,
    batch_size: int,
    max_seq_len: int,
    epochs: int = 2,
    seed: int = 20261223,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], str]:
    """Build exact matched SFT batches STRICTLY from nmc_fit_atlas (in-horizon lengths only!)."""
    dev_tr = generate_dev_reasoning_triples("nmc_fit_atlas", max_roots=max_roots)
    st_tr = generate_state_tracking_triples("nmc_fit_atlas", max_roots=max_roots, include_beyond_horizon=False)
    examples: list[tuple[list[int], list[int]]] = []
    for tr in (*dev_tr, *st_tr):
        for prompt, gold in ((tr.prompt_clean, tr.gold_clean), (tr.prompt_flip, tr.gold_flip)):
            p_ids = enc.encode(prompt)
            c_ids = enc.encode(gold)
            full = (p_ids + c_ids)[-max_seq_len:]
            c_len = min(len(c_ids), len(full) - 1)
            p_len = len(full) - c_len
            x = full[:-1]
            y = [-100] * (p_len - 1) + full[p_len:]
            examples.append((x, y))

    rng = random.Random(seed)
    ordered: list[tuple[list[int], list[int]]] = []
    for _ in range(epochs):
        idxs = list(range(len(examples)))
        rng.shuffle(idxs)
        ordered.extend(examples[i] for i in idxs)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    h = hashlib.sha256()
    for i in range(0, len(ordered), batch_size):
        chunk = ordered[i: i + batch_size]
        max_l = max(len(x) for x, _ in chunk)
        xs = torch.zeros((len(chunk), max_l), dtype=torch.long)
        ys = torch.full((len(chunk), max_l), -100, dtype=torch.long)
        for bi, (x, y) in enumerate(chunk):
            xs[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
            ys[bi, : len(y)] = torch.tensor(y, dtype=torch.long)
        h.update(xs.numpy().tobytes())
        h.update(ys.numpy().tobytes())
        batches.append((xs, ys))
    return batches, h.hexdigest()


def _verify_arm_schedule_trace(model, device: torch.device) -> dict[str, Any]:
    t = 16
    ids = torch.arange(t, dtype=torch.long, device=device)[None] % model.preset.vocab_size
    visits: list[dict[str, Any]] = []
    with torch.no_grad():
        _ = model(ids, grad_ckpt=False, trace_out=visits)
    return assert_and_trace(model.arm, model, visits)


def _train_phase(
    model,
    batches: Any,
    device: torch.device,
    *,
    lr: float,
    weight_decay: float,
    lambda_aux: float,
    alpha_obs: float,
    meta_obs_gain: float,
    grad_ckpt: bool,
    grad_accum: int = 1,
    use_bf16_amp: bool = False,
    bpd_tracker: BPDVisitCreditTracker | None = None,
    phase_name: str = "pretrain",
    resume_opt_state: dict[str, Any] | None = None,
    prior_opt_steps: int = 0,
    lr_total_steps: int | None = None,
    return_opt_state: bool = False,
) -> dict[str, Any]:
    model.train()
    grad_accum = max(1, int(grad_accum))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    if resume_opt_state is not None:
        opt.load_state_dict(resume_opt_state)
    n_micro = len(batches)
    phase_opt_steps = max(1, math.ceil(n_micro / grad_accum))
    prior_opt_steps = max(0, int(prior_opt_steps))
    total_opt_steps = max(prior_opt_steps + phase_opt_steps, int(lr_total_steps)) if lr_total_steps else (prior_opt_steps + phase_opt_steps)
    warmup = max(1, total_opt_steps // 10)
    telemetry_start = _gpu_telemetry(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.monotonic()
    ce_hist: list[float] = []
    aux_raw_hist: list[float] = []
    aux_wt_hist: list[float] = []
    meta_obs_hist: list[float] = []
    stage_visit_hist: list[float] = []
    sup_tokens = 0
    fwd_tokens = 0
    last_weights: list[float] | None = None
    max_grad_norm = 0.0
    log_every = max(1, phase_opt_steps // 10)

    opt_step = 0
    for start_i in range(0, n_micro, grad_accum):
        opt_step += 1
        global_step = prior_opt_steps + opt_step
        chunk = batches[start_i: start_i + grad_accum]
        if global_step <= warmup:
            scale = global_step / float(warmup)
        else:
            prog = min(1.0, (global_step - warmup) / float(max(1, total_opt_steps - warmup)))
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_aux_raw = 0.0
        step_aux_wt = 0.0
        step_meta = 0.0
        step_stage = 0.0
        denom = float(len(chunk))
        for mi, (ids, tgt) in enumerate(chunk):
            ids = ids.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp and device.type == "cuda"):
                loss, rec = compute_arm_loss(
                    model,
                    ids,
                    tgt,
                    grad_ckpt=grad_ckpt,
                    lambda_aux=lambda_aux,
                    alpha_obs=alpha_obs,
                    meta_obs_gain=meta_obs_gain,
                    bpd_tracker=bpd_tracker,
                    step_idx=(global_step - 1) * grad_accum + mi + 1,
                )
            (loss / denom).backward()
            step_ce += rec["ce_loss"] / denom
            step_aux_raw += rec["aux_loss_raw"] / denom
            step_aux_wt += rec["aux_loss_weighted"] / denom
            step_meta += rec["meta_obs_loss"] / denom
            step_stage += rec["stage_visit_loss"] / denom
            sup_tokens += int(rec["n_valid_targets"])
            fwd_tokens += int(ids.numel())
            if rec["visit_weights"] is not None:
                last_weights = rec["visit_weights"]

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).detach().cpu())
        max_grad_norm = max(max_grad_norm, gnorm)
        opt.step()

        ce_hist.append(step_ce)
        aux_raw_hist.append(step_aux_raw)
        aux_wt_hist.append(step_aux_wt)
        meta_obs_hist.append(step_meta)
        stage_visit_hist.append(step_stage)

        if phase_opt_steps >= 20 and (opt_step % log_every == 0 or opt_step == phase_opt_steps):
            el = time.monotonic() - t0
            tps = fwd_tokens / max(1e-6, el)
            print(
                f"    [{phase_name} {model.arm}] step {global_step}/{total_opt_steps} (phase {opt_step}/{phase_opt_steps}) "
                f"ce={step_ce:.4f} aux_wt={step_aux_wt:.4f} lr={lr * scale:.2e} gnorm={gnorm:.2f} {tps:,.0f} tok/s ({el:.1f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 4)
    else:
        peak_gb = 0.0
    wall_s = round(time.monotonic() - t0, 4)
    telemetry_end = _gpu_telemetry(device)

    out_rec = {
        "phase": phase_name,
        "optimizer_steps": opt_step,
        "prior_optimizer_steps": prior_opt_steps,
        "global_steps_completed": prior_opt_steps + opt_step,
        "lr_total_steps": total_opt_steps,
        "microbatches": n_micro,
        "grad_accum": grad_accum,
        "use_bf16_amp": bool(use_bf16_amp and device.type == "cuda"),
        "forward_tokens": fwd_tokens,
        "supervised_tokens": sup_tokens,
        "wall_seconds": wall_s,
        "tokens_per_second": round(fwd_tokens / max(1e-6, wall_s), 1),
        "peak_vram_gb": peak_gb,
        "max_preclip_grad_norm": round(max_grad_norm, 4),
        "ce_loss_first": round(ce_hist[0], 6) if ce_hist else None,
        "ce_loss_last": round(ce_hist[-1], 6) if ce_hist else None,
        "ce_loss_mean": round(float(np.mean(ce_hist)), 6) if ce_hist else None,
        "aux_loss_raw_mean": round(float(np.mean(aux_raw_hist)), 6) if aux_raw_hist else 0.0,
        "aux_loss_weighted_mean": round(float(np.mean(aux_wt_hist)), 6) if aux_wt_hist else 0.0,
        "meta_obs_loss_mean": round(float(np.mean(meta_obs_hist)), 6) if meta_obs_hist else 0.0,
        "stage_visit_loss_mean": round(float(np.mean(stage_visit_hist)), 6) if stage_visit_hist else 0.0,
        "lambda_aux": 0.0 if model.arm_spec.supervision == "ordinary_ce" else float(lambda_aux),
        "final_visit_weights": last_weights,
        "gpu_telemetry_start": telemetry_start,
        "gpu_telemetry_end": telemetry_end,
        "contention_flagged": bool(
            telemetry_start.get("gpu_contention_detected") or telemetry_end.get("gpu_contention_detected")
        ),
    }
    if return_opt_state:
        raw_osd = opt.state_dict()
        cpu_state = {
            k: {sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
            for k, v in raw_osd["state"].items()
        }
        out_rec["_opt_state"] = {"state": cpu_state, "param_groups": raw_osd["param_groups"]}
    return out_rec


def _evaluate_all_axes(
    model,
    enc: TextEncoder,
    *,
    dev_triples,
    state_triples,
    beyond_triples,
    minimal_pairs,
    retention_batches,
    dev_panel_dir: Path | None,
    device: torch.device,
    do_greedy: bool,
    outer_depths: tuple[int, ...],
    inner_depths: tuple[int, ...],
) -> dict[str, Any]:
    t0 = time.monotonic()
    dev_ev = score_counterfactual_triples(model, enc, dev_triples, device, do_greedy=do_greedy)
    mp_ev = score_minimal_pairs(model, enc, minimal_pairs, device)
    st_ev = score_counterfactual_triples(model, enc, state_triples, device, do_greedy=do_greedy)
    ret_ev = score_token_batches_likelihood(model, retention_batches, device)
    dp_ev = (
        score_dev_panel_4lane(model, enc, dev_panel_dir, device, max_records_per_lane=32)
        if (dev_panel_dir is not None and dev_panel_dir.is_dir())
        else {"present": False}
    )
    ds_ev = run_depth_shift_checks(
        model,
        enc,
        beyond_triples,
        retention_batches,
        device,
        outer_depths=outer_depths,
        inner_depths=inner_depths,
    )
    meta_fg = evaluate_metacoda_and_floodgates(model, retention_batches, device)
    return {
        "eval_wall_seconds": round(time.monotonic() - t0, 4),
        "dev_reasoning": {
            "dev_gb": dev_ev,
            "minimal_pairs": mp_ev,
        },
        "state_tracking": st_ev,
        "likelihood_and_retention": ret_ev,
        "dev_panel_4lane": dp_ev,
        "depth_shift": ds_ev,
        "metacoda_observability": meta_fg["metacoda_observability"],
        "floodgates_readonly": meta_fg["floodgates_readonly"],
    }


def _aggregate_seed_and_run_evalmath(
    seed_results: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    evalmath_root: Path | None,
    confirm_units_planned: int = 128,
) -> dict[str, Any]:
    """Compute paired contrasts across seeds and invoke EvalMath preflight on nmc_dev_pilot roots."""
    # Average per-root scores across all paired seeds per arm
    def collect_per_root(arm: str, phase: str, axis_key: str) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for _, arms_map in sorted(seed_results.items()):
            if arm not in arms_map:
                continue
            ev = arms_map[arm][phase]
            if axis_key == "state_tracking.strict_triple_acc":
                pr = ev["state_tracking"]["per_root"]
                for r, v in pr.items():
                    acc.setdefault(r, []).append(float(v["strict_triple_acc"]))
            elif axis_key == "dev_reasoning.strict_triple_acc":
                pr = ev["dev_reasoning"]["dev_gb"]["per_root"]
                for r, v in pr.items():
                    acc.setdefault(r, []).append(float(v["strict_triple_acc"]))
        return {r: float(np.mean(vs)) for r, vs in sorted(acc.items())}

    def collect_per_root_sft_gain(arm: str) -> dict[str, float]:
        pre = collect_per_root(arm, "eval_pre_sft", "state_tracking.strict_triple_acc")
        post = collect_per_root(arm, "eval_post_sft", "state_tracking.strict_triple_acc")
        return {r: post[r] - pre[r] for r in sorted(pre.keys() & post.keys())}

    # Matched physical sham: equal-budget wrong-visit control (nested_shuffled_credit - nested_ce)
    shuf_st = collect_per_root("nested_shuffled_credit", "eval_post_sft", "state_tracking.strict_triple_acc")
    nce_st = collect_per_root("nested_ce", "eval_post_sft", "state_tracking.strict_triple_acc")
    sham_st = {r: [shuf_st[r] - nce_st[r]] for r in sorted(shuf_st.keys() & nce_st.keys())}

    shuf_dev = collect_per_root("nested_shuffled_credit", "eval_post_sft", "dev_reasoning.strict_triple_acc")
    nce_dev = collect_per_root("nested_ce", "eval_post_sft", "dev_reasoning.strict_triple_acc")
    sham_dev = {r: [shuf_dev[r] - nce_dev[r]] for r in sorted(shuf_dev.keys() & nce_dev.keys())}

    shuf_gain = collect_per_root_sft_gain("nested_shuffled_credit")
    nce_gain = collect_per_root_sft_gain("nested_ce")
    sham_gain = {r: [shuf_gain[r] - nce_gain[r]] for r in sorted(shuf_gain.keys() & nce_gain.keys())}

    preflight_reports: dict[str, Any] = {}
    pf_dir = out_dir / "evalmath_preflight"
    for cid, cfg in PREDECLARED_EFFECT_FLOORS.items():
        cand, base, metric = cfg["candidate"], cfg["baseline"], cfg["metric"]
        if metric == "state_tracking.post_sft_gain_strict_triple":
            c_map = collect_per_root_sft_gain(cand)
            b_map = collect_per_root_sft_gain(base)
            shams = sham_gain
        else:
            c_map = collect_per_root(cand, "eval_post_sft", metric)
            b_map = collect_per_root(base, "eval_post_sft", metric)
            shams = sham_dev if "dev_reasoning" in metric else sham_st
        common = sorted(c_map.keys() & b_map.keys())
        if not common:
            continue
        paired = {r: c_map[r] - b_map[r] for r in common}
        manifest = build_preflight_manifest(
            cid,
            paired,
            shams,
            confirm_units_planned=confirm_units_planned,
            measurement_resolution="1/8" if "state_tracking" in metric else "1/2",
        )
        preflight_reports[cid] = run_evalmath_preflight(
            manifest,
            pf_dir / f"{cid}_pilot.json",
            pf_dir / f"{cid}_preflight_report.json",
            evalmath_root=evalmath_root,
        )
    return preflight_reports


def _render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Nested Meta-Coda 100M Architecture Tournament — Execution Receipt",
        "",
        f"- **Mode:** `{summary['mode']}` | **Preset:** `{summary['preset']}` (`{summary['unique_params']:,}` unique params, 14 blocks, 24 visits)",
        f"- **Paired seeds:** `{summary['seeds']}` | **Eval split:** `{summary['eval_split']}` (`{summary['eval_roots']}` roots; `nmc_confirm_sealed` **UNTOUCHED**)",
        f"- **Tokenizer:** `{summary['tokenizer_name']}` (`{summary['tokenizer_sha256'][:16]}...`) | **Corpus SHA:** `{summary['corpus_sha256'][:16]}...`",
        f"- **Aux budget:** `lambda_aux={summary['lambda_aux']}`, `alpha_obs={summary['alpha_obs']}`, `meta_obs_gain={summary['meta_obs_gain']}`",
        "",
        "## Per-Arm Summary (Mean Across Paired Seeds)",
        "",
        "| Arm | LSA Word | Pretrain CE | Aux Wt | Pre Wall (s) | SFT Wall (s) | Dev-GB Triple (Pre→Post) | State In-H Strict (Pre→Post) | State Beyond-H Strict (Pre→Post) | Ret nats/B (Pre→Post) | k=3−k=2 Beyond-H | M1 Err AUROC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in summary["arms"]:
        a = summary["arm_aggregates"][arm]
        lines.append(
            f"| `{arm}` | `{a['lsa_word']}` | {a['pretrain_ce_last']:.4f} | {a['pretrain_aux_weighted_mean']:.4f} | "
            f"{a['pretrain_wall_s']:.2f} | {a['sft_wall_s']:.2f} | "
            f"{a['dev_gb_strict_pre']:.3f}→{a['dev_gb_strict_post']:.3f} | "
            f"{a['st_in_strict_pre']:.3f}→{a['st_in_strict_post']:.3f} | "
            f"{a['st_ood_strict_pre']:.3f}→{a['st_ood_strict_post']:.3f} | "
            f"{a['ret_npb_pre']:.4f}→{a['ret_npb_post']:.4f} | "
            f"{a['depth_k3_minus_k2']:+.3f} | "
            f"{a['metacoda_err_auroc'] if a['metacoda_err_auroc'] is not None else 'n/a'} |"
        )
    lines.extend(["", "## EvalMath Preflight Verdicts (Pre-Confirmation Gate)", ""])
    lines.append("| Contrast | Min Effect | Target | Pilot Mean | Verdict | Statistical Gate | Next Action |")
    lines.append("|---|---:|---:|---:|---|---|---|")
    for cid, rep in summary.get("evalmath_preflight", {}).items():
        r = rep.get("report") or {}
        if r:
            lines.append(
                f"| `{cid}` | {PREDECLARED_EFFECT_FLOORS[cid]['scientific_min_effect']} | "
                f"{PREDECLARED_EFFECT_FLOORS[cid]['target_effect']} | {r.get('mean_pilot_effect', 0.0):+.4f} | "
                f"`{r.get('verdict')}` | `{r.get('statistical_gate')}` | {r.get('next_action')} |"
            )
        else:
            lines.append(f"| `{cid}` | - | - | - | `NOT_INVOKED` | - | {rep.get('reason', '')} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("smoke", "zip10m", "packed_npz"), default="smoke")
    p.add_argument("--preset", default="tiny_smoke", help="Model preset: tiny_smoke, micro_cal, 57m_bet, 100m_param, 1b_aleph")
    p.add_argument("--seeds", default="20261223,20261224", help="Comma-separated paired initialization seeds")
    p.add_argument("--arms", default=",".join(ARM_NAMES), help="Comma-separated subset of tournament arms")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--dtype", default="auto", choices=("auto", "fp32", "bf16"))
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--tokenizer-path", type=Path, default=None)
    p.add_argument("--zip10m-path", type=Path, default=None)
    p.add_argument("--packed-corpus-npz", type=Path, default=None)
    p.add_argument("--retention-npz", type=Path, default=None)
    p.add_argument("--dev-panel-dir", type=Path, default=None)
    p.add_argument("--blimp-ewok-json", type=Path, default=None)
    p.add_argument("--evalmath-root", type=Path, default=None)
    p.add_argument("--pretrain-steps", type=int, default=20)
    p.add_argument("--pretrain-tokens", type=int, default=10_000_000, help="Cumulative stop token cap in zip10m/packed_npz mode (0=all)")
    p.add_argument("--pretrain-start-pack", type=int, default=0, help="Starting pack index in packed_npz mode (-1=auto from resume checkpoint)")
    p.add_argument("--lr-total-tokens", type=int, default=0, help="Optional global token horizon for continuous cosine LR across 10M->60M continuation (0=current stage)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr-pretrain", type=float, default=1e-3)
    p.add_argument("--lr-sft", type=float, default=3e-4)
    p.add_argument("--sft-roots", type=int, default=12, help="Roots from nmc_fit_atlas (max 96)")
    p.add_argument("--sft-epochs", type=int, default=1)
    p.add_argument("--eval-split", choices=("nmc_smoke", "nmc_dev_pilot"), default="nmc_smoke")
    p.add_argument("--eval-roots", type=int, default=8, help="Number of roots from eval-split (96 for full dev pilot)")
    p.add_argument("--lambda-aux", type=float, default=DEFAULT_LAMBDA_AUX)
    p.add_argument("--alpha-obs", type=float, default=DEFAULT_ALPHA_OBS)
    p.add_argument("--meta-obs-gain", type=float, default=DEFAULT_META_OBS_GAIN)
    p.add_argument("--no-greedy", action="store_true")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--save-pretrain-resume", action="store_true", help="Save exact pre-SFT FP32 model+AdamW+BPD state for seamless 10M->60M continuation")
    p.add_argument("--resume-pretrain-dir", type=Path, default=None, help="Directory of pretrain_resume.pt checkpoints from Stage 1 (10M) to continue to 60M")
    p.add_argument("--worker-only", action="store_true", help="Write per-cell JSONs only (skip summary/EvalMath for parallel workers)")
    p.add_argument("--aggregate-only", action="store_true", help="Aggregate already-completed per-cell JSONs and run EvalMath preflight")
    p.add_argument("--outer-depths", default="1,2,3,4")
    p.add_argument("--inner-depths", default="1,2,3")
    args = p.parse_args(argv)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(
        "cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    # Keep trainable parameters in FP32 master precision and use BF16 autocast on CUDA to avoid AdamW rounding stall!
    use_bf16_amp = device.type == "cuda" and args.dtype in ("auto", "bf16")
    weight_dtype = torch.float32
    preset = get_preset(args.preset)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        get_arm_spec(a)
    outer_depths = tuple(int(x) for x in args.outer_depths.split(",") if x.strip())
    inner_depths = tuple(int(x) for x in args.inner_depths.split(",") if x.strip())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc = build_text_encoder(args.tokenizer_path)
    if enc.vocab_size != preset.vocab_size:
        raise ValueError(f"Tokenizer vocab {enc.vocab_size} != preset {preset.name} vocab {preset.vocab_size}")

    resolved_start_pack = int(args.pretrain_start_pack)
    if resolved_start_pack < 0:
        if args.resume_pretrain_dir is None:
            raise ValueError("--pretrain-start-pack -1 (auto) requires --resume-pretrain-dir")
        probe_ckpt = args.resume_pretrain_dir / f"seed{seeds[0]}_{arms[0]}_pretrain_resume.pt"
        if not probe_ckpt.is_file():
            raise FileNotFoundError(f"Auto start-pack probe missing checkpoint: {probe_ckpt}")
        probe_meta = torch.load(probe_ckpt, map_location="cpu", weights_only=False)["meta"]
        resolved_start_pack = int(probe_meta["packs_completed"])
        print(f"[resume] auto-resolved start_pack={resolved_start_pack} from {probe_ckpt.name}", flush=True)

    corpus_slice_info: dict[str, int] = {"start_pack": 0, "end_pack": 0, "packs_count": 0}
    if args.mode == "smoke":
        pretrain_batches, retention_batches, corpus_sha = _build_smoke_corpus(
            enc, n_pretrain_steps=args.pretrain_steps, batch_size=args.batch_size, seq_len=args.seq_len
        )
    elif args.mode == "packed_npz":
        if args.packed_corpus_npz is None or not args.packed_corpus_npz.is_file():
            raise FileNotFoundError("--packed-corpus-npz required for packed_npz mode")
        pretrain_batches, retention_batches, corpus_sha, corpus_slice_info = _load_packed_corpus_npz(
            args.packed_corpus_npz,
            enc,
            max_tokens=args.pretrain_tokens,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            start_pack=resolved_start_pack,
            reserve_retention=(args.retention_npz is None),
        )
    else:
        if args.zip10m_path is None or not args.zip10m_path.is_file():
            raise FileNotFoundError("--zip10m-path required for zip10m mode")
        pretrain_batches, retention_batches, corpus_sha = _load_zip10m_batches(
            args.zip10m_path,
            enc,
            max_tokens=args.pretrain_tokens,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            reserve_retention=(args.retention_npz is None),
            cache_path=args.out_dir / "zip10m_packed_cache.pt",
        )
    lr_total_steps = (
        max(1, math.ceil(args.lr_total_tokens / float(args.batch_size * args.grad_accum * args.seq_len)))
        if args.lr_total_tokens > 0
        else None
    )
    if args.retention_npz is not None and args.retention_npz.is_file():
        retention_batches = _load_retention_npz(args.retention_npz, enc, batch_size=args.batch_size)

    sft_batches, sft_sha = _build_sft_batches_from_fit_atlas(
        enc,
        max_roots=args.sft_roots,
        batch_size=args.batch_size,
        max_seq_len=min(args.seq_len, preset.max_position_embeddings),
        epochs=args.sft_epochs,
    )

    dev_triples = generate_dev_reasoning_triples(args.eval_split, max_roots=args.eval_roots)
    state_triples = generate_state_tracking_triples(args.eval_split, max_roots=args.eval_roots, include_beyond_horizon=True)
    beyond_triples = [t for t in state_triples if t.horizon == "beyond_horizon"]
    minimal_pairs = generate_minimal_pairs(
        args.eval_split, max_roots=args.eval_roots, external_blimp_ewok_json=args.blimp_ewok_json
    )

    flops_meta = estimate_active_flops_per_token(preset, total_visits=24, seq_len=args.seq_len)
    seed_results: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        init_state, init_sha = init_shared_backbone_state(preset, seed)
        seed_key = str(seed)
        seed_results[seed_key] = {}
        print(f"[seed {seed}] shared_init_sha={init_sha[:16]} params={flops_meta['unique_params']:,}", flush=True)

        # Verify step-0 nested bitwise parity across nested arms before training
        step0_ref_logits: torch.Tensor | None = None
        probe_ids = torch.arange(8, dtype=torch.long, device=device)[None] % preset.vocab_size

        for arm in arms:
            cell_path = args.out_dir / f"cell_seed{seed}_{arm}.json"
            if cell_path.is_file():
                cached = json.loads(cell_path.read_text(encoding="utf-8"))
                if (
                    cached.get("shared_init_sha256") == init_sha
                    and cached.get("corpus_sha256") == corpus_sha
                    and cached.get("sft_sha256") == sft_sha
                ):
                    seed_results[seed_key][arm] = cached
                    print(f"  [resume] seed={seed} arm={arm} reused verified receipt", flush=True)
                    continue
            if args.aggregate_only:
                raise FileNotFoundError(f"--aggregate-only set but missing verified cell: {cell_path}")

            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            model = build_arm_model(preset, arm, init_state, device=device, weight_dtype=weight_dtype)
            trace = _verify_arm_schedule_trace(model, device)

            # Check bitwise step-0 parity among all 4 nested arms (plus hash for cross-worker verification!)
            step0_max_diff = None
            step0_probe_sha = None
            if model.arm_spec.family == "nested":
                with torch.no_grad():
                    lg0, _ = model(probe_ids, grad_ckpt=False)
                lg0_cpu = lg0.detach().cpu().float().contiguous()
                step0_probe_sha = hashlib.sha256(lg0_cpu.numpy().tobytes()).hexdigest()
                if step0_ref_logits is None:
                    step0_ref_logits = lg0_cpu
                    step0_max_diff = 0.0
                else:
                    step0_max_diff = float((lg0_cpu - step0_ref_logits).abs().max().item())
                    if step0_max_diff > 0.0:
                        raise AssertionError(f"Step-0 nested logit parity failed for {arm}: max_diff={step0_max_diff}")

            # Phase 1: Pretraining (fresh or seamless continuation from Stage-1 pre-SFT checkpoint)
            pre_tracker = (
                BPDVisitCreditTracker()
                if model.arm_spec.supervision in ("bpd_metacoda", "shuffled_credit")
                else None
            )
            resume_opt_state = None
            prior_opt_steps = 0
            resumed_from_meta = None
            if args.resume_pretrain_dir is not None:
                resume_path = args.resume_pretrain_dir / f"seed{seed}_{arm}_pretrain_resume.pt"
                if not resume_path.is_file():
                    raise FileNotFoundError(f"Missing pretrain resume checkpoint for seed={seed} arm={arm}: {resume_path}")
                ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
                rmeta = ckpt["meta"]
                if (
                    rmeta["seed"] != seed
                    or rmeta["arm"] != arm
                    or rmeta["preset"] != preset.name
                    or rmeta["shared_init_sha256"] != init_sha
                ):
                    raise ValueError(f"Pretrain resume metadata mismatch in {resume_path}: {rmeta}")
                if args.mode == "packed_npz" and int(rmeta["packs_completed"]) != int(corpus_slice_info["start_pack"]):
                    raise ValueError(
                        f"Pack continuity mismatch for {arm}: ckpt packs_completed={rmeta['packs_completed']} "
                        f"!= start_pack={corpus_slice_info['start_pack']}"
                    )
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                resume_opt_state = ckpt["optimizer_state_dict"]
                prior_opt_steps = int(rmeta["opt_steps_completed"])
                if pre_tracker is not None and ckpt.get("bpd_tracker_state") is not None:
                    bts = ckpt["bpd_tracker_state"]
                    pre_tracker.ema_scores = list(bts["ema_scores"])
                    pre_tracker._weights = list(bts["weights"])
                    pre_tracker.updates = int(bts["updates"])
                resumed_from_meta = {
                    "checkpoint_path": str(resume_path.name),
                    "packs_completed_before": int(rmeta["packs_completed"]),
                    "opt_steps_before": prior_opt_steps,
                }
                print(
                    f"  [resume-pretrain] seed={seed} arm={arm} from packs={rmeta['packs_completed']} "
                    f"opt_steps={prior_opt_steps}",
                    flush=True,
                )

            pre_train_rec = _train_phase(
                model,
                pretrain_batches,
                device,
                lr=args.lr_pretrain,
                weight_decay=0.1,
                lambda_aux=args.lambda_aux,
                alpha_obs=args.alpha_obs,
                meta_obs_gain=args.meta_obs_gain,
                grad_ckpt=args.grad_ckpt,
                grad_accum=args.grad_accum,
                use_bf16_amp=use_bf16_amp,
                bpd_tracker=pre_tracker,
                phase_name="pretrain",
                resume_opt_state=resume_opt_state,
                prior_opt_steps=prior_opt_steps,
                lr_total_steps=lr_total_steps,
                return_opt_state=bool(args.save_pretrain_resume),
            )
            saved_opt_state = pre_train_rec.pop("_opt_state", None)
            if resumed_from_meta is not None:
                pre_train_rec["resumed_from"] = resumed_from_meta
            if args.mode == "packed_npz":
                pre_train_rec["pack_slice"] = dict(corpus_slice_info)

            if args.save_pretrain_resume:
                rc_dir = args.out_dir / "pretrain_checkpoints"
                rc_dir.mkdir(parents=True, exist_ok=True)
                rc_path = rc_dir / f"seed{seed}_{arm}_pretrain_resume.pt"
                bpd_state = (
                    {
                        "ema_scores": list(pre_tracker.ema_scores),
                        "weights": list(pre_tracker._weights),
                        "updates": int(pre_tracker.updates),
                    }
                    if pre_tracker is not None
                    else None
                )
                packs_done = (
                    int(corpus_slice_info["end_pack"])
                    if args.mode == "packed_npz"
                    else int(len(pretrain_batches) * args.batch_size)
                )
                payload = {
                    "meta": {
                        "schema": "NMC-100M-PREREG-01/pretrain_resume/v1",
                        "seed": seed,
                        "arm": arm,
                        "preset": preset.name,
                        "shared_init_sha256": init_sha,
                        "schedule_trace_sha256": trace["trace_sha256"],
                        "corpus_sha256": corpus_sha,
                        "packs_start": int(corpus_slice_info["start_pack"]),
                        "packs_completed": packs_done,
                        "opt_steps_completed": int(pre_train_rec["global_steps_completed"]),
                        "lr_total_steps": int(pre_train_rec["lr_total_steps"]),
                    },
                    "model_state_dict": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": saved_opt_state,
                    "bpd_tracker_state": bpd_state,
                }
                torch.save(payload, rc_path)
                pre_train_rec["pretrain_resume_checkpoint"] = str(rc_path.relative_to(args.out_dir).as_posix())
            del saved_opt_state, resume_opt_state

            # Phase 2: Pre-SFT (raw) 6-axis evaluation
            eval_pre = _evaluate_all_axes(
                model,
                enc,
                dev_triples=dev_triples,
                state_triples=state_triples,
                beyond_triples=beyond_triples,
                minimal_pairs=minimal_pairs,
                retention_batches=retention_batches,
                dev_panel_dir=args.dev_panel_dir,
                device=device,
                do_greedy=not args.no_greedy,
                outer_depths=outer_depths,
                inner_depths=inner_depths,
            )

            # Phase 3: Fit frozen BPD SFT atlas strictly on nmc_fit_atlas (for BPD & shuffled arms)
            sft_atlas = None
            sft_tracker = None
            if model.arm_spec.supervision in ("bpd_metacoda", "shuffled_credit"):
                atlas_batches = [(x.to(device), y.to(device)) for x, y in sft_batches[: min(8, len(sft_batches))]]
                sft_atlas = fit_sft_bpd_atlas(model, atlas_batches)
                sft_tracker = BPDVisitCreditTracker(frozen_weights=sft_atlas["bpd_visit_weights"])

            # Phase 4: Matched Fixed SFT
            sft_rec = _train_phase(
                model,
                sft_batches,
                device,
                lr=args.lr_sft,
                weight_decay=0.01,
                lambda_aux=args.lambda_aux,
                alpha_obs=args.alpha_obs,
                meta_obs_gain=args.meta_obs_gain,
                grad_ckpt=args.grad_ckpt,
                grad_accum=max(1, min(args.grad_accum, 4)),
                use_bf16_amp=use_bf16_amp,
                bpd_tracker=sft_tracker,
                phase_name="sft",
            )

            # Phase 5: Post-SFT 6-axis evaluation
            eval_post = _evaluate_all_axes(
                model,
                enc,
                dev_triples=dev_triples,
                state_triples=state_triples,
                beyond_triples=beyond_triples,
                minimal_pairs=minimal_pairs,
                retention_batches=retention_batches,
                dev_panel_dir=args.dev_panel_dir,
                device=device,
                do_greedy=not args.no_greedy,
                outer_depths=outer_depths,
                inner_depths=inner_depths,
            )

            if args.save_checkpoints:
                ckpt_dir = args.out_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                bf16_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
                torch.save(bf16_sd, ckpt_dir / f"seed{seed}_{arm}_post_sft_bf16.pt")

            # Post-SFT learning gains & retention deltas
            sft_deltas = {
                "dev_gb_strict_triple_delta": round(
                    eval_post["dev_reasoning"]["dev_gb"]["overall"]["strict_triple_acc"]
                    - eval_pre["dev_reasoning"]["dev_gb"]["overall"]["strict_triple_acc"],
                    5,
                ),
                "state_in_horizon_strict_delta": round(
                    eval_post["state_tracking"]["by_horizon"]["in_horizon"]["strict_triple_acc"]
                    - eval_pre["state_tracking"]["by_horizon"]["in_horizon"]["strict_triple_acc"],
                    5,
                ),
                "state_beyond_horizon_strict_delta": round(
                    eval_post["state_tracking"]["by_horizon"]["beyond_horizon"]["strict_triple_acc"]
                    - eval_pre["state_tracking"]["by_horizon"]["beyond_horizon"]["strict_triple_acc"],
                    5,
                ),
                "retention_nats_per_byte_delta": round(
                    eval_post["likelihood_and_retention"]["nats_per_byte"]
                    - eval_pre["likelihood_and_retention"]["nats_per_byte"],
                    6,
                ),
            }

            cell_rec = {
                "schema": "nested_metacoda.tournament_cell.v1",
                "seed": seed,
                "arm": arm,
                "lsa_word": model.arm_spec.lsa_word,
                "family": model.arm_spec.family,
                "supervision": model.arm_spec.supervision,
                "preset": preset.name,
                "unique_params": model.unique_parameter_count(),
                "shared_init_sha256": init_sha,
                "corpus_sha256": corpus_sha,
                "sft_sha256": sft_sha,
                "step0_nested_parity_max_diff": step0_max_diff,
                "step0_nested_probe_sha256": step0_probe_sha,
                "schedule_trace": trace,
                "pretrain": pre_train_rec,
                "sft_bpd_atlas": sft_atlas,
                "sft": sft_rec,
                "eval_pre_sft": eval_pre,
                "eval_post_sft": eval_post,
                "post_sft_deltas": sft_deltas,
            }
            cell_path.write_text(json.dumps(cell_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            seed_results[seed_key][arm] = cell_rec
            print(
                f"  [done] seed={seed} arm={arm:22s} pre_ce={pre_train_rec['ce_loss_last']:.4f} "
                f"aux_wt={pre_train_rec['aux_loss_weighted_mean']:.4f} "
                f"pre_s={pre_train_rec['wall_seconds']:.2f} sft_s={sft_rec['wall_seconds']:.2f} "
                f"st_ood={eval_post['state_tracking']['by_horizon']['beyond_horizon']['strict_triple_acc']:.3f}",
                flush=True,
            )

            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.worker_only:
        print(f"[worker-only] finished seeds={seeds} arms={arms}", flush=True)
        return 0

    # Verify cross-worker bitwise step-0 parity across all 4 nested arms per seed
    for seed in seeds:
        sk = str(seed)
        nested_shas = {
            arm: seed_results[sk][arm].get("step0_nested_probe_sha256")
            for arm in arms
            if arm in seed_results[sk] and seed_results[sk][arm].get("family") == "nested"
        }
        non_null = {v for v in nested_shas.values() if v is not None}
        if len(non_null) > 1:
            raise AssertionError(f"Cross-worker step-0 nested parity mismatch on seed {seed}: {nested_shas}")

    # Aggregate per-arm across paired seeds
    arm_aggregates: dict[str, Any] = {}
    for arm in arms:
        cells = [seed_results[str(s)][arm] for s in seeds if arm in seed_results[str(s)]]
        aurocs = [
            c["eval_post_sft"]["metacoda_observability"].get("error_prob_auroc")
            for c in cells
            if c["eval_post_sft"]["metacoda_observability"].get("error_prob_auroc") is not None
        ]
        dp_pre = [
            c["eval_pre_sft"]["dev_panel_4lane"]["overall_nats_per_byte"]
            for c in cells
            if c["eval_pre_sft"].get("dev_panel_4lane", {}).get("present")
        ]
        dp_post = [
            c["eval_post_sft"]["dev_panel_4lane"]["overall_nats_per_byte"]
            for c in cells
            if c["eval_post_sft"].get("dev_panel_4lane", {}).get("present")
        ]
        arm_aggregates[arm] = {
            "lsa_word": get_arm_spec(arm).lsa_word,
            "n_seeds": len(cells),
            "pretrain_ce_last": round(float(np.mean([c["pretrain"]["ce_loss_last"] for c in cells])), 6),
            "pretrain_aux_weighted_mean": round(float(np.mean([c["pretrain"]["aux_loss_weighted_mean"] for c in cells])), 6),
            "pretrain_wall_s": round(float(np.mean([c["pretrain"]["wall_seconds"] for c in cells])), 4),
            "sft_wall_s": round(float(np.mean([c["sft"]["wall_seconds"] for c in cells])), 4),
            "dev_gb_strict_pre": round(float(np.mean([c["eval_pre_sft"]["dev_reasoning"]["dev_gb"]["overall"]["strict_triple_acc"] for c in cells])), 5),
            "dev_gb_strict_post": round(float(np.mean([c["eval_post_sft"]["dev_reasoning"]["dev_gb"]["overall"]["strict_triple_acc"] for c in cells])), 5),
            "blimp_acc_post": round(float(np.mean([c["eval_post_sft"]["dev_reasoning"]["minimal_pairs"]["blimp"]["acc"] for c in cells if "blimp" in c["eval_post_sft"]["dev_reasoning"]["minimal_pairs"]])), 5),
            "ewok_acc_post": round(float(np.mean([c["eval_post_sft"]["dev_reasoning"]["minimal_pairs"]["ewok"]["acc"] for c in cells if "ewok" in c["eval_post_sft"]["dev_reasoning"]["minimal_pairs"]])), 5),
            "st_in_strict_pre": round(float(np.mean([c["eval_pre_sft"]["state_tracking"]["by_horizon"]["in_horizon"]["strict_triple_acc"] for c in cells])), 5),
            "st_in_strict_post": round(float(np.mean([c["eval_post_sft"]["state_tracking"]["by_horizon"]["in_horizon"]["strict_triple_acc"] for c in cells])), 5),
            "st_ood_strict_pre": round(float(np.mean([c["eval_pre_sft"]["state_tracking"]["by_horizon"]["beyond_horizon"]["strict_triple_acc"] for c in cells])), 5),
            "st_ood_strict_post": round(float(np.mean([c["eval_post_sft"]["state_tracking"]["by_horizon"]["beyond_horizon"]["strict_triple_acc"] for c in cells])), 5),
            "ret_npb_pre": round(float(np.mean([c["eval_pre_sft"]["likelihood_and_retention"]["nats_per_byte"] for c in cells])), 6),
            "ret_npb_post": round(float(np.mean([c["eval_post_sft"]["likelihood_and_retention"]["nats_per_byte"] for c in cells])), 6),
            "dev_panel_npb_pre": round(float(np.mean(dp_pre)), 6) if dp_pre else None,
            "dev_panel_npb_post": round(float(np.mean(dp_post)), 6) if dp_post else None,
            "depth_k3_minus_k2": round(
                float(np.mean([c["eval_post_sft"]["depth_shift"]["depth_extrapolation_deltas"].get("strict_triple_k3_minus_k2", 0.0) for c in cells])),
                5,
            ),
            "metacoda_err_auroc": round(float(np.mean(aurocs)), 5) if aurocs else None,
        }

    evalmath_preflight = _aggregate_seed_and_run_evalmath(
        seed_results, args.out_dir, evalmath_root=args.evalmath_root
    )

    summary = {
        "schema": "nested_metacoda.tournament_summary.v1",
        "mode": args.mode,
        "preset": preset.name,
        "unique_params": flops_meta["unique_params"],
        "active_flops_per_token": flops_meta,
        "seeds": seeds,
        "arms": arms,
        "eval_split": args.eval_split,
        "eval_roots": args.eval_roots,
        "sealed_split_untouched": "nmc_confirm_sealed",
        "tokenizer_name": enc.name,
        "tokenizer_sha256": enc.tokenizer_sha256,
        "corpus_sha256": corpus_sha,
        "sft_sha256": sft_sha,
        "lambda_aux": args.lambda_aux,
        "alpha_obs": args.alpha_obs,
        "meta_obs_gain": args.meta_obs_gain,
        "predeclared_secondary_margins": PREDECLARED_SECONDARY_MARGINS,
        "arm_aggregates": arm_aggregates,
        "evalmath_preflight": evalmath_preflight,
    }
    (args.out_dir / "tournament_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out_dir / "TOURNAMENT_REPORT.md").write_text(_render_markdown_report(summary), encoding="utf-8")
    print(f"[complete] wrote {args.out_dir / 'tournament_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
