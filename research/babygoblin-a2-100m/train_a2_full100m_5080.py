"""Fast, resumable, exact full-100M BabyGoblin A2 trainer for local RTX 5080 (steps 40..383, 90M positions).

Design choices for maximum speed + safety + 100% mathematical fidelity:
  - Working model on GPU: BF16 2D block mats + FP32 embed/norms (2.23 GB, exact tpu_backend.py layout)
  - In-RAM authoritative FP32 master weights + FP32 AdamW (m, v) (~12 GB host RAM -> ~2-4s/step instead of 60-80s disk streaming!)
  - Peak GPU VRAM: ~6.72 GB (fits cleanly inside an 8,500 MiB vramorama lease!)
  - Exact schedule trace verification before step 40
  - Exact parity gate on steps 40..47 against verified local RTX 5080 A2 receipt (|dloss| <= 0.0005)
  - Atomic resumable checkpoints every --save-every-groups (pruning beyond 2 local generations)
  - Automatic milestone backup to private HF (never prints or commits token)
  - Disjoint dev_panel eval (nll_nats, exact UTF-8 nats/byte, PPL) mid-run (16 packs/lane) + FULL panel at step 383
  - Exports unrolled execution-order llama24/ BF16 weights on completion of step 383
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import uuid
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from export_llama24 import build_llama24_state_dict, llama24_config  # noqa: E402
from schedule_spec import LSA_WORDS, assert_and_trace, get_schedule  # noqa: E402
from train_a2_stage100m import (  # noqa: E402
    DEV_INDEX_SHA,
    PRIOR_MANIFEST_SHA,
    STAGE_INDEX_SHA,
    STAGE_REPLAY_SHA,
    TOKENIZER_SHA,
    load_pinned_modules,
    sha256_file,
)

# Verified RTX 5080 A2 step 40..47 losses for exact parity check (from research/babygoblin-a2-100m/receipts/train_summary_a2.json)
VERIFIED_A2_LOSSES: dict[int, float] = {
    40: 8.642191,
    41: 8.515253,
    42: 8.294165,
    43: 8.378252,
    44: 8.277051,
    45: 8.170911,
    46: 8.133975,
    47: 8.082154,
}


def _blk_fwd(blk, h, pos, mask, rotary_fn, norm_fn, use_enable_gqa: bool):
    b, t, d = h.shape
    z = norm_fn(h, blk.n1).to(torch.bfloat16)
    q = rotary_fn(F.linear(z, blk.q.weight).view(b, t, blk.h, blk.k).transpose(1, 2), pos)
    k = rotary_fn(F.linear(z, blk.kp.weight).view(b, t, blk.kv, blk.k).transpose(1, 2), pos)
    v = F.linear(z, blk.v.weight).view(b, t, blk.kv, blk.k).transpose(1, 2)
    if use_enable_gqa:
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, enable_gqa=True)
    else:
        k = k.repeat_interleave(blk.h // blk.kv, dim=1)
        v = v.repeat_interleave(blk.h // blk.kv, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    h = h + F.linear(a.transpose(1, 2).reshape(b, t, d), blk.o.weight).float()
    z = norm_fn(h, blk.n2).to(torch.bfloat16)
    g = F.silu(F.linear(z, blk.gate.weight))
    u = F.linear(z, blk.up.weight)
    return h + F.linear(g * u, blk.down.weight).float()


def fwd_loss(net, ids, pos, seg, y, sched_name, mods, *, remat=True, use_enable_gqa=False, trace_out=None):
    cx = mods["colab10m_xla"]
    c10 = mods["colab10m"]
    pk = mods["packing"]
    order = get_schedule(sched_name)
    h = net.embed(ids).float()
    mask = pk.sdpa_mask(seg)
    for vi, bid in enumerate(order):
        blk = net.blocks[bid]
        if trace_out is not None:
            trace_out.append({
                "visit_idx": vi,
                "block_id": bid,
                "param_id_n1": id(blk.n1.weight if hasattr(blk.n1, "weight") else blk.n1),
                "param_id_down": id(blk.down.weight),
            })
        if remat:
            h = checkpoint(_blk_fwd, blk, h, pos, mask, c10.rotary, cx.norm, use_enable_gqa, use_reentrant=False, preserve_rng_state=False)
        else:
            h = _blk_fwd(blk, h, pos, mask, c10.rotary, cx.norm, use_enable_gqa)
    z = F.linear(cx.norm(h, net.norm).to(torch.bfloat16), net.embed.weight.to(torch.bfloat16)).float()
    return cx.loss_sum(z, y)


def eval_dev(label, net, sched_name, dev_dir, tok, mods, device, *, max_packs_per_lane=16, use_enable_gqa=False):
    cx = mods["colab10m_xla"]
    pk = mods["packing"]
    dev_index = json.loads((dev_dir / "dev_index.json").read_text(encoding="utf-8"))
    net.eval()
    per_lane = {}
    tot_loss = tot_lbl = tot_bytes = tot_pos = 0
    t0 = time.monotonic()
    with torch.no_grad():
        for lane, meta in sorted(dev_index["lanes"].items()):
            mpath = dev_dir / meta["manifest_path"]
            msha = meta["manifest_sha256"]
            stop_cap = min(int(meta["available_positions"]), max_packs_per_lane * 2048)
            ll = lcnt = lbytes = lpos = lpacks = 0
            with pk.PackedStream(mpath, msha, "dev") as stream:
                while lpos < stop_cap:
                    pack = stream.next_pack(stop_cap)
                    if pack is None:
                        break
                    ids, pos, seg, y = cx.tensors(pack, device, 2048)
                    val = fwd_loss(net, ids, pos, seg, y, sched_name, mods, remat=False, use_enable_gqa=use_enable_gqa)
                    tids = [int(v) for v in pack["labels_at_query"] if v != -100]
                    ll += float(val.detach().cpu())
                    lcnt += len(tids)
                    lbytes += len(tok.decode(tids, skip_special_tokens=False).encode("utf-8"))
                    lpos += int(pack["nonpadding"])
                    lpacks += 1
            nll = ll / max(1, lcnt)
            per_lane[lane] = {
                "packs": lpacks, "positions": lpos, "labels": lcnt, "utf8_target_bytes": lbytes,
                "nll_nats": round(nll, 6), "nats_per_byte": round(ll / max(1, lbytes), 6),
                "perplexity": round(math.exp(min(nll, 20.0)), 4),
            }
            tot_loss += ll; tot_lbl += lcnt; tot_bytes += lbytes; tot_pos += lpos
    ov = tot_loss / max(1, tot_lbl)
    return {
        "label": label, "schedule": sched_name, "lsa_word": LSA_WORDS[sched_name],
        "max_packs_per_lane": max_packs_per_lane,
        "total_positions": tot_pos, "total_labels": tot_lbl, "total_utf8_target_bytes": tot_bytes,
        "overall_nll_nats": round(ov, 6),
        "overall_nats_per_byte": round(tot_loss / max(1, tot_bytes), 6),
        "overall_perplexity": round(math.exp(min(ov, 20.0)), 4),
        "per_lane": per_lane,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def save_ckpt(out_dir: Path, masters: dict, moments: dict, step: int, abs_pos: int, cursor: dict, records: list, eval_curve: list, entries: list, trace_sha: str, sched_name: str, *, keep_local: int = 2) -> tuple[Path, str]:
    t0 = time.monotonic()
    tag = f"group_{step:04d}_{uuid.uuid4().hex[:12]}"
    partial = out_dir / f"{tag}.partial"
    partial.mkdir(parents=True, exist_ok=True)
    # Prune oldest BEFORE writing if already at keep_local
    existing = sorted([d for d in out_dir.iterdir() if d.is_dir() and d.name.startswith("group_") and not d.name.endswith(".partial")], key=lambda d: int(d.name.split("_")[1]), reverse=True)
    for old in existing[keep_local - 1:]:
        shutil.rmtree(old, ignore_errors=True)
    params_meta = []
    for e in entries:
        name = e["name"]
        m, v = moments[name]
        fp = partial / e["file"]
        torch.save({"weight": masters[name], "m": m, "v": v}, fp)
        params_meta.append({"name": name, "shape": list(masters[name].shape), "file": e["file"], "sha256": sha256_file(fp)})
    state_p = partial / "state.pt"
    torch.save({"step": step, "absolute_positions": abs_pos, "cursor": cursor, "records": records, "eval_curve": eval_curve, "schedule": sched_name, "trace_sha256": trace_sha}, state_p)
    state_sha = sha256_file(state_p)
    manifest = {
        "schema": "babygoblin.local5080.ckpt.v1",
        "schedule": sched_name,
        "lsa_word": LSA_WORDS[sched_name],
        "trace_sha256": trace_sha,
        "step": step,
        "absolute_positions": abs_pos,
        "parameters": params_meta,
        "state": {"file": "state.pt", "sha256": state_sha},
        "state_sha256": state_sha,
    }
    (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    final = out_dir / tag
    os.replace(partial, final)
    msha = sha256_file(final / "manifest.json")
    tmp_l = out_dir / "LATEST.json.tmp"
    tmp_l.write_text(json.dumps({"directory": tag, "sha256": msha, "step": step, "absolute_positions": abs_pos}, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_l, out_dir / "LATEST.json")
    print(f"[ckpt] saved {tag} step={step} msha={msha[:12]} in {time.monotonic()-t0:.1f}s", flush=True)
    return final, msha


def hf_backup_ckpt(ckpt_dir: Path, latest_path: Path, progress_path: Path, repo: str, run_prefix: str, token_path: Path | None) -> None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and token_path is not None and token_path.is_file():
        tok = token_path.read_text(encoding="utf-8").strip()
    if not tok:
        return
    try:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
        api = HfApi(token=tok)
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        tag = latest["directory"]
        ops = [
            CommitOperationAdd(path_in_repo=f"{run_prefix}/{tag}/{p.name}", path_or_fileobj=str(p))
            for p in sorted(ckpt_dir.iterdir()) if p.is_file()
        ]
        ops.append(CommitOperationAdd(path_in_repo=f"{run_prefix}/PROGRESS.json", path_or_fileobj=str(progress_path)))
        ops.append(CommitOperationAdd(path_in_repo=f"{run_prefix}/LATEST.json", path_or_fileobj=str(latest_path)))
        # Keep newest 2 generations on HF
        remote = list(api.list_repo_files(repo, repo_type="model"))
        gens = sorted({f[len(run_prefix)+1:].split("/")[0] for f in remote if f.startswith(f"{run_prefix}/group_") and "/" in f[len(run_prefix)+1:]}, key=lambda d: int(d.split("_")[1]), reverse=True)
        for old in gens[1:]:
            if old != tag:
                pref = f"{run_prefix}/{old}/"
                for rf in remote:
                    if rf.startswith(pref):
                        ops.append(CommitOperationDelete(path_in_repo=rf))
        t0 = time.monotonic()
        api.create_commit(repo_id=repo, repo_type="model", operations=ops, commit_message=f"Backup {run_prefix}/{tag} (step {latest['step']})")
        print(f"[hf-backup] uploaded {tag} step={latest['step']} in {time.monotonic()-t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"[hf-backup] WARN: {type(exc).__name__}: {exc}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pinned-root", type=Path, required=True)
    p.add_argument("--local-data", type=Path, required=True, help="Dir containing prior_10m/, stage_100m/, dev_panel/")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--schedule", choices=("direct", "a2"), default="a2")
    p.add_argument("--target-step", type=int, default=383)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--hf-every", type=int, default=60)
    p.add_argument("--hf-repo", default="AlephFunk/aleph-10b-stage-100m-checkpoints")
    p.add_argument("--hf-prefix", default="runs/babygoblin_a2_stage100m/a2_full100m_local5080")
    p.add_argument("--hf-token-file", type=Path, default=None, help="Optional path to HF token file (or set HF_TOKEN / HF_TOKEN_FILE env var)")
    p.add_argument("--eval-steps", default="43,47,100,160,220,280,340,383")
    p.add_argument("--enable-gqa", action="store_true")
    p.add_argument("--no-parity-gate", action="store_true")
    args = p.parse_args()

    t_start = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mods = load_pinned_modules(args.pinned_root)
    c10, cx, prod, rst, rn, st = mods["colab10m"], mods["colab10m_xla"], mods["production"], mods["restart"], mods["runner"], mods["stream"]
    cfg = prod.read(c10.RECIPE)
    opt_cfg = cfg["optimizer"]
    device = torch.device("cuda:0")

    prior_ckpt = args.local_data / "prior_10m" / "group_039_7fbdb1f91cf8"
    stage_dir = args.local_data / "stage_100m"
    dev_dir = args.local_data / "dev_panel"
    assert sha256_file(prior_ckpt / "manifest.json") == PRIOR_MANIFEST_SHA
    assert sha256_file(stage_dir / "index.json") == STAGE_INDEX_SHA
    assert sha256_file(stage_dir / "REPLAY.json") == STAGE_REPLAY_SHA
    assert sha256_file(dev_dir / "dev_index.json") == DEV_INDEX_SHA
    tok_path = dev_dir / "code_tests/tokenizer.json"
    assert sha256_file(tok_path) == TOKENIZER_SHA

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    replay = json.loads((stage_dir / "REPLAY.json").read_text(encoding="utf-8"))

    # Build model deterministically in exact tpu_backend layout (2D block mats BF16, embed/norms FP32)
    torch.manual_seed(137)
    torch.cuda.manual_seed_all(137)
    arch = cfg["construction"]
    net = rst.Aleph(arch["width"], arch["vocab"], heads=arch["query_heads"], kv=arch["kv_heads"], core_ff=arch["core_ff"])
    assert sum(p.numel() for p in net.parameters()) == 999_352_320
    for mod in net.modules():
        for attr, param in list(mod._parameters.items()):
            if param is not None:
                is_mat = param.ndim >= 2 and not isinstance(mod, torch.nn.Embedding)
                mod._parameters[attr] = torch.nn.Parameter(param.detach().to(device=device, dtype=torch.bfloat16 if is_mat else torch.float32))
    named_params = list(net.named_parameters())

    # Mandatory schedule trace assertion
    probe_ids = torch.arange(16, device=device, dtype=torch.long)[None]
    probe_pos = torch.arange(16, device=device, dtype=torch.long)[None]
    probe_seg = torch.zeros((1, 16), device=device, dtype=torch.long)
    probe_y = torch.full((1, 16), -100, device=device, dtype=torch.long)
    probe_y[0, 1:] = probe_ids[0, 1:]
    visits = []
    with torch.no_grad():
        _ = fwd_loss(net, probe_ids, probe_pos, probe_seg, probe_y, args.schedule, mods, remat=False, use_enable_gqa=args.enable_gqa, trace_out=visits)
    trace = assert_and_trace(args.schedule, net, visits)
    (args.out_dir / "schedule_trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.schedule}] TRACE VERIFIED: {trace['lsa_word']} sha={trace['trace_sha256'][:12]} enable_gqa={args.enable_gqa}", flush=True)

    # Restore from local LATEST.json if resuming, else from verified prior_10m (step 39)
    masters: dict[str, torch.Tensor] = {}
    moments: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prior_man = json.loads((prior_ckpt / "manifest.json").read_text(encoding="utf-8"))
    entries = prior_man["parameters"]
    latest_path = args.out_dir / "LATEST.json"

    if latest_path.is_file():
        ptr = json.loads(latest_path.read_text(encoding="utf-8"))
        cdir = args.out_dir / ptr["directory"]
        assert sha256_file(cdir / "manifest.json") == ptr["sha256"], "resume manifest SHA mismatch"
        cman = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        st_data = torch.load(cdir / "state.pt", map_location="cpu", weights_only=False)
        for (name, p_gpu), item in zip(named_params, cman["parameters"], strict=True):
            assert name == item["name"]
            fp = cdir / item["file"]
            assert sha256_file(fp) == item["sha256"]
            blob = torch.load(fp, map_location="cpu", weights_only=True)
            masters[name] = blob["weight"].float()
            moments[name] = (blob["m"].float(), blob["v"].float())
            p_gpu.data.copy_(masters[name].to(device=device, dtype=p_gpu.dtype))
            del blob
        step = int(st_data["step"])
        stage_cursor = st_data["cursor"]
        records = list(st_data["records"])
        eval_curve = list(st_data["eval_curve"])
        print(f"[resume] restored {cdir.name} at step={step} records={len(records)}", flush=True)
    else:
        t_ld = time.monotonic()
        for (name, p_gpu), item in zip(named_params, entries, strict=True):
            assert name == item["name"]
            fp = prior_ckpt / item["file"]
            blob = torch.load(fp, map_location="cpu", weights_only=True)
            masters[name] = blob["weight"].float()
            moments[name] = (blob["m"].float(), blob["v"].float())
            p_gpu.data.copy_(masters[name].to(device=device, dtype=p_gpu.dtype))
            del blob
        step = 39
        stage_cursor = None
        records = []
        eval_curve = []
        print(f"[init] loaded verified step-39 master+moments into RAM in {time.monotonic()-t_ld:.1f}s", flush=True)
        d39 = eval_dev(f"{args.schedule}_step039", net, args.schedule, dev_dir, tok, mods, device, max_packs_per_lane=16, use_enable_gqa=args.enable_gqa)
        eval_curve.append({"step": 39, "absolute_positions": 10_000_000, **d39})
        print(f"[{args.schedule} dev@39] nll={d39['overall_nll_nats']} nats/B={d39['overall_nats_per_byte']} ppl={d39['overall_perplexity']} ({d39['wall_seconds']}s)", flush=True)

    b1, b2, eps = float(opt_cfg["beta1"]), float(opt_cfg["beta2"]), float(opt_cfg["eps"])
    wd_mat, wd_norm = float(opt_cfg["weight_decay_matrices"]), float(opt_cfg["weight_decay_norms"])
    clip_max = float(opt_cfg["clip_global_norm"])
    eval_steps = set(int(x) for x in args.eval_steps.split(",") if x.strip())

    start_sg = step - 39
    target_sg = min(len(replay["steps"]), args.target_step - 39)
    print(f"[train] {args.schedule} sg={start_sg}->{target_sg} (abs_step {step}->{39+target_sg})", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    last_saved_step = step
    last_hf_step = step

    with ExitStack() as stack:
        stream = st.StageMixedStream(stage_dir, stage_dir / "index.json", STAGE_INDEX_SHA, stack, cursor=stage_cursor)
        for sg_idx in range(start_sg, target_sg):
            cur_step = 40 + sg_idx
            emeta = replay["steps"][sg_idx]
            tg0 = time.monotonic()
            packs, denom, meta = st.collect_stage_group(
                stream, int(emeta["stage_stop"]),
                expected_digest=emeta["sha256"], expected_labels=int(emeta["labels"]),
            )
            den = torch.tensor(float(denom), device=device, dtype=torch.float32)
            net.train()
            for _, p_gpu in named_params:
                p_gpu.grad = None
            lane_loss = defaultdict(float)
            for lane, pack, _k in packs:
                ids, pos, seg, y = cx.tensors(pack, device, stream.context)
                num = fwd_loss(net, ids, pos, seg, y, args.schedule, mods, remat=True, use_enable_gqa=args.enable_gqa)
                (num / den).backward()
                lane_loss[lane] += float(num.detach().cpu())

            t_opt0 = time.monotonic()
            sq_norms = [p_gpu.grad.float().square().sum() for _, p_gpu in named_params]
            gnorm = float(torch.stack(sq_norms).sum().sqrt().detach().cpu())
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"nonfinite gnorm at step {cur_step}: {gnorm}")
            clip = min(1.0, clip_max / (gnorm + 1e-6))
            bc1 = 1.0 - b1 ** cur_step
            bc2 = math.sqrt(1.0 - b2 ** cur_step)
            abs_stop = int(meta["absolute_stop"])
            rate = rn.compute_absolute_lr(cfg, abs_stop)

            with torch.no_grad():
                for name, p_gpu in named_params:
                    g = p_gpu.grad.detach().cpu().float().mul_(clip)
                    p_gpu.grad = None
                    w = masters[name]
                    m, v = moments[name]
                    m.lerp_(g, 1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    decay = wd_mat if w.ndim >= 2 else wd_norm
                    w.mul_(1.0 - rate * decay)
                    w.addcdiv_(m, v.sqrt().div_(bc2).add_(eps), value=-(rate / bc1))
                    p_gpu.data.copy_(w.to(device=device, dtype=p_gpu.dtype))
            t_opt = time.monotonic() - t_opt0
            total_loss = sum(lane_loss.values()) / float(denom)
            assert math.isfinite(total_loss)
            dt = max(1e-6, time.monotonic() - tg0)
            peak_alloc = torch.cuda.max_memory_allocated(device) / 1e9
            peak_res = torch.cuda.max_memory_reserved(device) / 1e9

            # Exact parity check on steps 40..47 against verified local A2 receipt
            if not args.no_parity_gate and args.schedule == "a2" and cur_step in VERIFIED_A2_LOSSES:
                diff = abs(total_loss - VERIFIED_A2_LOSSES[cur_step])
                if diff > 0.0005:
                    raise AssertionError(f"parity gate failed at step {cur_step}: {total_loss} vs {VERIFIED_A2_LOSSES[cur_step]} (diff={diff:.6f})")

            step = cur_step
            rec = {
                "step": step, "stage_group": sg_idx + 1, "absolute_stop": abs_stop,
                "positions": meta["positions"], "labels": denom, "packs": meta["packs"],
                "sha256": meta["sha256"], "loss": round(total_loss, 6), "gradient_norm": round(gnorm, 4),
                "lr": rate, "update_wall_seconds": round(dt, 2), "adamw_host_seconds": round(t_opt, 2),
                "useful_pos_per_s": round(meta["positions"] / dt, 1),
                "peak_alloc_gb": round(peak_alloc, 3), "peak_res_gb": round(peak_res, 3),
                "lane_loss_sums": dict(sorted(lane_loss.items())),
            }
            records.append(rec)
            elapsed_h = (time.monotonic() - t_start) / 3600.0
            rem_steps = target_sg - (sg_idx + 1)
            eta_h = (rem_steps * (sum(r["update_wall_seconds"] for r in records[-min(5, len(records)):]) / min(5, len(records)))) / 3600.0
            print(
                f"[{args.schedule} g={step:03d}/{39+target_sg}] stop={abs_stop} loss={total_loss:.6f} gnorm={gnorm:.4f} "
                f"lr={rate:.3e} dt={dt:.1f}s (opt={t_opt:.1f}s) pos/s={rec['useful_pos_per_s']:.1f} peak={peak_alloc:.2f}GB eta={eta_h:.2f}h",
                flush=True,
            )

            if step in eval_steps or sg_idx + 1 == target_sg:
                packs_eval = 128 if step == 383 else 16
                de = eval_dev(f"{args.schedule}_step{step:03d}", net, args.schedule, dev_dir, tok, mods, device, max_packs_per_lane=packs_eval, use_enable_gqa=args.enable_gqa)
                eval_curve.append({"step": step, "absolute_positions": abs_stop, **de})
                print(f"[{args.schedule} dev@{step} packs={packs_eval}] nll={de['overall_nll_nats']} nats/B={de['overall_nats_per_byte']} ppl={de['overall_perplexity']} ({de['wall_seconds']}s)", flush=True)

            prog_path = args.out_dir / "PROGRESS.json"
            prog_path.write_text(json.dumps({
                "schema": "babygoblin.local5080.full100m.progress.v1",
                "schedule": args.schedule, "lsa_word": LSA_WORDS[args.schedule],
                "trace_sha256": trace["trace_sha256"], "completed_step": step,
                "absolute_positions": abs_stop, "stage_complete": (step == 383),
                "session_wall_seconds": round(time.monotonic() - t_start, 2),
                "records": records, "eval_curve": eval_curve,
            }, indent=2) + "\n", encoding="utf-8")

            is_last = (sg_idx + 1) == target_sg
            if is_last or (step - last_saved_step) >= args.save_every or step == 47:
                cdir, _msha = save_ckpt(args.out_dir, masters, moments, step, abs_stop, stream.cursor(), records, eval_curve, entries, trace["trace_sha256"], args.schedule, keep_local=2)
                last_saved_step = step
                if is_last or (step - last_hf_step) >= args.hf_every:
                    hf_backup_ckpt(cdir, args.out_dir / "LATEST.json", prog_path, args.hf_repo, args.hf_prefix, args.hf_token_file)
                    last_hf_step = step

    # Export native FP32 + execution-order llama24 BF16 when step 383 completes!
    if step == 383:
        exp_dir = args.out_dir / "export_step383"
        l24_dir = exp_dir / "llama24"
        l24_dir.mkdir(parents=True, exist_ok=True)
        l24_sd = build_llama24_state_dict(masters, args.schedule, dtype=torch.bfloat16)
        save_file(l24_sd, str(l24_dir / "model.safetensors"))
        (l24_dir / "config.json").write_text(json.dumps(llama24_config(), indent=1) + "\n", encoding="utf-8")
        shutil.copyfile(tok_path, l24_dir / "tokenizer.json")
        man = {
            "schema": "babygoblin.export_manifest.v1",
            "schedule": args.schedule,
            "lsa_word": LSA_WORDS[args.schedule],
            "execution_order": list(get_schedule(args.schedule)),
            "step": 383,
            "absolute_positions": 100_000_000,
            "llama24_sha256": sha256_file(l24_dir / "model.safetensors"),
            "llama24_bytes": (l24_dir / "model.safetensors").stat().st_size,
        }
        (exp_dir / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        print(f"[export] llama24/ exported OK sha256={man['llama24_sha256']}", flush=True)

    print(f"[DONE] step={step} wall={(time.monotonic()-t_start)/3600:.2f}h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
