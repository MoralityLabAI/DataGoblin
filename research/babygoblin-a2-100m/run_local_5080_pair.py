"""Low-RAM (<2 GB host RAM), low-VRAM (<7.3 GB GPU VRAM) EXACT BabyGoblin Direct vs A2 runner for local RTX 5080.

Preserves 100% mathematical fidelity to MoralityLabAI/DataGoblin@c47d40dc:
  - Initializes weights, FP32 AdamW (m, v), RNG, and step=39 directly from verified group_039_7fbdb1f91cf8
    (manifest SHA-256 aca6d5c46301b6bedda375ad3f597dcff29aa4bd7fd1ed0c97677e678a9858ab)
  - Feeds exact stage_100m ordered stream (index 194a8b0f..., replay 41a18f99..., context 2048)
  - Uses BF16 2D block weights + FP32 embed/norms on GPU (exact tpu_backend.py layout, 2.23 GB)
  - Uses fused F.scaled_dot_product_attention with exact document-isolated causal sdpa_mask
  - Streams each parameter's FP32 {weight, m, v} shard from disk one-at-a-time during AdamW update
    (peak host RAM < 1.5 GB; exact FP32 master weights & exact FP32 AdamW moments; zero approximations!)
  - Asserts & logs instrumented 24-visit schedule trace BEFORE step 40
  - Evaluates strictly disjoint dev_panel (both nll_nats AND exact target-label UTF-8 nats/byte)
  - Exports unrolled execution-order llama24/ BF16 weights for exact paired GoblinBench v5 scoring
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


def _blk_fwd_bf16_sdpa(blk, h, pos, mask, rotary_fn, norm_fn):
    b, t, d = h.shape
    z = norm_fn(h, blk.n1).to(torch.bfloat16)
    q = rotary_fn(F.linear(z, blk.q.weight).view(b, t, blk.h, blk.k).transpose(1, 2), pos)
    k = rotary_fn(F.linear(z, blk.kp.weight).view(b, t, blk.kv, blk.k).transpose(1, 2), pos)
    v = F.linear(z, blk.v.weight).view(b, t, blk.kv, blk.k).transpose(1, 2)
    k = k.repeat_interleave(blk.h // blk.kv, dim=1)
    v = v.repeat_interleave(blk.h // blk.kv, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    h = h + F.linear(a.transpose(1, 2).reshape(b, t, d), blk.o.weight).float()
    z = norm_fn(h, blk.n2).to(torch.bfloat16)
    g = F.silu(F.linear(z, blk.gate.weight))
    u = F.linear(z, blk.up.weight)
    return h + F.linear(g * u, blk.down.weight).float()


def fwd_loss(net, ids, pos, seg, y, sched_name, mods, *, remat=True, trace_out=None):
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
            h = checkpoint(_blk_fwd_bf16_sdpa, blk, h, pos, mask, c10.rotary, cx.norm, use_reentrant=False, preserve_rng_state=False)
        else:
            h = _blk_fwd_bf16_sdpa(blk, h, pos, mask, c10.rotary, cx.norm)
    z = F.linear(cx.norm(h, net.norm).to(torch.bfloat16), net.embed.weight.to(torch.bfloat16)).float()
    return cx.loss_sum(z, y)


def eval_dev(label, net, sched_name, dev_dir, tok, mods, device, *, max_packs_per_lane=128):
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
                    val = fwd_loss(net, ids, pos, seg, y, sched_name, mods, remat=False)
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
        "total_positions": tot_pos, "total_labels": tot_lbl, "total_utf8_target_bytes": tot_bytes,
        "overall_nll_nats": round(ov, 6),
        "overall_nats_per_byte": round(tot_loss / max(1, tot_bytes), 6),
        "overall_perplexity": round(math.exp(min(ov, 20.0)), 4),
        "per_lane": per_lane,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def _streaming_adamw_update(
    named_params: list[tuple[str, torch.nn.Parameter]],
    src_shards: list[Path],
    dst_shards: list[Path],
    entries: list[dict[str, Any]],
    step: int,
    rate: float,
    opt_cfg: dict[str, Any],
) -> float:
    """Exact FP32 AdamW streamed one parameter shard at a time (peak host RAM < 1.5 GB)."""
    b1, b2, eps = float(opt_cfg["beta1"]), float(opt_cfg["beta2"]), float(opt_cfg["eps"])
    wd_mat, wd_norm = float(opt_cfg["weight_decay_matrices"]), float(opt_cfg["weight_decay_norms"])
    clip_max = float(opt_cfg["clip_global_norm"])

    # Global FP32 grad norm on GPU (zero host RAM)
    sq_norms = []
    for _, p in named_params:
        assert p.grad is not None, "missing grad"
        sq_norms.append(p.grad.float().square().sum())
    gnorm = float(torch.stack(sq_norms).sum().sqrt().detach().cpu())
    if not math.isfinite(gnorm):
        raise FloatingPointError(f"nonfinite global grad norm: {gnorm}")
    clip = min(1.0, clip_max / (gnorm + 1e-6))
    bc1 = 1.0 - b1 ** step
    bc2 = math.sqrt(1.0 - b2 ** step)

    with torch.no_grad():
        for (name, p), sp, dp, entry in zip(named_params, src_shards, dst_shards, entries, strict=True):
            assert entry["name"] == name
            blob = torch.load(sp, map_location="cpu", weights_only=True)
            w = blob["weight"].float()
            m = blob["m"].float()
            v = blob["v"].float()
            g = p.grad.detach().cpu().float() * clip
            p.grad = None
            m.lerp_(g, 1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            decay = wd_mat if w.ndim >= 2 else wd_norm
            w.mul_(1.0 - rate * decay)
            w.add_(-(rate / bc1) * m / (v.sqrt() / bc2 + eps))
            tmp = dp.with_suffix(".pt.tmp")
            torch.save({"weight": w, "m": m, "v": v}, tmp)
            os.replace(tmp, dp)
            p.data.copy_(w.to(device=p.device, dtype=p.dtype))
            del blob, w, m, v, g
    return gnorm


def run_arm(args, sched_name: str, mods: dict[str, Any], tok: Any) -> dict[str, Any]:
    t_arm = time.monotonic()
    c10 = mods["colab10m"]
    cx = mods["colab10m_xla"]
    prod = mods["production"]
    rst = mods["restart"]
    rn = mods["runner"]
    st = mods["stream"]

    cfg = prod.read(c10.RECIPE)
    device = torch.device("cuda:0")
    out_dir = args.out_root / f"arm_{sched_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_dir = args.scratch_opt_dir / f"opt_{sched_name}"
    opt_dir.mkdir(parents=True, exist_ok=True)

    prior_ckpt = args.prior_dir / "group_039_7fbdb1f91cf8"
    man_path = prior_ckpt / "manifest.json"
    assert sha256_file(man_path) == PRIOR_MANIFEST_SHA, "prior manifest SHA mismatch"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    entries = man["parameters"]

    # Deterministic init then load exact step-39 working weights directly from prior shards
    torch.manual_seed(137)
    torch.cuda.manual_seed_all(137)
    arch = cfg["construction"]
    net = rst.Aleph(arch["width"], arch["vocab"], heads=arch["query_heads"], kv=arch["kv_heads"], core_ff=arch["core_ff"])
    assert sum(p.numel() for p in net.parameters()) == 999_352_320

    # Convert to exact tpu_backend layout (2D block mats BF16, embed/norms FP32) and load weights
    for mod in net.modules():
        for attr, param in list(mod._parameters.items()):
            if param is not None:
                is_mat = param.ndim >= 2 and not isinstance(mod, torch.nn.Embedding)
                mod._parameters[attr] = torch.nn.Parameter(param.detach().to(device=device, dtype=torch.bfloat16 if is_mat else torch.float32))
    named_params = list(net.named_parameters())
    assert len(named_params) == len(entries)

    with torch.no_grad():
        for (name, p), e in zip(named_params, entries, strict=True):
            assert name == e["name"]
            blob = torch.load(prior_ckpt / e["file"], map_location="cpu", weights_only=True)
            p.data.copy_(blob["weight"].to(device=device, dtype=p.dtype))
            del blob

    # Mandatory schedule trace assertion before step 40!
    probe_ids = torch.arange(16, device=device, dtype=torch.long)[None]
    probe_pos = torch.arange(16, device=device, dtype=torch.long)[None]
    probe_seg = torch.zeros((1, 16), device=device, dtype=torch.long)
    probe_y = torch.full((1, 16), -100, device=device, dtype=torch.long)
    probe_y[0, 1:] = probe_ids[0, 1:]
    visits = []
    with torch.no_grad():
        _ = fwd_loss(net, probe_ids, probe_pos, probe_seg, probe_y, sched_name, mods, remat=False, trace_out=visits)
    trace = assert_and_trace(sched_name, net, visits)
    (out_dir / "schedule_trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print(f"[{sched_name}] TRACE VERIFIED: {trace['lsa_word']} order={trace['actual_order']} sha={trace['trace_sha256'][:12]}", flush=True)

    # Restore exact RNG state from prior state.pt
    prior_state = torch.load(prior_ckpt / "state.pt", map_location="cpu", weights_only=False)
    rst.restore_rng(prior_state["rng"]["host"])
    del prior_state
    gc.collect()

    index_path = args.stage_dir / "index.json"
    replay_path = args.stage_dir / "REPLAY.json"
    index_sha = sha256_file(index_path)
    replay_sha = sha256_file(replay_path)
    assert index_sha == STAGE_INDEX_SHA
    assert replay_sha == STAGE_REPLAY_SHA
    replay = json.loads(replay_path.read_text(encoding="utf-8"))

    # Dev eval at step 39 (initial state under this schedule)
    eval_curve = []
    if not args.skip_step39_eval:
        d39 = eval_dev(f"{sched_name}_step039", net, sched_name, args.dev_dir, tok, mods, device, max_packs_per_lane=args.dev_packs_per_lane)
        eval_curve.append({"step": 39, "absolute_positions": 10_000_000, **d39})
        print(f"[{sched_name} dev@39] nll={d39['overall_nll_nats']} nats/B={d39['overall_nats_per_byte']} ppl={d39['overall_perplexity']} ({d39['wall_seconds']}s)", flush=True)

    # Training loop
    torch.cuda.reset_peak_memory_stats(device)
    records = []
    eval_steps = set(int(x) for x in args.eval_steps.split(",") if x.strip())
    src_shards = [prior_ckpt / e["file"] for e in entries]
    dst_shards = [opt_dir / e["file"] for e in entries]

    with ExitStack() as stack:
        stream = st.StageMixedStream(args.stage_dir, index_path, index_sha, stack, cursor=None)
        for sg_idx in range(args.num_groups):
            step = 40 + sg_idx
            emeta = replay["steps"][sg_idx]
            tg0 = time.monotonic()
            packs, denom, meta = st.collect_stage_group(
                stream, int(emeta["stage_stop"]),
                expected_digest=emeta["sha256"], expected_labels=int(emeta["labels"]),
            )
            den = torch.tensor(float(denom), device=device, dtype=torch.float32)
            net.train()
            for _, p in named_params:
                p.grad = None
            lane_loss = defaultdict(float)
            lane_cnt = defaultdict(int)
            for lane, pack, k in packs:
                ids, pos, seg, y = cx.tensors(pack, device, stream.context)
                num = fwd_loss(net, ids, pos, seg, y, sched_name, mods, remat=True)
                (num / den).backward()
                lane_loss[lane] += float(num.detach().cpu())
                lane_cnt[lane] += k

            t_opt0 = time.monotonic()
            abs_stop = int(meta["absolute_stop"])
            rate = rn.compute_absolute_lr(cfg, abs_stop)
            gnorm = _streaming_adamw_update(
                named_params, src_shards if sg_idx == 0 else dst_shards, dst_shards, entries, step, rate, cfg["optimizer"],
            )
            t_opt = time.monotonic() - t_opt0
            total_loss = sum(lane_loss.values()) / float(denom)
            assert math.isfinite(total_loss)
            dt = max(1e-6, time.monotonic() - tg0)
            peak_alloc = torch.cuda.max_memory_allocated(device) / 1e9
            peak_res = torch.cuda.max_memory_reserved(device) / 1e9
            rec = {
                "step": step, "stage_group": sg_idx + 1, "absolute_stop": abs_stop,
                "positions": meta["positions"], "labels": denom, "packs": meta["packs"],
                "sha256": meta["sha256"], "loss": round(total_loss, 6), "gradient_norm": round(gnorm, 4),
                "lr": rate, "update_wall_seconds": round(dt, 2), "adamw_stream_seconds": round(t_opt, 2),
                "useful_pos_per_s": round(meta["positions"] / dt, 1),
                "peak_alloc_gb": round(peak_alloc, 3), "peak_res_gb": round(peak_res, 3),
                "lane_loss_sums": dict(sorted(lane_loss.items())),
                "lane_label_counts": dict(sorted(lane_cnt.items())),
            }
            records.append(rec)
            print(
                f"[{sched_name} g={step:03d}] stop={abs_stop} loss={total_loss:.6f} gnorm={gnorm:.4f} "
                f"lr={rate:.3e} dt={dt:.1f}s (opt={t_opt:.1f}s) pos/s={rec['useful_pos_per_s']:.1f} peak={peak_alloc:.2f}GB",
                flush=True,
            )
            if step in eval_steps or sg_idx + 1 == args.num_groups:
                de = eval_dev(f"{sched_name}_step{step:03d}", net, sched_name, args.dev_dir, tok, mods, device, max_packs_per_lane=args.dev_packs_per_lane)
                eval_curve.append({"step": step, "absolute_positions": abs_stop, **de})
                print(f"[{sched_name} dev@{step}] nll={de['overall_nll_nats']} nats/B={de['overall_nats_per_byte']} ppl={de['overall_perplexity']} ({de['wall_seconds']}s)", flush=True)
            (out_dir / "progress.json").write_text(json.dumps({
                "schedule": sched_name, "lsa_word": LSA_WORDS[sched_name],
                "trace_sha256": trace["trace_sha256"], "records": records, "eval_curve": eval_curve,
            }, indent=2) + "\n", encoding="utf-8")

    # Export BF16 llama24 checkpoint in exact execution order for GoblinBench v5 scoring!
    if args.export_llama24:
        exp_dir = out_dir / "llama24"
        exp_dir.mkdir(parents=True, exist_ok=True)
        native_sd = {k: v.detach().cpu().float() for k, v in net.state_dict().items()}
        l24_sd = build_llama24_state_dict(native_sd, sched_name, dtype=torch.bfloat16)
        save_file(l24_sd, str(exp_dir / "model.safetensors"))
        (exp_dir / "config.json").write_text(json.dumps(llama24_config(), indent=1) + "\n", encoding="utf-8")
        # Copy tokenizer JSON
        tok_src = args.dev_dir / "code_tests/tokenizer.json"
        shutil.copyfile(tok_src, exp_dir / "tokenizer.json")
        del native_sd, l24_sd

    # Clean up 12 GB streaming optimizer shards if requested so C: stays healthy!
    if not args.keep_opt_shards:
        shutil.rmtree(opt_dir, ignore_errors=True)

    summary = {
        "schedule": sched_name,
        "lsa_word": LSA_WORDS[sched_name],
        "trace_sha256": trace["trace_sha256"],
        "start_step": 39,
        "end_step": 39 + args.num_groups,
        "new_positions": sum(r["positions"] for r in records),
        "new_labels": sum(r["labels"] for r in records),
        "total_wall_seconds": round(time.monotonic() - t_arm, 2),
        "peak_alloc_gb": max(r["peak_alloc_gb"] for r in records),
        "peak_res_gb": max(r["peak_res_gb"] for r in records),
        "records": records,
        "eval_curve": eval_curve,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pinned-root", type=Path, required=True)
    p.add_argument("--prior-dir", type=Path, required=True)
    p.add_argument("--stage-dir", type=Path, required=True)
    p.add_argument("--dev-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--scratch-opt-dir", type=Path, required=True)
    p.add_argument("--arms", default="direct,a2")
    p.add_argument("--num-groups", type=int, default=8, help="8 groups = 2.097M pos (~13 min/arm); 38 groups = 9.961M pos (~63 min/arm)")
    p.add_argument("--eval-steps", default="43,47")
    p.add_argument("--dev-packs-per-lane", type=int, default=16, help="16 packs/lane = 131k dev tokens (~6s eval); 128 = full 1.0M tokens")
    p.add_argument("--skip-step39-eval", action="store_true")
    p.add_argument("--export-llama24", action="store_true")
    p.add_argument("--keep-opt-shards", action="store_true")
    args = p.parse_args()

    from tokenizers import Tokenizer
    tok_path = args.dev_dir / "code_tests/tokenizer.json"
    assert sha256_file(tok_path) == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(tok_path))
    mods = load_pinned_modules(args.pinned_root)

    out = {}
    for arm in [x.strip() for x in args.arms.split(",") if x.strip()]:
        out[arm] = run_arm(args, arm, mods, tok)

    (args.out_root / "paired_summary.json").write_text(json.dumps({
        "schema": "babygoblin.local5080.paired_summary.v1",
        "num_groups": args.num_groups,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in out.items()},
    }, indent=2) + "\n", encoding="utf-8")
    print("[DONE] all requested arms finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
