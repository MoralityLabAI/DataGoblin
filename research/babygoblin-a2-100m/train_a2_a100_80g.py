"""Blazing-fast GPU-resident exact full-100M BabyGoblin A2 trainer for Hyperstack A100-80G.

Preserves 100% identical math to train_a2_full100m_5080.py (BF16 2D working mats, FP32 master + FP32
AdamW m/v, exact schedule trace, exact parity check against verified step 40..47 losses), while keeping
masters & moments resident on the 80 GB HBM2e GPU and disabling activation checkpointing for ~10-20x speedup.
"""
from __future__ import annotations

import argparse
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

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from export_llama24 import build_llama24_state_dict, llama24_config
from schedule_spec import LSA_WORDS, assert_and_trace, get_schedule
from train_a2_full100m_5080 import (
    VERIFIED_A2_LOSSES,
    eval_dev,
    fwd_loss,
    hf_backup_ckpt,
)
from train_a2_stage100m import (
    DEV_INDEX_SHA,
    PRIOR_MANIFEST_SHA,
    STAGE_INDEX_SHA,
    STAGE_REPLAY_SHA,
    TOKENIZER_SHA,
    load_pinned_modules,
    sha256_file,
)


def save_ckpt_cpu(out_dir: Path, masters: dict, moments: dict, step: int, abs_pos: int, cursor: dict, records: list, eval_curve: list, entries: list, trace_sha: str, sched_name: str, *, keep_local: int = 2) -> tuple[Path, str]:
    t0 = time.monotonic()
    tag = f"group_{step:04d}_{uuid.uuid4().hex[:12]}"
    partial = out_dir / f"{tag}.partial"
    partial.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [d for d in out_dir.iterdir() if d.is_dir() and d.name.startswith("group_") and not d.name.endswith(".partial")],
        key=lambda d: int(d.name.split("_")[1]),
        reverse=True,
    )
    for old in existing[keep_local - 1:]:
        shutil.rmtree(old, ignore_errors=True)
    params_meta = []
    for e in entries:
        name = e["name"]
        m, v = moments[name]
        fp = partial / e["file"]
        torch.save({"weight": masters[name].detach().cpu(), "m": m.detach().cpu(), "v": v.detach().cpu()}, fp)
        params_meta.append({"name": name, "shape": list(masters[name].shape), "file": e["file"], "sha256": sha256_file(fp)})
    state_p = partial / "state.pt"
    torch.save({"step": step, "absolute_positions": abs_pos, "cursor": cursor, "records": records, "eval_curve": eval_curve, "schedule": sched_name, "trace_sha256": trace_sha}, state_p)
    state_sha = sha256_file(state_p)
    manifest = {
        "schema": "babygoblin.a100.ckpt.v1",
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


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pinned-root", type=Path, required=True)
    p.add_argument("--local-data", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--schedule", choices=("direct", "a2"), default="a2")
    p.add_argument("--target-step", type=int, default=383)
    p.add_argument("--save-every", type=int, default=40)
    p.add_argument("--hf-every", type=int, default=40)
    p.add_argument("--hf-repo", default="AlephFunk/aleph-10b-stage-100m-checkpoints")
    p.add_argument("--hf-prefix", default="runs/babygoblin_a2_stage100m/a2_full100m_a100")
    p.add_argument("--hf-token-file", type=Path, default=Path("/root/.hf_token"))
    p.add_argument("--eval-steps", default="100,180,260,340,383")
    p.add_argument("--max-wall-minutes", type=float, default=62.0)
    p.add_argument("--enable-gqa", action="store_true")
    p.add_argument("--remat", action="store_true", help="Enable activation checkpointing if VRAM tight")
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
    assert sha256_file(stage_dir / "index.json") == STAGE_INDEX_SHA
    assert sha256_file(stage_dir / "REPLAY.json") == STAGE_REPLAY_SHA
    assert sha256_file(dev_dir / "dev_index.json") == DEV_INDEX_SHA
    tok_path = dev_dir / "code_tests/tokenizer.json"
    assert sha256_file(tok_path) == TOKENIZER_SHA

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    replay = json.loads((stage_dir / "REPLAY.json").read_text(encoding="utf-8"))

    torch.manual_seed(137)
    torch.cuda.manual_seed_all(137)
    arch = cfg["construction"]
    net = rst.Aleph(arch["width"], arch["vocab"], heads=arch["query_heads"], kv=arch["kv_heads"], core_ff=arch["core_ff"])
    assert sum(p_.numel() for p_ in net.parameters()) == 999_352_320
    for mod in net.modules():
        for attr, param in list(mod._parameters.items()):
            if param is not None:
                is_mat = param.ndim >= 2 and not isinstance(mod, torch.nn.Embedding)
                mod._parameters[attr] = torch.nn.Parameter(param.detach().to(device=device, dtype=torch.bfloat16 if is_mat else torch.float32))
    named_params = list(net.named_parameters())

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
    print(f"[{args.schedule}] TRACE VERIFIED: {trace['lsa_word']} sha={trace['trace_sha256'][:12]} remat={args.remat} gqa={args.enable_gqa}", flush=True)

    masters: dict[str, torch.Tensor] = {}
    moments: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    latest_path = args.out_dir / "LATEST.json"

    t_ld = time.monotonic()
    if latest_path.is_file():
        ptr = json.loads(latest_path.read_text(encoding="utf-8"))
        cdir = args.out_dir / ptr["directory"]
        assert sha256_file(cdir / "manifest.json") == ptr["sha256"], "resume manifest SHA mismatch"
        cman = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        entries = cman["parameters"]
        st_data = torch.load(cdir / "state.pt", map_location="cpu", weights_only=False)
        for (name, p_gpu), item in zip(named_params, entries, strict=True):
            assert name == item["name"]
            fp = cdir / item["file"]
            assert sha256_file(fp) == item["sha256"]
            blob = torch.load(fp, map_location="cpu", weights_only=True)
            w = blob["weight"].to(device=device, dtype=torch.float32)
            m = blob["m"].to(device=device, dtype=torch.float32)
            v = blob["v"].to(device=device, dtype=torch.float32)
            masters[name] = w
            moments[name] = (m, v)
            p_gpu.data.copy_(w.to(dtype=p_gpu.dtype))
            del blob
        step = int(st_data["step"])
        stage_cursor = st_data["cursor"]
        records = list(st_data["records"])
        eval_curve = list(st_data["eval_curve"])
        print(f"[resume] loaded {cdir.name} step={step} onto GPU HBM2e in {time.monotonic()-t_ld:.1f}s (alloc={torch.cuda.memory_allocated()/1e9:.2f}GB)", flush=True)
    else:
        assert sha256_file(prior_ckpt / "manifest.json") == PRIOR_MANIFEST_SHA
        prior_man = json.loads((prior_ckpt / "manifest.json").read_text(encoding="utf-8"))
        entries = prior_man["parameters"]
        for (name, p_gpu), item in zip(named_params, entries, strict=True):
            assert name == item["name"]
            fp = prior_ckpt / item["file"]
            blob = torch.load(fp, map_location="cpu", weights_only=True)
            w = blob["weight"].to(device=device, dtype=torch.float32)
            m = blob["m"].to(device=device, dtype=torch.float32)
            v = blob["v"].to(device=device, dtype=torch.float32)
            masters[name] = w
            moments[name] = (m, v)
            p_gpu.data.copy_(w.to(dtype=p_gpu.dtype))
            del blob
        step = 39
        stage_cursor = None
        records = []
        eval_curve = []
        print(f"[init] loaded prior_10m step=39 onto GPU HBM2e in {time.monotonic()-t_ld:.1f}s (alloc={torch.cuda.memory_allocated()/1e9:.2f}GB)", flush=True)

    b1, b2, eps = float(opt_cfg["beta1"]), float(opt_cfg["beta2"]), float(opt_cfg["eps"])
    wd_mat, wd_norm = float(opt_cfg["weight_decay_matrices"]), float(opt_cfg["weight_decay_norms"])
    clip_max = float(opt_cfg["clip_global_norm"])
    eval_steps = set(int(x) for x in args.eval_steps.split(",") if x.strip())

    start_sg = step - 39
    target_sg = min(len(replay["steps"]), args.target_step - 39)
    print(f"[train-A100] {args.schedule} sg={start_sg}->{target_sg} (abs_step {step}->{39+target_sg}) max_wall={args.max_wall_minutes}m", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    last_saved_step = step
    last_hf_step = step
    hit_wall = False

    with ExitStack() as stack:
        stream = st.StageMixedStream(stage_dir, stage_dir / "index.json", STAGE_INDEX_SHA, stack, cursor=stage_cursor)
        for sg_idx in range(start_sg, target_sg):
            if (time.monotonic() - t_start) / 60.0 >= args.max_wall_minutes:
                print(f"[wall-guard] Reached {args.max_wall_minutes}m budget at step={step}; saving & backing up!", flush=True)
                hit_wall = True
                break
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
                num = fwd_loss(net, ids, pos, seg, y, args.schedule, mods, remat=args.remat, use_enable_gqa=args.enable_gqa)
                (num / den).backward()
                lane_loss[lane] += float(num.detach())

            t_opt0 = time.monotonic()
            sq_norms = [p_gpu.grad.float().square().sum() for _, p_gpu in named_params]
            gnorm = float(torch.stack(sq_norms).sum().sqrt().item())
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"nonfinite gnorm at step {cur_step}: {gnorm}")
            clip = min(1.0, clip_max / (gnorm + 1e-6))
            bc1 = 1.0 - b1 ** cur_step
            bc2 = math.sqrt(1.0 - b2 ** cur_step)
            abs_stop = int(meta["absolute_stop"])
            rate = rn.compute_absolute_lr(cfg, abs_stop)

            with torch.no_grad():
                for name, p_gpu in named_params:
                    g = p_gpu.grad.float().mul_(clip)
                    p_gpu.grad = None
                    w = masters[name]
                    m, v = moments[name]
                    m.lerp_(g, 1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    decay = wd_mat if w.ndim >= 2 else wd_norm
                    w.mul_(1.0 - rate * decay)
                    w.addcdiv_(m, v.sqrt().div_(bc2).add_(eps), value=-(rate / bc1))
                    p_gpu.data.copy_(w.to(dtype=p_gpu.dtype))
            t_opt = time.monotonic() - t_opt0
            total_loss = sum(lane_loss.values()) / float(denom)
            assert math.isfinite(total_loss)
            dt = max(1e-6, time.monotonic() - tg0)
            peak_alloc = torch.cuda.max_memory_allocated(device) / 1e9

            if not args.no_parity_gate and args.schedule == "a2" and cur_step in VERIFIED_A2_LOSSES:
                diff = abs(total_loss - VERIFIED_A2_LOSSES[cur_step])
                if diff > 0.0005:
                    raise AssertionError(f"parity gate failed at step {cur_step}: {total_loss} vs {VERIFIED_A2_LOSSES[cur_step]} (diff={diff:.6f})")

            step = cur_step
            rec = {
                "step": step, "stage_group": sg_idx + 1, "absolute_stop": abs_stop,
                "positions": meta["positions"], "labels": denom, "packs": meta["packs"],
                "sha256": meta["sha256"], "loss": round(total_loss, 6), "gradient_norm": round(gnorm, 4),
                "lr": rate, "update_wall_seconds": round(dt, 2), "adamw_gpu_seconds": round(t_opt, 2),
                "useful_pos_per_s": round(meta["positions"] / dt, 1),
                "peak_alloc_gb": round(peak_alloc, 3),
                "lane_loss_sums": dict(sorted(lane_loss.items())),
            }
            records.append(rec)
            rem_steps = target_sg - (sg_idx + 1)
            avg_dt = sum(r["update_wall_seconds"] for r in records[-min(5, len(records)):]) / min(5, len(records))
            eta_m = (rem_steps * avg_dt) / 60.0
            print(
                f"[{args.schedule} g={step:03d}/{39+target_sg}] loss={total_loss:.6f} gnorm={gnorm:.4f} "
                f"dt={dt:.2f}s (opt={t_opt:.2f}s) pos/s={rec['useful_pos_per_s']:.0f} peak={peak_alloc:.1f}GB eta={eta_m:.1f}m",
                flush=True,
            )

            if step in eval_steps or sg_idx + 1 == target_sg:
                packs_eval = 128 if step == 383 else 16
                de = eval_dev(f"{args.schedule}_step{step:03d}", net, args.schedule, dev_dir, tok, mods, device, max_packs_per_lane=packs_eval, use_enable_gqa=args.enable_gqa)
                eval_curve.append({"step": step, "absolute_positions": abs_stop, **de})
                print(f"[{args.schedule} dev@{step} packs={packs_eval}] nll={de['overall_nll_nats']} nats/B={de['overall_nats_per_byte']} ppl={de['overall_perplexity']} ({de['wall_seconds']}s)", flush=True)

            prog_path = args.out_dir / "PROGRESS.json"
            prog_path.write_text(json.dumps({
                "schema": "babygoblin.a100.full100m.progress.v1",
                "schedule": args.schedule, "lsa_word": LSA_WORDS[args.schedule],
                "trace_sha256": trace["trace_sha256"], "completed_step": step,
                "absolute_positions": abs_stop, "stage_complete": (step == 383),
                "session_wall_seconds": round(time.monotonic() - t_start, 2),
                "records": records, "eval_curve": eval_curve,
            }, indent=2) + "\n", encoding="utf-8")

            is_last = (sg_idx + 1) == target_sg
            if is_last or (step - last_saved_step) >= args.save_every:
                cdir, _msha = save_ckpt_cpu(args.out_dir, masters, moments, step, abs_stop, stream.cursor(), records, eval_curve, entries, trace["trace_sha256"], args.schedule, keep_local=2)
                last_saved_step = step
                if is_last or (step - last_hf_step) >= args.hf_every:
                    hf_backup_ckpt(cdir, args.out_dir / "LATEST.json", prog_path, args.hf_repo, args.hf_prefix, args.hf_token_file)
                    last_hf_step = step

        if hit_wall and step > last_saved_step:
            prog_path = args.out_dir / "PROGRESS.json"
            cdir, _msha = save_ckpt_cpu(args.out_dir, masters, moments, step, records[-1]["absolute_stop"], stream.cursor(), records, eval_curve, entries, trace["trace_sha256"], args.schedule, keep_local=2)
            hf_backup_ckpt(cdir, args.out_dir / "LATEST.json", prog_path, args.hf_repo, args.hf_prefix, args.hf_token_file)

    if step == 383:
        exp_dir = args.out_dir / "export_step383"
        l24_dir = exp_dir / "llama24"
        l24_dir.mkdir(parents=True, exist_ok=True)
        masters_cpu = {k: v.detach().cpu() for k, v in masters.items()}
        l24_sd = build_llama24_state_dict(masters_cpu, args.schedule, dtype=torch.bfloat16)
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
        # Upload exported llama24 + MANIFEST + PROGRESS to HF before VM deletion!
        try:
            from huggingface_hub import CommitOperationAdd, HfApi
            tok_hf = args.hf_token_file.read_text(encoding="utf-8").strip()
            api = HfApi(token=tok_hf)
            ops = [
                CommitOperationAdd(path_in_repo=f"{args.hf_prefix}/export_step383/llama24/{fp.name}", path_or_fileobj=str(fp))
                for fp in sorted(l24_dir.iterdir()) if fp.is_file()
            ]
            ops.append(CommitOperationAdd(path_in_repo=f"{args.hf_prefix}/export_step383/MANIFEST.json", path_or_fileobj=str(exp_dir / "MANIFEST.json")))
            ops.append(CommitOperationAdd(path_in_repo=f"{args.hf_prefix}/PROGRESS.json", path_or_fileobj=str(args.out_dir / "PROGRESS.json")))
            api.create_commit(repo_id=args.hf_repo, repo_type="model", operations=ops, commit_message="Export A2 step-383 llama24 from A100")
            print("[hf-export] uploaded export_step383/llama24 OK!", flush=True)
        except Exception as exc:
            print(f"[hf-export] WARN: {exc}", flush=True)

    print(f"[DONE] step={step} hit_wall={hit_wall} wall={(time.monotonic()-t_start)/60:.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
