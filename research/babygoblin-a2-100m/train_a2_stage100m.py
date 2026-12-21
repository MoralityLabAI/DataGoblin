"""Exact BabyGoblin Direct vs A2 Stage-100M (steps 40..383, 90M positions) trainer.

Built directly on pinned MoralityLabAI/DataGoblin@c47d40dcf42262074749aff2b1c94798a3829d66
(`training/aleph_next/continuation10b/`). Changes ONLY the shared-core visit order:
  - direct: [0, 1..10, 1..10, 11, 12, 13]   (P1(A5B5)^2Y2D1)
  - a2:     [0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]  (P1A5^2B5^2Y2D1)

Preserves identically:
  - 999,352,320 unique parameters, 14 physical blocks, tied 49,152-vocab head
  - Exact prior checkpoint `group_039_7fbdb1f91cf8` (manifest SHA-256 aca6d5c46301...)
  - Exact `stage_100m` ordered stream (index 194a8b0f..., replay 41a18f99..., 89,790,982 labels)
  - Exact tokenizer (9ca9acdd...), context 2048, document-isolated causal masks
  - Exact FP32 master weights, FP32 AdamW moments (betas 0.9/0.95, wd 0.1/0.0, clip 1.0)
  - Exact absolute-position LR clock (1.25e-5 at 10M -> 1.25e-4 at 100M)
  - Exact BF16 dense compute with FP32 residuals/norm/loss reduction

Adds:
  - Mandatory pre-training instrumented schedule trace assertion (`schedule_trace.json`)
  - Fast fused `F.scaled_dot_product_attention` on CUDA (exact match to `tpu_backend.py` math)
  - Disjoint `dev_panel` evaluation reporting BOTH `nll_nats` AND exact target-label UTF-8 `nats/byte`
  - HF Hub durable checkpoint sync (2 retained generations) + execution-order `llama24/` export
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schedule_spec import LSA_WORDS, assert_and_trace, get_schedule  # noqa: E402

# Pinned SHA-256 expectations (never silently substituted)
PRIOR_MANIFEST_SHA = "aca6d5c46301b6bedda375ad3f597dcff29aa4bd7fd1ed0c97677e678a9858ab"
STAGE_INDEX_SHA = "194a8b0febce37de7497c34b9d20c8f1e10879a1065fe297a8da5d4c607ae232"
STAGE_REPLAY_SHA = "41a18f99e0287057f253fc2b1e599fe538cebb396d35ce59d4e23f4e07fba7cd"
DEV_INDEX_SHA = "131cb6c80fae1a7063c58fa72a693fdbb92dc3b4dbd5c3084cbfd3bab3bd84bf"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def load_pinned_modules(pinned_root: Path) -> dict[str, Any]:
    for rel in (
        "training/aleph_next/continuation10b",
        "training/aleph_next/candidate01",
        "training/aleph_rlt_placement",
    ):
        p = str((pinned_root / rel).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab10m
    import colab10m_xla
    import packing
    import production
    import restart
    import runner
    import stream
    import tpu_backend

    return {
        "colab10m": colab10m,
        "colab10m_xla": colab10m_xla,
        "packing": packing,
        "production": production,
        "restart": restart,
        "runner": runner,
        "stream": stream,
        "tpu_backend": tpu_backend,
    }


def _block_forward_sdpa(block: torch.nn.Module, h: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype, rotary_fn: Any, norm_fn: Any, dense_fn: Any) -> torch.Tensor:
    b, t, d = h.shape
    z = norm_fn(h, block.n1)
    q = rotary_fn(dense_fn(z, block.q.weight, dtype).view(b, t, block.h, block.k).transpose(1, 2), pos)
    k = rotary_fn(dense_fn(z, block.kp.weight, dtype).view(b, t, block.kv, block.k).transpose(1, 2), pos)
    v = dense_fn(z, block.v.weight, dtype).view(b, t, block.kv, block.k).transpose(1, 2)
    k = k.repeat_interleave(block.h // block.kv, dim=1)
    v = v.repeat_interleave(block.h // block.kv, dim=1)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
    h = h + dense_fn(a.transpose(1, 2).reshape(b, t, d), block.o.weight, dtype).float()
    z = norm_fn(h, block.n2)
    g = F.silu(dense_fn(z, block.gate.weight, dtype))
    u = dense_fn(z, block.up.weight, dtype)
    return h + dense_fn(g * u, block.down.weight, dtype).float()


def make_tpu_loss_fn_scheduled(
    net: torch.nn.Module,
    sched_name: str,
    mods: dict[str, Any],
    *,
    compile_tpu: bool = True,
    remat: bool = True,
) -> Any:
    """Compiled per-block TorchTPU loss function using ONLY the requested core-visit schedule (identical ops to c47d40dc tpu_backend.py)."""
    tb = mods["tpu_backend"]
    pk = mods["packing"]
    order = get_schedule(sched_name)
    use_compile = compile_tpu and next(net.parameters()).device.type == "tpu"
    block_fn = torch.compile(tb._tpu_block_op, backend="tpu") if use_compile else tb._tpu_block_op
    head_fn = torch.compile(tb._tpu_head_loss_op, backend="tpu") if use_compile else tb._tpu_head_loss_op

    def _fwd_loss(ids: torch.Tensor, pos: torch.Tensor, seg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = net.embed(ids).float()
        mask = pk.sdpa_mask(seg)
        for bid in order:
            blk = net.blocks[bid]
            args = (
                h, pos, mask, blk.n1, blk.q.weight, blk.kp.weight, blk.v.weight, blk.o.weight,
                blk.n2, blk.gate.weight, blk.up.weight, blk.down.weight, blk.h, blk.kv, blk.k,
            )
            h = checkpoint(block_fn, *args, use_reentrant=False, preserve_rng_state=False) if remat else block_fn(*args)
        return head_fn(h, net.norm, net.embed.weight, y)

    return _fwd_loss


def forward_loss_scheduled(
    net: torch.nn.Module,
    ids: torch.Tensor,
    pos: torch.Tensor,
    seg: torch.Tensor,
    y: torch.Tensor,
    sched_name: str,
    mods: dict[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    remat: bool = True,
    use_sdpa: bool = True,
    trace_out: list[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Execute forward + masked CE sum using ONLY the requested core-visit schedule."""
    cx = mods["colab10m_xla"]
    c10 = mods["colab10m"]
    pk = mods["packing"]
    order = get_schedule(sched_name)

    h = net.embed(ids).float()
    mask = pk.sdpa_mask(seg)
    for visit_idx, bid in enumerate(order):
        blk = net.blocks[bid]
        if trace_out is not None:
            trace_out.append({
                "visit_idx": visit_idx,
                "block_id": bid,
                "param_id_n1": id(blk.n1.weight if hasattr(blk.n1, "weight") else blk.n1),
                "param_id_down": id(blk.down.weight),
            })
        if use_sdpa:
            if remat:
                h = checkpoint(
                    _block_forward_sdpa,
                    blk, h, pos, mask, dtype, c10.rotary, cx.norm, cx.dense,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                h = _block_forward_sdpa(blk, h, pos, mask, dtype, c10.rotary, cx.norm, cx.dense)
        else:
            if remat:
                h = checkpoint(
                    cx.block_forward, blk, h, pos, mask, dtype,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                h = cx.block_forward(blk, h, pos, mask, dtype)
    z = cx.dense(cx.norm(h, net.norm), net.embed.weight, dtype).float()
    return cx.loss_sum(z, y)


def run_schedule_trace_check(
    net: torch.nn.Module,
    sched_name: str,
    mods: dict[str, Any],
    device: torch.device,
    *,
    use_sdpa: bool = True,
) -> dict[str, Any]:
    """Run one instrumented no-grad forward pass on a tiny deterministic probe and assert exact schedule trace."""
    t = 16
    ids = torch.arange(t, device=device, dtype=torch.long)[None]
    pos = torch.arange(t, device=device, dtype=torch.long)[None]
    seg = torch.zeros((1, t), device=device, dtype=torch.long)
    y = torch.full((1, t), -100, device=device, dtype=torch.long)
    y[0, 1:] = ids[0, 1:]
    visits: list[dict[str, Any]] = []
    with torch.no_grad():
        _ = forward_loss_scheduled(
            net, ids, pos, seg, y, sched_name, mods,
            dtype=torch.bfloat16, remat=False, use_sdpa=use_sdpa, trace_out=visits,
        )
    return assert_and_trace(sched_name, net, visits)


def eval_dev_panel_nats_and_bytes(
    label: str,
    net: torch.nn.Module,
    sched_name: str,
    dev_dir: Path,
    tok_path: Path,
    mods: dict[str, Any],
    backend: Any,
    *,
    use_sdpa: bool = True,
    max_packs_per_lane: int = 128,
) -> dict[str, Any]:
    """Evaluate strictly disjoint dev_panel reporting exact nll_nats, perplexity, UTF-8 bytes, and nats/byte."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    assert sha256_file(tok_path) == TOKENIZER_SHA, "tokenizer SHA mismatch"
    dev_index_path = dev_dir / "dev_index.json"
    assert sha256_file(dev_index_path) == DEV_INDEX_SHA, "dev_index SHA mismatch"
    dev_index = json.loads(dev_index_path.read_text(encoding="utf-8"))

    cx = mods["colab10m_xla"]
    pk = mods["packing"]
    net.eval()

    per_lane: dict[str, Any] = {}
    tot_loss = 0.0
    tot_labels = 0
    tot_bytes = 0
    tot_pos = 0
    t0 = time.monotonic()

    with torch.no_grad():
        for lane, meta in sorted(dev_index["lanes"].items()):
            mpath = dev_dir / meta["manifest_path"]
            msha = meta["manifest_sha256"]
            stop_cap = min(int(meta["available_positions"]), max_packs_per_lane * 2048)
            lane_loss = 0.0
            lane_labels = 0
            lane_bytes = 0
            lane_pos = 0
            lane_packs = 0
            with pk.PackedStream(mpath, msha, "dev") as stream:
                while lane_pos < stop_cap:
                    pack = stream.next_pack(stop_cap)
                    if pack is None:
                        break
                    ids, pos, seg, y = cx.tensors(pack, backend.device, 2048)
                    val = forward_loss_scheduled(
                        net, ids, pos, seg, y, sched_name, mods,
                        dtype=torch.bfloat16, remat=False, use_sdpa=use_sdpa,
                    )
                    tgt_ids = [int(v) for v in pack["labels_at_query"] if v != -100]
                    tgt_bytes = len(tok.decode(tgt_ids, skip_special_tokens=False).encode("utf-8"))
                    lane_loss += float(val.detach().cpu())
                    lane_labels += len(tgt_ids)
                    lane_bytes += tgt_bytes
                    lane_pos += int(pack["nonpadding"])
                    lane_packs += 1
            nll = lane_loss / max(1, lane_labels)
            npb = lane_loss / max(1, lane_bytes)
            per_lane[lane] = {
                "packs": lane_packs,
                "positions": lane_pos,
                "labels": lane_labels,
                "utf8_target_bytes": lane_bytes,
                "nll_nats": round(nll, 6),
                "nats_per_byte": round(npb, 6),
                "perplexity": round(math.exp(min(nll, 20.0)), 4),
            }
            tot_loss += lane_loss
            tot_labels += lane_labels
            tot_bytes += lane_bytes
            tot_pos += lane_pos

    overall_nll = tot_loss / max(1, tot_labels)
    overall_npb = tot_loss / max(1, tot_bytes)
    return {
        "label": label,
        "schedule": sched_name,
        "lsa_word": LSA_WORDS[sched_name],
        "dev_panel_index_sha256": DEV_INDEX_SHA,
        "total_positions": tot_pos,
        "total_labels": tot_labels,
        "total_utf8_target_bytes": tot_bytes,
        "overall_nll_nats": round(overall_nll, 6),
        "overall_nats_per_byte": round(overall_npb, 6),
        "overall_perplexity": round(math.exp(min(overall_nll, 20.0)), 4),
        "per_lane": per_lane,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def _hf_publish_latest(api: Any, repo: str, run_prefix: str, local_run: Path, *, keep_generations: int = 2) -> dict[str, Any]:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    t0 = time.monotonic()
    latest = json.loads((local_run / "LATEST.json").read_text(encoding="utf-8"))
    tag = latest["directory"]
    step = int(latest["step"])
    msha = latest["sha256"]
    ckpt_dir = local_run / tag
    ops: list[Any] = []

    for p in sorted(ckpt_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(ckpt_dir).as_posix()
            ops.append(CommitOperationAdd(path_in_repo=f"{run_prefix}/{tag}/{rel}", path_or_fileobj=str(p)))

    for p in sorted(local_run.glob("*.json")):
        if p.name == "LATEST.json":
            continue
        ops.append(CommitOperationAdd(path_in_repo=f"{run_prefix}/{p.name}", path_or_fileobj=str(p)))

    # Publish LATEST.json strictly last
    ops.append(CommitOperationAdd(path_in_repo=f"{run_prefix}/LATEST.json", path_or_fileobj=str(local_run / "LATEST.json")))

    remote_files = list(api.list_repo_files(repo, repo_type="model"))
    gen_dirs = sorted({
        f[len(run_prefix) + 1:].split("/")[0]
        for f in remote_files
        if f.startswith(f"{run_prefix}/group_") and "/" in f[len(run_prefix) + 1:]
    })
    if tag not in gen_dirs:
        gen_dirs.append(tag)

    def _step_num(d: str) -> int:
        try:
            return int(d.split("_")[1])
        except Exception:
            return -1

    pruned: list[str] = []
    for old_dir in sorted(gen_dirs, key=_step_num, reverse=True)[keep_generations:]:
        if old_dir == tag:
            continue
        prefix = f"{run_prefix}/{old_dir}/"
        for rf in remote_files:
            if rf.startswith(prefix):
                ops.append(CommitOperationDelete(path_in_repo=rf))
        pruned.append(old_dir)

    api.create_commit(
        repo_id=repo,
        repo_type="model",
        operations=ops,
        commit_message=f"Publish {run_prefix} {tag} (step {step}, msha {msha[:12]})",
    )
    dt = round(time.monotonic() - t0, 2)
    print(f"[hf-pub] {run_prefix}/{tag} step={step} dt={dt}s pruned={pruned}", flush=True)
    return {"directory": tag, "step": step, "manifest_sha256": msha, "wall_seconds": dt, "pruned": pruned}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinned-root", type=Path, required=True)
    parser.add_argument("--schedule", choices=("direct", "a2"), required=True)
    parser.add_argument("--dataset-repo", default="AlephFunk/aleph-10b-stage-100m-v1")
    parser.add_argument("--ckpt-repo", default="AlephFunk/aleph-10b-stage-100m-checkpoints")
    parser.add_argument("--prior-prefix", default="runs/babygoblin_a2_stage100m/prior_10m")
    parser.add_argument("--run-prefix", default="runs/babygoblin_a2_stage100m/a2_run")
    parser.add_argument("--local-root", type=Path, default=Path("/content"))
    parser.add_argument("--device", choices=("cuda", "tpu", "cpu"), default="cuda")
    parser.add_argument("--use-sdpa", action="store_true", default=True)
    parser.add_argument("--no-remat", action="store_true", help="Disable activation checkpointing when VRAM >= 70 GB")
    parser.add_argument("--target-abs-step", type=int, default=383)
    parser.add_argument("--save-every-groups", type=int, default=35)
    parser.add_argument("--publish-every-groups", type=int, default=70)
    parser.add_argument("--session-wall-seconds", type=int, default=14400)
    parser.add_argument("--checkpoint-reserve-seconds", type=int, default=300)
    parser.add_argument("--skip-hf", action="store_true", help="Local offline mode (pass --release-dir/--prior-dir/--dev-dir)")
    parser.add_argument("--release-dir", type=Path, default=None)
    parser.add_argument("--prior-dir", type=Path, default=None)
    parser.add_argument("--dev-dir", type=Path, default=None)
    parser.add_argument("--max-new-groups", type=int, default=None)
    args = parser.parse_args()

    t_sess = time.monotonic()
    mods = load_pinned_modules(args.pinned_root)
    c10 = mods["colab10m"]
    cx = mods["colab10m_xla"]
    prod = mods["production"]
    rst = mods["restart"]
    rn = mods["runner"]
    st = mods["stream"]
    tb = mods["tpu_backend"]

    cfg = prod.read(c10.RECIPE)
    assert prod.digest(c10.RECIPE) == c10.RECIPE_SHA, "RECIPE.json SHA mismatch"
    contract_path = args.pinned_root / "training/aleph_next/continuation10b/stage_100m.json"
    contract_sha = prod.digest(contract_path)
    contract = prod.read(contract_path)

    # Setup HF API if enabled
    api = None
    token = os.environ.get("HF_TOKEN", "").strip()
    if not args.skip_hf:
        from huggingface_hub import HfApi, snapshot_download

        if not token:
            raise RuntimeError("HF_TOKEN env var required when --skip-hf is not set")
        api = HfApi(token=token)
        print(f"[hf] authenticated as {api.whoami().get('name')}", flush=True)

        ds_root = args.local_root / "hf_stage_100m_ds"
        if not (ds_root / "stage_100m/index.json").is_file():
            snapshot_download(args.dataset_repo, repo_type="dataset", allow_patterns=["stage_100m/**", "dev_panel/**"], local_dir=str(ds_root), token=token)
        release_dir = ds_root / "stage_100m"
        dev_dir = ds_root / "dev_panel"

        prior_root = args.local_root / "hf_prior_10m"
        prior_dir = prior_root / args.prior_prefix
        if not (prior_dir / "LATEST.json").is_file():
            snapshot_download(args.ckpt_repo, repo_type="model", allow_patterns=[f"{args.prior_prefix}/**"], local_dir=str(prior_root), token=token)
    else:
        assert args.release_dir and args.prior_dir and args.dev_dir
        release_dir, prior_dir, dev_dir = args.release_dir, args.prior_dir, args.dev_dir

    index_path = release_dir / "index.json"
    replay_path = release_dir / "REPLAY.json"
    index_sha = prod.digest(index_path)
    replay_sha = prod.digest(replay_path)
    assert index_sha == STAGE_INDEX_SHA, f"stage_100m index mismatch: {index_sha}"
    assert replay_sha == STAGE_REPLAY_SHA, f"stage_100m replay mismatch: {replay_sha}"
    replay = prod.read(replay_path)
    print(f"[corpus] verified stage_100m index={index_sha[:12]} replay={replay_sha[:12]} steps={len(replay['steps'])}", flush=True)

    # Backend init
    backend: Any = tb.TorchTPUBackend() if args.device == "tpu" else cx.Backend(args.device)
    print(f"[backend] {json.dumps(backend.identity)}", flush=True)

    out = args.local_root / f"run_{args.schedule}_stage100m"
    out.mkdir(parents=True, exist_ok=True)

    # Build model deterministically (exact seed=137)
    backend.seed(int(cfg["construction"]["seed"]))
    arch = cfg["construction"]
    net = rst.Aleph(arch["width"], arch["vocab"], heads=arch["query_heads"], kv=arch["kv_heads"], core_ff=arch["core_ff"])
    assert sum(p.numel() for p in net.parameters()) == 999_352_320

    # Schedule trace verification BEFORE any weight load or training!
    use_host_opt = args.device == "tpu"
    if args.device == "cuda":
        vram_bytes = int(backend.identity.get("memory_limit", 0))
        if vram_bytes < 36_000_000_000:
            print(f"[opt] GPU VRAM {vram_bytes/1e9:.1f} GB < 36 GB -> using HostOffloadFP32AdamW", flush=True)
            use_host_opt = True
    if args.device == "tpu":
        tb.prepare_tpu_working_model(net, backend.device)
        opt: Any = tb.HostOffloadFP32AdamW(net, cfg, backend)
        tpu_loss_fn: Any = make_tpu_loss_fn_scheduled(net, args.schedule, mods, compile_tpu=True, remat=not args.no_remat)
    elif use_host_opt:
        net = net.to(backend.device)
        opt = tb.HostOffloadFP32AdamW(net, cfg, backend)
        tpu_loss_fn = None
    else:
        net = net.to(backend.device)
        opt = cx.FP32AdamW(net, cfg, backend)
        tpu_loss_fn = None

    trace = run_schedule_trace_check(net, args.schedule, mods, backend.device, use_sdpa=args.use_sdpa)
    cx.atomic_json(out / "schedule_trace.json", trace)
    print(f"[trace] VERIFIED schedule={args.schedule} lsa={trace['lsa_word']} order={trace['actual_order']} sha256={trace['trace_sha256'][:16]}", flush=True)

    # Build continuation identity binding exact schedule + trace hash
    identity = rn.build_continuation_identity(
        stage_contract_sha256=contract_sha,
        stage_index_sha256=index_sha,
        stage_replay_sha256=replay_sha,
        prior_manifest_sha256=PRIOR_MANIFEST_SHA,
        backend=backend,
    )
    identity["schedule_name"] = args.schedule
    identity["schedule_lsa_word"] = LSA_WORDS[args.schedule]
    identity["schedule_order"] = list(get_schedule(args.schedule))
    identity["schedule_trace_sha256"] = trace["trace_sha256"]
    identity["attention_impl"] = "fused_sdpa" if args.use_sdpa else "explicit_gqa_matmul"
    identity["remat"] = not args.no_remat

    # Resume from HF if already started, otherwise perform verified handoff from prior_10m
    resumed_from_hf = False
    if (out / "LATEST.json").is_file() and (out / "HANDOFF_RECEIPT.json").is_file():
        print("[restore] resuming from local workspace", flush=True)
        handoff_receipt = prod.read(out / "HANDOFF_RECEIPT.json")
        state = rn.load_continuation_checkpoint(out, identity, net, opt, backend)
        stage_cursor = state["cursor"]
        records = list(state["records"])
    elif api is not None and f"{args.run_prefix}/LATEST.json" in set(api.list_repo_files(args.ckpt_repo, repo_type="model")):
        from huggingface_hub import snapshot_download
        print(f"[restore] downloading latest checkpoint from HF {args.run_prefix} ...", flush=True)
        tmp = args.local_root / ".hf_dl_resume"
        if tmp.exists():
            shutil.rmtree(tmp)
        snapshot_download(args.ckpt_repo, repo_type="model", allow_patterns=[f"{args.run_prefix}/*.json"], local_dir=str(tmp), token=token)
        run_src = tmp / args.run_prefix
        latest = json.loads((run_src / "LATEST.json").read_text(encoding="utf-8"))
        tag = latest["directory"]
        snapshot_download(args.ckpt_repo, repo_type="model", allow_patterns=[f"{args.run_prefix}/{tag}/**"], local_dir=str(tmp), token=token)
        shutil.copytree(run_src, out, dirs_exist_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
        handoff_receipt = prod.read(out / "HANDOFF_RECEIPT.json")
        state = rn.load_continuation_checkpoint(out, identity, net, opt, backend)
        stage_cursor = state["cursor"]
        records = list(state["records"])
        resumed_from_hf = True
    else:
        prior_code_hashes = {k: rn.PRIOR_10M_EXPECTED[k] for k in ("code", "cuda_reference", "native", "packer", "receipt")}
        handoff_receipt, records = rn.verify_and_handoff_prior_checkpoint(
            prior_dir=prior_dir,
            expected_prior_step=39,
            expected_prior_positions=10_000_000,
            expected_prior_index_sha256=str(contract["prior"]["corpus_index_sha256"]),
            expected_prior_manifest_sha256=PRIOR_MANIFEST_SHA,
            new_stage_index_sha256=index_sha,
            new_stage_replay_sha256=replay_sha,
            stage_contract_sha256=contract_sha,
            net=net,
            opt=opt,
            backend=backend,
            allow_backend_handoff=True,
            expected_prior_code_hashes=prior_code_hashes,
        )
        handoff_receipt["schedule_name"] = args.schedule
        handoff_receipt["schedule_trace_sha256"] = trace["trace_sha256"]
        cx.atomic_json(out / "HANDOFF_RECEIPT.json", handoff_receipt)
        cx.atomic_json(out / "IDENTITY.json", identity)
        stage_cursor = None

        # Evaluate step 39 on disjoint dev_panel under BOTH direct (sanity) and target schedule!
        tok_path = dev_dir / "code_tests/tokenizer.json"
        dev_s39_direct = eval_dev_panel_nats_and_bytes(f"step039_eval_as_direct", net, "direct", dev_dir, tok_path, mods, backend, use_sdpa=args.use_sdpa)
        print(f"[dev@39 direct] nll={dev_s39_direct['overall_nll_nats']} nats/B={dev_s39_direct['overall_nats_per_byte']} ppl={dev_s39_direct['overall_perplexity']}", flush=True)
        dev_s39_sched = dev_s39_direct if args.schedule == "direct" else eval_dev_panel_nats_and_bytes(f"step039_eval_as_{args.schedule}", net, args.schedule, dev_dir, tok_path, mods, backend, use_sdpa=args.use_sdpa)
        if args.schedule != "direct":
            print(f"[dev@39 {args.schedule}] nll={dev_s39_sched['overall_nll_nats']} nats/B={dev_s39_sched['overall_nats_per_byte']} ppl={dev_s39_sched['overall_perplexity']}", flush=True)
        cx.atomic_json(out / "DEV_EVAL_STEP039.json", {"eval_as_direct": dev_s39_direct, f"eval_as_{args.schedule}": dev_s39_sched})

    prior_step = 39
    completed_sg = opt.step - prior_step
    target_sg = min(len(replay["steps"]), args.target_abs_step - prior_step)
    if args.max_new_groups is not None:
        target_sg = min(target_sg, completed_sg + int(args.max_new_groups))
    print(f"[train] schedule={args.schedule} starting from step={opt.step} (sg={completed_sg}) -> target_sg={target_sg} (abs_step={prior_step+target_sg})", flush=True)

    remat = not args.no_remat
    deadline = t_sess + args.session_wall_seconds - args.checkpoint_reserve_seconds
    durable_step = opt.step
    last_cursor = stage_cursor
    use_host_grad_acc = hasattr(opt, "accumulate_microbatch_grads")

    # Reset peak memory before training
    if backend.kind == "cuda":
        torch.cuda.reset_peak_memory_stats(backend.device)

    with ExitStack() as stack:
        stream = st.StageMixedStream(release_dir, index_path, index_sha, stack, cursor=stage_cursor)
        if last_cursor is None:
            last_cursor = stream.cursor()

        for sg_idx in range(completed_sg, target_sg):
            if time.monotonic() >= deadline:
                print(f"[deadline] stopping cleanly at step={opt.step}", flush=True)
                break
            expected_meta = replay["steps"][sg_idx]
            tg0 = time.monotonic()
            packs, denom, meta = st.collect_stage_group(
                stream,
                int(expected_meta["stage_stop"]),
                expected_digest=expected_meta["sha256"],
                expected_labels=int(expected_meta["labels"]),
            )
            den = torch.tensor(float(denom), device=backend.device, dtype=torch.float32)
            net.train()
            opt.zero()
            lane_loss_sums: dict[str, float] = defaultdict(float)
            lane_loss_tensors: dict[str, list[torch.Tensor]] = defaultdict(list)
            lane_counts: dict[str, int] = defaultdict(int)
            micro_times: list[float] = []

            for lane, pack, k in packs:
                if time.monotonic() >= deadline:
                    opt.zero()
                    break
                tm0 = time.monotonic()
                ids, pos, seg, y = cx.tensors(pack, backend.device, stream.context)
                numerator = (
                    tpu_loss_fn(ids, pos, seg, y)
                    if tpu_loss_fn is not None
                    else forward_loss_scheduled(
                        net, ids, pos, seg, y, args.schedule, mods,
                        dtype=torch.bfloat16, remat=remat, use_sdpa=args.use_sdpa,
                    )
                )
                (numerator / den).backward()
                if use_host_grad_acc:
                    lane_loss_sums[lane] += float(numerator.detach().cpu())
                    opt.accumulate_microbatch_grads()
                else:
                    lane_loss_tensors[lane].append(numerator.detach())
                lane_counts[lane] += k
                micro_times.append(time.monotonic() - tm0)
            else:
                abs_stop = int(meta["absolute_stop"])
                rate = rn.compute_absolute_lr(cfg, abs_stop)
                grad_norm = opt.update(rate)
                if not use_host_grad_acc:
                    lane_loss_sums = {l: float(torch.stack(vs).sum().cpu()) for l, vs in sorted(lane_loss_tensors.items())}
                total_loss = sum(lane_loss_sums.values()) / float(denom)
                assert math.isfinite(total_loss), f"nonfinite loss at step {opt.step}"
                dt = max(1e-6, time.monotonic() - tg0)
                rec = {
                    "group": opt.step,
                    "stage_group": meta["stage_group"],
                    "stop": abs_stop,
                    "stage_stop": meta["stage_stop"],
                    "positions": meta["positions"],
                    "labels": denom,
                    "packs": meta["packs"],
                    "padding": meta["padding"],
                    "sha256": meta["sha256"],
                    "loss": total_loss,
                    "gradient_norm": grad_norm,
                    "lr": rate,
                    "lane_positions": meta["lane_positions"],
                    "lane_loss_sums": dict(sorted(lane_loss_sums.items())),
                    "lane_label_counts": dict(sorted(lane_counts.items())),
                    "update_wall_seconds": round(dt, 4),
                    "median_microbatch_seconds": round(sorted(micro_times)[len(micro_times) // 2], 4),
                    "useful_positions_per_second": round(meta["positions"] / dt, 1),
                    "hbm": backend.memory(),
                }
                records.append(rec)
                last_cursor = stream.cursor()
                if opt.step <= 42 or opt.step % 10 == 0 or sg_idx + 1 == target_sg:
                    print(
                        f"[g={opt.step:03d}] stop={abs_stop} loss={total_loss:.6f} gnorm={grad_norm:.4f} "
                        f"lr={rate:.6e} dt={dt:.2f}s pos/s={meta['positions']/dt:.1f} "
                        f"peak_gb={rec['hbm'].get('peak_allocated',0)/1e9:.2f}",
                        flush=True,
                    )
                stage_done = (sg_idx + 1) == len(replay["steps"])
                should_save = (
                    opt.step == 40
                    or sg_idx + 1 == target_sg
                    or stage_done
                    or (args.save_every_groups > 0 and (sg_idx + 1) % args.save_every_groups == 0)
                )
                if should_save:
                    # Prune older local checkpoints before saving to keep disk headroom safe
                    local_gens = sorted(
                        [d for d in out.iterdir() if d.is_dir() and d.name.startswith("group_")],
                        key=lambda d: int(d.name.split("_")[1]),
                        reverse=True,
                    )
                    for old in local_gens[1:]:
                        shutil.rmtree(old, ignore_errors=True)
                    cdir, msha = rn.save_continuation_checkpoint(
                        out, identity, net, opt, backend, last_cursor, records, handoff_receipt=handoff_receipt,
                    )
                    durable_step = opt.step
                    cx.atomic_json(out / f"CHECKPOINT_{opt.step:04d}.json", {
                        "directory": cdir.name, "manifest_sha256": msha,
                        "step": opt.step, "absolute_positions": abs_stop,
                    })
                cx.atomic_json(out / "PROGRESS.json", {
                    "schema": "babygoblin.a2.continuation-progress.v1",
                    "schedule": args.schedule,
                    "lsa_word": LSA_WORDS[args.schedule],
                    "schedule_trace_sha256": trace["trace_sha256"],
                    "completed_step": opt.step,
                    "durable_step": durable_step,
                    "absolute_positions": abs_stop,
                    "stage_complete": stage_done,
                    "session_wall_seconds": round(time.monotonic() - t_sess, 2),
                    "records": records,
                })
                should_pub = (
                    api is not None and durable_step == opt.step and (
                        opt.step == 40
                        or sg_idx + 1 == target_sg
                        or stage_done
                        or (args.publish_every_groups > 0 and (sg_idx + 1) % args.publish_every_groups == 0)
                    )
                )
                if should_pub:
                    _hf_publish_latest(api, args.ckpt_repo, args.run_prefix, out, keep_generations=2)
                continue
            # inner loop hit deadline
            break

        # Final checkpoint if ahead of durable_step
        if opt.step > durable_step:
            cdir, msha = rn.save_continuation_checkpoint(
                out, identity, net, opt, backend, last_cursor, records, handoff_receipt=handoff_receipt,
            )
            durable_step = opt.step
            cx.atomic_json(out / f"CHECKPOINT_{opt.step:04d}.json", {
                "directory": cdir.name, "manifest_sha256": msha,
                "step": opt.step, "absolute_positions": int(records[-1]["stop"]),
            })
            if api is not None:
                _hf_publish_latest(api, args.ckpt_repo, args.run_prefix, out, keep_generations=2)

    # Final dev_panel evaluation (exact nll_nats + exact UTF-8 nats/byte!)
    if opt.step == args.target_abs_step or opt.step == 383:
        tok_path = dev_dir / "code_tests/tokenizer.json"
        dev_final = eval_dev_panel_nats_and_bytes(
            f"step{opt.step:03d}_{args.schedule}", net, args.schedule, dev_dir, tok_path, mods, backend, use_sdpa=args.use_sdpa,
        )
        cx.atomic_json(out / f"DEV_EVAL_STEP{opt.step:03d}_{args.schedule.upper()}.json", dev_final)
        print(
            f"[dev@{opt.step} {args.schedule}] nll={dev_final['overall_nll_nats']} "
            f"nats/B={dev_final['overall_nats_per_byte']} ppl={dev_final['overall_perplexity']}",
            flush=True,
        )
        if api is not None:
            api.upload_file(
                path_or_fileobj=str(out / f"DEV_EVAL_STEP{opt.step:03d}_{args.schedule.upper()}.json"),
                path_in_repo=f"{args.run_prefix}/DEV_EVAL_STEP{opt.step:03d}_{args.schedule.upper()}.json",
                repo_id=args.ckpt_repo,
                repo_type="model",
                commit_message=f"Publish dev_panel eval step {opt.step} ({args.schedule})",
            )

    print(f"[done] step={opt.step} durable={durable_step} wall={time.monotonic()-t_sess:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
