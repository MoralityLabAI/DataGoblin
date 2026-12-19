"""DG-CUDA-03B Phase D: full-size 1B synthetic v2 save, fresh-process restore, and restart parity.

Never opens or modifies any production checkpoint or token ledger. Writes only to an external
scratch directory and verifies exact v2 manifest/shard hashes, clocks, placement digest,
serialization memory/disk cost, restore time, and next-group numerical agreement.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from continuation_checkpoint import (
    ContinuationHybridOptimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
)
from optimizer_placement import validate_native_placement

ROOT = Path(__file__).resolve().parents[3]
GIB = 2**30

SYNTHETIC_IDENTITY = {
    "recipe": "synthetic_dg_cuda_03b",
    "tokenizer": "synthetic_vocab_49152",
    "code": "dg_cuda_03b_v2_qualification",
    "corpus": "synthetic_packed_2k_only",
}


def _step_one_group(net, opt, fwd, device, ids, docpos, seg, labels, den, *, lr, guard):
    opt.zero()
    started = time.monotonic()
    total = 0.0
    for j in range(ids.size(0)):
        guard()
        loss = fwd(ids[j : j + 1].to(device), docpos, seg, labels[j : j + 1].to(device))
        (loss / den).backward()
        total += float(loss.detach().cpu())
        opt.accumulate()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fb_s = time.monotonic() - started
    metrics = opt.update(lr, positions_delta=ids.numel(), valid_labels=den, guard=guard)
    guard()
    return {
        "loss": total / den,
        "forward_backward_seconds": fb_s,
        "group_seconds": time.monotonic() - started,
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--outer-watchdog-confirmed", action="store_true")
    parser.add_argument("--phase", choices=("save_and_continue", "restore_and_continue"), required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--gpu-cap-gib", type=float, default=12.5)
    parser.add_argument("--host-reserve-gib", type=float, default=1.5)
    parser.add_argument("--wall-seconds", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not (args.execute and args.outer_watchdog_confirmed and 0 < args.wall_seconds <= 1800):
        parser.error("explicit bounded execution and independent watchdog required")
    for p in (args.ckpt_root, args.out):
        if p.resolve().is_relative_to(ROOT):
            parser.error("checkpoint root and receipt must stay outside the checkout")
    if args.out.exists():
        parser.error("new receipt path required")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for rel in (
        "training/aleph_next/continuation10b",
        "training/aleph_rlt_placement",
        "training/aleph_next/candidate01",
    ):
        sys.path.insert(0, str(ROOT / rel))
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from restart import Aleph
    from run_cuda02 import host_available
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model

    start = time.monotonic()
    deadline = start + args.wall_seconds
    reserve = args.host_reserve_gib * GIB
    cap = int(args.gpu_cap_gib * GIB)

    def guard() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("wall cap reached")
        host = host_available()
        if min(host["available_physical"], host.get("available_commit", float("inf"))) < reserve:
            raise MemoryError("host physical/commit reserve exhausted")
        if torch.cuda.memory_reserved(0) > cap:
            raise MemoryError("CUDA allocator reserve exceeded cap")

    def emit(event: str, **fields: object) -> None:
        row = {
            "event": event,
            "wall_s": round(time.monotonic() - start, 4),
            "host_peak_rss_kib": host_peak_rss_kib(),
            **host_available(),
            **fields,
        }
        with args.out.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        print(json.dumps(row, allow_nan=False), flush=True)

    backend = LocalCUDABackend()
    torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(min(20, os.cpu_count() or 1))
    torch.manual_seed(137)
    torch.cuda.manual_seed_all(137)
    torch.set_float32_matmul_precision("highest")

    d = args.width
    heads, kv, ff = (16, 4, 8960) if d == 2048 else (8, 2, 4480)
    with torch.device("meta"):
        meta = Aleph(d, 49152, heads=heads, kv=kv, core_ff=ff)
    placement = validate_native_placement(((n, p.shape) for n, p in meta.named_parameters()), d, "muon")
    del meta

    net = Aleph(d, 49152, heads=heads, kv=kv, core_ff=ff)
    masters = [(n, p.detach()) for n, p in net.named_parameters()]
    prepare_tpu_working_model(net, backend.device)
    opt = ContinuationHybridOptimizer(
        masters,
        list(net.named_parameters()),
        arm="muon",
        global_step=383,
        adamw_step=383,
        muon_step=0,
        absolute_positions=100_000_000,
    )
    fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=True)
    pos = torch.arange(2048, device=backend.device)[None]
    seg, docpos = pos // 512, pos % 512
    gen = torch.Generator().manual_seed(2026)
    ids_g1 = torch.randint(0, 49152, (args.microbatches, 2048), generator=gen)
    labels_g1 = ids_g1.roll(-1, dims=1)
    labels_g1[:, 511::512] = -100
    ids_g2 = torch.randint(0, 49152, (args.microbatches, 2048), generator=gen)
    labels_g2 = ids_g2.roll(-1, dims=1)
    labels_g2[:, 511::512] = -100
    den = args.microbatches * 2044

    cursor_g1 = {"release": "synthetic_03b", "group": 1, "microbatches": args.microbatches}
    if args.phase == "save_and_continue":
        g1 = _step_one_group(net, opt, fwd, backend.device, ids_g1, docpos, seg, labels_g1, den, lr=2.5e-4, guard=guard)
        emit("group1", **g1, memory=backend.memory())
        disk_before = shutil.disk_usage(args.ckpt_root.parent).free if args.ckpt_root.parent.exists() else 0
        t_save = time.monotonic()
        v2_dir, v2_sha = save_v2_checkpoint(
            args.ckpt_root,
            opt,
            identity=SYNTHETIC_IDENTITY,
            parent_lineage={"directory": "synthetic_init", "manifest_sha256": "0" * 64, "step": 383},
            migration_policy={"muon_momentum_init": "zero"},
            stage_cursor=cursor_g1,
            records=[{"step": opt.global_step, "stop": opt.absolute_positions}],
            rng_state={"host": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(0)},
        )
        save_s = time.monotonic() - t_save
        ckpt_bytes = sum(f.stat().st_size for f in v2_dir.iterdir() if f.is_file())
        emit(
            "saved_v2",
            directory=v2_dir.name,
            manifest_sha256=v2_sha,
            save_seconds=round(save_s, 3),
            checkpoint_disk_bytes=ckpt_bytes,
            disk_free_before=disk_before,
            assignment_sha256=placement["assignment_sha256"],
            memory=backend.memory(),
        )
        g2 = _step_one_group(net, opt, fwd, backend.device, ids_g2, docpos, seg, labels_g2, den, lr=2.5e-4, guard=guard)
        emit("group2_uninterrupted", **g2, memory=backend.memory())
    else:
        ptr = json.loads((args.ckpt_root / "LATEST_V2.json").read_text(encoding="utf-8"))
        v2_dir = args.ckpt_root / ptr["directory"]
        t_load = time.monotonic()
        restored = load_v2_checkpoint(
            v2_dir,
            opt,
            expected_manifest_sha256=ptr["manifest_sha256"],
            expected_identity=SYNTHETIC_IDENTITY,
            expected_cursor=cursor_g1,
            restore_rng_fn=lambda r: (
                torch.set_rng_state(r["host"]),
                torch.cuda.set_rng_state(r["cuda"], 0),
            ),
        )
        load_s = time.monotonic() - t_load
        emit(
            "restored_v2",
            directory=v2_dir.name,
            manifest_sha256=restored["manifest_sha256"],
            restore_seconds=round(load_s, 3),
            clocks=opt.clocks(),
            memory=backend.memory(),
        )
        g2 = _step_one_group(net, opt, fwd, backend.device, ids_g2, docpos, seg, labels_g2, den, lr=2.5e-4, guard=guard)
        emit("group2_restored", **g2, memory=backend.memory())
    emit("complete", phase=args.phase, synthetic_only=True, production_checkpoint_written=False)


if __name__ == "__main__":
    main()
