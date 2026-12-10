"""Bounded synthetic DG-CUDA-02 pilot. Never opens a real checkpoint or a Colab session."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from optimizer_placement import ARMS, validate_native_placement
from streamed_cuda import StreamedHostOptimizer

ROOT = Path(__file__).resolve().parents[3]
GIB = 2**30


def host_available():
    """OS-level availability; external job/cgroup bounds remain the authority."""
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_phys", "avail_phys", "total_page", "avail_page",
                    "total_virtual", "avail_virtual", "avail_extended_virtual",
                )
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return {"available_physical": int(status.avail_phys), "available_commit": int(status.avail_page)}
    if sys.platform.startswith("linux"):
        entries = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"MemAvailable", "CommitLimit", "Committed_AS"}:
                entries[key] = int(value.split()[0]) * 1024
        return {"available_physical": entries["MemAvailable"],
                "commit_estimate": entries["CommitLimit"] - entries["Committed_AS"]}
    raise RuntimeError("unsupported host telemetry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--outer-watchdog-confirmed", action="store_true")
    parser.add_argument("--arm", choices=ARMS, default="muon")
    parser.add_argument("--width", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--groups", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--microbatches", type=int, choices=range(1, 129), default=128)
    parser.add_argument("--chunk-elements", type=int, default=2**20)
    parser.add_argument("--gpu-cap-gib", type=float, default=12.5)
    parser.add_argument("--host-reserve-gib", type=float, default=1.5)
    parser.add_argument("--wall-seconds", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.execute and args.outer_watchdog_confirmed and 0 < args.wall_seconds <= 3600
            and 1 <= args.chunk_elements <= 2**22 and 0 < args.gpu_cap_gib <= 13
            and 1 <= args.host_reserve_gib <= 8):
        parser.error("explicit bounded execution and independent watchdog required")
    if args.out.exists() or args.out.resolve().is_relative_to(ROOT):
        parser.error("new receipt outside the checkout required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + args.wall_seconds
    reserve = args.host_reserve_gib * GIB
    cap = int(args.gpu_cap_gib * GIB)

    def guard():
        if time.monotonic() >= deadline:
            raise TimeoutError("local pilot wall cap reached")
        host = host_available()
        if min(host["available_physical"], host.get("available_commit", math.inf)) < reserve:
            raise MemoryError("host physical/commit reserve exhausted")
        if torch.cuda.memory_reserved(0) > cap:
            raise MemoryError("CUDA allocator reserve exceeded cap")

    for rel in ("training/aleph_next/continuation10b", "training/aleph_rlt_placement",
                "training/aleph_next/candidate01"):
        sys.path.insert(0, str(ROOT / rel))
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from restart import Aleph
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model

    def emit(event, **fields):
        row = {"event": event, "wall_s": time.monotonic() - start,
               "host_peak_rss_kib": host_peak_rss_kib(), **host_available(), **fields}
        with args.out.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        print(json.dumps(row, allow_nan=False), flush=True)

    try:
        backend = LocalCUDABackend()
        if "5080" not in backend.identity["hardware"] or backend.identity["compute_capability"] != "12.0":
            raise RuntimeError("expected RTX 5080 sm_120")
        if not torch.cuda.is_bf16_supported() or backend.identity["memory_free_at_start"] < cap + GIB:
            raise RuntimeError("BF16 or free VRAM preflight failed")
        torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
        torch.cuda.reset_peak_memory_stats(0)
        torch.set_num_threads(min(20, os.cpu_count() or 1))
        torch.manual_seed(137)
        torch.cuda.manual_seed_all(137)
        torch.set_float32_matmul_precision("highest")
        d = args.width
        heads, kv, ff = (16, 4, 8960) if d == 2048 else (8, 2, 4480)
        # Meta model: exact payload before allocating host weights.
        with torch.device("meta"):
            meta = Aleph(d, 49152, heads=heads, kv=kv, core_ff=ff)
        placement = validate_native_placement(((n, p.shape) for n, p in meta.named_parameters()), d, args.arm)
        params = placement["parameters"]
        host_payload = placement["host_payload_bytes"]
        emit("preflight", hardware=backend.identity, torch=torch.__version__, params=params,
             host_payload_bytes=host_payload, gpu_cap_bytes=cap, placement=placement,
             args=vars(args) | {"out": str(args.out)})
        host = host_available()
        if min(host["available_physical"], host.get("available_commit", math.inf)) < host_payload + reserve + GIB / 2:
            raise MemoryError("host payload + scratch + reserve preflight failed")
        del meta
        guard()
        net = Aleph(d, 49152, heads=heads, kv=kv, core_ff=ff)
        # Hold the original FP32 storage: never reconstruct masters from BF16 working weights.
        masters = [(n, p.detach()) for n, p in net.named_parameters()]
        prepare_tpu_working_model(net, backend.device)
        guard()
        opt = StreamedHostOptimizer(masters, net.named_parameters(), arm=args.arm, chunk_elements=args.chunk_elements)
        if opt.placement != placement:
            raise RuntimeError("optimizer placement differs from verified meta ledger")
        actual_state_bytes = sum(x.numel() * x.element_size() for pair in opt.moments.values()
                                 for x in pair if x is not None)
        if actual_state_bytes != placement["optimizer_bytes"]:
            raise RuntimeError("optimizer state payload differs from verified ledger")
        guard()
        fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=True)
        pos = torch.arange(2048, device=backend.device)[None]
        seg, docpos = pos // 512, pos % 512
        gen = torch.Generator().manual_seed(2026)
        ids = torch.randint(0, 49152, (args.microbatches, 2048), generator=gen)
        labels = ids.roll(-1, dims=1)
        labels[:, 511::512] = -100
        den = args.microbatches * 2044
        opt.zero()
        (fwd(ids[:1].to(backend.device), docpos, seg, labels[:1].to(backend.device)) / den).backward()
        opt.accumulate()
        opt.zero()
        backend.sync()
        guard()
        emit("warmup", memory=backend.memory())
        for _ in range(args.groups):
            guard()
            started = time.monotonic()
            total = 0.0
            for j in range(args.microbatches):
                guard()
                loss = fwd(ids[j:j + 1].to(backend.device), docpos, seg, labels[j:j + 1].to(backend.device))
                (loss / den).backward()
                total += float(loss.detach().cpu())
                opt.accumulate()
            backend.sync()
            if not math.isfinite(total):
                raise FloatingPointError("nonfinite pre-update loss")
            backward_s = time.monotonic() - started
            metrics = opt.update(2.5e-4, guard=guard)
            guard()
            elapsed = time.monotonic() - started
            emit(
                "group",
                arm=args.arm,
                assignment_sha256=placement["assignment_sha256"],
                step=opt.step,
                positions=args.microbatches * 2048,
                labels=den,
                loss=total / den,
                forward_backward_seconds=backward_s,
                group_seconds=elapsed,
                pos_per_s=args.microbatches * 2048 / elapsed,
                memory=backend.memory(),
                **metrics,
            )
        emit("complete", synthetic_only=True, production_checkpoint_written=False)
    except Exception as exc:
        emit("hold", error_type=type(exc).__name__, error=str(exc)[:1000])
        raise


if __name__ == "__main__":
    main()
