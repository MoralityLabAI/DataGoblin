"""DG-MUON-01 local CUDA validation probe (e.g. RTX 5080); reuses exact math and model from probe.py."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import statistics
import sys
import time
from ctypes import wintypes
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from probe import LR, adam_step, is_muon, muon_step, ns, shapes  # noqa: E402


def host_peak_rss_kib() -> int:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize // 1024)
        return 0
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class LocalCUDABackend:
    """Minimal CUDA backend adapter matching TorchTPUBackend's interface for local validation."""

    def __init__(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is not available")
        self.kind = "cuda"
        self.device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        self.identity = {
            "backend": "cuda",
            "hardware": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "world_size": 1,
            "memory_limit": int(total_b),
            "memory_free_at_start": int(free_b),
        }

    def sync(self) -> None:
        torch.cuda.synchronize(self.device)

    def memory(self) -> dict[str, int]:
        free_b, total_b = torch.cuda.mem_get_info(0)
        return {
            "allocated_bytes.all.current": int(torch.cuda.memory_allocated(0)),
            "allocated_bytes.all.peak": int(torch.cuda.max_memory_allocated(0)),
            "reserved_bytes.all.current": int(torch.cuda.memory_reserved(0)),
            "reserved_bytes.all.peak": int(torch.cuda.max_memory_reserved(0)),
            "free_bytes.current": int(free_b),
            "total_bytes": int(total_b),
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("matrix", "full1b"), default="matrix")
    p.add_argument("--arm", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--width", type=int, choices=(1024, 2048, 3072), default=2048)
    p.add_argument("--groups", type=int, choices=(1, 2), default=1)
    p.add_argument("--microbatches", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.mode == "full1b" and args.width == 3072:
        p.error("full 2B forbidden")
    if args.mode == "matrix" and args.width == 1024:
        p.error("matrix mode requires width 2048 or 3072")
    if args.out.exists():
        p.error("new external receipt path required")
    if args.out.resolve().is_relative_to(ROOT) and (ROOT / ".git").exists():
        p.error("receipts must stay outside checkout")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for rel in (
        "training/aleph_next/continuation10b",
        "training/aleph_rlt_placement",
        "training/aleph_next/candidate01",
    ):
        sys.path.insert(0, str(ROOT / rel))
    from restart import Aleph
    from tpu_backend import HostOffloadFP32AdamW, make_tpu_loss_fn, prepare_tpu_working_model

    start = time.monotonic()

    def emit(event: str, **kw: object) -> None:
        row = {
            "event": event,
            "seconds": round(time.monotonic() - start, 4),
            "host_peak_rss_kib": host_peak_rss_kib(),
            **kw,
        }
        with args.out.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        print(json.dumps(row, allow_nan=False), flush=True)

    torch.set_num_threads(min(20, os.cpu_count() or 1))
    torch.manual_seed(137)
    backend = LocalCUDABackend()
    device = backend.device
    torch.cuda.reset_peak_memory_stats(0)
    emit("start", args=vars(args) | {"out": str(args.out)}, hardware=backend.identity,
         torch=torch.__version__, memory=backend.memory())

    def direction(x: torch.Tensor) -> torch.Tensor:
        result = ns(x.to(torch.bfloat16).to(device)).cpu()
        backend.sync()
        return result

    def finite(x: torch.Tensor) -> None:
        if not bool(torch.isfinite(x).all()):
            raise FloatingPointError("nonfinite synthetic update")

    try:
        if args.mode == "matrix" or args.arm == "muon":
            for shape in ((32, 96), (96, 32), (32, 32)):
                x = torch.randn(shape)
                ref, actual = ns(x).float(), direction(x).float()
                error = float((ref - actual).norm() / ref.norm().clamp_min(1e-12))
                finite(actual)
                emit("direction_parity", shape=shape, relative_l2=error)
                if error > 0.15 or direction(torch.zeros_like(x)).count_nonzero().item():
                    raise RuntimeError("CUDA direction parity gate failed")

        if args.mode == "matrix":
            for name, shape, count, use_muon in shapes(args.width):
                g = (torch.randn(shape) * 1e-5).to(device)
                w0 = torch.randn(shape) * 0.01
                dev_dtype = torch.bfloat16 if use_muon else torch.float32
                if use_muon:
                    t = time.monotonic()
                    finite(direction(w0))
                    emit("shape_warmup", name=name, shape=shape, seconds_warmup=round(time.monotonic() - t, 5))
                    # Measure pure on-device NS time vs round-trip direction() time
                    w_dev = w0.to(torch.bfloat16).to(device)
                    backend.sync()
                    t_ns = time.monotonic()
                    for _ in range(3):
                        _ = ns(w_dev)
                    backend.sync()
                    ns_dev_s = (time.monotonic() - t_ns) / 3.0
                    del w_dev
                else:
                    ns_dev_s = 0.0

                for arm in (("adamw", "muon") if use_muon else ("adamw",)):
                    w, m = w0.clone(), torch.zeros_like(w0)
                    v = torch.zeros_like(w0) if arm == "adamw" else None
                    times = []
                    for step in (1, 2, 3):
                        backend.sync()
                        t = time.monotonic()
                        grad = g.cpu()
                        if arm == "adamw":
                            adam_step(w, grad, m, v, step)
                        else:
                            muon_step(w, grad, m, direction)
                        finite(w)
                        finite(m)
                        if v is not None:
                            finite(v)
                        updated = w.to(dev_dtype).to(device)
                        backend.sync()
                        times.append(time.monotonic() - t)
                        del updated, grad
                    emit(
                        "matrix",
                        name=name,
                        shape=shape,
                        count=count,
                        arm=arm,
                        median_seconds=round(statistics.median(times), 6),
                        ns_device_only_seconds=round(ns_dev_s, 6) if arm == "muon" else 0.0,
                        times=[round(x, 6) for x in times],
                        memory=backend.memory(),
                    )
                    del w, m, v
                del g, w0
                gc.collect()
                torch.cuda.empty_cache()
        else:
            d = args.width
            heads, kv, core_ff = (16, 4, 8960) if d == 2048 else (8, 2, 4480)
            if args.arm == "muon" and d == 2048:
                for name, shape, _, yes in shapes(2048):
                    if yes:
                        t = time.monotonic()
                        finite(direction(torch.randn(shape)))
                        emit("shape_warmup", name=name, shape=shape, seconds_warmup=round(time.monotonic() - t, 5))
            cfg = json.loads((ROOT / "training/aleph_next/candidate01/RECIPE.json").read_text())
            torch.manual_seed(137)
            net = Aleph(d, 49152, heads=heads, kv=kv, core_ff=core_ff)
            n_params = sum(p.numel() for p in net.parameters())
            if d == 2048:
                assert n_params == 999352320
            prepare_tpu_working_model(net, device)
            gc.collect()
            if args.arm == "adamw":
                opt = HostOffloadFP32AdamW(net, cfg, backend)
                mapping = {n: is_muon(n, w) for n, w in opt.named}
            else:
                # Allocate only m (no unused hidden v) so Hybrid Muon saves ~3.6 GB host RAM at 1B.
                opt = HostOffloadFP32AdamW.__new__(HostOffloadFP32AdamW)
                opt.device_named = list(net.named_parameters())
                opt.cfg = cfg["optimizer"]
                opt.backend = backend
                opt.step = 0
                opt.named = []
                opt.moments = {}
                opt.grad_acc = {}
                opt._last_acc_key = opt.device_named[-1][0]
                opt._has_accumulated = False
                opt._dev_params = [p for _, p in opt.device_named]
                opt._acc_list = []
                mapping = {}
                for name, param in opt.device_named:
                    master = param.detach().to("cpu", dtype=torch.float32).clone()
                    opt.named.append((name, master))
                    yes = is_muon(name, master)
                    mapping[name] = yes
                    m_buf = torch.zeros(param.shape, dtype=torch.float32, device="cpu")
                    v_buf = None if yes else torch.zeros(param.shape, dtype=torch.float32, device="cpu")
                    opt.moments[name] = (m_buf, v_buf)
                    acc = torch.zeros(param.shape, dtype=torch.float32, device=param.device)
                    opt.grad_acc[name] = acc
                    opt._acc_list.append(acc)
                opt._device_barrier()
            assert sum(mapping.values()) == 98
            fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=True)
            pos = torch.arange(2048, device=device)[None]
            seg = pos // 512
            docpos = pos % 512
            gen = torch.Generator().manual_seed(2026)
            mb = args.microbatches
            ids = torch.randint(0, 49152, (mb, 2048), generator=gen)
            labels = ids.roll(-1, dims=1)
            labels[:, 511::512] = -100
            den = mb * 2044
            opt.zero()
            t = time.monotonic()
            (fwd(ids[:1].to(device), docpos, seg, labels[:1].to(device)) / den).backward()
            for name, p_dev in opt.device_named:
                if p_dev.grad is None:
                    raise ValueError(f"missing grad {name}")
                opt.grad_acc[name].add_(p_dev.grad.float())
                p_dev.grad = None
            opt.zero()
            backend.sync()
            emit(
                "full1b_warmup",
                width=d,
                params=n_params,
                wall=round(time.monotonic() - t, 4),
                memory=backend.memory(),
            )
            for _ in range(args.groups):
                backend.sync()
                t = time.monotonic()
                total = 0.0
                for j in range(mb):
                    loss = fwd(ids[j:j + 1].to(device), docpos, seg, labels[j:j + 1].to(device))
                    (loss / den).backward()
                    total += float(loss.detach().cpu())
                    for name, p_dev in opt.device_named:
                        opt.grad_acc[name].add_(p_dev.grad.float())
                        p_dev.grad = None
                    opt._has_accumulated = True
                backend.sync()
                opt_start = time.monotonic()
                if args.arm == "adamw":
                    norm = opt.update(LR)
                else:
                    with torch.no_grad():
                        grads = [opt.grad_acc[n].detach().cpu() for n, _ in opt.named]
                        norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
                        if not math.isfinite(norm):
                            raise FloatingPointError("nonfinite gradient")
                        clip = min(1.0, 1.0 / (norm + 1e-6))
                        for (n, w), g in zip(opt.named, grads, strict=True):
                            m, v = opt.moments[n]
                            g = g * clip
                            if mapping[n]:
                                muon_step(w, g, m, direction)
                            else:
                                adam_step(w, g, m, v, opt.step + 1)
                            finite(w)
                            finite(m)
                            if v is not None:
                                finite(v)
                        del grads
                        opt.sync_weights_to_device()
                        opt.step += 1
                        opt.zero()
                backend.sync()
                elapsed = time.monotonic() - t
                opt_wall = time.monotonic() - opt_start
                positions = mb * 2048
                emit(
                    "full1b_group",
                    width=d,
                    params=n_params,
                    arm=args.arm,
                    step=opt.step,
                    microbatches=mb,
                    positions=positions,
                    labels=den,
                    loss=total / den,
                    grad_norm=norm,
                    optimizer_wall=round(opt_wall, 4),
                    group_wall=round(elapsed, 4),
                    pos_per_s=round(positions / elapsed, 2),
                    memory=backend.memory(),
                )
        emit("complete", mode=args.mode)
    except Exception as exc:
        emit("hold", error_type=type(exc).__name__, error=str(exc)[:1000])
        raise


if __name__ == "__main__":
    main()
