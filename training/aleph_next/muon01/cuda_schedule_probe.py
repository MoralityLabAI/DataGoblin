"""DG-MUON-02D: bounded, synthetic CUDA schedule and transport probe."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
import time

import torch

from schedule_probe import SCHEDULES
from shared_core_probe import ARMS, polynomial, prepare

GIB = 2**30
MIB = 2**20
HOST_ARMS = ("native", "inc_fp16", "default_fp16", "default_bf16")
DEVICE_NORM = "default_fp16_device"
LIVE_ARMS = (*HOST_ARMS, DEVICE_NORM)
COUNTS = (28, 28, 20, 10, 8, 4)
ROOT = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else None


def schedule_arm(arm):
    return "default_fp16" if arm == DEVICE_NORM else arm


def geometry(width):
    ff = {2048: 8960, 3072: 11520}[width]
    return ((width, width), (width//4, width), (ff, width),
            (width, ff), (4*width, width), (width, 4*width))


def fixture(shape, kind, seed):
    rng = torch.Generator().manual_seed(seed)
    m, n = shape
    if kind == "dense":
        return torch.randn(shape, generator=rng), None
    u = torch.linalg.qr(torch.randn(m, 4, generator=rng, dtype=torch.float64)).Q
    v = torch.linalg.qr(torch.randn(n, 4, generator=rng, dtype=torch.float64)).Q
    s = torch.logspace(0, -3, 4, dtype=torch.float64)
    return (u.float()*s.float()) @ v.float().T, (u, v, s)


def rank_metrics(z, coords, arm):
    """FP64 reference norm and projections, with bounded row scratch."""
    u, v, s = coords
    schedule = ARMS[schedule_arm(arm)][0]
    coeffs, safety, _ = SCHEDULES[schedule]
    n = float(s.norm())
    t = s / (max(n, 1e-7) if schedule == "incumbent" else safety*n + 1e-8)
    for a, b, c in coeffs:
        t = t*(a + t.square()*(b + c*t.square()))
    active = torch.zeros(4, 4, dtype=torch.float64)
    energy = 0.0
    for lo in range(0, z.shape[0], 128):
        tile = z[lo:lo+128].double()
        active += u[lo:lo+128].T @ (tile @ v)
        energy += float(tile.square().sum())
    ref2 = float(t.square().sum())
    error2 = energy + ref2 - 2*float(active.diagonal() @ t)
    return {"relative_l2": math.sqrt(max(0., error2)/ref2),
            "outside_energy": max(0., 1-float(active.square().sum())/max(energy, 1e-30))}


def timed(g, arm, device, guard):
    """Synchronous roundtrip, excludes fixture construction and validation."""
    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()
    guard()
    a = stamp()
    payload = g if arm == DEVICE_NORM else prepare(g, arm).contiguous()
    b = stamp()
    x = payload.to(device, copy=True)
    c = stamp()
    normalized = prepare(x, schedule_arm(arm)) if arm == DEVICE_NORM else x
    norm_done = stamp()
    y = polynomial(normalized, schedule_arm(arm))
    d = stamp()
    z = y.to("cpu", copy=True)
    e = stamp()
    assert x.dtype == payload.dtype and normalized.dtype == y.dtype == z.dtype
    assert y.dtype == ARMS[schedule_arm(arm)][1] and z.shape == g.shape
    guard()
    return z, {"host_s": b-a, "h2d_s": c-b, "device_norm_s": norm_done-c, "polynomial_s": d-norm_done,
               "d2h_s": e-d, "roundtrip_s": e-a,
               "h2d_bytes": payload.numel()*payload.element_size(),
               "d2h_bytes": z.numel()*z.element_size()}


def self_test():
    from precision_probe import exact_direction, measures

    torch.set_num_threads(1)
    count = 0
    for shape in ((16, 64), (64, 16), (32, 32)):
        g, coords = fixture(shape, "rank4", 1901)
        u, v, s = coords
        for arm in LIVE_ARMS:
            z, row = timed(g, arm, torch.device("cpu"), lambda: None)
            ref = exact_direction(ARMS[schedule_arm(arm)][0], u, v, s)
            expected = measures(z.double(), ref, u @ v.T, u, v)
            actual = rank_metrics(z, coords, arm)
            assert abs(expected[0]-actual["relative_l2"]) < 1e-8
            assert abs(expected[2]-actual["outside_energy"]) < 1e-8
            assert row["h2d_bytes"] == (4 if arm == DEVICE_NORM else 2)*g.numel()
            assert row["d2h_bytes"] == 2*g.numel()
            assert abs(sum(row[k] for k in ("host_s", "h2d_s", "device_norm_s", "polynomial_s", "d2h_s"))
                       - row["roundtrip_s"]) < 1e-9
            assert torch.isfinite(z).all()
            zero, _ = timed(torch.zeros_like(g), arm, torch.device("cpu"), lambda: None)
            assert not zero.count_nonzero()
            count += 1
    assert len(set(geometry(2048))) == len(set(geometry(3072))) == 6
    g, _ = fixture((32, 64), "dense", 2033)
    host, _ = timed(g, "default_fp16", torch.device("cpu"), lambda: None)
    device, _ = timed(g, DEVICE_NORM, torch.device("cpu"), lambda: None)
    torch.testing.assert_close(host, device, rtol=0, atol=0)
    return count


def host_screen(width):
    """Full-size CPU transport preparation, without CUDA or polynomial GEMMs."""
    torch.set_num_threads(1)
    rows = []
    for index, shape in enumerate(geometry(width)):
        g, _ = fixture(shape, "dense", 4109+index)
        for arm in HOST_ARMS[index%4:]+HOST_ARMS[:index%4]:
            elapsed = []
            for repeat in range(4):
                start = time.perf_counter()
                x = prepare(g, arm).contiguous()
                dt = time.perf_counter()-start
                assert x.shape == g.shape and x.element_size() == 2
                assert torch.isfinite(x).all()
                if repeat:
                    elapsed.append(dt)
                del x
            rows.append({"width": width, "shape": shape, "arm": arm,
                         "median_host_s": statistics.median(elapsed),
                         "h2d_bytes": g.numel()*2})
        del g
    return {"rows": rows, "host_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def qualify(cases, width, repeats):
    """Frozen rank-four accuracy and complete dense-roundtrip projection gates."""
    shapes = geometry(width)
    expected = {(shape, kind, arm) for shape in shapes
                for kind in ("dense", "rank4") for arm in LIVE_ARMS}
    rows = {(tuple(row["shape"]), row["kind"], row["arm"]): row for row in cases}
    if len(cases) != len(expected) or set(rows) != expected:
        raise ValueError("incomplete or duplicate case inventory")
    if any(len(row["repeats"]) != repeats for row in cases):
        raise ValueError("incomplete repeat inventory")
    projection = {}
    result = {}
    for arm in LIVE_ARMS:
        projection[arm] = sum(count*rows[shape, "dense", arm]["median"]["roundtrip_s"]
                              for shape, count in zip(shapes, COUNTS, strict=True))
        rank = [r for shape in shapes for r in rows[shape, "rank4", arm]["repeats"]]
        mean = statistics.mean(r["relative_l2"] for r in rank)
        worst = max(r["relative_l2"] for r in rank)
        leak = max(r["outside_energy"] for r in rank)
        result[arm] = {"mean_rank4_error": mean, "max_rank4_error": worst,
                       "max_rank4_outside_energy": leak,
                       "accuracy_gate": mean <= .10 and worst <= .15 and leak <= .02,
                       "projected_dense_roundtrip_s": projection[arm]}
    for arm, row in result.items():
        row["projected_time_ratio_to_native"] = projection[arm]/projection["native"]
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--host-screen", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--lease-confirmed", action="store_true")
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    p.add_argument("--host-cap-confirmed", action="store_true")
    p.add_argument("--width", type=int, choices=(2048, 3072), default=2048)
    p.add_argument("--wall-seconds", type=int, default=300)
    p.add_argument("--vram-cap-mib", type=int, default=2048)
    p.add_argument("--host-cap-mib", type=int, default=4096)
    p.add_argument("--repeats", type=int, choices=(3, 5), default=3)
    p.add_argument("--out", type=Path)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if sum((args.self_test, args.host_screen, args.execute)) > 1:
        p.error("self-test, host-screen and execute are exclusive")
    if args.host_screen:
        print(json.dumps({"torch": torch.__version__, **host_screen(args.width)}, allow_nan=False))
        return
    if args.self_test:
        print(json.dumps({"self_test": "PASS", "comparisons": self_test(), "torch": torch.__version__}))
        return
    if not (args.execute and args.lease_confirmed and args.outer_watchdog_confirmed
            and args.host_cap_confirmed and 0 < args.wall_seconds <= 600
            and 512 <= args.vram_cap_mib <= 2048 and 1024 <= args.host_cap_mib <= 4096
            and args.out is not None):
        p.error("explicit execution, verified lease, external watchdog, host cap and bounded limits required")
    if args.out.exists() or (ROOT is not None and (ROOT/".git").exists()
                             and args.out.resolve().is_relative_to(ROOT)):
        p.error("fresh receipt path outside checkout required")
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        p.error("Linux with exactly one visible CUDA device required")
    start = time.monotonic()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    cap = args.vram_cap_mib*MIB
    free, total = torch.cuda.mem_get_info(device)
    if "5080" not in props.name or not torch.cuda.is_bf16_supported() or free < cap+GIB:
        p.error("RTX 5080, BF16 and cap plus 1 GiB free VRAM required")
    torch.cuda.set_per_process_memory_fraction(cap/props.total_memory, device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def guard():
        if time.monotonic()-start > args.wall_seconds:
            raise TimeoutError("inner wall cap")
        if torch.cuda.memory_reserved(device) > cap:
            raise MemoryError("allocator reserve cap")
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > args.host_cap_mib*MIB:
            raise MemoryError("host RSS cap")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        def emit(**row):
            row["wall_s"] = time.monotonic()-start
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        emit(event="start", device=props.name, torch=torch.__version__, cuda=torch.version.cuda,
             free=free, total=total, args=vars(args)|{"out": str(args.out)},
             reduced_precision_reduction=False, tf32=False)
        try:
            for arm in LIVE_ARMS:
                g, _ = fixture((32, 64), "dense", 2003)
                cpu = polynomial(prepare(g, schedule_arm(arm)), schedule_arm(arm)).float()
                z, _ = timed(g, arm, device, guard)
                err = float((cpu-z.float()).norm()/cpu.norm())
                zero, _ = timed(torch.zeros_like(g), arm, device, guard)
                emit(event="small_parity", arm=arm, relative_l2=err,
                     zero_preserved=not bool(zero.count_nonzero()))
                if not math.isfinite(err) or err > .15 or zero.count_nonzero():
                    raise RuntimeError("small-device parity failed")
            index = 0
            cases = []
            for shape in geometry(args.width):
                for kind in ("dense", "rank4"):
                    guard()
                    g, coords = fixture(shape, kind, 3001+index)
                    order = LIVE_ARMS[index%len(LIVE_ARMS):]+LIVE_ARMS[:index%len(LIVE_ARMS)]
                    for arm in order:
                        guard()
                        torch.cuda.reset_peak_memory_stats(device)
                        warm, warm_timing = timed(g, arm, device, guard)
                        if not torch.isfinite(warm).all():
                            raise FloatingPointError("warmup nonfinite")
                        del warm
                        rows = []
                        for _ in range(args.repeats):
                            z, metrics = timed(g, arm, device, guard)
                            if not torch.isfinite(z).all():
                                raise FloatingPointError("nonfinite direction")
                            metrics["rms"] = float(z.float().square().mean().sqrt())
                            if coords is not None:
                                metrics.update(rank_metrics(z, coords, arm))
                            rows.append(metrics)
                            del z
                        case = dict(shape=shape, kind=kind, arm=arm, warmup=warm_timing,
                                    repeats=rows, median={k: statistics.median(r[k] for r in rows) for k in rows[0]},
                                    peak_allocated=torch.cuda.max_memory_allocated(device),
                                    peak_reserved=torch.cuda.max_memory_reserved(device),
                                    host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                        cases.append(case)
                        emit(event="case", **case)
                    del g, coords
                    index += 1
            guard()
            emit(event="complete", cases=index*len(LIVE_ARMS), qualification=qualify(cases, args.width, args.repeats))
        except BaseException as exc:
            emit(event="abort", reason=type(exc).__name__, detail=str(exc))
            raise


if __name__ == "__main__":
    main()
