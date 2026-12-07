"""DG-MUON-01: synthetic matrix/1B probe; never loads or saves a training checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

import torch

LR = 2.5e-4
B1, B2, MU, EPS = 0.9, 0.95, 0.95, 1e-8
ROOT = Path(__file__).resolve().parents[3]


def shapes(d: int):
    f = {2048: 8960, 3072: 11520}[d]
    return [
        ("q_o", (d, d), 28, True), ("k_v", (d // 4, d), 28, True),
        ("core_up_gate", (f, d), 20, True), ("core_down", (d, f), 10, True),
        ("shell_up_gate", (4*d, d), 8, True), ("shell_down", (d, 4*d), 4, True),
        ("tied_embed", (49152, d), 1, False), ("norm", (d,), 29, False),
    ]


def is_muon(name: str, p: torch.Tensor) -> bool:
    if re.fullmatch(r"blocks\.\d+\.(q|kp|v|o|up|gate|down)\.weight", name):
        if p.ndim != 2:
            raise ValueError(f"invalid hidden matrix {name}")
        return True
    if name == "embed.weight" and p.ndim == 2:
        return False
    if (name == "norm.weight" or re.fullmatch(r"blocks\.\d+\.n[12]\.weight", name)) and p.ndim == 1:
        return False
    raise ValueError(f"unknown parameter {name}")


def ns(x: torch.Tensor) -> torch.Tensor:
    """Pinned quintic Muon direction, smaller Gram, BF16 GEMMs."""
    z = x.to(torch.bfloat16)
    tall = z.shape[0] > z.shape[1]
    if tall:
        z = z.T
    z = z / z.norm().clamp(min=1e-7)
    for _ in range(5):
        a = z @ z.T
        b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
        z = torch.addmm(z, b, z, beta=3.4445)
    return z.T if tall else z


@torch.no_grad()
def adam_step(w, g, m, v, step, lr=LR):
    m.lerp_(g, 1-B1)
    v.mul_(B2).addcmul_(g, g, value=1-B2)
    w.mul_(1-lr*(0.1 if w.ndim >= 2 else 0.0))
    w.add_((-lr/(1-B1**step))*m/(v.sqrt()/math.sqrt(1-B2**step)+EPS))


@torch.no_grad()
def muon_step(w, g, m, direction, lr=LR):
    m.lerp_(g, 1-MU)
    u = direction(g.lerp(m, MU))
    w.mul_(1-lr*0.1)
    w.add_(u, alpha=-lr*0.2*math.sqrt(max(w.shape)))


def cpu_check():
    torch.set_num_threads(1)
    torch.manual_seed(137)
    assert [sum(math.prod(s)*n for _, s, n, _ in shapes(d)) for d in (2048, 3072)] == [999352320, 1996053504]
    assert sum(n for _, _, n, yes in shapes(2048) if yes) == 98
    for shape in ((32, 96), (96, 32), (32, 32)):
        w = torch.randn(shape)
        ref = torch.nn.Parameter(w.clone())
        opt = torch.optim.Muon([ref], lr=LR, momentum=MU, adjust_lr_fn="match_rms_adamw")
        m = torch.zeros_like(w)
        for _ in range(3):
            g = torch.randn_like(w)*0.01
            ref.grad = g.clone()
            opt.step()
            muon_step(w, g, m, ns)
            torch.testing.assert_close(w, ref, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(m, opt.state[ref]["momentum_buffer"], rtol=0, atol=0)
        assert not ns(torch.zeros(shape)).count_nonzero().item()
        a, b = ns(g.T).T.float(), ns(g).float()
        assert float((a-b).norm()/b.norm()) <= 0.15
    for shape in ((32, 96), (32,)):
        w = torch.randn(shape)
        ref = torch.nn.Parameter(w.clone())
        opt = torch.optim.AdamW([ref], lr=LR, betas=(B1, B2), eps=EPS,
                                weight_decay=0.1 if w.ndim == 2 else 0.0, foreach=False)
        m, v = torch.zeros_like(w), torch.zeros_like(w)
        for step in range(1, 4):
            g = torch.randn_like(w)*0.01
            ref.grad = g.clone()
            opt.step()
            adam_step(w, g, m, v, step)
            torch.testing.assert_close(w, ref, rtol=1e-6, atol=1e-7)
    assert is_muon("blocks.1.q.weight", torch.zeros(2, 2))
    assert not is_muon("embed.weight", torch.zeros(2, 2))
    assert not is_muon("blocks.1.n1.weight", torch.zeros(2))
    try:
        is_muon("unknown.weight", torch.zeros(2, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("unknown parameter accepted")
    print(json.dumps({"cpu_check": "PASS", "torch": torch.__version__, "full_checkout": False}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--mode", choices=("matrix", "full1b"), default="matrix")
    p.add_argument("--arm", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--width", type=int, choices=(2048, 3072), default=2048)
    p.add_argument("--groups", type=int, choices=(1, 2), default=1)
    p.add_argument("--wall-seconds", type=int, default=240)
    p.add_argument("--rate-cu-hour", type=float)
    p.add_argument("--session-elapsed-seconds", type=float)
    p.add_argument("--out", type=Path)
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    args = p.parse_args()
    if args.self_test:
        if args.execute:
            p.error("self-test cannot execute TPU")
        cpu_check()
        return
    if not (args.execute and args.outer_watchdog_confirmed and args.out and args.rate_cu_hour is not None and
            args.session_elapsed_seconds is not None and 0 < args.rate_cu_hour < 60 and
            math.isfinite(args.session_elapsed_seconds) and
            args.session_elapsed_seconds >= 0 and 0 < args.wall_seconds <= 720):
        p.error("explicit execute, independent watchdog, rate, billed session age, out and bounded wall required")
    if args.session_elapsed_seconds + args.wall_seconds + 120 > 3600/args.rate_cu_hour:
        p.error("1 CU budget with 120s disconnect reserve exceeded")
    if args.mode == "full1b" and args.width != 2048:
        p.error("full 2B forbidden")
    if args.out.exists():
        p.error("new external receipt path required")
    if args.out.resolve().is_relative_to(ROOT) and (ROOT / ".git").exists():
        p.error("receipts must stay outside checkout")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + args.wall_seconds

    def guard():
        if time.monotonic() >= deadline:
            raise TimeoutError("pilot wall budget reached")

    def emit(event, **kw):
        rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else 0
        row = dict(event=event, seconds=time.monotonic()-start,
                   host_peak_rss_kib=rss_kib, **kw)
        with args.out.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False)+"\n")
            fp.flush()
            os.fsync(fp.fileno())
        print(json.dumps(row, allow_nan=False), flush=True)

    for rel in ("training/aleph_next/continuation10b", "training/aleph_rlt_placement",
                "training/aleph_next/candidate01"):
        sys.path.insert(0, str(ROOT / rel))
    from restart import Aleph
    from tpu_backend import HostOffloadFP32AdamW, TorchTPUBackend, make_tpu_loss_fn, prepare_tpu_working_model

    torch.set_num_threads(min(24, os.cpu_count() or 1))
    torch.manual_seed(137)
    backend = TorchTPUBackend()
    device = backend.device
    if "v5e" not in str(backend.identity["hardware"]).lower():
        raise RuntimeError(f"expected v5e, got {backend.identity}")
    emit("start", args=vars(args) | {"out": str(args.out)}, hardware=backend.identity,
         torch=torch.__version__, memory=backend.memory())
    # Fail on graph breaks; keep shape specialization above the nine known shapes.
    torch._dynamo.config.suppress_errors = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 32
    else:
        torch._dynamo.config.cache_size_limit = 32
    compiled = torch.compile(ns, backend="tpu", fullgraph=True, dynamic=False)

    def direction(x):
        guard()
        result = compiled(x.to(torch.bfloat16).to(device)).cpu()
        backend.sync()
        return result

    def sample_memory():
        stats = backend.memory()
        keys = ("allocated_bytes.all.current", "reserved_bytes.all.current",
                "allocated_bytes.current", "reserved_bytes.current")
        current = [stats[k] for k in keys if k in stats]
        if args.mode == "full1b" and not current:
            raise RuntimeError("current HBM telemetry unavailable; full1b HOLD")
        limit = min(int(backend.identity["memory_limit"]), 16_909_336_064)
        if current and max(current) > 0.85 * limit:
            raise MemoryError("current HBM exceeded 85% guard")
        return stats

    def finite(x):
        if not bool(torch.isfinite(x).all()):
            raise FloatingPointError("nonfinite synthetic update")

    try:
        if args.mode == "matrix" or args.arm == "muon":
            for shape in ((32, 96), (96, 32), (32, 32)):
                guard()
                x = torch.randn(shape)
                ref, actual = ns(x).float(), direction(x).float()
                error = float((ref-actual).norm()/ref.norm().clamp_min(1e-12))
                finite(actual)
                emit("direction_parity", shape=shape, relative_l2=error)
                if error > 0.15 or direction(torch.zeros_like(x)).count_nonzero().item():
                    raise RuntimeError("TPU direction parity gate failed")
        if args.mode == "matrix":
            for name, shape, count, use_muon in shapes(args.width):
                guard()
                # Each case uses one physical tensor, never an entire 2B model.
                g = (torch.randn(shape)*1e-5).to(device)
                w0 = torch.randn(shape)*0.01
                dev_dtype = torch.bfloat16 if use_muon else torch.float32
                if use_muon:
                    t = time.monotonic()
                    finite(direction(w0))
                    emit("shape_warmup", name=name, shape=shape, seconds_compile_and_call=time.monotonic()-t)
                for arm in (("adamw", "muon") if use_muon else ("adamw",)):
                    guard()
                    w, m = w0.clone(), torch.zeros_like(w0)
                    v = torch.zeros_like(w0) if arm == "adamw" else None
                    times = []
                    for step in (1, 2):
                        guard()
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
                        times.append(time.monotonic()-t)
                        del updated, grad
                    emit("matrix", name=name, shape=shape, count=count, arm=arm,
                         median_seconds=statistics.median(times), times=times, memory=sample_memory())
                    del w, m, v
                del g, w0
                gc.collect()
        else:
            sample_memory()
            if args.arm == "muon":
                for name, shape, _, yes in shapes(2048):
                    if yes:
                        guard()
                        t = time.monotonic()
                        finite(direction(torch.randn(shape)))
                        emit("shape_warmup", name=name, shape=shape, seconds_compile_and_call=time.monotonic()-t)
            cfg = json.loads((ROOT / "training/aleph_next/candidate01/RECIPE.json").read_text())
            # Muon prewarming consumes CPU RNG; reset before matched fresh init.
            torch.manual_seed(137)
            net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
            assert sum(p.numel() for p in net.parameters()) == 999352320
            prepare_tpu_working_model(net, device)
            opt = HostOffloadFP32AdamW(net, cfg, backend)
            sample_memory()
            mapping = {n: is_muon(n, w) for n, w in opt.named}
            assert sum(mapping.values()) == 98
            if args.arm == "muon":
                # Pilot only: allocate incumbent state once, discard hidden second moments.
                for n, yes in mapping.items():
                    if yes:
                        opt.moments[n] = (opt.moments[n][0], None)
            fwd = make_tpu_loss_fn(net, compile_tpu=True, remat=True)
            pos = torch.arange(2048, device=device)[None]
            seg = pos // 512
            docpos = pos % 512
            gen = torch.Generator().manual_seed(2026)
            ids = torch.randint(0, 49152, (128, 2048), generator=gen)
            labels = ids.roll(-1, dims=1)
            labels[:, 511::512] = -100
            den = 128*2044
            opt.zero()
            guard()
            t = time.monotonic()
            (fwd(ids[:1].to(device), docpos, seg, labels[:1].to(device))/den).backward()
            opt.accumulate_microbatch_grads()
            opt.zero()
            emit("full1b_warmup", wall=time.monotonic()-t, memory=sample_memory())
            for _ in range(args.groups):
                guard()
                t = time.monotonic()
                total = 0.0
                for j in range(128):
                    guard()
                    loss = fwd(ids[j:j+1].to(device), docpos, seg, labels[j:j+1].to(device))
                    (loss/den).backward()
                    total += float(loss.detach().cpu())
                    opt.accumulate_microbatch_grads()
                    if j % 16 == 0:
                        sample_memory()
                guard()
                opt_start = time.monotonic()
                if args.arm == "adamw":
                    norm = opt.update(LR)
                else:
                    with torch.no_grad():
                        grads = [opt.grad_acc[n].detach().cpu() for n, _ in opt.named]
                        norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
                        if not math.isfinite(norm):
                            raise FloatingPointError("nonfinite gradient")
                        clip = min(1.0, 1.0/(norm+1e-6))
                        for (n, w), g in zip(opt.named, grads, strict=True):
                            guard()
                            m, v = opt.moments[n]
                            g = g*clip
                            if mapping[n]:
                                muon_step(w, g, m, direction)
                            else:
                                adam_step(w, g, m, v, opt.step+1)
                            finite(w)
                            finite(m)
                            if v is not None:
                                finite(v)
                        del grads
                        opt.sync_weights_to_device()
                        opt.step += 1
                        opt.zero()
                elapsed = time.monotonic()-t
                emit("full1b_group", arm=args.arm, step=opt.step, positions=262144, labels=den,
                     loss=total/den, grad_norm=norm, optimizer_wall=time.monotonic()-opt_start,
                     group_wall=elapsed, pos_per_s=262144/elapsed, memory=sample_memory())
        emit("complete", mode=args.mode)
    except Exception as exc:
        emit("hold", error_type=type(exc).__name__, error=str(exc)[:1000])
        raise


if __name__ == "__main__":
    main()
