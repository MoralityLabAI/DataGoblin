"""Tiny direct-A BF16 gate using the pinned production optimizer and forward math."""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from runner import PIN, CastPool, compare, native_module

ARMS = ("native", "native_remat", "independent_core", "shared_graph_core")
ROOTS = (14021, 14022, 14023)
DEPTHS = (2, 4, 8)


@contextmanager
def patch(native, depth, pool, core_ids):
    old_schedule, old_dense = native.schedule, native.dense

    def schedule(r, s):
        if (r, s) != (2, 1):
            raise ValueError("unexpected native schedule")
        return old_schedule(depth, s)

    def dense(x, w, dtype):
        if pool is not None and id(w) in core_ids:
            return pool.dense(x, w, dtype)
        return old_dense(x, w, dtype)

    native.schedule, native.dense = schedule, dense
    try:
        yield
    finally:
        native.schedule, native.dense = old_schedule, old_dense


def clone(t):
    return t.detach().cpu().clone()


def state(net, opt):
    out = {f"param.{k}": clone(v) for k, v in net.state_dict().items()}
    for k, (m, v) in opt.moments.items():
        out[f"m.{k}"], out[f"v.{k}"] = clone(m), clone(v)
    out["step"] = torch.tensor(opt.step)
    return out


def restore(native, cfg, backend, base, net, opt):
    """In-memory serialization fixture; not production checkpoint publication."""
    device = backend.device
    buf = io.BytesIO()
    payload = {"model": net.state_dict(), "moments": opt.moments, "step": opt.step,
               "cpu_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
    torch.save(payload, buf)
    buf.seek(0)
    ck = torch.load(buf, map_location="cpu", weights_only=True)
    restored = copy.deepcopy(base)
    restored.load_state_dict(ck["model"], strict=True)
    new_opt = native.FP32AdamW(restored, cfg, backend)
    new_opt.step = ck["step"]
    for k, (m, v) in ck["moments"].items():
        new_opt.moments[k][0].copy_(m)
        new_opt.moments[k][1].copy_(v)
    torch.set_rng_state(ck["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(ck["cuda_rng"], device)
    result = compare(state(net, opt), state(restored, new_opt))
    if not result["bitwise"]:
        raise RuntimeError("fixture restore changed state")
    return restored, new_opt


def make_packs(seed, device):
    g = torch.Generator().manual_seed(seed)
    groups = []
    for _ in range(2):
        packs = []
        for count, n in ((5, 8), (2, 5), (0, 5)):
            ids = torch.randint(1, 64, (1, 8), generator=g)
            pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
            seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
            if n == 5:
                ids[:, n:] = 0
                seg[:, n:] = -1
                pos[:, n:] = 0
            y = torch.full_like(ids, -100)
            valid = [0, 1, 2, 4, 5][:count]
            y[:, valid] = ids[:, [v + 1 for v in valid]]
            packs.append(tuple(v.to(device) for v in (ids, pos, seg, y)))
        groups.append(packs)
    return groups


def learning_rate(cfg, absolute):
    # This tiny fixture is entirely within the pinned warmup interval.
    opt = cfg["optimizer"]
    if not 0 < absolute < opt["warmup_tokens"]:
        raise ValueError("fixture outside warmup")
    return opt["peak_lr"] * absolute / opt["warmup_tokens"]


def run(native, cfg, backend, base, groups, depth, arm, restart=False, deadline=math.inf):
    net = copy.deepcopy(base)
    opt = native.FP32AdamW(net, cfg, backend)
    device = backend.device
    snapshots, diagnostics = {}, []
    absolute = 10_000_000
    for i, packs in enumerate(groups):
        if i == 1 and restart:
            net, opt = restore(native, cfg, backend, base, net, opt)
        core_ids = {id(p) for block in net.blocks[1:11] for p in block.parameters() if p.ndim == 2}
        if len(core_ids) != 70:
            raise ValueError("core matrix identity changed")
        opt.zero()
        denom = sum(int((y != -100).sum()) for _, _, _, y in packs)
        if denom != 7:
            raise ValueError("fixture label count changed")
        den = torch.tensor(float(denom), device=device, dtype=torch.float32)
        for j, (ids, pos, seg, y) in enumerate(packs):
            if time.monotonic() >= deadline:
                raise TimeoutError("fixture wall cap")
            pool = CastPool("independent" if arm == "independent_core" else "shared_graph") if arm in (
                "independent_core", "shared_graph_core") else None
            with patch(native, depth, pool, core_ids):
                z = native.logits(net, ids, pos, seg, torch.bfloat16, arm == "native_remat")
                loss = native.loss_sum(z, y)
                snapshots[f"{i}.{j}.logits"] = clone(z)
                snapshots[f"{i}.{j}.loss"] = clone(loss)
                if pool is not None:
                    pool.verify()
                (loss / den).backward()
                backend.sync()
                if pool is not None:
                    pool.verify()
                    if len(pool.entries) != 70 or pool.calls != 70 * depth:
                        raise RuntimeError("unexpected core cast inventory")
                    diagnostics.append({"core_cast_calls": pool.calls, "payloads": len(pool.entries),
                                        "payload_bytes": sum(v[2].numel() * v[2].element_size()
                                                             for v in pool.entries.values())})
            del pool, z, loss
        for name, p in net.named_parameters():
            snapshots[f"{i}.grad.{name}"] = clone(p.grad)
        absolute += sum(int((seg >= 0).sum()) for _, _, seg, _ in packs)
        rate = learning_rate(cfg, absolute)
        norm = opt.update(rate)
        snapshots[f"{i}.norm"] = torch.tensor(norm, dtype=torch.float64)
        snapshots[f"{i}.rate"] = torch.tensor(rate, dtype=torch.float64)
        snapshots[f"{i}.absolute"] = torch.tensor(absolute)
        snapshots.update({f"{i}.{k}": v for k, v in state(net, opt).items()})
    finite = all(bool(torch.isfinite(v).all()) for v in snapshots.values())
    return snapshots, {"finite": finite, "cast_inventory": diagnostics}


def isolation(native, base, packs, depth):
    ids, pos, seg, _ = packs[0]
    changed = ids.clone()
    changed[:, :4] = (changed[:, :4] % 63) + 1
    with torch.no_grad(), patch(native, depth, None, set()):
        a = native.logits(base, ids, pos, seg, torch.bfloat16, False)
        b = native.logits(base, changed, pos, seg, torch.bfloat16, False)
    return compare({"second_doc": a[:, 4:]}, {"second_doc": b[:, 4:]})["bitwise"]


def campaign(native, cfg, backend, roots=ROOTS, depths=DEPTHS, deadline=math.inf):
    rows = []
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in roots:
        for depth in depths:
            torch.manual_seed(seed)
            base = native.Aleph(16, 64, heads=4, kv=1, core_ff=70).to(backend.device)
            groups = make_packs(seed + 100, backend.device)
            ref, ref_metrics = run(native, cfg, backend, base, groups, depth, "native", deadline=deadline)
            row = {"seed": seed, "core_passes": depth, "executed_blocks": 4 + 10 * depth,
                   "document_isolation": isolation(native, base, groups[0], depth),
                   "arms": {"native": {**ref_metrics, **compare(ref, ref)}}}
            for arm in ARMS[1:]:
                result, metrics = run(native, cfg, backend, base, groups, depth, arm, deadline=deadline)
                row["arms"][arm] = {**metrics, **compare(ref, result)}
            resumed, metrics = run(native, cfg, backend, base, groups, depth, "independent_core",
                                   restart=True, deadline=deadline)
            row["arms"]["independent_restart"] = {**metrics, **compare(ref, resumed)}
            rows.append(row)
    safe = all(r["document_isolation"] and all(r["arms"][a]["finite"] and r["arms"][a]["bitwise"]
               for a in ("native", "native_remat", "independent_core", "independent_restart")) for r in rows)
    return {"native_pin": PIN, "torch": str(torch.__version__), "device": str(backend.device), "rows": rows,
            "finite_byte_gate": safe, "full_size_admitted": False, "production_checkpoint_verified": False,
            "training_authorized": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-source", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--wall-seconds", type=int, default=120)
    p.add_argument("--cuda-cap-mib", type=int)
    p.add_argument("--allow-existing-cuda", action="store_true")
    args = p.parse_args()
    if not 1 <= args.wall_seconds <= 600:
        p.error("wall cap must be 1..600 seconds")
    native = native_module(args.native_source)
    if args.device == "cuda":
        if not args.allow_existing_cuda or not args.cuda_cap_mib or not 128 <= args.cuda_cap_mib <= 1024:
            p.error("tiny CUDA fixture requires explicit approval and a 128..1024 MiB allocator cap")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            p.error("one existing addressable CUDA device required")
        free, total = torch.cuda.mem_get_info(0)
        if free < (args.cuda_cap_mib + 2048) * 2**20:
            p.error("insufficient free GPU memory and headroom")
        torch.cuda.set_per_process_memory_fraction(args.cuda_cap_mib * 2**20 / total, 0)
    backend = native.Backend(args.device)
    cfg = native.read(native.RECIPE)
    result = campaign(native, cfg, backend, deadline=time.monotonic() + args.wall_seconds)
    result["scope"] = "pinned_checkout_tiny"
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["finite_byte_gate"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
