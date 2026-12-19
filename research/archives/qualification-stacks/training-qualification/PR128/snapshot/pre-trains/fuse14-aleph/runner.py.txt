"""Offline FUSE-14 trainable-cast qualification and Aleph replay planner."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

PIN = "b078ab75274a2f95449b1daf99b80529049663e7"
ARMS = ("native_remat", "native", "independent", "shared_graph")


class CastAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, payload):
        ctx.dtype = master.dtype
        return payload

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return grad.to(ctx.dtype), None


class CastPool:
    """One non-rematerialized microbatch, one device, immutable FP32 masters."""

    def __init__(self, arm):
        if arm not in ("independent", "shared_graph"):
            raise ValueError("unknown candidate")
        self.arm = arm
        self.entries = {}
        self.calls = 0

    def dense(self, x, w, dtype):
        if (not isinstance(w, nn.Parameter) or not w.is_leaf or not w.requires_grad
                or w.dtype != torch.float32 or not w.is_contiguous() or dtype != torch.bfloat16
                or w.device != x.device or w.device.type not in ("cpu", "cuda")
                or torch.is_autocast_enabled(w.device.type) or not torch.is_grad_enabled()):
            raise ValueError("outside trainable cast qualification contract")
        stream = torch.cuda.current_stream(w.device).cuda_stream if w.is_cuda else None
        key = (w._version, w.data_ptr(), w.device, dtype, stream, tuple(w.shape), tuple(w.stride()))
        old = self.entries.get(id(w))
        if old is None:
            payload = w.detach().to(dtype) if self.arm == "independent" else w.to(dtype)
            self.entries[id(w)] = (w, key, payload)
        else:
            if old[0] is not w or old[1] != key:
                raise RuntimeError("master changed during cast scope")
            payload = old[2]
        self.calls += 1
        value = CastAdjoint.apply(w, payload) if self.arm == "independent" else payload
        return F.linear(x.to(dtype), value)

    def verify(self):
        for w, key, _ in self.entries.values():
            if (w._version, w.data_ptr()) != key[:2] or not w.requires_grad:
                raise RuntimeError("master changed before scope close")


def dense(x, w, dtype):
    return F.linear(x.to(dtype), w.to(dtype))


class Proxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(41, 16)
        self.a = nn.Linear(16, 32, bias=False)
        self.b = nn.Linear(32, 16, bias=False)

    def logits(self, ids, depth, fn, remat):
        h = self.embed(ids).float()

        def visit(state):
            return state + fn(F.silu(fn(state, self.a.weight, torch.bfloat16)),
                              self.b.weight, torch.bfloat16).float() / 4

        for _ in range(depth):
            h = checkpoint(visit, h, use_reentrant=False) if remat else visit(h)
        return fn(h, self.embed.weight, torch.bfloat16).float()


@contextmanager
def replace_dense(module, fn):
    old = module.dense
    module.dense = fn
    try:
        yield
    finally:
        module.dense = old


def native_module(source):
    source = source.resolve()
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
    if head != PIN or dirty:
        raise ValueError("native adapter requires clean checkout at pinned commit")
    sys.path.insert(0, str(source / "training/aleph_next/candidate01"))
    sys.path.insert(1, str(source / "training/aleph_rlt_placement"))
    import colab10m_xla  # noqa: PLC0415

    if Path(colab10m_xla.__file__).resolve().parent != source / "training/aleph_next/candidate01":
        raise RuntimeError("unexpected native module origin")
    return colab10m_xla


def byte_equal(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
                            b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)))


def run_arm(base, packs, depth, arm, device, native):
    model = copy.deepcopy(base)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025, betas=(0.9, 0.95), foreach=False)
    snapshots = {}
    calls = 0
    storage_sets = []
    timings = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        denom = sum(int((p[3] != -100).sum()) for p in packs)
        for micro, (ids, pos, seg, labels) in enumerate(packs):
            pool = CastPool(arm) if arm in ("independent", "shared_graph") else None
            fn = pool.dense if pool else dense
            remat = arm == "native_remat"
            # Native module has a fixed direct-A (2,1) schedule. No patch to schedule.
            scope = replace_dense(native, fn) if native is not None and pool else nullcontext()
            saved = set()

            def pack(t):
                if t.dtype == torch.bfloat16 and t.ndim == 2 and t.numel():
                    saved.add(t.untyped_storage().data_ptr())
                return t

            start = time.monotonic()
            with scope:
                # Only instrument no-remat diagnostics; nested checkpoint hooks have different semantics.
                hooks = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t) if not remat else nullcontext()
                with hooks:
                    z = (native.logits(model, ids, pos, seg, torch.bfloat16, remat) if native is not None
                         else model.logits(ids, depth, fn, remat))
                    numerator = (native.loss_sum(z, labels) if native is not None else
                                 F.cross_entropy(z.reshape(-1, z.shape[-1]), labels.reshape(-1), reduction="sum"))
                    snapshots[f"{step}.{micro}.logits"] = z.detach().cpu()
                    snapshots[f"{step}.{micro}.loss"] = numerator.detach().cpu()
                    (numerator / denom).backward()
                if pool:
                    pool.verify()
                    calls += pool.calls
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append(time.monotonic() - start)
            storage_sets.append(len(saved) if not remat else None)
        for name, p in model.named_parameters():
            if p.grad is None:
                raise RuntimeError(f"missing gradient: {name}")
            snapshots[f"{step}.grad.{name}"] = p.grad.detach().cpu().clone()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=False)
        snapshots[f"{step}.norm"] = norm.detach().cpu()
        for name, p in model.named_parameters():
            snapshots[f"{step}.clipped.{name}"] = p.grad.detach().cpu().clone()
        opt.step()
        for name, p in model.named_parameters():
            snapshots[f"{step}.weight.{name}"] = p.detach().cpu().clone()
            for k, v in opt.state[p].items():
                snapshots[f"{step}.opt.{name}.{k}"] = v.detach().cpu().clone()
    finite = all(bool(torch.isfinite(v).all()) for v in snapshots.values())
    return snapshots, {"finite": finite, "cast_calls": calls, "saved_2d_bf16_storages": storage_sets,
                       "diagnostic_seconds": sum(timings), "timing_instrumented": True,
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("tensor keys changed")
    mismatches = [k for k in a if not byte_equal(a[k], b[k])]
    return {"compared": len(a), "mismatch_count": len(mismatches), "first_mismatches": mismatches[:8],
            "bitwise": not mismatches}


def qualify(source=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    native = native_module(source) if source else None
    rows = []
    for root in (14011, 14012, 14013):
        for depth in ((2,) if native else (2, 4, 8)):
            torch.manual_seed(root)
            base = native.Aleph(16, 64, heads=4, kv=1, core_ff=70) if native else Proxy()
            vocab = 64 if native else 41
            packs = []
            for count in (5, 3, 0):
                ids = torch.randint(1, vocab, (1, 8))
                pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
                seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
                y = torch.full_like(ids, -100)
                valid = [0, 1, 2, 4, 5][:count]
                y[:, valid] = ids[:, [v + 1 for v in valid]]
                packs.append((ids, pos, seg, y))
            results = {a: run_arm(base, packs, depth, a, device, native) for a in ARMS}
            ref, _ = results["native"]
            row = {"root": root, "core_passes" if native else "proxy_visits": depth, "arms": {}}
            for arm, (tensors, metrics) in results.items():
                row["arms"][arm] = {**metrics, **compare(ref, tensors)}
            rows.append(row)
    safe = all(row["arms"]["independent"]["finite"] and row["arms"]["independent"]["bitwise"]
               and row["arms"]["native"]["finite"] for row in rows)
    return {"scope": "native_tiny_cpu" if native else "synthetic_proxy_cpu", "torch": str(torch.__version__),
            "rows": rows, "independent_exact": safe, "production_admitted": False,
            "cuda": "not_run", "full_checkpoint": "not_run"}


def plan(positions):
    if positions < 1 or positions > 100_000_000:
        raise ValueError("qualification/replay budget must be 1..100M positions")
    work = 24 * positions
    rows = []
    for depth in (2, 4, 8):
        blocks = 4 + 10 * depth
        rows.append({"core_passes": depth, "answer_passes": 1, "blocks": blocks,
                     "equal_data_positions": positions, "block_work_matched_positions": work // blocks})
    return {"baseline_block_work": work, "arms": rows, "adaptive_depth": "design_only",
            "training_authorized": False, "note": "caps only; actual pack/group boundary and FLOPs require native receipts"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--positions", type=int, default=1_000_000)
    q = sub.add_parser("qualify")
    q.add_argument("--native-source", type=Path)
    args = parser.parse_args()
    result = plan(args.positions) if args.command == "plan" else qualify(args.native_source)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "qualify" and not result["independent_exact"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
