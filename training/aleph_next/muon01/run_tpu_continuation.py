"""Bounded real-data TorchTPU smoke using the native Direct-A stream and v2 checkpoint.

Run in a fresh Colab process under an independently armed disconnect watchdog.
No downloads, allocation, or canonical pointer changes are performed by this script.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from continuation_checkpoint import (
    load_v2_checkpoint,
    migrate_v1_to_hybrid_optimizer,
    save_v2_checkpoint,
    sha256_file,
)
from muon_variants import VARIANTS, direction_kernel, direction_payload, validate_variant
from optimizer_placement import ARMS, aleph_shapes, uses_muon, validate_native_placement
from real_data_continuation import (
    FROZEN_TOKENIZER_SHA256,
    ROOT,
    _ensure_native_paths,
    evaluate_native_dev_index,
    load_verified_replay,
    open_stage_stream,
    run_native_stage_group,
)
from tpu_hybrid import TPUHybridOptimizer

GIB = 2**30
HBM_LIMIT = 16_909_336_064


def budget_ok(*, rate, elapsed, wall, prior_cu, cap):
    return (
        all(math.isfinite(x) for x in (rate, elapsed, wall, prior_cu, cap))
        and 0 < rate < 60 and elapsed >= 0 and 0 <= prior_cu < cap <= 5
        and 0 < wall <= 3600
        and prior_cu + rate * (elapsed + wall + 120) / 3600 <= cap
    )


def host_available():
    with Path("/proc/meminfo").open() as fp:
        for line in fp:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("host memory telemetry unavailable")


def assert_external(path, protected):
    p = path.resolve()
    if p.is_relative_to(ROOT) or ROOT.is_relative_to(p):
        raise ValueError("outputs must stay outside checkout")
    for other in protected:
        q = other.resolve()
        if p == q or p.is_relative_to(q) or q.is_relative_to(p):
            raise ValueError(f"output overlaps protected input: {q}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    p.add_argument("--rate-cu-hour", required=True, type=float)
    p.add_argument("--session-elapsed-seconds", required=True, type=float)
    p.add_argument("--prior-cu", type=float, default=0.0)
    p.add_argument("--cu-cap", type=float, default=2.0)
    p.add_argument("--wall-seconds", type=int, default=720)
    p.add_argument("--parent-v1", type=Path, required=True)
    p.add_argument("--expected-parent-sha256", required=True)
    p.add_argument("--expected-recipe-sha256", required=True)
    p.add_argument("--stage-base", type=Path, required=True)
    p.add_argument("--stage-index", type=Path, required=True)
    p.add_argument("--expected-index-sha256", required=True)
    p.add_argument("--stage-replay", type=Path, required=True)
    p.add_argument("--expected-replay-sha256", required=True)
    p.add_argument("--allow-stage-transition", action="store_true")
    p.add_argument("--resume-v2-dir", type=Path)
    p.add_argument("--expected-v2-sha256")
    p.add_argument("--arm", choices=ARMS, default="muon")
    p.add_argument("--muon-variant", choices=VARIANTS, default="vanilla")
    p.add_argument("--migration-policy", choices=("zero", "adamw_first_moment"), default="zero")
    p.add_argument("--muon-lr-multiplier", type=float, default=1.0)
    p.add_argument("--groups", type=int, choices=range(1, 41), default=1)
    p.add_argument("--checkpoint-every", type=int, choices=range(1, 41), default=1)
    p.add_argument("--dev-base", type=Path)
    p.add_argument("--dev-index", type=Path)
    p.add_argument("--expected-dev-index-sha256")
    p.add_argument("--dev-positions-per-lane", type=int, default=16384)
    p.add_argument("--scratch-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if not (args.execute and args.outer_watchdog_confirmed and budget_ok(
        rate=args.rate_cu_hour, elapsed=args.session_elapsed_seconds, wall=args.wall_seconds,
        prior_cu=args.prior_cu, cap=args.cu_cap,
    )):
        p.error("explicit execution, independent disconnect watchdog and CU budget required")
    if bool(args.resume_v2_dir) != bool(args.expected_v2_sha256):
        p.error("resume requires explicit immutable v2 directory and independently pinned manifest SHA")
    if args.resume_v2_dir and args.allow_stage_transition:
        p.error("v2 smoke resume must use the same stage")
    if not math.isfinite(args.muon_lr_multiplier) or not 0 < args.muon_lr_multiplier <= 2:
        p.error("invalid Muon LR multiplier")
    try:
        validate_variant(args.arm, args.migration_policy, args.muon_variant)
    except ValueError as exc:
        p.error(str(exc))
    dev_inputs = (args.dev_base, args.dev_index, args.expected_dev_index_sha256)
    if any(dev_inputs) and not all(dev_inputs):
        p.error("all three dev pins/paths required")
    if not 1 <= args.dev_positions_per_lane <= 262144:
        p.error("dev panel budget outside bounds")
    protected = [args.parent_v1, args.stage_base, args.stage_index, args.stage_replay]
    protected += [x for x in (args.resume_v2_dir, args.dev_base, args.dev_index) if x is not None]
    for path in (args.scratch_root, args.out):
        assert_external(path, protected)
        if path.exists():
            p.error("new external scratch root and receipt required")
    assert_external(args.out, [args.scratch_root])
    start = time.monotonic()
    deadline = start + args.wall_seconds
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def emit(event, **kw):
        row = dict(event=event, wall_s=time.monotonic() - start, host_available_bytes=host_available(), **kw)
        with args.out.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        print(json.dumps(row, allow_nan=False), flush=True)

    _ensure_native_paths()
    from restart import Aleph
    from tpu_backend import TorchTPUBackend, make_tpu_loss_fn, prepare_tpu_working_model

    backend = TorchTPUBackend()

    def guard():
        if time.monotonic() >= deadline:
            raise TimeoutError("local wall cap reached")
        if host_available() < 3 * GIB:
            raise MemoryError("host memory reserve")
        stats = backend.memory()
        keys = ("allocated_bytes.all.current", "reserved_bytes.all.current",
                "allocated_bytes.current", "reserved_bytes.current")
        current = [stats[k] for k in keys if k in stats]
        if not current:
            raise RuntimeError("current HBM telemetry unavailable")
        peak_keys = ("allocated_bytes.all.peak", "reserved_bytes.all.peak",
                     "allocated_bytes.peak", "reserved_bytes.peak")
        peak = [stats[k] for k in peak_keys if k in stats]
        if max(current + peak) > 0.85 * min(HBM_LIMIT, int(backend.identity["memory_limit"])):
            raise MemoryError("HBM exceeded 85% guard")
        return stats

    try:
        if "v5e" not in str(backend.identity["hardware"]).lower():
            raise RuntimeError("only the qualified single-chip v5e runtime is in scope")
        if sha256_file(args.parent_v1 / "manifest.json") != args.expected_parent_sha256:
            raise ValueError("parent manifest pin mismatch")
        recipe_path = ROOT / "training/aleph_next/candidate01/RECIPE.json"
        if sha256_file(recipe_path) != args.expected_recipe_sha256:
            raise ValueError("recipe pin mismatch")
        cfg = json.loads(recipe_path.read_text(encoding="utf-8"))
        if sha256_file(args.stage_index) != args.expected_index_sha256:
            raise ValueError("stage index pin mismatch")
        index = json.loads(args.stage_index.read_text(encoding="utf-8"))
        if (index.get("split", "train") != "train" or index["tokenizer_sha256"] != FROZEN_TOKENIZER_SHA256
                or int(index.get("context", 2048)) != 2048 or int(index.get("vocab_size", 49152)) != 49152):
            raise ValueError("stage identity mismatch")
        replay = load_verified_replay(args.stage_replay, args.expected_replay_sha256, args.expected_index_sha256)
        identity = dict(
            recipe=args.expected_recipe_sha256, tokenizer=FROZEN_TOKENIZER_SHA256,
            index=args.expected_index_sha256, replay=args.expected_replay_sha256,
            prior_manifest=args.expected_parent_sha256, arm=args.arm,
            migration_policy=args.migration_policy, backend="native_torch_tpu_v5e",
            muon_lr_multiplier=args.muon_lr_multiplier,
            muon_variant=args.muon_variant,
            momentum_convention=("ema" if args.muon_variant == "vanilla" else "unnormalized"),
            variants_sha256=sha256_file(Path(__file__).with_name("muon_variants.py")),
            driver_sha256=sha256_file(Path(__file__)),
            optimizer_sha256=sha256_file(Path(__file__).with_name("tpu_hybrid.py")),
        )
        torch.set_num_threads(min(24, os.cpu_count() or 1))
        torch._dynamo.config.suppress_errors = False
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = 32
        else:
            torch._dynamo.config.cache_size_limit = 32
        backend.seed(137)
        with torch.device("meta"):
            meta = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
        placement = validate_native_placement(((n, w.shape) for n, w in meta.named_parameters()), 2048, args.arm)
        del meta
        if host_available() < placement["host_payload_bytes"] + 4 * placement["parameters"] + 5 * GIB:
            raise MemoryError("host masters/moments/gradient/migration scratch preflight")
        if shutil.disk_usage(args.scratch_root.parent).free < 2 * placement["host_payload_bytes"] + 2 * GIB:
            raise OSError("insufficient local scratch for two durable generations")
        emit("preflight", identity=identity, hardware=backend.identity, torch=torch.__version__,
             placement=placement, memory=guard())

        direction = None
        if placement["muon_tensors"]:
            kernel = direction_kernel(args.muon_variant)
            direction = torch.compile(kernel, backend="tpu", fullgraph=True, dynamic=False)
            gen = torch.Generator().manual_seed(20261208)
            for shape in ((32, 96), (96, 32), (32, 32)):
                x = torch.randn(shape, generator=gen)
                payload = direction_payload(x, args.muon_variant)
                ref = kernel(payload).float()
                actual = direction(payload.to(backend.device)).cpu().float()
                zero_payload = direction_payload(torch.zeros_like(x), args.muon_variant)
                zero = direction(zero_payload.to(backend.device)).cpu()
                backend.sync()
                err = float((actual - ref).norm() / ref.norm().clamp_min(1e-12))
                if not math.isfinite(err) or err > 0.05 or zero.count_nonzero().item():
                    raise RuntimeError(f"TPU NS direction parity failed: {shape}, {err}")
                emit("direction_parity", shape=shape, relative_l2=err, memory=guard())
            # Warm the exact physical matrix shapes before allocating the model/accumulators.
            shapes = sorted({shape for name, shape in aleph_shapes(2048) if uses_muon(args.arm, name, shape)})
            for shape in shapes:
                guard()
                t = time.monotonic()
                x = torch.randn(shape, generator=gen, dtype=torch.float32)
                u = direction(direction_payload(x, args.muon_variant).to(backend.device)).cpu()
                backend.sync()
                if not bool(torch.isfinite(u).all()):
                    raise FloatingPointError("nonfinite full-size direction")
                del x, u
                emit("direction_warmup", shape=shape, seconds=time.monotonic() - t, memory=guard())

        net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
        masters = [(n, w.detach()) for n, w in net.named_parameters()]
        prepare_tpu_working_model(net, backend.device)
        opt = TPUHybridOptimizer(
            masters, net.named_parameters(), backend, arm=args.arm, direction=direction, variant=args.muon_variant,
        )
        opt.muon_lr_multiplier = args.muon_lr_multiplier
        if opt.placement != placement:
            raise RuntimeError("optimizer placement mismatch")
        fwd = make_tpu_loss_fn(net, compile_tpu=True, remat=True)
        guard()
        if args.resume_v2_dir:
            restored = load_v2_checkpoint(
                args.resume_v2_dir, opt, expected_manifest_sha256=args.expected_v2_sha256,
                expected_identity=identity, expected_parent_sha256=args.expected_parent_sha256,
                restore_rng_fn=backend.set_rng,
            )
            state = restored["state"]
            cursor, records = state["cursor"], list(state["records"])
            lineage = restored["manifest"]["parent_checkpoint"]
            policy = restored["manifest"]["migration_policy"]
        else:
            mig = migrate_v1_to_hybrid_optimizer(
                args.parent_v1, opt, migration_policy=args.migration_policy,
                expected_manifest_sha256=args.expected_parent_sha256,
                expected_identity={"recipe": args.expected_recipe_sha256, "tokenizer": FROZEN_TOKENIZER_SHA256},
                restore_rng_fn=backend.set_rng,
            )
            cursor, records = mig["cursor"], list(mig["records"])
            lineage, policy = mig["parent_checkpoint"], mig["migration_policy"]
        guard()
        emit("restored_parent", lineage=lineage, clocks=opt.clocks(), memory=guard())

        def evaluate(label):
            if all(dev_inputs):
                dev = evaluate_native_dev_index(
                    fwd=fwd, dev_base=args.dev_base, dev_index_path=args.dev_index,
                    expected_dev_index_sha256=args.expected_dev_index_sha256,
                    device=backend.device, positions_per_lane=args.dev_positions_per_lane, guard=guard,
                )
                emit(label, **dev, memory=guard())

        with ExitStack() as stack:
            stream, mode = open_stage_stream(
                stage_base=args.stage_base, index_path=args.stage_index,
                expected_index_sha256=args.expected_index_sha256, stack=stack,
                parent_cursor=cursor, parent_absolute_positions=opt.absolute_positions,
                allow_stage_transition=args.allow_stage_transition,
            )
            remaining = len(replay["steps"]) - stream.groups_completed
            if remaining < args.groups:
                raise ValueError(f"requested {args.groups} groups but only {remaining} remain")
            emit("stage_open", mode=mode, remaining_groups=remaining, cursor_sha256=stream.cursor()["sha256"])
            evaluate("dev_before")
            for idx in range(args.groups):
                guard()
                result = run_native_stage_group(
                    opt=opt, fwd=fwd, stream=stream, expected_step_meta=replay["steps"][stream.groups_completed],
                    cfg=cfg, device=backend.device, guard=guard,
                )
                if not math.isfinite(result["loss"]):
                    raise FloatingPointError("nonfinite group loss")
                records.append(result)
                emit("group", **result, cursor_sha256=stream.cursor()["sha256"], memory=guard())
                if (idx + 1) % args.checkpoint_every == 0 or idx + 1 == args.groups:
                    guard()
                    t = time.monotonic()
                    directory, digest = save_v2_checkpoint(
                        args.scratch_root, opt, identity=identity, parent_lineage=lineage,
                        migration_policy=policy, stage_cursor=stream.cursor(), records=records,
                        rng_state=backend.get_rng(),
                    )
                    emit("saved_v2", directory=directory.name, manifest_sha256=digest,
                         seconds=time.monotonic() - t, clocks=opt.clocks(), memory=guard())
            evaluate("dev_after")
        emit("complete", clocks=opt.clocks(), production_checkpoint_promoted=False)
    except Exception as exc:
        emit("hold", error_type=type(exc).__name__, error=str(exc)[:1000])
        raise


if __name__ == "__main__":
    main()
