"""Operator-only, parity-first native FG-SELFSPEC-01 development runner.

No checkpoint or prompt download, no sealed panel, no deployment. One
predeclared rank/architecture per invocation; calibration picks width.
Run under an external process timeout and the existing GPU allocator cap.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from . import CHECKPOINT_400M_SHA256, TOKENIZER_SHA256
from .engine import (
    NativeGPUFloodgatesEngine,
    StaticKVCache,
    decode_autoregressive,
    decode_floodgates,
    load_native_checkpoint,
    weights_digest,
)
from .panels import DOMAINS
from .policies import X6GPUController, calibrate_x6, fit_context_table
from .runner import collect_teacher_trajectories
from .selfspec import RANKS, make_fallback_proposer, train_first_pass
from .telemetry import SessionBudget, atomic_json, digest_json, paired_root_bootstrap, sha256_file

GEN_LEN = 64
WIDTHS = (2, 4, 8, 16)
COST_WIDTHS = (0, 2, 4, 8, 16, 31)


def validate_panel(panel: dict, vocab: int) -> dict[str, list[dict]]:
    if panel.get("tokenizer_sha256") != TOKENIZER_SHA256:
        raise ValueError("panel tokenizer digest mismatch")
    rows = panel["rows"]
    if not isinstance(rows, list) or not 56 <= len(rows) <= 96:
        raise ValueError("expected 56..96 independent development roots")
    groups: dict[str, list[dict]] = {"fit": [], "cal": [], "dev": []}
    roots, prompts = set(), set()
    for row in rows:
        root, split, ids = row["root"], row["split"], row["ids"]
        if not isinstance(root, str) or not root or root in roots or split not in groups:
            raise ValueError("invalid, duplicated or sealed root")
        if row["domain"] not in DOMAINS:
            raise ValueError("invalid domain")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 256:
            raise ValueError("prompt length must be 1..256 tokens")
        if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < vocab for x in ids):
            raise ValueError("invalid prompt token ID")
        key = tuple(ids)
        if key in prompts:
            raise ValueError("duplicate tokenized prompt")
        roots.add(root)
        prompts.add(key)
        groups[split].append(row)
    if any(len(groups[s]) < n for s, n in (("fit", 16), ("cal", 16), ("dev", 24))):
        raise ValueError("need >=16 fit, >=16 calibration, >=24 fresh dev roots")
    if {row["domain"] for row in groups["dev"]} != set(DOMAINS):
        raise ValueError("dev must cover all five domains")
    return groups


@torch.inference_mode()
def audit_graph_rows(engine, cal_trajs, budget, save):
    """Forced-path engineering audit, including rollback and warm GPU tariffs.

    Reference IDs are used only here, never in the live proposal callbacks.
    Report numerical KV drift even if greedy IDs agree; zero sampled
    mismatches does not certify all prompts or kernels.
    """
    model = engine.model
    serial, grouped = (
        StaticKVCache(24, 1, model.kv_heads, engine.max_seq, model.head_dim, engine.device, engine.dtype)
        for _ in range(2)
    )
    rows = []
    costs = {w: [] for w in COST_WIDTHS}
    for tr in cal_trajs:
        p = torch.tensor([tr["prompt_ids"]], device=engine.device)
        gold = torch.tensor([tr["gen_ids"]], device=engine.device)
        for w in COST_WIDTHS:
            budget.check("graph_audit")
            serial.reset()
            grouped.reset()
            engine.prefill_static(p, serial, return_logits=False)
            engine.prefill_static(p, grouped, return_logits=False)
            prefix_len = serial.length
            block = gold[:, :w + 1].clone()
            # Deliberately wrong suffix after one valid input, then roll back.
            if w:
                block[:, 1] = (block[:, 1] + 1) % model.vocab
            engine.step_graph(block, grouped, row_stats=True)  # warm capture
            grouped.rollback(prefix_len)
            torch.cuda.synchronize(engine.device)
            t0 = time.perf_counter()
            gp, gm, ge = engine.step_graph(block, grouped, row_stats=True)
            torch.cuda.synchronize(engine.device)
            ms = (time.perf_counter() - t0) * 1000
            gp, gm, ge = gp.clone(), gm.clone(), ge.clone()
            sp = torch.cat([
                engine.step_graph(block[:, j:j + 1], serial)[0].clone()
                for j in range(w + 1)
            ], dim=1)
            kerr = float((grouped.k[..., :grouped.length, :].float()
                          - serial.k[..., :serial.length, :].float()).abs().max().item())
            verr = float((grouped.v[..., :grouped.length, :].float()
                          - serial.v[..., :serial.length, :].float()).abs().max().item())
            serial.rollback(prefix_len + 1)
            grouped.rollback(prefix_len + 1)
            sr = engine.step_graph(gold[:, 1:2], serial)[0].clone()
            gr = engine.step_graph(gold[:, 1:2], grouped, row_stats=True)[0].clone()
            exact = bool(torch.equal(gp, sp) and torch.equal(sr, gr))
            shape_ok = gp.shape == gm.shape == ge.shape == (1, w + 1)
            finite = bool(torch.isfinite(gm).all() and torch.isfinite(ge).all())
            row = {
                "root": digest_json(tr["root"]), "guesses": w, "ms": ms,
                "forced_ids_exact": bool(torch.equal(gp, sp)), "rollback_ids_exact": bool(torch.equal(sr, gr)),
                "row_stats_shape_ok": shape_ok, "finite_stats": finite,
                "kv_max_abs": [kerr, verr],
            }
            rows.append(row)
            costs[w].append(ms)
            save(rows)
            if not (exact and shape_ok and finite):
                return False, {}, rows
    return True, {w: statistics.median(vals) for w, vals in costs.items()}, rows


def run(args) -> int:
    budget = SessionBudget(max_seconds=args.wall_seconds, reserve_seconds=30)
    receipt = {
        "schema": "aleph.fg_selfspec.pilot.v1",
        "status": "started", "promoted": False, "rank": args.rank, "mode": args.mode,
        "updates": args.updates, "gen_len": GEN_LEN, "repeats": args.repeats,
        "panel_sha256": sha256_file(args.panel), "checkpoint_sha256_expected": args.checkpoint_sha256,
        "gpu_cap_gib": args.max_cuda_gib, "wall_cap_s": args.wall_seconds, "rows": [],
    }

    def flush(status):
        receipt["status"] = status
        receipt["elapsed_s"] = budget.elapsed
        atomic_json(args.out, receipt)

    flush("started")
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("authorized local CUDA device required")
        device = torch.device(args.device)
        if device.type != "cuda" or device.index is None:
            raise ValueError("explicit CUDA device required")
        if sha256_file(args.tokenizer) != TOKENIZER_SHA256:
            raise ValueError("tokenizer digest mismatch")
        model, meta = load_native_checkpoint(
            args.checkpoint, args.checkpoint_sha256, device=args.device, max_cuda_gib=args.max_cuda_gib,
        )
        receipt["model"] = meta
        receipt["runtime"] = {
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device), "free_total_bytes": list(torch.cuda.mem_get_info(device)),
        }
        panel = json.loads(args.panel.read_text(encoding="utf-8"))
        groups = validate_panel(panel, model.vocab)
        receipt["root_counts"] = {s: len(rs) for s, rs in groups.items()}
        engine = NativeGPUFloodgatesEngine(model, device=device, dtype=torch.bfloat16, max_seq=384)

        def collect(split):
            result = []
            for row in groups[split]:
                budget.check(f"teacher:{split}")
                result.extend(collect_teacher_trajectories(engine, [row], GEN_LEN))
            return result

        cal = collect("cal")

        def save_audit(rows):
            receipt["audit"] = rows
            flush("graph_audit")

        audit_ok, tariffs, _ = audit_graph_rows(engine, cal, budget, save_audit)
        receipt["audit_ok"] = audit_ok
        if not audit_ok:
            flush("blocked_graph_parity")
            return 2
        receipt["verify_costs_ms"] = {str(w): v for w, v in tariffs.items()}
        # Drop audit capture pools before timing warmup; actual decoder captures afresh.
        engine._graphs.clear()
        torch.cuda.empty_cache()
        fit = collect("fit")
        def records(trs):
            return [(tr["root"], tr["prompt_ids"], tr["gen_ids"]) for tr in trs]

        table = fit_context_table(records(fit))
        calibration = calibrate_x6(records(cal), table)
        adapter, fit_rec = train_first_pass(
            engine, fit, rank=args.rank, parallel=args.mode == "parallel",
            updates=args.updates, horizon=max(WIDTHS), budget=budget,
        )
        receipt["fit"] = fit_rec
        refs = {tr["root"]: tr["gen_ids"] for tr in cal}
        del fit, cal
        torch.cuda.empty_cache()
        flush("fit_complete")

        def measure(split, row, name, width, rep, ref, warm):
            budget.check(f"{split}:{name}")
            p = torch.tensor([row["ids"]], device=device)
            counts = Counter()
            if name == "cuda_ar":
                out, stats = decode_autoregressive(engine, p, GEN_LEN, use_graph=True)
            else:
                ctrl = X6GPUController(table, calibration, tariffs, online=True)
                prop = ctrl.make_proposer(device)
                if name == "selfspec":
                    prop = make_fallback_proposer(prop, engine, adapter, width=width, counts=counts)
                out, stats = decode_floodgates(
                    engine, p, GEN_LEN, mode="C4", proposer_fn=prop, graph_row_stats=True,
                )
            ids = out[0].tolist()
            if ref is None:
                ref = ids
            result = {
                "root": digest_json(row["root"]), "domain": row["domain"], "split": split,
                "arm": name, "width": width, "repeat": rep, "warmup": warm,
                "parity": ids == ref, "output_sha256": digest_json(ids),
                "reference_sha256": digest_json(ref), "stats": stats, "fallback_calls": dict(counts),
            }
            receipt["rows"].append(result)
            flush("measuring")
            return ref, result

        # Calibration only: evaluate the declared grid, all outcomes retained.
        cal_arms = [("x6", 0), *(("selfspec", w) for w in WIDTHS)]
        for i, row in enumerate(groups["cal"]):
            order = cal_arms[i % len(cal_arms):] + cal_arms[:i % len(cal_arms)]
            for name, width in order:
                for warm in (True, False):
                    measure("cal", row, name, width, 0, refs[row["root"]], warm)

        def subset(split, name, width, *, include_warmups=False):
            return [r for r in receipt["rows"]
                    if r["split"] == split and r["arm"] == name and r["width"] == width
                    and (include_warmups or not r["warmup"])]

        def parity(split, name, width):
            rows = subset(split, name, width, include_warmups=True)
            return bool(rows) and all(r["parity"] for r in rows)

        def rate(rows):
            return sum(r["stats"]["committed_tokens"] for r in rows) / sum(
                r["stats"]["wall_seconds"] for r in rows
            )

        base = subset("cal", "x6", 0)
        if not parity("cal", "x6", 0):
            flush("blocked_incumbent_parity")
            return 2
        good = {w: rate(subset("cal", "selfspec", w)) for w in WIDTHS
                if parity("cal", "selfspec", w)}
        receipt["calibration_tps"] = {"x6": rate(base), **{str(w): v for w, v in good.items()}}
        if not good or max(good.values()) <= rate(base):
            receipt["verifier_weights_unchanged"] = weights_digest(model) == meta["weights_digest"]
            flush("no_go_calibration")
            return 0
        chosen = max(good, key=lambda w: (good[w], -w))
        receipt["selected_width"] = chosen
        flush("calibration_frozen")

        dev_arms = [("cuda_ar", 0), ("x6", 0), ("selfspec", chosen)]
        for i, row in enumerate(groups["dev"]):
            ref, _ = measure("dev", row, "cuda_ar", 0, -1, None, True)
            for name, width in dev_arms[1:]:
                measure("dev", row, name, width, -1, ref, True)
            for rep in range(args.repeats):
                offset = (i + rep) % len(dev_arms)
                for name, width in dev_arms[offset:] + dev_arms[:offset]:
                    measure("dev", row, name, width, rep, ref, False)

        def by_root(rows):
            result = {}
            for row in rows:
                slot = result.setdefault(row["root"], {"tokens": 0, "seconds": 0.0})
                slot["tokens"] += row["stats"]["committed_tokens"]
                slot["seconds"] += row["stats"]["wall_seconds"]
            return result

        result = {}
        for name, width in dev_arms:
            rows = subset("dev", name, width)
            result[name] = {
                "tps": rate(rows), "parity": parity("dev", name, width),
                "speedup_vs_x6": paired_root_bootstrap(by_root(rows), by_root(subset("dev", "x6", 0))),
            }
        receipt["dev"] = result
        receipt["verifier_weights_unchanged"] = weights_digest(model) == meta["weights_digest"]
        receipt["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        receipt["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        receipt["advance_to_ldt_comparison"] = (
            all(v["parity"] for v in result.values())
            and receipt["verifier_weights_unchanged"]
            and result["selfspec"]["speedup_vs_x6"]["lo95"] >= 1.10
            and receipt["peak_cuda_allocated_bytes"] <= args.max_cuda_gib * 1024 ** 3
        )
        if not all(v["parity"] for v in result.values()) or not receipt["verifier_weights_unchanged"]:
            flush("blocked_dev_parity_or_weights")
            return 2
        flush("development_complete")
        return 0
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        flush("failed_or_budget_limited")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", default=CHECKPOINT_400M_SHA256)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rank", type=int, choices=RANKS, default=64)
    parser.add_argument("--mode", choices=("serial", "parallel"), default="parallel")
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-cuda-gib", type=float, default=10.0)
    parser.add_argument("--wall-seconds", type=float, default=2700)
    args = parser.parse_args()
    if not (1 <= args.updates <= 256 and 2 <= args.repeats <= 3
            and 1 <= args.max_cuda_gib <= 10 and 60 <= args.wall_seconds <= 2700):
        parser.error("invalid operator resource cap")
    if args.out.exists() or args.out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("receipt must be a new path outside the repository")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
