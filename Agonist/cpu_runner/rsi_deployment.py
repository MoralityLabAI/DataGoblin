"""RSI-RUNTIME-02: matched resident versus reconstructed-model episodes.

Cold denotes reconstruction of the native packed model in the same process.
Python imports, library loading and OS page caches are shared by both arms.
The model factory and oracle are owned by the evaluator, never the proposer.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict
from statistics import median


def episode(make_model, make_evaluator, baseline, profiles, oracle, *, resident):
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    result = {"mode": "resident" if resident else "cold_model", "loads": 0,
              "closes": 0, "model_load_s": 0.0, "model_close_s": 0.0, "trials": [],
              "failure_stage": None, "failure_type": None}
    model = None
    evaluator = None
    stage = "load"

    def load():
        nonlocal model, evaluator, stage
        stage = "load"
        start = time.perf_counter()
        model = make_model()
        result["model_load_s"] += time.perf_counter() - start
        result["loads"] += 1
        stage = "bind"
        evaluator = make_evaluator(model)

    def close():
        nonlocal model, evaluator, stage
        if model is not None:
            stage = "close"
            start = time.perf_counter()
            handle, model = model, None
            evaluator = None
            handle.close()
            result["model_close_s"] += time.perf_counter() - start
            result["closes"] += 1

    try:
        for profile in profiles:
            if model is None:
                load()
            row = {"profile": asdict(profile), "trial": None, "restored": False}
            result["trials"].append(row)
            stage = "trial"
            start = time.perf_counter()
            try:
                row["trial"] = evaluator.trial(profile, oracle)
            finally:
                row["trial_wall_s"] = time.perf_counter() - start
            stage = "restore"
            start = time.perf_counter()
            with evaluator.pool(baseline) as (pool, setup):
                row["restored"], row["restore_max_abs_error"] = evaluator.check(pool, baseline, oracle)
                row["restore_pool_setup_s"] = setup
            row["restore_wall_s"] = time.perf_counter() - start
            if not row["restored"]:
                raise RuntimeError("restored baseline differs")
            if not row["trial"]["parity"]:
                stage = "parity"
                raise RuntimeError("candidate differs")
            if not resident:
                close()
    except Exception as exc:
        result["failure_stage"], result["failure_type"] = stage, type(exc).__name__
    finally:
        try:
            close()
        except Exception as exc:
            result["close_failure_type"] = type(exc).__name__
            if result["failure_stage"] is None:
                result["failure_stage"], result["failure_type"] = "close", type(exc).__name__

    result["wall_s"] = time.perf_counter() - wall_start
    result["cpu_s"] = time.process_time() - cpu_start
    result["complete"] = (
        result["failure_stage"] is None
        and len(result["trials"]) == len(profiles)
        and result["loads"] == result["closes"] == (1 if resident else len(profiles))
        and all(x["trial"]["parity"] and x["restored"] for x in result["trials"])
    )
    rows = [x for x in result["trials"] if x["trial"] is not None]
    result["pool_setup_s"] = sum(x["trial"].get("setup_s", 0) for x in rows)
    result["verification_s"] = sum(x["trial"].get("verification_s", 0) for x in rows)
    result["prefill_s"] = sum(x["trial"].get("prefill_s", 0) for x in rows)
    result["decode_s"] = sum(x["trial"].get("decode_s", 0) for x in rows)
    result["decode_tokens"] = sum(x["trial"].get("decode_tokens", 0) for x in rows)
    result["restoration_s"] = sum(x.get("restore_wall_s", 0) for x in rows)
    result["deployment_s"] = result["model_load_s"] + result["model_close_s"] + result["pool_setup_s"]
    return result


def compare_pair(arms):
    if len(arms) != 2 or {a["mode"] for a in arms} != {"resident", "cold_model"}:
        return None
    if not all(a["complete"] for a in arms):
        return None
    by_mode = {a["mode"]: a for a in arms}
    cold, hot = by_mode["cold_model"], by_mode["resident"]
    if [r["profile"] for r in cold["trials"]] != [r["profile"] for r in hot["trials"]]:
        return None
    if cold["decode_tokens"] != hot["decode_tokens"] or hot["decode_tokens"] <= 0:
        return None
    ratios = {}
    for field in ("wall_s", "cpu_s", "deployment_s", "decode_s"):
        a, b = cold[field], hot[field]
        ratios[field] = a / b if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0 else None
    return ratios


def run_deployment(make_model, make_evaluator, baseline, profiles, *, repeats, budget_s):
    """Match work per completed pair; alternate order; keep failed and censored rounds."""
    if not profiles or repeats < 3 or not math.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("invalid deployment study")
    start, cpu_start = time.perf_counter(), time.process_time()
    ref = make_model()
    try:
        reference = make_evaluator(ref)
        oracle = reference.oracle(baseline)
        del reference
    finally:
        ref.close()
    oracle_s = time.perf_counter() - start
    pairs = []
    for i in range(repeats):
        if time.perf_counter() - start >= budget_s:
            break
        shift = i % len(profiles)
        ordered = [*profiles[shift:], *profiles[:shift]]
        modes = (True, False) if i % 2 == 0 else (False, True)
        arms = []
        for resident in modes:
            arm = episode(make_model, make_evaluator, baseline, ordered, oracle, resident=resident)
            arms.append(arm)
            if not arm["complete"]:
                break
        ratios = compare_pair(arms)
        pairs.append({"round": i, "arms": arms, "cold_over_resident": ratios})
        if ratios is None:
            break
    complete = [p["cold_over_resident"] for p in pairs if p["cold_over_resident"] is not None]
    medians = {}
    for field in ("wall_s", "cpu_s", "deployment_s", "decode_s"):
        xs = [r[field] for r in complete if r[field] is not None]
        medians[field] = median(xs) if xs else None
    return {"comparison": "same_process_model_reconstruction_vs_resident",
            "oracle_setup_s": oracle_s, "requested_pairs": repeats, "completed_pairs": len(complete),
            "fully_matched": len(complete) == repeats, "pairs": pairs,
            "median_cold_over_resident": medians,
            "wall_s": time.perf_counter() - start, "cpu_s": time.process_time() - cpu_start}
