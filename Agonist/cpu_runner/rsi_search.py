"""RSI-04/05: budgeted runtime-policy search with an evaluator-owned oracle."""
from __future__ import annotations

import http.client
import json
import math
import random
import time
from dataclasses import asdict
from statistics import median

from .rsi_runtime import evaluate

ARMS = ("autotune", "uniform", "agent", "profiler", "mechanistic", "retrieval", "student")


def local_completion(port, model, messages, timeout_s, *, max_tokens=512):
    """OpenAI-compatible loopback only; no redirect handling, secrets or paid calls."""
    if not 1 <= port <= 65535 or not model or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("invalid local endpoint")
    body = json.dumps({"model": model, "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens, "stream": False})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local model status {response.status}")
        raw = response.read(256 << 10)
        if len(raw) >= 256 << 10:
            raise ValueError("oversized response")
        content = json.loads(raw)["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("missing content")
        return json.loads(content)
    finally:
        conn.close()


def accepted_result(row, repeats, min_gain):
    ratios = row.get("paired_speedups", [])
    return (row.get("verdict") == "eligible_confirmation" and row.get("restored") is True
            and row.get("failure_type") is None and len(ratios) == repeats
            and all(math.isfinite(x) and x >= 1 + min_gain for x in ratios))


def phase_profile(evaluator, baseline):
    """Measure the actual incumbent native decode phases on the first two cases."""
    reports = []
    with evaluator.pool(baseline) as (pool, _):
        for prompt, follow in evaluator.cases[:2]:
            with evaluator.session(pool, baseline, prompt, follow) as session:
                first = session.advance(prompt).argmax(-1)
                reports.append(session.profile_decode(first, min(4, follow.shape[1])))
    return reports


def retrieval_context(memory, context, allowed_roots):
    """Only operator-curated, train-owned, independently reviewed historical summaries."""
    rows = []
    for item in memory:
        if (item.get("split") != "train" or item.get("verified") is not True
                or item.get("fixture") is not False or item.get("context") != context
                or not item.get("root_hashes") or not set(item["root_hashes"]) <= allowed_roots):
            continue
        gain = item.get("median_speedup")
        if type(gain) not in (int, float) or not math.isfinite(gain) or gain <= 0:
            continue
        rows.append({"profile": item["profile"], "median_speedup": gain, "verdict": item["verdict"]})
    return sorted(rows, key=lambda row: row["median_speedup"], reverse=True)[:8]


def select(arm, remaining, catalog, history, *, rng, complete, context, phases, retrieved, timeout_s):
    if arm == "autotune":
        return min(remaining), "fixed grid order"
    if arm == "uniform":
        return rng.choice(remaining), "seeded uniform"
    task = {"candidate_catalog": [{"id": i, **asdict(catalog[i])} for i in remaining],
            "prior_trials": history, "objective": "minimize decode time while preserving all outputs"}
    if arm in ("profiler", "mechanistic", "retrieval", "student"):
        task["baseline_decode_phases"] = phases
    if arm in ("mechanistic", "retrieval", "student"):
        task["mechanistic_context"] = context
    if arm in ("retrieval", "student"):
        task["verified_train_memory"] = retrieved
    response = complete(arm, [
        {"role": "system", "content": "Select exactly one remaining profile. Return JSON only: "
         '{"id": integer, "reason": "short falsifiable explanation"}. Do not write or execute code.'},
        {"role": "user", "content": json.dumps(task, allow_nan=False)},
    ], timeout_s)
    if (not isinstance(response, dict) or type(response.get("id")) is not int
            or response["id"] not in remaining or not isinstance(response.get("reason"), str)
            or not 1 <= len(response["reason"]) <= 1000):
        raise ValueError("invalid profile proposal")
    return response["id"], response["reason"]


def search(evaluator, baseline, catalog, *, repeats, budget_s, min_gain, max_proposals, seed,
           arms, context, complete=None, memory=None, allowed_roots=None, fixture=False):
    """All arms start from the same fixed oracle; the proposer cannot edit it.

    The per-arm wall budget includes profiling and model calls. Setup of the
    common oracle is measured separately. Tests may inject a deterministic
    proposer; those receipts are fixture evidence only.
    """
    if (not 1 <= max_proposals <= len(catalog) or len(set(arms)) != len(arms)
            or not arms or any(a not in ARMS for a in arms) or not math.isfinite(budget_s) or budget_s <= 0):
        raise ValueError("invalid search configuration")
    if complete is None and any(a not in ("autotune", "uniform") for a in arms):
        raise ValueError("agent arms require a local proposer")
    started = time.perf_counter()
    oracle = evaluator.oracle(baseline)
    oracle_s = time.perf_counter() - started
    rng = random.Random(seed)
    order = list(arms)
    rng.shuffle(order)
    retrieved = retrieval_context(memory or [], context, allowed_roots or set())
    if any(a in ("retrieval", "student") for a in arms) and not retrieved:
        raise ValueError("retrieval arms require matching verified train memory")
    results = []
    broken = False
    for arm in order:
        start, cpu = time.perf_counter(), time.process_time()
        remaining = list(range(len(catalog)))
        history, trials = [], []
        phases = []
        profile_s = 0.0
        if arm in ("profiler", "mechanistic", "retrieval", "student"):
            t = time.perf_counter()
            phases = phase_profile(evaluator, baseline)
            profile_s = time.perf_counter() - t
        proposal_s = 0.0
        best = 1.0
        for attempt in range(max_proposals):
            available = budget_s - (time.perf_counter() - start)
            if available <= 0 or not remaining:
                break
            t = time.perf_counter()
            try:
                chosen, reason = select(
                    arm, remaining, catalog, history, rng=rng, complete=complete, context=context,
                    phases=phases, retrieved=retrieved, timeout_s=min(60, available),
                )
            except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
                proposal_s += time.perf_counter() - t
                trials.append({"attempt": attempt, "failure": type(exc).__name__})
                continue
            proposal_s += time.perf_counter() - t
            remaining.remove(chosen)
            available = budget_s - (time.perf_counter() - start)
            if available <= 0:
                trials.append({"attempt": attempt, "candidate_id": chosen, "failure": "budget"})
                break
            rows, _ = evaluate(evaluator, baseline, [catalog[chosen]], repeats=repeats,
                               budget_s=available, min_gain=min_gain, oracle=oracle)
            row = rows[0] if rows else {"verdict": "incomplete"}
            eligible = accepted_result(row, repeats, min_gain)
            median_gain = row.get("median_speedup")
            improved = bool(eligible and median_gain > best)
            if improved:
                best = median_gain
            summary = {"candidate_id": chosen, "profile": asdict(catalog[chosen]),
                       "verdict": row["verdict"], "median_speedup": median_gain}
            history.append(summary)
            trials.append({"attempt": attempt, **summary, "reason": reason, "eligible": eligible,
                           "improved_best": improved, "evidence": row})
            if row.get("restored") is False or row.get("failure_type") is not None:
                broken = True
                break
        elapsed = time.perf_counter() - start
        results.append({"arm": arm, "trials": trials, "wall_s": elapsed,
                        "cpu_s": time.process_time() - cpu, "profile_s": profile_s,
                        "proposal_s": proposal_s, "budget_s": budget_s,
                        "baseline_decode_phases": phases,
                        "verified_train_memory": retrieved if arm in ("retrieval", "student") else [],
                        "eligible_count": sum(t.get("eligible", False) for t in trials),
                        "best_observed_speedup": best, "fixture": fixture,
                        "proposals_attempted": len(trials), "baseline_integrity_failure": broken})
        if broken:
            break
    return {"order": order, "arms": results, "oracle_setup_s": oracle_s, "seed": seed,
            "requested_arms": list(arms), "max_proposals": max_proposals, "fully_run": len(results) == len(arms),
            "context": context, "retrieval_count": len(retrieved), "fixture": fixture}


def amortization(baseline_s, optimized_s, discovery_cpu_s, requests):
    """Observed same-resource savings; use CPU-seconds for both costs."""
    if (not all(math.isfinite(x) for x in (baseline_s, optimized_s, discovery_cpu_s))
            or min(baseline_s, optimized_s, discovery_cpu_s) <= 0 or requests < 0):
        raise ValueError("invalid economics")
    saving = baseline_s - optimized_s
    return {"saved_cpu_s": requests * saving, "return_ratio": requests * saving / discovery_cpu_s,
            "break_even_requests": math.ceil(discovery_cpu_s / saving) if saving > 0 else None}


def summarize_confirm(receipts, teacher_arm, student_arm):
    """Descriptive paired student comparison; no promotion from one run."""
    gains, seen_roots = [], set()
    contract = None
    for receipt in receipts:
        if receipt.get("fixture") is not False or receipt.get("split") != "confirm":
            raise ValueError("confirmation requires real held-out evidence")
        roots = set(receipt.get("root_hashes", []))
        if not roots or roots & seen_roots:
            raise ValueError("confirmation requires disjoint roots")
        seen_roots.update(roots)
        current = (receipt["agent_model"], receipt["student_model"], receipt["checkpoint_sha256"],
                   receipt["requested_profiles"], receipt["repeats"], receipt["memory_sha256"],
                   receipt["search"]["context"], receipt["search"]["max_proposals"], receipt["min_gain"],
                   receipt["native_library_sha256"], receipt["custody_sha256"])
        if not all(current[:3]) or (contract is not None and current != contract):
            raise ValueError("student comparison contract mismatch")
        contract = current
        arms = {r["arm"]: r for r in receipt["search"]["arms"]}
        if teacher_arm not in arms or student_arm not in arms:
            raise ValueError("missing paired arms")
        a, b = arms[teacher_arm], arms[student_arm]
        if a["budget_s"] != b["budget_s"] or a["baseline_integrity_failure"] or b["baseline_integrity_failure"]:
            raise ValueError("incomparable arms")
        if not receipt["search"]["fully_run"] or not all(
            any(len(t.get("evidence", {}).get("paired_speedups", [])) == receipt["repeats"] for t in arm["trials"])
            for arm in (a, b)
        ):
            raise ValueError("incomplete comparison")
        gains.append(b["best_observed_speedup"] - a["best_observed_speedup"])
    return {"paired_deltas": gains, "median_delta": median(gains) if gains else None,
            "n": len(gains), "descriptive_only": True}
