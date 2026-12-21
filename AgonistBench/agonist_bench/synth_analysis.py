"""Novel Synth Corpus Analysis for Multi-Iteration AgonistBench GPU + NPU Runs.

Computes verifiable, anti-gaming metrics over harvested GPU (DataOgre Nanbeige) and NPU
(Agonist Basil-1B) synthetic streams:
  - Per-iteration and per-family pass rates & verified correction yield
  - Exact zlib conditional novelty gain (mean compression delta per new example)
  - Causal-structure signature uniqueness & Shannon entropy (bits)
  - Separate NPU vs GPU token and wall-clock accounting (0 MiB GPU VRAM on NPU streams)
  - Read-only Floodgates BPD cross-visit trace distribution shift across iterations
"""

from __future__ import annotations

import json
import math
import zlib
from collections import Counter
from pathlib import Path
from typing import Any


def compute_zlib_conditional_novelty(texts: list[str]) -> dict[str, float]:
    """Measure incremental zlib compression bytes added by each new text over the prior archive."""
    if not texts:
        return {"count": 0, "mean_delta_bytes": 0.0, "novelty_ratio": 0.0}
    archive = bytearray()
    prev_c = len(zlib.compress(b"", level=6))
    deltas: list[int] = []
    raw_lens: list[int] = []
    for t in texts:
        b = t.encode("utf-8", errors="ignore")
        raw_lens.append(max(1, len(b)))
        archive.extend(b + b"\n")
        cur_c = len(zlib.compress(bytes(archive), level=6))
        deltas.append(max(0, cur_c - prev_c))
        prev_c = cur_c
    mean_delta = sum(deltas) / len(deltas)
    mean_raw = sum(raw_lens) / len(raw_lens)
    return {
        "count": len(texts),
        "mean_delta_bytes": round(mean_delta, 2),
        "novelty_ratio": round(mean_delta / max(1.0, mean_raw), 4),
    }


def _shannon_entropy_bits(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / float(total)
        if p > 0:
            ent -= p * math.log2(p)
    return round(ent, 4)


def analyze_synth_streams(
    *,
    npu_rows: list[dict[str, Any]],
    gpu_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate comprehensive novelty, diversity, verifier, and hardware-cost analytics."""
    # --- NPU Basil-1B Stream ---
    npu_plans = [r for r in npu_rows if r.get("stream") == "npu_basil_portfolio_plan"]
    npu_cfs = [r for r in npu_rows if r.get("stream") == "npu_basil_causal_counterfactual"]

    npu_plan_valid = sum(1 for r in npu_plans if r.get("verifier", {}).get("valid_json"))
    npu_plan_perfect = sum(1 for r in npu_plans if float(r.get("verifier", {}).get("score", 0.0)) >= 0.999)
    npu_plan_corrections = sum(1 for r in npu_plans if float(r.get("verifier", {}).get("score", 0.0)) < 0.999)
    npu_tokens = sum(int(r.get("npu_prompt_tokens", 0)) + int(r.get("npu_completion_tokens", 0)) for r in npu_rows)
    npu_wall_s = round(sum(int(r.get("npu_wall_ms", 0)) for r in npu_rows) / 1000.0, 2)

    cf_sigs = Counter(
        str(r["causal_signature"])
        for r in npu_cfs
        if r.get("valid_causal_flip") and r.get("causal_signature")
    )
    npu_novelty = compute_zlib_conditional_novelty([str(r.get("verified_correction", "")) for r in npu_plans])

    # --- GPU DataOgre Nanbeige Stream ---
    by_iter: dict[int, list[dict[str, Any]]] = {}
    by_family: dict[str, list[dict[str, Any]]] = {}
    err_taxonomy: Counter[str] = Counter()
    bpd_cos_pass: list[float] = []
    bpd_cos_fail: list[float] = []

    for r in gpu_rows:
        it = int(r.get("iteration", 0))
        fam = str(r.get("source_family", "unknown"))
        by_iter.setdefault(it, []).append(r)
        by_family.setdefault(fam, []).append(r)
        ok = bool(r.get("attempt_ok", False))
        if not ok:
            err_key = str(r.get("attempt_error", "unknown"))[:40]
            err_taxonomy[err_key] += 1
        feats = r.get("bpd_observer_features_receipt_only") or {}
        if "cross_visit_cos_late_mean" in feats:
            val = float(feats["cross_visit_cos_late_mean"])
            if ok:
                bpd_cos_pass.append(val)
            else:
                bpd_cos_fail.append(val)

    gpu_tokens = sum(int(r.get("attempt_tokens", 0)) for r in gpu_rows)
    gpu_wall_s = round(sum(int(r.get("attempt_wall_ms", 0)) for r in gpu_rows) / 1000.0, 2)
    gpu_novelty = compute_zlib_conditional_novelty([str(r.get("gold_json", "")) for r in gpu_rows])
    fam_counts = Counter(str(r.get("source_family", "unknown")) for r in gpu_rows)

    iter_table = {}
    for it, rows in sorted(by_iter.items()):
        n_ok = sum(1 for r in rows if r.get("attempt_ok"))
        iter_table[f"iter_{it}"] = {
            "tasks": len(rows),
            "attempt_pass_rate": round(n_ok / max(1, len(rows)), 4),
            "verified_corrections_mined": len(rows) - n_ok,
        }

    fam_table = {}
    for fam, rows in sorted(by_family.items()):
        n_ok = sum(1 for r in rows if r.get("attempt_ok"))
        fam_table[fam] = {
            "tasks": len(rows),
            "attempt_pass_rate": round(n_ok / max(1, len(rows)), 4),
            "verified_corrections_mined": len(rows) - n_ok,
        }

    return {
        "schema": "agonist_bench.synth_corpus_analysis.v1",
        "totals": {
            "total_records": len(npu_rows) + len(gpu_rows),
            "npu_records": len(npu_rows),
            "gpu_records": len(gpu_rows),
            "total_npu_tokens": npu_tokens,
            "total_npu_wall_s": npu_wall_s,
            "npu_gpu_vram_mib": 0,
            "total_gpu_tokens": gpu_tokens,
            "total_gpu_wall_s": gpu_wall_s,
        },
        "npu_stream": {
            "portfolio_plans": len(npu_plans),
            "valid_json_plans": npu_plan_valid,
            "perfect_plans": npu_plan_perfect,
            "verified_corrections_mined": npu_plan_corrections,
            "causal_counterfactuals_attempted": len(npu_cfs),
            "causal_counterfactuals_valid": sum(cf_sigs.values()),
            "unique_causal_signatures": len(cf_sigs),
            "causal_signature_entropy_bits": _shannon_entropy_bits(cf_sigs),
            "plan_zlib_novelty": npu_novelty,
        },
        "gpu_stream": {
            "tasks_harvested": len(gpu_rows),
            "family_entropy_bits": _shannon_entropy_bits(fam_counts),
            "gold_zlib_novelty": gpu_novelty,
            "by_iteration": iter_table,
            "by_family": fam_table,
            "top_error_modes": dict(err_taxonomy.most_common(8)),
            "bpd_observer_cross_visit_cos_late_receipt": {
                "mean_on_pass": round(sum(bpd_cos_pass) / len(bpd_cos_pass), 5) if bpd_cos_pass else None,
                "mean_on_fail": round(sum(bpd_cos_fail) / len(bpd_cos_fail), 5) if bpd_cos_fail else None,
                "n_pass": len(bpd_cos_pass),
                "n_fail": len(bpd_cos_fail),
                "training_target_allowed": False,
            },
        },
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
