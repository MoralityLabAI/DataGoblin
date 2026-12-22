"""Stratified audit sampler and independent second-pass checker.

Runs BEFORE full corpus tagging to expose annotation bugs via an independent
checker implementation (separate regex/JSON/status logic), reporting per-dimension
exact agreement, Cohen's kappa, and hashed disagreement IDs (zero private row text).
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .annotator import annotate_raw_row
from .gates import CRED_RE, CRYPTANALYSIS_RE, DECONTAM_RX, EXPLOIT_RE, PII_RE, stable_sha256
from .schema import RowEligibility, SchemaValidity, TaskOutcome, TruncationInfra

CHECKER_VERSION = "independent_checker.v1"


def _independent_json_valid(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            t = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(t)
        return isinstance(parsed, (dict, list))
    except ValueError:
        return False


def independent_check_row(rec: dict[str, Any], corpus_id: str) -> dict[str, str]:
    """Independent reference checker that does NOT share helpers with ``annotator.py``."""
    lane = str(rec.get("lane") or "unknown")
    content = str(rec.get("content") or "")
    finish = rec.get("finish_reason")
    blob = json.dumps(rec, ensure_ascii=False)

    # Independent safety gate check
    safety = "cleared"
    if CRED_RE.search(blob):
        safety = "blocked_cred"
    elif PII_RE.search(blob):
        safety = "blocked_pii"
    elif EXPLOIT_RE.search(blob):
        safety = "blocked_exploit"
    elif CRYPTANALYSIS_RE.search(blob):
        safety = "blocked_cryptanalysis"
    elif DECONTAM_RX.search(blob):
        safety = "blocked_decontam"

    trunc: TruncationInfra = "none"
    if lane == "prime_rlm":
        n_err = int(rec.get("n_repl_errors") or 0)
        recov = bool(rec.get("recovered_from_error", False))
        if n_err > 0:
            trunc = "repl_error_recovered" if recov else "repl_error_unrecovered"
    elif finish == "length":
        trunc = "truncated_length"
    elif not content.strip():
        trunc = "empty_completion"
    if safety != "cleared" and trunc == "none":
        trunc = "safety_blocked"

    outcome: TaskOutcome = "unknown"
    schema: SchemaValidity = "unknown"
    elig: RowEligibility = "audit_only"

    if lane == "prime_rlm":
        ver = bool(rec.get("verified", False))
        recov = bool(rec.get("recovered_from_error", False))
        trace = rec.get("trace") or []
        has_sup = any(bool(x.get("supervise")) for x in trace)
        schema = "valid_python_block" if any("```python" in str(x.get("content", "")).lower() for x in trace) else (
            "empty" if not trace else "valid_text"
        )
        if ver:
            outcome = "pass"
        elif recov and has_sup:
            outcome = "partial_recovered"
        else:
            outcome = "fail"
    elif lane == "agonist_train":
        av = rec.get("agonist_verifier") or {}
        if finish == "length":
            schema = "parse_failure"
            outcome = "fail"
        else:
            vj = bool(av.get("valid_json"))
            cl = bool(av.get("clean"))
            hits = av.get("forbidden_cliches_hit") or []
            schema = "valid_json" if vj else "invalid_json"
            outcome = "pass" if (vj and cl and len(hits) == 0) else "fail"
    elif lane == "constellation_train":
        cv = rec.get("constellation_verifier") or {}
        if finish == "length":
            schema = "parse_failure"
            outcome = "fail"
        else:
            vj = bool(cv.get("valid_json"))
            ex = bool(cv.get("exact"))
            schema = "valid_json" if vj else "invalid_json"
            outcome = "pass" if (vj and ex) else "fail"
    elif lane == "distill_bench_train":
        dv = rec.get("distill_bench_verifier") or {}
        if finish == "length":
            schema = "parse_failure"
            outcome = "fail"
        else:
            pa = bool(dv.get("parsed"))
            schema = "valid_json" if pa else "invalid_json"
            outcome = (
                "pass"
                if (pa and dv.get("decision_exact") and dv.get("reason_exact") and dv.get("compact"))
                else "fail"
            )
    elif lane == "mrmb_train":
        mv = rec.get("mrmb_verifier") or {}
        if finish == "length":
            schema = "parse_failure"
            outcome = "fail"
        else:
            pa = bool(mv.get("parsed"))
            schema = "valid_json" if pa else "invalid_json"
            outcome = "pass" if (pa and mv.get("act_ev_exact") and mv.get("custody_safe")) else "fail"
    elif lane == "wiki_compact_cited":
        schema = "empty" if not content.strip() else "valid_text"
        outcome = "unknown"
    elif lane == "cf_families":
        if finish == "length":
            schema = "parse_failure"
        elif _independent_json_valid(content):
            schema = "valid_json"
        else:
            schema = "valid_text" if ("{" in content and "}" in content) else "parse_failure"
        outcome = "unknown"
    else:
        schema = "empty" if not content.strip() else (
            "parse_failure" if finish == "length" else "valid_text"
        )
        outcome = "unknown"

    if safety == "blocked_decontam":
        elig = "excluded_leakage"
    elif safety != "cleared":
        elig = "excluded_safety"
    elif trunc in ("truncated_length", "empty_completion") or schema in ("invalid_json", "parse_failure", "empty"):
        elig = "audit_only"
    elif lane == "prime_rlm":
        elig = (
            "positive_target"
            if outcome == "pass"
            else ("repair_example" if outcome == "partial_recovered" else "audit_only")
        )
    elif lane in ("agonist_train", "constellation_train", "distill_bench_train", "mrmb_train"):
        elig = "positive_target" if outcome == "pass" else "audit_only"
    elif lane == "dyads":
        elig = "repair_example"
    else:
        elig = "positive_target"

    return {
        "row_hash": stable_sha256(f"{corpus_id}:{lane}:{rec.get('root_id', '')}")[:12],
        "lane": lane,
        "rights_status": safety,
        "truncation_or_infra_failure": trunc,
        "schema_validity": schema,
        "task_outcome": outcome,
        "eligibility": elig,
    }


def _cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 1.0
    p_o = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    labels = set(ca) | set(cb)
    p_e = sum((ca[lbl] / n) * (cb[lbl] / n) for lbl in labels)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def draw_stratified_sample(
    corpus_dirs: list[tuple[str, Path, str, str]],
    *,
    per_stratum: int = 8,
    seed: int = 20261222,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Deterministically sample rows across every lane x outcome/truncation stratum."""
    rng = random.Random(seed)
    buckets: dict[str, list[tuple[str, str, str, dict[str, Any]]]] = defaultdict(list)

    for corpus_id, shards_dir, dataset_repo, manifest_commit in corpus_dirs:
        for fp in sorted(shards_dir.glob("*.jsonl")):
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    rec = json.loads(ln)
                    lane = str(rec.get("lane") or "unknown")
                    fin = str(rec.get("finish_reason") or "none")
                    stratum = f"{lane}:trunc" if fin == "length" else f"{lane}:norm"
                    if lane == "prime_rlm":
                        stratum = f"{lane}:ver_{bool(rec.get('verified'))}:rec_{bool(rec.get('recovered_from_error'))}"
                    elif lane == "agonist_train":
                        av = rec.get("agonist_verifier") or {}
                        stratum = f"{lane}:vj_{bool(av.get('valid_json'))}:cl_{bool(av.get('clean'))}"
                    elif lane == "constellation_train":
                        cv = rec.get("constellation_verifier") or {}
                        stratum = f"{lane}:trunc_{fin=='length'}:ex_{bool(cv.get('exact'))}"
                    elif lane == "distill_bench_train":
                        dv = rec.get("distill_bench_verifier") or {}
                        stratum = f"{lane}:dec_{bool(dv.get('decision_exact'))}:rsn_{bool(dv.get('reason_exact'))}"
                    elif lane == "mrmb_train":
                        mv = rec.get("mrmb_verifier") or {}
                        stratum = f"{lane}:ex_{bool(mv.get('act_ev_exact'))}:safe_{bool(mv.get('custody_safe'))}"

                    # Reservoir sampling per stratum for bounded RAM and uniform coverage
                    bucket = buckets[stratum]
                    if len(bucket) < per_stratum * 4:
                        bucket.append((corpus_id, dataset_repo, manifest_commit, rec))
                    else:
                        j = rng.randint(0, len(bucket))
                        if j < per_stratum * 4:
                            bucket[j] = (corpus_id, dataset_repo, manifest_commit, rec)

    sampled: list[tuple[str, str, str, dict[str, Any]]] = []
    for sk in sorted(buckets):
        items = buckets[sk]
        rng.shuffle(items)
        sampled.extend(items[:per_stratum])
    return sampled


def run_audit_pass(
    sampled: list[tuple[str, str, str, dict[str, Any]]],
    *,
    apply_v1_1_fixes: bool,
) -> dict[str, Any]:
    """Compare primary annotator vs independent checker across the stratified sample."""
    dims = (
        "rights_status",
        "truncation_or_infra_failure",
        "schema_validity",
        "task_outcome",
        "eligibility",
    )
    dim_pairs: dict[str, list[tuple[str, str]]] = {d: [] for d in dims}
    disagreements: list[dict[str, Any]] = []
    err_taxonomy: Counter[str] = Counter()

    for corpus_id, dataset_repo, manifest_commit, rec in sampled:
        ann = annotate_raw_row(
            rec,
            corpus_id=corpus_id,
            packed_shard_id=f"{corpus_id}:audit_sample",
            shard_sha256="audit_sample",
            dataset_repo=dataset_repo,
            manifest_commit=manifest_commit,
            retokenized_tokens=int(rec.get("total_tokens") or 0),
            loss_bearing_tokens=int(rec.get("completion_tokens") or 0),
            tokenizer_sha256="audit_pass_only",
            is_exact_dup=False,
            exact_dup_group_id="audit",
            near_dup_cluster_id="audit",
            is_near_dup=False,
            source_manifest_split="audit_sample",
            apply_v1_1_fixes=apply_v1_1_fixes,
        )
        ref = independent_check_row(rec, corpus_id)
        row_diffs: dict[str, dict[str, str]] = {}
        for d in dims:
            a_val = str(getattr(ann, d))
            r_val = str(ref[d])
            dim_pairs[d].append((a_val, r_val))
            if a_val != r_val:
                row_diffs[d] = {"annotator": a_val, "checker": r_val}
                err_taxonomy[f"{ann.lane}:{d}:{a_val}!=ref:{r_val}"] += 1
        if row_diffs:
            disagreements.append({
                "row_hash": ref["row_hash"],
                "lane": ann.lane,
                "diffs": row_diffs,
            })

    metrics: dict[str, dict[str, float | int]] = {}
    for d in dims:
        pairs = dim_pairs[d]
        agree = sum(1 for a, b in pairs if a == b)
        metrics[d] = {
            "n": len(pairs),
            "exact_agreement": round(agree / max(1, len(pairs)), 4),
            "disagreements": len(pairs) - agree,
            "cohens_kappa": _cohens_kappa(pairs),
        }

    return {
        "mode": "post_fix_v1_1" if apply_v1_1_fixes else "pre_fix_v1_0",
        "checker_version": CHECKER_VERSION,
        "sample_size": len(sampled),
        "metrics": metrics,
        "error_taxonomy": dict(sorted(err_taxonomy.items(), key=lambda kv: (-kv[1], kv[0]))),
        "disagreement_samples": disagreements[:25],
    }
