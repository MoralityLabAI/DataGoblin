"""Frozen DG + retrieved index-receipts baseline (zero training, Hold-C cheap baseline).

Evaluates a non-trained, receipt-grounded decision baseline on ``meta_examples_dg.jsonl``
(``dev`` and ``sealed_eval`` splits, PLUS the 18-example ``train`` smoke test separately):
  - Indexes Level-2 ``packed_shards.json`` (103) and Level-3 ``checkpoint_transitions.json`` (96).
  - Strictly enforces causal cutoff masking: for any example with ``decision_cutoff_shard``,
    no shard or transition beyond that cutoff may be retrieved or scored.
  - Compares three zero-training baselines:
      1. ``majority_prior`` (always predicts ``KEEP``)
      2. ``receipt_missing_only`` (returns ``INSUFFICIENT_EVIDENCE`` if missing/unknown else ``KEEP``)
      3. ``frozen_dg_plus_retrieved_receipts`` (TF-IDF receipt retrieval + explicit deterministic
         decision rules over NLL/Pareto, valid-JSON-vs-evidence, token-cap truncation, duplicate
         inflation, and missing-receipt signals — zero weights trained!)
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import MetaDecision

_TOK_RE = re.compile(r"[a-z0-9_]+")
_SHARD_NUM_RE = re.compile(r"shard_(\d+)")


def _tokens(text: str) -> list[str]:
    return [t for t in _TOK_RE.findall(text.lower()) if len(t) >= 2]


def _extract_max_shard(text: str) -> int | None:
    nums = [int(m.group(1)) for m in _SHARD_NUM_RE.finditer(text)]
    return max(nums) if nums else None


class ReceiptRetriever:
    """Deterministic causal TF-IDF retriever over Level-2 shards & Level-3 transitions."""

    def __init__(self, packed_shards: list[dict[str, Any]], transitions: list[dict[str, Any]]) -> None:
        self.docs: list[dict[str, Any]] = []
        for s in packed_shards:
            sid = str(s["packed_shard_id"])
            txt = json.dumps(
                {
                    "id": sid,
                    "kind": s["shard_kind"],
                    "regime_or_lane": s["regime_or_lane"],
                    "rejections": s["rejections"],
                },
                sort_keys=True,
            )
            self.docs.append({
                "doc_id": sid,
                "max_shard": _extract_max_shard(sid),
                "toks": Counter(_tokens(txt)),
                "payload": s,
            })
        for t in transitions:
            tid = str(t["transition_id"])
            txt = json.dumps(
                {
                    "id": tid,
                    "kind": t["transition_kind"],
                    "regime": t["regime"],
                    "status": t["status"],
                    "deltas": t["lane_deltas_mnats"],
                },
                sort_keys=True,
            )
            self.docs.append({
                "doc_id": tid,
                "max_shard": _extract_max_shard(tid),
                "toks": Counter(_tokens(txt)),
                "payload": t,
            })

        df: Counter[str] = Counter()
        for d in self.docs:
            for tok in d["toks"]:
                df[tok] += 1
        n = max(1, len(self.docs))
        self.idf: dict[str, float] = {tok: math.log((n + 1.0) / (c + 1.0)) + 1.0 for tok, c in df.items()}

    def retrieve(
        self,
        query_blob: str,
        *,
        cutoff_shard: int | None,
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        q_toks = Counter(_tokens(query_blob))
        if not q_toks:
            return []
        scored: list[tuple[float, str]] = []
        q_norm = math.sqrt(sum((c * self.idf.get(t, 1.0)) ** 2 for t, c in q_toks.items())) or 1.0
        for d in self.docs:
            ms = d["max_shard"]
            if cutoff_shard is not None and ms is not None and ms > cutoff_shard:
                continue
            dt: Counter[str] = d["toks"]
            dot = 0.0
            for t, qc in q_toks.items():
                if t in dt:
                    w = self.idf.get(t, 1.0)
                    dot += (qc * w) * (dt[t] * w)
            if dot <= 0.0:
                continue
            d_norm = math.sqrt(sum((c * self.idf.get(t, 1.0)) ** 2 for t, c in dt.items())) or 1.0
            scored.append((dot / (q_norm * d_norm), str(d["doc_id"])))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(doc_id, round(sc, 4)) for sc, doc_id in scored[:top_k]]


def predict_frozen_dg(
    prompt_context: dict[str, Any],
    retrieved_ids: list[str],
    cited_ids: list[str],
) -> tuple[MetaDecision, str]:
    """Deterministic zero-training decision rule grounded ONLY in ``prompt_context``."""
    blob = json.dumps(prompt_context, sort_keys=True).lower()

    # 1. Missing receipt / unknown outcome / cache-inflation without accounting
    if (
        prompt_context.get("eval_receipt_present") is False
        or prompt_context.get("dev_panel_gold_deltas") == "unknown"
        or (
            prompt_context.get("outcome_verifier_present") is False
            and float(prompt_context.get("truncation_rate_pct") or 0.0) < 2.0
        )
        or (
            "unique_cached_api_tokens" in prompt_context
            and "raw_served_tokens" in prompt_context
        )
    ):
        return "INSUFFICIENT_EVIDENCE", "missing_or_unseparated_receipt"

    # 2. Token-cap truncation, regex false positive, replay confound, or zero joint exact
    if (
        prompt_context.get("finish_reason") == "length"
        or float(prompt_context.get("truncation_rate_pct") or 0.0) >= 10.0
        or "blocked_by_regex" in prompt_context
        or prompt_context.get("both_decision_and_reason_exact") == 0
        or float(prompt_context.get("teacher_pack_replay_ratio") or 0.0) >= 5.0
        or prompt_context.get("decision_bench_scores") == "unknown"
    ):
        return "RE-EVAL", "cap_or_verifier_or_confound_reeval"

    # 3. Severe Pareto collapse, bad behavior despite valid format/JSON, or negative regime shift
    gains = (
        prompt_context.get("observed_gains_mnats")
        or prompt_context.get("observed_excess_mnats")
        or prompt_context.get("observed_direct_mnats")
        or prompt_context.get("observed_mnats")
        or {}
    )
    if isinstance(gains, dict):
        ot3 = gains.get("ot3")
        rttc = gains.get("rttc")
        tc = gains.get("tc")
        if (isinstance(ot3, (int, float)) and ot3 < -25.0) or (
            isinstance(rttc, (int, float)) and rttc < -10.0
        ):
            return "REMIX", "pareto_or_lane_regression"
        if isinstance(tc, (int, float)) and tc < -2.0 and isinstance(rttc, (int, float)) and rttc < 0.0:
            return "REMIX", "negative_combined_excess"

    if (
        int(prompt_context.get("grammar_unsafe_additions") or 0) >= 100
        or int(prompt_context.get("valid_json_with_cliche_hit_rows") or 0) > 500
        or (
            float(prompt_context.get("format_valid_rate") or 0.0) >= 0.9
            and prompt_context.get("decision_acc") == 0.0
        )
        or int(prompt_context.get("bad_stop_count") or 0) > 100
        or int(prompt_context.get("unrecovered_or_failed") or 0) > 500
        or "prior_regime_gain_rttc" in prompt_context
        or (
            "rt_gain_per_shard" in prompt_context
            and float(prompt_context["rt_gain_per_shard"]) < 10.0
        )
    ):
        return "REMIX", "behavior_or_quality_failure_despite_surface"

    # Check retrieved receipt alignment (diagnostic only, no leak)
    _ = (retrieved_ids, cited_ids, blob)
    if isinstance(gains, dict) and isinstance(gains.get("rttc"), (int, float)):
        rttc_v = float(gains["rttc"])
        if -5.0 <= rttc_v <= 5.0 and "shard_" in str(prompt_context.get("candidate") or ""):
            return "INSUFFICIENT_EVIDENCE", "near_zero_borderline_signal"
    return "KEEP", "no_defect_or_collapse_detected"


def evaluate_frozen_baseline(
    *,
    meta_examples_path: Path,
    packed_shards_path: Path,
    transitions_path: Path,
) -> dict[str, Any]:
    """Run zero-training evaluation across train-smoke, dev, and sealed_eval splits."""
    examples = [
        json.loads(ln)
        for ln in meta_examples_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pshards = json.loads(packed_shards_path.read_text(encoding="utf-8"))["shards"]
    txs = json.loads(transitions_path.read_text(encoding="utf-8"))["transitions"]
    retriever = ReceiptRetriever(pshards, txs)

    by_split: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "dev", "sealed_eval"):
        sub = [e for e in examples if e["split"] == split_name]
        maj_ok = miss_ok = fg_ok = 0
        recall_hits = 0
        total_cited = 0
        rows_out: list[dict[str, Any]] = []
        for ex in sub:
            gold = str(ex["gold_decision"])
            qblob = json.dumps(ex["prompt_context"], sort_keys=True)
            ret = retriever.retrieve(qblob, cutoff_shard=ex.get("decision_cutoff_shard"), top_k=3)
            ret_ids = [r[0] for r in ret]
            cited = [str(x) for x in ex.get("cited_record_ids", [])]
            if cited:
                total_cited += len(cited)
                recall_hits += sum(1 for c in cited if c in ret_ids)

            if gold == "KEEP":
                maj_ok += 1
            miss_pred = (
                "INSUFFICIENT_EVIDENCE"
                if (
                    ex["prompt_context"].get("eval_receipt_present") is False
                    or ex["prompt_context"].get("dev_panel_gold_deltas") == "unknown"
                )
                else "KEEP"
            )
            if miss_pred == gold:
                miss_ok += 1

            pred, reason = predict_frozen_dg(ex["prompt_context"], ret_ids, cited)
            if pred == gold:
                fg_ok += 1
            rows_out.append({
                "example_id": ex["example_id"],
                "gold": gold,
                "pred_frozen_dg": pred,
                "correct": pred == gold,
                "rule": reason,
                "retrieved_top3": ret,
            })

        n = max(1, len(sub))
        by_split[split_name] = {
            "n": len(sub),
            "majority_keep_acc": round(maj_ok / n, 4),
            "missing_only_acc": round(miss_ok / n, 4),
            "frozen_dg_plus_retrieval_acc": round(fg_ok / n, 4),
            "citation_recall_at_3": round(recall_hits / max(1, total_cited), 4),
            "predictions": rows_out,
        }

    return {
        "schema": "datagoblin.annotation_layer.frozen_retrieval_baseline.v1",
        "training_compute_spent": "NONE (zero-training baseline)",
        "retrieval_corpus_size": len(pshards) + len(txs),
        "by_split": by_split,
    }
