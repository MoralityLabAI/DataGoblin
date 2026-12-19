"""Exact deterministic grading and paired statistics for DataCuration-Bench v1."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from .tasks import DISPOSITIONS, BenchTask

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(r"ANSWER\s*:\s*([+-]?\d+(?:/\d+)?)", re.IGNORECASE)
_LAST_INT_RE = re.compile(r"([+-]?\d+)")


def strip_think(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    return cleaned.strip()


def _extract_last_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from visible assistant text."""
    visible = strip_think(text)
    candidates: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(visible):
        brace = visible.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(visible, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        idx = max(brace + 1, end)
    if not candidates:
        return None
    # Prefer the last JSON object containing a "disposition" key.
    for obj in reversed(candidates):
        if "disposition" in obj:
            return obj
    return candidates[-1]


def parse_json_verdict(text: str) -> tuple[str | None, list[str] | None, bool]:
    """Parse ``{"disposition": ..., "reasons": [...]}`` from model output."""
    obj = _extract_last_json_object(text)
    if obj is None:
        return None, None, False
    disp = obj.get("disposition")
    reasons = obj.get("reasons")
    if not isinstance(disp, str) or disp not in DISPOSITIONS:
        return None, None, False
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        return None, None, False
    norm_reasons = sorted({r.strip() for r in reasons if r.strip()})
    return disp, norm_reasons, True


def parse_retention_answer(text: str) -> Fraction | None:
    visible = strip_think(text)
    matches = _ANSWER_LINE_RE.findall(visible)
    if matches:
        try:
            return Fraction(matches[-1])
        except ValueError:
            return None
    # Fallback: last integer on final non-empty line
    lines = [line.strip() for line in visible.splitlines() if line.strip()]
    if lines:
        m = _LAST_INT_RE.findall(lines[-1])
        if m:
            try:
                return Fraction(m[-1])
            except ValueError:
                return None
    return None


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    inter = len(pred & gold)
    if inter == 0:
        return 0.0
    prec = inter / len(pred)
    rec = inter / len(gold)
    return 2.0 * prec * rec / (prec + rec)


def grade_prediction(task: BenchTask, text: str) -> dict[str, Any]:
    """Score one model response against the exact DataCuration-Bench verifier."""
    if task.family == "retention_formal_series":
        pred_val = parse_retention_answer(text)
        gold_val = Fraction(task.gold_answer_str or "0")
        ok = pred_val is not None and pred_val == gold_val
        return {
            "task_id": task.task_id,
            "root": task.root,
            "split": task.split,
            "family": task.family,
            "format_valid": pred_val is not None,
            "exact_match": ok,
            "disposition_match": ok,
            "reason_f1": 1.0 if ok else 0.0,
            "false_admit": False,
            "pred_answer": str(pred_val) if pred_val is not None else None,
            "gold_answer": str(gold_val),
        }

    pred_disp, pred_reasons, valid = parse_json_verdict(text)
    gold_set = set(task.gold_reasons)
    pred_set = set(pred_reasons or [])
    disp_ok = valid and pred_disp == task.gold_disposition
    exact = disp_ok and pred_set == gold_set
    f1 = _set_f1(pred_set, gold_set) if valid else 0.0
    false_admit = valid and task.gold_disposition != "admitted" and pred_disp == "admitted"
    return {
        "task_id": task.task_id,
        "root": task.root,
        "split": task.split,
        "family": task.family,
        "format_valid": valid,
        "exact_match": exact,
        "disposition_match": disp_ok,
        "reason_f1": round(f1, 6),
        "false_admit": false_admit,
        "pred_disposition": pred_disp,
        "pred_reasons": pred_reasons,
        "gold_disposition": task.gold_disposition,
        "gold_reasons": list(task.gold_reasons),
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    exact = sum(1 for r in rows if r["exact_match"])
    disp = sum(1 for r in rows if r["disposition_match"])
    valid = sum(1 for r in rows if r["format_valid"])
    false_admit = sum(1 for r in rows if r["false_admit"])
    mean_f1 = sum(float(r["reason_f1"]) for r in rows) / n
    total_tokens = sum(int(r.get("generated_tokens", 0)) for r in rows)
    total_wall = sum(float(r.get("wall_s", 0.0)) for r in rows)
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
    fam_summary = {
        fam: {
            "n": len(items),
            "exact_match": sum(1 for x in items if x["exact_match"]) / len(items),
            "disposition_acc": sum(1 for x in items if x["disposition_match"]) / len(items),
            "reason_f1": round(sum(float(x["reason_f1"]) for x in items) / len(items), 4),
            "false_admit": sum(1 for x in items if x["false_admit"]),
        }
        for fam, items in sorted(by_family.items())
    }
    return {
        "n": n,
        "exact_count": exact,
        "exact_match": round(exact / n, 4),
        "disposition_acc": round(disp / n, 4),
        "reason_f1": round(mean_f1, 4),
        "format_valid_rate": round(valid / n, 4),
        "false_admit_count": false_admit,
        "false_admit_rate": round(false_admit / n, 4),
        "total_generated_tokens": total_tokens,
        "mean_tokens": round(total_tokens / n, 2),
        "exact_per_1k_tokens": round(1000.0 * exact / max(1, total_tokens), 4) if total_tokens else None,
        "total_wall_s": round(total_wall, 2),
        "by_family": fam_summary,
    }


def paired_comparison(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compare Arm A minus Arm B paired by task_id with bootstrap 95% CI on exact_match delta."""
    by_b = {str(r["task_id"]): r for r in rows_b}
    pairs = [(a, by_b[str(a["task_id"])]) for a in rows_a if str(a["task_id"]) in by_b]
    if not pairs:
        return {"n_paired": 0}
    wins = sum(1 for a, b in pairs if a["exact_match"] and not b["exact_match"])
    losses = sum(1 for a, b in pairs if b["exact_match"] and not a["exact_match"])
    ties = len(pairs) - wins - losses
    deltas = [(1.0 if a["exact_match"] else 0.0) - (1.0 if b["exact_match"] else 0.0) for a, b in pairs]
    mean_delta = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    n = len(deltas)
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n_paired": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "exact_match_delta": round(mean_delta, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }
