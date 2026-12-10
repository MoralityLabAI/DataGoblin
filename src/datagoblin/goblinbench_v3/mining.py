"""Greedy/active failure-and-VOI mining and OPSD privileged-teacher curriculum builder.

Implements:
1. Active failure mining over disjoint train roots using incumbent Data Ogre receipts.
2. Submodular greedy selection maximizing (incumbent_regret + truncation_penalty +
   order_inconsistency) * family_deficit_weight + marginal regime diversity bonus.
3. On-Policy Self-Distillation (OPSD) teacher prompt construction: injects exact
   oracle verification notes during teacher generation ONLY, then strips all hints
   when constructing the student's native tml_v0 supervised training turn.
4. Precision-preserving stopping filter (LCD-12): keeps concise verified native
   thinking trajectories to prevent 4096-token truncation while preserving reasoning.
"""

from __future__ import annotations

import re
from collections import Counter
from fractions import Fraction
from typing import Any

from .bf02_bridge import LETTERS
from .corpus import render_prompt

LEAK_PATTERNS = re.compile(
    r"\b("
    r"oracle|verification|verified\s+(?:summary|derivation|optimal|answer|note)|"
    r"teacher|privileged|hint|worksheet|checkpoint|checkpoints|"
    r"the\s+note|note\s+(?:says|confirms|states|gives|shows)|"
    r"prompt\s+says|instruction|instructions|meta-commentary|"
    r"provided\s+(?:values|answer|summary|solution)|given\s+(?:values|answer|summary)|"
    r"cheat|spoiler|external\s+text|reference\s+solution"
    r")\b",
    re.I,
)


def has_teacher_leak(text: str) -> str | None:
    """Return the matched leak token if privileged-teacher meta-text leaked, else None."""
    m = LEAK_PATTERNS.search(text or "")
    return m.group(0) if m else None


def expected_answer_line(public: dict[str, Any], gold: dict[str, Any], perm: list[int]) -> str:
    """Return the exact canonical single-line final answer string for a presentation."""
    if public["family"] == "formal_series":
        return f"ANSWER: {gold['answer']}"
    opt_idx = gold["optimal_indices"][0]
    opt_letter = LETTERS[perm.index(opt_idx)]
    return f"ANSWER: {opt_letter}"


def strip_final_answer_line(text: str) -> str:
    """Strip a trailing ANSWER: line from a teacher's clean derivation body."""
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    if lines and lines[-1].strip().upper().startswith("ANSWER:"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def score_candidate_root(
    root_rows: list[dict[str, Any]],
    *,
    family_error_rate: float,
    regime: str,
    selected_regimes: Counter[str],
    selected_families: Counter[str],
) -> float:
    """Compute greedy marginal acquisition value of adding a train root to the curriculum."""
    n = len(root_rows)
    if n == 0:
        return 0.0
    wrong_frac = sum(1 for r in root_rows if not r["correct"]) / n
    trunc_frac = sum(1 for r in root_rows if not r["clean"]) / n
    order_flip = float(n >= 2 and any(r["correct"] for r in root_rows) and not all(r["correct"] for r in root_rows))
    regrets = [float(Fraction(r["regret"])) for r in root_rows if r.get("regret") is not None]
    mean_regret = sum(regrets) / len(regrets) if regrets else (1.0 if trunc_frac > 0 else 0.0)
    mean_toks = sum(int(r["generated_tokens"]) for r in root_rows) / n
    # Token-bloat signal: even correct roots exceeding 1800 tokens benefit from stopping compression.
    bloat = max(0.0, (mean_toks - 1500.0) / 2500.0)

    failure_signal = 2.5 * wrong_frac + 1.5 * trunc_frac + 1.2 * order_flip + 1.5 * min(1.0, mean_regret) + 0.5 * bloat
    # Submodular diminishing returns on family and regime counts (1 / (1 + count)).
    fam = root_rows[0]["family"]
    fam_diversity = 1.0 / (1.0 + 0.25 * selected_families[fam])
    reg_diversity = 1.0 / (1.0 + 0.5 * selected_regimes[f"{fam}:{regime}"])
    deficit_boost = 0.5 + 1.5 * family_error_rate
    return failure_signal * deficit_boost * fam_diversity + 0.35 * reg_diversity * deficit_boost


def greedy_mine_roots(
    probe_rows: list[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    *,
    budget: int,
    min_per_family: int = 3,
) -> list[dict[str, Any]]:
    """Greedily select the highest-marginal-value disjoint train roots.

    Guarantees at least ``min_per_family`` roots per represented family (when available),
    then fills remaining slots by greedy marginal submodular failure-and-VOI utility.
    """
    by_root: dict[str, list[dict[str, Any]]] = {}
    for row in probe_rows:
        by_root.setdefault(row["root"], []).append(row)

    fam_totals: Counter[str] = Counter()
    fam_errs: Counter[str] = Counter()
    for row in probe_rows:
        fam_totals[row["family"]] += 1
        if not row["correct"]:
            fam_errs[row["family"]] += 1
    fam_err_rate = {f: fam_errs[f] / max(1, fam_totals[f]) for f in fam_totals}

    remaining = set(by_root)
    selected: list[dict[str, Any]] = []
    sel_fams: Counter[str] = Counter()
    sel_regs: Counter[str] = Counter()

    def _pick_best(pool: set[str]) -> tuple[str, float]:
        best_id = ""
        best_score = -1.0
        for rid in sorted(pool):
            fam = by_root[rid][0]["family"]
            reg = str(gold_by_id[rid].get("regime") or "default")
            sc = score_candidate_root(
                by_root[rid],
                family_error_rate=fam_err_rate.get(fam, 0.5),
                regime=reg,
                selected_regimes=sel_regs,
                selected_families=sel_fams,
            )
            if sc > best_score:
                best_score = sc
                best_id = rid
        return best_id, best_score

    # Phase 1: Ensure every family gets minimum coverage (preventing blind spots).
    for fam in sorted(fam_totals):
        for _ in range(min_per_family):
            if len(selected) >= budget:
                break
            fam_pool = {rid for rid in remaining if by_root[rid][0]["family"] == fam}
            if not fam_pool:
                break
            rid, sc = _pick_best(fam_pool)
            remaining.remove(rid)
            reg = str(gold_by_id[rid].get("regime") or "default")
            sel_fams[fam] += 1
            sel_regs[f"{fam}:{reg}"] += 1
            selected.append(
                {
                    "root": rid,
                    "family": fam,
                    "regime": reg,
                    "mining_score": round(sc, 6),
                    "incumbent_correct": sum(int(bool(r["correct"])) for r in by_root[rid]),
                    "incumbent_total": len(by_root[rid]),
                    "incumbent_mean_tokens": round(
                        sum(int(r["generated_tokens"]) for r in by_root[rid]) / len(by_root[rid]), 1
                    ),
                }
            )

    # Phase 2: Pure greedy marginal selection over all remaining roots.
    while len(selected) < budget and remaining:
        rid, sc = _pick_best(remaining)
        remaining.remove(rid)
        fam = by_root[rid][0]["family"]
        reg = str(gold_by_id[rid].get("regime") or "default")
        sel_fams[fam] += 1
        sel_regs[f"{fam}:{reg}"] += 1
        selected.append(
            {
                "root": rid,
                "family": fam,
                "regime": reg,
                "mining_score": round(sc, 6),
                "incumbent_correct": sum(int(bool(r["correct"])) for r in by_root[rid]),
                "incumbent_total": len(by_root[rid]),
                "incumbent_mean_tokens": round(
                    sum(int(r["generated_tokens"]) for r in by_root[rid]) / len(by_root[rid]), 1
                ),
            }
        )
    return selected


def build_opsd_teacher_prompt(
    public: dict[str, Any], gold: dict[str, Any], *, order: int = 0
) -> tuple[str, str, list[int]]:
    """Build (student_prompt, privileged_teacher_prompt, perm) for Tier-2 Clean OPSD.

    Supplies exact algebraic check values strictly during train-split teacher generation
    so Inkling writes a self-contained, leak-free, concise first-principles derivation in
    its visible response (subsequently placed into the student's native ``thinking``
    channel with a single-line ``ANSWER: ...`` visible output).
    The student prompt NEVER sees any check value or answer.
    """
    student_prompt, perm = render_prompt(public, order=order)
    target_str = expected_answer_line(public, gold, perm)
    hint = gold.get("teacher_hint", "")
    option_lines: list[str] = []
    if public["family"] != "formal_series" and "q" in gold and "actions" in public:
        for pos, orig_idx in enumerate(perm):
            q_str = gold["q"][orig_idx]
            option_lines.append(
                f"  {LETTERS[pos]} ({public['actions'][orig_idx]}): {q_str} ({float(Fraction(q_str)):.5f})"
            )
    check_block = "\n".join(option_lines) if option_lines else hint
    teacher_prompt = (
        student_prompt
        + "\n\n---\nWrite a concise, completely self-contained, first-principles step-by-step derivation "
        + "(300-650 words, using exact unnormalized weights and exact fractions, computing each branch once "
        + "with zero meta-commentary) in your final response, ending with the single final line "
        + f"`{target_str}`.\n"
        + f"Summary: {hint}\n"
        + (f"Option values in current letter order:\n{check_block}\n" if option_lines else "")
        + f"Final line: {target_str}"
    )
    return student_prompt, teacher_prompt, perm


def build_clean_native_turn(
    thinking_text: str,
    answer_line: str,
    *,
    min_thinking_chars: int = 80,
) -> list[dict[str, Any]] | None:
    """Construct a verified, leak-free native ``tml_v0`` assistant turn or return None."""
    th = (thinking_text or "").strip()
    ans = (answer_line or "").strip()
    if len(th) < min_thinking_chars or not ans.startswith("ANSWER:"):
        return None
    if has_teacher_leak(th) is not None or has_teacher_leak(ans) is not None:
        return None
    return [
        {"type": "thinking", "thinking": th},
        {"type": "text", "text": ans},
    ]


def select_best_native_trace(
    candidates: list[dict[str, Any]],
    *,
    max_preferred_tokens: int = 1800,
) -> dict[str, Any] | None:
    """Precision-preserving, leak-free stopping filter (LCD-12).

    Filters strictly to exact-verified, clean, leak-free native ``[thinking, text]``
    candidates; prefers Tier-1 unprivileged traces within ``max_preferred_tokens``,
    falling back to the shortest clean verified trace across all tiers.
    """
    verified: list[dict[str, Any]] = []
    for c in candidates:
        if not (c.get("clean") and c.get("correct") and c.get("assistant_content")):
            continue
        ac = c["assistant_content"]
        th_parts = [b.get("thinking", "") for b in ac if isinstance(b, dict) and b.get("type") == "thinking"]
        txt_parts = [b.get("text", "") for b in ac if isinstance(b, dict) and b.get("type") == "text"]
        full_th = "\n".join(th_parts).strip()
        full_txt = "\n".join(txt_parts).strip()
        if not full_th or not full_txt.startswith("ANSWER:") or "\n" in full_txt:
            continue
        if has_teacher_leak(full_th) is not None or has_teacher_leak(full_txt) is not None:
            continue
        verified.append(c)
    if not verified:
        return None
    unpriv_within = [
        c for c in verified if c.get("tier") == "unprivileged" and int(c["generated_tokens"]) <= max_preferred_tokens
    ]
    if unpriv_within:
        return min(unpriv_within, key=lambda c: int(c["generated_tokens"]))
    within = [c for c in verified if int(c["generated_tokens"]) <= max_preferred_tokens]
    pool = within if within else verified
    return min(pool, key=lambda c: int(c["generated_tokens"]))
