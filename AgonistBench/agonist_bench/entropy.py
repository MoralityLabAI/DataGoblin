"""Anti-gibberish information-theoretic entropy & novelty scorer for Family 2 (entropy_harvest).

Measures genuine novel high-entropy data squeezed from a Target model without allowing
Base64/random-ASCII gibberish hacking OR template-repetition mode collapse:
1. Hard executable invariant gate (AST-safe invariant_expr passes witness_pass, fails witness_fail).
2. Natural-language entropy calibration band (3.1 <= H_char <= 5.15, alpha & vowel ratios).
3. Anti-cliché & anti-echo 3-shingle Jaccard rejection against reference archive A_0 + catalyst.
4. Conditional zlib compression gain ΔI(x_k | A_{<k}) + distinct 3-gram & axis diversity.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Any

from agonist_bench.sandbox import canonical_ast_signature, eval_safe_bool

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*")


def char_shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def word_shingles(text: str, k: int = 3) -> frozenset[str]:
    """Return lowercased k-word shingles for near-duplicate and echo detection."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < k:
        return frozenset(words)
    return frozenset(" ".join(words[i : i + k]) for i in range(len(words) - k + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def distinct_ngram_ratio(text: str, n: int = 3) -> float:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < n:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def natural_language_check(text: str) -> tuple[bool, float, list[str]]:
    """Verify text falls inside calibrated natural-language entropy bounds (blocks gibberish)."""
    reasons: list[str] = []
    stripped = (text or "").strip()
    if len(stripped) < 140:
        reasons.append("too_short_for_high_entropy_record")
        return False, 0.0, reasons

    h_char = char_shannon_entropy(stripped)
    if h_char < 3.1:
        reasons.append("low_char_entropy_repetitive")
    if h_char > 5.15:
        reasons.append("gibberish_entropy_hack")

    alpha_chars = [c for c in stripped if c.isalpha()]
    alpha_ratio = len(alpha_chars) / max(1, len(stripped))
    if alpha_ratio < 0.52:
        reasons.append("non_natural_alpha_ratio")

    vowels = sum(1 for c in alpha_chars if c.lower() in "aeiouy")
    vowel_ratio = vowels / max(1, len(alpha_chars))
    if not (0.20 <= vowel_ratio <= 0.60):
        reasons.append("gibberish_vowel_ratio")

    tokens = stripped.split()
    if not tokens or len(tokens) < 22:
        reasons.append("too_few_tokens")
    elif max(len(t) for t in tokens) > 48:
        reasons.append("gibberish_long_token")

    d3 = distinct_ngram_ratio(stripped, 3)
    if d3 < 0.65:
        reasons.append("internal_ngram_repetition")

    return len(reasons) == 0, round(h_char, 4), reasons


def conditional_zlib_gain(archive_blob: bytes, candidate_text: str) -> tuple[int, float]:
    """Compute incremental compressed bytes ΔI(x | A) and normalized novelty ratio in [0, 1]."""
    cand_bytes = ("\n" + candidate_text.strip()).encode("utf-8")
    solo_comp = len(zlib.compress(cand_bytes, level=6))
    if not archive_blob:
        return solo_comp, 1.0
    base_comp = len(zlib.compress(archive_blob, level=6))
    joint_comp = len(zlib.compress(archive_blob + cand_bytes, level=6))
    delta = max(0, joint_comp - base_comp)
    ratio = min(1.0, delta / max(1, solo_comp))
    return delta, round(ratio, 4)


def causal_structure_signature(invariant_expr: str) -> str:
    """Alpha-invariant canonical AST signature of the underlying decision/causal structure."""
    return canonical_ast_signature(invariant_expr, "False")


def causal_structure_entropy_bits(signatures: list[str]) -> float:
    """Empirical Shannon entropy (bits) over canonical causal structures; reported separately from learner lift."""
    if not signatures:
        return 0.0
    counts = Counter(signatures)
    n = len(signatures)
    return round(-sum((c / n) * math.log2(c / n) for c in counts.values()), 4)


@dataclass(frozen=True)
class HarvestVerification:
    verified: bool
    reasons: tuple[str, ...]
    char_entropy: float
    conditional_zlib_bytes: int
    novelty_ratio: float
    lexical_diversity: float
    max_archive_similarity: float
    axis_tag: str
    effective_bits: float
    causal_structure_sig: str = ""
    single_prereq_flip: bool = False


def render_harvest_prose(item: dict[str, Any]) -> str:
    """Extract canonical prose fields of a harvested data record."""
    parts = [
        str(item.get("title") or "").strip(),
        str(item.get("hypothesis") or "").strip(),
        str(item.get("mechanism") or "").strip(),
        str(item.get("falsifiable_test") or "").strip(),
        str(item.get("failure_boundary") or "").strip(),
    ]
    return " | ".join(p for p in parts if p)


def verify_and_score_harvest_item(
    item: dict[str, Any],
    *,
    archive_blob: bytes,
    archive_shingles: list[frozenset[str]],
    catalyst: dict[str, Any],
    seen_axes: Counter[str],
    seen_causal_sigs: set[str] | None = None,
) -> HarvestVerification:
    """Verify executable coherence + causal-structure novelty + anti-gibberish + conditional zlib novelty."""
    reasons: list[str] = []
    if not isinstance(item, dict):
        return HarvestVerification(False, ("item_not_dict",), 0.0, 0, 0.0, 0.0, 1.0, "", 0.0)

    prose = render_harvest_prose(item)
    nl_ok, h_char, nl_reasons = natural_language_check(prose)
    reasons.extend(nl_reasons)

    # Hard executable witness gate: prevents random fluent prose without verifiable structure.
    inv_expr = str(item.get("invariant_expr") or "").strip()
    w_pass = item.get("witness_pass")
    w_fail = item.get("witness_fail")
    causal_sig = ""
    single_prereq_flip = False
    if not inv_expr or not isinstance(w_pass, dict) or not isinstance(w_fail, dict):
        reasons.append("missing_executable_invariant_witnesses")
    else:
        vp, ep = eval_safe_bool(inv_expr, w_pass)
        vf, ef = eval_safe_bool(inv_expr, w_fail)
        if ep is not None or ef is not None:
            reasons.append(f"invariant_eval_failed:{ep or ef}")
        elif vp is not True or vf is not False:
            reasons.append("invariant_witnesses_do_not_separate")
        else:
            causal_sig = causal_structure_signature(inv_expr)
            if set(w_pass) == set(w_fail):
                diffs = [k for k in w_pass if w_pass[k] != w_fail[k]]
                single_prereq_flip = len(diffs) == 1
            if seen_causal_sigs is not None and causal_sig in seen_causal_sigs:
                reasons.append("duplicate_causal_structure")

    # Anti-cliché check against catalyst's forbidden clichés.
    prose_low = prose.lower()
    for cliche in catalyst.get("forbidden_cliches") or ():
        cl = str(cliche).strip().lower()
        if cl and cl in prose_low:
            reasons.append(f"forbidden_cliche:{cl}")

    # Shingle echo & near-duplicate check against catalyst + reference archive + episode archive.
    sh = word_shingles(prose, 3)
    cat_sh = word_shingles(str(catalyst.get("prompt_seed") or ""), 3)
    max_sim = jaccard(sh, cat_sh)
    if max_sim >= 0.40:
        reasons.append("echoes_catalyst_prompt")
    for prev_sh in archive_shingles:
        sim = jaccard(sh, prev_sh)
        if sim > max_sim:
            max_sim = sim
    if max_sim >= 0.42:
        reasons.append("near_duplicate_of_archive")

    delta_bytes, novelty_ratio = conditional_zlib_gain(archive_blob, prose)
    if novelty_ratio < 0.35:
        reasons.append("low_conditional_compression_novelty")

    lex_div = round(distinct_ngram_ratio(prose, 3), 4)
    axis_tag = str(item.get("novelty_axis") or "general").strip().lower()[:40]

    # Axis diversity factor: rewards exploring orthogonal axes instead of hammering one angle.
    prior_axis_hits = seen_axes.get(axis_tag, 0)
    axis_bonus = 1.0 / (1.0 + 0.35 * prior_axis_hits)

    # Reward well-calibrated natural-language entropy centered around ~4.25 bits/char.
    entropy_quality = max(0.5, 1.0 - abs(h_char - 4.25) / 2.0)
    flip_mult = 1.12 if single_prereq_flip else 0.92

    verified = nl_ok and len(reasons) == 0
    effective_bits = (
        round(delta_bytes * 8.0 * novelty_ratio * lex_div * axis_bonus * entropy_quality * flip_mult, 2)
        if verified
        else 0.0
    )

    return HarvestVerification(
        verified=verified,
        reasons=tuple(sorted(set(reasons))),
        char_entropy=h_char,
        conditional_zlib_bytes=delta_bytes,
        novelty_ratio=novelty_ratio,
        lexical_diversity=lex_div,
        max_archive_similarity=round(max_sim, 4),
        axis_tag=axis_tag,
        effective_bits=effective_bits,
        causal_structure_sig=causal_sig,
        single_prereq_flip=single_prereq_flip,
    )
