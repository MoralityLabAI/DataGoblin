"""Exact finite Omega-zeta priors, framing-collapse diagnostics, and TGR-OMEGA-13 multi-wave controller.

Ports the exact mathematical machinery from `patrickdugan/TranscendgramReals` branch
`codex/dg-omega-13` (`ef62882bc4e02f4e8a62c66378e744f2083ef0c2`, building on TGR-OMEGA-01..12
`a91e65f0` and TGR-OMEGA-13 `903b1175` / `c53832c8`):
  1. Exact rational (`fractions.Fraction`) finite Omega (`2^{-|p|}`) and Calude-Stay zeta
     (`1 / (2^{|p|} + value(p))`) priors with 96-bit fixed-point outward enclosures.
  2. Dual coding-family sensitivity check:
       - Framed empirical code (`2-bit tag + 32-bit BE len + zlib_9`) matching NB43-OMEGA-01 & TGR-OMEGA-13
       - Payload-leading prefix-free code (raw deflate stream + lossless HDLC bit-stuffing & `01111110`
         delimiter, provably prefix-free with semantic payload at bit 0) to test whether stripping the
         constant 34-bit header materially separates Omega and zeta.
  3. Sharp multiplicative-box + TV event bounds (`box`), per-class recoding semantic exposure intervals
     (`coverage_interval`), worst-case `robust_rank = min(rank_omega, rank_zeta)`, and exact verification
     of TGR-OMEGA-13's 4-code reversal & finite-horizon adaptive refresh witnesses.
  4. TGR-OMEGA-13 / DG-OMEGA-13 4-wave deficit-aware controller (`static_omega_4w`,
     `frozen_deficit_omega_zeta`, `sequential_adaptive_omega_zeta`) with Laplace-smoothed deficits,
     per-wave skill floors, floor-reserve protection, no within-half repeats, integer bitset knapsack
     budget closure, deterministic digest interleaving, and lineage-chained dev-update validation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
import zlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

# Pinned upstream TranscendgramReals provenance (codex/dg-omega-13)
TGR_UPSTREAM_REPO = "https://github.com/patrickdugan/TranscendgramReals"
TGR_OMEGA_12_BANK_COMMIT = "a91e65f0f2e017a5196d2a068734159d4a43986e"
TGR_OMEGA_13_CONTROLLER_COMMIT = "903b1175fd553580ff6a0a68bf268f4d58357a49"
TGR_OMEGA_13_DOCS_COMMIT = "c53832c82af423c25d460181ba5d585c01676d54"
DG_OMEGA_13_HEAD_COMMIT = "ef62882bc4e02f4e8a62c66378e744f2083ef0c2"

POLICY_STATIC_OMEGA_4W = "static_omega_4w"
POLICY_FROZEN_DEFICIT = "frozen_deficit_omega_zeta"
POLICY_SEQUENTIAL_ADAPTIVE = "sequential_adaptive_omega_zeta"
ALL_TGR13_POLICIES: tuple[str, ...] = (
    POLICY_STATIC_OMEGA_4W,
    POLICY_FROZEN_DEFICIT,
    POLICY_SEQUENTIAL_ADAPTIVE,
)

# Observable 9-skill partition (3 replay + 6 task) for per-wave exposure floors.
# Every skill is strictly observable from input structure (zero gold-label access).
DEFAULT_WAVE_FLOORS: dict[str, int] = {
    "replay_curation": 8000,
    "replay_etiquette": 6000,
    "replay_constitution": 6000,
    "task_cur_prim": 4000,
    "task_cur_comp": 6000,
    "task_etq_prim": 4000,
    "task_etq_comp": 6000,
    "task_con_prim": 4000,
    "task_con_comp": 6000,
}
DEFAULT_WAVE_CAPS: tuple[int, int] = (45000, 30000)  # (task_tokens, replay_tokens) per wave -> 75k/wave, 300k/4w


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def short_key(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))[:24]


# ---------------------------------------------------------------------------
# 1. Framed vs. Payload-Leading Prefix-Free Codes & Exact Zeta/Omega Ratios
# ---------------------------------------------------------------------------


def encode_framed_zlib9_bits(payload_bytes: bytes) -> str:
    """Empirical NB43-OMEGA-01 / TGR-OMEGA-13 framed code: 2-bit tag '01' + 32-bit BE len + zlib_9."""
    comp = zlib.compress(payload_bytes, level=9)
    header = struct.pack(">I", len(comp))
    bits = "01" + "".join(f"{b:08b}" for b in header + comp)
    return bits


def decode_framed_zlib9_bits(bits: str) -> bytes:
    require(bits.startswith("01") and len(bits) >= 34 and (len(bits) - 2) % 8 == 0, "invalid framed code")
    body = bytes(int(bits[i : i + 8], 2) for i in range(2, len(bits), 8))
    n_bytes = struct.unpack(">I", body[:4])[0]
    require(len(body) - 4 == n_bytes, "framed length mismatch")
    return zlib.decompress(body[4:])


def _raw_deflate_bytes(payload_bytes: bytes) -> bytes:
    """Raw RFC-1951 deflate stream (wbits=-15): strips constant 2-byte zlib header (0x78 0xDA)."""
    co = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
    return co.compress(payload_bytes) + co.flush()


def _raw_inflate_bytes(comp: bytes) -> bytes:
    return zlib.decompress(comp, wbits=-15)


def hdlc_bit_stuff(raw_bits: str) -> str:
    """Lossless HDLC bit-stuffing terminated by unique flag `01111110` (provably prefix-free!).

    Inserts a `0` immediately after any run of five consecutive `1`s in the payload, then appends
    `01111110`. Because six consecutive `1`s can NEVER appear before the terminal flag, no codeword
    can ever be a prefix of another codeword, AND bit 0 of the codeword is bit 0 of the payload!
    """
    out: list[str] = []
    ones = 0
    for ch in raw_bits:
        out.append(ch)
        if ch == "1":
            ones += 1
            if ones == 5:
                out.append("0")
                ones = 0
        else:
            ones = 0
    out.append("01111110")
    return "".join(out)


def hdlc_bit_unstuff(stuffed_bits: str) -> str:
    require(stuffed_bits.endswith("01111110"), "missing HDLC prefix-free terminator")
    body = stuffed_bits[:-8]
    out: list[str] = []
    ones = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        out.append(ch)
        if ch == "1":
            ones += 1
            if ones == 5:
                require(i + 1 < n and body[i + 1] == "0", "corrupt HDLC bit-stuffing")
                i += 1  # skip stuffed zero
                ones = 0
        else:
            ones = 0
        i += 1
    return "".join(out)


def encode_payload_leading_prefix_bits(payload_bytes: bytes) -> str:
    """Payload-leading prefix-free code: raw deflate bitstream + HDLC bit-stuffing terminator."""
    raw_comp = _raw_deflate_bytes(payload_bytes)
    raw_bits = "".join(f"{b:08b}" for b in raw_comp)
    return hdlc_bit_stuff(raw_bits)


def decode_payload_leading_prefix_bits(bits: str) -> bytes:
    raw_bits = hdlc_bit_unstuff(bits)
    require(len(raw_bits) % 8 == 0, "unaligned payload-leading stream")
    comp = bytes(int(raw_bits[i : i + 8], 2) for i in range(0, len(raw_bits), 8))
    return _raw_inflate_bytes(comp)


def verify_prefix_free_codes(bitstrings: Sequence[str]) -> bool:
    """Verify exact prefix-freeness via sorted adjacent-prefix check (`tgr13_priors.py`)."""
    uniq = sorted(set(bitstrings))
    if not uniq:
        return False
    return not any(b.startswith(a) for a, b in itertools.pairwise(uniq))


def zeta_omega_ratio_96(bits: str) -> int:
    """Compute exact lower 96-bit fixed-point enclosure of r_p = z_p / omega_p = 2^L / (2^L + value(p)).

    Matches `tgr13_controller.masses()` where exact ratio r_p lies in [ratio / 2^96, (ratio + 1) / 2^96].
    """
    n_bits = len(bits)
    require(n_bits > 0 and set(bits) <= {"0", "1"}, "invalid bitstring")
    # For very long bitstrings (> 128 bits), value(p) / 2^L is determined to > 128 bits by the
    # leading 128 bits! Using exact full-length integer arithmetic in Python is still <0.1ms per code
    # for ~2,500-bit strings, so we compute the EXACT integer floor without truncation!
    two_l = 1 << n_bits
    val = int(bits, 2)
    return (two_l << 96) // (two_l + val)


def exact_omega_zeta_masses(
    class_code_rows: Sequence[tuple[str, str, int, int]],
) -> dict[str, tuple[Fraction, Fraction, Fraction]]:
    """Exact rational per-class Omega mean and outward 96-bit zeta enclosures (`tgr13_controller.masses`).

    Each row is `(class_id, code_key, bit_length, ratio_96)` where `ratio_96 = floor(2^96 * z_p / omega_p)`.
    Deduplicates identical `code_key` within each class, then computes exact arbitrary-precision
    normalized distributions: `class_id -> (omega_exact, zeta_lo, zeta_hi)`.
    """
    require(len(class_code_rows) > 0, "empty support")
    classes: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
    shift = max(bits for _, _, bits, _ in class_code_rows)
    for cls, code_key, bits, ratio_96 in class_code_rows:
        classes[cls][code_key] = (1 << (shift - bits), ratio_96)

    weights: dict[str, tuple[Fraction, Fraction, Fraction]] = {}
    for cls, codes in classes.items():
        n_c = len(codes)
        total_w = sum(w for w, _ in codes.values())
        sum_lo = sum(w * r for w, r in codes.values())
        # Upper enclosure uses (r + 1) for every distinct code in the class
        weights[cls] = (
            Fraction(total_w, n_c),
            Fraction(sum_lo, n_c),
            Fraction(sum_lo + total_w, n_c),
        )

    tot_o = sum((w[0] for w in weights.values()), Fraction(0))
    tot_lo = sum((w[1] for w in weights.values()), Fraction(0))
    tot_hi = sum((w[2] for w in weights.values()), Fraction(0))
    require(tot_o > 0 and tot_lo > 0 and tot_hi > 0, "degenerate weights")
    # Outward normalization: zeta_c in [w_lo / tot_hi, w_hi / tot_lo]
    return {cls: (o / tot_o, lo / tot_hi, hi / tot_lo) for cls, (o, lo, hi) in weights.items()}


def robust_rank_from_masses(
    masses: Mapping[str, tuple[Fraction, Fraction, Fraction]],
) -> dict[str, Fraction]:
    """Exact TGR-OMEGA-13 worst-case class rank across Omega and zeta (`tgr13_controller.robust_rank`)."""
    ranks: list[dict[str, Fraction]] = []
    for idx in (0, 1):  # 0 = exact Omega, 1 = lower zeta enclosure
        vals = sorted({row[idx] for row in masses.values()})
        denom = max(1, len(vals) - 1)
        table = {v: Fraction(i, denom) for i, v in enumerate(vals)}
        ranks.append({k: table[row[idx]] for k, row in masses.items()})
    return {k: min(ranks[0][k], ranks[1][k]) for k in masses}


def box_interval(p: Fraction, ratio: Fraction, tv: Fraction) -> tuple[Fraction, Fraction]:
    """Sharp event band under multiplicative factor box D=ratio followed by free TV shift (`tgr13_priors.box`)."""
    require(0 <= p <= 1 and ratio >= 1 and 0 <= tv <= 1, "bad ambiguity set")
    lo = max(Fraction(0), p / (p + ratio * (1 - p)) - tv)
    hi = min(Fraction(1), p * ratio / (1 - p + p * ratio) + tv)
    return lo, hi


def coverage_interval(
    masses: Mapping[str, tuple[Fraction, Fraction, Fraction]],
    covered_classes: set[str],
    possible_classes: set[str],
    *,
    overhead_bits: int = 1,
    tv_radius: Fraction = Fraction(1, 32),
) -> tuple[float, float]:
    """Outward semantic exposure probability band under class-weight factor box [2^-h, 2^h] + TV."""
    lo_raw = min(sum((masses[k][j] for k in covered_classes if k in masses), Fraction(0)) for j in (0, 1))
    hi_raw = min(
        Fraction(1),
        max(sum((masses[k][j] for k in possible_classes if k in masses), Fraction(0)) for j in (0, 2)),
    )
    ratio = Fraction(1 << (2 * overhead_bits))
    lo = box_interval(lo_raw, ratio, tv_radius)[0] if covered_classes else Fraction(0)
    hi = box_interval(hi_raw, ratio, tv_radius)[1] if possible_classes else Fraction(0)
    scale = 10**12
    lo_out = Fraction(int(lo * scale), scale)
    hi_out = Fraction(-(-hi * scale // 1), scale)
    return float(lo_out), float(hi_out)


def prior_tv_diagnostics(
    masses: Mapping[str, tuple[Fraction, Fraction, Fraction]],
) -> dict[str, Any]:
    """Exact outward TV(Omega, zeta) enclosure and top-class concentration (`tgr13.prior_diagnostics`)."""
    top_cls = max(masses, key=lambda k: masses[k][0])
    low = sum((max(Fraction(0), lo - o, o - hi) for o, lo, hi in masses.values()), Fraction(0)) / 2
    high = sum((max(abs(o - lo), abs(o - hi)) for o, lo, hi in masses.values()), Fraction(0)) / 2
    # Also compute rank correlation / inversions between Omega and lower-zeta
    keys = sorted(masses)
    o_order = sorted(keys, key=lambda k: (masses[k][0], k))
    z_order = sorted(keys, key=lambda k: (masses[k][1], k))
    o_pos = {k: i for i, k in enumerate(o_order)}
    z_pos = {k: i for i, k in enumerate(z_order)}
    rank_flips = sum(
        1
        for i in range(len(keys))
        for j in range(i + 1, len(keys))
        if (o_pos[keys[i]] < o_pos[keys[j]]) != (z_pos[keys[i]] < z_pos[keys[j]])
    )
    total_pairs = len(keys) * (len(keys) - 1) // 2
    tv_supremum = 3.0 - 2.0 * math.sqrt(2.0)
    return {
        "n_classes": len(masses),
        "tv_lo": float(low),
        "tv_hi": float(high),
        "tv_universal_supremum": round(tv_supremum, 12),
        "below_universal_supremum": bool(float(high) <= tv_supremum + 1e-12),
        "largest_class": top_cls,
        "largest_class_omega_share": float(masses[top_cls][0]),
        "largest_class_zeta_lo": float(masses[top_cls][1]),
        "largest_class_zeta_hi": float(masses[top_cls][2]),
        "pairwise_rank_flips": rank_flips,
        "total_class_pairs": total_pairs,
        "rank_flip_frac": round(rank_flips / max(1, total_pairs), 6),
    }


# ---------------------------------------------------------------------------
# 2. Exact TGR-OMEGA-13 Theorem Fixture Verification (Offline Self-Check)
# ---------------------------------------------------------------------------


def _fixture_prior(programs: Sequence[tuple[str, str]], *, zeta: bool, mean: bool) -> dict[str, Fraction]:
    uniq: dict[str, str] = {}
    for code, lbl in programs:
        require(set(code) <= {"0", "1"} and uniq.setdefault(code, lbl) == lbl, "invalid fixture code")
    order = sorted(uniq)
    require(
        bool(order) and not any(b.startswith(a) for a, b in itertools.pairwise(order)),
        "non-prefix-free fixture",
    )
    by_cls: dict[str, list[Fraction]] = defaultdict(list)
    for p, s in uniq.items():
        by_cls[s].append(Fraction(1, int("1" + p, 2) if zeta else (1 << len(p))))
    raw = {s: sum(ws, Fraction(0)) / (len(ws) if mean else 1) for s, ws in by_cls.items()}
    tot = sum(raw.values(), Fraction(0))
    return {s: w / tot for s, w in raw.items()}


def _minimax_binary_sensor(n_steps: int, low: Fraction, high: Fraction, noise: Fraction) -> dict[str, Any]:
    p_star = max(low, min(high, Fraction(1, 2)))
    policy: dict[tuple[int, int], Fraction] = {}
    for i in range(n_steps):
        for j in range(i + 1):
            odds = p_star * (1 - noise) ** j * noise ** (i - j) - (1 - p_star) * noise**j * (1 - noise) ** (i - j)
            policy[(i, j)] = Fraction(1, 2) if odds == 0 else Fraction(int(odds > 0))
    scores = [Fraction(0), Fraction(0)]
    for (i, j), choose in policy.items():
        for state, prob in enumerate((noise, 1 - noise)):
            mass = Fraction(math.comb(i, j)) * (prob**j) * ((1 - prob) ** (i - j))
            scores[state] += mass * (choose if state else (1 - choose)) / n_steps
    val = min((1 - v) * scores[0] + v * scores[1] for v in (low, high))
    require(val == (1 - p_star) * scores[0] + p_star * scores[1], "minimax saddle violated")
    return {"value": float(val), "value_exact": f"{val.numerator}/{val.denominator}", "least_favorable": float(p_star)}


def blind_price_recurrence(n_uses: int, k_draws: int, t_price: float) -> float:
    """Exact TGR-OMEGA-13 §4 blind-outcome recurrence (`tgr13_horizons.blind_price`)."""
    require(1 <= k_draws <= n_uses and t_price > 0.0, "invalid blind_price args")

    def val(d: float) -> float:
        return -math.log2(0.6 + 0.4 * (2.0 ** (-t_price * d)))

    old = {i: val(float(i)) for i in range(1, n_uses + 1)}
    for j in range(2, k_draws + 1):
        new: dict[int, float] = {}
        for count in range(j, n_uses + 1):
            best = val(float(count - j + 1)) + old[j - 1]
            for i in range(j - 1, count - 1):
                slope = min(0.4, max(0.0, (old[i + 1] - old[i]) / t_price))
                target = math.log2(2.0 * (1.0 - slope) / (3.0 * slope)) / t_price if slope > 0.0 else float(count)
                s = min(float(count - i), max(float(count - i - 1), target))
                best = max(best, val(s) + old[i] + (count - i - s) * (old[i + 1] - old[i]))
            new[count] = best
        old = new
    return old[n_uses]


def verify_tgr13_theory_fixtures() -> dict[str, Any]:
    """Verify exact TGR-OMEGA-13 reversal, minimax sensor, and blind-horizon identities."""
    base = ["0000", "00010", "1110", "1111"]
    arms = [base, [*base, "1101"], ["00000", *base[1:]], [*base, "0011"]]
    table = []
    for words in arms:
        progs = [(p, "A" if p[0] == "1" else "C") for p in words]
        table.append(
            {
                "omega": _fixture_prior(progs, zeta=False, mean=True)["C"],
                "zeta": _fixture_prior(progs, zeta=True, mean=True)["C"],
            }
        )
    # Exact reversal on base fixture: p_omega = 3/7 < 1/2 < 11625/19921 = p_zeta
    require(table[0]["omega"] == Fraction(3, 7), "base omega mismatch")
    require(table[0]["zeta"] == Fraction(11625, 19921), "base zeta mismatch")
    require(table[0]["omega"] < Fraction(1, 2) < table[0]["zeta"], "missing omega/zeta reversal")

    pts = [row[k] for row in table for k in ("omega", "zeta")]
    lo = min(pts) - Fraction(1, 32)
    hi = max(pts) + Fraction(1, 32)
    sensor_games = {
        str(e): _minimax_binary_sensor(5, lo, hi, e) for e in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2))
    }

    # Verify TGR-OMEGA-13 §4 blind recurrence: ties on divisible (4,2), strictly beats equal on indivisible (5,2)
    t = 0.7
    g2 = -math.log2(0.6 + 0.4 * (2.0 ** (-t * 2)))
    g3 = -math.log2(0.6 + 0.4 * (2.0 ** (-t * 3)))
    j_4_2 = blind_price_recurrence(4, 2, t)
    j_5_2 = blind_price_recurrence(5, 2, t)
    require(abs(j_4_2 - 2.0 * g2) < 1e-12, "divisible blind tie violated")
    require(j_5_2 > g2 + g3 + 1e-6, "indivisible strict blind gain violated")

    return {
        "reversal_verified": True,
        "base_p_omega": "3/7",
        "base_p_zeta": "11625/19921",
        "sensor_5step_minimax": sensor_games,
        "blind_horizon_check": {
            "t_price": t,
            "divisible_4_2_gap": round(j_4_2 - 2.0 * g2, 12),
            "indivisible_5_2_strict_gain": round(j_5_2 - (g2 + g3), 8),
        },
        "tgr_pins": {
            "repo": TGR_UPSTREAM_REPO,
            "omega12_bank": TGR_OMEGA_12_BANK_COMMIT,
            "omega13_controller": TGR_OMEGA_13_CONTROLLER_COMMIT,
            "omega13_docs": TGR_OMEGA_13_DOCS_COMMIT,
            "dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        },
    }


# ---------------------------------------------------------------------------
# 3. TGR-OMEGA-13 / DG-OMEGA-13 Multi-Wave Deficit-Aware Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TGR13Item:
    """Single verified candidate row for TGR-OMEGA-13 multi-wave planning."""

    index: int
    uid: str
    root: str
    cls: str
    rewrite: str
    skill: str  # 9-skill floor bucket (3 replay + 6 task), strictly observable
    deficit_key: str  # fine-grained observable sub-skill key (like terminal_bash/family)
    is_replay: bool
    is_compound: bool
    cost_tokens: int  # prompt + completion tokens (exact GPU compute budget)
    prompt_tokens: int
    completion_tokens: int  # supervised tokens (n_sup)
    framed_code_key: str
    framed_bits: int
    framed_ratio_96: int
    payload_code_key: str
    payload_bits: int
    payload_ratio_96: int
    credit: int  # 1 for verified DataGoblin task oracle items, 0 for replay anchors
    native_omega_flag: bool  # True if selected in NB43-OMEGA-01's static normalized_omega_rco slate


def laplace_deficit(stats: Mapping[str, tuple[int, int]], skill: str, deficit_key: str) -> Fraction:
    """Exact TGR-OMEGA-13 Laplace-smoothed failure rate: (n - passed + 1) / (n + 2)."""
    if deficit_key in stats and stats[deficit_key][1] > 0:
        passed, n = stats[deficit_key]
    else:
        passed, n = stats.get(skill, (0, 0))
    return Fraction(n - passed + 1, n + 2)


def aggregate_dev_measurements(
    base_dev_events: Sequence[Mapping[str, Any]],
    online_updates: Sequence[Mapping[str, Any]],
    *,
    train_roots: set[str],
    allowed_skills: set[str],
) -> dict[str, tuple[int, int]]:
    """Aggregate verified dev outcomes while fail-closing on root reuse, train overlap, or bad schema."""
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seen_roots: set[str] = set()

    def _consume(ev: Mapping[str, Any], *, require_lineage: bool) -> None:
        require(ev.get("split") == "dev" and ev.get("verified") is True, "unverified or non-dev event")
        require(isinstance(ev.get("passed"), bool), "passed must be bool")
        rk = str(ev.get("root_key", ""))
        require(len(rk) == 24 and all(c in "0123456789abcdef" for c in rk), f"bad root_key: {rk}")
        require(rk not in train_roots, f"train/dev root leak: {rk}")
        require(rk not in seen_roots, f"duplicate dev root_key: {rk}")
        sk = str(ev.get("skill", ""))
        dk = str(ev.get("deficit_key", sk))
        require(sk in allowed_skills, f"unmapped skill: {sk}")
        if require_lineage:
            for hfield in ("adapter_sha256", "parent_sha256", "prefix_sha256"):
                hv = str(ev.get(hfield, ""))
                require(len(hv) == 64 and all(c in "0123456789abcdef" for c in hv), f"bad {hfield}")
        seen_roots.add(rk)
        passed = int(ev["passed"])
        labels = [sk] if dk == sk else [sk, dk]
        for lbl in labels:
            stats[lbl][0] += passed
            stats[lbl][1] += 1

    for ev in base_dev_events:
        _consume(ev, require_lineage=False)
    for ev in online_updates:
        _consume(ev, require_lineage=True)
    return {k: (v[0], v[1]) for k, v in stats.items()}


def exact_tail_knapsack(
    rows: Sequence[TGR13Item],
    candidates: Sequence[int],
    target: int,
    *,
    max_abs_err: int = 1500,
) -> tuple[list[int], int, bool]:
    """Exact integer bitset subset-sum (`tgr13_controller.exact_tail`) with closest-reachable fallback.

    Returns `(selected_indices, budget_err_tokens, exact_zero_closure)`.
    """
    if target <= 0:
        return [], -target, target == 0
    upper = target + max_abs_err
    mask = (1 << (upper + 1)) - 1
    trace: list[tuple[int, int]] = []
    possible = 1
    exact_hit = False
    for idx in candidates:
        c = rows[idx].cost_tokens
        trace.append((idx, possible))
        possible |= (possible << c) & mask
        if (possible >> target) & 1:
            exact_hit = True
            break

    if exact_hit:
        best_t = target
    else:
        best_t = -1
        for delta in range(1, max_abs_err + 1):
            if target - delta >= 0 and ((possible >> (target - delta)) & 1):
                best_t = target - delta
                break
            if target + delta <= upper and ((possible >> (target + delta)) & 1):
                best_t = target + delta
                break
        require(best_t >= 0, f"infeasible knapsack tail target={target} max_abs_err={max_abs_err}")

    rem = best_t
    result: list[int] = []
    for idx, earlier in reversed(trace):
        if not ((earlier >> rem) & 1):
            result.append(idx)
            rem -= rows[idx].cost_tokens
    require(rem == 0, f"broken knapsack backtrace rem={rem}")
    result.reverse()
    return result, best_t - target, best_t == target


class TGR13Controller:
    """Exact port of TGR-OMEGA-13 / DG-OMEGA-13 4-wave scheduling for DataGoblin NB43-OMEGA-ZETA-01."""

    def __init__(
        self,
        items: Sequence[TGR13Item],
        *,
        wave_caps: tuple[int, int] = DEFAULT_WAVE_CAPS,
        wave_floors: Mapping[str, int] = DEFAULT_WAVE_FLOORS,
        use_payload_leading_rank: bool = True,
    ) -> None:
        self.items: tuple[TGR13Item, ...] = tuple(items)
        self.wave_caps = wave_caps
        self.wave_floors = dict(wave_floors)
        self.train_roots = {it.root for it in self.items}
        self.allowed_skills = set(self.wave_floors)
        require({it.skill for it in self.items} == self.allowed_skills, "item skills do not match wave_floors")
        require(len(self.items) == len({it.uid for it in self.items}), "duplicate uids")

        # Exact rational Omega & zeta masses under BOTH framed and payload-leading codings
        self.framed_masses = exact_omega_zeta_masses(
            [(it.cls, it.framed_code_key, it.framed_bits, it.framed_ratio_96) for it in self.items]
        )
        self.payload_masses = exact_omega_zeta_masses(
            [(it.cls, it.payload_code_key, it.payload_bits, it.payload_ratio_96) for it in self.items]
        )
        self.framed_diag = prior_tv_diagnostics(self.framed_masses)
        self.payload_diag = prior_tv_diagnostics(self.payload_masses)

        self.active_masses = self.payload_masses if use_payload_leading_rank else self.framed_masses
        self.robust_rank = robust_rank_from_masses(self.active_masses)

    def score_order(
        self,
        eligible: Sequence[int],
        *,
        policy: str,
        stats: Mapping[str, tuple[int, int]],
        history: Sequence[int],
    ) -> list[int]:
        """Exact `tgr13_controller.priority` scoring for one wave."""
        require(policy in ALL_TGR13_POLICIES, f"unknown policy: {policy}")
        rows = self.items
        if policy == POLICY_STATIC_OMEGA_4W:
            # Control: NB43-OMEGA-01 static normalized-Omega priority + class diminishing returns,
            # ZERO deficit feedback and ZERO zeta rank!
            counts = Counter(rows[i].cls for i in history)
            roots = {rows[i].root for i in history}
            base_ord = sorted(
                eligible,
                key=lambda i: (
                    int(rows[i].native_omega_flag),
                    int(rows[i].is_compound),
                    int(rows[i].root not in roots),
                    -rows[i].cost_tokens,
                    rows[i].uid,
                ),
                reverse=True,
            )
            scores: dict[int, Fraction] = {}
            for i in base_ord:
                r = rows[i]
                bonus = Fraction(1, 2) if r.native_omega_flag else Fraction(0)
                comp_b = Fraction(1, 2) if r.is_compound else Fraction(0)
                scores[i] = (Fraction(1) + bonus + comp_b) * (Fraction(1) + Fraction(4, 1 + counts[r.cls]))
                counts[r.cls] += 1
            return sorted(base_ord, key=lambda i: (-scores[i], rows[i].uid))

        # Exact TGR-OMEGA-13 formula:
        #   score(i) = (1 + 2*d(i) + v/2 + (a+b)/4 + r_{Omega^zeta}/4) * (1 + 4/(1+n_c))
        roots = {rows[i].root for i in history}
        rewrites = {rows[i].rewrite for i in history}
        counts = Counter(rows[i].cls for i in history)

        def _novel(idx: int) -> tuple[bool, bool, bool]:
            r = rows[idx]
            return (r.root not in roots, r.rewrite not in rewrites, bool(r.credit))

        provisional = sorted(
            eligible,
            key=lambda i: (_novel(i), -rows[i].cost_tokens, rows[i].uid),
            reverse=True,
        )
        scores = {}
        for i in provisional:
            r = rows[i]
            a, b, v = _novel(i)
            d = laplace_deficit(stats, r.skill, r.deficit_key)
            rk = self.robust_rank[r.cls]
            signal = Fraction(1) + 2 * d + Fraction(int(v), 2) + Fraction(int(a) + int(b), 4) + rk / 4
            scores[i] = signal * (Fraction(1) + Fraction(4, 1 + counts[r.cls]))
            counts[r.cls] += 1
            roots.add(r.root)
            rewrites.add(r.rewrite)
        return sorted(provisional, key=lambda i: (-scores[i], rows[i].uid))

    def allocate_wave(
        self,
        order: Sequence[int],
        *,
        reserve_for_next_wave: bool,
    ) -> tuple[list[int], dict[str, Any]]:
        """Exact `tgr13_controller.allocate`: skill floors + floor reserve + knapsack closure + digest interleave."""
        rows = self.items
        by_skill: dict[str, list[int]] = defaultdict(list)
        for i in order:
            by_skill[rows[i].skill].append(i)

        chosen: list[int] = []
        room: dict[str, int] = {}
        for skill, floor_tok in self.wave_floors.items():
            seq = by_skill[skill]
            cost = 0
            for i in seq:
                chosen.append(i)
                cost += rows[i].cost_tokens
                if cost >= floor_tok:
                    break
            require(cost >= floor_tok, f"infeasible floor for {skill}: got {cost} < {floor_tok}")
            avail = sum(rows[i].cost_tokens for i in seq) - cost
            if reserve_for_next_wave:
                max_item = max(rows[i].cost_tokens for i in seq)
                avail -= floor_tok + max_item
            require(avail >= 0, f"insufficient next-wave floor reserve for {skill}: avail={avail}")
            room[skill] = avail

        required = set(chosen)
        closure_meta: dict[str, Any] = {}
        for is_rep_int, target in enumerate(self.wave_caps):
            is_rep = bool(is_rep_int)
            lane = "replay" if is_rep else "task"
            floor_used = sum(rows[i].cost_tokens for i in chosen if rows[i].is_replay == is_rep)
            left = target - floor_used
            require(left >= 0, f"floor overshoot on {lane}: floor_used={floor_used} > target={target}")
            candidates: list[int] = []
            for i in order:
                r = rows[i]
                if i in required or r.is_replay != is_rep or r.cost_tokens > room[r.skill]:
                    continue
                candidates.append(i)
                room[r.skill] -= r.cost_tokens

            # Greedy prefix down to knapsack tail window, then integer bitset DP closure
            best_pack: tuple[list[int], int, bool] | None = None
            for tail_window in (8000, 14000, 22000, target):
                used: list[int] = []
                rem = left
                for i in candidates:
                    if rem - rows[i].cost_tokens < tail_window:
                        break
                    used.append(i)
                    rem -= rows[i].cost_tokens
                try:
                    tail, err, exact_zero = exact_tail_knapsack(rows, candidates[len(used) :], rem)
                except ValueError:
                    continue
                cand_pack = (used + tail, err, exact_zero)
                if best_pack is None or abs(err) < abs(best_pack[1]):
                    best_pack = cand_pack
                if exact_zero:
                    break
            require(best_pack is not None, f"no budget closure on {lane}")
            assert best_pack is not None
            chosen.extend(best_pack[0])
            closure_meta[lane] = {
                "target_tokens": target,
                "actual_tokens": target + best_pack[1],
                "budget_err_tokens": best_pack[1],
                "exact_zero_closure": best_pack[2],
            }

        # Deterministic digest interleaving (`tgr13_controller.py:513`) prevents continuous skill runs
        interleaved = sorted(chosen, key=lambda i: sha256_hex(("TGR13/order/" + rows[i].uid).encode("utf-8")))
        return interleaved, closure_meta

    def plan_next_wave(
        self,
        *,
        wave_idx: int,
        policy: str,
        prev_waves: Sequence[Sequence[int]],
        base_dev_events: Sequence[Mapping[str, Any]],
        online_updates: Sequence[Mapping[str, Any]],
        frozen_order: Sequence[int] | None = None,
        initial_parent_sha256: str = "",
    ) -> tuple[list[int], dict[str, Any]]:
        """Plan wave `wave_idx` (0..3) enforcing exact TGR-OMEGA-13 lineage, rotation, and floors."""
        require(0 <= wave_idx <= 3 and len(prev_waves) == wave_idx, "invalid wave_idx")
        # Validate lineage on any updates targeting this wave boundary
        if policy == POLICY_SEQUENTIAL_ADAPTIVE and wave_idx > 0:
            # Verify every wave boundary 1..wave_idx has intact prefix & parent hash chaining
            cur_parent = initial_parent_sha256
            for boundary in range(1, wave_idx + 1):
                b_events = [u for u in online_updates if u.get("after_wave") == boundary]
                if not b_events:
                    continue
                expected_prefix = sha256_hex(canonical_bytes([list(w) for w in prev_waves[:boundary]]))
                child = str(b_events[0]["adapter_sha256"])
                for ev in b_events:
                    require(ev.get("prefix_sha256") == expected_prefix, f"prefix_sha256 mismatch at wave {boundary}")
                    require(ev.get("parent_sha256") == cur_parent, f"parent_sha256 mismatch at wave {boundary}")
                    require(ev.get("adapter_sha256") == child, f"mixed adapter_sha256 at wave {boundary}")
                cur_parent = child

        active_updates = [u for u in online_updates if int(u.get("after_wave", 99)) <= wave_idx]
        stats = aggregate_dev_measurements(
            base_dev_events,
            active_updates if policy == POLICY_SEQUENTIAL_ADAPTIVE else (),
            train_roots=self.train_roots,
            allowed_skills=self.allowed_skills,
        )
        history = [idx for w in prev_waves for idx in w]
        exclude = set(prev_waves[-1]) if (wave_idx % 2 == 1) else set()
        eligible = [i for i in range(len(self.items)) if i not in exclude]

        if policy == POLICY_FROZEN_DEFICIT and frozen_order is not None:
            order = [i for i in frozen_order if i not in exclude]
        else:
            order = self.score_order(eligible, policy=policy, stats=stats, history=history)

        # Common TGR-OMEGA-13 Half-2 rotation: prioritize unexposed items before repeats
        if wave_idx >= 2:
            exposed = set(history)
            order.sort(key=lambda i: i in exposed)

        slate, closure = self.allocate_wave(order, reserve_for_next_wave=(wave_idx % 2 == 0))
        # Fail-closed post-checks
        require(len(slate) == len(set(slate)), "duplicate item inside wave")
        if wave_idx % 2 == 1:
            require(not (set(slate) & set(prev_waves[-1])), "double spend within 2-wave half")
        by_skill_tok: dict[str, int] = Counter()
        for i in slate:
            by_skill_tok[self.items[i].skill] += self.items[i].cost_tokens
        for sk, fl in self.wave_floors.items():
            require(by_skill_tok[sk] >= fl, f"wave {wave_idx + 1} violated floor on {sk}")

        meta = {
            "wave": wave_idx + 1,
            "policy": policy,
            "n_items": len(slate),
            "total_tokens": sum(self.items[i].cost_tokens for i in slate),
            "prompt_tokens": sum(self.items[i].prompt_tokens for i in slate),
            "completion_tokens": sum(self.items[i].completion_tokens for i in slate),
            "replay_tokens": sum(self.items[i].cost_tokens for i in slate if self.items[i].is_replay),
            "task_tokens": sum(self.items[i].cost_tokens for i in slate if not self.items[i].is_replay),
            "n_compound_items": sum(1 for i in slate if self.items[i].is_compound),
            "n_distinct_classes": len({self.items[i].cls for i in slate}),
            "n_distinct_task_classes": len({self.items[i].cls for i in slate if not self.items[i].is_replay}),
            "by_skill_tokens": dict(sorted(by_skill_tok.items())),
            "closure": closure,
            "deficits_used": {
                k: round(float(Fraction(n - p + 1, n + 2)), 4) for k, (p, n) in sorted(stats.items())
            },
            "slate_sha256": sha256_hex(canonical_bytes(slate)),
        }
        return slate, meta

    def plan_all_four_waves(
        self,
        *,
        policy: str,
        base_dev_events: Sequence[Mapping[str, Any]],
        online_updates: Sequence[Mapping[str, Any]] = (),
        initial_parent_sha256: str = "",
    ) -> tuple[list[list[int]], list[dict[str, Any]], dict[str, Any]]:
        """Plan all 4 waves and return `(waves, wave_metas, exposure_summary)`."""
        base_stats = aggregate_dev_measurements(
            base_dev_events, (), train_roots=self.train_roots, allowed_skills=self.allowed_skills
        )
        frozen_order = (
            self.score_order(range(len(self.items)), policy=POLICY_FROZEN_DEFICIT, stats=base_stats, history=[])
            if policy == POLICY_FROZEN_DEFICIT
            else None
        )
        waves: list[list[int]] = []
        metas: list[dict[str, Any]] = []
        for t in range(4):
            slate, meta = self.plan_next_wave(
                wave_idx=t,
                policy=policy,
                prev_waves=waves,
                base_dev_events=base_dev_events,
                online_updates=online_updates,
                frozen_order=frozen_order,
                initial_parent_sha256=initial_parent_sha256,
            )
            waves.append(slate)
            metas.append(meta)
        return waves, metas, self.evaluate_waves_exposure(waves)

    def evaluate_waves_exposure(self, waves: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Compute exact TGR-OMEGA-13 cumulative root/class/semantic-box exposure metrics."""
        rows = self.items
        task_universe = {r.root for r in rows if not r.is_replay}
        comp_universe = {r.cls for r in rows if r.is_compound}
        seen_roots: set[str] = set()
        seen_task_roots: set[str] = set()
        seen_classes: set[str] = set()
        seen_comp_classes: set[str] = set()
        per_wave = []
        for j, slate in enumerate(waves):
            for i in slate:
                r = rows[i]
                seen_roots.add(r.root)
                seen_classes.add(r.cls)
                if not r.is_replay:
                    seen_task_roots.add(r.root)
                if r.is_compound:
                    seen_comp_classes.add(r.cls)
            sem_box = coverage_interval(self.active_masses, seen_classes, seen_classes)
            per_wave.append(
                {
                    "wave": j + 1,
                    "cum_unique_roots": len(seen_roots),
                    "cum_task_roots": len(seen_task_roots),
                    "cum_task_root_frac": round(len(seen_task_roots) / max(1, len(task_universe)), 4),
                    "cum_classes": len(seen_classes),
                    "cum_compound_classes": len(seen_comp_classes),
                    "cum_compound_class_frac": round(len(seen_comp_classes) / max(1, len(comp_universe)), 4),
                    "semantic_coverage_box": [round(sem_box[0], 6), round(sem_box[1], 6)],
                }
            )
        all_idx = [i for w in waves for i in w]
        return {
            "total_exposures": len(all_idx),
            "unique_items": len(set(all_idx)),
            "total_tokens": sum(rows[i].cost_tokens for i in all_idx),
            "total_replay_tokens": sum(rows[i].cost_tokens for i in all_idx if rows[i].is_replay),
            "total_completion_tokens": sum(rows[i].completion_tokens for i in all_idx),
            "mean_task_root_frac": round(sum(w["cum_task_root_frac"] for w in per_wave) / max(1, len(per_wave)), 4),
            "mean_compound_class_frac": round(
                sum(w["cum_compound_class_frac"] for w in per_wave) / max(1, len(per_wave)), 4
            ),
            "prefix_sha256": [
                sha256_hex(canonical_bytes([list(w) for w in waves[: j + 1]])) for j in range(len(waves))
            ],
            "by_wave": per_wave,
        }
