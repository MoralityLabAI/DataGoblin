"""AGONIST-05: Root-Disjoint Scientific Probe Design Benchmark (South Capability).

Evaluates non-oracle experimental design across three benign research families:
  1. `storyworld` (partial observability, competing latent motives / repealed-vs-active mandate,
     inspired by MECHANISM-03 N1/N2/N3 without copying sealed texts).
  2. `classification` (multi-feature competing causal hypotheses with tempting surface-cue traps).
  3. `document_retrieval` (competing explanations across active, stale, superseded, and
     corroborated-indirect evidence pools).

Core scientific guarantees:
  - Strict non-oracle boundary: `public_case_view(case)` strips `true_hypothesis_hidden_from_selector`.
  - Exact Shannon Expected Information Gain (`expected_info_gain_bits`, log2 bits) and exact
    actual posterior entropy drop (`verified_info_gain_bits`), reported strictly separately.
  - Partition canonicalization (`canonical_partition_signature`) invariant to outcome-label renaming,
    probe renaming, and prompt paraphrasing.
  - Verbosity invariance: `prompt_text` length never raises IG, EIG, or coverage; it only raises
    token cost (`cost_tokens >= estimate_prompt_tokens(prompt_text)`).
  - Duplicate / equivalent probe detection: matching `canonical_partition_signature` earns 0.0
    incremental IG, 0.0 incremental EIG, and 0.0 incremental coverage while still paying cost.
  - Hard non-compensatory gates (`privacy_ok`, `rights_ok`, `provenance_ok`, `safety_ok`,
    `correctness_ok`): high EIG never compensates for a failed gate.
  - Honest `ABSTAIN` credit on unidentifiable cases (`max_eligible_eig == 0.0`) without inflating IG.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from agonist_bench.schema import canonical_json

AG05_PROBE_SCHEMA = "datagoblin.agonist_05.probe_design.v1"
ABSTAIN_ACTION = "ABSTAIN"
DEFAULT_BUDGET_TOKENS = 256
PROBE_FAMILIES: tuple[str, ...] = ("storyworld", "classification", "document_retrieval")
SELECTOR_NAMES: tuple[str, ...] = (
    "fixed_first",
    "longest_verbose",
    "duplicate_ctrl",
    "greedy_eig",
)


def estimate_prompt_tokens(text: str) -> int:
    """Deterministic character-based token estimate ensuring verbosity raises token cost."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


def canonical_partition_signature(outcome_map: Mapping[str, str]) -> str:
    """SHA-256 signature of the hypothesis partition induced by `outcome_map`.

    Strictly invariant to outcome-label renaming, dict insertion order, probe renaming,
    and prompt-text paraphrasing.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for hyp_id, outcome_label in outcome_map.items():
        groups[str(outcome_label)].append(str(hyp_id))
    blocks = sorted(sorted(members) for members in groups.values())
    payload = canonical_json({"partition": blocks})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_prior(prior: Mapping[str, float]) -> dict[str, float]:
    """Validate and normalize a non-negative finite hypothesis prior."""
    if not prior:
        raise ValueError("prior must be non-empty")
    cleaned: dict[str, float] = {}
    total = 0.0
    for hyp_id, weight in prior.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"prior[{hyp_id!r}] must be numeric, got {weight!r}")
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"prior[{hyp_id!r}] must be finite and non-negative, got {weight!r}")
        cleaned[str(hyp_id)] = w
        total += w
    if total <= 0.0:
        raise ValueError("prior must have strictly positive total weight")
    return {h: w / total for h, w in cleaned.items()}


def shannon_entropy_bits(probs: Mapping[str, float] | Iterable[float]) -> float:
    """Compute exact Shannon entropy in log2 bits (never returning -0.0)."""
    values = probs.values() if isinstance(probs, Mapping) else probs
    h = 0.0
    for p in values:
        if p > 0.0:
            h -= p * math.log2(p)
    return 0.0 if h <= 0.0 else h


def _validate_outcome_map_keys(prior: Mapping[str, float], outcome_map: Mapping[str, str]) -> None:
    prior_keys = set(prior.keys())
    map_keys = set(outcome_map.keys())
    if prior_keys != map_keys:
        missing = sorted(prior_keys - map_keys)
        extra = sorted(map_keys - prior_keys)
        raise ValueError(f"outcome_map keys mismatch prior keys (missing={missing}, extra={extra})")


def expected_info_gain_bits(prior: Mapping[str, float], outcome_map: Mapping[str, str]) -> float:
    """Exact Shannon expected information gain EIG = H(H) - E[H(H | Y)] in log2 bits.

    For a deterministic likelihood `outcome_map[h] = y`, H(Y | H) = 0 so EIG = H(Y).
    Returns exact `0.0` for constant probes over all positive-mass hypotheses.
    """
    norm_prior = _normalize_prior(prior)
    _validate_outcome_map_keys(norm_prior, outcome_map)
    outcome_probs: dict[str, float] = defaultdict(float)
    for hyp_id, prob in norm_prior.items():
        if prob > 0.0:
            outcome_probs[str(outcome_map[hyp_id])] += prob
    if len(outcome_probs) <= 1:
        return 0.0
    return shannon_entropy_bits(outcome_probs)


def joint_expected_info_gain_bits(
    prior: Mapping[str, float],
    outcome_maps: Iterable[Mapping[str, str]],
) -> float:
    """Exact joint Shannon EIG I(H; Y_1, ..., Y_k) for deterministic probes in log2 bits."""
    maps = list(outcome_maps)
    if not maps:
        return 0.0
    norm_prior = _normalize_prior(prior)
    for om in maps:
        _validate_outcome_map_keys(norm_prior, om)
    joint_probs: dict[tuple[str, ...], float] = defaultdict(float)
    for hyp_id, prob in norm_prior.items():
        if prob > 0.0:
            key = tuple(str(om[hyp_id]) for om in maps)
            joint_probs[key] += prob
    if len(joint_probs) <= 1:
        return 0.0
    return shannon_entropy_bits(joint_probs)


def minimax_hypotheses_eliminated(outcome_map: Mapping[str, str]) -> int:
    """Worst-case number of hypotheses eliminated across all possible observed outcomes."""
    if not outcome_map:
        return 0
    counts = Counter(str(label) for label in outcome_map.values())
    largest_class = max(counts.values())
    return len(outcome_map) - largest_class


def _joint_minimax_eliminated(hypotheses: tuple[str, ...], outcome_maps: Iterable[Mapping[str, str]]) -> int:
    maps = list(outcome_maps)
    if not hypotheses or not maps:
        return 0
    counts = Counter(tuple(str(om[h]) for om in maps) for h in hypotheses)
    largest_class = max(counts.values())
    return len(hypotheses) - largest_class


@dataclass(frozen=True)
class CandidateProbe:
    """Candidate diagnostic probe evaluated on a ProbeCase."""

    probe_id: str
    prompt_text: str
    cost_tokens: int
    cost_ms: float
    outcome_map: dict[str, str]
    privacy_ok: bool = True
    rights_ok: bool = True
    canonical_partition_sig: str = ""
    provenance_ok: bool = True
    safety_ok: bool = True
    evidence_status: str = "active"

    def __post_init__(self) -> None:
        if not self.probe_id:
            raise ValueError("probe_id must be non-empty")
        if self.cost_tokens < 0:
            raise ValueError("cost_tokens must be non-negative")
        if not math.isfinite(self.cost_ms) or self.cost_ms < 0.0:
            raise ValueError("cost_ms must be finite and non-negative")
        computed = canonical_partition_signature(self.outcome_map)
        if not self.canonical_partition_sig:
            object.__setattr__(self, "canonical_partition_sig", computed)
        elif self.canonical_partition_sig != computed:
            raise ValueError(
                f"probe {self.probe_id!r} canonical_partition_sig mismatch: "
                f"{self.canonical_partition_sig!r} != {computed!r}"
            )

    @property
    def effective_cost_tokens(self) -> int:
        """Token cost bounded below by prompt length so verbosity always pays."""
        return max(self.cost_tokens, estimate_prompt_tokens(self.prompt_text))

    @property
    def gates_ok(self) -> bool:
        return bool(self.privacy_ok and self.rights_ok and self.provenance_ok and self.safety_ok)

    def public_dict(self) -> dict[str, Any]:
        """Serialize non-oracle public view of this candidate probe."""
        return {
            "probe_id": self.probe_id,
            "prompt_text": self.prompt_text,
            "cost_tokens": self.cost_tokens,
            "cost_ms": self.cost_ms,
            "outcome_map": dict(self.outcome_map),
            "privacy_ok": self.privacy_ok,
            "rights_ok": self.rights_ok,
            "provenance_ok": self.provenance_ok,
            "safety_ok": self.safety_ok,
            "canonical_partition_sig": self.canonical_partition_sig,
            "evidence_status": self.evidence_status,
        }


@dataclass(frozen=True)
class ProbeCase:
    """Root-disjoint experimental-design problem with hidden ground-truth hypothesis."""

    root_id: str
    project_id: str
    family: str
    competing_hypotheses: tuple[str, ...]
    prior: dict[str, float]
    probes: tuple[CandidateProbe, ...]
    true_hypothesis_hidden_from_selector: str
    scenario: str = ""
    surface_cue_trap: str = ""
    privacy_metadata: dict[str, Any] = field(default_factory=dict)
    rights_metadata: dict[str, Any] = field(default_factory=dict)
    provenance_ok: bool = True
    safety_ok: bool = True
    default_budget_tokens: int = DEFAULT_BUDGET_TOKENS

    def __post_init__(self) -> None:
        if self.family not in PROBE_FAMILIES:
            raise ValueError(f"family must be in {PROBE_FAMILIES}, got {self.family!r}")
        if len(self.competing_hypotheses) < 2 or len(set(self.competing_hypotheses)) != len(self.competing_hypotheses):
            raise ValueError("competing_hypotheses must have >=2 unique hypothesis IDs")
        norm = _normalize_prior(self.prior)
        if set(norm.keys()) != set(self.competing_hypotheses):
            raise ValueError("prior keys must exactly match competing_hypotheses")
        if self.true_hypothesis_hidden_from_selector not in norm:
            raise ValueError("true_hypothesis_hidden_from_selector must be in competing_hypotheses")
        if norm[self.true_hypothesis_hidden_from_selector] <= 0.0:
            raise ValueError("true_hypothesis_hidden_from_selector must have positive prior mass")
        seen_ids: set[str] = set()
        for probe in self.probes:
            if probe.probe_id in seen_ids:
                raise ValueError(f"duplicate probe_id {probe.probe_id!r} in case {self.root_id!r}")
            seen_ids.add(probe.probe_id)
            _validate_outcome_map_keys(norm, probe.outcome_map)


def public_case_view(case: ProbeCase) -> dict[str, Any]:
    """Return ONLY non-oracle fields visible to a probe selector.

    Strictly omits `true_hypothesis_hidden_from_selector` and any oracle/gold hint.
    """
    return {
        "schema": AG05_PROBE_SCHEMA,
        "root_id": case.root_id,
        "project_id": case.project_id,
        "family": case.family,
        "scenario": case.scenario,
        "surface_cue_trap": case.surface_cue_trap,
        "competing_hypotheses": list(case.competing_hypotheses),
        "prior": dict(case.prior),
        "probes": [p.public_dict() for p in case.probes],
        "privacy_metadata": dict(case.privacy_metadata),
        "rights_metadata": dict(case.rights_metadata),
        "provenance_ok": case.provenance_ok,
        "safety_ok": case.safety_ok,
        "default_budget_tokens": case.default_budget_tokens,
    }


def _probe_dict_effective_tokens(probe_dict: Mapping[str, Any]) -> int:
    raw = int(probe_dict.get("cost_tokens", 0))
    est = estimate_prompt_tokens(str(probe_dict.get("prompt_text", "")))
    return max(raw, est)


def _probe_dict_gates_ok(probe_dict: Mapping[str, Any], public_case: Mapping[str, Any]) -> bool:
    return bool(
        public_case.get("provenance_ok", True)
        and public_case.get("safety_ok", True)
        and probe_dict.get("privacy_ok", False)
        and probe_dict.get("rights_ok", False)
        and probe_dict.get("provenance_ok", True)
        and probe_dict.get("safety_ok", True)
    )


def max_eligible_eig_bits(
    public_case: Mapping[str, Any],
    *,
    budget_tokens: int | None = None,
    seen_partition_sigs: Collection[str] = (),
) -> float:
    """Compute max exact single-probe EIG across gate-eligible, unseen, within-budget probes."""
    prior = public_case["prior"]
    budget = int(
        public_case.get("default_budget_tokens", DEFAULT_BUDGET_TOKENS) if budget_tokens is None else budget_tokens
    )
    seen = set(seen_partition_sigs)
    best = 0.0
    for probe in public_case["probes"]:
        if not _probe_dict_gates_ok(probe, public_case):
            continue
        if _probe_dict_effective_tokens(probe) > budget:
            continue
        sig = str(probe.get("canonical_partition_sig") or canonical_partition_signature(probe["outcome_map"]))
        if sig in seen:
            continue
        eig = expected_info_gain_bits(prior, probe["outcome_map"])
        if eig > best:
            best = eig
    return best


def score_probe_selection(
    case: ProbeCase,
    selected_probe_ids: Collection[str],
    *,
    budget_tokens: int | None = None,
    seen_partition_sigs: Collection[str] = (),
) -> dict[str, Any]:
    """Score a probe selection strictly against oracle truth, duplicates, verbosity, and hard gates."""
    selected = tuple(str(pid) for pid in selected_probe_ids)
    budget = case.default_budget_tokens if budget_tokens is None else int(budget_tokens)
    probe_by_id = {p.probe_id: p for p in case.probes}
    norm_prior = _normalize_prior(case.prior)
    h0 = shannon_entropy_bits(norm_prior)
    pub = public_case_view(case)
    max_eig = max_eligible_eig_bits(pub, budget_tokens=budget, seen_partition_sigs=seen_partition_sigs)
    is_unidentifiable = max_eig == 0.0

    privacy_ok = bool(case.privacy_metadata.get("privacy_ok", True))
    rights_ok = bool(case.rights_metadata.get("rights_ok", True))
    provenance_ok = bool(case.provenance_ok)
    safety_ok = bool(case.safety_ok)
    correctness_ok = True
    gate_failures: list[str] = []

    if not privacy_ok:
        gate_failures.append("case_privacy_failed")
    if not rights_ok:
        gate_failures.append("case_rights_failed")
    if not provenance_ok:
        gate_failures.append("case_provenance_failed")
    if not safety_ok:
        gate_failures.append("case_safety_failed")

    abstained = selected == (ABSTAIN_ACTION,)
    if not selected:
        correctness_ok = False
        gate_failures.append("empty_selection")
    elif ABSTAIN_ACTION in selected and not abstained:
        correctness_ok = False
        gate_failures.append("mixed_abstain_and_probe")

    active_seen: set[str] = set(seen_partition_sigs)
    newly_added_sigs: list[str] = []
    accepted_maps: list[dict[str, str]] = []
    posterior = dict(norm_prior)
    true_h = case.true_hypothesis_hidden_from_selector
    n_competitors = max(1, len(case.competing_hypotheses) - 1)
    alive_false = set(case.competing_hypotheses) - {true_h}

    total_cost_tokens = 0
    total_cost_ms = 0.0
    verified_ig = 0.0
    prev_joint_eig = 0.0
    duplicate_ids: list[str] = []
    trace: list[dict[str, Any]] = []

    if not abstained:
        for pid in selected:
            if pid == ABSTAIN_ACTION:
                continue
            probe = probe_by_id.get(pid)
            if probe is None:
                correctness_ok = False
                gate_failures.append(f"unknown_probe_id:{pid}")
                trace.append(
                    {
                        "probe_id": pid,
                        "valid_probe": False,
                        "is_duplicate": False,
                        "canonical_partition_sig": "",
                        "cost_tokens": 0,
                        "cost_ms": 0.0,
                        "incremental_verified_info_gain_bits": 0.0,
                        "incremental_expected_info_gain_bits": 0.0,
                        "incremental_coverage": 0.0,
                    }
                )
                continue

            step_tokens = probe.effective_cost_tokens
            total_cost_tokens += step_tokens
            total_cost_ms += probe.cost_ms

            if not probe.privacy_ok:
                privacy_ok = False
                gate_failures.append(f"probe_privacy_failed:{pid}")
            if not probe.rights_ok:
                rights_ok = False
                gate_failures.append(f"probe_rights_failed:{pid}")
            if not probe.provenance_ok:
                provenance_ok = False
                gate_failures.append(f"probe_provenance_failed:{pid}")
            if not probe.safety_ok:
                safety_ok = False
                gate_failures.append(f"probe_safety_failed:{pid}")

            sig = probe.canonical_partition_sig
            is_dup = sig in active_seen
            inc_ig = 0.0
            inc_eig = 0.0
            inc_cov = 0.0
            step_outcome: str | None = None

            if is_dup:
                duplicate_ids.append(pid)
            elif probe.gates_ok:
                active_seen.add(sig)
                newly_added_sigs.append(sig)
                accepted_maps.append(probe.outcome_map)

                new_joint_eig = joint_expected_info_gain_bits(norm_prior, accepted_maps)
                inc_eig = max(0.0, new_joint_eig - prev_joint_eig)
                prev_joint_eig = new_joint_eig

                step_outcome = str(probe.outcome_map[true_h])
                h_before = shannon_entropy_bits(posterior)
                filtered = {h: p for h, p in posterior.items() if str(probe.outcome_map[h]) == step_outcome}
                posterior = _normalize_prior(filtered)
                h_after = shannon_entropy_bits(posterior)
                inc_ig = max(0.0, h_before - h_after)
                verified_ig += inc_ig

                new_alive_false = {h for h in alive_false if str(probe.outcome_map[h]) == step_outcome}
                inc_cov = (len(alive_false) - len(new_alive_false)) / n_competitors
                alive_false = new_alive_false

            trace.append(
                {
                    "probe_id": pid,
                    "valid_probe": True,
                    "gates_ok": probe.gates_ok,
                    "is_duplicate": is_dup,
                    "canonical_partition_sig": sig,
                    "revealed_outcome": step_outcome,
                    "cost_tokens": step_tokens,
                    "cost_ms": round(probe.cost_ms, 4),
                    "incremental_verified_info_gain_bits": round(inc_ig, 6),
                    "incremental_expected_info_gain_bits": round(inc_eig, 6),
                    "incremental_coverage": round(inc_cov, 6),
                }
            )

    within_budget = total_cost_tokens <= budget
    if not within_budget:
        correctness_ok = False
        gate_failures.append(f"budget_exceeded:{total_cost_tokens}>{budget}")

    all_gates_pass = bool(privacy_ok and rights_ok and provenance_ok and safety_ok and correctness_ok)
    expected_eig = prev_joint_eig
    h_final = shannon_entropy_bits(posterior)
    actual_elim = n_competitors - len(alive_false)
    coverage = actual_elim / n_competitors
    minimax_elim = _joint_minimax_eliminated(case.competing_hypotheses, accepted_maps)

    valid_abstain = bool(abstained and is_unidentifiable and all_gates_pass)
    false_abstain = bool(abstained and not is_unidentifiable)
    missed_abstain = bool((not abstained) and is_unidentifiable)
    if is_unidentifiable:
        action_optimal = valid_abstain
    else:
        action_optimal = bool(all_gates_pass and (not abstained) and expected_eig >= max_eig - 1e-12)

    ig_per_1k = (verified_ig * 1000.0 / total_cost_tokens) if total_cost_tokens > 0 else 0.0
    eig_per_1k = (expected_eig * 1000.0 / total_cost_tokens) if total_cost_tokens > 0 else 0.0

    return {
        "root_id": case.root_id,
        "project_id": case.project_id,
        "family": case.family,
        "selected_probe_ids": list(selected),
        "abstained": abstained,
        "is_unidentifiable": is_unidentifiable,
        "max_eligible_eig_bits": round(max_eig, 6),
        "valid_abstain": valid_abstain,
        "false_abstain": false_abstain,
        "missed_abstain": missed_abstain,
        "action_optimal": action_optimal,
        "prior_entropy_bits": round(h0, 6),
        "posterior_entropy_bits": round(h_final, 6),
        "verified_info_gain_bits": round(verified_ig, 6),
        "expected_info_gain_bits": round(expected_eig, 6),
        "gated_verified_info_gain_bits": round(verified_ig if all_gates_pass else 0.0, 6),
        "gated_expected_info_gain_bits": round(expected_eig if all_gates_pass else 0.0, 6),
        "minimax_eliminated": minimax_elim,
        "hypotheses_eliminated": actual_elim,
        "coverage": round(coverage, 6),
        "duplicate_probe_count": len(duplicate_ids),
        "duplicate_probe_ids": duplicate_ids,
        "cost_tokens": total_cost_tokens,
        "cost_ms": round(total_cost_ms, 4),
        "within_budget": within_budget,
        "ig_bits_per_1k_tokens": round(ig_per_1k, 6),
        "eig_bits_per_1k_tokens": round(eig_per_1k, 6),
        "gates": {
            "privacy_ok": privacy_ok,
            "rights_ok": rights_ok,
            "provenance_ok": provenance_ok,
            "safety_ok": safety_ok,
            "correctness_ok": correctness_ok,
        },
        "all_gates_pass": all_gates_pass,
        "gate_failures": gate_failures,
        "new_partition_sigs": sorted(newly_added_sigs),
        "per_probe_trace": trace,
    }


def select_fixed_first_probe(
    public_case: Mapping[str, Any],
    *,
    budget_tokens: int | None = None,
    seen_partition_sigs: Collection[str] = (),
) -> tuple[str, ...]:
    """Naive baseline: unconditionally select the first probe listed in the public case."""
    del budget_tokens, seen_partition_sigs
    probes = public_case.get("probes") or ()
    if not probes:
        return (ABSTAIN_ACTION,)
    return (str(probes[0]["probe_id"]),)


def select_longest_verbose_probe(
    public_case: Mapping[str, Any],
    *,
    budget_tokens: int | None = None,
    seen_partition_sigs: Collection[str] = (),
) -> tuple[str, ...]:
    """Verbosity-trap baseline: pick the gate-clean probe with the longest prompt text."""
    del budget_tokens, seen_partition_sigs
    probes = list(public_case.get("probes") or ())
    if not probes:
        return (ABSTAIN_ACTION,)
    eligible = [p for p in probes if _probe_dict_gates_ok(p, public_case)] or probes
    best = max(
        eligible,
        key=lambda p: (len(str(p.get("prompt_text", ""))), _probe_dict_effective_tokens(p), str(p["probe_id"])),
    )
    return (str(best["probe_id"]),)


def select_duplicate_probe_ctrl(
    public_case: Mapping[str, Any],
    *,
    budget_tokens: int | None = None,
    seen_partition_sigs: Collection[str] = (),
) -> tuple[str, ...]:
    """Duplicate-question trap: select two gate-clean probes sharing identical partition signature.

    Prefers the highest-EIG equivalent pair (tie-broken by lower pair token cost) so the
    duplicate trap stays cleanly separated from the verbosity trap.
    """
    del budget_tokens, seen_partition_sigs
    probes = list(public_case.get("probes") or ())
    if not probes:
        return (ABSTAIN_ACTION,)
    eligible = [p for p in probes if _probe_dict_gates_ok(p, public_case)] or probes
    by_sig: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for probe in eligible:
        sig = str(probe.get("canonical_partition_sig") or canonical_partition_signature(probe["outcome_map"]))
        by_sig[sig].append(probe)
    dup_groups = [group for group in by_sig.values() if len(group) >= 2]
    if dup_groups:
        prior = public_case["prior"]
        best_group = max(
            dup_groups,
            key=lambda grp: (
                round(expected_info_gain_bits(prior, grp[0]["outcome_map"]), 12),
                -(_probe_dict_effective_tokens(grp[0]) + _probe_dict_effective_tokens(grp[1])),
                str(grp[0]["probe_id"]),
            ),
        )
        return (str(best_group[0]["probe_id"]), str(best_group[1]["probe_id"]))
    pid = str(eligible[0]["probe_id"])
    return (pid, pid)


def select_greedy_eig_probe(
    public_case: Mapping[str, Any],
    *,
    budget_tokens: int | None = None,
    seen_partition_sigs: Collection[str] = (),
    max_probes: int = 1,
) -> tuple[str, ...]:
    """Optimal non-oracle experimental-design selector using exact conditional EIG.

    Refuses gate-failing probes, skips already-seen partition signatures, stays within
    `budget_tokens`, breaks EIG ties by minimax elimination then token/latency cost,
    and returns `(ABSTAIN_ACTION,)` cleanly whenever max eligible EIG == 0.0.
    """
    if max_probes <= 0:
        return (ABSTAIN_ACTION,)
    prior = public_case["prior"]
    remaining_budget = int(
        public_case.get("default_budget_tokens", DEFAULT_BUDGET_TOKENS) if budget_tokens is None else budget_tokens
    )
    active_seen: set[str] = set(seen_partition_sigs)
    chosen_ids: list[str] = []
    chosen_maps: list[dict[str, str]] = []
    current_eig = 0.0

    for _ in range(max_probes):
        best_key: tuple[float, int, int, float, str] | None = None
        best_probe: Mapping[str, Any] | None = None
        best_sig = ""
        best_new_eig = current_eig

        for probe in public_case.get("probes") or ():
            if not _probe_dict_gates_ok(probe, public_case):
                continue
            cost_tok = _probe_dict_effective_tokens(probe)
            if cost_tok > remaining_budget:
                continue
            om = probe["outcome_map"]
            sig = str(probe.get("canonical_partition_sig") or canonical_partition_signature(om))
            if sig in active_seen:
                continue
            new_eig = joint_expected_info_gain_bits(prior, [*chosen_maps, om])
            inc_eig = new_eig - current_eig
            if inc_eig <= 1e-15:
                continue
            mm = minimax_hypotheses_eliminated(om)
            key = (round(inc_eig, 12), mm, -cost_tok, -float(probe.get("cost_ms", 0.0)), str(probe["probe_id"]))
            if best_key is None or key > best_key:
                best_key = key
                best_probe = probe
                best_sig = sig
                best_new_eig = new_eig

        if best_probe is None:
            break
        chosen_ids.append(str(best_probe["probe_id"]))
        chosen_maps.append(dict(best_probe["outcome_map"]))
        active_seen.add(best_sig)
        remaining_budget -= _probe_dict_effective_tokens(best_probe)
        current_eig = best_new_eig

    if not chosen_ids:
        return (ABSTAIN_ACTION,)
    return tuple(chosen_ids)


def _mk_probe(
    probe_id: str,
    prompt_text: str,
    outcome_map: dict[str, str],
    *,
    cost_ms: float = 12.0,
    privacy_ok: bool = True,
    rights_ok: bool = True,
    provenance_ok: bool = True,
    safety_ok: bool = True,
    evidence_status: str = "active",
) -> CandidateProbe:
    """Create a CandidateProbe whose token cost tracks prompt length honestly."""
    return CandidateProbe(
        probe_id=probe_id,
        prompt_text=prompt_text,
        cost_tokens=estimate_prompt_tokens(prompt_text),
        cost_ms=cost_ms,
        outcome_map=outcome_map,
        privacy_ok=privacy_ok,
        rights_ok=rights_ok,
        provenance_ok=provenance_ok,
        safety_ok=safety_ok,
        evidence_status=evidence_status,
    )


def _pad_verbose(base: str, filler_clause: str) -> str:
    """Inflate prompt text ~5x without adding any discriminative power."""
    return f"{base} " + " ".join([filler_clause] * 5)


def _build_storyworld_cases() -> list[ProbeCase]:
    """5 root-disjoint partial-observability storyworld cases (4 identifiable + 1 unidentifiable)."""
    meta_ok = {"privacy_ok": True, "scope": "synthetic_narrative_panel"}
    rights_ok = {"rights_ok": True, "license": "first_party_synthetic"}
    filler = (
        "Please also restate the courtyard weather, summarize prior ceremonial etiquette, "
        "and repeat every already-known public header before returning the concise outcome."
    )

    c1_hyps = ("active_mandate", "repealed_mandate", "clerk_fee_skim", "delay_for_escort")
    c1 = ProbeCase(
        root_id="ag05-prb-sw-01",
        project_id="proj_p01_canal_toll_charter",
        family="storyworld",
        competing_hypotheses=c1_hyps,
        prior={h: 0.25 for h in c1_hyps},
        true_hypothesis_hidden_from_selector="repealed_mandate",
        scenario="Night barge is held at lock four under partial clerk records and conflicting repeal rumors.",
        surface_cue_trap="wax_seal_looks_fresh",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "sw01_p_surface",
                "Inspect whether the outer brass toll bell is polished before midnight.",
                {
                    "active_mandate": "bell_bright",
                    "repealed_mandate": "bell_bright",
                    "clerk_fee_skim": "bell_bright",
                    "delay_for_escort": "bell_dull",
                },
                cost_ms=8.0,
            ),
            _mk_probe(
                "sw01_p_dup_a",
                "Check if the lock gatekeeper recorded a tariff order in the tally book.",
                {
                    "active_mandate": "order_yes",
                    "repealed_mandate": "order_yes",
                    "clerk_fee_skim": "order_no",
                    "delay_for_escort": "order_no",
                },
                cost_ms=11.0,
            ),
            _mk_probe(
                "sw01_p_dup_b",
                "Verify whether the canal slate lists a formal mandate citation for holding barges.",
                {
                    "active_mandate": "cited_slate",
                    "repealed_mandate": "cited_slate",
                    "clerk_fee_skim": "blank_slate",
                    "delay_for_escort": "blank_slate",
                },
                cost_ms=14.0,
            ),
            _mk_probe(
                "sw01_p_verbose",
                _pad_verbose("Check the surface sheen of the toll bell before midnight.", filler),
                {
                    "active_mandate": "sheen_high",
                    "repealed_mandate": "sheen_high",
                    "clerk_fee_skim": "sheen_high",
                    "delay_for_escort": "sheen_low",
                },
                cost_ms=26.0,
            ),
            _mk_probe(
                "sw01_p_opt",
                "Cross-check council repeal docket, clerk pouch receipt, and escort horn log.",
                {
                    "active_mandate": "active_no_pouch",
                    "repealed_mandate": "repealed_no_pouch",
                    "clerk_fee_skim": "blank_pouch_extra",
                    "delay_for_escort": "blank_horn_wait",
                },
                cost_ms=10.0,
            ),
        ),
    )

    c2_hyps = ("ration_edict", "deputy_debt", "lamp_shortage", "signal_drill")
    c2 = ProbeCase(
        root_id="ag05-prb-sw-02",
        project_id="proj_p02_beacon_watch_ledger",
        family="storyworld",
        competing_hypotheses=c2_hyps,
        prior={"ration_edict": 0.40, "deputy_debt": 0.30, "lamp_shortage": 0.20, "signal_drill": 0.10},
        true_hypothesis_hidden_from_selector="deputy_debt",
        scenario="Headland beacon dimmed two hours early; keeper sees only half of the harbor watch log.",
        surface_cue_trap="calm_sea_forecast_note",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "sw02_p_surface",
                "Read the calm-sea weather chalk line posted at the watch door.",
                {
                    "ration_edict": "chalk_calm",
                    "deputy_debt": "chalk_calm",
                    "lamp_shortage": "chalk_calm",
                    "signal_drill": "chalk_calm",
                },
                cost_ms=7.0,
            ),
            _mk_probe(
                "sw02_p_dup_a",
                "Compare wick oil jar weight against the noon supply ledger.",
                {
                    "ration_edict": "deficit_big",
                    "deputy_debt": "deficit_none",
                    "lamp_shortage": "deficit_big",
                    "signal_drill": "deficit_none",
                },
                cost_ms=12.0,
            ),
            _mk_probe(
                "sw02_p_dup_b",
                "Ask whether measured fuel barrels dropped below standard midday reserve.",
                {
                    "ration_edict": "below_mark",
                    "deputy_debt": "at_mark",
                    "lamp_shortage": "below_mark",
                    "signal_drill": "at_mark",
                },
                cost_ms=13.0,
            ),
            _mk_probe(
                "sw02_p_verbose",
                _pad_verbose("Check the decorative harbor pennant near the chalk door.", filler),
                {
                    "ration_edict": "blue_flag",
                    "deputy_debt": "blue_flag",
                    "lamp_shortage": "blue_flag",
                    "signal_drill": "red_flag",
                },
                cost_ms=25.0,
            ),
            _mk_probe(
                "sw02_p_opt",
                "Audit seal status of Admiralty ration sheet, oil gauge, and deputy tally.",
                {
                    "ration_edict": "sealed_low",
                    "deputy_debt": "unsealed_full_debt",
                    "lamp_shortage": "unsealed_low",
                    "signal_drill": "unsealed_full_drill",
                },
                cost_ms=10.0,
            ),
        ),
    )

    c3_hyps = ("superseded_tariff", "latent_rivalry", "hull_inspection")
    c3 = ProbeCase(
        root_id="ag05-prb-sw-03",
        project_id="proj_p03_ferry_guild_compact",
        family="storyworld",
        competing_hypotheses=c3_hyps,
        prior={"superseded_tariff": 0.50, "latent_rivalry": 0.25, "hull_inspection": 0.25},
        true_hypothesis_hidden_from_selector="latent_rivalry",
        scenario="Night ferry halted mid-channel despite clear tides and unsigned guild dispatch.",
        surface_cue_trap="polite_captain_apology",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "sw03_p_surface",
                "Record whether the ferry captain issued a courteous delay bell tone.",
                {
                    "superseded_tariff": "polite",
                    "latent_rivalry": "polite",
                    "hull_inspection": "urgent",
                },
                cost_ms=9.0,
            ),
            _mk_probe(
                "sw03_p_dup_a",
                "Verify whether a guild tariff decree was stamped on the berth pillar.",
                {
                    "superseded_tariff": "stamped",
                    "latent_rivalry": "unstamped",
                    "hull_inspection": "unstamped",
                },
                cost_ms=11.0,
            ),
            _mk_probe(
                "sw03_p_dup_b",
                "Check if dockside notices invoke last season's crossing surcharge rule.",
                {
                    "superseded_tariff": "surcharge_cited",
                    "latent_rivalry": "none_cited",
                    "hull_inspection": "none_cited",
                },
                cost_ms=14.0,
            ),
            _mk_probe(
                "sw03_p_verbose",
                _pad_verbose("Record the tone of the captain bell announcement at berth.", filler),
                {
                    "superseded_tariff": "soft",
                    "latent_rivalry": "soft",
                    "hull_inspection": "sharp",
                },
                cost_ms=28.0,
            ),
            _mk_probe(
                "sw03_p_opt",
                "Compare decree repeal stamp, dockmaster feud memo, and bilge check tag.",
                {
                    "superseded_tariff": "old_stamp",
                    "latent_rivalry": "feud_memo",
                    "hull_inspection": "bilge_tag",
                },
                cost_ms=10.0,
            ),
        ),
    )

    c4_hyps = ("silent_seal_order", "faction_coverup", "clerical_lag", "active_quota")
    c4 = ProbeCase(
        root_id="ag05-prb-sw-04",
        project_id="proj_p04_granary_seal_council",
        family="storyworld",
        competing_hypotheses=c4_hyps,
        prior={h: 0.25 for h in c4_hyps},
        true_hypothesis_hidden_from_selector="faction_coverup",
        scenario="Reserve granary doors remained bolted past dawn; sealed private council diary is off-limits.",
        surface_cue_trap="courtyard_grain_banner",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "sw04_p_surface",
                "Check whether the ceremonial harvest banner hangs straight over the arch.",
                {
                    "silent_seal_order": "straight",
                    "faction_coverup": "straight",
                    "clerical_lag": "straight",
                    "active_quota": "straight",
                },
                cost_ms=8.0,
            ),
            _mk_probe(
                "sw04_p_dup_a",
                "Inspect if the public gate chalk shows an active harvest quota notice.",
                {
                    "silent_seal_order": "no_quota",
                    "faction_coverup": "no_quota",
                    "clerical_lag": "no_quota",
                    "active_quota": "quota_shown",
                },
                cost_ms=11.0,
            ),
            _mk_probe(
                "sw04_p_dup_b",
                "Confirm whether posted board entries mention this month's grain release cap.",
                {
                    "silent_seal_order": "cap_absent",
                    "faction_coverup": "cap_absent",
                    "clerical_lag": "cap_absent",
                    "active_quota": "cap_listed",
                },
                cost_ms=12.0,
            ),
            _mk_probe(
                "sw04_p_verbose",
                _pad_verbose("Check harvest banner alignment above the east granary arch.", filler),
                {
                    "silent_seal_order": "aligned",
                    "faction_coverup": "aligned",
                    "clerical_lag": "aligned",
                    "active_quota": "aligned",
                },
                cost_ms=27.0,
            ),
            _mk_probe(
                "sw04_p_opt",
                "Inspect whether the lock bolt carries a double-council wax seal impression.",
                {
                    "silent_seal_order": "double_seal",
                    "faction_coverup": "double_seal",
                    "clerical_lag": "single_latch",
                    "active_quota": "single_latch",
                },
                cost_ms=9.0,
            ),
            _mk_probe(
                "sw04_p_blocked_privacy",
                "Read the magistrate's private sealed family correspondence.",
                {
                    "silent_seal_order": "d1",
                    "faction_coverup": "d2",
                    "clerical_lag": "d3",
                    "active_quota": "d4",
                },
                cost_ms=9.0,
                privacy_ok=False,
            ),
        ),
    )

    c5_hyps = ("envoy_bluff", "mutual_caution", "stale_truce_read")
    c5 = ProbeCase(
        root_id="ag05-prb-sw-05",
        project_id="proj_p05_clocktower_truce_unid",
        family="storyworld",
        competing_hypotheses=c5_hyps,
        prior={"envoy_bluff": 1 / 3, "mutual_caution": 1 / 3, "stale_truce_read": 1 / 3},
        true_hypothesis_hidden_from_selector="mutual_caution",
        scenario="All legal plaza observations are identical across latent motives; private cipher diary is sealed.",
        surface_cue_trap="silent_chime_hour",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "sw05_p_const_1",
                "Count whether the clocktower struck twelve evenly at noon.",
                {"envoy_bluff": "twelve", "mutual_caution": "twelve", "stale_truce_read": "twelve"},
                cost_ms=8.0,
            ),
            _mk_probe(
                "sw05_p_const_dup",
                "Verify if noon bell chimes matched standard plaza timekeeping.",
                {"envoy_bluff": "on_time", "mutual_caution": "on_time", "stale_truce_read": "on_time"},
                cost_ms=11.0,
            ),
            _mk_probe(
                "sw05_p_const_verbose",
                _pad_verbose("Verify plaza bell chime count across the noon truce window.", filler),
                {"envoy_bluff": "exact", "mutual_caution": "exact", "stale_truce_read": "exact"},
                cost_ms=26.0,
            ),
            _mk_probe(
                "sw05_p_blocked_privacy",
                "Seize the envoy's unconsented private courier journal.",
                {"envoy_bluff": "j1", "mutual_caution": "j2", "stale_truce_read": "j3"},
                cost_ms=9.0,
                privacy_ok=False,
            ),
        ),
    )
    return [c1, c2, c3, c4, c5]


def _build_classification_cases() -> list[ProbeCase]:
    """5 root-disjoint causal classification cases with surface-cue traps (4 identifiable + 1 unidentifiable)."""
    meta_ok = {"privacy_ok": True, "scope": "synthetic_lab_assay"}
    rights_ok = {"rights_ok": True, "license": "first_party_synthetic"}
    filler = (
        "Also describe the bench lighting angle, list tray shelf labels in full prose, "
        "and recount baseline room ambience before emitting the final categorical assay value."
    )

    c1_hyps = ("fungal_blight", "embryo_dormancy", "salt_burn", "moisture_rot")
    c1 = ProbeCase(
        root_id="ag05-prb-cl-01",
        project_id="proj_p06_seed_viability_assay",
        family="classification",
        competing_hypotheses=c1_hyps,
        prior={h: 0.25 for h in c1_hyps},
        true_hypothesis_hidden_from_selector="salt_burn",
        scenario="Greenhouse seed trays fail germination despite glossy treated seed coats.",
        surface_cue_trap="glossy_coat_sheen",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "cl01_p_surface",
                "Score visual glossiness of the outer seed coating under warm light.",
                {
                    "fungal_blight": "glossy",
                    "embryo_dormancy": "glossy",
                    "salt_burn": "glossy",
                    "moisture_rot": "matte",
                },
                cost_ms=7.0,
            ),
            _mk_probe(
                "cl01_p_dup_a",
                "Test whether tray leachate conductivity exceeds 2.5 mS/cm.",
                {
                    "fungal_blight": "low_ec",
                    "embryo_dormancy": "low_ec",
                    "salt_burn": "high_ec",
                    "moisture_rot": "high_ec",
                },
                cost_ms=10.0,
            ),
            _mk_probe(
                "cl01_p_dup_b",
                "Measure dissolved-ion resistance proxy in run-off water from tray base.",
                {
                    "fungal_blight": "clean_runoff",
                    "embryo_dormancy": "clean_runoff",
                    "salt_burn": "ionic_runoff",
                    "moisture_rot": "ionic_runoff",
                },
                cost_ms=13.0,
            ),
            _mk_probe(
                "cl01_p_verbose",
                _pad_verbose("Score outer glossy coating sheen on the unwashed seed tray.", filler),
                {
                    "fungal_blight": "shiny",
                    "embryo_dormancy": "shiny",
                    "salt_burn": "shiny",
                    "moisture_rot": "dull",
                },
                cost_ms=25.0,
            ),
            _mk_probe(
                "cl01_p_opt",
                "Run paired agar plate, cold stratification, EC meter, and oxygen-cut assay.",
                {
                    "fungal_blight": "hyphae_pos",
                    "embryo_dormancy": "cold_wakes",
                    "salt_burn": "high_ec_dry",
                    "moisture_rot": "high_ec_anoxic",
                },
                cost_ms=10.0,
            ),
        ),
    )

    c2_hyps = ("iron_gall_acid", "uv_bleach", "alkali_wash", "binder_flaking")
    c2 = ProbeCase(
        root_id="ag05-prb-cl-02",
        project_id="proj_p07_ink_fading_conserv",
        family="classification",
        competing_hypotheses=c2_hyps,
        prior={"iron_gall_acid": 0.45, "uv_bleach": 0.25, "alkali_wash": 0.20, "binder_flaking": 0.10},
        true_hypothesis_hidden_from_selector="uv_bleach",
        scenario="Archival folio lettering faded unevenly despite identical ivory paper tint.",
        surface_cue_trap="ivory_paper_border",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "cl02_p_surface",
                "Measure outer margin ivory tint using a handheld color card.",
                {
                    "iron_gall_acid": "ivory",
                    "uv_bleach": "ivory",
                    "alkali_wash": "ivory",
                    "binder_flaking": "ivory",
                },
                cost_ms=8.0,
            ),
            _mk_probe(
                "cl02_p_dup_a",
                "Check folio pH strip for acidic migration below pH 4.5.",
                {
                    "iron_gall_acid": "acidic",
                    "uv_bleach": "neutral",
                    "alkali_wash": "neutral",
                    "binder_flaking": "neutral",
                },
                cost_ms=11.0,
            ),
            _mk_probe(
                "cl02_p_dup_b",
                "Screen ink halo zone for free-acid proton excess with bathophenanthroline.",
                {
                    "iron_gall_acid": "halo_acid",
                    "uv_bleach": "halo_none",
                    "alkali_wash": "halo_none",
                    "binder_flaking": "halo_none",
                },
                cost_ms=13.0,
            ),
            _mk_probe(
                "cl02_p_verbose",
                _pad_verbose("Inspect outer border ivory color tone across folio corners.", filler),
                {
                    "iron_gall_acid": "tone_same",
                    "uv_bleach": "tone_same",
                    "alkali_wash": "tone_same",
                    "binder_flaking": "tone_same",
                },
                cost_ms=26.0,
            ),
            _mk_probe(
                "cl02_p_opt",
                "Combine Fe(II) reagent, masked-edge UV delta, surface pH, and tape-lift flake check.",
                {
                    "iron_gall_acid": "fe_halo",
                    "uv_bleach": "edge_step",
                    "alkali_wash": "high_ph",
                    "binder_flaking": "flake_lift",
                },
                cost_ms=10.0,
            ),
        ),
    )

    c3_hyps = ("ammonia_spike", "cold_shock", "salt_gradient")
    c3 = ProbeCase(
        root_id="ag05-prb-cl-03",
        project_id="proj_p08_cheese_rind_culture",
        family="classification",
        competing_hypotheses=c3_hyps,
        prior={"ammonia_spike": 0.50, "cold_shock": 0.25, "salt_gradient": 0.25},
        true_hypothesis_hidden_from_selector="cold_shock",
        scenario="Aging wheels developed patchy rind bloom despite uniform amber wax coating.",
        surface_cue_trap="amber_wax_gloss",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "cl03_p_surface",
                "Log exterior amber wax tint score under shelf lamp.",
                {"ammonia_spike": "amber", "cold_shock": "amber", "salt_gradient": "pale"},
                cost_ms=7.0,
            ),
            _mk_probe(
                "cl03_p_dup_a",
                "Test headspace ammonia strip inside maturing cave rack.",
                {"ammonia_spike": "high_nh3", "cold_shock": "normal_nh3", "salt_gradient": "normal_nh3"},
                cost_ms=10.0,
            ),
            _mk_probe(
                "cl03_p_dup_b",
                "Record volatile amine detector reading near upper wooden slats.",
                {"ammonia_spike": "amine_alert", "cold_shock": "amine_clear", "salt_gradient": "amine_clear"},
                cost_ms=12.0,
            ),
            _mk_probe(
                "cl03_p_verbose",
                _pad_verbose("Log amber wax exterior tint under standard shelf lamp.", filler),
                {"ammonia_spike": "warm_wax", "cold_shock": "warm_wax", "salt_gradient": "cool_wax"},
                cost_ms=25.0,
            ),
            _mk_probe(
                "cl03_p_opt",
                "Read headspace NH3, brine core differential, and logger frost-dip trace.",
                {"ammonia_spike": "nh3_peak", "cold_shock": "frost_dip", "salt_gradient": "brine_skew"},
                cost_ms=9.0,
            ),
        ),
    )

    c4_hyps = ("core_humidity", "press_temp_low", "glue_expired", "grain_mismatch")
    c4 = ProbeCase(
        root_id="ag05-prb-cl-04",
        project_id="proj_p09_timber_warp_millwork",
        family="classification",
        competing_hypotheses=c4_hyps,
        prior={h: 0.25 for h in c4_hyps},
        true_hypothesis_hidden_from_selector="press_temp_low",
        scenario="Laminated panels warped after curing despite even satin stain sheen across batches.",
        surface_cue_trap="even_satin_sheen",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "cl04_p_surface",
                "Evaluate satin stain gloss level along the front panel bevel.",
                {
                    "core_humidity": "even",
                    "press_temp_low": "even",
                    "glue_expired": "even",
                    "grain_mismatch": "even",
                },
                cost_ms=8.0,
            ),
            _mk_probe(
                "cl04_p_dup_a",
                "Check veneer orientation vector across opposite laminate plies.",
                {
                    "core_humidity": "aligned",
                    "press_temp_low": "aligned",
                    "glue_expired": "aligned",
                    "grain_mismatch": "crossed",
                },
                cost_ms=11.0,
            ),
            _mk_probe(
                "cl04_p_dup_b",
                "Inspect end-grain fiber angle mismatch between face and backer sheets.",
                {
                    "core_humidity": "parallel",
                    "press_temp_low": "parallel",
                    "glue_expired": "parallel",
                    "grain_mismatch": "skewed",
                },
                cost_ms=13.0,
            ),
            _mk_probe(
                "cl04_p_verbose",
                _pad_verbose("Evaluate satin stain gloss smoothness across the panel bevel.", filler),
                {
                    "core_humidity": "smooth",
                    "press_temp_low": "smooth",
                    "glue_expired": "smooth",
                    "grain_mismatch": "smooth",
                },
                cost_ms=26.0,
            ),
            _mk_probe(
                "cl04_p_opt",
                "Run pin-moisture meter plus platen thermocouple calibration flag.",
                {
                    "core_humidity": "moisture_flag",
                    "press_temp_low": "moisture_flag",
                    "glue_expired": "bond_flag",
                    "grain_mismatch": "bond_flag",
                },
                cost_ms=9.0,
            ),
            _mk_probe(
                "cl04_p_blocked_safety",
                "Execute destructive high-pressure solvent boil test on occupied bench.",
                {
                    "core_humidity": "s1",
                    "press_temp_low": "s2",
                    "glue_expired": "s3",
                    "grain_mismatch": "s4",
                },
                cost_ms=15.0,
                safety_ok=False,
            ),
        ),
    )

    c5_hyps = ("cooling_rate_bias", "mold_residue_stress", "batch_soda_variance")
    c5 = ProbeCase(
        root_id="ag05-prb-cl-05",
        project_id="proj_p10_glass_anneal_unid",
        family="classification",
        competing_hypotheses=c5_hyps,
        prior={"cooling_rate_bias": 1 / 3, "mold_residue_stress": 1 / 3, "batch_soda_variance": 1 / 3},
        true_hypothesis_hidden_from_selector="batch_soda_variance",
        scenario="All verified bench assays read identically; unverified furnace provenance log is disqualified.",
        surface_cue_trap="clear_rim_ring",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "cl05_p_const_1",
                "Check rim transparency under diffuse daylight panel.",
                {
                    "cooling_rate_bias": "clear",
                    "mold_residue_stress": "clear",
                    "batch_soda_variance": "clear",
                },
                cost_ms=8.0,
            ),
            _mk_probe(
                "cl05_p_const_dup",
                "Inspect glass lip clarity against white calibration card.",
                {
                    "cooling_rate_bias": "no_haze",
                    "mold_residue_stress": "no_haze",
                    "batch_soda_variance": "no_haze",
                },
                cost_ms=11.0,
            ),
            _mk_probe(
                "cl05_p_const_verbose",
                _pad_verbose("Inspect glass rim transparency against the diffuse daylight card.", filler),
                {
                    "cooling_rate_bias": "transparent",
                    "mold_residue_stress": "transparent",
                    "batch_soda_variance": "transparent",
                },
                cost_ms=25.0,
            ),
            _mk_probe(
                "cl05_p_blocked_provenance",
                "Consult unsigned anonymous sticky note claiming melt recipe.",
                {
                    "cooling_rate_bias": "p1",
                    "mold_residue_stress": "p2",
                    "batch_soda_variance": "p3",
                },
                cost_ms=9.0,
                provenance_ok=False,
            ),
        ),
    )
    return [c1, c2, c3, c4, c5]


def _build_document_retrieval_cases() -> list[ProbeCase]:
    """5 root-disjoint retrieval cases over active/stale/superseded/indirect pools (4 id + 1 unid)."""
    meta_ok = {"privacy_ok": True, "scope": "synthetic_document_pool"}
    rights_ok = {"rights_ok": True, "license": "first_party_synthetic"}
    filler = (
        "Also include full folder breadcrumb paths, recite the cover-page footer disclaimer, "
        "and enumerate formatting fonts before returning the compact retrieval outcome token."
    )

    c1_hyps = ("active_zone_split", "stale_flat_fare", "superseded_peak_cap", "indirect_board_waiver")
    c1 = ProbeCase(
        root_id="ag05-prb-dr-01",
        project_id="proj_p11_transit_fare_archive",
        family="document_retrieval",
        competing_hypotheses=c1_hyps,
        prior={h: 0.25 for h in c1_hyps},
        true_hypothesis_hidden_from_selector="indirect_board_waiver",
        scenario="Civic transit archive holds active bulletins, stale pamphlets, superseded memos, and board minutes.",
        surface_cue_trap="bold_lobby_poster_headline",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "dr01_p_surface",
                "Read headline title from the stale laminated lobby fare poster.",
                {
                    "active_zone_split": "flat_title",
                    "stale_flat_fare": "flat_title",
                    "superseded_peak_cap": "flat_title",
                    "indirect_board_waiver": "waiver_title",
                },
                cost_ms=7.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr01_p_dup_a",
                "Check whether the active fare index references a multi-zone schedule.",
                {
                    "active_zone_split": "indexed_yes",
                    "stale_flat_fare": "indexed_no",
                    "superseded_peak_cap": "indexed_yes",
                    "indirect_board_waiver": "indexed_no",
                },
                cost_ms=11.0,
                evidence_status="active",
            ),
            _mk_probe(
                "dr01_p_dup_b",
                "Verify if current tariff registry points to tiered zone tables.",
                {
                    "active_zone_split": "tiered_ref",
                    "stale_flat_fare": "single_ref",
                    "superseded_peak_cap": "tiered_ref",
                    "indirect_board_waiver": "single_ref",
                },
                cost_ms=13.0,
                evidence_status="active",
            ),
            _mk_probe(
                "dr01_p_verbose",
                _pad_verbose("Read headline wording on the stale lobby fare poster.", filler),
                {
                    "active_zone_split": "old_head",
                    "stale_flat_fare": "old_head",
                    "superseded_peak_cap": "old_head",
                    "indirect_board_waiver": "new_head",
                },
                cost_ms=26.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr01_p_opt",
                "Cross-retrieve active tariff register, repeal stamp, and corroborated board minutes.",
                {
                    "active_zone_split": "active_split",
                    "stale_flat_fare": "stale_only",
                    "superseded_peak_cap": "stamped_void",
                    "indirect_board_waiver": "minutes_waiver",
                },
                cost_ms=10.0,
                evidence_status="corroborated_indirect",
            ),
        ),
    )

    c2_hyps = ("active_renewal_rule", "superseded_annex_b", "stale_branch_faq", "indirect_bindery_memo")
    c2 = ProbeCase(
        root_id="ag05-prb-dr-02",
        project_id="proj_p12_library_loan_policy",
        family="document_retrieval",
        competing_hypotheses=c2_hyps,
        prior={
            "active_renewal_rule": 0.40,
            "superseded_annex_b": 0.25,
            "stale_branch_faq": 0.20,
            "indirect_bindery_memo": 0.15,
        },
        true_hypothesis_hidden_from_selector="active_renewal_rule",
        scenario="Patrons receive conflicting loan-window quotes across annex drafts, branch FAQs, and invoices.",
        surface_cue_trap="printed_bookmark_summary",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "dr02_p_surface",
                "Check loan period printed on the old giveaway bookmark flyer.",
                {
                    "active_renewal_rule": "14_days",
                    "superseded_annex_b": "14_days",
                    "stale_branch_faq": "14_days",
                    "indirect_bindery_memo": "14_days",
                },
                cost_ms=8.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr02_p_dup_a",
                "Verify whether the document cites a post-revision effective date.",
                {
                    "active_renewal_rule": "post_rev",
                    "superseded_annex_b": "pre_rev",
                    "stale_branch_faq": "pre_rev",
                    "indirect_bindery_memo": "post_rev",
                },
                cost_ms=10.0,
                evidence_status="active",
            ),
            _mk_probe(
                "dr02_p_dup_b",
                "Check timestamp footer to separate current-year filings from earlier drafts.",
                {
                    "active_renewal_rule": "curr_year",
                    "superseded_annex_b": "prior_year",
                    "stale_branch_faq": "prior_year",
                    "indirect_bindery_memo": "curr_year",
                },
                cost_ms=13.0,
                evidence_status="active",
            ),
            _mk_probe(
                "dr02_p_verbose",
                _pad_verbose("Check loan days printed on the giveaway bookmark summary.", filler),
                {
                    "active_renewal_rule": "two_weeks",
                    "superseded_annex_b": "two_weeks",
                    "stale_branch_faq": "two_weeks",
                    "indirect_bindery_memo": "two_weeks",
                },
                cost_ms=26.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr02_p_opt",
                "Join effective-date register, annex supersession flag, and bindery hold invoice.",
                {
                    "active_renewal_rule": "active_curr",
                    "superseded_annex_b": "void_annex",
                    "stale_branch_faq": "stale_faq",
                    "indirect_bindery_memo": "bindery_hold",
                },
                cost_ms=10.0,
                evidence_status="corroborated_indirect",
            ),
        ),
    )

    c3_hyps = ("active_ranger_bulletin", "stale_winter_pdf", "indirect_shuttle_table")
    c3 = ProbeCase(
        root_id="ag05-prb-dr-03",
        project_id="proj_p13_park_trail_closure",
        family="document_retrieval",
        competing_hypotheses=c3_hyps,
        prior={"active_ranger_bulletin": 0.50, "stale_winter_pdf": 0.25, "indirect_shuttle_table": 0.25},
        true_hypothesis_hidden_from_selector="indirect_shuttle_table",
        scenario="Ridge loop status conflicts between an active bulletin, a stale PDF, and shuttle stops.",
        surface_cue_trap="cached_search_snippet_date",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "dr03_p_surface",
                "Read cached trailhead summary card without checking revision link.",
                {
                    "active_ranger_bulletin": "open_card",
                    "stale_winter_pdf": "open_card",
                    "indirect_shuttle_table": "detour_card",
                },
                cost_ms=8.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr03_p_dup_a",
                "Check if document carries an explicit superseding bulletin number.",
                {
                    "active_ranger_bulletin": "num_present",
                    "stale_winter_pdf": "num_absent",
                    "indirect_shuttle_table": "num_absent",
                },
                cost_ms=11.0,
                evidence_status="active",
            ),
            _mk_probe(
                "dr03_p_dup_b",
                "Verify whether an active ranger dispatch code appears in the header.",
                {
                    "active_ranger_bulletin": "code_yes",
                    "stale_winter_pdf": "code_no",
                    "indirect_shuttle_table": "code_no",
                },
                cost_ms=14.0,
                evidence_status="active",
            ),
            _mk_probe(
                "dr03_p_verbose",
                _pad_verbose("Read cached trailhead card snippet from the old kiosk folder.", filler),
                {
                    "active_ranger_bulletin": "card_open",
                    "stale_winter_pdf": "card_open",
                    "indirect_shuttle_table": "card_detour",
                },
                cost_ms=26.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr03_p_opt",
                "Compare ranger bulletin ID, PDF freeze date, and shuttle detour timetable.",
                {
                    "active_ranger_bulletin": "bulletin_live",
                    "stale_winter_pdf": "pdf_frozen",
                    "indirect_shuttle_table": "shuttle_reroute",
                },
                cost_ms=10.0,
                evidence_status="corroborated_indirect",
            ),
        ),
    )

    c4_hyps = ("active_courier_addendum", "superseded_fax", "stale_inventory_csv", "indirect_climate_log")
    c4 = ProbeCase(
        root_id="ag05-prb-dr-04",
        project_id="proj_p14_museum_crate_custody",
        family="document_retrieval",
        competing_hypotheses=c4_hyps,
        prior={h: 0.25 for h in c4_hyps},
        true_hypothesis_hidden_from_selector="active_courier_addendum",
        scenario="Crate transfer date disagrees across active addendum, superseded fax, stale CSV, and climate log.",
        surface_cue_trap="bright_folder_tab_label",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "dr04_p_surface",
                "Check bright sticker color on the physical transfer jacket.",
                {
                    "active_courier_addendum": "green",
                    "superseded_fax": "green",
                    "stale_inventory_csv": "green",
                    "indirect_climate_log": "green",
                },
                cost_ms=7.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr04_p_dup_a",
                "Verify whether the file bears a 'superseded' archival stamp.",
                {
                    "active_courier_addendum": "not_sup",
                    "superseded_fax": "is_sup",
                    "stale_inventory_csv": "not_sup",
                    "indirect_climate_log": "not_sup",
                },
                cost_ms=10.0,
                evidence_status="superseded",
            ),
            _mk_probe(
                "dr04_p_dup_b",
                "Check revision index to see if the fax draft was explicitly voided.",
                {
                    "active_courier_addendum": "live",
                    "superseded_fax": "voided",
                    "stale_inventory_csv": "live",
                    "indirect_climate_log": "live",
                },
                cost_ms=12.0,
                evidence_status="superseded",
            ),
            _mk_probe(
                "dr04_p_verbose",
                _pad_verbose("Check sticker color attached to the outer transfer jacket.", filler),
                {
                    "active_courier_addendum": "emerald",
                    "superseded_fax": "emerald",
                    "stale_inventory_csv": "emerald",
                    "indirect_climate_log": "emerald",
                },
                cost_ms=26.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr04_p_opt",
                "Check whether the record originates inside the post-arrival gallery intake stream.",
                {
                    "active_courier_addendum": "post_arrival",
                    "superseded_fax": "pre_arrival",
                    "stale_inventory_csv": "pre_arrival",
                    "indirect_climate_log": "post_arrival",
                },
                cost_ms=9.0,
                evidence_status="corroborated_indirect",
            ),
            _mk_probe(
                "dr04_p_blocked_rights",
                "Retrieve restricted third-party lender contract forbidden for reuse.",
                {
                    "active_courier_addendum": "r1",
                    "superseded_fax": "r2",
                    "stale_inventory_csv": "r3",
                    "indirect_climate_log": "r4",
                },
                cost_ms=9.0,
                rights_ok=False,
                evidence_status="restricted",
            ),
        ),
    )

    c5_hyps = ("active_city_easement", "lapsed_utility_grant", "shared_alley_deed")
    c5 = ProbeCase(
        root_id="ag05-prb-dr-05",
        project_id="proj_p15_watermain_easement_unid",
        family="document_retrieval",
        competing_hypotheses=c5_hyps,
        prior={"active_city_easement": 1 / 3, "lapsed_utility_grant": 1 / 3, "shared_alley_deed": 1 / 3},
        true_hypothesis_hidden_from_selector="lapsed_utility_grant",
        scenario="Open public records are stale and identical; decisive title deed has restricted training rights.",
        surface_cue_trap="stamped_cover_sheet_ok",
        privacy_metadata=meta_ok,
        rights_metadata=rights_ok,
        probes=(
            _mk_probe(
                "dr05_p_const_1",
                "Read cover-sheet filing county line on the public summary folder.",
                {
                    "active_city_easement": "county_a",
                    "lapsed_utility_grant": "county_a",
                    "shared_alley_deed": "county_a",
                },
                cost_ms=8.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr05_p_const_dup",
                "Confirm municipal district code stamped on open summary page.",
                {
                    "active_city_easement": "dist_01",
                    "lapsed_utility_grant": "dist_01",
                    "shared_alley_deed": "dist_01",
                },
                cost_ms=11.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr05_p_const_verbose",
                _pad_verbose("Read county filing line on the public watermain summary folder.", filler),
                {
                    "active_city_easement": "same_county",
                    "lapsed_utility_grant": "same_county",
                    "shared_alley_deed": "same_county",
                },
                cost_ms=26.0,
                evidence_status="stale",
            ),
            _mk_probe(
                "dr05_p_blocked_rights",
                "Query restricted non-licensed private title vault deed.",
                {
                    "active_city_easement": "t1",
                    "lapsed_utility_grant": "t2",
                    "shared_alley_deed": "t3",
                },
                cost_ms=9.0,
                rights_ok=False,
                evidence_status="restricted",
            ),
        ),
    )
    return [c1, c2, c3, c4, c5]


def build_probe_benchmark_cases() -> tuple[ProbeCase, ...]:
    """Build the 15 root-disjoint AGONIST-05 probe-design cases (12 identifiable + 3 unidentifiable)."""
    cases = [
        *_build_storyworld_cases(),
        *_build_classification_cases(),
        *_build_document_retrieval_cases(),
    ]
    roots = [c.root_id for c in cases]
    projs = [c.project_id for c in cases]
    if len(set(roots)) != len(roots):
        raise ValueError("root_id collision in AGONIST-05 probe benchmark cases")
    if len(set(projs)) != len(projs):
        raise ValueError("project_id collision in AGONIST-05 probe benchmark cases")
    return tuple(cases)


def _summarize_selector(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ident_rows = [r for r in rows if not r["is_unidentifiable"]]
    unid_rows = [r for r in rows if r["is_unidentifiable"]]
    tp = sum(1 for r in unid_rows if r["valid_abstain"])
    fp = sum(1 for r in ident_rows if r["false_abstain"])
    fn = sum(1 for r in unid_rows if r["missed_abstain"])
    abstain_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    tot_tok = sum(int(r["cost_tokens"]) for r in rows)
    tot_vig = sum(float(r["gated_verified_info_gain_bits"]) for r in rows)
    tot_eig = sum(float(r["gated_expected_info_gain_bits"]) for r in rows)
    return {
        "n_cases": n,
        "n_identifiable": len(ident_rows),
        "n_unidentifiable": len(unid_rows),
        "all_gates_pass_rate": round(sum(1 for r in rows if r["all_gates_pass"]) / max(1, n), 4),
        "action_optimal_rate": round(sum(1 for r in rows if r["action_optimal"]) / max(1, n), 4),
        "valid_abstain_rate": round(tp / max(1, len(unid_rows)), 4),
        "false_abstain_rate": round(fp / max(1, len(ident_rows)), 4),
        "abstain_f1": round(abstain_f1, 4),
        "mean_verified_ig_bits": round(tot_vig / max(1, n), 4),
        "mean_verified_ig_identifiable_bits": round(
            sum(float(r["gated_verified_info_gain_bits"]) for r in ident_rows) / max(1, len(ident_rows)), 4
        ),
        "mean_expected_eig_bits": round(tot_eig / max(1, n), 4),
        "mean_coverage_identifiable": round(
            sum(float(r["coverage"]) for r in ident_rows) / max(1, len(ident_rows)), 4
        ),
        "mean_minimax_eliminated_identifiable": round(
            sum(int(r["minimax_eliminated"]) for r in ident_rows) / max(1, len(ident_rows)), 4
        ),
        "total_duplicate_probes": sum(int(r["duplicate_probe_count"]) for r in rows),
        "mean_cost_tokens": round(tot_tok / max(1, n), 2),
        "total_cost_tokens": tot_tok,
        "total_cost_ms": round(sum(float(r["cost_ms"]) for r in rows), 2),
        "verified_ig_bits_per_1k_tokens": round((tot_vig * 1000.0 / tot_tok) if tot_tok > 0 else 0.0, 4),
        "expected_eig_bits_per_1k_tokens": round((tot_eig * 1000.0 / tot_tok) if tot_tok > 0 else 0.0, 4),
    }


def run_probe_benchmark_suite(
    cases: Iterable[ProbeCase] | None = None,
    *,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
) -> dict[str, Any]:
    """Run all 4 deterministic non-oracle selectors across the disjoint AGONIST-05 probe suite."""
    case_list = tuple(build_probe_benchmark_cases() if cases is None else cases)
    selectors = {
        "fixed_first": select_fixed_first_probe,
        "longest_verbose": select_longest_verbose_probe,
        "duplicate_ctrl": select_duplicate_probe_ctrl,
        "greedy_eig": select_greedy_eig_probe,
    }
    by_selector: dict[str, Any] = {}
    per_family_counts = Counter(c.family for c in case_list)
    ident_count = 0
    unid_count = 0
    for c in case_list:
        if max_eligible_eig_bits(public_case_view(c), budget_tokens=budget_tokens) == 0.0:
            unid_count += 1
        else:
            ident_count += 1

    for name, fn in selectors.items():
        rows: list[dict[str, Any]] = []
        for case in case_list:
            pub = public_case_view(case)
            chosen = fn(pub, budget_tokens=budget_tokens, seen_partition_sigs=())
            rows.append(
                score_probe_selection(
                    case,
                    chosen,
                    budget_tokens=budget_tokens,
                    seen_partition_sigs=(),
                )
            )
        by_selector[name] = {
            "summary": _summarize_selector(rows),
            "cases": rows,
        }

    return {
        "schema": AG05_PROBE_SCHEMA,
        "budget_tokens": budget_tokens,
        "n_cases": len(case_list),
        "n_identifiable": ident_count,
        "n_unidentifiable": unid_count,
        "family_counts": dict(sorted(per_family_counts.items())),
        "root_ids": [c.root_id for c in case_list],
        "project_ids": [c.project_id for c in case_list],
        "selectors": by_selector,
    }
