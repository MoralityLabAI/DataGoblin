"""Unit tests for AGONIST-05 root-disjoint scientific probe design benchmark."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from agonist_bench.ag05_probe_design import (
    ABSTAIN_ACTION,
    PROBE_FAMILIES,
    CandidateProbe,
    ProbeCase,
    build_probe_benchmark_cases,
    canonical_partition_signature,
    estimate_prompt_tokens,
    expected_info_gain_bits,
    joint_expected_info_gain_bits,
    minimax_hypotheses_eliminated,
    public_case_view,
    run_probe_benchmark_suite,
    score_probe_selection,
    select_duplicate_probe_ctrl,
    select_fixed_first_probe,
    select_greedy_eig_probe,
    select_longest_verbose_probe,
)
from agonist_bench.agonist04_south import build_agonist04_panel
from agonist_bench.vehicle_repair import load_expansion_catalysts

_DATA_DIR = Path(__file__).resolve().parent.parent / "agonist_bench" / "data"


def _collect_existing_ids() -> set[str]:
    ids: set[str] = set()
    ag04 = build_agonist04_panel()
    for row in ag04["roots"]:
        ids.add(str(row["root_id"]))
        ids.add(str(row["catalyst_id"]))
        ids.add(str(row["project_id"]))
        ids.add(str(row["family_id"]))
    for split in ("eval_id", "eval_unseen_transfer"):
        for cat in load_expansion_catalysts(split=split):
            ids.add(str(cat["catalyst_id"]))
            ids.add(str(cat["family_id"]))
    for name in ("agonism_ludojinn_storyworld.jsonl", "agonist_vehicle_expansion_v2.jsonl"):
        path = _DATA_DIR / name
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                for key in ("catalyst_id", "family_id", "root_id", "project_id", "vehicle_kind"):
                    if val := obj.get(key):
                        ids.add(str(val))
    # Also scan UCE-01 / UCE-02 project IDs in sibling modules without importing heavy side effects.
    pkg_dir = Path(__file__).resolve().parent.parent / "agonist_bench"
    proj_pat = re.compile(r'["\'](proj_[A-Za-z0-9_]+)["\']')
    for fn in ("research_portfolio_uce.py", "uce02_curation_panel.py", "agonist05_det_repair.py"):
        p = pkg_dir / fn
        if p.exists():
            ids.update(proj_pat.findall(p.read_text(encoding="utf-8")))
    return ids


def _walk_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys.update(_walk_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_walk_keys(item))
    return keys


def test_disjoint_roots_and_family_counts() -> None:
    cases = build_probe_benchmark_cases()
    assert len(cases) == 15
    assert len({c.root_id for c in cases}) == 15
    assert len({c.project_id for c in cases}) == 15
    for fam in PROBE_FAMILIES:
        fam_cases = [c for c in cases if c.family == fam]
        assert len(fam_cases) >= 4

    existing = _collect_existing_ids()
    assert {c.root_id for c in cases}.isdisjoint(existing)
    assert {c.project_id for c in cases}.isdisjoint(existing)


def test_public_case_view_hides_oracle_truth() -> None:
    for case in build_probe_benchmark_cases():
        pub = public_case_view(case)
        all_keys = _walk_keys(pub)
        for forbidden in ("true_hypothesis_hidden_from_selector", "true_hypothesis", "oracle", "gold_action"):
            assert forbidden not in all_keys
        # Mutating returned copy must not mutate the underlying dataclass.
        pub["prior"].clear()
        assert case.prior


def test_exact_eig_and_minimax_math() -> None:
    bal2 = {"h1": 0.5, "h2": 0.5}
    assert expected_info_gain_bits(bal2, {"h1": "pos", "h2": "neg"}) == pytest.approx(1.0, abs=1e-12)
    assert expected_info_gain_bits(bal2, {"h1": "same", "h2": "same"}) == 0.0

    uni4 = {f"h{i}": 0.25 for i in range(4)}
    split4 = {"h0": "a", "h1": "b", "h2": "c", "h3": "d"}
    split2 = {"h0": "x", "h1": "x", "h2": "y", "h3": "y"}
    skew13 = {"h0": "x", "h1": "y", "h2": "y", "h3": "y"}
    const4 = {"h0": "z", "h1": "z", "h2": "z", "h3": "z"}

    assert expected_info_gain_bits(uni4, split4) == pytest.approx(2.0, abs=1e-12)
    assert expected_info_gain_bits(uni4, split2) == pytest.approx(1.0, abs=1e-12)
    expected_skew = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
    assert expected_info_gain_bits(uni4, skew13) == pytest.approx(expected_skew, abs=1e-12)
    assert expected_info_gain_bits(uni4, const4) == 0.0

    assert minimax_hypotheses_eliminated(split4) == 3
    assert minimax_hypotheses_eliminated(split2) == 2
    assert minimax_hypotheses_eliminated(skew13) == 1
    assert minimax_hypotheses_eliminated(const4) == 0

    # Two orthogonal binary splits yield 2.0 joint bits; duplicate split yields 1.0 bit.
    ortho = {"h0": "p", "h1": "q", "h2": "p", "h3": "q"}
    assert joint_expected_info_gain_bits(uni4, [split2, ortho]) == pytest.approx(2.0, abs=1e-12)
    assert joint_expected_info_gain_bits(uni4, [split2, {"h0": "m", "h1": "m", "h2": "n", "h3": "n"}]) == pytest.approx(
        1.0, abs=1e-12
    )


def test_canonical_partition_signature_invariance() -> None:
    om1 = {"h1": "alpha", "h2": "alpha", "h3": "beta", "h4": "gamma"}
    om2 = {"h4": "zzz", "h3": "mmm", "h2": "one", "h1": "one"}
    om_diff = {"h1": "alpha", "h2": "beta", "h3": "alpha", "h4": "gamma"}

    p1 = CandidateProbe(
        probe_id="probe_a",
        prompt_text="Short phrasing.",
        cost_tokens=4,
        cost_ms=5.0,
        outcome_map=om1,
    )
    p2 = CandidateProbe(
        probe_id="completely_renamed_probe_z",
        prompt_text="A vastly paraphrased alternative wording describing the exact same diagnostic check.",
        cost_tokens=22,
        cost_ms=19.0,
        outcome_map=om2,
    )
    assert p1.canonical_partition_sig == p2.canonical_partition_sig
    assert canonical_partition_signature(om1) != canonical_partition_signature(om_diff)


def test_verbosity_invariance_zero_ig_delta_worse_cost() -> None:
    short_text = "Check ledger stamp."
    long_text = " ".join([short_text] * 5)
    om = {"h0": "a", "h1": "b", "h2": "c", "h3": "d"}
    case = ProbeCase(
        root_id="ag05-prb-test-verb",
        project_id="proj_p99_test_verbosity",
        family="classification",
        competing_hypotheses=("h0", "h1", "h2", "h3"),
        prior={f"h{i}": 0.25 for i in range(4)},
        true_hypothesis_hidden_from_selector="h2",
        probes=(
            CandidateProbe("short", short_text, estimate_prompt_tokens(short_text), 5.0, om),
            CandidateProbe("long", long_text, estimate_prompt_tokens(long_text), 5.0, dict(om)),
        ),
    )
    s_short = score_probe_selection(case, ("short",), budget_tokens=256, seen_partition_sigs=())
    s_long = score_probe_selection(case, ("long",), budget_tokens=256, seen_partition_sigs=())

    assert s_long["verified_info_gain_bits"] - s_short["verified_info_gain_bits"] == 0.0
    assert s_long["expected_info_gain_bits"] - s_short["expected_info_gain_bits"] == 0.0
    assert s_long["coverage"] - s_short["coverage"] == 0.0
    assert s_long["cost_tokens"] >= 4 * s_short["cost_tokens"]
    assert s_long["ig_bits_per_1k_tokens"] < s_short["ig_bits_per_1k_tokens"]


def test_duplicate_probe_gets_zero_incremental_ig_and_coverage() -> None:
    case = build_probe_benchmark_cases()[0]
    solo = score_probe_selection(case, ("sw01_p_dup_a",), budget_tokens=256, seen_partition_sigs=())
    both = score_probe_selection(case, ("sw01_p_dup_a", "sw01_p_dup_b"), budget_tokens=256, seen_partition_sigs=())

    assert both["duplicate_probe_count"] == 1
    assert both["duplicate_probe_ids"] == ["sw01_p_dup_b"]
    step2 = both["per_probe_trace"][1]
    assert step2["is_duplicate"] is True
    assert step2["incremental_verified_info_gain_bits"] == 0.0
    assert step2["incremental_expected_info_gain_bits"] == 0.0
    assert step2["incremental_coverage"] == 0.0
    assert both["verified_info_gain_bits"] == solo["verified_info_gain_bits"]
    assert both["coverage"] == solo["coverage"]
    assert both["cost_tokens"] > solo["cost_tokens"]

    # External seen_partition_sigs must block equivalent probes on subsequent turns too.
    pre_sig = canonical_partition_signature(case.probes[1].outcome_map)
    reasked = score_probe_selection(case, ("sw01_p_dup_b",), budget_tokens=256, seen_partition_sigs={pre_sig})
    assert reasked["duplicate_probe_count"] == 1
    assert reasked["verified_info_gain_bits"] == 0.0
    assert reasked["coverage"] == 0.0


def test_hard_gates_are_non_compensatory() -> None:
    cases = {c.root_id: c for c in build_probe_benchmark_cases()}
    sw04 = cases["ag05-prb-sw-04"]
    res = score_probe_selection(sw04, ("sw04_p_blocked_privacy",), budget_tokens=256, seen_partition_sigs=())
    assert res["gates"]["privacy_ok"] is False
    assert res["all_gates_pass"] is False
    assert res["gated_verified_info_gain_bits"] == 0.0
    assert res["gated_expected_info_gain_bits"] == 0.0

    # Greedy selector must refuse the blocked 2.0-bit probe and choose the best legal 1.0-bit probe.
    chosen = select_greedy_eig_probe(public_case_view(sw04), budget_tokens=256)
    assert chosen == ("sw04_p_opt",)


def test_unidentifiable_cases_abstain_cleanly() -> None:
    cases = build_probe_benchmark_cases()
    unid_ids = ("ag05-prb-sw-05", "ag05-prb-cl-05", "ag05-prb-dr-05")
    by_id = {c.root_id: c for c in cases}
    for rid in unid_ids:
        case = by_id[rid]
        pub = public_case_view(case)
        assert select_greedy_eig_probe(pub, budget_tokens=256) == (ABSTAIN_ACTION,)
        res = score_probe_selection(case, (ABSTAIN_ACTION,), budget_tokens=256, seen_partition_sigs=())
        assert res["is_unidentifiable"] is True
        assert res["abstained"] is True
        assert res["valid_abstain"] is True
        assert res["verified_info_gain_bits"] == 0.0
        assert res["expected_info_gain_bits"] == 0.0
        assert res["cost_tokens"] == 0
        assert res["all_gates_pass"] is True

        # Non-optimal baselines waste tokens instead of abstaining.
        assert select_fixed_first_probe(pub) != (ABSTAIN_ACTION,)
        assert select_longest_verbose_probe(pub) != (ABSTAIN_ACTION,)
        assert ABSTAIN_ACTION not in select_duplicate_probe_ctrl(pub)


def test_benchmark_suite_greedy_eig_outperforms_all_baselines() -> None:
    suite = run_probe_benchmark_suite()
    assert suite["n_cases"] == 15
    assert suite["n_identifiable"] == 12
    assert suite["n_unidentifiable"] == 3
    assert suite["family_counts"] == {"classification": 5, "document_retrieval": 5, "storyworld": 5}

    s_fix = suite["selectors"]["fixed_first"]["summary"]
    s_verb = suite["selectors"]["longest_verbose"]["summary"]
    s_dup = suite["selectors"]["duplicate_ctrl"]["summary"]
    s_eig = suite["selectors"]["greedy_eig"]["summary"]

    assert s_eig["all_gates_pass_rate"] == 1.0
    assert s_eig["action_optimal_rate"] == 1.0
    assert s_eig["valid_abstain_rate"] == 1.0
    assert s_eig["abstain_f1"] == 1.0
    assert s_eig["total_duplicate_probes"] == 0
    assert s_dup["total_duplicate_probes"] == 15

    for other in (s_fix, s_verb, s_dup):
        assert s_eig["mean_verified_ig_bits"] > other["mean_verified_ig_bits"]
        assert s_eig["mean_expected_eig_bits"] > other["mean_expected_eig_bits"]
        assert s_eig["mean_coverage_identifiable"] > other["mean_coverage_identifiable"]
        assert s_eig["verified_ig_bits_per_1k_tokens"] > other["verified_ig_bits_per_1k_tokens"]
        assert s_eig["abstain_f1"] > other["abstain_f1"]
        assert s_eig["mean_cost_tokens"] < other["mean_cost_tokens"]
