"""Unit tests for DataGoblin Curation Benchmark v2 (BólèBench + IdeaTaste synthesis)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from datagoblin.curation_bench import (
    ParetoSlotScorer,
    PersonalPriorScorer,
    build_default_scorers,
    build_pair_bank,
    build_prospective_manifest,
    evaluate_population,
    evaluate_regime_populations,
    evaluate_scorer,
    load_shard_ledger,
    score_prospective_manifest,
    shared_error_report,
)
from datagoblin.curation_bench.cli import main as cli_main

INDEX_PATH = Path("papers/pretraining/data/shard_gain_index.json")
SEALED_PATH = Path("papers/pretraining/data/prospective_forecasts_s83_s101.json")


def test_four_lane_ledger_and_pareto_trap() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    assert len(ledger.evaluated) == 66
    assert any(r.shard == 103 for r in ledger.evaluated)
    assert any(r.shard == 104 for r in ledger.prospective)
    by_s = ledger.by_shard()

    # Phase I bounce must include all 4 lanes for both TPU and GPU
    for wcls in ("TPU", "GPU"):
        for lane in ("rt", "tc", "swe", "ot3", "overall"):
            assert lane in ledger.phase1_bounce_mnats[wcls]

    # shard_78 is Pareto-safe (+52.4 rttc, ot3=-11.1 >= -15)
    s78 = by_s[78]
    assert s78.gain_rttc_mnats is not None and s78.gain_rttc_mnats > 50.0
    assert s78.is_pareto_safe is True

    # shard_79 is a Pareto trap: +52.5 rttc but -97.2 ot3 collapse -> FAIL
    s79 = by_s[79]
    assert s79.gain_rttc_mnats is not None and s79.gain_rttc_mnats > 50.0
    assert s79.gain_ot3_mnats is not None and s79.gain_ot3_mnats < -90.0
    assert s79.is_pareto_safe is False
    assert s79.pareto_utility_mnats is not None and s78.pareto_utility_mnats is not None
    assert s78.pareto_utility_mnats > s79.pareto_utility_mnats

    # Full Monty shard_103 delivers strong positive rt gain even at tail anneal LR
    s103 = by_s[103]
    assert s103.gain_rt_mnats is not None and s103.gain_rt_mnats > 45.0
    assert s103.is_pareto_safe is True


def test_bole_tracks_tie_symmetry_and_replay_invariants() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    mature = ledger.mature_evaluated(54, 91)
    bank = build_pair_bank(mature, target="rttc", tie_floor_mnats=5.0)
    assert len(bank) > 400
    assert all(item.gap_mnats >= 5.0 for item in bank)

    prior = PersonalPriorScorer()
    card = evaluate_scorer(prior, mature, bank, target="rttc", replay_pools=200)
    # Exact tie handling must guarantee 100% mirror swap consistency and near-zero silent margin
    assert card.order_swap_consistency == 1.0
    assert card.heuristic_silent_margin is not None
    assert abs(card.heuristic_silent_margin) < 0.02
    assert card.track_override_prior == 0.0
    for rep in card.selection_replay:
        assert rep.oracle_mean_mnats >= rep.random_mean_mnats
        assert 0.0 <= rep.copeland_top1_rate <= 1.0


def test_shared_error_report_excludes_confound_audit() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    mature = ledger.mature_evaluated(54, 91)
    bank = build_pair_bank(mature, target="rttc")
    scorers = build_default_scorers(ledger.constant_lr_evaluated(32, 91))
    cards = [evaluate_scorer(sc, mature, bank, target="rttc", replay_pools=100) for sc in scorers]
    se = shared_error_report(cards)
    assert "audit_earlier_shard_slope" not in se["scorers"]
    assert se["n_scorers"] == len(scorers) - 1
    assert se["n_pairs"] == len(bank)


def test_ideataste_two_level_population_metrics() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    it = evaluate_regime_populations(ledger.evaluated, ledger.prospective)
    pops = {p["population_name"]: p for p in it["populations"]}

    sci = pops["phase2_science_pdf_swe (s77,s82..91)"]
    full_monty = pops["full_monty_neurips_tsinghua (s102..103)"]

    # Level-2 concrete recipe match must rank Full Monty clearly above pure science_pdf_swe
    assert (
        full_monty["level2_concrete_recipe"]["match_recipe_weighted"]
        > sci["level2_concrete_recipe"]["match_recipe_weighted"]
    )
    for pop in pops.values():
        assert 0.0 <= pop["level1_source_selection"]["match_source_weighted"] <= 1.0
        assert 0.0 <= pop["level1_source_selection"]["diversity_source_qs"] <= 1.0
        assert 0.0 <= pop["level2_concrete_recipe"]["match_recipe_weighted"] <= 1.0

    ref_profs = [r.profile for r in ledger.evaluated[:6]]
    rep = evaluate_population("self_test", ref_profs, ref_profs, leave_one_out=True)
    assert 0.0 < rep.match_source_weighted <= 1.0


def test_sealed_s83_s101_prospective_commitment_and_tamper_guard() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    sealed = json.loads(SEALED_PATH.read_text(encoding="utf-8"))
    realized_pre_hs = [r for r in ledger.evaluated if 83 <= r.shard <= 97]

    # Sealed commitment must verify intact and learned_pareto_slot_oof must crush prior_science_pdf
    graded = score_prospective_manifest(sealed, realized_pre_hs, target="pareto_utility")
    res = graded["scorer_results"]
    assert res["learned_pareto_slot_oof"]["accuracy"] > 0.70
    assert res["prior_science_pdf"]["accuracy"] < 0.35

    # Tampering must fail closed
    tampered = copy.deepcopy(sealed)
    tampered["shard_forecasts"]["prior_personal_sieve"]["shard_83"]["pred_utility_mnats"] = 999.0
    with pytest.raises(ValueError, match="commitment_sha256 mismatch"):
        score_prospective_manifest(tampered, realized_pre_hs)

    # Fresh manifest builder still emits valid SHA-256 commitment
    fresh = build_prospective_manifest(ledger, [PersonalPriorScorer(), ParetoSlotScorer(ledger.evaluated)])
    assert len(fresh["commitment_sha256"]) == 64


def test_cli_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "bench.json"
    out_grade = tmp_path / "grade.json"
    out_md = tmp_path / "bench.md"
    rc = cli_main([
        "--index",
        str(INDEX_PATH),
        "--sealed-prospective",
        str(SEALED_PATH),
        "--out-json",
        str(out_json),
        "--out-grade",
        str(out_grade),
        "--out-md",
        str(out_md),
        "--replay-pools",
        "100",
    ])
    assert rc == 0
    assert out_json.exists() and out_grade.exists() and out_md.exists()
    assert "Zero-Leakage Post-Cutoff Grade" in out_md.read_text(encoding="utf-8")
