"""Unit tests for DataGoblin Curation Benchmark v2 (BólèBench + IdeaTaste synthesis)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from datagoblin.curation_bench import (
    ParetoSlotScorer,
    PersonalPriorScorer,
    ShardRecord,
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


def test_four_lane_ledger_and_pareto_trap() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    assert len(ledger.evaluated) == 46
    assert len(ledger.prospective) == 19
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


def test_bole_tracks_tie_symmetry_and_replay_invariants() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    mature = ledger.mature_evaluated(54)
    bank = build_pair_bank(mature, target="rttc", tie_floor_mnats=5.0)
    assert len(bank) == 218
    assert all(item.gap_mnats >= 5.0 for item in bank)

    prior = PersonalPriorScorer()
    card = evaluate_scorer(prior, mature, bank, target="rttc", replay_pools=200)
    # Exact tie handling must guarantee 100% mirror swap consistency and near-zero silent margin
    assert card.order_swap_consistency == 1.0
    assert card.heuristic_silent_margin is not None
    assert abs(card.heuristic_silent_margin) < 0.02
    assert card.track_override_prior == 0.0
    # Oracle must strictly dominate random in one-of-k replay
    for rep in card.selection_replay:
        assert rep.oracle_mean_mnats >= rep.random_mean_mnats
        assert 0.0 <= rep.copeland_top1_rate <= 1.0


def test_shared_error_report_excludes_confound_audit() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    mature = ledger.mature_evaluated(54)
    bank = build_pair_bank(mature, target="rttc")
    scorers = build_default_scorers(ledger.evaluated)
    cards = [evaluate_scorer(sc, mature, bank, target="rttc", replay_pools=100) for sc in scorers]
    se = shared_error_report(cards)
    assert "audit_earlier_shard_slope" not in se["scorers"]
    assert se["n_scorers"] == len(scorers) - 1
    assert se["n_pairs"] == len(bank)


def test_ideataste_two_level_population_metrics() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    it = evaluate_regime_populations(ledger.evaluated, ledger.prospective)
    pops = {p["population_name"]: p for p in it["populations"]}

    sci_upcoming = pops["upcoming_s83_s91_science_pdf_swe"]
    anneal_upcoming = pops["upcoming_s92_s101_dec2026_anneal"]

    # Level-2 concrete recipe match must rank dec2026_1b_anneal clearly above pure science_pdf_swe
    assert (
        anneal_upcoming["level2_concrete_recipe"]["match_recipe_weighted"]
        > sci_upcoming["level2_concrete_recipe"]["match_recipe_weighted"]
    )
    # Both Level-1 and Level-2 metrics stay bounded in [0, 1]
    for pop in pops.values():
        assert 0.0 <= pop["level1_source_selection"]["match_source_weighted"] <= 1.0
        assert 0.0 <= pop["level1_source_selection"]["diversity_source_qs"] <= 1.0
        assert 0.0 <= pop["level2_concrete_recipe"]["match_recipe_weighted"] <= 1.0

    # Self-match leave-one-out sanity check
    ref_profs = [r.profile for r in ledger.evaluated[:6]]
    rep = evaluate_population("self_test", ref_profs, ref_profs, leave_one_out=True)
    assert 0.0 < rep.match_source_weighted <= 1.0


def test_prospective_commitment_tamper_detection_and_scoring() -> None:
    ledger = load_shard_ledger(INDEX_PATH)
    scorers = [PersonalPriorScorer(), ParetoSlotScorer(ledger.evaluated)]
    manifest = build_prospective_manifest(ledger, scorers)
    assert manifest["status"] == "SEALED_PRE_EXECUTION"
    assert len(manifest["commitment_sha256"]) == 64

    # Tampering must fail closed
    tampered = copy.deepcopy(manifest)
    tampered["shard_forecasts"]["prior_personal_sieve"]["shard_83"]["pred_utility_mnats"] = 999.0
    with pytest.raises(ValueError, match="commitment_sha256 mismatch"):
        score_prospective_manifest(tampered, [])

    # Synthetic realization check (anneal beats science_pdf_swe by +30 mnats)
    realized: list[ShardRecord] = []
    for r in ledger.prospective[:4] + ledger.prospective[-4:]:
        val = 25.0 if r.regime == "dec2026_1b_anneal" else -10.0
        realized.append(
            ShardRecord(
                shard=r.shard,
                shard_name=r.shard_name,
                regime=r.regime,
                signal_type="synthetic_test",
                worker="TPU",
                profile=r.profile,
                gain_rt_mnats=val,
                gain_tc_mnats=val,
                gain_rttc_mnats=val,
                gain_swe_mnats=5.0,
                gain_ot3_mnats=5.0,
                gain_overall_mnats=val,
                stage_expected_rttc_mnats=0.0,
                resid_rttc_mnats=val,
                pareto_utility_mnats=val,
                resid_pareto_utility_mnats=val,
                min_lane_gain_mnats=min(val, 5.0),
                is_pareto_safe=val > 0.0,
            )
        )
    graded = score_prospective_manifest(manifest, realized, target="pareto_utility")
    assert graded["scorer_results"]["learned_pareto_slot_oof"]["accuracy"] == 1.0


def test_cli_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "bench.json"
    out_prosp = tmp_path / "prosp.json"
    out_md = tmp_path / "bench.md"
    rc = cli_main([
        "--index",
        str(INDEX_PATH),
        "--out-json",
        str(out_json),
        "--out-prospective",
        str(out_prosp),
        "--out-md",
        str(out_md),
        "--replay-pools",
        "100",
    ])
    assert rc == 0
    assert out_json.exists() and out_prosp.exists() and out_md.exists()
    assert "BólèBench" in out_md.read_text(encoding="utf-8")
