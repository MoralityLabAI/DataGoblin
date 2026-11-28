"""Independent mathematical and smoke tests for EPD-02 through EPD-06."""
from fractions import Fraction as F

import pytest

from datagoblin.training_gym.hg_epd_01 import Config
from datagoblin.training_gym.hg_epd_extensions import (
    LearnedGatedEpistemicNet,
    compute_continuation_quotient,
    dynamic_hmm_filter,
    exact_blindspot_oracle,
    run_epd02_gating_experiment,
    run_epd03_reliability_experiment,
    run_epd04_memory_experiment,
    run_epd05_dynamic_agents_experiment,
    run_epd06_adaptive_stopping_experiment,
)


def test_epd03_blindspot_oracle_and_cpf_bounds():
    # Repeating the same source 4 times retains higher uncertainty than 4 independent sources
    p0, beta, acc = F(1, 2), F(1, 4), F(3, 4)
    same = exact_blindspot_oracle(prior_a_pos=p0, beta_blindspot=beta, indep_acc=acc, observations=[(0, -1)] * 4)
    diff = exact_blindspot_oracle(prior_a_pos=p0, beta_blindspot=beta, indep_acc=acc, observations=[(0, -1), (1, -1), (2, -1), (3, -1)])
    assert F(same["posterior_a_pos"]) > F(diff["posterior_a_pos"]) > F(1, 82)
    # Blindspot posterior rises strongly on 4 identical reports from one source
    assert F(same["source_blindspot_posteriors"]["0"]) > beta


def test_epd04_continuation_quotient_and_online_width():
    res = run_epd04_memory_experiment()
    # On opaque + consult_only, decision-value continuation width collapses to 1 at every depth
    # while observation-predictive PSR still tracks engine posterior at t=1!
    assert res["opaque_consult_only"]["by_depth"]["t=2"]["value_continuation_classes"] == 1
    assert res["opaque_consult_only"]["by_depth"]["t=1"]["value_continuation_classes"] == 1
    assert res["opaque_consult_only"]["by_depth"]["t=1"]["psr_observation_classes"] > 1
    assert res["opaque_consult_only"]["by_depth"]["t=2"]["reachable_posterior_states"] > 1
    # Majority-of-3 terminal vs online separation
    assert res["online_vs_terminal_witness"]["terminal_2block_regret"] == "0"
    assert res["online_vs_terminal_witness"]["online_2state_automaton_regret"] == "1/8"


def test_epd05_dynamic_hmm_filter_exact_and_opaque_invariance():
    # On opaque burst (acc=1/2) with hazard=0, posterior is strictly invariant
    seq_opaque = [(1, F(1, 2)), (-1, F(1, 2)), (-1, F(1, 2)), (-1, F(1, 2))]
    ps = dynamic_hmm_filter(prior_pos=F(3, 4), hazard_flip=F(0), obs_seq=seq_opaque)
    assert all(p == F(3, 4) for p in ps)

    # With nonzero hazard and persistent -1 informative reports, posterior crosses below 1/2
    seq_flip = [(-1, F(3, 4))] * 4
    ps_flip = dynamic_hmm_filter(prior_pos=F(3, 4), hazard_flip=F(1, 8), obs_seq=seq_flip)
    assert ps_flip[-1] < F(1, 2)


def test_epd02_epd03_epd05_epd06_smoke():
    r2 = run_epd02_gating_experiment(seeds=(137,), steps=4, count=2, eval_count=2, horizon=3, width=16, loops=2)
    assert len(r2["records"]) == 4
    # Oracle gate has exactly 0.0 opaque posterior drift
    oracle_rec = next(r for r in r2["records"] if r["mode"] == "oracle")
    assert oracle_rec["eval"]["dev"]["opaque_drift"] == 0.0

    r3 = run_epd03_reliability_experiment(steps=10)
    assert r3["metrics"]["exact_oracle"]["repeat_brier"] <= r3["metrics"]["naive_iid_filter"]["repeat_brier"] + 0.05

    r5 = run_epd05_dynamic_agents_experiment(steps=10)
    assert set(r5["by_regime"]) == {"static_opaque_burst", "dynamic_regime_flip", "mixed_shift_and_burst"}

    r6 = run_epd06_adaptive_stopping_experiment(steps=4, count=2, eval_count=2, horizon=3, width=16, max_loops=3)
    assert 1.0 <= r6["eval"]["dev"]["mean_loops_all"] <= 3.0
