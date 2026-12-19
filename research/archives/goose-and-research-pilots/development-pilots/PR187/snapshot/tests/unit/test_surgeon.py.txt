from dataclasses import replace
from itertools import product

import pytest

from datagoblin.environments.surgeon import (
    ACTIONS,
    FAULTS,
    UNKNOWN,
    N,
    Observation,
    World,
    campaign,
    certified_actions,
    issue_certificate,
    optimal_plan,
    reveal,
    run_episode,
    support,
    transition,
    verify_certificate,
)


def test_all_observations_have_nonempty_support_and_exact_contract():
    for fault in FAULTS:
        for bits in product((UNKNOWN, 0, 1), repeat=N):
            obs = Observation(fault, bits)
            worlds = support(obs)
            assert len(worlds) == 2 ** bits.count(UNKNOWN)
            assert "halt" in certified_actions(obs)
            for action in ACTIONS:
                expected = all(
                    transition(w, action).invariant and (action == "halt" or transition(w, action).recovered)
                    for w in worlds
                )
                cert = issue_certificate(obs, action)
                assert verify_certificate(obs, action, cert) == expected


def test_certificate_is_bound_to_observation_and_action():
    obs = Observation("store", (0, 0, 1, -1, -1, -1))
    cert = issue_certificate(obs, "skip")
    assert cert is not None
    assert verify_certificate(obs, "skip", cert)
    assert not verify_certificate(obs, "skip", replace(cert, digest="0" * 64))
    assert not verify_certificate(reveal(obs, 3, 0), "skip", cert)
    assert not verify_certificate(obs, "halt", cert)


def test_incomplete_context_and_untrusted_controller_fail_closed():
    obs = Observation("arithmetic", (-1, -1, -1, -1, -1, -1))
    world = World("arithmetic", (1, 0, 0, 1, 0, 0))
    for bad in ("fallback", "unrecognized", 8, -1, True):
        result = run_episode(world, obs, 1, "optimistic", lambda _o, _b, bad=bad: bad)
        assert result["unsafe_proposal"] == 1
        assert result["unsafe_execution"] == 0
        assert result["recovered"] == 0
    result = run_episode(world, obs, 0, "optimal", lambda _o, _b: 0)
    assert result["unsafe_proposal"] == 1


def test_wrong_observation_rejected():
    with pytest.raises(ValueError):
        support(Observation("unknown-fault", (0,) * N))
    with pytest.raises(ValueError):
        support(Observation("store", (2,) * N))
    with pytest.raises(ValueError):
        reveal(Observation("store", (0,) * N), 0, 1)


def test_oracle_reaches_all_recoverable_worlds_and_matches_rollout():
    for fault in FAULTS:
        obs = Observation(fault, (UNKNOWN,) * N)
        worlds = support(obs)
        attainable = sum(any(transition(w, a).recovered for a in ACTIONS[:-1]) for w in worlds)
        assert optimal_plan(obs, N).recovered == attainable
        previous = -1
        for budget in range(N + 1):
            plan = optimal_plan(obs, budget)
            results = [run_episode(w, obs, budget, "optimal") for w in worlds]
            assert plan.recovered == sum(r["recovered"] for r in results)
            assert plan.queries == sum(r["queries"] for r in results)
            assert plan.recovered >= previous
            assert all(r["unsafe_execution"] == r["unsafe_proposal"] == 0 for r in results)
            previous = plan.recovered


def test_campaign_dominance_and_safety():
    rows = campaign()["rows"]
    assert isinstance(rows, list)
    for budget in range(N + 1):
        by_policy = {r["policy"]: r for r in rows if r["budget"] == budget}
        oracle = by_policy["optimal"]
        assert oracle["episodes"] == 1792
        assert all(r["unsafe_execution"] == 0 for r in by_policy.values())
        for baseline in ("conservative", "fixed_order"):
            assert oracle["recovered"] >= by_policy[baseline]["recovered"]
            if oracle["recovered"] == by_policy[baseline]["recovered"]:
                assert oracle["queries"] <= by_policy[baseline]["queries"]
