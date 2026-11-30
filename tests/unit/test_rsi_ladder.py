"""RSI-03..06 offline contract tests; these generate no promotion evidence."""
from contextlib import contextmanager

import pytest

from Agonist.cpu_runner.rsi_export import export_receipt
from Agonist.cpu_runner.rsi_runtime import Profile
from Agonist.cpu_runner.rsi_search import amortization, retrieval_context, search, select
from Agonist.cpu_runner.rsi_worker import digest, matched_ratio


class FakeEvaluator:
    def oracle(self, profile):
        return profile

    @contextmanager
    def pool(self, profile):
        yield profile, 0.0

    def check(self, pool, profile, oracle):
        return pool == profile == oracle, 0.0

    def trial(self, profile, oracle):
        return {"parity": True, "decode_s": 1.0 / profile.threads}


def test_control_search_and_fixed_oracle():
    result = search(FakeEvaluator(), Profile("auto", 1), [Profile("auto", 2), Profile("auto", 3)],
                    repeats=3, budget_s=60, min_gain=0.03, max_proposals=2, seed=7,
                    arms=["autotune", "uniform"], context={}, fixture=True)
    assert result["fully_run"]
    for arm in result["arms"]:
        assert arm["eligible_count"] == 2
        assert arm["best_observed_speedup"] == 3
        assert arm["fixture"]


def test_agent_cannot_select_outside_catalog():
    catalog = [Profile("auto", 2)]

    def complete(*_):
        return {"id": 99, "reason": "unreviewed"}

    import random

    with pytest.raises(ValueError):
        select("agent", [0], catalog, [], rng=random.Random(0), complete=complete,
               context={}, phases=[], retrieved=[], timeout_s=1)


def test_memory_filter_and_economics():
    common = {"verified": True, "fixture": False, "context": {"a": 1}, "root_hashes": ["a"],
              "median_speedup": 1.5, "profile": {"isa": "auto"}, "verdict": "eligible_confirmation"}
    rows = retrieval_context([{"split": "train", **common}, {"split": "dev", **common},
                              {"split": "train", **common, "root_hashes": ["b"]}], {"a": 1}, {"a"})
    assert len(rows) == 1
    assert amortization(3, 2, 20, 40) == {"saved_cpu_s": 40, "return_ratio": 2, "break_even_requests": 20}


def test_process_match_rejects_mismatched_tokens():
    hot = {"complete": True, "process_wall_s": 1.0,
           "rows": [{"profile": {"id": 1}, "trial": {"decode_tokens": 3}}]}
    cold = [{"complete": True, "process_wall_s": 2.0,
             "rows": [{"profile": {"id": 1}, "trial": {"decode_tokens": 3}}]}]
    assert matched_ratio(hot, cold) == 2
    cold[0]["rows"][0]["trial"]["decode_tokens"] = 4
    assert matched_ratio(hot, cold) is None
    with pytest.raises(ValueError):
        digest("unverified")


def test_export_requires_independent_real_train_approval():
    profile = {"isa": "auto", "threads": 2, "affinity": "os_default"}
    pairs = [{"A": {"parity": True}, "B": {"parity": True}} for _ in range(3)]
    evidence = {"verdict": "eligible_confirmation", "restored": True, "failure_type": None,
                "paired_speedups": [1.1, 1.2, 1.1], "median_speedup": 1.1, "trials": pairs}
    trial = {"attempt": 0, "candidate_id": 0, "profile": profile, "eligible": True, "evidence": evidence}
    receipt = {"schema": "rsi-runtime-search-v1", "fixture": False, "split": "train", "root_hashes": ["a"],
               "repeats": 3, "min_gain": 0.03, "requested_profiles": [profile],
               "search": {"context": {}, "arms": [{"arm": "agent", "trials": [trial]}]}}
    approval = {"independently_verified": True, "reviewer": "test-fixture", "receipt_sha256": "a" * 64,
                "trials": [{"arm": "agent", "attempt": 0}]}
    rows = export_receipt(receipt, approval, {"a"}, {"b"})
    assert len(rows) == 1 and rows[0]["verified"]
    assert '"id": 0' in rows[0]["messages"][2]["content"]
    for changed in ({"fixture": True}, {"split": "dev"}, {"split": "confirm"}, {"root_hashes": ["b"]}):
        with pytest.raises(ValueError):
            export_receipt({**receipt, **changed}, approval, {"a"}, {"b"})
    with pytest.raises(ValueError):
        export_receipt(receipt, {**approval, "independently_verified": False}, {"a"}, {"b"})
