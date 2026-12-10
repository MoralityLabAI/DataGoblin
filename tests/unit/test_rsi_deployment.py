"""RSI-RUNTIME-02 control-flow tests with deterministic mock evidence."""
from contextlib import contextmanager
from dataclasses import dataclass

from Agonist.cpu_runner.rsi_deployment import compare_pair, run_deployment


@dataclass(frozen=True)
class Profile:
    name: str


class Factory:
    def __init__(self, fail=None, restore=False):
        self.live = 0
        self.loads = 0
        self.closes = 0
        self.fail = fail
        self.restore = restore

    def model(self):
        assert self.live == 0, "overlapping model allocation"
        self.live += 1
        self.loads += 1
        return self

    def close(self):
        assert self.live == 1
        self.live -= 1
        self.closes += 1

    def evaluator(self, model):
        assert model is self and self.live == 1
        return self

    def oracle(self, profile):
        return profile.name

    @contextmanager
    def pool(self, profile):
        yield profile, 0.01

    def check(self, pool, profile, oracle):
        return not self.restore and pool.name == profile.name == oracle, 0.0

    def trial(self, profile, oracle):
        assert self.live == 1 and oracle == "baseline"
        return {"parity": profile.name != self.fail, "setup_s": 0.02, "verification_s": 0.03,
                "prefill_s": 0.04, "decode_s": 0.05, "decode_tokens": 4}


def test_matched_load_counts_and_order():
    f = Factory()
    out = run_deployment(f.model, f.evaluator, Profile("baseline"), [Profile("x"), Profile("y")],
                         repeats=3, budget_s=60)
    assert out["fully_matched"]
    assert out["completed_pairs"] == 3
    assert f.loads == f.closes == 10  # shared oracle + 3 * (one resident + two cold)
    assert f.live == 0
    for i, pair in enumerate(out["pairs"]):
        arms = pair["arms"]
        assert arms[0]["mode"] == ("resident" if i % 2 == 0 else "cold_model")
        assert arms[0]["decode_tokens"] == arms[1]["decode_tokens"] == 8
        assert [x["profile"] for x in arms[0]["trials"]] == [x["profile"] for x in arms[1]["trials"]]
        assert pair["cold_over_resident"]["decode_s"] == 1
    assert out["pairs"][1]["arms"][0]["trials"][0]["profile"] == {"name": "y"}


def test_failed_candidate_never_counted():
    f = Factory(fail="y")
    out = run_deployment(f.model, f.evaluator, Profile("baseline"), [Profile("x"), Profile("y")],
                         repeats=3, budget_s=60)
    assert out["completed_pairs"] == 0
    assert not out["fully_matched"]
    assert out["pairs"][0]["arms"][0]["failure_stage"] == "parity"
    assert out["pairs"][0]["cold_over_resident"] is None
    assert f.live == 0 and f.loads == f.closes


def test_restore_failure_stops_campaign():
    f = Factory(restore=True)
    out = run_deployment(f.model, f.evaluator, Profile("baseline"), [Profile("x")],
                         repeats=3, budget_s=60)
    assert out["pairs"][0]["arms"][0]["failure_stage"] == "restore"
    assert f.live == 0 and out["completed_pairs"] == 0


def test_compare_rejects_missing_or_incomplete_arms():
    assert compare_pair([]) is None
    assert compare_pair([{"mode": "resident", "complete": False},
                         {"mode": "cold_model", "complete": True}]) is None
