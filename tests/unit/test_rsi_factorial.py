"""Factorial evidence contracts, without model weights or native binaries."""
from collections import Counter
from itertools import pairwise

from Agonist.cpu_runner.rsi_factorial import ARMS, ORDERS, block_ratios, summarize
from Agonist.cpu_runner.rsi_runtime import Profile


def _results(profiles):
    times = {"control": 10.0, "split": 8.0, "pair": 5.0, "both": 4.0}
    return {a: {"complete": True, "rows": [
        {"profile": vars(p), "restored": True,
         "trial": {"parity": True, "decode_tokens": 8, "decode_s": times[a]}}
        for p in profiles]} for a in ARMS}


def test_balanced_order():
    assert all(Counter(order[i] for order in ORDERS) == Counter(ARMS) for i in range(4))
    adjacent = Counter((a, b) for order in ORDERS for a, b in pairwise(order))
    assert len(adjacent) == 12 and set(adjacent.values()) == {1}


def test_factorial_per_stratum_gate_and_interaction():
    profiles = [Profile("avx512", 1), Profile("avx512", 2)]
    cells = block_ratios(_results(profiles), profiles)
    assert cells is not None
    assert cells[0]["ratios"] == {"split": 1.25, "pair": 2.0, "both": 2.5}
    assert cells[0]["interaction"] == 1.0
    summary = summarize([{"ratios": cells}] * 4, profiles, 4)
    assert summary["fully_matched"]
    assert all(r["arms"]["both"]["speed_gate"] for r in summary["strata"])
    assert not summarize([{"ratios": cells}] * 3, profiles, 4)["strata"][0]["arms"]["both"]["speed_gate"]


def test_unmatched_or_bad_results_refused():
    profiles = [Profile("avx512", 1), Profile("avx512", 2)]
    for key, value in (("decode_tokens", 9), ("decode_s", 0.0), ("decode_s", float("nan")), ("parity", False)):
        data = _results(profiles)
        data["pair"]["rows"][0]["trial"][key] = value
        assert block_ratios(data, profiles) is None
    data = _results(profiles)
    data["both"]["rows"].reverse()
    assert block_ratios(data, profiles) is None


def test_slowest_stratum_not_hidden_by_median():
    profiles = [Profile("avx512", 1), Profile("avx512", 2)]
    cells = []
    for index in range(4):
        data = _results(profiles)
        if index == 0:
            data["both"]["rows"][1]["trial"]["decode_s"] = 10.1
        cells.append({"ratios": block_ratios(data, profiles)})
    summary = summarize(cells, profiles, 4)
    assert summary["strata"][0]["arms"]["both"]["speed_gate"]
    assert summary["strata"][1]["arms"]["both"]["median"] == 2.5
    assert not summary["strata"][1]["arms"]["both"]["speed_gate"]
