"""Causal retrieval, variable-length calibration, and actual learned adapter tests."""
import pytest

torch = pytest.importorskip("torch")

from Agonist.cpu_runner.fg_x6_draft import (  # noqa: E402
    LENGTHS,
    Candidate,
    LongPolicy,
    OnlineLongPolicy,
    SuffixIndex,
    calibrate_candidates,
    choose_candidate,
    fit_adapter,
    fit_context,
)
from Agonist.cpu_runner.speculation import lookup_draft  # noqa: E402


def test_index_matches_original_and_extends_period():
    history = [4, 9, 2, 3, 2, 3, 2, 3]
    index = SuffixIndex(8)
    for end in range(1, len(history)+1):
        index.update(history[:end])
        k, previous = index.match()
        got = [] if k == 0 else history[previous:end][:31]
        assert got == lookup_draft(history[:end], 31)
    options = index.candidates(31)
    assert options[-1].source == "periodic"
    assert options[-1].ids == tuple(([2, 3]*16)[:31])
    with pytest.raises(ValueError, match="nonmonotonic"):
        index.update([4, 8])


def test_long_calibration_disjoint_and_zero_action():
    records = [(str(i), [i+30, 2, 3], [2, 3]*40) for i in range(3)]
    table = fit_context(records[:1])
    scores = calibrate_candidates(records[1:], table)
    costs = {0: 1., **{k: 1.0+k*.05 for k in LENGTHS}}
    policy = LongPolicy(table, scores, costs)
    proposed = policy([30, 2, 3, 2, 3], 31)
    assert proposed == ([2, 3]*16)[:31]
    assert choose_candidate([Candidate("unknown", 0, (2, 3))], scores, costs) == ([], "serial")
    expensive = {0: 1., **dict.fromkeys(LENGTHS, 100.)}
    assert LongPolicy(table, scores, expensive)([30, 2, 3, 2, 3], 31) == []


def test_adapter_actual_ce_fit_and_unknown_abstention():
    torch.set_num_threads(1)
    records = [(str(i), [i+30, 2, 3], [2, 3]*20) for i in range(3)]
    head = fit_adapter(records, updates=60)
    assert head.receipt["last_loss"] < head.receipt["first_loss"]
    p = head.candidate([2, 3]*4, 8)
    assert p is not None and p.ids[:2] == (2, 3)
    states = {root: torch.arange(len(tokens)*4).reshape(len(tokens), 4).float()
              for root, _, tokens in records}
    frontier = fit_adapter(records, states=states, updates=40)
    assert frontier.receipt["state_dim"] == 4
    assert frontier.candidate([30, 2, 3, 2], 4, states["0"][0]) is not None


def test_online_updates_only_verified_prefixes():
    records = [(str(i), [i+30, 2, 3], [2, 3]*40) for i in range(3)]
    table = fit_context(records[:1])
    cal = calibrate_candidates(records[1:], table)
    costs = {0: 1., **{k: 1.+k*.05 for k in LENGTHS}}
    policy = OnlineLongPolicy(table, cal, costs)
    hist = [30, 2, 3, 2, 3]
    proposed = policy(hist, 31)
    assert proposed == ([2, 3]*16)[:31]
    policy.observe(hist)
    assert policy.observations == 0
    policy.observe([*hist, proposed[0], 99])
    assert policy.observations == 1 and policy.observed_accepted == 1
    assert policy.observed_proposed == 31
    assert all(n == 1 and v <= 2 for v, n in policy.feedback.values())
    policy.observe([*hist, proposed[0], 99, 12])
    assert policy.observations == 1
    other = OnlineLongPolicy(table, cal, costs)
    assert not other.feedback and other.observations == 0
