"""FG-X5.7 candidate geometry regression and causal rollback checks."""

from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("psutil")
pytest.importorskip("tokenizers")

rr = pytest.importorskip("Agonist.cpu_runner.fg_x5_rerank")


def test_candidate_bank_and_supervised_geometry():
    records = []
    for i in range(12):
        sign = 1 if i % 2 else -1
        future = 1 if sign > 0 else 2
        out = [7]+[future]*11
        state = np.zeros((len(out), 8))
        state[:, 4] = sign
        records.append(([9], out, state))
    bank, rankers, rank, examples = rr.fit_rankers(records, rank=1)
    assert rank == 1 and examples > 0
    cs = rr.candidates(bank, [9, 7], 4)
    assert len({c.path for c in cs}) == len(cs)
    both = [c for c in cs if len(c.path) == 4 and c.path[0] in (1, 2)]
    assert len(both) == 2
    scorer = rankers["supervised"]
    for sign, expected in ((1, 1), (-1, 2)):
        state = np.zeros(8)
        state[4] = sign
        pred = scorer.predict(both, 7, state)
        assert both[int(pred.argmax())].path[0] == expected


def test_serial_gate():
    path, source = rr.choose({}, None, [7], 8, None, {0: 1.0}, float("inf"))
    assert path == () and source == "serial"


def test_rejected_frontier_is_never_observed(monkeypatch):
    # Fake greedy target emits token 1 at every position. The first proposal
    # deliberately rejects token 2, whose fabricated frontier is 999.
    observed = []

    def proposal(bank, ranker, history, limit, state, costs, threshold):
        observed.append(float(state[0]))
        return ((2,), "bad") if limit else ((), "serial")

    monkeypatch.setattr(rr, "choose", proposal)

    class Session:
        length = 0

        def prefill(self, prompt):
            self.length = len(prompt)
            return torch.tensor([0., 1., 0.]), torch.tensor([0., 0.])

        def frontier(self, block):
            self.length += len(block)
            logits = torch.tensor([[0., 1., 0.]]*len(block))
            states = torch.tensor([[999., 0.] if t == 2 else [1., 0.] for t in block])
            return logits, states

        def rewind(self, n):
            self.length = n

    out, stats, sources = rr.decode(Session(), [0], 5, {}, None, {}, 1.)
    assert out == [1]*5
    assert stats["accepted_guesses"] == 0
    assert sources == Counter({"bad": 3, "serial": 1})
    assert observed == [0., 1., 1., 1.]
