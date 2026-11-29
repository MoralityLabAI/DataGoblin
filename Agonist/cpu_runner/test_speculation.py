"""Causal suffix, rollback, greedy acceptance and numerical parity gates."""
from __future__ import annotations

import pytest
import torch

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule
from Agonist.cpu_runner.speculation import (
    TemporalSession,
    greedy_speculate,
    lookup_draft,
    ordinary_greedy,
)


def test_lookup_draft():
    assert lookup_draft([1, 2, 3, 4, 1, 2], 3) == [3, 4, 1]
    assert lookup_draft([1, 2, 3, 4], 5) == []
    assert lookup_draft([1, 2, 1, 2], 0) == []


class FakeSession:
    """Deterministic independent oracle: next token = (last token + 1) % 17."""

    vocab = 17
    capacity = 128

    def __init__(self):
        self.history = []

    @property
    def length(self):
        return len(self.history)

    def suffix_logits(self, tokens):
        self.history.extend(tokens)
        z = torch.zeros((len(tokens), self.vocab))
        for i, token in enumerate(tokens):
            z[i, (token + 1) % self.vocab] = 1
        return z

    def advance(self, tokens):
        return self.suffix_logits(tokens)[-1:]

    def rewind(self, length):
        self.history = self.history[:length]


@pytest.mark.parametrize("first_bad", range(8))
def test_acceptance_at_every_rejection_boundary(first_bad):
    # Force the first wrong guess at each possible position, or accept all.
    def draft(history, limit):
        expected = [(history[-1] + i + 1) % 17 for i in range(limit)]
        if first_bad < limit:
            expected[first_bad] = (expected[first_bad] + 1) % 17
        return expected

    session = FakeSession()
    out, receipt = greedy_speculate(session, [1, 2], 25, draft=draft, block_size=9)
    assert out == [(3 + i) % 17 for i in range(25)]
    assert session.history == [1, 2, *out[:-1]]
    assert receipt["target_rows"] == receipt["committed_rows"] + receipt["rejected_suffix_rows"]
    assert receipt["committed_rows"] == 24
    assert receipt["accepted_guesses"] == receipt["committed_rows"] - receipt["rounds"]


@pytest.fixture(scope="module")
def weights():
    torch.set_num_threads(1)
    torch.manual_seed(2911)
    cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
    return AlephCPU(cfg).eval().requires_grad_(False)


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "q8", "q4"])
@pytest.mark.parametrize("isa", ["scalar", "auto"])
def test_cached_suffix_and_rewind(weights, dtype, isa):
    pool = nb.NativePool(2, "os_default")
    model = nb.NativeModelHandle(weights, dtype=dtype, pack_mode="prepacked16")
    rng = torch.Generator().manual_seed(137)
    word = schedule(2, 1)

    def ids(n):
        return torch.randint(0, 128, (n,), generator=rng).tolist()

    try:
        for prefix_length in (5, 33):
            prefix = ids(prefix_length)
            for count in (2, 4, 8, 16):
                guess = ids(count)
                for retain in (0, 1, count // 2, count):
                    with TemporalSession(model, pool, 128, word, isa=isa) as fast:
                        with TemporalSession(model, pool, 128, word, isa=isa) as ref:
                            torch.testing.assert_close(fast.advance(prefix), ref.advance(prefix), rtol=0, atol=0)
                            z = fast.suffix_logits(guess)
                            zr = torch.cat([ref.advance([token]) for token in guess], dim=0)
                            # Same causal function, possibly different rounding by kernel shape.
                            torch.testing.assert_close(z, zr, rtol=2e-4, atol=2e-4)
                            assert z.argmax(-1).equal(zr.argmax(-1))
                            fast.rewind(prefix_length + retain)
                            ref.rewind(prefix_length + retain)
                            assert fast.length == ref.length
                            # Force a different suffix, overwriting speculative slots.
                            for token in ids(3):
                                a = fast.advance([token])
                                b = ref.advance([token])
                                torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)
                                assert a.argmax(-1).equal(b.argmax(-1))
    finally:
        model.close()
        pool.close()


@pytest.mark.parametrize("dtype", ["fp32", "q4"])
def test_native_greedy_and_shadow(weights, dtype):
    model = nb.NativeModelHandle(weights, dtype=dtype, pack_mode="prepacked16")
    pool = nb.NativePool(2, "os_default")
    word = schedule(2, 1)
    prompt = [1, 2, 3, 4] * 8
    n = 24
    try:
        baseline, _ = ordinary_greedy(model, pool, word, prompt, n)
        for shadow in (False, True):
            with TemporalSession(model, pool, 128, word) as session:
                # An isolated perfect-draft control exercises full acceptance.
                def oracle(history, limit):
                    j = len(history) - len(prompt)
                    return baseline[j:j + limit]

                out, stats = greedy_speculate(session, prompt, n, block_size=8, draft=oracle, shadow=shadow)
                assert out == baseline
                assert stats["multi_rounds"] > 0
                assert stats["rejected_suffix_rows"] == 0
                assert stats["committed_rows"] == n - 1
            with TemporalSession(model, pool, 128, word) as session:
                # Deliberate rejection: propose a token different from the fused reference.
                def adversary(history, limit):
                    j = len(history) - len(prompt)
                    return [(token + 1) % 128 for token in baseline[j:j + limit]]

                out, stats = greedy_speculate(session, prompt, n, block_size=8, draft=adversary, shadow=shadow)
                assert out == baseline
                assert stats["rejected_suffix_rows"] > 0
                assert stats["accepted_guesses"] == 0
        with TemporalSession(model, pool, 128, word) as session:
            out, _ = greedy_speculate(session, prompt, n)
            assert out == baseline
    finally:
        model.close()
        pool.close()


def test_suffix_guards(weights):
    model = nb.NativeModelHandle(weights, dtype="q4", pack_mode="prepacked16")
    pool = nb.NativePool(1, "os_default")
    try:
        with TemporalSession(model, pool, 40, schedule(2, 1)) as session:
            session.advance([1, 2, 3])
            with pytest.raises(ValueError, match="invalid token"):
                session.suffix_logits([-1])
            with pytest.raises(ValueError, match="too long"):
                session.suffix_logits([1] * 33)
            with pytest.raises(ValueError, match="invalid rewind"):
                session.rewind(4)
            assert session.length == 3
            session.rewind(0)
            session.advance([7])
            assert session.length == 1
    finally:
        model.close()
        pool.close()
