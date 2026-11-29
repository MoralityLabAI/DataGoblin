"""Matched folded-score equivalence and cache bounds."""

import numpy as np
import pytest

from Agonist.cpu_runner.fg_x5_packed import BASE_DIM, HASH_DIM, LENGTHS, PackedRanker

pytest.importorskip("torch")
pytest.importorskip("psutil")
pytest.importorskip("tokenizers")
rr = pytest.importorskip("Agonist.cpu_runner.fg_x5_rerank")


@pytest.mark.parametrize("rank", (0, 4, 12))
def test_packed_equivalence(rank):
    rng = np.random.default_rng(29118)
    basis = None if not rank else rng.normal(size=(2048, rank))*.02
    ref = rr.Ranker(
        basis, None if not rank else rng.normal(size=rank),
        None if not rank else rng.uniform(.1, 2, size=rank),
        rng.normal(size=BASE_DIM+rank*(1+HASH_DIM))*.2, 2.,
    )
    packed = PackedRanker(ref, max_entries=2)
    assert rr.HASH_DIM == HASH_DIM and rr.LENGTHS == LENGTHS
    sets = [
        tuple(
            rr.Candidate(
                tuple(map(int, rng.integers(0, 49152, size=LENGTHS[i%4]))),
                i%5, float(rng.random()), int(rng.integers(1, 100)),
            ) for i in range(n)
        ) for n in (4, 8, 16, 32)
    ]
    for i in range(128):
        cs = sets[(i//4)%4]
        known = int(rng.integers(0, 49152))
        state = rng.normal(size=4096).astype(np.float32)
        expected = ref.predict(cs, known, state)
        actual = packed.predict(cs, known, state)
        np.testing.assert_allclose(expected, actual, atol=1e-10, rtol=1e-12)
        assert int(expected.argmax()) == int(actual.argmax())
        assert len(packed.cache) <= 2
    assert packed.hits and packed.misses
    assert packed.predict([], 0, None).size == 0


def test_uncached_compilation():
    rng = np.random.default_rng(42)
    ranker = rr.Ranker(None, None, None, rng.normal(size=BASE_DIM), .2)
    c = rr.Candidate((7, 8), 2, .5, 4)
    packed = PackedRanker(ranker, max_entries=0)
    for known in (7, 8, 9):
        np.testing.assert_allclose(packed.predict([c], known, None), ranker.predict([c], known, None))
    assert not packed.cache
    assert packed.misses == 3
