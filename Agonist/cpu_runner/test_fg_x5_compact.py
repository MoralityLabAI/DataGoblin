"""Compact native return: same target argmax, projection and rollback."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("psutil")
pytest.importorskip("tokenizers")
nb = pytest.importorskip("Agonist.cpu_runner.native_backend")
engine = pytest.importorskip("Agonist.cpu_runner.engine")
native = pytest.importorskip("Agonist.cpu_runner.fg_x5_native")
compact = pytest.importorskip("Agonist.cpu_runner.fg_x5_compact")
rr = pytest.importorskip("Agonist.cpu_runner.fg_x5_rerank")


@pytest.mark.parametrize("dtype", ("fp32", "q4"))
@pytest.mark.parametrize("rank", (0, 4))
@pytest.mark.parametrize("isa", ("scalar", "auto"))
def test_native_compact_parity(dtype, rank, isa):
    torch.set_num_threads(1)
    torch.manual_seed(9218)
    rng = np.random.default_rng(9218)
    cfg = engine.Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(engine.AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype=dtype, pack_mode="prepacked16")
    basis = rng.normal(size=(64, rank))*.1 if rank else None
    pool = nb.NativePool(2, "os_default")
    word = engine.schedule(2, 1)
    try:
        with (native.FrontierSession(model, pool, 128, word, isa=isa) as ref,
              compact.CompactSession(model, pool, 128, word, basis=basis, isa=isa) as cand):
            for block in ([1, 2, 3, 4], [5, 6, 7], [8]):
                logits, hidden = ref.frontier(block)
                ids, projected = cand.compact(block)
                assert ids == logits.argmax(-1).tolist()
                expected = hidden.numpy()[:, 64:].astype(np.float64) @ basis if rank else np.empty((len(block), 0))
                np.testing.assert_allclose(projected, expected, rtol=1e-10, atol=1e-10)
                assert cand.length == ref.length
                if len(block) == 3:
                    ref.rewind(5)
                    cand.rewind(5)
            assert cand.length == ref.length == 6
    finally:
        model.close()
        pool.close()


def test_projected_ranker_matches_reference():
    rng = np.random.default_rng(42)
    basis = rng.normal(size=(64, 4))
    ranker = rr.Ranker(basis, rng.normal(size=4), rng.uniform(.2, 2, size=4),
                       rng.normal(size=37+4*13)*.1, 1.)
    state = rng.normal(size=128)
    c = [rr.Candidate((7, 8), 2, .5, 6), rr.Candidate((1, 2, 3, 4), 1, .6, 9)]
    packed = compact.ProjectedRanker(ranker)
    np.testing.assert_allclose(
        packed.predict(c, 17, state[64:] @ basis), ranker.predict(c, 17, state), atol=1e-10, rtol=1e-10,
    )
