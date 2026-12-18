"""Last-readout prefill parity, chunk boundaries and subsequent causal append."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("psutil")
pytest.importorskip("tokenizers")
nb = pytest.importorskip("Agonist.cpu_runner.native_backend")
engine = pytest.importorskip("Agonist.cpu_runner.engine")
compact = pytest.importorskip("Agonist.cpu_runner.fg_x5_compact")
last = pytest.importorskip("Agonist.cpu_runner.fg_x5_last_prefill")


@pytest.mark.parametrize("dtype", ("fp32", "q4"))
@pytest.mark.parametrize("rank", (0, 4))
@pytest.mark.parametrize("isa", ("scalar", "auto"))
def test_last_prefill_matches_all_rows(dtype, rank, isa):
    torch.set_num_threads(1)
    torch.manual_seed(2210)
    rng = np.random.default_rng(2210)
    cfg = engine.Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(
        engine.AlephCPU(cfg).eval().requires_grad_(False), dtype=dtype, pack_mode="prepacked16",
    )
    basis = rng.normal(size=(64, rank))*.1 if rank else None
    pool = nb.NativePool(2, "os_default")
    word = engine.schedule(2, 1)
    try:
        for n in (1, 31, 32, 33, 65, 96):
            prompt = rng.integers(0, cfg.vocab, size=n).tolist()
            with (compact.CompactSession(model, pool, 128, word, basis=basis, isa=isa) as ref,
                  last.LastReadoutSession(model, pool, 128, word, basis=basis, isa=isa) as cand):
                tid, ref_z = ref.prefill_compact(prompt)
                cid, cand_z = cand.prefill_compact(prompt)
                assert cid == tid
                np.testing.assert_allclose(cand_z, ref_z, rtol=1e-10, atol=1e-10)
                assert cand.length == ref.length == n
                # New prefill ABI rejects an append; Python rejects it too.
                with pytest.raises(ValueError):
                    cand.prefill_compact([7])
                assert cand.length == n
                for block in ([tid, 2, 3], [4]):
                    ri, rz = ref.compact(block)
                    ci, cz = cand.compact(block)
                    assert ci == ri
                    np.testing.assert_allclose(cz, rz, rtol=1e-10, atol=1e-10)
                    if len(block) == 3:
                        ref.rewind(n+1)
                        cand.rewind(n+1)
                assert cand.length == ref.length == n+2
    finally:
        model.close()
        pool.close()
