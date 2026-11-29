"""Grouped head verification: forced rejection positions and cache parity."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("psutil")
pytest.importorskip("tokenizers")
nb = pytest.importorskip("Agonist.cpu_runner.native_backend")
engine = pytest.importorskip("Agonist.cpu_runner.engine")
last = pytest.importorskip("Agonist.cpu_runner.fg_x5_last_prefill")
grouped = pytest.importorskip("Agonist.cpu_runner.fg_x5_grouped")
spec = pytest.importorskip("Agonist.cpu_runner.speculation")


@pytest.mark.parametrize("dtype", ("fp32", "q4"))
@pytest.mark.parametrize("isa", ("scalar", "auto"))
@pytest.mark.parametrize("rank", (0, 4))
def test_grouped_rejection_and_cache(dtype, isa, rank):
    torch.set_num_threads(1)
    torch.manual_seed(1211)
    rng = np.random.default_rng(1211)
    cfg = engine.Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(
        engine.AlephCPU(cfg).eval().requires_grad_(False), dtype=dtype, pack_mode="prepacked16",
    )
    basis = rng.normal(size=(64, rank))*.1 if rank else None
    pool = nb.NativePool(2, "os_default")
    word = engine.schedule(2, 1)
    prompt = rng.integers(0, cfg.vocab, size=33).tolist()
    try:
        gold, _ = spec.ordinary_greedy(model, pool, word, prompt, 10, isa=isa)
        for position in (1, 3, 5, 9):
            block = gold[:9]
            if position < len(block):
                block[position] = (block[position]+1) % cfg.vocab
            for group in (1, 2, 4, 8, 32):
                with (last.LastReadoutSession(model, pool, 128, word, basis=basis, isa=isa) as ref,
                      grouped.GroupedSession(model, pool, 128, word, basis=basis, group=group, isa=isa) as cand):
                    assert ref.prefill_compact(prompt)[0] == cand.prefill_compact(prompt)[0] == gold[0]
                    a, token, projection, _ = grouped.verify_full(ref, block)
                    b, new_token, new_projection, head_rows = cand.verify(block)
                    assert a == b == position
                    assert token == new_token == gold[position]
                    assert head_rows == min(len(block), group*((position+group-1)//group))
                    np.testing.assert_allclose(projection, new_projection, atol=1e-10, rtol=1e-10)
                    assert cand.length == ref.length == len(prompt)+position
                    # Same accepted KV history must produce the same future readout.
                    ri, rz = ref.compact([token, 7])
                    ci, cz = cand.compact([token, 7])
                    assert ci == ri
                    np.testing.assert_allclose(cz, rz, atol=1e-10, rtol=1e-10)
    finally:
        model.close()
        pool.close()
