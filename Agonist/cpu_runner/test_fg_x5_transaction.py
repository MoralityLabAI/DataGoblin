"""Compact native verifier transaction vs existing full-logit ABI."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.cpu_runner import native_backend as nb  # noqa: E402
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule  # noqa: E402
from Agonist.cpu_runner.speculation import TemporalSession, greedy_speculate, ordinary_greedy  # noqa: E402


@pytest.mark.parametrize("dtype", ["fp32", "q4"])
def test_transaction_parity(dtype):
    torch.set_num_threads(1)
    torch.manual_seed(2911)
    cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype=dtype, pack_mode="prepacked16")
    pool = nb.NativePool(2, "os_default")
    try:
        word = schedule(2, 1)
        prompt = [1, 7, 12, 21]*4
        ref, _ = ordinary_greedy(model, pool, word, prompt, 24)
        for count in (2, 4, 8):
            for reject in range(count):
                with (TemporalSession(model, pool, 128, word) as a,
                      TemporalSession(model, pool, 128, word) as b):
                    a.advance(prompt)
                    b.advance(prompt)
                    ids = list(ref[:count])
                    if reject:
                        ids[reject] = (ids[reject]+1) % 128
                    z = a.suffix_logits(ids)
                    winners = z.argmax(-1).tolist()
                    n = 1
                    while n < count and winners[n-1] == ids[n]:
                        n += 1
                    a.rewind(len(prompt)+n)
                    got = b.verify_greedy(ids)
                    assert got == (n, winners[n-1])
                    assert b.length == a.length
                    aa = a.advance([got[1]])
                    bb = b.advance([got[1]])
                    torch.testing.assert_close(aa, bb, rtol=0, atol=0)
        for bad in (False, True):
            def draft(history, limit, bad=bad):
                i = len(history)-len(prompt)
                xs = ref[i:i+limit]
                return [(t+1) % 128 for t in xs] if bad else xs

            with (TemporalSession(model, pool, 128, word) as a,
                  TemporalSession(model, pool, 128, word) as b):
                aa, sa = greedy_speculate(a, prompt, 24, draft=draft)
                bb, sb = greedy_speculate(b, prompt, 24, draft=draft, compact=True)
                assert aa == bb == ref
                for key in ("rounds", "target_rows", "accepted_guesses", "proposed_guesses"):
                    assert sa[key] == sb[key]
                assert a.length == b.length
    finally:
        model.close()
        pool.close()
