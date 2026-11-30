"""FG-X6 opt-in MLP session and temporal verifier parity."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.cpu_runner import native_backend as nb  # noqa: E402
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule  # noqa: E402
from Agonist.cpu_runner.speculation import TemporalSession, greedy_speculate, ordinary_greedy  # noqa: E402


def test_mlp_v2_exact_sessions():
    caps = nb.cpu_caps()
    if not all(caps[k] for k in ("avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512vnni")):
        pytest.skip("VNNI unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(41)
    cfg = Config(width=64, vocab=129, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False), dtype="q4", pack_mode="prepacked16")
    try:
        with nb.NativePool(2, "os_default") as pool:
            word = schedule(2, 1)
            prompt = [1, 2, 7, 13]*4
            ref, _ = ordinary_greedy(model, pool, word, prompt, 24, isa="avx512")
            got, _ = ordinary_greedy(model, pool, word, prompt, 24, isa="avx512", mlp_v2=True)
            assert got == ref
            with (TemporalSession(model, pool, 128, word, isa="avx512") as a,
                  TemporalSession(model, pool, 128, word, isa="avx512", mlp_v2=True) as b):
                torch.testing.assert_close(a.advance(prompt), b.advance(prompt), rtol=0, atol=0)
                for size in (1, 2, 4, 9, 17, 24):
                    a.rewind(len(prompt))
                    b.rewind(len(prompt))
                    torch.testing.assert_close(a.suffix_logits(ref[:size]), b.suffix_logits(ref[:size]),
                                               rtol=0, atol=0)
            for wrong in (False, True):
                def draft(history, limit, wrong=wrong):
                    pos = len(history)-len(prompt)
                    ids = ref[pos:pos+limit]
                    return [(i+1) % cfg.vocab for i in ids] if wrong else ids

                with TemporalSession(model, pool, 128, word, isa="avx512", mlp_v2=True) as b:
                    out, _ = greedy_speculate(b, prompt, 24, block_size=17, draft=draft, compact=True, fused=True)
                    assert out == ref
    finally:
        model.close()
