"""Full native Q4 P16 fused suffix/rollback parity."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.cpu_runner import native_backend as nb  # noqa: E402
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule  # noqa: E402
from Agonist.cpu_runner.speculation import TemporalSession, greedy_speculate, ordinary_greedy  # noqa: E402


def test_q4_tile_fusion_transaction():
    torch.set_num_threads(1)
    torch.manual_seed(2911)
    cfg = Config(width=64, vocab=129, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype="q4", pack_mode="prepacked16")
    caps = nb.cpu_caps()
    modes = ["scalar", "auto"]
    if caps["avx2"] and caps["fma"]:
        modes.append("avx2")
    try:
        with nb.NativePool(2, "os_default") as pool:
            word = schedule(2, 1)
            prompt = [1, 7, 12, 21]*4
            for isa in modes:
                ref, _ = ordinary_greedy(model, pool, word, prompt, 24, isa=isa)
                with (TemporalSession(model, pool, 128, word, isa=isa) as p,
                      TemporalSession(model, pool, 128, word, isa=isa) as q):
                    p.advance(prompt)
                    q.advance(prompt)
                    aa = p.profile_verify_greedy(ref[:8], fused=False)
                    bb = q.profile_verify_greedy(ref[:8], fused=True)
                    assert aa[:2] == bb[:2] and p.length == q.length
                    assert bb[2]["separate_argmax"] == 0
                    assert aa[2]["total"] >= aa[2]["readout"]
                for wrong in (False, True):
                    def draft(history, limit, ref=ref, wrong=wrong):
                        i = len(history)-len(prompt)
                        xs = ref[i:i+limit]
                        return [(x+1) % cfg.vocab for x in xs] if wrong else xs

                    with (TemporalSession(model, pool, 128, word, isa=isa) as a,
                          TemporalSession(model, pool, 128, word, isa=isa) as b):
                        aa, sa = greedy_speculate(a, prompt, 24, draft=draft, compact=True)
                        bb, sb = greedy_speculate(b, prompt, 24, draft=draft, compact=True, fused=True)
                        assert aa == bb == ref
                        assert a.length == b.length
                        for key in ("rounds", "target_rows", "accepted_guesses", "proposed_guesses"):
                            assert sa[key] == sb[key]
    finally:
        model.close()
