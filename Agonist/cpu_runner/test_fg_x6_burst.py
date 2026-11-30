"""Exact native serial burst interleaved with accepted and rejected guesses."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.cpu_runner import native_backend as nb  # noqa: E402
from Agonist.cpu_runner.engine import AlephCPU, Config, schedule  # noqa: E402
from Agonist.cpu_runner.speculation import TemporalSession, greedy_speculate, ordinary_greedy  # noqa: E402


@pytest.mark.parametrize("dtype", ["fp32", "q4"])
def test_serial_burst_parity(dtype):
    torch.set_num_threads(1)
    torch.manual_seed(715)
    cfg = Config(width=64, vocab=129, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype=dtype, pack_mode="prepacked16")
    prompt = [1, 7, 3, 21]*4
    word = schedule(2, 1)
    try:
        with nb.NativePool(2, "os_default") as pool:
            ref, _ = ordinary_greedy(model, pool, word, prompt, 31)
            with TemporalSession(model, pool, 128, word) as s:
                first = int(s.advance(prompt).argmax())
                assert first == ref[0]
                assert s.serial_burst(first, 7) == ref[1:8]
                assert s.length == len(prompt)+7
                s.rewind(len(prompt))
                assert s.serial_burst(first, 3) == ref[1:4]
                assert int(s.advance([ref[3]]).argmax()) == ref[4]
                with pytest.raises(ValueError):
                    s.serial_burst(ref[4], 33)
            for size in (1, 4, 7, 32):
                def draft(history, limit):
                    i = len(history)-len(prompt)
                    if i % 3:
                        return []
                    if i % 2:
                        return [(ref[i]+1) % cfg.vocab]
                    return ref[i:i+min(2, limit)]

                with TemporalSession(model, pool, 128, word) as s:
                    out, stat = greedy_speculate(s, prompt, 31, draft=draft, compact=True,
                                                fused=dtype == "q4", serial_burst=size)
                    assert out == ref and s.length == len(prompt)+30
                    assert stat["committed_rows"] == 30
                    assert stat["target_rows"] == 30+stat["rejected_suffix_rows"]
                    assert stat["serial_burst_rows"] >= stat["serial_burst_rounds"]
                    if size == 1:
                        assert stat["serial_burst_rows"] == 0
                    else:
                        assert stat["serial_burst_rows"] > 0
    finally:
        model.close()
