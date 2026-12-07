"""Unit and CPU fixture tests for FG-GPU-04 (Phases A-G)."""
from __future__ import annotations

import pytest

from training.fg_gpu_04.telemetry import paired_root_bootstrap, percentile


def test_telemetry_bootstrap_and_percentile():
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) == 5.0
    arm = {"r1": {"tokens": 64.0, "seconds": 0.5}, "r2": {"tokens": 64.0, "seconds": 0.5}}
    base = {"r1": {"tokens": 64.0, "seconds": 1.0}, "r2": {"tokens": 64.0, "seconds": 1.0}}
    res = paired_root_bootstrap(arm, base, resamples=500, seed=42)
    assert res["point"] == pytest.approx(2.0)
    assert res["lo95"] == pytest.approx(2.0)
    assert res["hi95"] == pytest.approx(2.0)


def test_fg_gpu_04_x6_suffix_index():
    pytest.importorskip("torch")
    from training.fg_gpu_04.policies import SuffixIndex

    idx = SuffixIndex()
    idx.update([10, 20, 30, 40, 10, 20, 30])
    order, prev = idx.match()
    assert order == 3
    assert prev == 3
    cands = idx.candidates(6)
    assert any(c.source == "copy" and c.ids[0] == 40 for c in cands)
    assert any(c.source == "periodic" and len(c.ids) == 6 for c in cands)


def test_fg_gpu_04_full_cpu_fixture_and_audit(tmp_path):
    pytest.importorskip("torch")
    from training.fg_gpu_04.runner import audit_receipts, run_campaign

    out = tmp_path / "fg-gpu-04-fixture"
    rec = run_campaign(out, fixture=True, max_wall_seconds=600.0)
    assert rec["status"] == "complete"
    assert rec["phases"]["A"]["passed"] is True
    assert rec["phases"]["A"]["pass1_vs_pass2_kv_max_abs"] > 0.0
    assert rec["phases"]["G"]["verifier_weights_unchanged"] is True
    assert len(rec["phases"]["D"]["arms"]) == 5
    # Verify equal processed tokens & optimizer updates across all 5 Phase D arms
    arms = rec["phases"]["D"]["arms"]
    assert len({a["processed_tokens"] for a in arms.values()}) == 1
    assert len({a["optimizer_updates"] for a in arms.values()}) == 1
    assert all(a["optimizer_updates"] <= 256 for a in arms.values())
    # Parameter-matched learned_transport budget <= ordinary
    assert arms["learned_transport"]["trainable_params"] <= arms["ordinary"]["trainable_params"]

    audit = audit_receipts(out)
    assert audit["status"] == "audited"
    assert audit["all_exact_greedy_parity"] is True


def test_committed_graph_statistics_and_eager_fallback():
    torch = pytest.importorskip("torch")
    from training.fg_gpu_04.engine import (
        NativeGPUFloodgatesEngine,
        StaticKVCache,
        committed_graph_stats,
        mini_model,
    )

    m = torch.tensor([[4.0, 2.0, 0.1, 9.0], [1.0, 8.0, 2.0, 6.0]])
    e = torch.tensor([[1.0, 3.0, 7.0, 8.0], [4.0, 2.0, 6.0, 5.0]])
    for row in range(4):
        margin, entropy = committed_graph_stats(m, e, torch.tensor(row))
        assert margin == m[0, row] and entropy == e[0, row]
    margin, entropy = committed_graph_stats(m[:, -1], e[:, -1], torch.tensor(0))
    assert margin == m[0, -1] and entropy == e[0, -1]
    with pytest.raises(ValueError):
        committed_graph_stats(m, e[:, -1], torch.tensor(0))

    model = mini_model()
    engine = NativeGPUFloodgatesEngine(model, device=torch.device("cpu"), dtype=torch.float32, max_seq=64)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def run(row_stats):
            # Width four pads to five; only four slots remain, forcing eager fallback.
            cache = StaticKVCache(24, 1, model.kv_heads, 7, model.head_dim, engine.device, engine.dtype)
            engine.prefill_static(torch.tensor([[1, 2, 3]]), cache)
            pred, mar, ent = engine.step_graph(torch.tensor([[4, 5, 6, 7]]), cache, row_stats=row_stats)
            assert cache.length == 7
            return pred, mar, ent

        p, m, e = run(True)
        lp, lm, le = run(False)
        assert p.shape == m.shape == e.shape == (1, 4)
        assert lm.shape == le.shape == (1,)
        assert torch.equal(p, lp)
        torch.testing.assert_close(m[:, -1], lm)
        torch.testing.assert_close(e[:, -1], le)
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("rank,parallel", [(4, False), (16, True), (64, False), (64, True)])
def test_selfspec_fit_cache_causality_and_verified_fallback(rank, parallel):
    from collections import Counter

    torch = pytest.importorskip("torch")
    from training.fg_gpu_04.engine import (
        NativeGPUFloodgatesEngine,
        decode_autoregressive,
        decode_floodgates,
        mini_model,
        weights_digest,
    )
    from training.fg_gpu_04.runner import collect_teacher_trajectories
    from training.fg_gpu_04.selfspec import (
        FirstPassAdapter,
        draft_ids,
        first_pass_logits,
        make_fallback_proposer,
        train_first_pass,
    )

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = mini_model()
        engine = NativeGPUFloodgatesEngine(model, device=torch.device("cpu"), dtype=torch.float32, max_seq=64)
        before = weights_digest(model)
        trajs = collect_teacher_trajectories(
            engine, [{"root": "f1", "domain": "math", "split": "fit", "ids": [1, 2, 3]}], 8,
        )
        tr = trajs[0]
        cache = tr["cache"]
        k, v, length = cache.k.clone(), cache.v.clone(), cache.length
        adapter, receipt = train_first_pass(engine, trajs, rank=rank, parallel=parallel, updates=2, horizon=3)
        assert receipt["updates"] == 2 and receipt["processed_tokens"] == 6
        fresh = FirstPassAdapter(engine, rank, parallel=parallel)
        assert receipt["adapter_sha256"] != weights_digest(fresh)
        assert weights_digest(model) == before
        assert cache.length == length and torch.equal(cache.k, k) and torch.equal(cache.v, v)
        with pytest.raises(ValueError):
            train_first_pass(engine, [{**tr, "split": "dev"}], rank=rank, parallel=parallel, updates=1)

        anchor = torch.tensor([[tr["full_ids"][2]]])
        with torch.inference_mode():
            # Training caches can contain future tokens, but the selected prefix cannot read them.
            z = first_pass_logits(engine, cache, 2, anchor, adapter, horizon=3 if parallel else 1)
            cache.k[:, :, :, 2:, :].fill_(37)
            cache.v[:, :, :, 2:, :].fill_(-29)
            z2 = first_pass_logits(engine, cache, 2, anchor, adapter, horizon=3 if parallel else 1)
            assert torch.equal(z, z2)
            cache.k.copy_(k)
            cache.v.copy_(v)
            if not parallel:
                more = first_pass_logits(engine, cache, 2, torch.tensor([[3, 4, 5]]), adapter)
                torch.testing.assert_close(z[:, 0], more[:, 0], rtol=1e-4, atol=1e-4)

        # Live decode uses only the committed cache; serial abstention is allowed.
        prompt = torch.tensor([[6, 7, 8]])
        ref, _ = decode_autoregressive(engine, prompt, 8, use_graph=False)
        counts = Counter()
        prop = make_fallback_proposer(
            lambda *_: (0, None), engine, adapter, width=2, counts=counts,
        )
        live_cache = engine.get_static_cache(1, 64)
        engine.prefill_static(prompt, live_cache)
        saved = live_cache.k.clone(), live_cache.v.clone(), live_cache.length
        g = draft_ids(engine, live_cache, ref[:, :1], adapter, 2)
        assert g.shape == (1, 2)
        assert draft_ids(engine, live_cache, ref[:, :1], adapter, 0).shape == (1, 0)
        assert draft_ids(engine, live_cache, ref[:, :1], adapter, 2, min_margin=float("inf")).shape == (1, 0)
        assert torch.equal(live_cache.k, saved[0]) and torch.equal(live_cache.v, saved[1])
        assert live_cache.length == saved[2]
        copy = torch.tensor([[9]])
        only_copy = make_fallback_proposer(
            lambda *_: (1, copy), engine, adapter, width=2, counts=counts,
        )
        n, copied = only_copy([[6, 7, 8]], 2, live_cache, ref[:, :1], 1.0, 1.0)
        assert n == 1 and copied is copy and counts["incumbent"] == 1
        out, stats = decode_floodgates(engine, prompt, 8, mode="C3", proposer_fn=prop)
        assert torch.equal(out, ref)
        assert stats["committed_tokens"] == 8 and counts["learned"] > 0
        assert weights_digest(model) == before
    finally:
        torch.set_num_threads(old_threads)


def test_cuda_graph_row_stats_guard_opt_in():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a local CUDA device")
    from training.fg_gpu_04.engine import (
        NativeGPUFloodgatesEngine,
        decode_floodgates,
        mini_model,
    )

    device = torch.device("cuda:0")
    model = mini_model().to(device=device, dtype=torch.bfloat16)
    engine = NativeGPUFloodgatesEngine(model, device=device, dtype=torch.bfloat16, max_seq=64)
    prompt = torch.tensor([[1, 2, 3]], device=device)
    block = torch.tensor([[4, 5, 6, 7]], device=device)
    cache = engine.get_static_cache(1, 64)
    engine.prefill_static(prompt, cache)
    pred, margins, entropy = engine.step_graph(block, cache, row_stats=True)
    assert pred.shape == margins.shape == entropy.shape == (1, 4)
    assert cache.length == 7
    assert torch.isfinite(margins).all() and torch.isfinite(entropy).all()
    cache = engine.get_static_cache(1, 64)
    engine.prefill_static(prompt, cache)
    legacy_pred, legacy_m, legacy_e = engine.step_graph(block, cache)
    assert legacy_m.shape == legacy_e.shape == (1,)
    assert torch.equal(pred, legacy_pred)
    _, stats = decode_floodgates(
        engine, prompt, 8, width=3, mode="C4", margin_guard_tau=1e9, graph_row_stats=True,
    )
    assert stats["graph_row_stats"] and stats["guard_resolutions"] > 0


def test_selfspec_panel_custody():
    pytest.importorskip("torch")
    from training.fg_gpu_04 import TOKENIZER_SHA256
    from training.fg_gpu_04.panels import DOMAINS
    from training.fg_gpu_04.selfspec_pilot import validate_panel

    rows = []
    for split, n in (("fit", 16), ("cal", 16), ("dev", 24)):
        for i in range(n):
            rows.append({
                "root": f"{split}-{i}", "split": split,
                "domain": DOMAINS[i % len(DOMAINS)], "ids": [len(rows) + 1, 0],
            })
    panel = {"tokenizer_sha256": TOKENIZER_SHA256, "rows": rows}
    assert {s: len(rs) for s, rs in validate_panel(panel, 128).items()} == {
        "fit": 16, "cal": 16, "dev": 24,
    }
    for replacement in (
        {**rows[-1], "split": "sealed"},
        {**rows[-1], "root": rows[0]["root"]},
        {**rows[-1], "ids": rows[0]["ids"]},
        {**rows[-1], "ids": [True]},
    ):
        with pytest.raises(ValueError):
            validate_panel({**panel, "rows": [*rows[:-1], replacement]}, 128)
