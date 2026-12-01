"""Unit and integration tests for DG-RSI-03 (tiny Aleph fixture + real RLT tasks)."""
from __future__ import annotations

import torch
from aleph_model import AlephConfig, AlephLoRA, make_schedule
from bank import LABELS, build_banks
from config import ARMS, HELD_OUT_FAMILIES, ProtocolConfig
from extensions import bpd_adaptive_depth_study, compactification_analysis, evaluate_refinement_chain
from response_kl import response_kl
from runner import _lora_load, _lora_snap, train_arm


class _DummyTok:
    def __init__(self, vocab: int = 128):
        self.vocab = vocab
        self._map = {" " + lab: i + 1 for i, lab in enumerate(LABELS)}

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text: str, add_special_tokens: bool = False):
        if text in self._map:
            return self._Enc([self._map[text]])
        ids = [10 + (ord(c) % (self.vocab - 12)) for c in text[-40:]]
        return self._Enc(ids or [10])


def test_aleph_lora_parity_and_response_kl_gradients():
    torch.manual_seed(3)
    cfg = AlephConfig.tiny()
    m = AlephLoRA(cfg, lora_rank=2, lora_alpha=4.0)
    m.reset_lora(0)
    x = torch.randint(0, cfg.vocab, (1, 10))
    xt = torch.randint(0, cfg.vocab, (1, 14))
    sched = make_schedule(cfg, reasoning=2, answer=1)
    s_logits, states = m(x, sched, capture_states=True)
    assert len(states) == len(sched)
    with torch.no_grad():
        t_logits, _ = m(xt, sched)
    sl = torch.full((1, 10), -100, dtype=torch.long)
    tl = torch.full((1, 14), -100, dtype=torch.long)
    sl[0, -1] = 2
    tl[0, -1] = 2
    loss = response_kl(s_logits, t_logits, sl, tl, direction="forward")
    loss.backward()
    assert m.embed.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.lora_parameters())


def test_bank_lineage_and_all_arms_tiny(tmp_path):
    torch.manual_seed(5)
    cfg = ProtocolConfig(train_roots=6, cal_roots=6, eval_roots=4, updates_per_arm=2, rounds=2, max_seq_len=64)
    banks = build_banks(cfg, tmp_path / "banks")
    for split in ("train", "calibration", "ordinary_test"):
        assert all(it.family not in HELD_OUT_FAMILIES for it in banks[split])
    assert all(it.family in HELD_OUT_FAMILIES for it in banks["family_heldout"])
    roots = [{it.root for it in banks[s]} for s in ("train", "calibration", "ordinary_test", "family_heldout")]
    assert sum(map(len, roots)) == len(set.union(*roots))

    m_cfg = AlephConfig.tiny()
    model = AlephLoRA(m_cfg, lora_rank=2, lora_alpha=4.0)
    model.reset_lora(0)
    base_lora = _lora_snap(model)
    tok = _DummyTok(m_cfg.vocab)
    cids = [1, 2, 3, 4]

    hr = evaluate_refinement_chain(model, tok, banks["calibration"][:4], cids, (1, 2, 4), reasoning=1, max_len=64)
    assert set(hr["attempts"]) == {"1", "2", "4"}

    for arm in ARMS:
        res = train_arm(arm, model, base_lora, tok, banks["train"][:4], cids, cfg, updates=2)
        assert res["optimizer_updates"] == 2
        assert res["training_tokens"] > 0
        assert res["actual_recurrent_passes"] > 0
        _lora_load(model, res["final_lora"])

    comp = compactification_analysis(model, base_lora, tok, banks["ordinary_test"][:4], cids, (2, 4), max_len=64)
    assert set(comp["factors"]) == {"2", "4"}
    bpd = bpd_adaptive_depth_study(model, tok, banks["calibration"][:4], banks["ordinary_test"][:4], cids, max_len=64)
    assert "bpd_adaptive" in bpd and "shuffled_geometry" in bpd
