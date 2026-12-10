"""Unit tests for RSI-RUNTIME-07 / DG-RSI-03 split custody, LoRA parity, BPD controls, and receipt hygiene."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from Agonist.cpu_runner.engine import AlephCPU, Config
from training.rlt_gym.rsi03.bpd_controller import _fit_logistic, _predict_proba, _roc_auc
from training.rlt_gym.rsi03.run_dg_rsi_03 import run_offline_fixture
from training.rlt_gym.rsi03.student_fit import CodaPEFTStudent, _pack_response_logits_for_kl, run_frozen_core_h21
from training.rlt_gym.rsi03.tasks_split import (
    ensure_fresh_suite,
    parse_json_candidate,
    verify_candidate_exact,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_fresh_suite_custody_and_k06_disjointness(tmp_path: Path) -> None:
    info = ensure_fresh_suite(tmp_path / "suite", REPO_ROOT, seed=20261201)
    s = info["summary"]
    assert s["train_count"] == 32
    assert s["cal_count"] == 64
    assert s["train_cal_lineage_overlap"] == 0
    assert s["k06_overlap"] == 0
    assert len(s["train_by_family"]) == 7
    assert len(s["cal_by_family"]) == 7
    for task in info["train"][:7] + info["cal"][:7]:
        ok_count = sum(1 for c in task["candidates"] if verify_candidate_exact(task, c)[0])
        assert ok_count == 1


def test_parse_json_candidate_extraction() -> None:
    obj, status = parse_json_candidate('Answer: {"value": 42} trailing')
    assert status == "parsed" and obj == {"value": 42}
    obj2, status2 = parse_json_candidate("no braces here")
    assert obj2 is None and status2 == "no_json_object"


def test_coda_peft_step0_exact_parity_and_response_kl_alignment() -> None:
    torch.manual_seed(11)
    cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=64, num_physical_blocks=14)
    base = AlephCPU(cfg, device="cpu").eval().requires_grad_(False)
    for mod in base.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            mod.to(dtype=torch.bfloat16)

    coda = CodaPEFTStudent(base, rank=4, alpha=8.0)
    ids = torch.tensor([[1, 5, 9, 12, 17, 23, 31]], dtype=torch.long)
    with torch.inference_mode():
        ref = base.reference(ids, reasoning=2, answer=1)
        h21 = run_frozen_core_h21(base, ids)
        out = coda.forward_from_h21(h21)
    assert float((ref - out).abs().max().item()) < 1e-4

    # Verify packed response logits match exact causal slice of full reference logits
    packed, labels = _pack_response_logits_for_kl(coda, h21, ids[0].tolist(), p_len=4)
    assert packed.shape == (1, 4, cfg.vocab)
    assert labels[0, 0].item() == -100
    assert labels[0, 1:].tolist() == [17, 23, 31]
    assert torch.allclose(packed[0, :-1], out[0, 3:6], atol=1e-4)

    # Verify gradients flow ONLY to coda trainable params (not frozen base weights)
    loss = torch.nn.functional.cross_entropy(packed[:, :-1, :].reshape(-1, cfg.vocab), labels[:, 1:].reshape(-1))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in coda.trainable_params())
    assert base.blocks[11].q.weight.grad is None


def test_bpd_logistic_predictor_signal() -> None:
    torch.manual_seed(7)
    x = torch.cat([torch.randn(16, 4) - 1.5, torch.randn(16, 4) + 1.5], dim=0)
    y = torch.tensor([0.0] * 16 + [1.0] * 16)
    w, b, mean, std = _fit_logistic(x, y)
    probs = _predict_proba(x, w, b, mean, std)
    assert _roc_auc([int(v) for v in y.tolist()], probs) > 0.90


def test_offline_fixture_runner(tmp_path: Path) -> None:
    res = run_offline_fixture(tmp_path / "fx")
    assert res["custody_verified"] is True
    assert (tmp_path / "fx" / "dg_rsi_03_fixture.json").is_file()


def test_committed_receipts_are_scrubbed() -> None:
    receipts_dir = Path(__file__).resolve().parent / "receipts"
    if not receipts_dir.is_dir():
        return
    forbidden = ("C:\\Users", "C:/Users", "patri", "sk-ant-", "hf_")
    for path in receipts_dir.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".md"):
            text = path.read_text(encoding="utf-8")
            for needle in forbidden:
                assert needle not in text, f"Unscrubbed token {needle!r} found in {path.name}"
            if path.suffix == ".json":
                json.loads(text)
