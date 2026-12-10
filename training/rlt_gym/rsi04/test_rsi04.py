"""Unit tests for DG-RSI-04 / RSI-RUNTIME-08 custody, PEFT, productive recurrence, bootstrap, and scrubbing."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from Agonist.cpu_runner.engine import AlephCPU, Config
from training.rlt_gym.rsi04.fresh_splits import ensure_rsi04_suite
from training.rlt_gym.rsi04.model_peft import CoreAndCodaLoRAStudent
from training.rlt_gym.rsi04.run_dg_rsi_04 import run_lane_fixture
from training.rlt_gym.rsi04.stage_cdehi_pipeline import _paired_bootstrap_ci
from training.rlt_gym.rsi04.stage_f_productive_recurrence import (
    _residualize_against_family,
    evaluate_controller_pareto,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_fresh_confirmation_splits_disjoint_from_k06_and_rsi03(tmp_path: Path) -> None:
    suite = ensure_rsi04_suite(tmp_path / "suite", REPO_ROOT)
    s = suite["summary"]
    assert s["counts"] == {"train": 256, "cal": 64, "ordinary_test": 128, "family_heldout_ood": 128}
    assert s["cross_split_overlap"] == 0
    assert s["k06_overlap"] == 0
    assert s["rsi03_overlap"] == 0


def test_core_and_coda_lora_grad_checkpoint_step0_parity_and_backward() -> None:
    torch.manual_seed(17)
    cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=64, num_physical_blocks=14)
    base = AlephCPU(cfg, device="cpu").eval().requires_grad_(False)
    for mod in base.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            mod.to(dtype=torch.bfloat16)

    student = CoreAndCodaLoRAStudent(base, core_rank=4, coda_rank=4)
    ids = torch.tensor([[2, 4, 8, 12, 16, 20]], dtype=torch.long)
    with torch.inference_mode():
        ref = base.reference(ids, reasoning=2, answer=1)
        out = student.forward_logits(ids, reasoning=2, use_checkpoint=False)
    assert float((ref - out).abs().max().item()) < 1e-4

    student.train()
    pos = torch.tensor([3, 4], dtype=torch.long)
    lg = student.forward_logits(ids, reasoning=2, positions=pos, use_checkpoint=True)
    loss = torch.nn.functional.cross_entropy(lg[0], torch.tensor([16, 20], dtype=torch.long))
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in student.core_blocks.parameters()
        if p.requires_grad
    )
    assert base.blocks[1].q.weight.grad is None


def test_residualized_bpd_is_orthogonal_to_family_and_acquisition_cost_charged() -> None:
    torch.manual_seed(3)
    x_fam = torch.eye(4).repeat(8, 1)
    x_geom = x_fam @ torch.randn(4, 3) + 0.1 * torch.randn(32, 3)
    res_tr, _ = _residualize_against_family(x_geom, x_fam, x_geom, x_fam)
    # Residualized BPD must have near-zero inner product with family indicators
    assert float((x_fam.T @ res_tr).abs().max().item()) < 1e-3

    # Verify min_start_r=2 strictly charges >= 24 visits/token even when threshold forces immediate halt
    dummy_rec = {
        "by_R": {
            f"R{r}": {"gold_prob": 0.25 * r, "greedy_correct": int(r >= 2), "visits": 100 * r, "cpu_s": 1.0 * r}
            for r in (1, 2, 3, 4)
        }
    }
    pareto_r2 = evaluate_controller_pareto(
        [dummy_rec], {1: [-1.0], 2: [-1.0], 3: [-1.0]}, min_start_r=2, thresholds=[1e9]
    )
    assert pareto_r2[0]["mean_visits_per_token"] == 24.0
    assert pareto_r2[0]["depth_histogram"]["R1"] == 0
    assert pareto_r2[0]["depth_histogram"]["R2"] == 1


def test_paired_bootstrap_ci_direction() -> None:
    a = [1.0] * 30 + [0.0] * 10
    b = [0.0] * 30 + [0.0] * 10
    ci = _paired_bootstrap_ci(a, b, resamples=500, seed=7)
    assert ci["mean_diff"] > 0.5 and ci["excludes_zero_positive"] is True


def test_three_gdk_lane_fixtures(tmp_path: Path) -> None:
    for lane in ("anchored_distillation", "productive_recurrence", "runtime_superdispatch"):
        res = run_lane_fixture(lane, tmp_path / lane)
        assert res["custody_ok"] is True


def test_committed_rsi04_receipts_are_scrubbed() -> None:
    receipts_dir = Path(__file__).resolve().parent / "receipts"
    if not receipts_dir.is_dir():
        return
    forbidden = ("C:\\Users", "C:/Users", "patri", "sk-ant-", "hf_")
    for path in receipts_dir.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".md"):
            text = path.read_text(encoding="utf-8")
            for needle in forbidden:
                assert needle not in text, f"Unscrubbed token {needle!r} in {path.name}"
            if path.suffix == ".json":
                json.loads(text)
