"""Offline CPU Unit Tests for NB43-DG-CURATION-01 (Parallel Incumbents on Real DataGoblin Tasks)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from Gimme.nb43_dg_curation_01.dg_benchmark import (
    RETENTION_CANARY_40,
    apply_curation_action_safe,
    build_all_datagoblin_workloads,
    score_closed_loop_curation,
    score_constitution_prediction,
    score_curation_prediction,
    score_etiquette_prediction,
)
from Gimme.nb43_dg_curation_01.interpass_graft import (
    CoupledNanbeige43Graft,
    InterPassEBRModule,
    build_incumbent_graft,
    compute_multitoken_sft_ce_loss,
)


class _MicroRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (self.weight * x.float() * torch.rsqrt(var + self.eps)).to(x.dtype)


class _MicroLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, layer_idx: int) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.layer_idx = layer_idx
        self.in_norm = _MicroRMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.post_norm = _MicroRMSNorm(d)
        self.up = nn.Linear(d, 2 * d, bias=False)
        self.down = nn.Linear(2 * d, d, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: object | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, ...]:
        del position_ids, past_key_value, output_attentions, cache_position, kwargs
        b, q_len, d = hidden_states.shape
        h = self.in_norm(hidden_states)
        q = self.q(h).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=attention_mask is None)
        hidden_states = hidden_states + self.o(attn.transpose(1, 2).contiguous().view(b, q_len, d))
        hidden_states = hidden_states + self.down(F.silu(self.up(self.post_norm(hidden_states))))
        return (hidden_states, None) if use_cache else (hidden_states,)


class _MicroNanbeige(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=n_layers,
            num_loops=2,
            skip_loop_final_norm=False,
            eos_token_id=2,
        )
        self.model = nn.Module()
        self.model.config = self.config
        self.model.embed_tokens = nn.Embedding(vocab, d)
        self.model.layers = nn.ModuleList([_MicroLayer(d, n_heads, i) for i in range(n_layers)])
        self.model.norm = _MicroRMSNorm(d)
        self.model._update_causal_mask = self._causal_mask
        self.lm_head = nn.Linear(d, vocab, bias=False)

    @staticmethod
    def _causal_mask(
        attention_mask: torch.Tensor | None,
        inputs_embeds: torch.Tensor,
        cache_position: torch.Tensor,
        past_seen_tokens: int,
    ) -> torch.Tensor | None:
        del attention_mask
        q_len = inputs_embeds.shape[1]
        k_len = past_seen_tokens + q_len
        if q_len == 1:
            return None
        q_pos = cache_position.view(q_len, 1)
        k_pos = torch.arange(k_len, device=inputs_embeds.device).view(1, k_len)
        return torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(inputs_embeds.dtype)[None, None, :, :]


def test_datagoblin_workloads_custody_and_exact_oracle_scoring() -> None:
    bundle = build_all_datagoblin_workloads()
    assert bundle["test_reserved_accessed"] is False
    assert len(bundle["train"]) == 620
    assert len(bundle["cal"]) == 110
    assert len(RETENTION_CANARY_40) == 40

    # Verify gold completions achieve 100% under DataGoblin's own exact graders!
    wk = bundle["by_workload"]
    for ex in wk["curation"]["dev_id"][:10] + wk["curation"]["ood"][:10]:
        sc = score_curation_prediction(ex, ex.target_json)
        assert sc["parse_ok"] == 1 and sc["exact_match"] == 1 and sc["valid_progress"] == 1
        # Closed-loop oracle check
        task = ex.meta["task"]
        sel = list(ex.meta["optimal_selected"])
        rsc = score_closed_loop_curation(task, sel, ex.meta["optimal_rank"])
        assert rsc["valid_subset"] == 1 and rsc["exact_optimum"] == 1
        next_s, stopped = apply_curation_action_safe(task, sel, '{"id":"none","op":"stop"}')
        assert stopped is True and next_s == sel

    for ex in wk["etiquette"]["dev_id"][:10] + wk["etiquette"]["ood"][:10]:
        sc = score_etiquette_prediction(ex, ex.target_json)
        assert sc["parse_ok"] == 1 and sc["full_exact"] == 1 and sc["false_admission"] == 0

    for ex in wk["constitution"]["dev_id"][:10] + wk["constitution"]["ood"][:10]:
        sc = score_constitution_prediction(ex, ex.target_json)
        assert sc["parse_ok"] == 1 and sc["full_exact"] == 1 and sc["violation_f1"] == 1.0 and sc["false_accept"] == 0

    # Verify OOD constitution actually contains both unseen_op and compound slices
    ood_slices = {ex.sub_family.split(":", 1)[0] for ex in wk["constitution"]["ood"]}
    assert ood_slices == {"unseen_op", "compound"}


def test_multitoken_sft_ce_and_parallel_incumbent_parity() -> None:
    torch.manual_seed(7)
    base = _MicroNanbeige(vocab=128, d=64, n_layers=2, n_heads=4).eval()
    for p in base.parameters():
        p.requires_grad_(False)

    prompt_ids = [5, 11, 23, 37, 41, 59]
    target_ids = [12, 19, 31, 2]

    w0 = CoupledNanbeige43Graft(base, build_incumbent_graft("arm0_frozen_base", d_model=64), checkpoint_loop1=False)
    loss0, _ = compute_multitoken_sft_ce_loss(w0, prompt_ids, target_ids, torch.device("cpu"))

    for arm in ("arm1_ordinary_interpass_mlp", "arm2b_ebr_lm_only"):
        mod = build_incumbent_graft(arm, d_model=64, d_energy=32, num_steps=3)
        w = CoupledNanbeige43Graft(base, mod, freeze_backbone=True, checkpoint_loop1=True)
        w.train()
        w.base_model.eval()
        loss_init, _ = compute_multitoken_sft_ce_loss(w, prompt_ids, target_ids, torch.device("cpu"))
        assert abs(loss_init.item() - loss0.item()) < 1e-6, f"Step-0 CE mismatch for {arm}"

        # 2 optimizer steps verify gradient flows through checkpointed Loop 1 into all graft params
        opt = torch.optim.AdamW(w.trainable_parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad()
            loss, _ = compute_multitoken_sft_ce_loss(w, prompt_ids, target_ids, torch.device("cpu"))
            loss.backward()
            opt.step()
        assert mod.gamma_gate.abs().max().item() > 0.0
        for p in w.base_model.parameters():
            assert p.grad is None


def test_parallel_incumbent_param_match_and_riemannian_scale_invariance() -> None:
    for d_model, d_energy, tol in [(64, 32, 0.02), (3072, 384, 0.002)]:
        m1 = build_incumbent_graft("arm1_ordinary_interpass_mlp", d_model=d_model, d_energy=d_energy)
        m2 = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model, d_energy=d_energy)
        p1, p2 = m1.exact_param_count(), m2.exact_param_count()
        assert abs(p1 - p2) / max(p1, p2) < tol

    torch.manual_seed(17)
    thetas = {}
    for d_model, d_energy in [(64, 32), (3072, 384)]:
        ebr = InterPassEBRModule(d_model=d_model, d_energy=d_energy, num_steps=3)
        with torch.no_grad():
            _, stats = ebr(torch.randn(1, 4, d_model), torch.randn(1, 4, d_model))
        thetas[d_model] = float(stats["theta_graft"].mean().item())
        assert 0.10 < thetas[d_model] < 1.20
        assert float(stats["delta_e"].mean().item()) < 0.0
    assert max(thetas.values()) / min(thetas.values()) < 2.5


def test_receipt_custody_and_sha256_manifest() -> None:
    import hashlib
    import json
    from pathlib import Path

    study_dir = Path(__file__).resolve().parent
    sums_path = study_dir / "receipts" / "SHA256SUMS.txt"
    assert sums_path.exists()
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split("  ", 1)
        fpath = study_dir / rel_path
        assert fpath.exists(), f"Missing file in SHA256SUMS: {rel_path}"
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == expected_hash
        checked += 1
    assert checked >= 6

    receipt = json.loads((study_dir / "receipts" / "receipt_dg_curation_seed42.json").read_text(encoding="utf-8"))
    assert receipt["test_reserved_accessed"] is False
    assert receipt["paid_cloud_usd"] == 0.0
    for wk_cust in receipt["custody"].values():
        assert all(v == 0 for v in wk_cust["pairwise_root_overlaps"].values())
    assert set(receipt["arms"]) == {"arm0_frozen_base", "arm1_ordinary_interpass_mlp", "arm2b_ebr_lm_only"}
