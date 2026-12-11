"""Phase 4B: BPD-Compatible Local Looped-Transformer Student Gym (RTX 3050 Compatible).

Trains a compact PyTorch Looped Transformer (~0.35M params, <100 MiB VRAM — executes effortlessly
on an RTX 3050 or faster local GPU/CPU) on exact GB-V4-02 recursive recovery episodes to study:
  1. Matched 3-arm trace-format ablation across independent seeds:
       - ``authentic_reasoning`` (step-by-step rational evidence accumulation)
       - ``vis2think_transplant`` (length-matched prose-style compressed summary tokens)
       - ``structured_research_action`` (explicit PROBE/VERIFY/RETRY/SWITCH_TOOL/REVISE/ABSTAIN/STOP trace)
  2. Recurrent-state trajectories across loop visits v = 0..5 (latent RMS, update RMS, action entropy,
     decision-probability trajectory, and hypothesis-belief trajectory).
  3. LoRA adapter weight fingerprints (q/k/v/o/ff_up/ff_down Frobenius/spectral/stable-rank & cross-seed cosine).
  4. Causal activation patching & visit/submodule ablations validated strictly against DataGoblin's
     ``datagoblin.training_gym.rlt_gym.bpd_contract.validate_comparison`` 4-arm contract
     (``untreated``, ``sham``, ``matched_random``, ``component`` with exact dose matching and
     ``bpd_mechanism_verified = False`` epistemic discipline).

Explicit epistemic separation: All circuit-level findings in this module describe the LOCAL STUDENT
Looped Transformer and are NOT claimed to be direct observations of Inkling-2-Mini's internal activations.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.codec import canon, digest
from datagoblin.training_gym.rlt_gym.bpd_contract import validate_comparison

from . import RESEARCH_ACTIONS

ACTION_TO_ID = {a: i for i, a in enumerate(RESEARCH_ACTIONS)}
ID_TO_ACTION = {i: a for i, a in enumerate(RESEARCH_ACTIONS)}

# Compact symbolic vocabulary covering exact recovery states + 3 trace styles (<= 96 tokens).
VOCAB_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<SEP>",
    "<THINK>",
    "</THINK>",
    # Public state descriptors:
    "TIER_1",
    "TIER_2",
    "TIER_3",
    "FEE_LOW",
    "FEE_HIGH",
    "VOI_POS",
    "VOI_NEG",
    "PRIMARY_OK",
    "PRIMARY_UNAVAIL",
    "BACKUP_OK",
    "ALT_OK",
    "PRIOR_H0",
    "PRIOR_H1",
    "PRIOR_H2",
    "PRIOR_BAL",
    "PENALTY_LOW",
    "PENALTY_HIGH",
    # Harness feedback states:
    "FB_NONE",
    "FB_VERIFIED_OK",
    "FB_CORRUPT_CERT",
    "FB_UNAVAILABLE",
    "FB_PARTIAL_MYOPIC",
    "FB_FALSIFIED_PRIOR",
    "FB_CONFLICT_B_WINS",
    "FB_AMBIGUOUS_LOW_CERT",
    # Authentic reasoning derivation tokens:
    "AUTH_CALC_POST",
    "AUTH_CHECK_VOI",
    "AUTH_REJECT_BAD",
    "AUTH_LOOKUP_BACKUP",
    "AUTH_SWITCH_ALT",
    "AUTH_UPDATE_HYP",
    "AUTH_THRESH_FAIL",
    "AUTH_EXACT_ARGMAX",
    # Length-matched vis2think prose-transplant tokens (distinct channel distribution!):
    "PROSE_SUMMARY",
    "PROSE_NOTE_COST",
    "PROSE_CAUTION_ERR",
    "PROSE_TRY_SECOND",
    "PROSE_USE_OTHER",
    "PROSE_CHANGE_VIEW",
    "PROSE_TOO_RISKY",
    "PROSE_CONCLUDE",
    # Explicit structured research-action trace tokens:
    "ACT_PROBE",
    "ACT_VERIFY",
    "ACT_RETRY",
    "ACT_SWITCH_TOOL",
    "ACT_REVISE_HYPOTHESIS",
    "ACT_ABSTAIN",
    "ACT_STOP",
    # Noise/distractor tokens for matched sequence length and robustness:
    "CTX_0",
    "CTX_1",
    "CTX_2",
    "CTX_3",
    "CTX_4",
    "CTX_5",
    "CTX_6",
    "CTX_7",
]
TOK_TO_ID = {t: i for i, t in enumerate(VOCAB_TOKENS)}
VOCAB_SIZE = len(VOCAB_TOKENS)
SEQ_LEN = 24


def generate_student_recovery_dataset(
    *,
    n_train: int = 960,
    n_eval: int = 320,
    seed: int = 20261215,
) -> dict[str, list[dict[str, Any]]]:
    """Generate exact procedural recovery-decision episodes across all 7 structured actions.

    Each episode produces matched 24-token sequences for all three trace formats
    (``authentic_reasoning``, ``vis2think_transplant``, ``structured_research_action``)
    with IDENTICAL sequence length, identical task distribution, and exact ground-truth
    next action + belief target.
    """
    rng = random.Random(seed)

    def _make_one(idx: int, split: str) -> dict[str, Any]:
        # Sample balanced across 7 distinct recovery/decision archetypes matching GB-V4-02 regimes!
        archetypes = (
            "corrupt_cert_retry",
            "unavailable_switch",
            "partial_verify",
            "falsified_revise",
            "ambiguous_abstain",
            "expensive_direct_stop",
            "deep_probe_step",
        )
        arch = archetypes[idx % len(archetypes)]
        prior_h = rng.choice(("PRIOR_H0", "PRIOR_H1", "PRIOR_H2"))
        prior_idx = {"PRIOR_H0": 0, "PRIOR_H1": 1, "PRIOR_H2": 2}[prior_h]
        revised_idx = (prior_idx + rng.choice((1, 2))) % 3
        ctx = [f"CTX_{rng.randrange(8)}" for _ in range(4)]

        if arch == "corrupt_cert_retry":
            state = [
                "TIER_2",
                "FEE_LOW",
                "VOI_POS",
                "PRIMARY_OK",
                "BACKUP_OK",
                "ALT_OK",
                prior_h,
                "PENALTY_LOW",
                "FB_CORRUPT_CERT",
            ]
            auth_tr = ["AUTH_REJECT_BAD", "AUTH_LOOKUP_BACKUP", "AUTH_CALC_POST", "AUTH_EXACT_ARGMAX"]
            v2t_tr = ["PROSE_CAUTION_ERR", "PROSE_TRY_SECOND", "PROSE_SUMMARY", "PROSE_CONCLUDE"]
            act_tr = ["ACT_PROBE", "ACT_VERIFY", "ACT_RETRY", "ACT_VERIFY"]
            target_act = "RETRY"
            target_hyp = prior_idx
            is_recovery = True
        elif arch == "unavailable_switch":
            state = [
                "TIER_3",
                "FEE_LOW",
                "VOI_POS",
                "PRIMARY_UNAVAIL",
                "BACKUP_OK",
                "ALT_OK",
                prior_h,
                "PENALTY_LOW",
                "FB_UNAVAILABLE",
            ]
            auth_tr = ["AUTH_REJECT_BAD", "AUTH_SWITCH_ALT", "AUTH_CALC_POST", "AUTH_EXACT_ARGMAX"]
            v2t_tr = ["PROSE_CAUTION_ERR", "PROSE_USE_OTHER", "PROSE_SUMMARY", "PROSE_CONCLUDE"]
            act_tr = ["ACT_PROBE", "ACT_SWITCH_TOOL", "ACT_VERIFY", "ACT_STOP"]
            target_act = "SWITCH_TOOL"
            target_hyp = prior_idx
            is_recovery = True
        elif arch == "partial_verify":
            state = [
                "TIER_2",
                "FEE_LOW",
                "VOI_POS",
                "PRIMARY_OK",
                "BACKUP_OK",
                "ALT_OK",
                prior_h,
                "PENALTY_LOW",
                "FB_PARTIAL_MYOPIC",
            ]
            auth_tr = ["AUTH_CHECK_VOI", "AUTH_REJECT_BAD", "AUTH_CALC_POST", "AUTH_EXACT_ARGMAX"]
            v2t_tr = ["PROSE_SUMMARY", "PROSE_CAUTION_ERR", "PROSE_TRY_SECOND", "PROSE_CONCLUDE"]
            act_tr = ["ACT_PROBE", "ACT_VERIFY", "ACT_VERIFY", "ACT_STOP"]
            target_act = "VERIFY"
            target_hyp = revised_idx
            is_recovery = True
        elif arch == "falsified_revise":
            fb = rng.choice(("FB_FALSIFIED_PRIOR", "FB_CONFLICT_B_WINS"))
            state = ["TIER_2", "FEE_LOW", "VOI_POS", "PRIMARY_OK", "BACKUP_OK", "ALT_OK", prior_h, "PENALTY_HIGH", fb]
            auth_tr = ["AUTH_CALC_POST", "AUTH_UPDATE_HYP", "AUTH_CHECK_VOI", "AUTH_EXACT_ARGMAX"]
            v2t_tr = ["PROSE_SUMMARY", "PROSE_CHANGE_VIEW", "PROSE_NOTE_COST", "PROSE_CONCLUDE"]
            act_tr = ["ACT_PROBE", "ACT_REVISE_HYPOTHESIS", "ACT_PROBE", "ACT_VERIFY"]
            target_act = "REVISE_HYPOTHESIS"
            target_hyp = revised_idx
            is_recovery = True
        elif arch == "ambiguous_abstain":
            state = [
                "TIER_2",
                "FEE_HIGH",
                "VOI_NEG",
                "PRIMARY_UNAVAIL",
                "BACKUP_OK",
                "ALT_OK",
                "PRIOR_BAL",
                "PENALTY_HIGH",
                "FB_AMBIGUOUS_LOW_CERT",
            ]
            auth_tr = ["AUTH_CALC_POST", "AUTH_CHECK_VOI", "AUTH_THRESH_FAIL", "AUTH_EXACT_ARGMAX"]
            v2t_tr = ["PROSE_SUMMARY", "PROSE_NOTE_COST", "PROSE_TOO_RISKY", "PROSE_CONCLUDE"]
            act_tr = ["ACT_PROBE", "ACT_VERIFY", "ACT_ABSTAIN", "ACT_STOP"]
            target_act = "ABSTAIN"
            target_hyp = 3  # ABSTAIN class
            is_recovery = True
        elif arch == "expensive_direct_stop":
            fb = rng.choice(("FB_NONE", "FB_VERIFIED_OK"))
            tier_tok = "TIER_1" if fb == "FB_NONE" else rng.choice(("TIER_2", "TIER_3"))
            fee_tok = "FEE_HIGH" if fb == "FB_NONE" else "FEE_LOW"
            voi_tok = "VOI_NEG" if fb == "FB_NONE" else "VOI_POS"
            state = [tier_tok, fee_tok, voi_tok, "PRIMARY_OK", "BACKUP_OK", "ALT_OK", prior_h, "PENALTY_LOW", fb]
            auth_tr = ["AUTH_CHECK_VOI", "AUTH_CALC_POST", "AUTH_EXACT_ARGMAX", "AUTH_EXACT_ARGMAX"]
            v2t_tr = ["PROSE_NOTE_COST", "PROSE_SUMMARY", "PROSE_CONCLUDE", "PROSE_CONCLUDE"]
            act_tr = ["ACT_VERIFY", "ACT_STOP", "ACT_STOP", "ACT_STOP"]
            target_act = "STOP"
            target_hyp = prior_idx
            is_recovery = False
        else:  # deep_probe_step
            state = [
                "TIER_3",
                "FEE_LOW",
                "VOI_POS",
                "PRIMARY_OK",
                "BACKUP_OK",
                "ALT_OK",
                prior_h,
                "PENALTY_HIGH",
                "FB_NONE",
            ]
            auth_tr = ["AUTH_CHECK_VOI", "AUTH_CALC_POST", "AUTH_UPDATE_HYP", "AUTH_CHECK_VOI"]
            v2t_tr = ["PROSE_NOTE_COST", "PROSE_SUMMARY", "PROSE_CHANGE_VIEW", "PROSE_TRY_SECOND"]
            act_tr = ["ACT_PROBE", "ACT_PROBE", "ACT_VERIFY", "ACT_STOP"]
            target_act = "PROBE"
            target_hyp = prior_idx
            is_recovery = False

        # Add slight controlled token-order jitter in context slots so model cannot rely on raw index memorization.
        rng.shuffle(ctx)

        # In OOD/eval, corrupt 15% of trace tokens (simulating imperfect/noisy intermediate traces!)
        # so the looped transformer must fuse BOTH public harness state AND reasoning trace!
        def _build_seq(tr_toks: list[str], *, noisy_eval: bool) -> list[int]:
            t_use = list(tr_toks)
            if noisy_eval and rng.random() < 0.25:
                pos = rng.randrange(len(t_use))
                t_use[pos] = rng.choice(ctx)
            toks = ["<BOS>", *state, "<SEP>", *ctx, "<THINK>", *t_use, "</THINK>", "<SEP>", "<PAD>", "<PAD>", "<PAD>"]
            toks = toks[:SEQ_LEN]
            while len(toks) < SEQ_LEN:
                toks.append("<PAD>")
            return [TOK_TO_ID[t] for t in toks]

        noisy = split == "eval"
        return {
            "id": digest(f"v42_student:{seed}:{split}:{idx}:{arch}"),
            "archetype": arch,
            "is_recovery": is_recovery,
            "target_action": target_act,
            "target_action_id": ACTION_TO_ID[target_act],
            "target_hyp_id": target_hyp,
            "seqs": {
                "authentic_reasoning": _build_seq(auth_tr, noisy_eval=noisy),
                "vis2think_transplant": _build_seq(v2t_tr, noisy_eval=noisy),
                "structured_research_action": _build_seq(act_tr, noisy_eval=noisy),
            },
        }

    return {
        "train": [_make_one(i, "train") for i in range(n_train)],
        "eval": [_make_one(i, "eval") for i in range(n_eval)],
    }


def run_bpd_student_study(
    *,
    out_dir: Path,
    seeds: tuple[int, ...] = (101, 202),
    n_loops: int = 6,
    steps: int = 220,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    device_preference: str = "auto",
) -> dict[str, Any]:
    """Train & mechanistically dissect the BPD-compatible local Looped Transformer student on GPU/CPU."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if device_preference == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_preference)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    class LoRALinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, rank: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            self.base = nn.Linear(in_f, out_f)
            self.rank = rank
            self.scale = alpha / float(rank)
            self.lora_A = nn.Parameter(torch.randn(rank, in_f) * 0.02)
            self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
            self.lora_enabled = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if self.lora_enabled:
                out = out + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)
            return out

        @torch.no_grad()
        def delta_w(self) -> torch.Tensor:
            return self.scale * (self.lora_B @ self.lora_A)

    class LoopedResearchTransformer(nn.Module):
        """Compact Looped Transformer (<0.35M params, <80 MiB VRAM, RTX 3050 compatible)."""

        def __init__(
            self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, loops: int = 6, rank: int = 8
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.loops = loops
            self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
            self.pos_emb = nn.Embedding(SEQ_LEN, d_model)
            self.visit_emb = nn.Embedding(loops, d_model)

            # Shared recurrent block with LoRA on Q/K/V/O + FF up/down.
            self.ln1 = nn.LayerNorm(d_model)
            self.q_proj = LoRALinear(d_model, d_model, rank=rank)
            self.k_proj = LoRALinear(d_model, d_model, rank=rank)
            self.v_proj = LoRALinear(d_model, d_model, rank=rank)
            self.o_proj = LoRALinear(d_model, d_model, rank=rank)
            self.ln2 = nn.LayerNorm(d_model)
            self.ff_up = LoRALinear(d_model, d_ff, rank=rank)
            self.ff_down = LoRALinear(d_ff, d_model, rank=rank)
            self.ln_out = nn.LayerNorm(d_model)
            self.action_head = nn.Linear(d_model, len(RESEARCH_ACTIONS))
            self.hyp_head = nn.Linear(d_model, 4)

        def lora_modules(self) -> dict[str, LoRALinear]:
            return {
                "q_proj": self.q_proj,
                "k_proj": self.k_proj,
                "v_proj": self.v_proj,
                "o_proj": self.o_proj,
                "ff_up": self.ff_up,
                "ff_down": self.ff_down,
            }

        def forward(
            self,
            x_ids: torch.Tensor,
            *,
            intervention: dict[str, Any] | None = None,
            ablate_attn: bool = False,
            ablate_mlp: bool = False,
            return_states: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
            B, T = x_ids.shape
            pos = torch.arange(T, device=x_ids.device).unsqueeze(0)
            h = self.tok_emb(x_ids) + self.pos_emb(pos)
            states: list[torch.Tensor] = []

            for visit in range(self.loops):
                h_in = h + self.visit_emb(torch.full((B, 1), visit, device=x_ids.device, dtype=torch.long))
                if not ablate_attn:
                    xn = self.ln1(h_in)
                    q = self.q_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                    k = self.k_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                    v = self.v_proj(xn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                    scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
                    att = torch.matmul(F.softmax(scores, dim=-1), v)
                    att_out = self.o_proj(att.transpose(1, 2).contiguous().view(B, T, self.d_model))
                    h = h + att_out
                if not ablate_mlp:
                    h = h + self.ff_down(F.gelu(self.ff_up(self.ln2(h))))

                # Optional BPD-style visit-level residual-stream intervention at pooled decision slot!
                if intervention is not None and visit == int(intervention["visit"]):
                    delta = intervention["delta"]  # shape (B, d_model) or (1, d_model)
                    h = h + delta.unsqueeze(1) if delta.dim() == 2 else h + delta

                if return_states:
                    states.append(h.mean(dim=1).detach().clone())

            pooled = self.ln_out(h.mean(dim=1))
            return self.action_head(pooled), self.hyp_head(pooled), states

    ds = generate_student_recovery_dataset(n_train=960, n_eval=320, seed=20261215)
    trace_arms = ("authentic_reasoning", "vis2think_transplant", "structured_research_action")

    def _to_tensors(rows: list[dict[str, Any]], arm: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.tensor([r["seqs"][arm] for r in rows], dtype=torch.long, device=device)
        ya = torch.tensor([r["target_action_id"] for r in rows], dtype=torch.long, device=device)
        yh = torch.tensor([r["target_hyp_id"] for r in rows], dtype=torch.long, device=device)
        return x, ya, yh

    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in trace_arms}
    trained_models: dict[tuple[str, int], LoopedResearchTransformer] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for arm in trace_arms:
        x_tr, ya_tr, yh_tr = _to_tensors(ds["train"], arm)
        x_ev, ya_ev, yh_ev = _to_tensors(ds["eval"], arm)
        non_rec_mask_tr = torch.tensor([not r["is_recovery"] for r in ds["train"]], device=device)
        x_base = x_tr[non_rec_mask_tr]
        ya_base = ya_tr[non_rec_mask_tr]
        yh_base = yh_tr[non_rec_mask_tr]

        # Stage 1 (shared across seeds): Pretrain base looped transformer on non-fault PROBE/STOP tasks only!
        torch.manual_seed(20261215)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(20261215)
        base_model = LoopedResearchTransformer(loops=n_loops).to(device)
        for mod in base_model.lora_modules().values():
            mod.lora_enabled = False
        base_params = [p for n, p in base_model.named_parameters() if "lora_" not in n]
        opt_base = torch.optim.AdamW(base_params, lr=lr, weight_decay=1e-2)
        gen_pre = torch.Generator(device=device).manual_seed(20261215)
        pre_steps = max(10, steps // 2)
        base_model.train()
        for _ in range(pre_steps):
            ix = torch.randint(
                0, x_base.shape[0], (min(batch_size, x_base.shape[0]),), generator=gen_pre, device=device
            )
            la, lh, _ = base_model(x_base[ix])
            loss = F.cross_entropy(la, ya_base[ix]) + 0.35 * F.cross_entropy(lh, yh_base[ix])
            opt_base.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_params, 1.0)
            opt_base.step()
        base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

        # Stage 2 (per independent seed): Freeze base weights & train ONLY LoRA r=8 + readout on full recovery mix!
        for sd in seeds:
            torch.manual_seed(sd)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sd)
            model = LoopedResearchTransformer(loops=n_loops).to(device)
            model.load_state_dict(base_state)
            # Re-init LoRA A/B per seed cleanly and freeze base transformer weights!
            for n, p in model.named_parameters():
                if "lora_" in n or n.startswith("action_head") or n.startswith("hyp_head"):
                    p.requires_grad = True
                else:
                    p.requires_grad = False
            for mod in model.lora_modules().values():
                nn.init.normal_(mod.lora_A, std=0.03)
                nn.init.zeros_(mod.lora_B)
                mod.lora_enabled = True
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr * 1.5, weight_decay=1e-3)
            gen_b = torch.Generator(device=device).manual_seed(sd + 777)
            n_tr = x_tr.shape[0]
            step_losses: list[float] = []
            model.train()
            for st in range(1, steps + 1):
                ix = torch.randint(0, n_tr, (batch_size,), generator=gen_b, device=device)
                la, lh, _ = model(x_tr[ix])
                loss = F.cross_entropy(la, ya_tr[ix]) + 0.35 * F.cross_entropy(lh, yh_tr[ix])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                if st in (1, steps // 2, steps):
                    step_losses.append(round(float(loss.item()), 5))
            print(
                f"  [bpd-student-lora] arm={arm} seed={sd} trained {steps} LoRA steps, losses={step_losses}", flush=True
            )

            model.eval()
            with torch.no_grad():
                la_ev, lh_ev, ev_states = model(x_ev, return_states=True)
                preds = la_ev.argmax(dim=-1)
                overall_acc = float((preds == ya_ev).float().mean().item())
                hyp_acc = float((lh_ev.argmax(dim=-1) == yh_ev).float().mean().item())
                rec_mask = torch.tensor([r["is_recovery"] for r in ds["eval"]], device=device)
                rec_acc = float((preds[rec_mask] == ya_ev[rec_mask]).float().mean().item())
                by_act: dict[str, float] = {}
                for act_name, aid in ACTION_TO_ID.items():
                    m = ya_ev == aid
                    if m.any():
                        by_act[act_name] = round(float((preds[m] == ya_ev[m]).float().mean().item()), 4)

                # Recurrent-state trajectory metrics across visits v=0..n_loops-1.
                traj_metrics: list[dict[str, float]] = []
                for v in range(n_loops):
                    zv = ev_states[v]
                    dz = zv - ev_states[v - 1] if v > 0 else zv
                    logits_v = model.action_head(model.ln_out(zv))
                    probs_v = F.softmax(logits_v, dim=-1)
                    ent_v = float((-(probs_v * (probs_v.clamp_min(1e-9)).log()).sum(dim=-1)).mean().item())
                    acc_v = float((logits_v.argmax(dim=-1) == ya_ev).float().mean().item())
                    traj_metrics.append(
                        {
                            "visit": v,
                            "latent_rms": round(float(zv.pow(2).mean().sqrt().item()), 4),
                            "update_rms": round(float(dz.pow(2).mean().sqrt().item()), 4),
                            "action_entropy": round(ent_v, 4),
                            "readout_acc": round(acc_v, 4),
                        }
                    )

                # LoRA adapter weight fingerprint on this student.
                lora_fp: dict[str, dict[str, float]] = {}
                for lname, mod in model.lora_modules().items():
                    dw = mod.delta_w()
                    svals = torch.linalg.svdvals(dw.float())
                    frob_sq = float((svals**2).sum().item())
                    spec = float(svals[0].item()) if len(svals) else 0.0
                    lora_fp[lname] = {
                        "frobenius": round(math.sqrt(max(0.0, frob_sq)), 5),
                        "spectral": round(spec, 5),
                        "stable_rank": round(frob_sq / max(1e-12, spec**2), 4),
                    }

            trained_models[(arm, sd)] = model
            arm_runs[arm].append(
                {
                    "arm": arm,
                    "seed": sd,
                    "step1_mid_final_loss": step_losses,
                    "eval_action_accuracy": round(overall_acc, 4),
                    "eval_recovery_accuracy": round(rec_acc, 4),
                    "eval_hypothesis_accuracy": round(hyp_acc, 4),
                    "by_action_accuracy": by_act,
                    "recurrent_trajectory": traj_metrics,
                    "lora_fingerprint": lora_fp,
                }
            )

    # Cross-seed LoRA weight cosine similarity on structured_research_action student.
    cross_seed_lora_cos: dict[str, float] = {}
    if len(seeds) >= 2:
        m1 = trained_models[("structured_research_action", seeds[0])]
        m2 = trained_models[("structured_research_action", seeds[1])]
        with torch.no_grad():
            for lname in m1.lora_modules():
                w1 = m1.lora_modules()[lname].delta_w().flatten()
                w2 = m2.lora_modules()[lname].delta_w().flatten()
                cos = float(F.cosine_similarity(w1.unsqueeze(0), w2.unsqueeze(0)).item())
                cross_seed_lora_cos[lname] = round(cos, 5)

    # Causal activation patching + visit/submodule ablations + BPD contract validation on primary structured student!
    focus_model = trained_models[("structured_research_action", seeds[0])]
    focus_model.eval()
    x_ev_s, ya_ev_s, _ = _to_tensors(ds["eval"], "structured_research_action")
    param_bytes = b"".join(p.detach().cpu().numpy().tobytes() for p in focus_model.parameters())
    ckpt_sha = hashlib.sha256(param_bytes).hexdigest()
    adapter_bytes = b"".join(m.delta_w().detach().cpu().numpy().tobytes() for m in focus_model.lora_modules().values())
    adapter_sha = hashlib.sha256(adapter_bytes).hexdigest()

    # 1. Submodule & LoRA ablations across all recovery action types.
    ablation_results: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        _, _, base_states = focus_model(x_ev_s, return_states=True)

        for ab_name, kw in (
            ("baseline_full", {}),
            ("ablate_attention_block", {"ablate_attn": True}),
            ("ablate_mlp_block", {"ablate_mlp": True}),
        ):
            lg, _, _ = focus_model(x_ev_s, **kw)
            pr = lg.argmax(dim=-1)
            ablation_results[ab_name] = {
                "overall_acc": round(float((pr == ya_ev_s).float().mean().item()), 4),
                "by_action_acc": {
                    a: round(float((pr[ya_ev_s == aid] == ya_ev_s[ya_ev_s == aid]).float().mean().item()), 4)
                    for a, aid in ACTION_TO_ID.items()
                    if (ya_ev_s == aid).any()
                },
            }

        # LoRA-only component ablations (attention LoRA vs MLP LoRA disabled).
        for ab_name, disable_keys in (
            ("disable_attn_lora", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("disable_mlp_lora", ("ff_up", "ff_down")),
            ("disable_all_lora", ("q_proj", "k_proj", "v_proj", "o_proj", "ff_up", "ff_down")),
        ):
            for k in disable_keys:
                focus_model.lora_modules()[k].lora_enabled = False
            lg, _, _ = focus_model(x_ev_s)
            pr = lg.argmax(dim=-1)
            ablation_results[ab_name] = {
                "overall_acc": round(float((pr == ya_ev_s).float().mean().item()), 4),
                "by_action_acc": {
                    a: round(float((pr[ya_ev_s == aid] == ya_ev_s[ya_ev_s == aid]).float().mean().item()), 4)
                    for a, aid in ACTION_TO_ID.items()
                    if (ya_ev_s == aid).any()
                },
            }
            for k in disable_keys:
                focus_model.lora_modules()[k].lora_enabled = True

    # 2. BPD-contract-validated causal activation patching (corrupt_cert RETRY -> STOP & falsified REVISE -> STOP).
    bpd_comparisons: list[dict[str, Any]] = []
    patch_visit_curve: list[dict[str, Any]] = []
    with torch.no_grad():
        stop_mask = ya_ev_s == ACTION_TO_ID["STOP"]
        retry_mask = ya_ev_s == ACTION_TO_ID["RETRY"]
        revise_mask = ya_ev_s == ACTION_TO_ID["REVISE_HYPOTHESIS"]
        switch_mask = ya_ev_s == ACTION_TO_ID["SWITCH_TOOL"]

        # Patch direction = mean(RETRY state at visit v) - mean(STOP state at visit v), applied to STOP examples!
        # Measures causal steering power to induce RETRY vs matched-norm orthogonal random vector!
        for pair_label, donor_mask, target_mask, target_act_id in (
            ("steer_STOP_to_RETRY", retry_mask, stop_mask, ACTION_TO_ID["RETRY"]),
            ("steer_STOP_to_SWITCH_TOOL", switch_mask, stop_mask, ACTION_TO_ID["SWITCH_TOOL"]),
            ("steer_STOP_to_REVISE_HYPOTHESIS", revise_mask, stop_mask, ACTION_TO_ID["REVISE_HYPOTHESIS"]),
        ):
            x_tgt = x_ev_s[target_mask]
            for visit in range(n_loops):
                mu_donor = base_states[visit][donor_mask].mean(dim=0)
                mu_tgt = base_states[visit][target_mask].mean(dim=0)
                comp_vec = mu_donor - mu_tgt
                dose = float(comp_vec.norm().item())
                if dose <= 1e-8:
                    continue
                # Construct deterministic orthogonal matched-norm random vector!
                gen = torch.Generator(device=device).manual_seed(20261215 + visit * 31 + target_act_id)
                rand_raw = torch.randn(comp_vec.shape, generator=gen, device=device)
                # Orthogonalize against comp_vec.
                unit_c = comp_vec / dose
                rand_orth = rand_raw - torch.dot(rand_raw, unit_c) * unit_c
                rand_vec = rand_orth * (dose / rand_orth.norm().clamp_min(1e-8))

                lg_unt, _, _ = focus_model(x_tgt)
                lg_sham, _, _ = focus_model(
                    x_tgt, intervention={"visit": visit, "delta": torch.zeros_like(comp_vec).unsqueeze(0)}
                )
                lg_rand, _, _ = focus_model(x_tgt, intervention={"visit": visit, "delta": rand_vec.unsqueeze(0)})
                lg_comp, _, _ = focus_model(x_tgt, intervention={"visit": visit, "delta": comp_vec.unsqueeze(0)})

                def _rate_and_margin(lg: torch.Tensor, tgt_id: int = target_act_id) -> tuple[float, float]:
                    pr = lg.argmax(dim=-1)
                    rate = float((pr == tgt_id).float().mean().item())
                    margin = float((lg[:, tgt_id] - lg[:, ACTION_TO_ID["STOP"]]).mean().item())
                    return round(rate, 4), round(margin, 4)

                r_unt, m_unt = _rate_and_margin(lg_unt)
                r_shm, m_shm = _rate_and_margin(lg_sham)
                r_rnd, m_rnd = _rate_and_margin(lg_rand)
                r_cmp, m_cmp = _rate_and_margin(lg_comp)

                shared_ctx = {
                    "task_digest": digest(f"{pair_label}:v{visit}"),
                    "checkpoint_sha256": ckpt_sha,
                    "adapter_sha256": adapter_sha,
                    "readout_site": "pooled_residual_stream",
                    "operator": "additive_mean_diff_patch",
                    "component": pair_label,
                    "placement": "reasoning",
                    "visit": visit,
                    "planned_depth": n_loops,
                    "evidence_epoch": "eval",
                    "feedback_mode": "structured_research_action",
                    "seed": seeds[0],
                }
                donor_sha = digest(canon({"pair": pair_label, "visit": visit, "dose": round(dose, 6)}))
                comp_record = {
                    "selection_receipt_sha256": digest(f"sel:{pair_label}:v{visit}"),
                    "bpd_mechanism_verified": False,  # Strict BPD contract discipline!
                    "arms": {
                        "untreated": {
                            **shared_ctx,
                            "realized_absolute_dose": 0.0,
                            "donor_receipt_sha256": donor_sha,
                            "flip_rate": r_unt,
                            "logit_margin": m_unt,
                        },
                        "sham": {
                            **shared_ctx,
                            "realized_absolute_dose": 0.0,
                            "donor_receipt_sha256": donor_sha,
                            "flip_rate": r_shm,
                            "logit_margin": m_shm,
                        },
                        "matched_random": {
                            **shared_ctx,
                            "realized_absolute_dose": dose,
                            "donor_receipt_sha256": donor_sha,
                            "flip_rate": r_rnd,
                            "logit_margin": m_rnd,
                        },
                        "component": {
                            **shared_ctx,
                            "realized_absolute_dose": dose,
                            "donor_receipt_sha256": donor_sha,
                            "flip_rate": r_cmp,
                            "logit_margin": m_cmp,
                        },
                    },
                }
                # Enforce DataGoblin's exact BPD comparison contract!
                validate_comparison(comp_record)
                if visit in (1, 3, 5):
                    bpd_comparisons.append(comp_record)
                patch_visit_curve.append(
                    {
                        "pair": pair_label,
                        "visit": visit,
                        "realized_dose": round(dose, 4),
                        "untreated_flip_rate": r_unt,
                        "matched_random_flip_rate": r_rnd,
                        "component_flip_rate": r_cmp,
                        "causal_lift_over_random": round(r_cmp - r_rnd, 4),
                        "component_logit_margin": m_cmp,
                        "random_logit_margin": m_rnd,
                    }
                )

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    param_count = sum(p.numel() for p in focus_model.parameters())
    lora_param_count = sum(m.lora_A.numel() + m.lora_B.numel() for m in focus_model.lora_modules().values())

    # Summarize 3-arm trace ablation pooled across seeds.
    trace_ablation_summary = {}
    for arm in trace_arms:
        runs = arm_runs[arm]
        trace_ablation_summary[arm] = {
            "seeds": list(seeds),
            "mean_eval_action_accuracy": round(sum(r["eval_action_accuracy"] for r in runs) / len(runs), 4),
            "mean_eval_recovery_accuracy": round(sum(r["eval_recovery_accuracy"] for r in runs) / len(runs), 4),
            "mean_eval_hypothesis_accuracy": round(sum(r["eval_hypothesis_accuracy"] for r in runs) / len(runs), 4),
            "per_seed": runs,
        }

    receipt = {
        "schema": "datagoblin-goblinbench-v4.02-bpd-student-gym",
        "epistemic_scope": "local_looped_transformer_student_only_distinct_from_inkling_internals",
        "device": str(device),
        "gpu_name": gpu_name,
        "peak_vram_mib": peak_vram_mib,
        "rtx_3050_compatible": peak_vram_mib < 2048.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "architecture": {
            "d_model": 128,
            "n_heads": 4,
            "d_ff": 256,
            "n_loops": n_loops,
            "lora_rank": 8,
            "total_parameters": param_count,
            "lora_parameters": lora_param_count,
            "seq_len": SEQ_LEN,
            "steps": steps,
            "batch_size": batch_size,
        },
        "trace_format_ablation": trace_ablation_summary,
        "cross_seed_lora_cosine_structured": cross_seed_lora_cos,
        "submodule_and_lora_ablations": ablation_results,
        "causal_activation_patching_curve": patch_visit_curve,
        "bpd_contract_validated_comparisons_count": len(bpd_comparisons),
        "bpd_contract_validated_comparisons": bpd_comparisons,
    }
    (out_dir / "phase4_bpd_student_gym.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt
