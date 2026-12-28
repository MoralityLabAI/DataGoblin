"""Local RTX 5080 Unquantized BF16 Evaluator for Parallel Incumbents on Real DataGoblin Tasks ($0.00).

Compares strictly the two CE-only parallel incumbents qualified in BPD PR #454 against frozen base:
  - `arm0_frozen_base`: unmodified frozen `Nanbeige/Nanbeige4.3-3B` (0 trainable params)
  - `arm1_ordinary_interpass_mlp`: CE-only ordinary inter-pass MLP (2,509,392 params)
  - `arm2b_ebr_lm_only`: CE-only Riemannian K=3 spherical EBR (2,511,109 params)

Evaluates real multi-token JSON generation (`use_cache=True`) across:
  1. DataGoblin Evidence Curation (`MeTTa.looped_sft` + `MeTTa.sft_oracle`): single-step + closed-loop rollout
  2. DataGoblin Collection Etiquette Annotation (`MeTTa.curation_gym` x `EtiquettePolicy`)
  3. DataGoblin Constitutional Recipe Critique (`DataRecipe` x `ConstitutionalValidator`, unseen ops + compound OOD)
  4. General Retention Canary 40 (exact multi-token accuracy + first-token KL drift vs unmodified base)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from Gimme.nb43_dg_curation_01.dg_benchmark import (  # noqa: E402
    DGTaskExample,
    apply_curation_action_safe,
    build_all_datagoblin_workloads,
    encode_chat_prompt_and_target,
    encode_retention_canary,
    score_closed_loop_curation,
    score_constitution_prediction,
    score_curation_prediction,
    score_etiquette_prediction,
)
from Gimme.nb43_dg_curation_01.interpass_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    build_incumbent_graft,
    compute_multitoken_sft_ce_loss,
    greedy_generate_json,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _newton_schulz_5(g: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    x = x / (x.norm() + eps)
    for _ in range(5):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonAdamWOptimizer:
    """EBR App. A.2 Muon (2D matrices) + AdamW (vectors/scalars) + bias-corrected EMA."""

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        lr_muon: float = 3e-3,
        lr_adam: float = 1.5e-3,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        ema_decay: float = 0.96,
    ) -> None:
        self.muon_params: list[torch.nn.Parameter] = []
        self.adam_params: list[torch.nn.Parameter] = []
        for p in module.parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 16:
                self.muon_params.append(p)
            else:
                self.adam_params.append(p)
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.muon_buf: dict[int, torch.Tensor] = {id(p): torch.zeros_like(p) for p in self.muon_params}
        self.adam = (
            torch.optim.AdamW(self.adam_params, lr=lr_adam, weight_decay=weight_decay)
            if self.adam_params
            else None
        )
        self.ema_decay = ema_decay
        self.step_count = 0
        self.ema_shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in module.state_dict().items()
        }

    def zero_grad(self) -> None:
        for p in self.muon_params:
            p.grad = None
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, module: torch.nn.Module, lr_scale: float = 1.0) -> None:
        self.step_count += 1
        eff_muon_lr = self.lr_muon * lr_scale
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.muon_buf[id(p)]
            buf.mul_(self.momentum).add_(g)
            orth = _newton_schulz_5(g + self.momentum * buf)
            scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
            if self.weight_decay > 0.0:
                p.mul_(1.0 - eff_muon_lr * self.weight_decay)
            p.add_(orth, alpha=-eff_muon_lr * scale)

        if self.adam is not None:
            for group in self.adam.param_groups:
                group["lr"] = self.lr_adam * lr_scale
            self.adam.step()

        eff_decay = min(self.ema_decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        for k, v in module.state_dict().items():
            self.ema_shadow[k].mul_(eff_decay).add_(v.detach().float(), alpha=1.0 - eff_decay)

    @torch.no_grad()
    def apply_ema(self, module: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in module.state_dict().items()}
        module.load_state_dict({k: v.to(backup[k].dtype) for k, v in self.ema_shadow.items()})
        return backup

    @torch.no_grad()
    def restore(self, module: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        module.load_state_dict(backup)


@torch.no_grad()
def eval_teacher_forced_cal(
    wrapped: CoupledNanbeige43Graft,
    cal_encoded: list[tuple[DGTaskExample, list[int], list[int]]],
    device: torch.device,
) -> dict[str, Any]:
    wrapped.eval()
    by_fam: dict[str, list[dict[str, float]]] = defaultdict(list)
    all_rows: list[dict[str, float]] = []
    for ex, pids, tids in cal_encoded:
        _, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
        by_fam[ex.task_family].append(m)
        all_rows.append(m)

    def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
        return {
            "n": len(rows),
            "ce": round(float(np.mean([r["loss_ce"] for r in rows])), 5),
            "tok_acc": round(float(np.mean([r["tok_acc"] for r in rows])), 4),
            "exact_seq": round(float(np.mean([r["exact_seq"] for r in rows])), 4),
            "rel_dh": round(float(np.mean([r["rel_dh"] for r in rows])), 5),
        }

    return {
        "overall": _agg(all_rows),
        "by_family": {fam: _agg(rows) for fam, rows in sorted(by_fam.items())},
    }


@torch.no_grad()
def evaluate_curation_split(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    run_closed_loop: bool = True,
    max_rollout_steps: int = 6,
    disable_gate: bool = False,
) -> dict[str, Any]:
    wrapped.eval()
    step_scores: list[dict[str, Any]] = []
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rollout_scores: list[dict[str, Any]] = []
    rollout_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rel_dhs: list[float] = []
    thetas: list[float] = []
    delta_es: list[float] = []

    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=28, disable_gate=disable_gate
        )
        sc = score_curation_prediction(ex, pred_txt)
        step_scores.append(sc)
        by_fam[ex.sub_family].append(sc)
        rel_dhs.append(st["rel_dh"])
        thetas.append(st["theta_graft"])
        delta_es.append(st["delta_e"])

        if run_closed_loop and "task" in ex.meta:
            task = ex.meta["task"]
            sel = list(ex.meta["selected_before"])
            # Step 0 already generated above!
            sel, stopped = apply_curation_action_safe(task, sel, pred_txt)
            turns = 1
            while not stopped and turns < max_rollout_steps:
                # Re-render updated state using DataGoblin's exact MeTTa prompt
                from Gimme.nb43_dg_curation_01.dg_benchmark import _format_curation_user_msg

                u_next = _format_curation_user_msg(task, sel)
                p_next, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, u_next, None)
                pred_next, _, _ = greedy_generate_json(
                    wrapped, tokenizer, p_next, device, max_new_tokens=28, disable_gate=disable_gate
                )
                sel, stopped = apply_curation_action_safe(task, sel, pred_next)
                turns += 1
            rsc = score_closed_loop_curation(task, sel, ex.meta["optimal_rank"])
            rsc["turns"] = turns
            rollout_scores.append(rsc)
            rollout_by_fam[ex.sub_family].append(rsc)

    def _agg_step(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "parse_ok": round(float(np.mean([r["parse_ok"] for r in rows])), 4),
            "exact_edit": round(float(np.mean([r["exact_match"] for r in rows])), 4),
            "valid_progress": round(float(np.mean([r["valid_progress"] for r in rows])), 4),
            "premature_stop": round(float(np.mean([r["premature_stop"] for r in rows])), 4),
            "over_edit": round(float(np.mean([r["over_edit"] for r in rows])), 4),
        }

    def _agg_roll(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        return {
            "n": len(rows),
            "valid_subset": round(float(np.mean([r["valid_subset"] for r in rows])), 4),
            "exact_optimum": round(float(np.mean([r["exact_optimum"] for r in rows])), 4),
            "goal_coverage_ratio": round(float(np.mean([r["goal_coverage_ratio"] for r in rows])), 4),
            "mean_turns": round(float(np.mean([r["turns"] for r in rows])), 2),
        }

    return {
        "single_step": _agg_step(step_scores),
        "single_step_by_family": {f: _agg_step(r) for f, r in sorted(by_fam.items())},
        "closed_loop_rollout": _agg_roll(rollout_scores),
        "closed_loop_by_family": {f: _agg_roll(r) for f, r in sorted(rollout_by_fam.items())},
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
        "mean_theta_graft": round(float(np.mean(thetas)), 5),
        "mean_delta_e": round(float(np.mean(delta_es)), 5),
    }


@torch.no_grad()
def evaluate_etiquette_split(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    disable_gate: bool = False,
) -> dict[str, Any]:
    wrapped.eval()
    rows: list[dict[str, Any]] = []
    rel_dhs: list[float] = []
    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=48, disable_gate=disable_gate
        )
        rows.append(score_etiquette_prediction(ex, pred_txt))
        rel_dhs.append(st["rel_dh"])
    return {
        "n": len(rows),
        "parse_ok": round(float(np.mean([r["parse_ok"] for r in rows])), 4),
        "disposition_acc": round(float(np.mean([r["disposition_acc"] for r in rows])), 4),
        "violations_exact": round(float(np.mean([r["violations_exact"] for r in rows])), 4),
        "full_exact": round(float(np.mean([r["full_exact"] for r in rows])), 4),
        "false_admission": round(float(np.mean([r["false_admission"] for r in rows])), 4),
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
    }


@torch.no_grad()
def evaluate_constitution_split(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    disable_gate: bool = False,
) -> dict[str, Any]:
    wrapped.eval()
    rows: list[dict[str, Any]] = []
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rel_dhs: list[float] = []
    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=56, disable_gate=disable_gate
        )
        sc = score_constitution_prediction(ex, pred_txt)
        rows.append(sc)
        slice_key = ex.sub_family.split(":", 1)[0]
        by_slice[slice_key].append(sc)
        rel_dhs.append(st["rel_dh"])

    def _agg(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rlist),
            "parse_ok": round(float(np.mean([r["parse_ok"] for r in rlist])), 4),
            "decision_acc": round(float(np.mean([r["decision_acc"] for r in rlist])), 4),
            "violations_exact": round(float(np.mean([r["violations_exact"] for r in rlist])), 4),
            "violation_f1": round(float(np.mean([r["violation_f1"] for r in rlist])), 4),
            "full_exact": round(float(np.mean([r["full_exact"] for r in rlist])), 4),
            "false_accept": round(float(np.mean([r["false_accept"] for r in rlist])), 4),
        }

    return {
        "overall": _agg(rows),
        "by_slice": {k: _agg(v) for k, v in sorted(by_slice.items())},
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
    }


@torch.no_grad()
def evaluate_retention_canary(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    canary_encoded: list[tuple[str, str, list[int], str]],
    device: torch.device,
    base_log_probs: list[torch.Tensor] | None = None,
    *,
    max_new_tokens: int = 8,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    wrapped.eval()
    eos_id = int(getattr(wrapped.base_model.config, "eos_token_id", 166101) or 166101)
    correct = 0
    kls: list[float] = []
    rel_dhs: list[float] = []
    lps_out: list[torch.Tensor] = []
    per_domain_ok: dict[str, list[int]] = defaultdict(list)

    for idx, (_cid, dom, ids, gold_str) in enumerate(canary_encoded):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = wrapped(x, use_cache=True, logits_to_keep=1)
        lg = out.logits[0, -1]
        lp = F.log_softmax(lg, dim=-1)
        rel_dhs.append(float(out.graft_stats["rel_delta_h"][0, -1].item()))
        if base_log_probs is not None:
            bp = base_log_probs[idx].to(device)
            kls.append(float((bp.exp() * (bp - lp)).sum().clamp_min(0.0).item()))
        else:
            lps_out.append(lp.cpu())

        gen_ids: list[int] = []
        next_tok = int(lg.argmax().item())
        kv = out.past_key_values
        for _ in range(max_new_tokens):
            if next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            dec_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n" in dec_txt and dec_txt.strip():
                break
            step_x = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            step_out = wrapped(step_x, past_key_values=kv, use_cache=True, logits_to_keep=1)
            kv = step_out.past_key_values
            next_tok = int(step_out.logits[0, -1].argmax().item())

        raw_dec = tokenizer.decode(gen_ids, skip_special_tokens=True).strip() if gen_ids else ""
        lines = raw_dec.splitlines()
        pred_norm = lines[0].strip().rstrip(".,!") if lines else ""
        ok = int(pred_norm.lower() == gold_str.strip().lower())
        correct += ok
        per_domain_ok[dom].append(ok)

    summary = {
        "n_items": len(canary_encoded),
        "exact_acc": round(correct / len(canary_encoded), 4),
        "correct_count": correct,
        "mean_kl_vs_base": round(float(np.mean(kls)), 6) if kls else 0.0,
        "max_kl_vs_base": round(float(np.max(kls)), 6) if kls else 0.0,
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
        "per_domain_acc": {d: round(sum(v) / len(v), 4) for d, v in sorted(per_domain_ok.items())},
    }
    return summary, lps_out


def main() -> None:
    p = argparse.ArgumentParser(description="Parallel incumbent BF16 eval on real DataGoblin curation & annotation")
    p.add_argument("--model-dir", required=True, help="Local path to Nanbeige/Nanbeige4.3-3B@1839e48b")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["arm0_frozen_base", "arm1_ordinary_interpass_mlp", "arm2b_ebr_lm_only"],
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--d-energy", type=int, default=384)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--lr-muon", type=float, default=3e-3)
    p.add_argument("--lr-adam", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    bundle = build_all_datagoblin_workloads()

    train_enc = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["train"]
    ]
    cal_enc = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["cal"]
    ]
    canary_enc = encode_retention_canary(tok)

    seq_lens = [len(p_ids) + len(t_ids) for _, p_ids, t_ids in train_enc]
    tgt_lens = [len(t_ids) for _, _, t_ids in train_enc]
    print(
        f"[NB43-DG-CURATION-01] train={len(train_enc)} cal={len(cal_enc)} canary={len(canary_enc)} | "
        f"seq_len mean={np.mean(seq_lens):.0f} max={max(seq_lens)} | "
        f"tgt_len mean={np.mean(tgt_lens):.1f} max={max(tgt_lens)}",
        flush=True,
    )

    t_load0 = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    ).to(device)
    base.eval()
    for p_base in base.parameters():
        p_base.requires_grad_(False)
    d_model = int(base.config.hidden_size)
    assert d_model == 3072 and int(base.config.num_hidden_layers) == 22 and int(base.config.num_loops) == 2
    load_s = time.perf_counter() - t_load0
    print(f"[NB43-DG-CURATION-01] Loaded frozen Nanbeige4.3-3B BF16 in {load_s:.2f}s", flush=True)

    receipt_path = out_dir / f"receipt_dg_curation_seed{args.seed}.json"
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"

    if receipt_path.exists():
        results = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(f"[NB43-DG-CURATION-01] Resuming receipt with completed arms: {list(results['arms'].keys())}", flush=True)
    else:
        results = {
            "study_id": "NB43-DG-CURATION-01",
            "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
            "quant": "bf16",
            "seed": args.seed,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "gpu_name": torch.cuda.get_device_name(device),
            "custody": bundle["custody"],
            "test_reserved_accessed": False,
            "paid_cloud_usd": 0.0,
            "train_token_stats": {
                "mean_seq_len": round(float(np.mean(seq_lens)), 1),
                "max_seq_len": int(max(seq_lens)),
                "mean_target_len": round(float(np.mean(tgt_lens)), 1),
                "max_target_len": int(max(tgt_lens)),
            },
            "arms": {},
        }

    base_canary_lps: list[torch.Tensor] | None = (
        torch.load(base_lps_path, map_location="cpu") if base_lps_path.exists() else None
    )

    wk = bundle["by_workload"]

    for arm in args.arms:
        if arm in results["arms"]:
            if arm == "arm0_frozen_base" and base_canary_lps is None:
                _g0 = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
                _w0 = CoupledNanbeige43Graft(base, _g0, freeze_backbone=True, checkpoint_loop1=False)
                _, base_canary_lps = evaluate_retention_canary(_w0, tok, canary_enc, device, None)
                torch.save(base_canary_lps, base_lps_path)
            print(f"[NB43-DG-CURATION-01] Skipping completed arm: {arm}", flush=True)
            continue

        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = build_incumbent_graft(
            arm, d_model=d_model, d_energy=args.d_energy, num_steps=args.num_steps
        ).to(device)
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)

        train_history: list[dict[str, Any]] = []
        best_epoch = 0
        ckpt_path: Path | None = ckpt_dir / f"{arm}_seed{args.seed}.pt" if arm != "arm0_frozen_base" else None
        ckpt_sha: str | None = None

        if arm != "arm0_frozen_base" and ckpt_path is not None and ckpt_path.exists():
            saved = torch.load(ckpt_path, map_location="cpu")
            best_epoch = int(saved.get("best_epoch", 0))
            train_history = list(saved.get("train_history", []))
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved["state_dict"].items()})
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            print(f"[{arm}] Loaded existing checkpoint {ckpt_path.name} (best_epoch={best_epoch})", flush=True)
        elif arm != "arm0_frozen_base":
            opt = MuonAdamWOptimizer(
                graft_mod,
                lr_muon=args.lr_muon,
                lr_adam=args.lr_adam,
                weight_decay=args.weight_decay,
            )
            total_opt_steps = max(1, math.ceil(len(train_enc) / args.grad_accum) * args.epochs)
            warmup_steps = max(2, int(0.10 * total_opt_steps))
            opt_step_idx = 0
            best_cal_ce = float("inf")
            best_state: dict[str, torch.Tensor] | None = None

            for ep in range(1, args.epochs + 1):
                wrapped.train()
                wrapped.base_model.eval()
                order = list(range(len(train_enc)))
                random.Random(args.seed * 100 + ep).shuffle(order)

                ep_ce = 0.0
                ep_tok = 0.0
                ep_seq = 0.0
                opt.zero_grad()
                accum = 0
                t_ep0 = time.perf_counter()

                for step_i, idx in enumerate(order, start=1):
                    _ex, pids, tids = train_enc[idx]
                    loss, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
                    (loss / args.grad_accum).backward()
                    ep_ce += m["loss_ce"]
                    ep_tok += m["tok_acc"]
                    ep_seq += m["exact_seq"]
                    accum += 1

                    if accum == args.grad_accum or step_i == len(order):
                        torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
                        opt_step_idx += 1
                        if opt_step_idx <= warmup_steps:
                            lr_scale = opt_step_idx / warmup_steps
                        else:
                            prog = (opt_step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                        opt.step(graft_mod, lr_scale=lr_scale)
                        opt.zero_grad()
                        accum = 0

                backup = opt.apply_ema(graft_mod)
                cal_ep = eval_teacher_forced_cal(wrapped, cal_enc, device)
                ema_snap = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                opt.restore(graft_mod, backup)

                dt_ep = time.perf_counter() - t_ep0
                row = {
                    "epoch": ep,
                    "train_ce": round(ep_ce / len(order), 5),
                    "train_tok_acc": round(ep_tok / len(order), 4),
                    "train_exact_seq": round(ep_seq / len(order), 4),
                    "cal_ce": cal_ep["overall"]["ce"],
                    "cal_tok_acc": cal_ep["overall"]["tok_acc"],
                    "cal_exact_seq": cal_ep["overall"]["exact_seq"],
                    "cal_rel_dh": cal_ep["overall"]["rel_dh"],
                    "cal_by_family": cal_ep["by_family"],
                    "epoch_s": round(dt_ep, 2),
                }
                train_history.append(row)
                print(
                    f"[{arm}] ep {ep}/{args.epochs} train_ce={row['train_ce']:.4f} "
                    f"seq={row['train_exact_seq']:.3f} | cal_ce={row['cal_ce']:.4f} "
                    f"cal_seq={row['cal_exact_seq']:.3f} rel_dh={row['cal_rel_dh']:.4f} ({dt_ep:.1f}s)",
                    flush=True,
                )
                if cal_ep["overall"]["ce"] < best_cal_ce:
                    best_cal_ce = cal_ep["overall"]["ce"]
                    best_state = ema_snap
                    best_epoch = ep

            assert best_state is not None and ckpt_path is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            torch.save(
                {
                    "arm": arm,
                    "seed": args.seed,
                    "best_epoch": best_epoch,
                    "d_model": d_model,
                    "d_energy": args.d_energy,
                    "num_steps": args.num_steps,
                    "train_history": train_history,
                    "state_dict": best_state,
                },
                ckpt_path,
            )
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        # Full multi-token greedy `use_cache=True` evaluation across all 3 real DataGoblin workloads + canary!
        cal_final = eval_teacher_forced_cal(wrapped, cal_enc, device)
        cur_dev = evaluate_curation_split(wrapped, tok, wk["curation"]["dev_id"], device, run_closed_loop=True)
        cur_ood = evaluate_curation_split(wrapped, tok, wk["curation"]["ood"], device, run_closed_loop=True)
        etq_dev = evaluate_etiquette_split(wrapped, tok, wk["etiquette"]["dev_id"], device)
        etq_ood = evaluate_etiquette_split(wrapped, tok, wk["etiquette"]["ood"], device)
        con_dev = evaluate_constitution_split(wrapped, tok, wk["constitution"]["dev_id"], device)
        con_ood = evaluate_constitution_split(wrapped, tok, wk["constitution"]["ood"], device)

        if arm == "arm0_frozen_base":
            canary_eval, base_canary_lps = evaluate_retention_canary(wrapped, tok, canary_enc, device, None)
            torch.save(base_canary_lps, base_lps_path)
            disable_gate_check = None
        else:
            canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
            # Causal recovery check across 10 items per workload (30 total)
            dg_cur = evaluate_curation_split(
                wrapped, tok, wk["curation"]["dev_id"][:10], device, run_closed_loop=False, disable_gate=True
            )
            dg_etq = evaluate_etiquette_split(wrapped, tok, wk["etiquette"]["dev_id"][:10], device, disable_gate=True)
            dg_con = evaluate_constitution_split(
                wrapped, tok, wk["constitution"]["dev_id"][:10], device, disable_gate=True
            )
            disable_gate_check = {
                "curation_dev10_exact": dg_cur["single_step"]["exact_edit"],
                "etiquette_dev10_full": dg_etq["full_exact"],
                "constitution_dev10_full": dg_con["overall"]["full_exact"],
            }

        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        arm_s = time.perf_counter() - t_arm0

        results["arms"][arm] = {
            "trainable_params": wrapped.trainable_param_count(),
            "best_epoch": best_epoch,
            "wall_seconds": round(arm_s, 2),
            "peak_vram_allocated_mib": round(peak_alloc_mib, 1),
            "peak_vram_reserved_mib": round(peak_res_mib, 1),
            "checkpoint_file": ckpt_path.name if ckpt_path else None,
            "checkpoint_sha256": ckpt_sha,
            "train_history": train_history,
            "cal_teacher_forced": cal_final,
            "curation_dev_id": cur_dev,
            "curation_ood_conflict": cur_ood,
            "etiquette_dev_id": etq_dev,
            "etiquette_ood_storyworld": etq_ood,
            "constitution_dev_id": con_dev,
            "constitution_ood": con_ood,
            "retention_canary_40": canary_eval,
            "ablation_disable_gate_dev30": disable_gate_check,
        }
        results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
        receipt_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        cd_s, cd_r = cur_dev["single_step"], cur_dev["closed_loop_rollout"]
        co_s, co_r = cur_ood["single_step"], cur_ood["closed_loop_rollout"]
        print(
            f"[SUMMARY {arm}] "
            f"CUR(dev exact={cd_s['exact_edit']:.3f} prog={cd_s['valid_progress']:.3f} "
            f"opt={cd_r['exact_optimum']:.3f} | ood_conf prog={co_s['valid_progress']:.3f} "
            f"opt={co_r['exact_optimum']:.3f}) | "
            f"ETQ(dev={etq_dev['full_exact']:.3f} ood={etq_ood['full_exact']:.3f} "
            f"fa={etq_ood['false_admission']:.3f}) | "
            f"CON(dev={con_dev['overall']['full_exact']:.3f} "
            f"ood_f1={con_ood['overall']['violation_f1']:.3f} "
            f"ood_dec={con_ood['overall']['decision_acc']:.3f}) | "
            f"CANARY={canary_eval['exact_acc']:.3f} kl={canary_eval['mean_kl_vs_base']:.5f} | "
            f"vram={peak_alloc_mib:.0f}/{peak_res_mib:.0f} MiB ({arm_s:.1f}s)",
            flush=True,
        )

    print(f"[NB43-DG-CURATION-01] DONE -> {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
