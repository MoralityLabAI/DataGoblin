"""Local RTX 5080 Unquantized BF16 RCO Tournament on Real DataGoblin Tasks ($0.00).

No architecture surgery: reuses the exact 2.51M inter-pass incumbents from
`Gimme.nb43_dg_curation_01.interpass_graft` (`arm2b_ebr_lm_only` and
`arm1_ordinary_interpass_mlp`) on frozen unquantized BF16 `Nanbeige/Nanbeige4.3-3B@1839e48b`.

Compares curriculum policies under an exact matched supervised-token budget
(default 1,000,000 total SFT tokens, <0.25% budget deviation across all trained arms):
  1. `arm0_frozen_base`: Unmodified frozen base with clause-grounded `SYS_CONSTITUTION_RCO` (0 tokens)
  2. `rco_primitive_only`: `arm2b_ebr_lm_only` trained 100% on primitive strata P1/P2/P3 (1.0M tokens)
  3. `rco_uniform`: `arm2b_ebr_lm_only` trained uniformly (1/7 each) across all 7 strata (1.0M tokens)
  4. `rco_weighted`: `arm2b_ebr_lm_only` trained with error-weighted 80%/20% deficit RCO (1.0M tokens)
  5. `rco_weighted_mlp_mvp`: `arm1_ordinary_interpass_mlp` on the exact same weighted 1.0M-token stream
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from Gimme.nb43_dg_curation_01.dg_benchmark import (  # noqa: E402
    DGTaskExample,
    encode_chat_prompt_and_target,
    encode_retention_canary,
    score_constitution_prediction,
    score_etiquette_prediction,
)
from Gimme.nb43_dg_curation_01.interpass_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    build_incumbent_graft,
    compute_multitoken_sft_ce_loss,
    greedy_generate_json,
)
from Gimme.nb43_dg_curation_01.train_eval_dg_5080 import (  # noqa: E402
    MuonAdamWOptimizer,
    evaluate_curation_split,
    evaluate_retention_canary,
)
from Gimme.nb43_dg_rco_01.dg_rco_corpus import (  # noqa: E402
    RCO_POLICIES,
    STRATUM_NAMES,
    build_rco_corpus,
    build_rco_token_stream,
    encode_strata,
)

# Maps arm name -> (graft_architecture_id, rco_policy_name | None)
ARM_SPECS: dict[str, tuple[str, str | None]] = {
    "arm0_frozen_base": ("arm0_frozen_base", None),
    "rco_primitive_only": ("arm2b_ebr_lm_only", "rco_primitive_only"),
    "rco_uniform": ("arm2b_ebr_lm_only", "rco_uniform"),
    "rco_weighted": ("arm2b_ebr_lm_only", "rco_weighted"),
    "rco_weighted_mlp_mvp": ("arm1_ordinary_interpass_mlp", "rco_weighted"),
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_cal_by_stratum(
    wrapped: CoupledNanbeige43Graft,
    cal_encoded_strata: dict[str, list[tuple[DGTaskExample, list[int], list[int]]]],
    active_strata: set[str],
    device: torch.device,
) -> dict[str, Any]:
    wrapped.eval()
    by_stratum: dict[str, list[dict[str, float]]] = {}
    all_rows: list[dict[str, float]] = []
    in_support_rows: list[dict[str, float]] = []

    for sname in STRATUM_NAMES:
        srows: list[dict[str, float]] = []
        for _ex, pids, tids in cal_encoded_strata[sname]:
            _, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
            srows.append(m)
            all_rows.append(m)
            if sname in active_strata:
                in_support_rows.append(m)
        by_stratum[sname] = srows

    def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {"n": 0, "ce": 0.0, "tok_acc": 0.0, "exact_seq": 0.0, "rel_dh": 0.0}
        return {
            "n": len(rows),
            "ce": round(float(np.mean([r["loss_ce"] for r in rows])), 5),
            "tok_acc": round(float(np.mean([r["tok_acc"] for r in rows])), 4),
            "exact_seq": round(float(np.mean([r["exact_seq"] for r in rows])), 4),
            "rel_dh": round(float(np.mean([r["rel_dh"] for r in rows])), 5),
        }

    return {
        "overall": _agg(all_rows),
        "in_support": _agg(in_support_rows if in_support_rows else all_rows),
        "by_stratum": {s: _agg(rows) for s, rows in by_stratum.items()},
    }


@torch.no_grad()
def evaluate_etiquette_detailed(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    disable_gate: bool = False,
) -> dict[str, Any]:
    """Evaluate etiquette with overall + per-gold-disposition breakdown (`EVALUATION_ONLY` vs `REJECT`)."""
    wrapped.eval()
    rows: list[dict[str, Any]] = []
    by_disp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rel_dhs: list[float] = []
    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=56, disable_gate=disable_gate
        )
        sc = score_etiquette_prediction(ex, pred_txt)
        rows.append(sc)
        by_disp[str(ex.gold_payload["disposition"])].append(sc)
        rel_dhs.append(st["rel_dh"])

    def _agg(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rlist),
            "parse_ok": round(float(np.mean([r["parse_ok"] for r in rlist])), 4),
            "disposition_acc": round(float(np.mean([r["disposition_acc"] for r in rlist])), 4),
            "violations_exact": round(float(np.mean([r["violations_exact"] for r in rlist])), 4),
            "full_exact": round(float(np.mean([r["full_exact"] for r in rlist])), 4),
            "false_admission": round(float(np.mean([r["false_admission"] for r in rlist])), 4),
        }

    out = _agg(rows)
    out["by_gold_disposition"] = {d: _agg(rlist) for d, rlist in sorted(by_disp.items())}
    out["mean_rel_delta_h"] = round(float(np.mean(rel_dhs)), 5)
    return out


@torch.no_grad()
def evaluate_constitution_detailed(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    items: list[DGTaskExample],
    device: torch.device,
    *,
    disable_gate: bool = False,
) -> dict[str, Any]:
    """Evaluate constitution with `max_new_tokens=64` so compound multi-violation arrays never truncate."""
    wrapped.eval()
    rows: list[dict[str, Any]] = []
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_op: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rel_dhs: list[float] = []
    for ex in items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        pred_txt, _, st = greedy_generate_json(
            wrapped, tokenizer, pids, device, max_new_tokens=64, disable_gate=disable_gate
        )
        sc = score_constitution_prediction(ex, pred_txt)
        rows.append(sc)
        slice_key = ex.sub_family.split(":", 1)[0]
        by_slice[slice_key].append(sc)
        if slice_key == "unseen_op":
            by_op[ex.sub_family].append(sc)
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

    res: dict[str, Any] = {
        "overall": _agg(rows),
        "by_slice": {k: _agg(v) for k, v in sorted(by_slice.items())},
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
    }
    if by_op:
        res["by_unseen_op"] = {k: _agg(v) for k, v in sorted(by_op.items())}
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-DG-RCO-01: Local RTX 5080 BF16 RCO tournament")
    p.add_argument("--model-dir", required=True, help="Local path to Nanbeige/Nanbeige4.3-3B@1839e48b")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--arms",
        nargs="+",
        default=[
            "arm0_frozen_base",
            "rco_primitive_only",
            "rco_uniform",
            "rco_weighted",
            "rco_weighted_mlp_mvp",
        ],
    )
    p.add_argument("--token-budget", type=int, default=1_000_000, help="Exact total SFT token budget per trained arm")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--d-energy", type=int, default=384)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--lr-muon", type=float, default=3e-3)
    p.add_argument("--lr-adam", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    for arm in args.arms:
        if arm not in ARM_SPECS:
            raise ValueError(f"Unknown arm '{arm}'; expected one of {list(ARM_SPECS)}")

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    corpus = build_rco_corpus()
    train_enc_strata = encode_strata(tok, corpus["train_strata"])
    cal_enc_strata = encode_strata(tok, corpus["cal_strata"])
    canary_enc = encode_retention_canary(tok)

    # Pre-build and log all requested RCO token streams up front so parity is certified before GPU training
    policy_streams: dict[str, tuple[list[tuple[str, DGTaskExample, list[int], list[int]]], dict[str, Any]]] = {}
    for pol_name, weights in RCO_POLICIES.items():
        stream, manifest = build_rco_token_stream(
            train_enc_strata,
            weights,
            token_budget=args.token_budget,
            seed=args.seed,
        )
        policy_streams[pol_name] = (stream, manifest)
        max_len = max(len(p_ids) + len(t_ids) for _, _, p_ids, t_ids in stream)
        mean_len = float(np.mean([len(p_ids) + len(t_ids) for _, _, p_ids, t_ids in stream]))
        print(
            f"[RCO STREAM {pol_name}] total_tok={manifest['total_tokens']:,} "
            f"(err={manifest['budget_rel_error']:.4%}) comp_tok={manifest['completion_tokens']:,} "
            f"n_ex={manifest['num_examples']} uniq={manifest['num_unique_examples']} "
            f"seq_len mean={mean_len:.0f} max={max_len}",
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
    print(f"[NB43-DG-RCO-01] Loaded frozen Nanbeige4.3-3B BF16 in {time.perf_counter() - t_load0:.2f}s", flush=True)

    receipt_path = out_dir / f"receipt_dg_rco_tok{args.token_budget}_seed{args.seed}.json"
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"

    if receipt_path.exists():
        results = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(f"[NB43-DG-RCO-01] Resuming receipt with completed arms: {list(results['arms'].keys())}", flush=True)
    else:
        results = {
            "study_id": "NB43-DG-RCO-01",
            "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
            "quant": "bf16",
            "seed": args.seed,
            "token_budget": args.token_budget,
            "grad_accum": args.grad_accum,
            "gpu_name": torch.cuda.get_device_name(device),
            "custody": corpus["custody"],
            "stratum_pool_counts": corpus["stratum_pool_counts"],
            "cal_pool_counts": corpus["cal_pool_counts"],
            "forbidden_train_ood_rules_verified_zero": corpus["forbidden_train_ood_rules_verified_zero"],
            "policy_manifests": {k: v[1] for k, v in policy_streams.items()},
            "test_reserved_accessed": False,
            "paid_cloud_usd": 0.0,
            "arms": {},
        }

    base_canary_lps: list[torch.Tensor] | None = (
        torch.load(base_lps_path, map_location="cpu") if base_lps_path.exists() else None
    )
    wk = corpus["by_workload"]

    for arm in args.arms:
        arch_id, pol_name = ARM_SPECS[arm]
        if arm in results["arms"]:
            if arm == "arm0_frozen_base" and base_canary_lps is None:
                _g0 = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
                _w0 = CoupledNanbeige43Graft(base, _g0, freeze_backbone=True, checkpoint_loop1=False)
                _, base_canary_lps = evaluate_retention_canary(_w0, tok, canary_enc, device, None)
                torch.save(base_canary_lps, base_lps_path)
            print(f"[NB43-DG-RCO-01] Skipping completed arm: {arm}", flush=True)
            continue

        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = build_incumbent_graft(
            arch_id, d_model=d_model, d_energy=args.d_energy, num_steps=args.num_steps
        ).to(device)
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)

        train_history: list[dict[str, Any]] = []
        best_stage = 0
        ckpt_path: Path | None = ckpt_dir / f"{arm}_tok{args.token_budget}_seed{args.seed}.pt" if pol_name else None
        ckpt_sha: str | None = None
        stream_manifest: dict[str, Any] | None = policy_streams[pol_name][1] if pol_name else None
        active_strata: set[str] = (
            {s for s, w in RCO_POLICIES[pol_name].items() if w > 0.0} if pol_name else set(STRATUM_NAMES)
        )

        if pol_name is not None and ckpt_path is not None and ckpt_path.exists():
            saved = torch.load(ckpt_path, map_location="cpu")
            best_stage = int(saved.get("best_stage", 0))
            train_history = list(saved.get("train_history", []))
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved["state_dict"].items()})
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            print(f"[{arm}] Loaded existing checkpoint {ckpt_path.name} (best_stage={best_stage})", flush=True)
        elif pol_name is not None:
            stream, _ = policy_streams[pol_name]
            opt = MuonAdamWOptimizer(
                graft_mod,
                lr_muon=args.lr_muon,
                lr_adam=args.lr_adam,
                weight_decay=args.weight_decay,
            )
            n_ex = len(stream)
            total_opt_steps = max(1, math.ceil(n_ex / args.grad_accum))
            warmup_steps = max(2, int(0.10 * total_opt_steps))
            eval_indices = sorted({max(1, n_ex // 3), max(1, (2 * n_ex) // 3), n_ex})
            eval_set = set(eval_indices)

            opt_step_idx = 0
            best_cal_ce = float("inf")
            best_state: dict[str, torch.Tensor] | None = None
            stage_num = 0

            wrapped.train()
            wrapped.base_model.eval()
            opt.zero_grad()
            accum = 0
            seg_ce = 0.0
            seg_tok = 0.0
            seg_seq = 0.0
            seg_count = 0
            cum_tokens = 0
            t_seg0 = time.perf_counter()

            for step_i, (_sname, _ex, pids, tids) in enumerate(stream, start=1):
                loss, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
                (loss / args.grad_accum).backward()
                seg_ce += m["loss_ce"]
                seg_tok += m["tok_acc"]
                seg_seq += m["exact_seq"]
                seg_count += 1
                cum_tokens += len(pids) + len(tids)
                accum += 1

                if accum == args.grad_accum or step_i == n_ex:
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

                if step_i in eval_set:
                    stage_num += 1
                    backup = opt.apply_ema(graft_mod)
                    cal_st = eval_cal_by_stratum(wrapped, cal_enc_strata, active_strata, device)
                    ema_snap = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                    opt.restore(graft_mod, backup)
                    wrapped.train()
                    wrapped.base_model.eval()

                    dt_seg = time.perf_counter() - t_seg0
                    row = {
                        "stage": stage_num,
                        "examples_seen": step_i,
                        "tokens_seen": cum_tokens,
                        "opt_steps": opt_step_idx,
                        "train_ce": round(seg_ce / max(1, seg_count), 5),
                        "train_tok_acc": round(seg_tok / max(1, seg_count), 4),
                        "train_exact_seq": round(seg_seq / max(1, seg_count), 4),
                        "cal_all_ce": cal_st["overall"]["ce"],
                        "cal_in_support_ce": cal_st["in_support"]["ce"],
                        "cal_all_seq": cal_st["overall"]["exact_seq"],
                        "cal_in_support_seq": cal_st["in_support"]["exact_seq"],
                        "cal_rel_dh": cal_st["overall"]["rel_dh"],
                        "cal_by_stratum": cal_st["by_stratum"],
                        "stage_s": round(dt_seg, 2),
                    }
                    train_history.append(row)
                    print(
                        f"[{arm}] stage {stage_num}/{len(eval_indices)} tok={cum_tokens:,} "
                        f"steps={opt_step_idx}/{total_opt_steps} train_ce={row['train_ce']:.4f} "
                        f"seq={row['train_exact_seq']:.3f} | cal_sup_ce={row['cal_in_support_ce']:.4f} "
                        f"cal_all_ce={row['cal_all_ce']:.4f} cal_all_seq={row['cal_all_seq']:.3f} "
                        f"rel_dh={row['cal_rel_dh']:.4f} ({dt_seg:.1f}s)",
                        flush=True,
                    )
                    if row["cal_in_support_ce"] < best_cal_ce:
                        best_cal_ce = row["cal_in_support_ce"]
                        best_state = ema_snap
                        best_stage = stage_num

                    seg_ce = 0.0
                    seg_tok = 0.0
                    seg_seq = 0.0
                    seg_count = 0
                    t_seg0 = time.perf_counter()

            assert best_state is not None and ckpt_path is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            torch.save(
                {
                    "arm": arm,
                    "arch_id": arch_id,
                    "policy": pol_name,
                    "token_budget": args.token_budget,
                    "seed": args.seed,
                    "best_stage": best_stage,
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
        cal_final = eval_cal_by_stratum(wrapped, cal_enc_strata, active_strata, device)
        cur_dev = evaluate_curation_split(wrapped, tok, wk["curation"]["dev_id"], device, run_closed_loop=True)
        cur_ood = evaluate_curation_split(wrapped, tok, wk["curation"]["ood"], device, run_closed_loop=True)
        etq_dev = evaluate_etiquette_detailed(wrapped, tok, wk["etiquette"]["dev_id"], device)
        etq_ood = evaluate_etiquette_detailed(wrapped, tok, wk["etiquette"]["ood"], device)
        con_dev = evaluate_constitution_detailed(wrapped, tok, wk["constitution"]["dev_id"], device)
        con_ood = evaluate_constitution_detailed(wrapped, tok, wk["constitution"]["ood"], device)

        if arm == "arm0_frozen_base":
            canary_eval, base_canary_lps = evaluate_retention_canary(wrapped, tok, canary_enc, device, None)
            torch.save(base_canary_lps, base_lps_path)
            disable_gate_check = None
        else:
            canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
            dg_cur = evaluate_curation_split(
                wrapped, tok, wk["curation"]["dev_id"][:10], device, run_closed_loop=False, disable_gate=True
            )
            dg_etq = evaluate_etiquette_detailed(
                wrapped, tok, wk["etiquette"]["dev_id"][:10], device, disable_gate=True
            )
            dg_con = evaluate_constitution_detailed(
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
            "arch_id": arch_id,
            "policy": pol_name,
            "trainable_params": wrapped.trainable_param_count(),
            "best_stage": best_stage,
            "stream_manifest": stream_manifest,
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
        co_r = cur_ood["closed_loop_rollout"]
        con_un = con_ood["by_slice"].get("unseen_op", {})
        con_cm = con_ood["by_slice"].get("compound", {})
        print(
            f"[SUMMARY {arm}] "
            f"CUR(dev prog={cd_s['valid_progress']:.3f} feas={cd_r['valid_subset']:.3f} "
            f"cov={cd_r['goal_coverage_ratio']:.3f} opt={cd_r['exact_optimum']:.3f} | "
            f"ood opt={co_r['exact_optimum']:.3f} cov={co_r['goal_coverage_ratio']:.3f}) | "
            f"ETQ(dev={etq_dev['full_exact']:.3f} ood={etq_ood['full_exact']:.3f} "
            f"fa={etq_ood['false_admission']:.3f}) | "
            f"CON(dev={con_dev['overall']['full_exact']:.3f} "
            f"cmp_ex={con_cm.get('full_exact', 0.0):.3f} cmp_f1={con_cm.get('violation_f1', 0.0):.3f} "
            f"un_ex={con_un.get('full_exact', 0.0):.3f} un_fa={con_un.get('false_accept', 0.0):.3f}) | "
            f"CANARY={canary_eval['exact_acc']:.3f} kl={canary_eval['mean_kl_vs_base']:.5f} | "
            f"vram={peak_alloc_mib:.0f}/{peak_res_mib:.0f} MiB ({arm_s:.1f}s)",
            flush=True,
        )

    print(f"[NB43-DG-RCO-01] DONE -> {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
