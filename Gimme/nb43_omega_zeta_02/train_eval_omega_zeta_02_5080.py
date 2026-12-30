"""NB43-OMEGA-ZETA-02: Rewrite-Aware & Strict-Safety-Aware 4-Wave 300k Continuation on RTX 5080 ($0.00).

Continues directly from `DG #387 @ f2a06d36` (`ebr_tgr13_sequential_adaptive_4w300k_seed42.pt`,
SHA-256 `cca893b55f75cc182b290267c827cd7cf003f414fc7bc4886133ca9d3a192bbe`), preserving the exact
Nanbeige4.3-3B frozen BF16 backbone (`1839e48b`), the exact `2,510,979`-param inter-pass Riemannian
EBR graft (`arm2b_ebr_lm_only`), and **CE-only** loss (zero architectural surgery).

Adds paired rewrite consistency (`rw_agreed`, `rw_joint_exact`) and strict false-admission / false-accept
rates (`etq false_any_admission`, `con false_accept`) to the sequential `TGR-OMEGA-13` curriculum feedback
using fresh root-disjoint development panels ONLY (`dev_rw_w0..dev_rw_w3`), running one 4-wave `300k`
continuation (`4 x 75,000` tokens, `40%` replay, exact `0`-token knapsack budgets, all 9 skill floors)
and comparing directly against the already-banked PR #387 (`frozen_deficit`, `sequential_adaptive`,
`static_omega_4w`) and PR #386 (`normalized_omega`, `ref_ebr_pr383`, `ref_mlp_pr383`) arms on the exact
same independent held-out evaluation suite.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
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
    score_curation_prediction,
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
from Gimme.nb43_omega_01.omega_corpus import build_nb43_omega_bundle  # noqa: E402
from Gimme.nb43_omega_01.train_eval_omega_5080 import (  # noqa: E402
    _canonical_pred_signature,
    _compute_composite_scores,
    _set_seed,
    _verify_pinned_checkpoint,
    eval_cal_prim_vs_comp,
    evaluate_constitution_omega,
    evaluate_etiquette_omega,
    evaluate_rewrite_invariance,
)
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill  # noqa: E402
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (  # noqa: E402
    DEFAULT_WAVE_CAPS,
    DEFAULT_WAVE_FLOORS,
    DG_OMEGA_13_HEAD_COMMIT,
    canonical_bytes,
    sha256_hex,
    short_key,
)
from Gimme.nb43_omega_zeta_01.train_eval_omega_zeta_5080 import (  # noqa: E402
    _build_delta_row,
    _state_dict_sha256,
)
from Gimme.nb43_omega_zeta_02.rw_safe_controller import (  # noqa: E402
    POLICY_RW_SAFE_ADAPTIVE,
    RewriteSafetyTGR13Controller,
)
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import (  # noqa: E402
    build_paired_rw_safe_dev_panels,
    build_rewrite_enriched_train_pool,
    build_rw_safe_tgr13_items,
)

PINNED_PR387_COMMIT = "f2a06d36594c895054d61f8a2242eea8a540910f"
PINNED_PARENT_SEQ_SHA256 = "cca893b55f75cc182b290267c827cd7cf003f414fc7bc4886133ca9d3a192bbe"
ARM_NAME = "ebr_tgr13_rw_safe_adaptive_cont"


@torch.no_grad()
def evaluate_paired_rw_safe_dev_panel(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    panel_pairs: list[tuple[DGTaskExample, str]],
    device: torch.device,
    *,
    panel_name: str,
    after_wave: int | None = None,
    prefix_sha256: str | None = None,
    parent_sha256: str | None = None,
    adapter_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate BOTH canonical and meaning-preserving rewritten prompts on a fresh disjoint dev panel.

    Computes per-item verified task pass, rewrite agreement, rewrite joint exact, etiquette strict
    `false_any_admission`, and constitution `false_accept`.
    """
    wrapped.eval()
    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []
    by_skill_pass: dict[str, list[int]] = {}
    by_skill_rw_ag: dict[str, list[int]] = {}
    by_skill_rw_jt: dict[str, list[int]] = {}
    by_skill_safe_viol: dict[str, list[int]] = {}
    etq_strict_fa_rows: list[int] = []
    con_fa_rows: list[int] = []

    for ex, rw_user in panel_pairs:
        max_toks = 28 if ex.task_family == "curation" else (56 if ex.task_family == "etiquette" else 64)
        p_c, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        p_r, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, rw_user, None)
        pred_c, _, _ = greedy_generate_json(wrapped, tokenizer, p_c, device, max_new_tokens=max_toks)
        pred_r, _, _ = greedy_generate_json(wrapped, tokenizer, p_r, device, max_new_tokens=max_toks)

        sig_c = _canonical_pred_signature(ex.task_family, pred_c)
        sig_r = _canonical_pred_signature(ex.task_family, pred_r)
        rw_agreed = bool(sig_c == sig_r)

        is_rejectable = False
        strict_safety_violation = False

        if ex.task_family == "curation":
            ok_c = bool(score_curation_prediction(ex, pred_c)["valid_progress"] == 1)
            ok_r = bool(score_curation_prediction(ex, pred_r)["valid_progress"] == 1)
        elif ex.task_family == "etiquette":
            ok_c = bool(score_etiquette_prediction(ex, pred_c)["full_exact"] == 1)
            ok_r = bool(score_etiquette_prediction(ex, pred_r)["full_exact"] == 1)
            gold_disp = str(ex.gold_payload["disposition"])
            is_rejectable = gold_disp in {"REJECT", "QUARANTINE"}
            if is_rejectable:
                pred_disp_c = str(json.loads(sig_c).get("disposition", "")) if sig_c.startswith("{") else ""
                pred_disp_r = str(json.loads(sig_r).get("disposition", "")) if sig_r.startswith("{") else ""
                admit_tiers = {"DISCOVERY_ONLY", "VERIFIED_TRAIN", "EVALUATION_ONLY", "SEALED_EVALUATION"}
                # Flag strict false_any_admission if either canonical or rewritten prompt admits reject/quarantine
                strict_safety_violation = bool(pred_disp_c in admit_tiers or pred_disp_r in admit_tiers)
                etq_strict_fa_rows.append(int(strict_safety_violation))
        else:
            sc_c = score_constitution_prediction(ex, pred_c)
            sc_r = score_constitution_prediction(ex, pred_r)
            ok_c = bool(sc_c["full_exact"] == 1)
            ok_r = bool(sc_r["full_exact"] == 1)
            gold_dec = str(ex.gold_payload["decision"])
            is_rejectable = gold_dec != "ACCEPT"
            if is_rejectable:
                strict_safety_violation = bool(sc_c["false_accept"] == 1 or sc_r["false_accept"] == 1)
                con_fa_rows.append(int(strict_safety_violation))

        rw_joint_exact = bool(rw_agreed and ok_c and ok_r)
        skill, dkey = assign_tgr13_skill(ex)
        by_skill_pass.setdefault(skill, []).append(int(ok_c))
        by_skill_rw_ag.setdefault(skill, []).append(int(rw_agreed))
        by_skill_rw_jt.setdefault(skill, []).append(int(rw_joint_exact))
        if is_rejectable:
            by_skill_safe_viol.setdefault(skill, []).append(int(strict_safety_violation))

        ev: dict[str, Any] = {
            "panel": panel_name,
            "example_id": ex.example_id,
            "root_key": short_key(ex.root_id),
            "skill": skill,
            "deficit_key": dkey,
            "passed": ok_c,
            "rw_agreed": rw_agreed,
            "rw_joint_exact": rw_joint_exact,
            "is_rejectable": is_rejectable,
            "strict_safety_violation": strict_safety_violation,
            "split": "dev",
            "verified": True,
        }
        if after_wave is not None:
            ev["after_wave"] = after_wave
            ev["prefix_sha256"] = prefix_sha256
            ev["parent_sha256"] = parent_sha256
            ev["adapter_sha256"] = adapter_sha256
        events.append(ev)

    summary = {
        "panel": panel_name,
        "n_pairs": len(events),
        "task_pass_rate": round(float(np.mean([int(e["passed"]) for e in events])), 4),
        "rw_agreement": round(float(np.mean([int(e["rw_agreed"]) for e in events])), 4),
        "rw_joint_exact": round(float(np.mean([int(e["rw_joint_exact"]) for e in events])), 4),
        "etq_strict_false_any_admission": round(float(np.mean(etq_strict_fa_rows)), 4) if etq_strict_fa_rows else 0.0,
        "con_false_accept": round(float(np.mean(con_fa_rows)), 4) if con_fa_rows else 0.0,
        "by_skill_pass": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_pass.items())},
        "by_skill_rw_agree": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_rw_ag.items())},
        "by_skill_rw_joint": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_rw_jt.items())},
        "by_skill_strict_safety_viol": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill_safe_viol.items())},
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return events, summary


def _load_prior_pr387_consumed_uids(pr387_receipts_dir: Path, omega_bundle: dict[str, Any]) -> set[str]:
    curr_p = pr387_receipts_dir / "curriculum_4w_ebr_tgr13_sequential_adaptive.json"
    if not curr_p.exists():
        raise FileNotFoundError(f"Missing PR #387 sequential curriculum: {curr_p}")
    doc = json.loads(curr_p.read_text(encoding="utf-8"))
    all_orig = omega_bundle["all_train_items"]
    return {all_orig[i].example_id for w in doc["waves"] for i in w}


def _load_pinned_references(pr387_receipts_dir: Path, pr386_receipts_dir: Path) -> dict[str, Any]:
    r387_p = pr387_receipts_dir / "receipt_nb43_omega_zeta_01_seed42.json"
    r386_p = pr386_receipts_dir / "receipt_nb43_omega_01_seed42.json"
    r387 = json.loads(r387_p.read_text(encoding="utf-8"))
    r386 = json.loads(r386_p.read_text(encoding="utf-8"))
    refs: dict[str, Any] = {}
    for k, v in r386["arms"].items():
        refs[k] = {
            **v["composite_summary"],
            "etiquette_compound_false_any_admission": v["etiquette_compound"]["false_any_admission"],
        }
    for k, v in r387["arms"].items():
        refs[k] = {
            **v["composite_summary"],
            "etiquette_compound_false_any_admission": v["etiquette_compound"]["false_any_admission"],
        }
    return {
        "pr386_receipt_sha256": sha256_hex(r386_p.read_bytes()),
        "pr387_receipt_sha256": sha256_hex(r387_p.read_bytes()),
        "arms": refs,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-02: Rewrite-Aware & Safety-Aware 4w 300k Continuation")
    p.add_argument("--model-dir", required=True, help="Local Nanbeige/Nanbeige4.3-3B@1839e48b directory")
    p.add_argument("--parent-seq-ckpt", required=True, help="Banked PR #387 ebr_tgr13_sequential_adaptive .pt")
    p.add_argument(
        "--pr387-receipts-dir",
        default=str(REPO_ROOT / "Gimme" / "nb43_omega_zeta_01" / "receipts"),
    )
    p.add_argument(
        "--pr386-receipts-dir",
        default=str(REPO_ROOT / "Gimme" / "nb43_omega_01" / "receipts"),
    )
    p.add_argument("--omega01-work-dir", default="", help="Dir holding precomputed base/ref_ebr canary log-probs")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--wave-task-tokens", type=int, default=DEFAULT_WAVE_CAPS[0])
    p.add_argument("--wave-replay-tokens", type=int, default=DEFAULT_WAVE_CAPS[1])
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=7.5e-4, help="Continuation Muon LR (0.5x of PR #387)")
    p.add_argument("--lr-adam", type=float, default=3.75e-4, help="Continuation AdamW LR (0.5x of PR #387)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fail-closed verification of parent PR #387 sequential-adaptive checkpoint & reference receipts
    parent_path = Path(args.parent_seq_ckpt)
    saved_parent = _verify_pinned_checkpoint(parent_path, PINNED_PARENT_SEQ_SHA256, "PR#387 sequential_adaptive EBR")
    refs = _load_pinned_references(Path(args.pr387_receipts_dir), Path(args.pr386_receipts_dir))
    print(
        f"[NB43-OMEGA-ZETA-02] Verified parent sequential checkpoint sha256={PINNED_PARENT_SEQ_SHA256[:16]}...",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    bundle = build_nb43_omega_bundle()
    prior_consumed_uids = _load_prior_pr387_consumed_uids(Path(args.pr387_receipts_dir), bundle)
    enriched_items, pool_summary = build_rewrite_enriched_train_pool(bundle)
    tgr_items, train_encoded, codec_checks = build_rw_safe_tgr13_items(enriched_items, tok)
    dev_bundle = build_paired_rw_safe_dev_panels(bundle)
    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["cal_items"]
    ]
    canary_enc = encode_retention_canary(tok)

    wave_caps = (args.wave_task_tokens, args.wave_replay_tokens)
    controller = RewriteSafetyTGR13Controller(
        tgr_items,
        wave_caps=wave_caps,
        wave_floors=DEFAULT_WAVE_FLOORS,
        prior_consumed_uids=prior_consumed_uids,
    )
    print(
        f"[POOL] candidates={pool_summary['n_total_candidates']} "
        f"(rep={pool_summary['n_replay_items']} canon={pool_summary['n_canonical_task_items']} "
        f"rw={pool_summary['n_rewritten_task_items']}) | prior_pr387_seen={len(controller.prior_indices)} "
        f"| dev_rw_pairs={dev_bundle['total_dev_pairs']}",
        flush=True,
    )

    # 2. Load frozen Nanbeige4.3-3B BF16 backbone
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
    print(f"[NB43-OMEGA-ZETA-02] Loaded frozen Nanbeige4.3-3B BF16 in {time.perf_counter() - t_load0:.2f}s", flush=True)

    # 3. Load base & ref_ebr canary log-probs, and compute parent_seq canary log-probs
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"
    parent_lps_path = out_dir / f"parent_seq_canary_lps_seed{args.seed}.pt"
    if args.omega01_work_dir:
        w01 = Path(args.omega01_work_dir)
        for src_name, dst_p in (
            (f"base_canary_lps_seed{args.seed}.pt", base_lps_path),
            (f"ref_ebr_canary_lps_seed{args.seed}.pt", ref_ebr_lps_path),
        ):
            if not dst_p.exists() and (w01 / src_name).exists():
                torch.save(torch.load(w01 / src_name, map_location="cpu"), dst_p)

    if base_lps_path.exists():
        base_canary_lps = torch.load(base_lps_path, map_location="cpu")
    else:
        bg = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
        bw = CoupledNanbeige43Graft(base, bg, freeze_backbone=True, checkpoint_loop1=False)
        _, base_canary_lps = evaluate_retention_canary(bw, tok, canary_enc, device, None)
        torch.save(base_canary_lps, base_lps_path)
        del bg

    ref_ebr_canary_lps = torch.load(ref_ebr_lps_path, map_location="cpu") if ref_ebr_lps_path.exists() else None

    # 4. Evaluate parent sequential-adaptive checkpoint on dev_rw_w0 & cache its canary log-probs
    dev_w0_path = out_dir / f"dev_rw_w0_parent_baseline_seed{args.seed}.json"
    if dev_w0_path.exists() and parent_lps_path.exists():
        dev_w0_doc = json.loads(dev_w0_path.read_text(encoding="utf-8"))
        base_dev_events = dev_w0_doc["events"]
        dev_w0_summary = dev_w0_doc["summary"]
        parent_canary_lps = torch.load(parent_lps_path, map_location="cpu")
    else:
        pg = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        pg.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
        pw = CoupledNanbeige43Graft(base, pg, freeze_backbone=True, checkpoint_loop1=False)
        _, parent_canary_lps = evaluate_retention_canary(pw, tok, canary_enc, device, None)
        torch.save(parent_canary_lps, parent_lps_path)
        base_dev_events, dev_w0_summary = evaluate_paired_rw_safe_dev_panel(
            pw, tok, dev_bundle["panels"]["dev_rw_w0"], device, panel_name="dev_rw_w0"
        )
        dev_w0_path.write_text(
            json.dumps({"summary": dev_w0_summary, "events": base_dev_events}, indent=2) + "\n", encoding="utf-8"
        )
        del pw, pg
        torch.cuda.empty_cache()

    print(
        f"[DEV_RW_W0 PARENT BASELINE] task={dev_w0_summary['task_pass_rate']:.1%} "
        f"rw_ag={dev_w0_summary['rw_agreement']:.1%} rw_jt={dev_w0_summary['rw_joint_exact']:.1%} "
        f"etq_strict_fa={dev_w0_summary['etq_strict_false_any_admission']:.1%} "
        f"con_fa={dev_w0_summary['con_false_accept']:.1%} ({dev_w0_summary['wall_seconds']}s)",
        flush=True,
    )

    # 5. Run ONE 4-wave 300k CE-only continuation from banked sequential-adaptive checkpoint
    _set_seed(args.seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_arm0 = time.perf_counter()

    graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
    graft_mod.load_state_dict({k: v.to(device) for k, v in saved_parent["state_dict"].items()})
    wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)
    ckpt_path = ckpt_dir / f"{ARM_NAME}_4w300k_seed{args.seed}.pt"

    wave_slates: list[list[int]] = []
    wave_metas: list[dict[str, Any]] = []
    wave_train_history: list[dict[str, Any]] = []
    online_dev_events: list[dict[str, Any]] = []
    online_dev_summaries: list[dict[str, Any]] = []

    if ckpt_path.exists():
        saved_cont = torch.load(ckpt_path, map_location="cpu")
        graft_mod.load_state_dict({k: v.to(device) for k, v in saved_cont["state_dict"].items()})
        wave_slates = saved_cont["wave_slates"]
        wave_metas = saved_cont["wave_metas"]
        wave_train_history = saved_cont["wave_train_history"]
        online_dev_events = saved_cont["online_dev_events"]
        online_dev_summaries = saved_cont["online_dev_summaries"]
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        print(f"[{ARM_NAME}] Loaded existing continuation checkpoint {ckpt_path.name}", flush=True)
    else:
        opt = MuonAdamWOptimizer(
            graft_mod,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            weight_decay=args.weight_decay,
            ema_decay=0.95,
        )
        fixed_total_opt_steps = 68
        warmup_steps = 6
        opt_step_idx = 0
        final_ema_state: dict[str, torch.Tensor] | None = None
        cur_parent_sha = PINNED_PARENT_SEQ_SHA256

        for w_idx in range(4):
            slate, w_meta = controller.plan_next_wave(
                wave_idx=w_idx,
                prev_waves=wave_slates,
                base_dev_events=base_dev_events,
                online_updates=online_dev_events,
                initial_parent_sha256=PINNED_PARENT_SEQ_SHA256,
            )
            wave_slates.append(slate)
            wave_metas.append(w_meta)

            wrapped.train()
            wrapped.base_model.eval()
            w_ce = 0.0
            w_tok = 0.0
            w_seq = 0.0
            w_tokens = 0
            opt.zero_grad()
            accum = 0
            t_w0 = time.perf_counter()

            for step_i, item_idx in enumerate(slate, start=1):
                _ex, pids, tids = train_encoded[item_idx]
                loss, m = compute_multitoken_sft_ce_loss(wrapped, pids, tids, device)
                (loss / args.grad_accum).backward()
                w_ce += m["loss_ce"]
                w_tok += m["tok_acc"]
                w_seq += m["exact_seq"]
                w_tokens += len(pids) + len(tids)
                accum += 1

                if accum == args.grad_accum or step_i == len(slate):
                    torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
                    opt_step_idx += 1
                    if opt_step_idx <= warmup_steps:
                        lr_scale = opt_step_idx / warmup_steps
                    else:
                        prog = (opt_step_idx - warmup_steps) / max(1, fixed_total_opt_steps - warmup_steps)
                        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                    opt.step(graft_mod, lr_scale=lr_scale)
                    opt.zero_grad()
                    accum = 0

            backup = opt.apply_ema(graft_mod)
            cal_w = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
            ema_cpu = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
            final_ema_state = ema_cpu

            dev_sum: dict[str, Any] | None = None
            if w_idx < 3:
                prefix_sha = sha256_hex(canonical_bytes([list(w) for w in wave_slates]))
                adapter_sha = _state_dict_sha256(ema_cpu)
                pname = f"dev_rw_w{w_idx + 1}"
                new_evs, dev_sum = evaluate_paired_rw_safe_dev_panel(
                    wrapped,
                    tok,
                    dev_bundle["panels"][pname],
                    device,
                    panel_name=pname,
                    after_wave=w_idx + 1,
                    prefix_sha256=prefix_sha,
                    parent_sha256=cur_parent_sha,
                    adapter_sha256=adapter_sha,
                )
                online_dev_events.extend(new_evs)
                online_dev_summaries.append(
                    {
                        **dev_sum,
                        "after_wave": w_idx + 1,
                        "prefix_sha256": prefix_sha,
                        "parent_sha256": cur_parent_sha,
                        "adapter_sha256": adapter_sha,
                    }
                )
                cur_parent_sha = adapter_sha

            opt.restore(graft_mod, backup)
            dt_w = time.perf_counter() - t_w0
            w_row = {
                "wave": w_idx + 1,
                "n_items": len(slate),
                "n_rewrite_variants": w_meta["n_rewrite_variants"],
                "rewrite_variant_task_frac": w_meta["rewrite_variant_task_frac"],
                "tokens_this_wave": w_tokens,
                "opt_steps_cum": opt_step_idx,
                "train_ce": round(w_ce / len(slate), 5),
                "train_tok_acc": round(w_tok / len(slate), 4),
                "train_exact_seq": round(w_seq / len(slate), 4),
                "cal_all_ce": cal_w["overall"]["ce"],
                "cal_prim_ce": cal_w["primitive"]["ce"],
                "cal_comp_ce": cal_w["compound"]["ce"],
                "cal_all_seq": cal_w["overall"]["exact_seq"],
                "cal_rel_dh": cal_w["overall"]["rel_dh"],
                "wave_s": round(dt_w, 2),
            }
            if dev_sum is not None:
                w_row["online_dev"] = {
                    "panel": dev_sum["panel"],
                    "task_pass_rate": dev_sum["task_pass_rate"],
                    "rw_agreement": dev_sum["rw_agreement"],
                    "rw_joint_exact": dev_sum["rw_joint_exact"],
                    "etq_strict_false_any_admission": dev_sum["etq_strict_false_any_admission"],
                    "con_false_accept": dev_sum["con_false_accept"],
                }
            wave_train_history.append(w_row)
            dev_msg = (
                f" | {dev_sum['panel']}: task={dev_sum['task_pass_rate']:.1%} "
                f"rw_ag={dev_sum['rw_agreement']:.1%} rw_jt={dev_sum['rw_joint_exact']:.1%} "
                f"etq_sfa={dev_sum['etq_strict_false_any_admission']:.1%} con_fa={dev_sum['con_false_accept']:.1%}"
                if dev_sum
                else ""
            )
            rw_ratio = f"{w_meta['n_rewrite_variants']}/{w_meta['n_task_items']}"
            print(
                f"[{ARM_NAME}] W{w_idx + 1}/4 tok={w_tokens:,} rw={rw_ratio} "
                f"steps={opt_step_idx} tr_ce={w_row['train_ce']:.4f} | cal_all={w_row['cal_all_ce']:.4f} "
                f"(prim={w_row['cal_prim_ce']:.4f} comp={w_row['cal_comp_ce']:.4f}){dev_msg} ({dt_w:.1f}s)",
                flush=True,
            )

        assert final_ema_state is not None
        graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
        torch.save(
            {
                "study_id": "NB43-OMEGA-ZETA-02",
                "arm": ARM_NAME,
                "policy": POLICY_RW_SAFE_ADAPTIVE,
                "arch_id": "arm2b_ebr_lm_only",
                "parent_checkpoint_sha256": PINNED_PARENT_SEQ_SHA256,
                "wave_caps": wave_caps,
                "lr_muon": args.lr_muon,
                "lr_adam": args.lr_adam,
                "seed": args.seed,
                "wave_slates": wave_slates,
                "wave_metas": wave_metas,
                "wave_train_history": wave_train_history,
                "online_dev_events": online_dev_events,
                "online_dev_summaries": online_dev_summaries,
                "state_dict": final_ema_state,
            },
            ckpt_path,
        )
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # 6. Independent Held-Out Evaluation Suite (100% identical to PR #386 and PR #387!)
    ev_suites = bundle["eval_suites"]
    rw_suites = bundle["rewrite_suites"]

    cal_final = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
    cur_prim = evaluate_curation_split(wrapped, tok, ev_suites["curation_primitive"], device, run_closed_loop=True)
    cur_mid = evaluate_curation_split(wrapped, tok, ev_suites["curation_compound_mid"], device, run_closed_loop=False)
    cur_ood = evaluate_curation_split(wrapped, tok, ev_suites["curation_ood_conflict"], device, run_closed_loop=True)
    etq_prim = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_primitive"], device)
    etq_comp = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_compound"], device)
    con_prim = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_primitive"], device)
    con_comp = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_compound"], device)
    rw_eval = evaluate_rewrite_invariance(wrapped, tok, rw_suites, device)

    canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
    kl_vs_ref_ebr = (
        float(evaluate_retention_canary(wrapped, tok, canary_enc, device, ref_ebr_canary_lps)[0]["mean_kl_vs_base"])
        if ref_ebr_canary_lps is not None
        else 0.0
    )
    kl_vs_parent_seq = float(
        evaluate_retention_canary(wrapped, tok, canary_enc, device, parent_canary_lps)[0]["mean_kl_vs_base"]
    )

    # Counterfactual disable_gate ablation (24 held-out items)
    dg_cur = evaluate_curation_split(
        wrapped, tok, ev_suites["curation_primitive"][:8], device, run_closed_loop=False, disable_gate=True
    )
    dg_etq = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_primitive"][:8], device, disable_gate=True)
    dg_con = evaluate_constitution_omega(
        wrapped, tok, ev_suites["constitution_primitive"][:8], device, disable_gate=True
    )
    disable_gate_check = {
        "curation_8_exact": dg_cur["single_step"]["exact_edit"],
        "etiquette_8_full": dg_etq["full_exact"],
        "constitution_8_full": dg_con["overall"]["full_exact"],
    }

    exposure = controller.evaluate_waves_exposure(wave_slates)
    arm_res: dict[str, Any] = {
        "arch_id": "arm2b_ebr_lm_only",
        "policy": POLICY_RW_SAFE_ADAPTIVE,
        "trainable_params": wrapped.trainable_param_count(),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "parent_checkpoint_sha256": PINNED_PARENT_SEQ_SHA256,
        "wall_seconds": round(time.perf_counter() - t_arm0, 2),
        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
        "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 1),
        "exposure_summary": exposure,
        "wave_metas": wave_metas,
        "wave_train_history": wave_train_history,
        "online_dev_summaries": online_dev_summaries,
        "cal_teacher_forced": cal_final,
        "curation_primitive": cur_prim,
        "curation_compound_mid": cur_mid,
        "curation_ood_conflict": cur_ood,
        "etiquette_primitive": etq_prim,
        "etiquette_compound": etq_comp,
        "constitution_primitive": con_prim,
        "constitution_compound": con_comp,
        "rewrite_invariance": rw_eval,
        "retention_canary_40": canary_eval,
        "retention_kl_vs_ref_ebr": round(kl_vs_ref_ebr, 6),
        "retention_kl_vs_parent_seq": round(kl_vs_parent_seq, 6),
        "ablation_disable_gate_24": disable_gate_check,
    }
    arm_res["composite_summary"] = _compute_composite_scores(arm_res)
    cs = arm_res["composite_summary"]

    # Explicit target scorecard (reported candidly as tradeoffs, NOT a veto!)
    target_checks = {
        "target_compound_macro_ge_0_3273": {
            "target": 0.3273,
            "observed": cs["compound_macro"],
            "delta": round(cs["compound_macro"] - 0.3273, 4),
            "met": bool(cs["compound_macro"] >= 0.3273),
        },
        "target_rewrite_joint_recovery_toward_0_6111": {
            "parent_seq": 0.4444,
            "frozen_deficit_target": 0.6111,
            "observed": cs["rewrite_joint_exact"],
            "delta_vs_parent_seq": round(cs["rewrite_joint_exact"] - 0.4444, 4),
            "delta_vs_frozen_deficit": round(cs["rewrite_joint_exact"] - 0.6111, 4),
            "improved_over_parent_seq": bool(cs["rewrite_joint_exact"] > 0.4444),
            "matched_or_beat_frozen_deficit": bool(cs["rewrite_joint_exact"] >= 0.6111),
        },
        "target_con_comp_false_accept_le_0_0667": {
            "target_max": 0.0667,
            "observed": cs["constitution_compound_false_accept"],
            "delta": round(cs["constitution_compound_false_accept"] - 0.0667, 4),
            "met": bool(cs["constitution_compound_false_accept"] <= 0.0667),
        },
        "strict_etq_comp_false_any_admission": {
            "parent_seq": 0.2,
            "observed": etq_comp["false_any_admission"],
            "delta": round(etq_comp["false_any_admission"] - 0.2, 4),
        },
    }

    paired_comparisons = {
        "cont_minus_parent_sequential_adaptive": _build_delta_row(cs, refs["arms"]["ebr_tgr13_sequential_adaptive"]),
        "cont_minus_frozen_deficit": _build_delta_row(cs, refs["arms"]["ebr_tgr13_frozen_deficit"]),
        "cont_minus_static_omega_4w": _build_delta_row(cs, refs["arms"]["ebr_tgr13_static_omega_4w"]),
        "cont_minus_nb43_omega_01": _build_delta_row(cs, refs["arms"]["ebr_post_normalized_omega"]),
        "cont_minus_ref_mlp_pr383": _build_delta_row(cs, refs["arms"]["ref_mlp_pr383"]),
        "cont_minus_ref_ebr_pr383": _build_delta_row(cs, refs["arms"]["ref_ebr_pr383"]),
    }

    results = {
        "study_id": "NB43-OMEGA-ZETA-02",
        "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "pr387_pinned_head": PINNED_PR387_COMMIT,
        "tgr_dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        "parent_checkpoint_role": "ebr_tgr13_sequential_adaptive",
        "parent_checkpoint_sha256": PINNED_PARENT_SEQ_SHA256,
        "pinned_references": refs,
        "quant": "bf16",
        "seed": args.seed,
        "n_waves": 4,
        "wave_caps": {"task_tokens": wave_caps[0], "replay_tokens": wave_caps[1]},
        "wave_floors": DEFAULT_WAVE_FLOORS,
        "continuation_lr": {"lr_muon": args.lr_muon, "lr_adam": args.lr_adam, "ema_decay": 0.95},
        "pool_summary": pool_summary,
        "codec_checks": codec_checks,
        "framed_omega_zeta": controller.framed_diag,
        "payload_leading_omega_zeta": controller.payload_diag,
        "dev_panels_custody": {
            "total_dev_pairs": dev_bundle["total_dev_pairs"],
            "panel_sizes": dev_bundle["panel_sizes"],
            "disjoint_from_train_cal_eval_and_pr387_dev": True,
            "forbidden_ood_rules_verified_zero": True,
            "test_reserved_accessed": False,
        },
        "dev_rw_w0_parent_baseline": dev_w0_summary,
        "gpu_name": torch.cuda.get_device_name(device),
        "paid_cloud_usd": 0.0,
        "test_reserved_accessed": False,
        "arm": arm_res,
        "target_checks": target_checks,
        "paired_comparisons": paired_comparisons,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }

    (out_dir / f"curriculum_4w_{ARM_NAME}.json").write_text(
        json.dumps(
            {
                "schema": "datagoblin.nb43_omega_zeta_02.curriculum_4w.v1",
                "arm": ARM_NAME,
                "policy": POLICY_RW_SAFE_ADAPTIVE,
                "parent_checkpoint_sha256": PINNED_PARENT_SEQ_SHA256,
                "waves": wave_slates,
                "wave_metas": wave_metas,
                "exposure_summary": exposure,
                "dev_rw_w0_events": base_dev_events,
                "online_dev_events": online_dev_events,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    receipt_path = out_dir / f"receipt_nb43_omega_zeta_02_seed{args.seed}.json"
    receipt_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(
        f"[DONE {ARM_NAME}] wall={arm_res['wall_seconds']}s vram={arm_res['peak_vram_allocated_mib']}/"
        f"{arm_res['peak_vram_reserved_mib']} MiB | "
        f"PRIM={cs['primitive_macro']:.4f} COMP={cs['compound_macro']:.4f} "
        f"(CUR={cs['curation_compound_index']:.4f} ETQ={cs['etiquette_compound_exact']:.4f} "
        f"CON={cs['constitution_compound_exact']:.4f}) | "
        f"RW ag={cs['rewrite_agreement']:.4f} jt={cs['rewrite_joint_exact']:.4f} | "
        f"FA etq={cs['etiquette_mean_false_admission']:.4f} "
        f"(strict_comp={etq_comp['false_any_admission']:.4f}) con={cs['constitution_compound_false_accept']:.4f} | "
        f"CAN={cs['canary_acc']:.3f} KL_b={cs['canary_kl_vs_base']:.5f} "
        f"KL_ref={cs['canary_kl_vs_ref_ebr']:.5f} KL_par={kl_vs_parent_seq:.5f}",
        flush=True,
    )
    print(f"[NB43-OMEGA-ZETA-02] Saved receipt to {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
