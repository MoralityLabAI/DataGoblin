"""NB43-OMEGA-ZETA-01: Bounded Local RTX 5080 Pilot of TGR-OMEGA-13 / DG-OMEGA-13 Scheduling ($0.00).

Applies `patrickdugan/TranscendgramReals@ef62882bc4e02f4e8a62c66378e744f2083ef0c2` (`TGR-OMEGA-01..13`
and `DG-OMEGA-13`) directly to the pinned `NB43-OMEGA-01` Nanbeige4.3-3B inter-pass Riemannian EBR
investigation (`MoralityLabAI/DataGoblin` PR #386 @ `04b8de14dc5a3f8a861dcc84cfe8ca61941aa452`,
warm-starting from pinned PR #383 `arm2b_ebr_lm_only_seed42.pt`, CE-only, zero architectural surgery).

Compares 3 matched 4-wave arms (`4 waves x 75,000 tokens = 300,000` token-exposures, `40%` replay =
`30,000` replay + `45,000` task per wave, matched to `NB43-OMEGA-01`'s `~295.5k` token-exposures and
`~64` optimizer steps) against all 5 already-banked `NB43-OMEGA-01` reference arms:
  1. `ebr_tgr13_static_omega_4w`:
       4-wave fresh-draw rotation + exact TGR-13 skill floors + knapsack closure ordered by static
       `NB43-OMEGA-01` normalized-Omega priority (NO deficits, NO zeta rank).
  2. `ebr_tgr13_frozen_deficit`:
       Exact `TGR-OMEGA-13` `FROZEN` / `DG-OMEGA-13` deficit-aware Omega-zeta ordering scored ONCE
       from frozen `ref_ebr_pr383` verified `dev_w0` outcomes (`30` fresh roots) + `robust_rank(Omega^zeta)`,
       zero mid-run feedback.
  3. `ebr_tgr13_sequential_adaptive`:
       Exact `TGR-OMEGA-13` `PLAN="sequential"` online adaptive Omega-zeta scheduling updating Laplace
       deficits after Waves 1, 2, 3 from fresh root-disjoint verified dev panels (`dev_w1..w3`, `90` fresh
       roots) with cryptographic lineage-chained receipts (`after_wave`, `prefix_sha256`, `parent_sha256`,
       `adapter_sha256`).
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
    PINNED_PR383_EBR_SHA256,
    _compute_composite_scores,
    _set_seed,
    _verify_pinned_checkpoint,
    eval_cal_prim_vs_comp,
    evaluate_constitution_omega,
    evaluate_etiquette_omega,
    evaluate_rewrite_invariance,
)
from Gimme.nb43_omega_zeta_01.dev_panels import (  # noqa: E402
    assign_tgr13_skill,
    build_online_dev_panels,
    build_tgr13_items_from_omega_pool,
)
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (  # noqa: E402
    DEFAULT_WAVE_CAPS,
    DEFAULT_WAVE_FLOORS,
    DG_OMEGA_13_HEAD_COMMIT,
    POLICY_FROZEN_DEFICIT,
    POLICY_SEQUENTIAL_ADAPTIVE,
    POLICY_STATIC_OMEGA_4W,
    TGR_OMEGA_12_BANK_COMMIT,
    TGR_OMEGA_13_CONTROLLER_COMMIT,
    TGR_OMEGA_13_DOCS_COMMIT,
    TGR13Controller,
    aggregate_dev_measurements,
    canonical_bytes,
    sha256_hex,
    short_key,
    verify_tgr13_theory_fixtures,
)

NB43_OMEGA_01_PR386_COMMIT = "04b8de14dc5a3f8a861dcc84cfe8ca61941aa452"

ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("ebr_tgr13_static_omega_4w", POLICY_STATIC_OMEGA_4W),
    ("ebr_tgr13_frozen_deficit", POLICY_FROZEN_DEFICIT),
    ("ebr_tgr13_sequential_adaptive", POLICY_SEQUENTIAL_ADAPTIVE),
)


def _state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate_verified_dev_panel(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    panel_items: list[DGTaskExample],
    device: torch.device,
    *,
    panel_name: str,
    after_wave: int | None = None,
    prefix_sha256: str | None = None,
    parent_sha256: str | None = None,
    adapter_sha256: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run live greedy evaluation on a fresh root-disjoint dev panel & emit verified TGR-OMEGA-13 events."""
    wrapped.eval()
    t0 = time.perf_counter()
    events: list[dict[str, Any]] = []
    by_skill: dict[str, list[int]] = {}
    by_def: dict[str, list[int]] = {}

    for ex in panel_items:
        pids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
        max_toks = 28 if ex.task_family == "curation" else (56 if ex.task_family == "etiquette" else 64)
        pred_txt, _, _ = greedy_generate_json(wrapped, tokenizer, pids, device, max_new_tokens=max_toks)
        if ex.task_family == "curation":
            sc = score_curation_prediction(ex, pred_txt)
            passed = bool(sc["valid_progress"] == 1)
        elif ex.task_family == "etiquette":
            sc = score_etiquette_prediction(ex, pred_txt)
            passed = bool(sc["full_exact"] == 1)
        else:
            sc = score_constitution_prediction(ex, pred_txt)
            passed = bool(sc["full_exact"] == 1)

        skill, dkey = assign_tgr13_skill(ex)
        by_skill.setdefault(skill, []).append(int(passed))
        by_def.setdefault(dkey, []).append(int(passed))

        ev: dict[str, Any] = {
            "panel": panel_name,
            "example_id": ex.example_id,
            "root_key": short_key(ex.root_id),
            "skill": skill,
            "deficit_key": dkey,
            "passed": passed,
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
        "n_items": len(events),
        "overall_pass_rate": round(float(np.mean([int(e["passed"]) for e in events])), 4),
        "by_skill_pass_rate": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_skill.items())},
        "by_deficit_key_pass_rate": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_def.items())},
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return events, summary


def _load_native_omega_item_ids(omega01_receipts_dir: Path, all_train_items: list[DGTaskExample]) -> set[str]:
    manifest_p = omega01_receipts_dir / "slate_100000_normalized_omega_rco.manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing pinned NB43-OMEGA-01 slate manifest: {manifest_p}")
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    return {all_train_items[i].example_id for i in m["selected_indices"]}


def _load_omega01_reference_summary(omega01_receipts_dir: Path) -> dict[str, Any]:
    rec_p = omega01_receipts_dir / "receipt_nb43_omega_01_seed42.json"
    if not rec_p.exists():
        raise FileNotFoundError(f"Missing pinned NB43-OMEGA-01 receipt: {rec_p}")
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    return {
        "receipt_sha256": sha256_hex(rec_p.read_bytes()),
        "arms": {k: v["composite_summary"] for k, v in rec["arms"].items()},
    }


def _build_delta_row(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    keys = (
        "primitive_macro",
        "compound_macro",
        "curation_compound_index",
        "etiquette_compound_exact",
        "constitution_compound_exact",
        "etiquette_mean_false_admission",
        "constitution_compound_false_accept",
        "rewrite_agreement",
        "rewrite_joint_exact",
        "canary_acc",
        "canary_kl_vs_base",
        "canary_kl_vs_ref_ebr",
    )
    return {f"delta_{k}": round(float(a.get(k, 0.0) - b.get(k, 0.0)), 6) for k in keys}


def main() -> None:
    p = argparse.ArgumentParser(description="NB43-OMEGA-ZETA-01: Local RTX 5080 TGR-OMEGA-13 / DG-OMEGA-13 Pilot")
    p.add_argument("--model-dir", required=True, help="Local Nanbeige/Nanbeige4.3-3B@1839e48b directory")
    p.add_argument("--pr383-ckpt-dir", required=True, help="Directory holding pinned PR #383 .pt checkpoints")
    p.add_argument(
        "--omega01-receipts-dir",
        default=str(REPO_ROOT / "Gimme" / "nb43_omega_01" / "receipts"),
        help="Directory holding pinned NB43-OMEGA-01 receipts & slate manifests",
    )
    p.add_argument(
        "--omega01-work-dir",
        default="",
        help="Optional NB43-OMEGA-01 work dir containing precomputed base/ref_ebr canary log-probs",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--arms", nargs="+", default=[name for name, _ in ARM_SPECS])
    p.add_argument("--wave-task-tokens", type=int, default=DEFAULT_WAVE_CAPS[0])
    p.add_argument("--wave-replay-tokens", type=int, default=DEFAULT_WAVE_CAPS[1])
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=1.5e-3)
    p.add_argument("--lr-adam", type=float, default=7.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-gpu-minutes", type=float, default=140.0, help="Hard wall-clock guard for limited GPU lease")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pr383_dir = Path(args.pr383_ckpt_dir)
    omega01_rec_dir = Path(args.omega01_receipts_dir)

    # 1. Fail-closed verification of pinned PR #383 EBR checkpoint & NB43-OMEGA-01 reference receipt
    ebr_path = pr383_dir / "arm2b_ebr_lm_only_seed42.pt"
    saved_ebr = _verify_pinned_checkpoint(ebr_path, PINNED_PR383_EBR_SHA256, "PR#383 EBR")
    omega01_ref = _load_omega01_reference_summary(omega01_rec_dir)
    theory_check = verify_tgr13_theory_fixtures()
    print(
        f"[NB43-OMEGA-ZETA-01] Verified PR #383 EBR sha256={PINNED_PR383_EBR_SHA256[:16]}... "
        f"| TGR-OMEGA-13 theorem fixtures PASSED",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    bundle = build_nb43_omega_bundle()
    native_omega_ids = _load_native_omega_item_ids(omega01_rec_dir, bundle["all_train_items"])
    tgr_items, train_encoded, codec_checks = build_tgr13_items_from_omega_pool(
        bundle["all_train_items"], tok, native_omega_item_ids=native_omega_ids
    )
    dev_bundle = build_online_dev_panels(bundle)
    cal_encoded = [
        (ex, *encode_chat_prompt_and_target(tok, ex.system_prompt, ex.user_prompt, ex.target_json))
        for ex in bundle["cal_items"]
    ]
    canary_enc = encode_retention_canary(tok)

    wave_caps = (args.wave_task_tokens, args.wave_replay_tokens)
    controller = TGR13Controller(
        tgr_items,
        wave_caps=wave_caps,
        wave_floors=DEFAULT_WAVE_FLOORS,
        use_payload_leading_rank=True,
    )

    fd_d = controller.framed_diag
    pd_d = controller.payload_diag
    print(
        f"[OMEGA-ZETA DIAGNOSTICS]\n"
        f"  Framed (2b+32b+zlib9):  TV=[{fd_d['tv_lo']:.3e}, {fd_d['tv_hi']:.3e}] "
        f"top_share={fd_d['largest_class_omega_share']:.4f} "
        f"rank_flips={fd_d['pairwise_rank_flips']}/{fd_d['total_class_pairs']}\n"
        f"  Payload-leading (HDLC): TV=[{pd_d['tv_lo']:.3e}, {pd_d['tv_hi']:.3e}] "
        f"top_share={pd_d['largest_class_omega_share']:.4f} "
        f"rank_flips={pd_d['pairwise_rank_flips']}/{pd_d['total_class_pairs']} "
        f"(sup={pd_d['tv_universal_supremum']:.6f})",
        flush=True,
    )

    diag_doc = {
        "schema": "datagoblin.nb43_omega_zeta_01.omega_zeta_diagnostics.v1",
        "tgr_upstream": {
            "omega12_bank": TGR_OMEGA_12_BANK_COMMIT,
            "omega13_controller": TGR_OMEGA_13_CONTROLLER_COMMIT,
            "omega13_docs": TGR_OMEGA_13_DOCS_COMMIT,
            "dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
        },
        "codec_checks": codec_checks,
        "framed_omega_zeta": controller.framed_diag,
        "payload_leading_omega_zeta": controller.payload_diag,
        "tgr13_theory_fixtures": theory_check,
        "dev_panels_custody": {
            "total_dev_items": dev_bundle["total_dev_items"],
            "panel_sizes": dev_bundle["panel_sizes"],
            "pairwise_overlaps_verified_zero": dev_bundle["pairwise_overlaps_verified_zero"],
            "forbidden_ood_rules_verified_zero": dev_bundle["forbidden_ood_rules_verified_zero"],
            "test_reserved_accessed": dev_bundle["test_reserved_accessed"],
        },
    }
    (out_dir / "omega_zeta_diagnostics.json").write_text(json.dumps(diag_doc, indent=2) + "\n", encoding="utf-8")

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
    print(f"[NB43-OMEGA-ZETA-01] Loaded frozen Nanbeige4.3-3B BF16 in {time.perf_counter() - t_load0:.2f}s", flush=True)

    # 3. Load or compute reference canary log-probs (reuse NB43-OMEGA-01 saved tensors if present)
    base_lps_path = out_dir / f"base_canary_lps_seed{args.seed}.pt"
    ref_ebr_lps_path = out_dir / f"ref_ebr_canary_lps_seed{args.seed}.pt"
    if args.omega01_work_dir:
        w01 = Path(args.omega01_work_dir)
        if not base_lps_path.exists() and (w01 / f"base_canary_lps_seed{args.seed}.pt").exists():
            base_canary_lps = torch.load(w01 / f"base_canary_lps_seed{args.seed}.pt", map_location="cpu")
            torch.save(base_canary_lps, base_lps_path)
        if not ref_ebr_lps_path.exists() and (w01 / f"ref_ebr_canary_lps_seed{args.seed}.pt").exists():
            ref_ebr_canary_lps = torch.load(w01 / f"ref_ebr_canary_lps_seed{args.seed}.pt", map_location="cpu")
            torch.save(ref_ebr_canary_lps, ref_ebr_lps_path)

    if base_lps_path.exists():
        base_canary_lps = torch.load(base_lps_path, map_location="cpu")
    else:
        base_graft = build_incumbent_graft("arm0_frozen_base", d_model=d_model).to(device)
        _, base_canary_lps = evaluate_retention_canary(
            CoupledNanbeige43Graft(base, base_graft, freeze_backbone=True, checkpoint_loop1=False),
            tok,
            canary_enc,
            device,
            None,
        )
        torch.save(base_canary_lps, base_lps_path)
        del base_graft

    if ref_ebr_lps_path.exists():
        ref_ebr_canary_lps = torch.load(ref_ebr_lps_path, map_location="cpu")
    else:
        ref_graft = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        ref_graft.load_state_dict({k: v.to(device) for k, v in saved_ebr["state_dict"].items()})
        _, ref_ebr_canary_lps = evaluate_retention_canary(
            CoupledNanbeige43Graft(base, ref_graft, freeze_backbone=True, checkpoint_loop1=False),
            tok,
            canary_enc,
            device,
            None,
        )
        torch.save(ref_ebr_canary_lps, ref_ebr_lps_path)
        del ref_graft

    # 4. Evaluate frozen ref_ebr_pr383 ONCE on dev_w0 (initial verified baseline shared by frozen & sequential)
    dev_w0_path = out_dir / f"dev_w0_baseline_seed{args.seed}.json"
    if dev_w0_path.exists():
        dev_w0_data = json.loads(dev_w0_path.read_text(encoding="utf-8"))
        base_dev_events = dev_w0_data["events"]
        dev_w0_summary = dev_w0_data["summary"]
    else:
        ref_graft = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        ref_graft.load_state_dict({k: v.to(device) for k, v in saved_ebr["state_dict"].items()})
        ref_wrapped = CoupledNanbeige43Graft(base, ref_graft, freeze_backbone=True, checkpoint_loop1=False)
        base_dev_events, dev_w0_summary = evaluate_verified_dev_panel(
            ref_wrapped, tok, dev_bundle["panels"]["dev_w0"], device, panel_name="dev_w0"
        )
        dev_w0_path.write_text(
            json.dumps({"summary": dev_w0_summary, "events": base_dev_events}, indent=2) + "\n", encoding="utf-8"
        )
        del ref_wrapped, ref_graft
        torch.cuda.empty_cache()

    print(
        f"[DEV_W0 BASELINE ref_ebr_pr383] pass={dev_w0_summary['overall_pass_rate']:.1%} "
        f"by_skill={dev_w0_summary['by_skill_pass_rate']} ({dev_w0_summary['wall_seconds']}s)",
        flush=True,
    )

    # Pre-plan static_omega_4w & frozen_deficit_omega_zeta (deterministic, offline)
    static_waves, static_metas, static_exp = controller.plan_all_four_waves(
        policy=POLICY_STATIC_OMEGA_4W, base_dev_events=base_dev_events
    )
    frozen_waves, frozen_metas, frozen_exp = controller.plan_all_four_waves(
        policy=POLICY_FROZEN_DEFICIT, base_dev_events=base_dev_events
    )
    print(
        f"[OFFLINE 4-WAVE EXPOSURE]\n"
        f"  static_omega_4w: tok={static_exp['total_tokens']:,} uniq={static_exp['unique_items']} "
        f"mean_task_root={static_exp['mean_task_root_frac']:.4f} "
        f"mean_comp_cls={static_exp['mean_compound_class_frac']:.4f}\n"
        f"  frozen_deficit:  tok={frozen_exp['total_tokens']:,} uniq={frozen_exp['unique_items']} "
        f"mean_task_root={frozen_exp['mean_task_root_frac']:.4f} "
        f"mean_comp_cls={frozen_exp['mean_compound_class_frac']:.4f}",
        flush=True,
    )

    receipt_path = out_dir / f"receipt_nb43_omega_zeta_01_seed{args.seed}.json"
    if receipt_path.exists():
        results = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(f"[NB43-OMEGA-ZETA-01] Resuming receipt with completed arms: {list(results['arms'].keys())}", flush=True)
    else:
        results = {
            "study_id": "NB43-OMEGA-ZETA-01",
            "base_model": "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
            "pr383_pinned_head": "3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22",
            "pr386_pinned_head": NB43_OMEGA_01_PR386_COMMIT,
            "tgr_upstream_pins": {
                "omega12_bank": TGR_OMEGA_12_BANK_COMMIT,
                "omega13_controller": TGR_OMEGA_13_CONTROLLER_COMMIT,
                "omega13_docs": TGR_OMEGA_13_DOCS_COMMIT,
                "dg_omega13_head": DG_OMEGA_13_HEAD_COMMIT,
            },
            "pinned_parent_ebr_sha256": PINNED_PR383_EBR_SHA256,
            "omega01_reference_summary": omega01_ref,
            "quant": "bf16",
            "seed": args.seed,
            "n_waves": 4,
            "wave_caps": {"task_tokens": wave_caps[0], "replay_tokens": wave_caps[1]},
            "wave_floors": DEFAULT_WAVE_FLOORS,
            "grad_accum": args.grad_accum,
            "lr_muon": args.lr_muon,
            "lr_adam": args.lr_adam,
            "gpu_name": torch.cuda.get_device_name(device),
            "paid_cloud_usd": 0.0,
            "test_reserved_accessed": False,
            "omega_zeta_diagnostics": diag_doc,
            "dev_w0_baseline": dev_w0_summary,
            "arms": {},
        }

    ev_suites = bundle["eval_suites"]
    rw_suites = bundle["rewrite_suites"]
    policy_map = dict(ARM_SPECS)

    # Identical fixed cosine LR horizon across all 3 4-wave arms (~64 grad steps across 4 waves)
    fixed_total_opt_steps = 64
    warmup_steps = max(2, int(0.10 * fixed_total_opt_steps))

    for arm in args.arms:
        if arm in results["arms"]:
            print(f"[NB43-OMEGA-ZETA-01] Skipping completed arm: {arm}", flush=True)
            continue
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        if elapsed_min > args.max_gpu_minutes:
            print(
                f"[NB43-OMEGA-ZETA-01] Lease wall-clock guard hit ({elapsed_min:.1f}m > {args.max_gpu_minutes:.1f}m); "
                f"stopping cleanly before {arm}.",
                flush=True,
            )
            break

        policy = policy_map[arm]
        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = build_incumbent_graft("arm2b_ebr_lm_only", d_model=d_model).to(device)
        graft_mod.load_state_dict({k: v.to(device) for k, v in saved_ebr["state_dict"].items()})
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)
        ckpt_path = ckpt_dir / f"{arm}_4w300k_seed{args.seed}.pt"

        wave_slates: list[list[int]] = []
        wave_metas: list[dict[str, Any]] = []
        wave_train_history: list[dict[str, Any]] = []
        online_dev_events: list[dict[str, Any]] = []
        online_dev_summaries: list[dict[str, Any]] = []

        if ckpt_path.exists():
            saved_post = torch.load(ckpt_path, map_location="cpu")
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved_post["state_dict"].items()})
            wave_slates = saved_post["wave_slates"]
            wave_metas = saved_post["wave_metas"]
            wave_train_history = saved_post["wave_train_history"]
            online_dev_events = saved_post.get("online_dev_events", [])
            online_dev_summaries = saved_post.get("online_dev_summaries", [])
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            print(f"[{arm}] Loaded existing checkpoint {ckpt_path.name}", flush=True)
        else:
            opt = MuonAdamWOptimizer(
                graft_mod,
                lr_muon=args.lr_muon,
                lr_adam=args.lr_adam,
                weight_decay=args.weight_decay,
                ema_decay=0.95,
            )
            opt_step_idx = 0
            final_ema_state: dict[str, torch.Tensor] | None = None
            cur_parent_sha = PINNED_PR383_EBR_SHA256

            # Precompute frozen_order once if needed
            base_stats = aggregate_dev_measurements(
                base_dev_events,
                (),
                train_roots=controller.train_roots,
                allowed_skills=controller.allowed_skills,
            )
            frozen_order = (
                controller.score_order(
                    range(len(controller.items)), policy=POLICY_FROZEN_DEFICIT, stats=base_stats, history=[]
                )
                if policy == POLICY_FROZEN_DEFICIT
                else None
            )

            for w_idx in range(4):
                if policy == POLICY_STATIC_OMEGA_4W:
                    slate, w_meta = static_waves[w_idx], static_metas[w_idx]
                elif policy == POLICY_FROZEN_DEFICIT:
                    slate, w_meta = frozen_waves[w_idx], frozen_metas[w_idx]
                else:
                    slate, w_meta = controller.plan_next_wave(
                        wave_idx=w_idx,
                        policy=POLICY_SEQUENTIAL_ADAPTIVE,
                        prev_waves=wave_slates,
                        base_dev_events=base_dev_events,
                        online_updates=online_dev_events,
                        frozen_order=frozen_order,
                        initial_parent_sha256=PINNED_PR383_EBR_SHA256,
                    )
                wave_slates.append(slate)
                wave_metas.append(w_meta)

                # Train 1 pass over this wave in its TGR-OMEGA-13 deterministic interleaved order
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

                # Evaluate EMA snapshot on cal_52 (and on fresh dev_w{w+1} if sequential_adaptive & w_idx < 3)
                backup = opt.apply_ema(graft_mod)
                cal_w = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
                ema_cpu = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                final_ema_state = ema_cpu

                dev_sum: dict[str, Any] | None = None
                if policy == POLICY_SEQUENTIAL_ADAPTIVE and w_idx < 3:
                    prefix_sha = sha256_hex(canonical_bytes([list(w) for w in wave_slates]))
                    adapter_sha = _state_dict_sha256(ema_cpu)
                    pname = f"dev_w{w_idx + 1}"
                    new_evs, dev_sum = evaluate_verified_dev_panel(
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
                    w_row["online_dev_pass_rate"] = dev_sum["overall_pass_rate"]
                    w_row["online_dev_by_skill"] = dev_sum["by_skill_pass_rate"]
                wave_train_history.append(w_row)
                print(
                    f"[{arm}] wave {w_idx + 1}/4 tok={w_tokens:,} steps={opt_step_idx} "
                    f"tr_ce={w_row['train_ce']:.4f} | cal_all={w_row['cal_all_ce']:.4f} "
                    f"(prim={w_row['cal_prim_ce']:.4f} comp={w_row['cal_comp_ce']:.4f})"
                    + (f" | dev_w{w_idx + 1}={dev_sum['overall_pass_rate']:.1%}" if dev_sum else "")
                    + f" ({dt_w:.1f}s)",
                    flush=True,
                )

            assert final_ema_state is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in final_ema_state.items()})
            torch.save(
                {
                    "study_id": "NB43-OMEGA-ZETA-01",
                    "arm": arm,
                    "policy": policy,
                    "arch_id": "arm2b_ebr_lm_only",
                    "parent_checkpoint_sha256": PINNED_PR383_EBR_SHA256,
                    "wave_caps": wave_caps,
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

        # Full held-out evaluation suite (100% identical to NB43-OMEGA-01 for apples-to-apples comparison)
        cal_final = eval_cal_prim_vs_comp(wrapped, cal_encoded, device)
        cur_prim = evaluate_curation_split(wrapped, tok, ev_suites["curation_primitive"], device, run_closed_loop=True)
        cur_mid = evaluate_curation_split(
            wrapped, tok, ev_suites["curation_compound_mid"], device, run_closed_loop=False
        )
        cur_ood = evaluate_curation_split(
            wrapped, tok, ev_suites["curation_ood_conflict"], device, run_closed_loop=True
        )
        etq_prim = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_primitive"], device)
        etq_comp = evaluate_etiquette_omega(wrapped, tok, ev_suites["etiquette_compound"], device)
        con_prim = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_primitive"], device)
        con_comp = evaluate_constitution_omega(wrapped, tok, ev_suites["constitution_compound"], device)
        rw_eval = evaluate_rewrite_invariance(wrapped, tok, rw_suites, device)

        canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
        ref_kl_summary, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, ref_ebr_canary_lps)
        kl_vs_ref_ebr = float(ref_kl_summary["mean_kl_vs_base"])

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
            "policy": policy,
            "trainable_params": wrapped.trainable_param_count(),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": ckpt_sha,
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
            "retention_kl_vs_ref_ebr": kl_vs_ref_ebr,
            "ablation_disable_gate_24": disable_gate_check,
        }
        arm_res["composite_summary"] = _compute_composite_scores(arm_res)
        results["arms"][arm] = arm_res

        # Save per-arm curriculum manifest (exact indices + wave lineage) and flush receipt immediately
        (out_dir / f"curriculum_4w_{arm}.json").write_text(
            json.dumps(
                {
                    "schema": "datagoblin.nb43_omega_zeta_01.curriculum_4w.v1",
                    "arm": arm,
                    "policy": policy,
                    "waves": wave_slates,
                    "wave_metas": wave_metas,
                    "exposure_summary": exposure,
                    "online_dev_events": online_dev_events,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
        receipt_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        cs = arm_res["composite_summary"]
        print(
            f"[DONE {arm}] wall={arm_res['wall_seconds']}s vram={arm_res['peak_vram_allocated_mib']}/"
            f"{arm_res['peak_vram_reserved_mib']} MiB | "
            f"PRIM={cs['primitive_macro']:.4f} COMP={cs['compound_macro']:.4f} "
            f"(CUR={cs['curation_compound_index']:.4f} ETQ={cs['etiquette_compound_exact']:.4f} "
            f"CON={cs['constitution_compound_exact']:.4f}) | "
            f"RW ag={cs['rewrite_agreement']:.4f} jt={cs['rewrite_joint_exact']:.4f} | "
            f"FA etq={cs['etiquette_mean_false_admission']:.4f} "
            f"(strict_comp={etq_comp['false_any_admission']:.4f}) con={cs['constitution_compound_false_accept']:.4f} | "
            f"CAN={cs['canary_acc']:.3f} KL_b={cs['canary_kl_vs_base']:.5f} KL_ref={cs['canary_kl_vs_ref_ebr']:.5f}",
            flush=True,
        )

        del wrapped, graft_mod
        torch.cuda.empty_cache()

    # Paired comparisons against both internal 4-wave controls and pinned NB43-OMEGA-01 PR #386
    comp_comparisons: dict[str, Any] = {}
    ref_omega01 = omega01_ref["arms"]["ebr_post_normalized_omega"]
    ref_ebr_pr383 = omega01_ref["arms"]["ref_ebr_pr383"]
    if "ebr_tgr13_static_omega_4w" in results["arms"]:
        s4 = results["arms"]["ebr_tgr13_static_omega_4w"]["composite_summary"]
        comp_comparisons["static_omega_4w_minus_nb43_omega_01"] = _build_delta_row(s4, ref_omega01)
    if "ebr_tgr13_frozen_deficit" in results["arms"] and "ebr_tgr13_static_omega_4w" in results["arms"]:
        fd = results["arms"]["ebr_tgr13_frozen_deficit"]["composite_summary"]
        s4 = results["arms"]["ebr_tgr13_static_omega_4w"]["composite_summary"]
        comp_comparisons["frozen_deficit_minus_static_omega_4w"] = _build_delta_row(fd, s4)
        comp_comparisons["frozen_deficit_minus_nb43_omega_01"] = _build_delta_row(fd, ref_omega01)
    if "ebr_tgr13_sequential_adaptive" in results["arms"] and "ebr_tgr13_frozen_deficit" in results["arms"]:
        sa = results["arms"]["ebr_tgr13_sequential_adaptive"]["composite_summary"]
        fd = results["arms"]["ebr_tgr13_frozen_deficit"]["composite_summary"]
        comp_comparisons["sequential_adaptive_minus_frozen_deficit"] = _build_delta_row(sa, fd)
        comp_comparisons["sequential_adaptive_minus_nb43_omega_01"] = _build_delta_row(sa, ref_omega01)
        comp_comparisons["sequential_adaptive_minus_ref_ebr_pr383"] = _build_delta_row(sa, ref_ebr_pr383)

    results["paired_comparisons"] = comp_comparisons
    results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
    receipt_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[NB43-OMEGA-ZETA-01] Complete! Saved receipt to {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
