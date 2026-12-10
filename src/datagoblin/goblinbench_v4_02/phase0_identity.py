"""Phase 0: Establish checkpoint identity for archived GB-V4 SFT adapter vs originally selected winner.

- Restores archived V4 SFT from pinned private HF revision `be34a6f7eb060854393200e6c0d59e1ba3b5071e`.
- Verifies archive sizes, SHA-256 digests, LoRA config, base-model compatibility, and 33-token anchor logprobs.
- Reruns archived V4 SFT across the entire frozen GB-V4 evaluation pack (dev, sealed OOD, regression guards).
- Computes exact per-item outcome, tool-decision, token-count, and logprob diffs against the originally
  selected GB-V4 SFT winner while preserving all original GB-V4 receipts intact.
- Diagnoses replay divergence (comparing step-level SFT trajectories and controlled deterministic replay probe).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.corpus import load_panel
from datagoblin.goblinbench_v3.metrics import paired_comparison, summarize_arm
from datagoblin.goblinbench_v3.tinker_runner import (
    DATA_OGRE_PROBE_IDS,
    DATA_OGRE_PROBE_LOGPROBS,
    EFFORT,
    eval_panel,
    get_renderer,
    load_tinker_key,
    probe_logprob_drift,
    sample_one,
)
from datagoblin.goblinbench_v4.controller import eval_controller_panel, summarize_controller_arm
from datagoblin.goblinbench_v4.hf_restore import (
    delete_tinker_temp_checkpoint,
    fetch_and_verify_hf_adapter,
)

from . import (
    HF_ARCHIVE_REPO,
    MODEL,
    V4_SFT_EXPECTED_DRIFT,
    V4_SFT_EXPECTED_FILES,
    V4_SFT_MANIFEST,
    V4_SFT_PREFIX,
    V4_SFT_REVISION,
)


def probe_anchor_token_logprobs(sampler: Any) -> dict[str, Any]:
    """Return full 33-token frozen anchor logprob vector and drift summary vs Incumbent Data Ogre."""
    import tinker

    mi = tinker.ModelInput.from_ints(DATA_OGRE_PROBE_IDS)
    lps = sampler.compute_logprobs(mi).result(timeout=180)
    cand = [float(x) for x in lps[1:]]
    inc = [float(x) for x in DATA_OGRE_PROBE_LOGPROBS[1:]]
    diffs = [a - b for a, b in zip(cand, inc, strict=True)]
    abs_diffs = [abs(d) for d in diffs]
    return {
        "tokens_compared": len(cand),
        "token_ids": [int(t) for t in DATA_OGRE_PROBE_IDS[1:]],
        "candidate_logprobs": [round(x, 6) for x in cand],
        "incumbent_logprobs": [round(x, 6) for x in inc],
        "signed_diffs_vs_incumbent": [round(x, 6) for x in diffs],
        "mean_abs_diff": sum(abs_diffs) / max(1, len(abs_diffs)),
        "max_abs_diff": max(abs_diffs) if abs_diffs else 0.0,
        "mean_signed_diff": sum(diffs) / max(1, len(diffs)),
    }


def upload_v4_sft_to_tinker(
    files: dict[str, Path],
    *,
    lora_rank: int = 8,
    ttl_seconds: int = 21600,
    key_file: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Upload verified archived GB-V4 SFT adapter to Tinker with TTL and verify exact restoration."""
    import tinker

    load_tinker_key(key_file)
    rest = tinker.RestClient()
    cfg = tinker.types.LoraConfig(rank=lora_rank, seed=0, train_unembed=False)
    upload = rest.external_weights_upload_start(MODEL, cfg).result(timeout=300)
    for name, slot in upload.urls.items():
        try:
            slot.upload(str(files[name]))
        except Exception as exc:
            raise RuntimeError(f"Tinker upload failed for {name}: {type(exc).__name__}") from None

    fin = rest.external_weights_upload_finish(upload.upload_id).result(timeout=600)
    ext_path = fin.tinker_path
    rest.set_checkpoint_ttl_from_tinker_path(ext_path, ttl_seconds).result(timeout=180)

    with tinker.ServiceClient() as svc:
        tr = svc.create_training_client_from_state(ext_path, base_model=MODEL).result(timeout=900)
        info_model = tr.get_info().model_data.model_name
        if info_model != MODEL:
            raise ValueError(f"Restored base model mismatch: {info_model} != {MODEL}")
        sampler = tr.save_weights_and_get_sampling_client().result(timeout=300)
        lp_vec = probe_anchor_token_logprobs(sampler)
        rend = get_renderer()
        smoke_prompt = (
            "Compute the coefficient [x^2] of (1 + 2x)(1 + 3x) / (1 - x). "
            "Return exactly one final line: ANSWER: <integer>."
        )
        smoke = sample_one(rend, sampler, smoke_prompt, cap=1024, effort=EFFORT, temperature=0.0, seed=0)[0]
        smoke_ok = smoke["clean"] and smoke["text"].strip().splitlines()[-1].strip() == "ANSWER: 12"

    mean_err = abs(float(lp_vec["mean_abs_diff"]) - V4_SFT_EXPECTED_DRIFT["mean_abs_diff"])
    max_err = abs(float(lp_vec["max_abs_diff"]) - V4_SFT_EXPECTED_DRIFT["max_abs_diff"])
    return ext_path, {
        "tinker_external_path": ext_path,
        "ttl_seconds": ttl_seconds,
        "restored_base_model": info_model,
        "anchor_logprobs_33tok": lp_vec,
        "logprob_match_delta_vs_hf_manifest": {
            "mean_abs_diff_error": mean_err,
            "max_abs_diff_error": max_err,
            "exact_match_within_1e-5": mean_err <= 1e-5 and max_err <= 1e-5,
        },
        "inference_smoke_test": {
            "expected": "ANSWER: 12",
            "actual": smoke["text"].strip(),
            "clean": smoke["clean"],
            "generated_tokens": smoke["generated_tokens"],
            "passed": smoke_ok,
        },
    }


def compare_item_rows(
    orig_rows: list[dict[str, Any]],
    arch_rows: list[dict[str, Any]],
    *,
    is_controller: bool = True,
) -> dict[str, Any]:
    """Compare per-item outcomes, tool decisions, and token counts between original and archived SFT."""
    orig_map = {(r["root"], int(r["order"])): r for r in orig_rows}
    arch_map = {(r["root"], int(r["order"])): r for r in arch_rows}
    common = sorted(set(orig_map) & set(arch_map))
    if not common:
        return {"matched_items": 0}

    acc_agree = 0
    orig_only_ok = 0
    arch_only_ok = 0
    both_ok = 0
    both_fail = 0
    tool_agree = 0
    orig_only_deleg = 0
    arch_only_deleg = 0
    tok_key = "reasoning_tokens" if is_controller else "generated_tokens"
    abs_tok_diffs: list[int] = []
    signed_tok_diffs: list[int] = []
    orig_tot_tok = 0
    arch_tot_tok = 0
    discrepancies: list[dict[str, Any]] = []

    for key in common:
        o = orig_map[key]
        a = arch_map[key]
        oc = bool(o["correct"])
        ac = bool(a["correct"])
        if oc == ac:
            acc_agree += 1
        if oc and ac:
            both_ok += 1
        elif oc and not ac:
            orig_only_ok += 1
        elif ac and not oc:
            arch_only_ok += 1
        else:
            both_fail += 1

        ot = int(o.get(tok_key, o.get("generated_tokens", 0)))
        at = int(a.get(tok_key, a.get("generated_tokens", 0)))
        orig_tot_tok += ot
        arch_tot_tok += at
        abs_tok_diffs.append(abs(at - ot))
        signed_tok_diffs.append(at - ot)

        if is_controller:
            od = bool(o.get("delegated", False))
            ad = bool(a.get("delegated", False))
            if od == ad:
                tool_agree += 1
            elif od and not ad:
                orig_only_deleg += 1
            else:
                arch_only_deleg += 1
            if oc != ac or od != ad:
                discrepancies.append(
                    {
                        "root": key[0],
                        "order": key[1],
                        "family": o.get("family"),
                        "regime": o.get("regime"),
                        "tier": o.get("complexity_tier"),
                        "orig_correct": oc,
                        "arch_correct": ac,
                        "orig_delegated": od,
                        "arch_delegated": ad,
                        "orig_tokens": ot,
                        "arch_tokens": at,
                    }
                )
        elif oc != ac:
            discrepancies.append(
                {
                    "root": key[0],
                    "order": key[1],
                    "family": o.get("family"),
                    "regime": o.get("regime"),
                    "orig_correct": oc,
                    "arch_correct": ac,
                    "orig_tokens": ot,
                    "arch_tokens": at,
                }
            )

    n = len(common)
    out: dict[str, Any] = {
        "matched_items": n,
        "orig_correct": both_ok + orig_only_ok,
        "archived_correct": both_ok + arch_only_ok,
        "both_correct": both_ok,
        "both_wrong": both_fail,
        "orig_only_correct": orig_only_ok,
        "archived_only_correct": arch_only_ok,
        "outcome_agreement_rate": round(acc_agree / n, 4),
        "orig_mean_tokens": round(orig_tot_tok / n, 1),
        "archived_mean_tokens": round(arch_tot_tok / n, 1),
        "mean_signed_token_diff": round(sum(signed_tok_diffs) / n, 1),
        "mean_abs_token_diff": round(sum(abs_tok_diffs) / n, 1),
        "token_ratio_arch_over_orig": round(arch_tot_tok / max(1, orig_tot_tok), 4),
        "discrepancy_count": len(discrepancies),
        "discrepancies": discrepancies,
    }
    if is_controller:
        out["tool_decision_agreement_rate"] = round(tool_agree / n, 4)
        out["orig_only_delegated"] = orig_only_deleg
        out["archived_only_delegated"] = arch_only_deleg
    return out


def diagnose_replay_non_determinism(
    tinker_base_state: str,
    sample_datums: list[Any],
    *,
    key_file: Path | None = None,
) -> dict[str, Any]:
    """Run two byte-identical 3-step LoRA SFT probes on Tinker from the same state & seed.

    Measures whether Tinker's server-side training backend introduces stochastic bf16/reduction
    divergence even under identical starting checkpoint, identical datum order, and identical LR.
    """
    import tinker

    load_tinker_key(key_file)
    batch = sample_datums[:8]
    drifts: list[dict[str, Any]] = []
    step_losses: list[list[float]] = []

    for _trial in range(2):
        losses: list[float] = []
        with tinker.ServiceClient() as svc:
            tr = svc.create_training_client_from_state(tinker_base_state, base_model=MODEL).result(timeout=600)
            for _step in range(3):
                fb = tr.forward_backward(batch, loss_fn="cross_entropy")
                opt = tr.optim_step(tinker.AdamParams(learning_rate=2.5e-5, grad_clip_norm=1.0))
                fb_res = fb.result(timeout=600)
                opt.result(timeout=600)
                m = dict(getattr(fb_res, "metrics", {}) or {})
                losses.append(round(float(m.get("loss:sum", m.get("loss", 0.0))), 6))
            samp = tr.save_weights_and_get_sampling_client().result(timeout=300)
            drifts.append(probe_logprob_drift(samp))
        step_losses.append(losses)

    loss_diffs = [abs(a - b) for a, b in zip(step_losses[0], step_losses[1], strict=True)]
    mean_drift_diff = abs(drifts[0]["mean_abs_diff"] - drifts[1]["mean_abs_diff"])
    max_drift_diff = abs(drifts[0]["max_abs_diff"] - drifts[1]["max_abs_diff"])
    return {
        "batch_size": len(batch),
        "steps": 3,
        "trial_a_losses": step_losses[0],
        "trial_b_losses": step_losses[1],
        "max_step_loss_diff": max(loss_diffs) if loss_diffs else 0.0,
        "trial_a_drift_33tok": drifts[0],
        "trial_b_drift_33tok": drifts[1],
        "mean_drift_delta_between_identical_replays": mean_drift_diff,
        "max_drift_delta_between_identical_replays": max_drift_diff,
        "bit_deterministic_replay": mean_drift_diff <= 1e-6 and max_drift_diff <= 1e-6,
    }


def run_phase0_identity_audit(
    *,
    v4_pack_dir: Path,
    v3_pack_dir: Path,
    v3_fresh_ood_dir: Path,
    orig_v4_receipts_dir: Path,
    orig_v4_dev_cache_dir: Path,
    work_dir: Path,
    out_receipts_dir: Path,
    hf_key_file: Path | None = None,
    key_file: Path | None = None,
    workers: int = 8,
    keep_tinker_state: bool = True,
) -> dict[str, Any]:
    """Execute full Phase 0 checkpoint identity audit and return restored Tinker state + receipt."""
    import tinker

    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_receipts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch & hash-verify archived V4 SFT adapter from private HF revision be34a6f7...
    files, hf_ver = fetch_and_verify_hf_adapter(
        work_dir / "hf_v4_sft_archive",
        hf_key_file=hf_key_file,
        repo_id=HF_ARCHIVE_REPO,
        revision=V4_SFT_REVISION,
        manifest_path_in_repo=V4_SFT_MANIFEST,
        expected_prefix=V4_SFT_PREFIX,
        expected_files=V4_SFT_EXPECTED_FILES,
    )

    # 2. Upload to Tinker & verify base model + 33-tok anchor logprob identity vs HF manifest.
    ext_path, tinker_ver = upload_v4_sft_to_tinker(files, ttl_seconds=21600, key_file=key_file)
    if not tinker_ver["logprob_match_delta_vs_hf_manifest"]["exact_match_within_1e-5"]:
        raise RuntimeError(f"HF-to-Tinker restoration drift mismatch: {tinker_ver}")

    # Persist restored path locally (outside git) for Phases 2-3 reuse.
    (work_dir / "restored_v4_sft_state.json").write_text(
        json.dumps({"tinker_external_path": ext_path, "revision": V4_SFT_REVISION}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 3. Load frozen GB-V4 evaluation panels + regression guards.
    bellman_dev = load_panel(v4_pack_dir, "bellman_dev")
    rloop_dev = load_panel(v4_pack_dir, "rloop_dev")
    bellman_ood = load_panel(v4_pack_dir, "bellman_ood")
    rloop_ood = load_panel(v4_pack_dir, "rloop_ood")
    ret_eval = load_panel(v3_pack_dir, "retention_eval")
    bf02_ood_acq = load_panel(v3_pack_dir, "bf02_ood_acq")
    lb_dev = [(p, g) for p, g in load_panel(v3_pack_dir, "dev") if p["family"] == "loop_budget"]
    lb_ood1 = [(p, g) for p, g in load_panel(v3_pack_dir, "ood") if p["family"] == "loop_budget"]
    lb_ood2 = [(p, g) for p, g in load_panel(v3_fresh_ood_dir, "ood") if p["family"] == "loop_budget"]
    loop_budget_32 = lb_dev + lb_ood1 + lb_ood2

    rend = get_renderer()
    load_tinker_key(key_file)
    with tinker.ServiceClient() as svc:
        tr = svc.create_training_client_from_state(ext_path, base_model=MODEL).result(timeout=600)
        sampler = tr.save_weights_and_get_sampling_client().result(timeout=300)

        arch_bdev = eval_controller_panel(
            rend,
            sampler,
            bellman_dev,
            policy="learned_routing",
            arm_label="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_bdev.jsonl",
        )
        arch_rdev = eval_controller_panel(
            rend,
            sampler,
            rloop_dev,
            policy="learned_routing",
            arm_label="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_rdev.jsonl",
        )
        arch_bood = eval_controller_panel(
            rend,
            sampler,
            bellman_ood,
            policy="learned_routing",
            arm_label="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_bood.jsonl",
        )
        arch_rood = eval_controller_panel(
            rend,
            sampler,
            rloop_ood,
            policy="learned_routing",
            arm_label="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_rood.jsonl",
        )
        arch_lb32 = eval_panel(
            rend,
            sampler,
            loop_budget_32,
            arm_name="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_lb32.jsonl",
        )
        arch_ret24 = eval_panel(
            rend,
            sampler,
            ret_eval,
            arm_name="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_ret24.jsonl",
        )
        arch_bf02_dir = eval_panel(
            rend,
            sampler,
            bf02_ood_acq,
            arm_name="archived_v4_sft",
            workers=workers,
            cache_path=work_dir / "arch_v4_bf02_dir.jsonl",
        )
        arch_bf02_ctrl = eval_controller_panel(
            rend,
            sampler,
            bf02_ood_acq,
            policy="learned_routing",
            arm_label="archived_v4_sft_tool",
            workers=workers,
            cache_path=work_dir / "arch_v4_bf02_ctrl.jsonl",
        )

    # 4. Load ORIGINAL GB-V4 SFT receipts (never mutated!) for per-item comparison.
    orig_ood = json.loads((orig_v4_receipts_dir / "v4_ood_rows.json").read_text(encoding="utf-8"))
    orig_reg = json.loads((orig_v4_receipts_dir / "v4_regression_rows.json").read_text(encoding="utf-8"))
    orig_sum = json.loads((orig_v4_receipts_dir / "v4_campaign_summary.json").read_text(encoding="utf-8"))

    def _load_jsonl_opt(p: Path) -> list[dict[str, Any]]:
        if not p.exists():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    orig_bdev = _load_jsonl_opt(orig_v4_dev_cache_dir / "s1_bdev.jsonl")
    orig_rdev = _load_jsonl_opt(orig_v4_dev_cache_dir / "s1_rdev.jsonl")
    orig_bood = orig_ood["data_ogre_v4_sft"]["bellman_ood"]
    orig_rood = orig_ood["data_ogre_v4_sft"]["rloop_ood"]

    comparisons = {
        "bellman_dev": compare_item_rows(orig_bdev, arch_bdev, is_controller=True) if orig_bdev else {},
        "rloop_dev": compare_item_rows(orig_rdev, arch_rdev, is_controller=True) if orig_rdev else {},
        "bellman_ood": compare_item_rows(orig_bood, arch_bood, is_controller=True),
        "rloop_ood": compare_item_rows(orig_rood, arch_rood, is_controller=True),
        "loop_budget_32": compare_item_rows(orig_reg["loop_budget_32"], arch_lb32, is_controller=False),
        "retention_24": compare_item_rows(orig_reg["retention_24"], arch_ret24, is_controller=False),
        "bf02_ood_acq_direct": compare_item_rows(orig_reg["bf02_ood_acq_direct"], arch_bf02_dir, is_controller=False),
        "bf02_ood_acq_controller": compare_item_rows(
            orig_reg["bf02_ood_acq_controller"], arch_bf02_ctrl, is_controller=True
        ),
    }
    paired_stats = {
        "bellman_ood_arch_vs_orig": paired_comparison(arch_bood, orig_bood),
        "rloop_ood_arch_vs_orig": paired_comparison(arch_rood, orig_rood),
        "loop_budget_32_arch_vs_orig": paired_comparison(arch_lb32, orig_reg["loop_budget_32"]),
        "bf02_ood_ctrl_arch_vs_orig": paired_comparison(arch_bf02_ctrl, orig_reg["bf02_ood_acq_controller"]),
    }

    # 5. Diagnose replay divergence: run controlled 2-trial identical 3-step replay probe!
    replay_diag: dict[str, Any] = {}
    v4_trajs_path = orig_v4_dev_cache_dir / "v4_controller_trajectories.jsonl"
    if v4_trajs_path.exists():
        from datagoblin.goblinbench_v4.campaign import build_multiturn_sft_datums

        trajs = [r for r in _load_jsonl_opt(v4_trajs_path) if r.get("verified")]
        sample_datums, _, _ = build_multiturn_sft_datums(rend, trajs[:8], [], effort=EFFORT)
        replay_diag = diagnose_replay_non_determinism(ext_path, sample_datums, key_file=key_file)

    cleanup_receipt = None
    if not keep_tinker_state:
        cleanup_receipt = delete_tinker_temp_checkpoint(ext_path, key_file=key_file)

    scrubbed_tinker_ver = {k: v for k, v in tinker_ver.items() if k not in ("tinker_external_path", "expires_at_epoch")}
    audit = {
        "phase": "GB-V4-02 Phase 0 Checkpoint Identity Audit",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "hf_archive_verification": hf_ver,
        "tinker_restoration_verification": scrubbed_tinker_ver,
        "logprob_drift_comparison": {
            "original_in_campaign_v4_sft_eval": orig_sum["logprob_drift_33tok"]["data_ogre_v4_sft_eval"],
            "hf_manifest_exported_v4_sft": orig_sum["logprob_drift_33tok"]["data_ogre_v4_sft_exported"],
            "phase0_restored_archived_v4_sft": {
                "mean_abs_diff": tinker_ver["anchor_logprobs_33tok"]["mean_abs_diff"],
                "max_abs_diff": tinker_ver["anchor_logprobs_33tok"]["max_abs_diff"],
                "mean_signed_diff": tinker_ver["anchor_logprobs_33tok"]["mean_signed_diff"],
                "tokens_compared": 33,
            },
        },
        "archived_v4_sft_summaries": {
            "bellman_dev": summarize_controller_arm(arch_bdev),
            "rloop_dev": summarize_controller_arm(arch_rdev),
            "bellman_ood": summarize_controller_arm(arch_bood),
            "rloop_ood": summarize_controller_arm(arch_rood),
            "loop_budget_32": summarize_arm(arch_lb32),
            "retention_24": summarize_arm(arch_ret24),
            "bf02_ood_acq_direct": summarize_arm(arch_bf02_dir),
            "bf02_ood_acq_controller": summarize_controller_arm(arch_bf02_ctrl),
        },
        "original_v4_sft_summaries": {
            "bellman_dev": orig_sum["dev_summaries"]["data_ogre_v4_sft"]["bellman_dev"],
            "rloop_dev": orig_sum["dev_summaries"]["data_ogre_v4_sft"]["rloop_dev"],
            "bellman_ood": orig_sum["ood_summaries"]["data_ogre_v4_sft"]["bellman_ood"],
            "rloop_ood": orig_sum["ood_summaries"]["data_ogre_v4_sft"]["rloop_ood"],
            "loop_budget_32": orig_sum["regression_guards"]["loop_budget_32"],
            "retention_24": orig_sum["regression_guards"]["retention_24"],
            "bf02_ood_acq_direct": orig_sum["regression_guards"]["bf02_ood_acq_direct"],
            "bf02_ood_acq_controller": orig_sum["regression_guards"]["bf02_ood_acq_controller"],
        },
        "per_item_comparisons_archived_vs_original": comparisons,
        "paired_bootstrap_archived_vs_original": paired_stats,
        "replay_determinism_diagnostic": replay_diag,
        "tinker_cleanup": cleanup_receipt,
    }

    (out_receipts_dir / "phase0_identity_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_receipts_dir / "phase0_archived_v4_rows.json").write_text(
        json.dumps(
            {
                "bellman_dev": arch_bdev,
                "rloop_dev": arch_rdev,
                "bellman_ood": arch_bood,
                "rloop_ood": arch_rood,
                "loop_budget_32": arch_lb32,
                "retention_24": arch_ret24,
                "bf02_ood_acq_direct": arch_bf02_dir,
                "bf02_ood_acq_controller": arch_bf02_ctrl,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return audit
