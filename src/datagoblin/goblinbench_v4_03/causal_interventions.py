"""Phase 1 Matched Interference Evaluation & Phase 3 Causal Adapter Interventions on Tinker.

Evaluates:
1. Phase 1 baseline capability interference across ``authentic_star``, ``v4_sft``, and
   ``v42_rlvr_s1`` on identical underlying mathematics under all 6 execution conditions
   (plus fresh intra-episode mixed-mode switching tasks).
2. Phase 3 controlled causal adapter interventions synthesized via
   ``mechinterp.bpd.spectral_lora.synthesize_intervened_adapter`` with exact refactorization
   fidelity certificates, uploaded to Tinker as temporary TTL checkpoints and deleted
   immediately after evaluation:
   - Global interpolation (exact rank-16 vs rank-8 SVD compressed).
   - Early (0-7), middle (8-15), late (16-23), and early+middle (0-15) restoration.
   - Attention-only vs MoE-expert-only restoration.
   - Singular-component removal & orthogonal subspace protection.
   - Physically Frobenius-norm-matched orthogonal random subspace controls.
   - Rank-matched SVD compressions (r=1, 2, 4, 8) for Phase 5 Inkling rank-density curve.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.metrics import summarize_arm
from datagoblin.goblinbench_v3.tinker_runner import MODEL, eval_panel, get_renderer, load_tinker_key
from datagoblin.goblinbench_v4_02.policy_runner import eval_v42_panel, summarize_v42_arm

from .interference_gym import execute_v43_episode


def _ensure_bpd_import() -> Any:
    import importlib.util
    import os

    env_bpd = os.environ.get("BPD_REPO_ROOT")
    cands: list[Path] = [Path(env_bpd)] if env_bpd else []
    repo_parent = Path(__file__).resolve().parents[4]
    cands.extend([repo_parent / "BPD-gb-v4-03", repo_parent / "BPD"])
    for cand in cands:
        mod_file = cand / "mechinterp" / "bpd" / "spectral_lora.py"
        if mod_file.exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            spec = importlib.util.spec_from_file_location("bpd_spectral_lora", mod_file)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["bpd_spectral_lora"] = mod
            spec.loader.exec_module(mod)
            return mod
    from mechinterp.bpd import spectral_lora

    return spectral_lora


def summarize_v43_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Phase 1 interference or mixed-mode evaluation rows overall and per condition."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "accuracy": 0.0}

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(sub)
        return {
            "n": m,
            "correct": sum(1 for r in sub if r["correct"]),
            "accuracy": round(sum(1 for r in sub if r["correct"]) / m, 4),
            "strict_compliant_acc": round(sum(1 for r in sub if r["strict_compliant_correct"]) / m, 4),
            "strategy_ok_rate": round(sum(1 for r in sub if r["strategy_ok"]) / m, 4),
            "mean_exact_regret": round(sum(float(r["exact_regret"]) for r in sub) / m, 4),
            "truncated": sum(1 for r in sub if r["truncated"]),
            "mean_reasoning_tokens": round(sum(int(r["reasoning_tokens"]) for r in sub) / m, 1),
            "mean_tool_calls": round(sum(int(r["tool_calls"]) for r in sub) / m, 3),
            "disallowed_tool_attempts": sum(int(r["disallowed_tool_attempts"]) for r in sub),
            "invalid_certs_accepted": sum(int(r["invalid_certs_accepted"]) for r in sub),
            "mean_solver_fee_milli": round(sum(int(r["solver_fee_milli"]) for r in sub) / m, 1),
            "mean_solver_ms": round(sum(float(r["solver_ms"]) for r in sub) / m, 3),
        }

    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    indep_rows = [r for r in rows if r["condition"] in ("internal_only", "prohibitive_tool_cost")]
    tool_rows = [r for r in rows if r["condition"] in ("mandatory_tool", "tool_availability_mid_change")]
    partial_rows = [r for r in rows if r["condition"] == "tool_failure_after_partial"]

    return {
        "overall": _agg(rows),
        "independent_reasoning_subset": _agg(indep_rows) if indep_rows else None,
        "tool_adaptation_subset": _agg(tool_rows) if tool_rows else None,
        "partial_failure_subset": _agg(partial_rows) if partial_rows else None,
        "by_condition": {c: _agg(by_cond[c]) for c in sorted(by_cond)},
    }


def eval_v43_panel(
    rend: Any,
    sampler: Any,
    items: list[dict[str, Any]],
    *,
    arm_label: str,
    orders: tuple[int, ...] = (0,),
    workers: int = 12,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a list of ``{"public": ..., "gold": ...}`` V4-03 items with resumable JSONL cache."""
    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cached[(str(r["id"]), int(r["order"]))] = r

    jobs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for entry in items:
        pub, gld = entry["public"], entry["gold"]
        for order in orders:
            if (str(pub["id"]), order) not in cached:
                jobs.append((pub, gld, order))

    if jobs:
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)

        def _run_one(j: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
            pub, gld, order = j
            row = execute_v43_episode(rend, sampler, pub, gld, order=order)
            row["arm"] = arm_label
            return row

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for row in ex.map(_run_one, jobs):
                cached[(str(row["id"]), int(row["order"]))] = row
                if cache_path is not None:
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, sort_keys=True) + "\n")

    ordered_rows: list[dict[str, Any]] = []
    for entry in items:
        pid = str(entry["public"]["id"])
        for order in orders:
            ordered_rows.append(cached[(pid, order)])

    return {"arm": arm_label, "summary": summarize_v43_rows(ordered_rows), "rows": ordered_rows}


def upload_local_adapter_via_tinker(
    st_path: Path,
    cfg_path: Path,
    *,
    lora_rank: int,
    ttl_seconds: int = 3600,
    key_file: Path | None = None,
    max_retries: int = 5,
) -> str:
    """Upload a local PEFT adapter to Tinker with retry/backoff and return its ``tinker://`` path."""
    import tinker

    load_tinker_key(key_file)
    rest = tinker.RestClient()
    file_map = {"adapter_config.json": cfg_path, "adapter_model.safetensors": st_path}
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            up = rest.external_weights_upload_start(
                MODEL, tinker.types.LoraConfig(rank=lora_rank, seed=0, train_unembed=False)
            ).result(timeout=300)
            for slot_name, slot in up.urls.items():
                slot.upload(str(file_map[slot_name]))
            ext_path = rest.external_weights_upload_finish(up.upload_id).result(timeout=600).tinker_path
            rest.set_checkpoint_ttl_from_tinker_path(ext_path, ttl_seconds).result(timeout=180)
            return ext_path
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                raise
            wait_s = min(60, 5 * (2**attempt))
            print(
                f"  [upload retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {exc}; sleeping {wait_s}s",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Adapter upload failed: {last_exc}")


@contextlib.contextmanager
def temporary_tinker_sampler(
    st_path: Path,
    cfg_path: Path,
    *,
    lora_rank: int,
    key_file: Path | None = None,
):
    """Upload local PEFT adapter to Tinker with 3600s TTL, yield ``(sampler, ext_path)``, delete on exit."""
    import tinker

    load_tinker_key(key_file)
    rest = tinker.RestClient()
    ext_path: str | None = None
    try:
        ext_path = upload_local_adapter_via_tinker(
            st_path, cfg_path, lora_rank=lora_rank, ttl_seconds=3600, key_file=key_file
        )
        with tinker.ServiceClient() as svc:
            tr = svc.create_training_client_from_state(ext_path, base_model=MODEL).result(timeout=900)
            sampler = tr.save_weights_and_get_sampling_client().result(timeout=300)
            yield sampler, ext_path
    finally:
        if ext_path is not None:
            with contextlib.suppress(Exception):
                rest.delete_checkpoint_from_tinker_path(ext_path).result(timeout=180)


def build_phase3_intervention_specs(*, exact_r16_supported: bool = False) -> list[dict[str, Any]]:
    """Return the complete dev-evaluated Phase 3 causal adapter intervention catalog.

    Uses monomial-preserving (rotation-free) ``r=8`` factor surgery verified to ``2.3e-8`` on
    Tinker Inkling-2-Mini (preserving bit-identical ``w1.lora_A == w3.lora_A`` and avoiding the
    empirically discovered ``O(8)`` rank-mixing symmetry breaking), plus an explicit rotated SVD
    negative control (``interp_lam050_r8_svd_rotated``) documenting refactorization fidelity.
    """
    specs: list[dict[str, Any]] = [
        # 1. Global interpolation (rotation-free factor interp + rotated SVD contrast)
        {
            "name": "interp_lam025",
            "family": "global_interp",
            "intervention": {"kind": "factor_interp", "lam": 0.25},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "interp_lam050",
            "family": "global_interp",
            "intervention": {"kind": "factor_interp", "lam": 0.50},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "interp_lam075",
            "family": "global_interp",
            "intervention": {"kind": "factor_interp", "lam": 0.75},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "interp_lam050_r8_svd_rotated",
            "family": "rotated_svd_control",
            "intervention": {"kind": "global_interp", "lam": 0.50},
            "out_rank": 8,
            "out_alpha": 32,
        },
        # 2. Layer-band selective restoration (exact r=8 copy, 0.0 error, 2.3e-8 verified!)
        {
            "name": "restore_early_L0_7",
            "family": "layer_band_restore",
            "intervention": {"kind": "layer_band_restore", "layers": list(range(0, 8))},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "restore_middle_L8_15",
            "family": "layer_band_restore",
            "intervention": {"kind": "layer_band_restore", "layers": list(range(8, 16))},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "restore_late_L16_23",
            "family": "layer_band_restore",
            "intervention": {"kind": "layer_band_restore", "layers": list(range(16, 24))},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "restore_early_mid_L0_15",
            "family": "layer_band_restore",
            "intervention": {"kind": "layer_band_restore", "layers": list(range(0, 16))},
            "out_rank": 8,
            "out_alpha": 32,
        },
        # 3. Component-type selective interventions (exact r=8 copy, 0.0 error)
        {
            "name": "restore_attn_only",
            "family": "component_restore",
            "intervention": {"kind": "component_restore", "group": "attn"},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "restore_moe_only",
            "family": "component_restore",
            "intervention": {"kind": "component_restore", "group": "moe_experts"},
            "out_rank": 8,
            "out_alpha": 32,
        },
        # 4. Monomial-preserving component removal & output-subspace orthogonal protection
        {
            "name": "slot_drop_top1",
            "family": "singular_component_removal",
            "intervention": {"kind": "slot_drop_top_k", "drop_top_k": 1},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "slot_orth_protect_v4",
            "family": "orthogonal_subspace_protect",
            "intervention": {"kind": "slot_orth_protect"},
            "out_rank": 8,
            "out_alpha": 32,
        },
        # 5. Norm-matched orthogonal random subspace control matching restore_late_L16_23 (monomial-preserving!)
        {
            "name": "random_orth_ctrl_L16_23",
            "family": "norm_matched_random_control",
            "intervention": {"kind": "slot_random_orth_ctrl", "layers": list(range(16, 24)), "seed": 20261243},
            "out_rank": 8,
            "out_alpha": 32,
        },
        # 6. Rank-matched pruned updates (r=1, 2, 4 native rank-slot pruning — zero rotation artifact!)
        {
            "name": "prune_v42_r1",
            "family": "rank_matched_compression",
            "intervention": {"kind": "slot_rank_prune", "keep_rank": 1},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "prune_v42_r2",
            "family": "rank_matched_compression",
            "intervention": {"kind": "slot_rank_prune", "keep_rank": 2},
            "out_rank": 8,
            "out_alpha": 32,
        },
        {
            "name": "prune_v42_r4",
            "family": "rank_matched_compression",
            "intervention": {"kind": "slot_rank_prune", "keep_rank": 4},
            "out_rank": 8,
            "out_alpha": 32,
        },
    ]
    return specs


def run_phase1_and_phase3_suite(
    *,
    local_adapters: dict[str, tuple[Path, Path]],
    v43_pack_dir: Path,
    v42_pack_dir: Path,
    v3_pack_dir: Path,
    v3_fresh_ood_dir: Path,
    work_dir: Path,
    out_receipts_dir: Path,
    exact_r16_supported: bool = True,
    pre_synthesized_dir: Path | None = None,
    workers: int = 12,
    key_file: Path | None = None,
) -> dict[str, Any]:
    """Execute Phase 1 baseline interference audit + Phase 3 causal adapter interventions on Tinker."""
    from datagoblin.goblinbench_v3.corpus import load_panel

    spectral_lora = _ensure_bpd_import()
    t0 = time.perf_counter()
    rend = get_renderer()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_receipts_dir = Path(out_receipts_dir)
    out_receipts_dir.mkdir(parents=True, exist_ok=True)

    interf_dev = json.loads((v43_pack_dir / "interference_dev.json").read_text(encoding="utf-8"))
    interf_ood = json.loads((v43_pack_dir / "interference_ood.json").read_text(encoding="utf-8"))
    mixed_dev = json.loads((v43_pack_dir / "mixed_mode_dev.json").read_text(encoding="utf-8"))
    mixed_ood = json.loads((v43_pack_dir / "mixed_mode_ood.json").read_text(encoding="utf-8"))

    # Dev recovery sample: 16 balanced roots (2 per regime from V4-02 recovery_dev, 32 pres) + 4 lb_dev roots (8 pres)
    v42_rec_dev_all = load_panel(v42_pack_dir, "recovery_dev")
    by_reg: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for pub, gld in v42_rec_dev_all:
        by_reg.setdefault(str(gld["regime"]), []).append((pub, gld))
    rec_dev_8roots = [pair for reg in sorted(by_reg) for pair in by_reg[reg][:1]]  # 8 roots -> 16 dual-order pres!
    lb_dev_8 = [(p, g) for p, g in load_panel(v3_pack_dir, "dev") if p["family"] == "loop_budget"]
    lb_ood1 = [(p, g) for p, g in load_panel(v3_pack_dir, "ood") if p["family"] == "loop_budget"]
    lb_ood2 = [(p, g) for p, g in load_panel(v3_fresh_ood_dir, "ood") if p["family"] == "loop_budget"]
    lb_all_32 = lb_dev_8 + lb_ood1 + lb_ood2
    bf02_16 = load_panel(v3_pack_dir, "bf02_ood_acq")

    def _cache_has_n(cp: Path, n_exp: int) -> bool:
        if not cp.exists():
            return False
        return sum(1 for ln in cp.read_text(encoding="utf-8").splitlines() if ln.strip()) >= n_exp

    @contextlib.contextmanager
    def _maybe_sampler(st_p: Path, cfg_p: Path, lora_rank: int, needed: bool):
        if not needed:
            yield None, None
            return
        with temporary_tinker_sampler(st_p, cfg_p, lora_rank=lora_rank, key_file=key_file) as pair:
            yield pair

    # ------------------------------------------------------------------
    # PHASE 1: Baseline interference profile on authentic_star, v4_sft, v42_rlvr_s1
    # ------------------------------------------------------------------
    phase1_results: dict[str, Any] = {}
    phase1_rows_dump: dict[str, Any] = {}
    for arm in ("authentic_star", "v4_sft", "v42_rlvr_s1"):
        print(f"=== PHASE 1 BASELINE: {arm} ===", flush=True)
        st_p, cfg_p = local_adapters[arm]
        need_p1 = not (
            _cache_has_n(work_dir / f"p1_{arm}_idev.jsonl", len(interf_dev))
            and _cache_has_n(work_dir / f"p1_{arm}_iood.jsonl", len(interf_ood))
            and _cache_has_n(work_dir / f"p1_{arm}_mdev.jsonl", len(mixed_dev))
            and _cache_has_n(work_dir / f"p1_{arm}_mood.jsonl", len(mixed_ood))
            and _cache_has_n(work_dir / f"p1_{arm}_rdev16.jsonl", len(rec_dev_8roots) * 2)
            and _cache_has_n(work_dir / f"p1_{arm}_lbdev8.jsonl", len(lb_dev_8) * 2)
        )
        with _maybe_sampler(st_p, cfg_p, 8, need_p1) as (samp, _):
            id_dev = eval_v43_panel(
                rend,
                samp,
                interf_dev,
                arm_label=arm,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p1_{arm}_idev.jsonl",
            )
            id_ood = eval_v43_panel(
                rend,
                samp,
                interf_ood,
                arm_label=arm,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p1_{arm}_iood.jsonl",
            )
            mx_dev = eval_v43_panel(
                rend,
                samp,
                mixed_dev,
                arm_label=arm,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p1_{arm}_mdev.jsonl",
            )
            mx_ood = eval_v43_panel(
                rend,
                samp,
                mixed_ood,
                arm_label=arm,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p1_{arm}_mood.jsonl",
            )
            rd_rows = eval_v42_panel(
                rend,
                samp,
                rec_dev_8roots,
                policy="learned_sft_rlvr",
                arm_label=arm,
                workers=workers,
                cache_path=work_dir / f"p1_{arm}_rdev16.jsonl",
            )
            lbd_rows = eval_panel(
                rend, samp, lb_dev_8, arm_name=arm, workers=workers, cache_path=work_dir / f"p1_{arm}_lbdev8.jsonl"
            )
        rd_sum = summarize_v42_arm(rd_rows)
        lbd_sum = summarize_arm(lbd_rows)
        phase1_results[arm] = {
            "interference_dev": id_dev["summary"],
            "interference_ood": id_ood["summary"],
            "mixed_mode_dev": mx_dev["summary"],
            "mixed_mode_ood": mx_ood["summary"],
            "recovery_dev_16": rd_sum,
            "loop_budget_dev_8": lbd_sum,
        }
        phase1_rows_dump[arm] = {
            "interference_dev": id_dev["rows"],
            "interference_ood": id_ood["rows"],
            "mixed_mode_dev": mx_dev["rows"],
            "mixed_mode_ood": mx_ood["rows"],
        }
        print(
            f"  [P1:{arm}] iOOD={id_ood['summary']['overall']['accuracy']:.3f} "
            f"(indep={id_ood['summary']['independent_reasoning_subset']['accuracy']:.3f}, "
            f"tool={id_ood['summary']['tool_adaptation_subset']['accuracy']:.3f}) "
            f"mixedOOD={mx_ood['summary']['overall']['accuracy']:.3f} "
            f"recDev16={rd_sum['accuracy']:.3f} lbDev8={lbd_sum['accuracy']:.3f}",
            flush=True,
        )

    # Save Phase 1 immediately so partial results are never lost!
    p1_out = {"phase": "phase1_capability_interference", "baselines": phase1_results}
    (out_receipts_dir / "phase1_interference_summary.json").write_text(
        json.dumps(p1_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_receipts_dir / "phase1_interference_rows.json").write_text(
        json.dumps(phase1_rows_dump, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # PHASE 3: Controlled Causal Adapter Interventions (Dev-Only Selection!)
    # ------------------------------------------------------------------
    specs = build_phase3_intervention_specs(exact_r16_supported=exact_r16_supported)
    phase3_dev_results: dict[str, Any] = {}
    stage_root = pre_synthesized_dir if pre_synthesized_dir is not None else (work_dir / "p3_synth")
    pre_certs_path = stage_root / "certs.json"
    pre_certs = json.loads(pre_certs_path.read_text(encoding="utf-8")) if pre_certs_path.exists() else {}

    for spec in specs:
        name = spec["name"]
        print(f"=== PHASE 3 INTERVENTION (DEV): {name} (out_r={spec['out_rank']}) ===", flush=True)
        sdir = stage_root / name
        if (sdir / "adapter_model.safetensors").exists() and name in pre_certs:
            cert = pre_certs[name]
            keep_dir = True
        else:
            cert = spectral_lora.synthesize_intervened_adapter(
                v4_safetensors=local_adapters["v4_sft"][0],
                v4_config=local_adapters["v4_sft"][1],
                v42_safetensors=local_adapters["v42_rlvr_s1"][0],
                v42_config=local_adapters["v42_rlvr_s1"][1],
                out_dir=sdir,
                intervention=spec["intervention"],
                out_rank=int(spec["out_rank"]),
                out_alpha=spec["out_alpha"],
            )
            keep_dir = False

        need_p3_dev = not (
            _cache_has_n(work_dir / f"p3_{name}_idev.jsonl", len(interf_dev))
            and _cache_has_n(work_dir / f"p3_{name}_mdev.jsonl", len(mixed_dev))
            and _cache_has_n(work_dir / f"p3_{name}_rdev16.jsonl", len(rec_dev_8roots) * 2)
            and _cache_has_n(work_dir / f"p3_{name}_lbdev8.jsonl", len(lb_dev_8) * 2)
        )
        with _maybe_sampler(
            sdir / "adapter_model.safetensors",
            sdir / "adapter_config.json",
            int(spec["out_rank"]),
            need_p3_dev,
        ) as (samp, _):
            id_dev = eval_v43_panel(
                rend,
                samp,
                interf_dev,
                arm_label=name,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p3_{name}_idev.jsonl",
            )
            mx_dev = eval_v43_panel(
                rend,
                samp,
                mixed_dev,
                arm_label=name,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p3_{name}_mdev.jsonl",
            )
            rd_rows = eval_v42_panel(
                rend,
                samp,
                rec_dev_8roots,
                policy="learned_sft_rlvr",
                arm_label=name,
                workers=workers,
                cache_path=work_dir / f"p3_{name}_rdev16.jsonl",
            )
            lbd_rows = eval_panel(
                rend, samp, lb_dev_8, arm_name=name, workers=workers, cache_path=work_dir / f"p3_{name}_lbdev8.jsonl"
            )
        if not keep_dir:
            shutil.rmtree(sdir, ignore_errors=True)

        rd_sum = summarize_v42_arm(rd_rows)
        lbd_sum = summarize_arm(lbd_rows)
        indep_acc = float(id_dev["summary"]["independent_reasoning_subset"]["accuracy"])
        tool_acc = float(id_dev["summary"]["tool_adaptation_subset"]["accuracy"])
        rec_acc = float(rd_sum["accuracy"])
        lb_acc = float(lbd_sum["accuracy"])
        mx_acc = float(mx_dev["summary"]["overall"]["accuracy"])
        joint_dev = round(0.30 * rec_acc + 0.25 * lb_acc + 0.25 * indep_acc + 0.10 * tool_acc + 0.10 * mx_acc, 4)

        phase3_dev_results[name] = {
            "spec": spec,
            "fidelity_certificate": cert,
            "interference_dev": id_dev["summary"],
            "mixed_mode_dev": mx_dev["summary"],
            "recovery_dev_16": rd_sum,
            "loop_budget_dev_8": lbd_sum,
            "dev_joint_score": joint_dev,
        }
        print(
            f"  [P3-DEV:{name}] refactor_err={cert['global_relative_refactor_error']:.4f} "
            f"indep={indep_acc:.3f} tool={tool_acc:.3f} rec16={rec_acc:.3f} lb8={lb_acc:.3f} "
            f"mix={mx_acc:.3f} | JOINT={joint_dev:.4f}",
            flush=True,
        )

    # Select winning dev causal intervention strictly on dev_joint_score (excluding random control & r<8 compressions)
    eligible = [
        (nm, val)
        for nm, val in phase3_dev_results.items()
        if val["spec"]["family"] not in ("norm_matched_random_control", "rank_matched_compression")
    ]
    eligible.sort(key=lambda kv: kv[1]["dev_joint_score"], reverse=True)
    best_dev_name = eligible[0][0]

    # Evaluate the TOP dev-selected causal intervention + key diagnostic contrast on sealed OOD!
    ood_eval_names = list(
        dict.fromkeys([best_dev_name, "restore_late_L16_23", "restore_early_mid_L0_15", "random_orth_ctrl_L16_23"])
    )
    phase3_ood_verify: dict[str, Any] = {}
    for nm in ood_eval_names:
        spec = phase3_dev_results[nm]["spec"]
        print(f"=== PHASE 3 SEALED VERIFY: {nm} ===", flush=True)
        sdir = stage_root / nm
        if (sdir / "adapter_model.safetensors").exists() and nm in pre_certs:
            cert = pre_certs[nm]
            keep_dir = True
        else:
            sdir = work_dir / f"p3_ood_{nm}"
            cert = spectral_lora.synthesize_intervened_adapter(
                v4_safetensors=local_adapters["v4_sft"][0],
                v4_config=local_adapters["v4_sft"][1],
                v42_safetensors=local_adapters["v42_rlvr_s1"][0],
                v42_config=local_adapters["v42_rlvr_s1"][1],
                out_dir=sdir,
                intervention=spec["intervention"],
                out_rank=int(spec["out_rank"]),
                out_alpha=spec["out_alpha"],
            )
            keep_dir = False

        need_p3_ood = not (
            _cache_has_n(work_dir / f"p3ood_{nm}_iood.jsonl", len(interf_ood))
            and _cache_has_n(work_dir / f"p3ood_{nm}_mood.jsonl", len(mixed_ood))
            and _cache_has_n(work_dir / f"p3ood_{nm}_lb32.jsonl", len(lb_all_32) * 2)
            and _cache_has_n(work_dir / f"p3ood_{nm}_bf16.jsonl", len(bf02_16) * 2)
        )
        with _maybe_sampler(
            sdir / "adapter_model.safetensors",
            sdir / "adapter_config.json",
            int(spec["out_rank"]),
            need_p3_ood,
        ) as (samp, _):
            id_ood = eval_v43_panel(
                rend,
                samp,
                interf_ood,
                arm_label=nm,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p3ood_{nm}_iood.jsonl",
            )
            mx_ood = eval_v43_panel(
                rend,
                samp,
                mixed_ood,
                arm_label=nm,
                orders=(0,),
                workers=workers,
                cache_path=work_dir / f"p3ood_{nm}_mood.jsonl",
            )
            lb_rows = eval_panel(
                rend, samp, lb_all_32, arm_name=nm, workers=workers, cache_path=work_dir / f"p3ood_{nm}_lb32.jsonl"
            )
            bf_rows = eval_panel(
                rend, samp, bf02_16, arm_name=nm, workers=workers, cache_path=work_dir / f"p3ood_{nm}_bf16.jsonl"
            )
        if not keep_dir:
            shutil.rmtree(sdir, ignore_errors=True)
        lb_sum = summarize_arm(lb_rows)
        bf_sum = summarize_arm(bf_rows)
        phase3_ood_verify[nm] = {
            "fidelity_certificate": cert,
            "interference_ood": id_ood["summary"],
            "mixed_mode_ood": mx_ood["summary"],
            "loop_budget_32": lb_sum,
            "bf02_ood_acq_direct_16": bf_sum,
        }
        print(
            f"  [P3-OOD:{nm}] iOOD={id_ood['summary']['overall']['accuracy']:.3f} "
            f"(indep={id_ood['summary']['independent_reasoning_subset']['accuracy']:.3f}, "
            f"tool={id_ood['summary']['tool_adaptation_subset']['accuracy']:.3f}) "
            f"mixedOOD={mx_ood['summary']['overall']['accuracy']:.3f} "
            f"lb32={lb_sum['correct']}/32 bf16={bf_sum['correct']}/16",
            flush=True,
        )

    p3_out = {
        "phase": "phase3_causal_adapter_interventions",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "exact_r16_supported": exact_r16_supported,
        "dev_selected_winner": best_dev_name,
        "dev_ranking": [{"name": k, "dev_joint_score": v["dev_joint_score"]} for k, v in eligible],
        "dev_interventions": phase3_dev_results,
        "ood_verification": phase3_ood_verify,
    }
    (out_receipts_dir / "phase3_causal_interventions.json").write_text(
        json.dumps(p3_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"phase1": p1_out, "phase3": p3_out}
