#!/usr/bin/env python3
"""DG-BET-SCALE-01: Build reproducible normalized multidimensional scaling index.

Consumes strictly in-repository source artifacts:
  - Bet/dg_bet_scale_01/data/raw/prime_intellect5_snapshot.json
  - papers/pretraining/data/{shard_trajectory_s18_s53,anneal_trajectory_s82_s104,
      shard_gain_index,tpu_muon_progression,het_diloco_replicates}.json
  - Verified pinned receipts from DataGoblin (Direct/A2 100M, DG-MUON-TOURNAMENT-01,
      DG-MUON-02G, Aleph 8K Pilot64, Bet-LSA 3-seed, Aleph 500M hybrid Muon),
      BPD, and TranscendgramReals.

Guarantees:
  1. Exact unit normalization: nats/byte = bpb * ln(2). Never fabricates bytes/token
     when exact UTF-8 byte counts are absent (dev_panel_gold stays nats/token with
     loss_nats_per_byte = null).
  2. Strict separation of measured compute vs projected proxy compute (6 * N_act * D
     and 6 * N_exec * D for recurrent/weight-shared models).
  3. Explicit null marking for all undisclosed architecture/optimizer/corpus fields;
     never infers architecture or optimizer from throughput alone.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

LN2 = math.log(2.0)

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
RAW_PRIME_PATH = BASE_DIR / "data" / "raw" / "prime_intellect5_snapshot.json"
OUT_DATA_DIR = BASE_DIR / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bpb_to_nats_per_byte(bpb: float | None) -> float | None:
    if bpb is None:
        return None
    return float(bpb) * LN2


def infer_model_family(model_name: str) -> str:
    """Group comparison models into independent model families for Leave-One-Family-Out CV."""
    prefixes = [
        ("DeepSeek-V4", "DeepSeek-V4"),
        ("ERNIE 5.5", "ERNIE-5.5"),
        ("Nemotron 3", "Nemotron-3"),
        ("Marin", "Marin"),
        ("INTELLECT-5", "INTELLECT-5"),
        ("Inkling 2", "Inkling-2"),
        ("Gemma 4", "Gemma-4"),
        ("Step 3.5", "Step-3.5"),
        ("Ling 3.0", "Ling-3.0"),
        ("Qwen3", "Qwen3"),
        ("Laguna", "Laguna-M1"),
        ("Kimi Linear", "Kimi-Linear"),
        ("MiniCPM5", "MiniCPM5"),
        ("Olmo 3", "Olmo-3"),
        ("Motif 3", "Motif-3"),
        ("GLM-4.5", "GLM-4.5"),
        ("MiMo-V2.5", "MiMo-V2.5"),
        ("Hy4", "Hy4"),
    ]
    for pref, fam in prefixes:
        if model_name.startswith(pref):
            return fam
    raise ValueError(f"Unmapped Prime model family for: {model_name}")


def classify_prime_architecture(row: dict[str, Any]) -> tuple[str, bool, str]:
    """Classify architecture ONLY from explicitly published Prime fields (no guessing)."""
    name = row["model"]
    active = float(row["active"])
    total = float(row["total"])
    if name == "Inkling 2 Mini":
        # Prime explicitly documents Inkling 2 Mini as a looped Transformer + pruned/distilled.
        return ("looped_transformer", True, "low_looped_pruned_distilled")
    if math.isclose(active, total, rel_tol=1e-6):
        return ("dense", False, "standard_6ND_proxy")
    if total > active:
        return ("sparse_moe", False, "standard_6_Nact_D_proxy")
    raise ValueError(f"Unexpected active > total for {name}: {active} > {total}")


def build_prime_normalized() -> dict[str, Any]:
    snap = json.loads(RAW_PRIME_PATH.read_text(encoding="utf-8"))
    domains = [d["id"] for d in snap["uncheatable_eval_domains"]]
    assert domains == ["all", "code", "papers", "fiction", "wikipedia", "news", "markdown"]

    # Parse 82 raw (tag=0) + 76 EMA (tag=2 or tag=3) checkpoints of INTELLECT-5-mini
    raw_ckpts: list[dict[str, Any]] = []
    ema_ckpts: list[dict[str, Any]] = []
    v_flops = snap["intellect5_mini_token_to_flops_1e21"]
    for row in snap["intellect5_mini_checkpoints_bpb_rows"]:
        tok_T = float(row[0])
        tag = int(row[1])
        losses_bpb = {dom: float(row[2 + idx]) for idx, dom in enumerate(domains)}
        losses_npb = {dom: round(bpb_to_nats_per_byte(val), 6) for dom, val in losses_bpb.items()}
        # Lookup proxy FLOPs from vI if present, else compute 6 * 3.6e9 * tok_T * 1e12
        tok_key = f"{tok_T:g}"
        flops_1e21 = v_flops.get(tok_key)
        proxy_flops_exact = 6.0 * 3.6e9 * (tok_T * 1e12)
        rec = {
            "tokens_T": tok_T,
            "tokens": int(round(tok_T * 1e12)),
            "tag": tag,
            "weight_mode": "raw" if tag == 0 else f"ema_tag{tag}",
            "in_lr_decay_phase": tok_T >= 4.4,
            "published_flops_1e21": float(flops_1e21) if flops_1e21 is not None else None,
            "proxy_flops_6_Nact_D": proxy_flops_exact,
            "loss_bpb": losses_bpb,
            "loss_nats_per_byte": losses_npb,
        }
        if tag == 0:
            raw_ckpts.append(rec)
        else:
            ema_ckpts.append(rec)

    raw_ckpts.sort(key=lambda r: r["tokens_T"])
    ema_ckpts.sort(key=lambda r: r["tokens_T"])
    assert len(raw_ckpts) == 82, f"Expected 82 raw checkpoints, got {len(raw_ckpts)}"
    assert len(ema_ckpts) == 76, f"Expected 76 EMA checkpoints, got {len(ema_ckpts)}"

    # Final raw INTELLECT-5-mini UncheatableEval values (at 5.5T)
    i5_final = raw_ckpts[-1]
    assert math.isclose(i5_final["tokens_T"], 5.5, abs_tol=1e-6)

    # Combine 28 base models across Internal Code Benchmark + UncheatableEval (7 domains)
    jn = snap["uncheatable_eval_27_comparison_models_bpb"]
    models_28: list[dict[str, Any]] = []
    for row in snap["internal_code_benchmark_28_models"]:
        name = row["model"]
        arch_class, is_looped, compute_rel = classify_prime_architecture(row)
        family = infer_model_family(name)
        n_act_B = float(row["active"])
        n_tot_B = float(row["total"])
        tok_T = float(row["tokens"])
        sparsity_ratio = n_tot_B / n_act_B
        tpp = (tok_T * 1e12) / (n_act_B * 1e9)

        if name == "INTELLECT-5-mini":
            ue_bpb = dict(i5_final["loss_bpb"])
            measured_comp = {
                "hardware": "1024 x NVIDIA H100",
                "wall_days": 5.5,
                "gpu_hours": 1024 * 5.5 * 24.0,
                "goodput_pct": 91.6,
                "effective_gpu_hours": round(1024 * 5.5 * 24.0 * 0.916, 2),
                "compute_status": "measured_cluster_hours_proxy_flops",
            }
        else:
            assert name in jn, f"Missing {name} in UncheatableEval Jn"
            ue_bpb = {dom: float(jn[name][idx]) for idx, dom in enumerate(domains)}
            measured_comp = {
                "hardware": None,
                "wall_days": None,
                "gpu_hours": None,
                "goodput_pct": None,
                "effective_gpu_hours": None,
                "compute_status": "projected_proxy_only",
            }

        ue_npb = {dom: round(bpb_to_nats_per_byte(v), 6) for dom, v in ue_bpb.items()}
        int_code_bpb = float(row["loss"])
        int_code_npb = round(bpb_to_nats_per_byte(int_code_bpb), 6)

        unknowns = [
            "L_phys",
            "L_exec",
            "lsa_word",
            "optimizer",
            "lr_schedule_values",
            "unique_vs_repeated_ratio",
            "domain_mix_weights",
            "pretraining_context_schedule",
            "benign_task_accuracy",
            "post_sft_gain",
            "post_sft_retention",
            "realized_mfu",
        ]
        if row["qualifier"] in ("assumed", "partial"):
            unknowns.append(f"exact_pretraining_tokens_{row['qualifier']}")

        models_28.append(
            {
                "model": name,
                "model_family": family,
                "architecture_class": arch_class,
                "is_moe": n_tot_B > n_act_B and not is_looped,
                "is_looped": is_looped,
                "N_phys_B": n_tot_B,
                "N_act_B": n_act_B,
                "sparsity_ratio_Nphys_over_Nact": round(sparsity_ratio, 4),
                "tokens_T": tok_T,
                "tokens_per_active_param": round(tpp, 2),
                "token_qualifier": row["qualifier"],
                "eval_context_len": 16384 if row["context"] == "16K" else None,
                "projected_flops_6_Nact_D": float(row["flops"]),
                "projected_flops_relative_to_i5mini": float(row["relative"]),
                "compute_proxy_reliability": compute_rel,
                "measured_compute": measured_comp,
                "internal_code_bpb": int_code_bpb,
                "internal_code_nats_per_byte": int_code_npb,
                "internal_code_gap_mbpb": float(row["gap"]),
                "internal_code_gap95_mbpb": [float(row["gap95"][0]), float(row["gap95"][1])],
                "uncheatable_eval_bpb": ue_bpb,
                "uncheatable_eval_nats_per_byte": ue_npb,
                "L_phys": None,
                "L_exec": None,
                "optimizer": None,
                "unknown_fields": unknowns,
            }
        )

    assert len(models_28) == 28
    out = {
        "schema": "dg.bet_scale_01.prime_intellect5_normalized.v1",
        "unit_conversion_constant_ln2": LN2,
        "source_url": snap["source_url"],
        "publication_date": snap["publication_date"],
        "retrieved_utc": snap["retrieved_utc"],
        "snapshot_sha256": sha256_file(RAW_PRIME_PATH),
        "published_run_metadata": snap["published_run_metadata"],
        "uncheatable_eval_domains": snap["uncheatable_eval_domains"],
        "models_28": models_28,
        "intellect5_mini_raw_checkpoints_82": raw_ckpts,
        "intellect5_mini_ema_checkpoints_76": ema_ckpts,
        "compute_multipliers": snap["compute_multipliers"],
    }
    return out


def compute_aleph_1b_effective_params() -> dict[str, Any]:
    """Exact physical vs executed parameter accounting for Aleph-A-1B (14 physical -> 24 visits).

    Vocab=49,152, d_model=2048 -> tied embed = 100,663,296 params.
    Total physical unique params = 999,352,320 -> 14 physical transformer blocks = 898,689,024 params
    (~64,192,073 params/block).
    With 24 logical visits (P1 (A5 B5)^2 Y2 D1 or P1 A5^2 B5^2 Y2 D1), 10 core blocks are visited twice,
    adding 10 * 64,192,073 = 641,920,731 virtual executed block parameters.
    Hence effective non-embedding parameters per token = 24 * 64,192,073 = 1,540,609,755
    (1.7143x physical non-embedding; 1.6423x total physical when including tied embed).
    """
    n_phys_total = 999_352_320
    n_tied_embed = 49_152 * 2048  # 100,663,296
    n_non_embed_phys = n_phys_total - n_tied_embed  # 898,689,024 (14 blocks + final RMSNorm)
    per_block_approx = n_non_embed_phys / 14.0
    n_non_embed_exec_24 = per_block_approx * 24.0
    return {
        "N_phys_total": n_phys_total,
        "N_tied_embed": n_tied_embed,
        "N_non_embed_phys_14blocks": n_non_embed_phys,
        "N_non_embed_exec_24visits": round(n_non_embed_exec_24),
        "N_eff_total_24visits": round(n_non_embed_exec_24 + n_tied_embed),
        "recurrence_depth_ratio_Lexec_over_Lphys": round(24.0 / 14.0, 6),
        "non_embed_flop_multiplier_vs_naive_6NphysD": round(n_non_embed_exec_24 / n_phys_total, 6),
        "exec_over_phys_total_ratio": round((n_non_embed_exec_24 + n_tied_embed) / n_phys_total, 6),
    }


def build_datagoblin_receipts() -> dict[str, Any]:
    pre_dir = REPO_ROOT / "papers" / "pretraining" / "data"
    s18_53 = json.loads((pre_dir / "shard_trajectory_s18_s53.json").read_text(encoding="utf-8"))
    s82_104 = json.loads((pre_dir / "anneal_trajectory_s82_s104.json").read_text(encoding="utf-8"))
    sgi = json.loads((pre_dir / "shard_gain_index.json").read_text(encoding="utf-8"))
    tpu_muon = json.loads((pre_dir / "tpu_muon_progression.json").read_text(encoding="utf-8"))
    het_diloco = json.loads((pre_dir / "het_diloco_replicates.json").read_text(encoding="utf-8"))

    aleph_params = compute_aleph_1b_effective_params()
    comps = sgi["all_shard_compositions_s32_s101"]

    # Build unified canonical + shard-composition trajectory for Aleph-A-1B (s18..s104)
    # Explicitly track cluster_id (DiLoCo round or serial regime) to avoid pseudo-replication!
    aleph_traj: list[dict[str, Any]] = []

    def extract_comp_features(shard_num: int) -> dict[str, Any]:
        c = comps.get(str(shard_num))
        if not c:
            return {
                "composition_available": False,
                "personal_sieve_frac": None,
                "science_pdf_frac": None,
                "lean_formal_frac": None,
                "code_swe_frac": None,
                "general_anchor_frac": None,
                "regime_from_comp": None,
            }
        tot_M = float(c["total_positions"]) / 1e6
        lanes = c.get("lanes_M", {})
        sources = c.get("sources_M", {})
        # Personal sieve: either personal_sieve_* sources or dec2026_personal_bpd_codex_neon lane
        pers_M = float(lanes.get("dec2026_personal_bpd_codex_neon", 0.0))
        if pers_M == 0.0:
            pers_M = sum(float(v) for k, v in sources.items() if "personal" in k.lower())
        sci_M = (
            float(sources.get("finepdfs_edu", 0.0))
            + float(sources.get("common_pile_pes2o", 0.0))
            + float(sources.get("intellect3_science", 0.0))
        )
        lean_M = float(lanes.get("lean_formal", lanes.get("frontier_lean_formal", 0.0)))
        swe_M = float(lanes.get("code_swe", lanes.get("reasoning_swe", lanes.get("math_code_swe_verifiable", 0.0))))
        gen_M = float(lanes.get("general_anchor", 0.0))
        return {
            "composition_available": True,
            "personal_sieve_frac": round(pers_M / tot_M, 6),
            "science_pdf_frac": round(sci_M / tot_M, 6),
            "lean_formal_frac": round(lean_M / tot_M, 6),
            "code_swe_frac": round(swe_M / tot_M, 6),
            "general_anchor_frac": round(gen_M / tot_M, 6),
            "regime_from_comp": c.get("regime"),
        }

    # 1) s18..s53 serial trajectory
    for row in s18_53["shards"]:
        sh_num = int(row["shard"].replace("shard_", ""))
        pos = int(row["absolute_positions"])
        nll = row.get("overall_nll")
        if nll is None:
            continue
        # Optimizer transition at shard_19 -> Prime-RL v0.12 Muon from shard_19 onward
        opt_name = "adamw" if sh_num <= 18 else "prime_v012_muon_hybrid"
        feat = extract_comp_features(sh_num)
        aleph_traj.append(
            {
                "shard_num": sh_num,
                "shard": row["shard"],
                "cluster_id": f"serial_stage_{'neon' if sh_num < 32 else 'next6b'}_b{(sh_num - 18) // 4}",
                "is_merged": False,
                "kind": "serial_unmerged",
                "positions": pos,
                "tokens_B": round(pos / 1e9, 6),
                "lr": 2.5e-4,
                "optimizer": opt_name,
                "hardware": row.get("hardware"),
                "wall_seconds": row.get("wall_seconds"),
                "stage": row.get("stage"),
                "dev_panel_gold_overall_nll_tok": float(nll),
                "dev_panel_gold_lanes_nll_tok": row.get("per_lane_dev"),
                "loss_nats_per_byte": None,  # Exact UTF-8 bytes of dev_panel_gold absent on disk; never guess!
                **feat,
            }
        )

    # 2) s55..s82 canonical Het DiLoCo merged milestones (from shard_gain_index.json -> all_canonical_rounds)
    # plus s55 anchor from build_shard_gain_index.py (overall_nll=2.169065 at 6,376,883,200 pos)
    aleph_traj.append(
        {
            "shard_num": 55,
            "shard": "shard_55",
            "cluster_id": "round_A53",
            "is_merged": True,
            "kind": "het_diloco_1to1_merge",
            "positions": 6_376_883_200,
            "tokens_B": round(6_376_883_200 / 1e9, 6),
            "lr": 2.5e-4,
            "optimizer": "prime_v012_muon_hybrid",
            "stage": "aleph-next-6b-v1 (Het DiLoCo)",
            "dev_panel_gold_overall_nll_tok": 2.169065,
            "dev_panel_gold_lanes_nll_tok": None,
            "loss_nats_per_byte": None,
            **extract_comp_features(55),
        }
    )
    # Canonical rounds s58..s82
    canon_pos_map = {
        58: 6_678_873_088,
        62: 7_081_526_272,
        66: 7_484_179_456,
        70: 7_886_832_640,
        72: 8_088_159_232,
        73: 8_188_822_528,
        76: 8_490_812_416,
        79: 8_792_802_304,
        82: 9_094_792_192,
    }
    for rd in sgi["all_canonical_rounds"]:
        sh_num = int(rd["to_shard"])
        pos = canon_pos_map[sh_num]
        # Round-weighted composition features from shard_gain_index.json
        w_pers = float(rd["weighted_personal_M"]) / 100.7
        w_sci = float(rd["weighted_science_pdf_M"]) / 100.7
        feat = extract_comp_features(sh_num)
        feat["personal_sieve_frac"] = round(w_pers, 6)
        feat["science_pdf_frac"] = round(w_sci, 6)
        aleph_traj.append(
            {
                "shard_num": sh_num,
                "shard": f"shard_{sh_num}",
                "cluster_id": rd["round"],
                "is_merged": True,
                "kind": f"het_diloco_{rd['mode']}_merge",
                "positions": pos,
                "tokens_B": round(pos / 1e9, 6),
                "lr": 2.5e-4,
                "optimizer": "prime_v012_muon_hybrid",
                "stage": "aleph-next-6b-v1 (Het DiLoCo)",
                "dev_panel_gold_overall_nll_tok": float(rd["merged_overall_nll"]),
                "dev_panel_gold_lanes_nll_tok": {
                    "open_swe_resolved": float(rd["merged_swe"]),
                    "openthoughts3_gold": float(rd["merged_ot3"]),
                    "research_taste_gold": float(rd["merged_rt"]),
                    "teichai_frontier_gold": float(rd["merged_tc"]),
                },
                "loss_nats_per_byte": None,
                **feat,
            }
        )

    # 3) s85..s104 anneal canonical milestones (skip s82 duplicate already added above)
    for row in s82_104["canonical_milestones"]:
        sh_num = int(row["shard"].replace("shard_", ""))
        if sh_num == 82:
            continue
        pos = int(row["absolute_positions"])
        # For s102..s104 not in s32..s101 composition dict, they are explicit full_monty/dec2026_1b_anneal
        # regime with ~10% personal sieve; keep composition_available=False if absent from dict (strict!).
        feat = extract_comp_features(sh_num)
        aleph_traj.append(
            {
                "shard_num": sh_num,
                "shard": row["shard"],
                "cluster_id": row["round"],
                "is_merged": "merge" in row["kind"],
                "kind": row["kind"],
                "positions": pos,
                "tokens_B": round(pos / 1e9, 6),
                "lr": float(row["end_lr"]),
                "optimizer": "prime_v012_muon_hybrid",
                "stage": row["regime"],
                "dev_panel_gold_overall_nll_tok": float(row["overall_nll"]),
                "dev_panel_gold_lanes_nll_tok": row["per_lane_dev"],
                "loss_nats_per_byte": None,
                **feat,
            }
        )

    aleph_traj.sort(key=lambda r: r["shard_num"])

    # Also store the 19 unmerged prospective worker legs s83..s104 (with exact shard composition up to s101!)
    prospective_legs: list[dict[str, Any]] = []
    for leg in s82_104["unmerged_worker_legs_s83_s104"]:
        sh_num = int(leg["shard"].replace("shard_", ""))
        feat = extract_comp_features(sh_num)
        # Approximate absolute positions: s82 is 9,094,792,192 + (sh_num - 82) * 100,663,296
        pos_est = 9_094_792_192 + (sh_num - 82) * 100_663_296
        prospective_legs.append(
            {
                "shard_num": sh_num,
                "shard": leg["shard"],
                "worker": leg["worker"],
                "cluster_id": leg["round"],
                "is_merged": False,
                "positions_approx": pos_est,
                "tokens_B_approx": round(pos_est / 1e9, 6),
                "lr": float(leg["end_lr"]),
                "dev_panel_gold_overall_nll_tok": float(leg["overall_nll"]),
                "dev_panel_gold_lanes_nll_tok": {
                    "open_swe_resolved": float(leg["open_swe_resolved"]),
                    "openthoughts3_gold": float(leg["openthoughts3_gold"]),
                    "research_taste_gold": float(leg["research_taste_gold"]),
                    "teichai_frontier_gold": float(leg["teichai_frontier_gold"]),
                },
                **feat,
            }
        )

    # BabyGoblin Direct vs A2 100M (raw + matched SFT + 2x2 BPD + Floodgates)
    # Verified from DataGoblin-babygoblin-a2-100m VERDICT.md & RESULTS_2X2.md
    babygoblin_100m = {
        "source_commit": "7b6c25a5332202ce22c7d2574de980617f6cc2c1",
        "N_phys": 999_352_320,
        "N_exec_non_embed": aleph_params["N_non_embed_exec_24visits"],
        "L_phys": 14,
        "L_exec": 24,
        "pretrain_positions": 100_000_000,
        "pretrain_context_len": 2048,
        "pretrain_optimizer": "adamw",
        "dev_panel_bytes_per_token_exact": 3_841_735 / 1_003_191,
        "gb_v5_dev8_bytes_per_token_exact": 29_555 / 8_755,
        "gb_v5_pub32_bytes_per_token_exact": 121_093 / 36_018,
        "wall_time_comparability": "contended_uncomparable_do_not_compare",
        "arms": {
            "direct_raw": {
                "lsa_word": "P1(A5B5)^2Y2D1",
                "recurrence_gap": 10,
                "dev_panel_nll_tok": 4.547087,
                "dev_panel_nats_per_byte": 1.187379,
                "code_tests_nats_per_byte": 0.688220,
                "informal_math_nats_per_byte": 1.468461,
                "scientific_papers_nats_per_byte": 1.239629,
                "gb_v5_dev8_nats_per_byte": 1.715609,
                "gb_v5_pub32_nats_per_byte": 1.712614,
                "specialist_16_acc": 0.0,
                "floodgates_paired_cos": 0.8113,
                "floodgates_mean_dir_cos": 0.7903,
                "core_eff_rank_k64": 35.08,
                "sum_core_abl_dnll": 0.6986,
                "degenerate_loop_rate": 10 / 32,
                "stage_a_grad_cos_research": 0.4745,
                "stage_a_grad_cos_retention": 0.4634,
            },
            "a2_raw": {
                "lsa_word": "P1A5^2B5^2Y2D1",
                "recurrence_gap": 5,
                "dev_panel_nll_tok": 4.542475,
                "dev_panel_nats_per_byte": 1.186175,
                "code_tests_nats_per_byte": 0.674221,
                "informal_math_nats_per_byte": 1.462154,
                "scientific_papers_nats_per_byte": 1.248692,
                "gb_v5_dev8_nats_per_byte": 1.718785,
                "gb_v5_pub32_nats_per_byte": 1.717478,
                "specialist_16_acc": 0.0,
                "floodgates_paired_cos": 0.9062,
                "floodgates_mean_dir_cos": 0.8963,
                "core_eff_rank_k64": 35.61,
                "sum_core_abl_dnll": 0.4648,
                "degenerate_loop_rate": 7 / 32,
                "stage_a_grad_cos_research": 0.6784,
                "stage_a_grad_cos_retention": 0.6825,
            },
            "direct_sft_uniform": {
                "sft_sup_tokens": 926_386,
                "sft_val_nll": 3.796022,
                "gb_v5_dev8_nats_per_byte": 1.589768,
                "gb_v5_pub32_nats_per_byte": 1.586825,
                "gb_v5_pub32_sft_drop_nats_per_byte": 1.586825 - 1.712614,
                "retention_guard_nats_per_byte": 1.643942,
                "gb_v5_task_success": 0.0,
                "floodgates_paired_cos": 0.7739,
                "floodgates_mean_dir_cos": 0.7155,
                "core_eff_rank_k64": 37.24,
                "sum_core_abl_dnll": 1.8999,
                "degenerate_loop_rate": 4 / 32,
            },
            "a2_sft_uniform": {
                "sft_sup_tokens": 926_386,
                "sft_val_nll": 3.791864,
                "gb_v5_dev8_nats_per_byte": 1.547145,
                "gb_v5_pub32_nats_per_byte": 1.546666,
                "gb_v5_pub32_sft_drop_nats_per_byte": 1.546666 - 1.717478,
                "retention_guard_nats_per_byte": 1.611386,
                "gb_v5_task_success": 0.0,
                "floodgates_paired_cos": 0.8956,
                "floodgates_mean_dir_cos": 0.8915,
                "core_eff_rank_k64": 37.78,
                "sum_core_abl_dnll": 1.6863,
                "degenerate_loop_rate": 1 / 32,
            },
            "bpd_2x2_summary": {
                "a2_vs_direct_bpd_gbv5_wins": "40/40 (8/0 dev8, 32/0 pub32)",
                "sft_val_interact_nats": -0.001573,
                "sft_val_interact_spec_nats": -0.002083,
                "a2_bpd_vs_shuffled_pub32_wins": "20/12",
                "direct_bpd_vs_shuffled_pub32_wins": "11/21",
                "adamw_invariance_realized_update_l2_match_pct": 0.005,
                "step47_early_reversal_note": "At 12.1M (step 47) A2 led GB-V5 pub32 21/11 (-0.001928 nats/B), then reversed to 15/17 at 100M raw before sweeping 40/40 post-SFT.",
            },
        },
    }

    # Optimizer geometry receipts (DG-MUON-TOURNAMENT-01 + DG-MUON-02G + TPU progression)
    optimizer_receipts = {
        "dg_muon_tournament_01": {
            "source_commit": "a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8",
            "anchor_positions": 2_662_564_864,
            "delta_positions": 1_048_576,
            "lr": 2.5e-4,
            "hardware": "RTX 5080 CUDA (single-machine, VRAMorama strict FIFO)",
            "dev_before_nll_tok": 2.585987,
            "arms": [
                {"name": "adamw", "dev_after": 2.575836, "delta_nll": -0.010151, "peak_rss_gib": 15.03, "wall_s": 555.7},
                {"name": "muon_vanilla", "dev_after": 2.569958, "delta_nll": -0.016029, "peak_rss_gib": 11.68, "wall_s": 561.4},
                {"name": "muon_prime_v012", "dev_after": 2.569000, "delta_nll": -0.016987, "peak_rss_gib": 11.68, "wall_s": 562.7},
                {"name": "muon_prime_fp32norm_bf16", "dev_after": 2.568976, "delta_nll": -0.017011, "peak_rss_gib": 11.68, "wall_s": 564.7},
            ],
            "prime_v012_vs_adamw_drop_ratio": round(0.016987 / 0.010151, 4),
            "rss_savings_gib": round(15.03 - 11.68, 2),
        },
        "dg_muon_02g_negative_schedule_sweep": {
            "source_commit": "a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8",
            "workload": "lag2_shift synthetic reserved orbits (6 confirmation seeds)",
            "incumbent_8x_loss": 0.072671,
            "default_fp16_6x_loss": 0.074811,
            "rms_matched_default_8x_loss": 0.078774,
            "paired_sign_flip_p_default": 0.671875,
            "paired_sign_flip_p_rms_matched": 0.890625,
            "verdict": "FAILED_NEGATIVE_BANKED",
        },
        "tpu_muon_measured_efficiency": tpu_muon,
        "het_diloco_controlled_replicates": {
            "round1_anchor_s48_nll": het_diloco["round_1"]["merge_eval"]["summary"]["anchor_shard48_nll"],
            "round1_serial_s50_nll": het_diloco["round_1"]["merge_eval"]["summary"]["serial_a100_s50_nll"],
            "round1_best_merge_alpha08_nll": het_diloco["round_1"]["merge_eval"]["summary"]["best_merge_nll"],
            "round1_merge_minus_serial_nll": het_diloco["round_1"]["merge_eval"]["summary"]["best_merge_minus_serial_s50"],
            "round1_cos_a100_vs_tpu_muon2d": het_diloco["round_1"]["merge_eval"]["geometry"]["muon_2d"]["cos_a100_vs_tpu"],
        },
    }

    # Context-length extension (2K -> 8K) + benign behavioral & retention receipts on Aleph-A-1B s104
    context_8k_receipts = {
        "parent_checkpoint": "aleph_a_1b_s104_native_bf16",
        "base_weights_sha256": "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3",
        "pretrain_context_len": 2048,
        "extended_context_len": 8192,
        "rope_theta": 1_000_000.0,
        "hardware": "NVIDIA H100 80GB HBM3",
        "arms": [
            {
                "arm": "parent_s104_2k_base",
                "seq_len": 2048,
                "sup_tokens_8k": 0,
                "lmcb_dev_exact": "0/48 (0.0%)",
                "mrmb_dev_act_ev_exact": "0/96 (0.0%, 93 parse fail)",
                "distill_bench_dev_exact": "0/64 (0.0%)",
                "metta_grammar_dev_acc": 0.0,
            },
            {
                "arm": "arm_a_pilot64_8k",
                "seq_len": 8192,
                "sup_tokens_8k": 4_184_554,
                "total_positions_8k": 8_388_608,
                "measured_wall_s_h100": 771.99,
                "measured_pos_per_s": 10866.2,
                "lmcb_dev_exact_rate": 11 / 48,
                "lmcb_confirm_exact_rate": 15 / 96,
                "lmcb_confirm_solvable": "6/72",
                "mrmb_dev_act_ev_exact_rate": 54 / 96,
                "distill_bench_dev_exact_rate": 8 / 64,
                "metta_grammar_dev_acc": 0.0,
            },
            {
                "arm": "arm_b_rebalanced_pilot64_8k",
                "seq_len": 8192,
                "sup_tokens_8k": 4_184_554,
                "total_positions_8k": 10_354_688,
                "lmcb_dev_exact_rate": 12 / 48,
                "lmcb_confirm_exact_rate": 24 / 96,
                "lmcb_confirm_solvable": "0/72 (abstention collapse: 24/24 abstain)",
                "mrmb_dev_act_ev_exact_rate": 87 / 96,
                "mrmb_confirm_act_ev_exact_rate": 37 / 64,
                "distill_bench_confirm_exact_rate": 9 / 128,
                "metta_grammar_dev_acc": 0.0,
            },
            {
                "arm": "m2_db_high_abs_low_8k",
                "seq_len": 8192,
                "sup_tokens_8k": 4_184_554,
                "total_positions_8k": 10_354_688,
                "lmcb_confirm_exact_rate": 25 / 96,
                "lmcb_confirm_solvable": "4/72 (21/24 abstain)",
                "mrmb_confirm_act_ev_exact_rate": 37 / 64,
                "distill_bench_confirm_exact_rate": 4 / 128,
            },
        ],
    }

    # Bet-LSA 3-seed damping inverse text/reasoning tradeoff (commit ab5089e2)
    bet_lsa_3seed = {
        "source_commit": "ab5089e2",
        "finding": "In all 3 seeds, damping moved text NLL (nats/B) and checked reasoning accuracy in opposite directions; lower language loss predicted WORSE checked reasoning.",
        "seeds": [
            {"seed": 1, "delta_text_nats_per_byte_pct": 0.114, "delta_checked_reasoning_pp": -1.302},
            {"seed": 2, "delta_text_nats_per_byte_pct": -1.109, "delta_checked_reasoning_pp": 0.781},
            {"seed": 3, "delta_text_nats_per_byte_pct": 2.118, "delta_checked_reasoning_pp": -0.130},
        ],
    }

    # Bet-2B architectural design pins (Bet/NESTED_LSA_BPD_TOURNAMENT.md)
    bet_architecture_candidates = {
        "bet_2b_proposed": {
            "N_phys": 1_996_089_344,
            "L_phys": 30,
            "L_exec_variants": [45, 56],
            "status": "design_spec_untrained",
        },
        "nested_metacoda_1b_candidate": {
            "lsa_word": "P1((A2)^2 B3 M1)^2 C7",
            "flattened_control_word": "P1 A2^4 B3^2 M1^2 C7",
            "L_phys": 14,
            "L_exec": 24,
            "N_phys": 999_352_320,
            "status": "preregistered_candidate",
        },
    }

    return {
        "schema": "dg.bet_scale_01.datagoblin_receipts.v1",
        "aleph_1b_param_accounting": aleph_params,
        "aleph_1b_canonical_trajectory": aleph_traj,
        "aleph_1b_prospective_legs_s83_s104": prospective_legs,
        "babygoblin_100m": babygoblin_100m,
        "optimizer_receipts": optimizer_receipts,
        "context_8k_receipts": context_8k_receipts,
        "bet_lsa_3seed_tradeoff": bet_lsa_3seed,
        "bet_architecture_candidates": bet_architecture_candidates,
    }


def build_unified_comparison_rows(
    prime: dict[str, Any], dg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Produce a single canonical comparison table spanning Prime + DataGoblin regimes."""
    rows: list[dict[str, Any]] = []

    # 1. Key Prime models (all 28 base models)
    for m in prime["models_28"]:
        rows.append(
            {
                "record_id": f"prime::{m['model'].lower().replace(' ', '_')}",
                "program": "Prime-INTELLECT-5-eval",
                "model": m["model"],
                "model_family": m["model_family"],
                "architecture_class": m["architecture_class"],
                "N_phys_B": m["N_phys_B"],
                "N_act_B": m["N_act_B"],
                "N_exec_eff_B": None if m["is_looped"] else m["N_act_B"],
                "L_phys": None,
                "L_exec": None,
                "lsa_word": None,
                "tokens_T": m["tokens_T"],
                "token_qualifier": m["token_qualifier"],
                "unique_vs_repeat": None,
                "optimizer": None,
                "context_len": m["eval_context_len"],
                "projected_proxy_flops": m["projected_flops_6_Nact_D"],
                "measured_compute": (
                    f"{m['measured_compute']['gpu_hours']:.0f} H100-h ({m['measured_compute']['goodput_pct']}% goodput)"
                    if m["measured_compute"]["gpu_hours"] is not None
                    else "UNKNOWN_UNDISCLOSED"
                ),
                "compute_basis": m["measured_compute"]["compute_status"],
                "eval_benchmark": "UncheatableEval_all + InternalCode_16K",
                "loss_nats_per_byte": m["uncheatable_eval_nats_per_byte"]["all"],
                "code_loss_nats_per_byte": m["uncheatable_eval_nats_per_byte"]["code"],
                "internal_code_nats_per_byte": m["internal_code_nats_per_byte"],
                "loss_nats_per_token": None,
                "benign_task_score": None,
                "post_sft_gain_nats_per_byte": None,
                "post_sft_retention": None,
                "unknown_fields_count": len(m["unknown_fields"]),
            }
        )

    # 2. Key DataGoblin milestones (strictly keeping measured vs projected & nats/B vs nats/tok separate!)
    ap = dg["aleph_1b_param_accounting"]
    n_phys_B = ap["N_phys_total"] / 1e9
    n_exec_B = ap["N_eff_total_24visits"] / 1e9
    bg = dg["babygoblin_100m"]["arms"]

    # BabyGoblin Direct 100M raw & SFT
    for key, label, sft_key in [
        ("direct_raw", "BabyGoblin-Direct-100M (P1(A5B5)^2Y2D1)", "direct_sft_uniform"),
        ("a2_raw", "BabyGoblin-A2-100M (P1A5^2B5^2Y2D1)", "a2_sft_uniform"),
    ]:
        arm = bg[key]
        sft = bg[sft_key]
        d_tok = 1e8
        proj_flops_exec = 6.0 * (ap["N_non_embed_exec_24visits"]) * d_tok
        rows.append(
            {
                "record_id": f"datagoblin::{key}",
                "program": "DataGoblin-BabyGoblin-100M",
                "model": label,
                "model_family": "Aleph-1B-Recurrent",
                "architecture_class": "weight_shared_recurrent_lsa",
                "N_phys_B": round(n_phys_B, 4),
                "N_act_B": round(n_phys_B, 4),
                "N_exec_eff_B": round(n_exec_B, 4),
                "L_phys": 14,
                "L_exec": 24,
                "lsa_word": arm["lsa_word"],
                "tokens_T": 0.0001,
                "token_qualifier": "exact_measured",
                "unique_vs_repeat": "1.0x unique (stage_100m)",
                "optimizer": "adamw",
                "context_len": 2048,
                "projected_proxy_flops": proj_flops_exec,
                "measured_compute": "TPU v5e-1 4.848h (Direct); mixed 5080/A100 contended (A2, do not compare wall)",
                "compute_basis": "measured_hardware_and_projected_6_Nexec_D",
                "eval_benchmark": "dev_panel (3.8295 B/tok) + GB-V5 pub32",
                "loss_nats_per_byte": arm["dev_panel_nats_per_byte"],
                "code_loss_nats_per_byte": arm["code_tests_nats_per_byte"],
                "internal_code_nats_per_byte": None,
                "loss_nats_per_token": arm["dev_panel_nll_tok"],
                "benign_task_score": "0/16 specialist_16, 0/40 GB-V5 (floor)",
                "post_sft_gain_nats_per_byte": round(sft["gb_v5_pub32_sft_drop_nats_per_byte"], 6),
                "post_sft_retention": f"zero forgetting; retention_guard={sft['retention_guard_nats_per_byte']} nats/B; loops={sft['degenerate_loop_rate']*100:.1f}%",
                "unknown_fields_count": 0,
            }
        )

    # Key Aleph-A-1B milestones (s18 AdamW end, s32 next6b shock, s82 Het DiLoCo peak, s91 A/B/A neg control, s104 11.31B final, 8K SFT)
    traj_by_sh = {r["shard_num"]: r for r in dg["aleph_1b_canonical_trajectory"]}
    for sh, label, comp_note in [
        (18, "Aleph-A-1B-s18 (2.66B AdamW anchor)", "TPU v5e-1 / H100 serial"),
        (32, "Aleph-A-1B-s32 (4.07B Muon + next6b shock)", "H100-80GB 24.3k pos/s"),
        (82, "Aleph-A-1B-s82 (9.09B Het DiLoCo personal-sieve peak)", "Het DiLoCo TPU v5e-1 (16.4 CU/sh) + G4/A100"),
        (91, "Aleph-A-1B-s91 (10.00B A/B/A neg-control end)", "Het DiLoCo TPU+GPU (0M personal sieve)"),
        (104, "Aleph-A-1B-s104 (11.31B anneal final)", "A100-80GB serial anneal to 2.5e-5"),
    ]:
        r = traj_by_sh[sh]
        proj_flops_exec = 6.0 * ap["N_non_embed_exec_24visits"] * r["positions"]
        rows.append(
            {
                "record_id": f"datagoblin::aleph_a_1b_s{sh}",
                "program": "DataGoblin-Aleph-A-1B",
                "model": label,
                "model_family": "Aleph-1B-Recurrent",
                "architecture_class": "weight_shared_recurrent_lsa",
                "N_phys_B": round(n_phys_B, 4),
                "N_act_B": round(n_phys_B, 4),
                "N_exec_eff_B": round(n_exec_B, 4),
                "L_phys": 14,
                "L_exec": 24,
                "lsa_word": "P1(A5B5)^2Y2D1",
                "tokens_T": round(r["positions"] / 1e12, 6),
                "token_qualifier": "exact_measured",
                "unique_vs_repeat": f"regime={r['stage']}; pers_frac={r['personal_sieve_frac']}",
                "optimizer": r["optimizer"],
                "context_len": 2048,
                "projected_proxy_flops": proj_flops_exec,
                "measured_compute": comp_note,
                "compute_basis": "measured_hardware_and_projected_6_Nexec_D",
                "eval_benchmark": "dev_panel_gold (262,144 pos, nats/tok only)",
                "loss_nats_per_byte": None,
                "code_loss_nats_per_byte": None,
                "internal_code_nats_per_byte": None,
                "loss_nats_per_token": r["dev_panel_gold_overall_nll_tok"],
                "benign_task_score": "0/48 LMCB, 0/96 MRMB, 0/64 DistillBench (base s104)" if sh == 104 else None,
                "post_sft_gain_nats_per_byte": None,
                "post_sft_retention": None,
                "unknown_fields_count": 1,  # dev_panel_gold exact UTF-8 byte count
            }
        )

    # Aleph-A-1B 8K context-extended SFT arm_a_pilot64_8k
    rows.append(
        {
            "record_id": "datagoblin::aleph_a_1b_s104_8k_pilot64_arma",
            "program": "DataGoblin-Aleph-8K-Context",
            "model": "Aleph-A-1B-s104 + 8K Pilot64 (Arm A)",
            "model_family": "Aleph-1B-Recurrent",
            "architecture_class": "weight_shared_recurrent_lsa",
            "N_phys_B": round(n_phys_B, 4),
            "N_act_B": round(n_phys_B, 4),
            "N_exec_eff_B": round(n_exec_B, 4),
            "L_phys": 14,
            "L_exec": 24,
            "lsa_word": "P1(A5B5)^2Y2D1",
            "tokens_T": round((11_309_384_704 + 8_388_608) / 1e12, 6),
            "token_qualifier": "exact_measured",
            "unique_vs_repeat": "8.39M 8K pos / 4.18M sup tokens (20.5% anchor replay)",
            "optimizer": "adamw_fp32_master",
            "context_len": 8192,
            "projected_proxy_flops": 6.0 * ap["N_non_embed_exec_24visits"] * (11_309_384_704 + 8_388_608),
            "measured_compute": "H100-80GB 771.99s (10,866 pos/s) for 8K stage",
            "compute_basis": "measured_hardware_and_projected_6_Nexec_D",
            "eval_benchmark": "Phase7 R2 behavioral (LMCB/MRMB/DistillBench/MeTTa)",
            "loss_nats_per_byte": None,
            "code_loss_nats_per_byte": None,
            "internal_code_nats_per_byte": None,
            "loss_nats_per_token": 1.5183,  # mean last-8 train NLL on 8K SFT
            "benign_task_score": "LMCB 15/96 confirm (6/72 solv); MRMB 54/96 dev; DistillBench 8/64 dev; MeTTa 0/40",
            "post_sft_gain_nats_per_byte": None,
            "post_sft_retention": "arm_b_rebalanced collapsed LMCB solvable 0/72 (24/24 abstain) despite MRMB 96/96 act_exact",
            "unknown_fields_count": 1,
        }
    )

    return rows


def main() -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    prime = build_prime_normalized()
    dg = build_datagoblin_receipts()
    comparison_rows = build_unified_comparison_rows(prime, dg)

    prime_path = OUT_DATA_DIR / "prime_intellect5_normalized.json"
    dg_path = OUT_DATA_DIR / "datagoblin_receipts_index.json"
    idx_path = OUT_DATA_DIR / "multidimensional_scaling_index.json"
    csv_path = OUT_DATA_DIR / "comparison_table.csv"

    prime_path.write_text(json.dumps(prime, indent=2), encoding="utf-8")
    dg_path.write_text(json.dumps(dg, indent=2), encoding="utf-8")

    unified = {
        "schema": "dg.bet_scale_01.multidimensional_scaling_index.v1",
        "unit_conversion_ln2": LN2,
        "summary_counts": {
            "prime_base_models": len(prime["models_28"]),
            "prime_independent_families": len({m["model_family"] for m in prime["models_28"]}),
            "prime_i5mini_raw_checkpoints": len(prime["intellect5_mini_raw_checkpoints_82"]),
            "prime_i5mini_ema_checkpoints": len(prime["intellect5_mini_ema_checkpoints_76"]),
            "aleph_1b_canonical_milestones": len(dg["aleph_1b_canonical_trajectory"]),
            "aleph_1b_prospective_legs": len(dg["aleph_1b_prospective_legs_s83_s104"]),
            "unified_comparison_rows": len(comparison_rows),
        },
        "comparison_table": comparison_rows,
    }
    idx_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    fieldnames = list(comparison_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(comparison_rows)

    # Update SOURCE_PINS.json with computed sha256s of committed artifacts
    pins_path = BASE_DIR / "SOURCE_PINS.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    pins["generated_artifact_sha256"] = {
        "prime_intellect5_snapshot.json": sha256_file(RAW_PRIME_PATH),
        "prime_intellect5_normalized.json": sha256_file(prime_path),
        "datagoblin_receipts_index.json": sha256_file(dg_path),
        "multidimensional_scaling_index.json": sha256_file(idx_path),
        "comparison_table.csv": sha256_file(csv_path),
    }
    pins_path.write_text(json.dumps(pins, indent=2), encoding="utf-8")

    print("Built scaling indices successfully:")
    print(" ", json.dumps(unified["summary_counts"], indent=2))


if __name__ == "__main__":
    main()
