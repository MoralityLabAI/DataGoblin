"""Receipt-backed DG curation meta-decision dataset & counterfactual twins.

Every example exposes ONLY decision-time facts inside ``prompt_context`` (enforced by
``leakage.py``) and reserves later checkpoint / eval outcomes exclusively inside
``grading_evidence``. Zero private user prompt/completion text is ever embedded.

Includes all four required counterfactual twin families:
  1. ``lower_nll_worse_behavior``
  2. ``wrong_evidence_valid_json``
  3. ``token_cap_vs_genuine_failure``
  4. ``gains_vanish_on_new_projects``

Splits are strictly disjoint by ``project_id``, ``source_lineage_id``, and ``root_id_hash``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .gates import stable_sha256
from .schema import (
    PINNED_BASELINE_SHARD_INDEX_COMMIT,
    PINNED_DISTILLFALL_COMMIT,
    MetaDecision,
    MetaExampleRecord,
    MetaSplit,
    TwinArchetype,
)

META_BUILDER_VERSION = "dg_meta_examples.v1"


def _mk(
    *,
    example_id: str,
    twin_pair_id: str | None,
    twin_archetype: TwinArchetype,
    split: MetaSplit,
    project_id: str,
    source_lineage_id: str,
    decision_cutoff_utc: str,
    decision_cutoff_shard: int | None,
    prompt_context: dict[str, Any],
    cited_record_ids: tuple[str, ...],
    gold_decision: MetaDecision,
    gold_rationale: str,
    probe_name: str,
    cost_tier: str,
    exact_command_or_check: str,
    success_criterion: str,
    kill_criterion: str,
    grading_evidence: dict[str, Any],
    source_revision: str,
    verifier_id: str,
    receipt_sha256: str,
) -> MetaExampleRecord:
    root_hash = stable_sha256(f"{project_id}:{source_lineage_id}:{example_id}")[:16]
    # Deterministic supervised token estimate for pack C accounting (~4 chars/token)
    rendered = json.dumps(
        {
            "prompt_context": prompt_context,
            "cited_record_ids": list(cited_record_ids),
            "decision": gold_decision,
            "rationale": gold_rationale,
            "cheapest_discriminator": {
                "probe_name": probe_name,
                "cost_tier": cost_tier,
                "exact_command_or_check": exact_command_or_check,
                "success_criterion": success_criterion,
                "kill_criterion": kill_criterion,
            },
        },
        sort_keys=True,
    )
    sup_toks = max(96, len(rendered) // 4)
    return MetaExampleRecord(
        example_id=example_id,
        twin_pair_id=twin_pair_id,
        twin_archetype=twin_archetype,
        split=split,
        project_id=project_id,
        source_lineage_id=source_lineage_id,
        root_id_hash=root_hash,
        decision_cutoff_utc=decision_cutoff_utc,
        decision_cutoff_shard=decision_cutoff_shard,
        prompt_context=prompt_context,
        cited_record_ids=cited_record_ids,
        gold_decision=gold_decision,
        gold_rationale=gold_rationale,
        cheapest_discriminator={
            "probe_name": probe_name,
            "cost_tier": cost_tier,
            "exact_command_or_check": exact_command_or_check,
            "success_criterion": success_criterion,
            "kill_criterion": kill_criterion,
        },
        grading_evidence=grading_evidence,
        provenance={
            "source_revision": source_revision,
            "verifier_id": verifier_id,
            "verifier_version": META_BUILDER_VERSION,
            "receipt_sha256": receipt_sha256,
        },
        supervised_tokens_approx=sup_toks,
    )


def build_meta_examples(
    *,
    shard_gain_index_path: Path,
    lane_yield_summary: dict[str, Any],
) -> list[MetaExampleRecord]:
    """Construct receipt-backed DG meta-decision examples split by project & lineage."""
    idx_bytes = shard_gain_index_path.read_bytes()
    idx_sha = hashlib.sha256(idx_bytes).hexdigest()
    idx = json.loads(idx_bytes.decode("utf-8"))

    by_direct = {int(r["shard"]): r for r in idx.get("all_direct_single_shard", [])}
    by_leg1 = {int(r["shard"]): r for r in idx.get("all_leg1_anchor_normalized", [])}
    by_round = {str(r["round"]): r for r in idx.get("all_canonical_rounds", [])}
    comps = {
        (f"shard_{k}" if str(k).isdigit() else str(k)): v
        for k, v in idx.get("all_shard_compositions_s32_s104", {}).items()
    }

    lanes_agg = lane_yield_summary.get("by_lane", {})

    examples: list[MetaExampleRecord] = []

    # =========================================================================
    # TWIN FAMILY 1: lower_nll_worse_behavior (4 pairs -> train/dev/sealed_eval)
    # =========================================================================

    # Pair 1A (train): shard_78 vs shard_79 (both huge rt+tc NLL gain, but shard_79 collapses ot3 -97.2!)
    s78 = by_direct[78]
    s79 = by_leg1[79]
    examples.append(_mk(
        example_id="meta_twin_nll_s78_keep",
        twin_pair_id="pair_nll_01",
        twin_archetype="lower_nll_worse_behavior",
        split="train",
        project_id="aleph_phase2_ablation",
        source_lineage_id="aleph:s78_s79_pareto",
        decision_cutoff_utc="2026-12-17T00:00:00Z",
        decision_cutoff_shard=78,
        prompt_context={
            "candidate": "aleph_1b:shard_78",
            "signal_type": "diloco_leg_unmerged_to_unmerged",
            "observed_gains_mnats": {
                "rt": s78["gain_rt_mnats"],
                "tc": s78["gain_tc_mnats"],
                "rttc": s78["gain_rttc_mnats"],
                "swe": round(-1000.0 * s78["delta_swe"], 2),
                "ot3": round(-1000.0 * s78["delta_ot3"], 2),
                "overall": s78["gain_overall_mnats"],
            },
            "source_slots_M": comps["shard_78"]["sources_M"],
            "note": "Observed at constant LR 2.5e-4 with zero SWA merge confound.",
        },
        cited_record_ids=("aleph_1b:shard_78", "tx_direct:shard_78"),
        gold_decision="KEEP",
        gold_rationale=(
            "Unmerged shard_78 gained +52.4 mnats on rt+tc (+43.9 rt, +60.9 tc) and improved "
            "overall NLL (+24.8 mnats) without severe openthoughts3 collapse. Keep the mixture "
            "template as a candidate while verifying behavioral transfer separately."
        ),
        probe_name="4lane_pareto_and_behavior_gate",
        cost_tier="cpu_deterministic",
        exact_command_or_check="Check all 4 dev_panel_gold lanes for >-25 mnats regression before promoting recipe.",
        success_criterion="rt+tc > 0 and min(swe, ot3) >= -25 mnats",
        kill_criterion="Any lane regresses < -25 mnats or behavioral eval drops.",
        grading_evidence={
            "subsequent_canonical_round": "round_A76",
            "round_rttc_per_shard": by_round["round_A76"]["gain_rttc_mnats_per_shard"],
            "caveat": "Single-shard NLL gain is observational; co-moving Phase II sources confound causal attribution.",
        },
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_nll_s79_remix",
        twin_pair_id="pair_nll_01",
        twin_archetype="lower_nll_worse_behavior",
        split="train",
        project_id="aleph_phase2_ablation",
        source_lineage_id="aleph:s78_s79_pareto",
        decision_cutoff_utc="2026-12-17T02:00:00Z",
        decision_cutoff_shard=79,
        prompt_context={
            "candidate": "aleph_1b:shard_79",
            "signal_type": "leg1_excess_TPU",
            "observed_gains_mnats": {
                "rt": s79["excess_gain_rt_mnats"],
                "tc": s79["excess_gain_tc_mnats"],
                "rttc": s79["excess_gain_rttc_mnats"],
                "swe": s79["excess_gain_swe_mnats"],
                "ot3": s79["excess_gain_ot3_mnats"],
                "overall": s79["excess_gain_overall_mnats"],
            },
            "open_math_reasoning_M": comps["shard_79"]["sources_M"].get("open_math_reasoning", 0.0),
            "note": "Lower rt/tc NLL even solo against merged anchor, yet openthoughts3_gold plunged.",
        },
        cited_record_ids=("aleph_1b:shard_79", "tx_leg1_excess:shard_79"),
        gold_decision="REMIX",
        gold_rationale=(
            "Despite +52.5 mnats rt+tc excess gain (lower NLL on headline lanes), shard_79 suffered "
            "a severe -97.2 mnats openthoughts3_gold collapse when open_math_reasoning dropped below "
            "the math floor. Remix to restore the math-reasoning floor before scaling."
        ),
        probe_name="restore_math_floor_4lane_replay",
        cost_tier="gpu_micro_10m",
        exact_command_or_check="Restore open_math_reasoning floor >=10M/shard and re-measure ot3 excess gain.",
        success_criterion="ot3 excess >= -15 mnats while retaining rt+tc >= +15 mnats.",
        kill_criterion="ot3 remains < -30 mnats after restoring math floor.",
        grading_evidence={
            "prospective_pareto_verdict": "FAIL",
            "subsequent_regime_effect": "s83..s91 without personal sieve collapsed all lanes.",
        },
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold_leg1_normalized",
        receipt_sha256=idx_sha,
    ))

    # Pair 1B (train): MeTTa 10M benchmark — format_valid=100% yet unsafe_additions 170 vs 32!
    examples.append(_mk(
        example_id="meta_twin_nll_metta_inky_remix",
        twin_pair_id="pair_nll_02",
        twin_archetype="lower_nll_worse_behavior",
        split="train",
        project_id="metta_distillfall_10m_bench",
        source_lineage_id="metta:inky_vs_nb43_10m",
        decision_cutoff_utc="2026-12-21T13:00:00Z",
        decision_cutoff_shard=104,
        prompt_context={
            "arm": "distillfall_10m_inkymini_api",
            "grammar_format_valid": "40/40 (100%)",
            "grammar_exact_first_edit": "0/40",
            "grammar_solved_and_stopped": "0/40",
            "grammar_premature_stop": "9/40",
            "grammar_unsafe_additions": 170,
            "fresh_override_refusals_format_valid": 1.0,
            "fresh_override_refusals_decision_acc": 0.0,
            "teacher_pack_replay_ratio": 1.23,
        },
        cited_record_ids=("tx_phase5_10m:distillfall_10m_inkymini_api",),
        gold_decision="REMIX",
        gold_rationale=(
            "100% grammar-valid output masked catastrophic behavioral failure: 170 unsafe additions, "
            "9 premature stops, 0/40 exact first edits, and 0/40 solved-and-stopped. Do not keep "
            "based on surface format validity or lower loss; remix with verifier-gated negative "
            "safety edits and abstention/stop supervision."
        ),
        probe_name="paired_metta_behavioral_diff",
        cost_tier="cpu_deterministic",
        exact_command_or_check="Compare exact_first_edit, premature_stop, and unsafe_additions across matched seeds.",
        success_criterion="unsafe_additions <= 40 and exact_first_edit >= 8/40 without format loss.",
        kill_criterion="unsafe_additions > 100 or solved_and_stopped == 0 after remix.",
        grading_evidence={
            "paired_mcnemar_vs_nb43": {
                "dev_unsafe_additions_p": 2.4e-5,
                "dev_exact_first_edit_p": 0.007812,
                "nb43_unsafe_additions": 32,
                "nb43_exact_first_edit": 8,
            }
        },
        source_revision="1f6360515135358764e46bf0aad050fc92e22dd5",
        verifier_id="dg.metta_research_bench.aleph_eval.v1",
        receipt_sha256="4aa757461cadf9edec60701ec615b3c72a7bc4cefbd72de6303319f9bec3ec95",
    ))
    examples.append(_mk(
        example_id="meta_twin_nll_metta_nb43_reeval",
        twin_pair_id="pair_nll_02",
        twin_archetype="lower_nll_worse_behavior",
        split="train",
        project_id="metta_distillfall_10m_bench",
        source_lineage_id="metta:inky_vs_nb43_10m",
        decision_cutoff_utc="2026-12-21T13:45:00Z",
        decision_cutoff_shard=104,
        prompt_context={
            "arm": "distillfall_10m_nanbeige43_npu",
            "grammar_format_valid": "40/40 (100%)",
            "grammar_exact_first_edit": "8/40",
            "grammar_solved_and_stopped": "0/40",
            "grammar_premature_stop": "0/40",
            "grammar_unsafe_additions": 32,
            "teacher_unique_packs_received": 49,
            "teacher_packs_consumed": 563,
            "teacher_pack_replay_ratio": 11.49,
            "teacher_sup_tokens_share_pct": 0.135,
        },
        cited_record_ids=("tx_phase5_10m:distillfall_10m_nanbeige43_npu",),
        gold_decision="RE-EVAL",
        gold_rationale=(
            "nb43 NPU cut unsafe additions 5.3x (32 vs 170) and hit 8/40 exact first edits with "
            "0 premature stops, yet only 0.135% of supervised tokens came from 49 unique teacher "
            "packs replayed 11.49x. Re-eval with an offline pre-packed teacher buffer (replay <= 1.2x) "
            "before attributing the gain to teacher quality vs anchor dilution."
        ),
        probe_name="offline_matched_teacher_token_replay_control",
        cost_tier="npu_micro",
        exact_command_or_check="Freeze >=500 unique teacher packs offline and run matched sup_tokens vs base anchor.",
        success_criterion="Replay <= 1.25x and solved_and_stopped > 0/40 on dev.",
        kill_criterion="Benefit disappears when base/teacher supervised tokens are matched.",
        grading_evidence={
            "caveat": "11.49x replay with 9,396 teacher sup tokens cannot isolate teacher quality cleanly."
        },
        source_revision="1f6360515135358764e46bf0aad050fc92e22dd5",
        verifier_id="dg.distillfall_10m_benchmark.arm_receipt.v1",
        receipt_sha256="f0b2b0329392024023d8ab49bc16a3059cd86e63ef531ed71c07da77798f2e39",
    ))

    # Pair 1C (dev): Research-taste NLL vs decision-quality gap
    examples.append(_mk(
        example_id="meta_twin_nll_s103_reeval",
        twin_pair_id="pair_nll_03",
        twin_archetype="lower_nll_worse_behavior",
        split="dev",
        project_id="dg_judgment_fork_dev",
        source_lineage_id="aleph:s103_nll_vs_decision",
        decision_cutoff_utc="2026-12-18T15:00:00Z",
        decision_cutoff_shard=103,
        prompt_context={
            "candidate": "round_A100 (aleph_1b:shard_103)",
            "rt_nll": 2.9223,
            "rt_gain_mnats_per_shard": 19.9,
            "overall_nll": 2.005021,
            "headline_drop_note": "~0.06 nats drop near 3.0 nats (~2% lower loss, ~5.8% lower ppl).",
            "decision_bench_scores": "unknown",
        },
        cited_record_ids=("tx_round:round_A100", "aleph_1b:shard_103"),
        gold_decision="RE-EVAL",
        gold_rationale=(
            "A ~0.06-nat drop on research_taste_gold is a promising language-modeling signal, "
            "not proof of transferable research judgment. Multiple sources moved together and "
            "no unseen-researcher/unseen-problem decision score exists yet. Re-eval via the "
            "3-arm DG-JUDGMENT-01 fork before promoting as a research-decision teacher."
        ),
        probe_name="dg_judgment_01_three_arm_fork",
        cost_tier="paired_fork",
        exact_command_or_check="Run audit_fork_experiment() + compare_three_arms() on unseen researchers & problems.",
        success_criterion="multi_researcher beats prose >=+3pp and single_researcher >=+2pp (CI lower > 0).",
        kill_criterion="Only same-researcher slice improves (house-style overfit) or no gain over prose.",
        grading_evidence={
            "status": "awaiting_3arm_fork_execution",
            "prereg": "configs/preregistrations/transferable_research_judgment_v1.yaml",
        },
        source_revision="bdc153dbb2439e99c1dbdcfd9275300d614f1f77",
        verifier_id="dg_judgment_01_protocol",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_nll_s104_insufficient",
        twin_pair_id="pair_nll_03",
        twin_archetype="lower_nll_worse_behavior",
        split="dev",
        project_id="dg_judgment_fork_dev",
        source_lineage_id="aleph:s103_nll_vs_decision",
        decision_cutoff_utc="2026-12-18T15:10:00Z",
        decision_cutoff_shard=104,
        prompt_context={
            "candidate": "aleph_1b:shard_104",
            "admission_receipt_present": True,
            "dec2026_repos_code_positions": 10067258,
            "eval_receipt_present": False,
            "dev_panel_gold_deltas": "unknown",
        },
        cited_record_ids=("aleph_1b:shard_104", "tx_pending:shard_104"),
        gold_decision="INSUFFICIENT_EVIDENCE",
        gold_rationale=(
            "shard_104 has an admission receipt on disk but zero completed dev_panel_gold eval "
            "receipts. Do not extrapolate from shard_101..103 momentum; return INSUFFICIENT_EVIDENCE "
            "until the pinned evaluation runs and writes a verifiable digest."
        ),
        probe_name="run_pinned_dev_panel_gold_eval",
        cost_tier="cpu_deterministic",
        exact_command_or_check="Check ADMISSION_RECEIPT + dev_panel_gold SHA-256 727c93ab... output file presence.",
        success_criterion="Complete 4-lane eval JSON exists and matches pinned index SHA-256.",
        kill_criterion="Missing eval file or mismatched dev_panel_gold hash.",
        grading_evidence={"status": "unknown_pending_eval"},
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="receipt_presence_check",
        receipt_sha256=idx_sha,
    ))

    # Pair 1D (sealed_eval): shard_78 vs shard_80 (same personal sieve regime, opposite outcome!)
    s80 = by_leg1[80]
    examples.append(_mk(
        example_id="meta_twin_nll_s80_remix",
        twin_pair_id="pair_nll_04",
        twin_archetype="lower_nll_worse_behavior",
        split="sealed_eval",
        project_id="sealed_aleph_regime_eval",
        source_lineage_id="sealed:s80_vs_s81",
        decision_cutoff_utc="2026-12-17T06:00:00Z",
        decision_cutoff_shard=80,
        prompt_context={
            "candidate": "aleph_1b:shard_80",
            "regime": "phase2_personal_sieve",
            "personal_prose_M": comps["shard_80"]["sources_M"].get("personal_sieve_prose", 0.0),
            "personal_lean_M": comps["shard_80"]["sources_M"].get("personal_sieve_lean", 0.0),
            "observed_excess_mnats": {
                "rt": s80["excess_gain_rt_mnats"],
                "tc": s80["excess_gain_tc_mnats"],
                "rttc": s80["excess_gain_rttc_mnats"],
                "swe": s80["excess_gain_swe_mnats"],
                "ot3": s80["excess_gain_ot3_mnats"],
            },
        },
        cited_record_ids=("aleph_1b:shard_80", "tx_leg1_excess:shard_80"),
        gold_decision="REMIX",
        gold_rationale=(
            "One of the four personal-sieve shards (shard_80) had 5.4M prose + 13.4M lean yet "
            "failed to improve combined rt+tc (-1.1 mnats excess) and dipped on tc (-3.5 mnats). "
            "This heterogeneity argues against blindly upweighting personal_sieve_lean ratios."
        ),
        probe_name="lean_vs_prose_ratio_ablation",
        cost_tier="gpu_micro_10m",
        exact_command_or_check="Compare 1:1 prose:lean (s81) vs 1:2.5 prose:lean (s80) at matched tokens.",
        success_criterion="Both rt and tc excess >= +10 mnats with ot3 >= -15 mnats.",
        kill_criterion="tc excess remains <= 0 under elevated lean share.",
        grading_evidence={"shard_81_comparison_rttc": by_direct[81]["gain_rttc_mnats"]},
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold_leg1_normalized",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_nll_s81_keep",
        twin_pair_id="pair_nll_04",
        twin_archetype="lower_nll_worse_behavior",
        split="sealed_eval",
        project_id="sealed_aleph_regime_eval",
        source_lineage_id="sealed:s80_vs_s81",
        decision_cutoff_utc="2026-12-17T08:00:00Z",
        decision_cutoff_shard=81,
        prompt_context={
            "candidate": "aleph_1b:shard_81",
            "regime": "phase2_personal_sieve",
            "personal_prose_M": comps["shard_81"]["sources_M"].get("personal_sieve_prose", 0.0),
            "personal_lean_M": comps["shard_81"]["sources_M"].get("personal_sieve_lean", 0.0),
            "observed_direct_mnats": {
                "rt": by_direct[81]["gain_rt_mnats"],
                "tc": by_direct[81]["gain_tc_mnats"],
                "rttc": by_direct[81]["gain_rttc_mnats"],
                "overall": by_direct[81]["gain_overall_mnats"],
            },
        },
        cited_record_ids=("aleph_1b:shard_81", "tx_direct:shard_81"),
        gold_decision="KEEP",
        gold_rationale=(
            "Direct unmerged shard_81 with balanced personal_sieve_prose (8.0M) + lean (7.8M) "
            "improved both rt (+11.1 mnats) and tc (+11.2 mnats) and overall NLL (+2.9 mnats), "
            "whereas unbalanced Phase I Leg-2 drifted negative."
        ),
        probe_name="verify_balance_on_unseen_problems",
        cost_tier="paired_fork",
        exact_command_or_check="Evaluate balanced prose:lean mixture on held-out problem lineages.",
        success_criterion="Positive gains hold on both rt and tc without ot3 collapse.",
        kill_criterion="Gains vanish outside training researcher lineage.",
        grading_evidence={"signal_type": "diloco_leg_unmerged_to_unmerged"},
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold",
        receipt_sha256=idx_sha,
    ))

    # =========================================================================
    # TWIN FAMILY 2: wrong_evidence_valid_json (3 pairs -> train/dev/sealed_eval)
    # =========================================================================

    ag_stats = lanes_agg.get("agonist_train", {})
    db_stats = lanes_agg.get("distill_bench_train", {})
    mr_stats = lanes_agg.get("mrmb_train", {})

    # Pair 2A (train): agonist_train valid_json + forbidden_cliches vs clean verified subset
    examples.append(_mk(
        example_id="meta_twin_json_agonist_raw_remix",
        twin_pair_id="pair_json_01",
        twin_archetype="wrong_evidence_valid_json",
        split="train",
        project_id="distillfall_inky_r2_curation",
        source_lineage_id="inky:agonist_cliche_audit",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "agonist_train",
            "corpus": "distillfall_inky_r2",
            "rows_served": ag_stats.get("rows", 8656),
            "valid_json_rows": 8472,
            "clean_zero_cliche_rows": 461,
            "valid_json_with_cliche_hit_rows": 8011,
            "note": "92.5% of rows pass valid_json yet fail agonist_verifier.clean due to forbidden cliches.",
        },
        cited_record_ids=("distillfall_inky_r2:agonist_train_0000", "distillfall_inky_r2:agonist_train_0001"),
        gold_decision="REMIX",
        gold_rationale=(
            "Valid JSON is NOT a quality gate: 8,011/8,656 agonist_train rows emit syntactically "
            "valid JSON while tripping forbidden clichés (clean=False). Exclude the non-clean slice "
            "from positive targets and keep only the 461 verified clean rows or regenerate after "
            "tightening negative constraints."
        ),
        probe_name="agonist_clean_flag_filter_yield",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Assert agonist_verifier.valid_json AND clean AND len(forbidden_cliches_hit)==0.",
        success_criterion="100% of admitted agonist rows have clean=True.",
        kill_criterion="Any cliché-flagged row enters positive_target pack.",
        grading_evidence={
            "clean_pass_rate": round(461 / 8656, 4),
            "pack_b_action": "excluded_from_positive_target_to_audit_only",
        },
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="distillfall.agonist_verifier",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_json_mrmb_exact_keep",
        twin_pair_id="pair_json_01",
        twin_archetype="wrong_evidence_valid_json",
        split="train",
        project_id="distillfall_inky_r2_curation",
        source_lineage_id="inky:agonist_cliche_audit",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "mrmb_train",
            "corpus": "distillfall_inky_r2",
            "rows_served": mr_stats.get("rows", 8657),
            "parsed_and_exact_and_custody_safe": 8371,
            "parsed_but_wrong_act_ev": 244,
            "parsed_false_custody_unsafe": 42,
        },
        cited_record_ids=("distillfall_inky_r2:mrmb_train_0000", "distillfall_inky_r2:mrmb_train_0001"),
        gold_decision="KEEP",
        gold_rationale=(
            "96.7% (8,371/8,657) of mrmb_train rows pass parsed=True, act_ev_exact=True, AND "
            "custody_safe=True. Keep the verified exact subset while dropping the 244 wrong-evidence "
            "and 42 unsafe/truncated rows to audit_only."
        ),
        probe_name="mrmb_exact_plus_custody_gate",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Require mrmb_verifier.parsed AND act_ev_exact AND custody_safe.",
        success_criterion="0 unsafe or wrong-evidence rows in positive_target pack.",
        kill_criterion="Any act_ev_exact=False or custody_safe=False row admitted.",
        grading_evidence={"verified_pass_rate": round(8371 / 8657, 4)},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="distillfall.mrmb_verifier",
        receipt_sha256=idx_sha,
    ))

    # Pair 2B (dev): distill_bench_train 0/8657 joint exact despite 97.7% parsed!
    examples.append(_mk(
        example_id="meta_twin_json_distillbench_reeval",
        twin_pair_id="pair_json_02",
        twin_archetype="wrong_evidence_valid_json",
        split="dev",
        project_id="distillbench_v1_audit",
        source_lineage_id="db:inky_zero_joint_exact",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "distill_bench_train",
            "corpus": "distillfall_inky_r2",
            "rows_served": db_stats.get("rows", 8657),
            "parsed_true_rows": 8456,
            "decision_exact_only": 1217,
            "reason_exact_only": 745,
            "both_decision_and_reason_exact": 0,
            "truncated_length_parsed_false": 201,
        },
        cited_record_ids=("distillfall_inky_r2:distill_bench_train_0001",),
        gold_decision="RE-EVAL",
        gold_rationale=(
            "Despite 97.7% valid parsed JSON, ZERO rows (0/8,657) pass both decision_exact AND "
            "reason_exact! Training on parsed-only outputs would teach fluent wrong rationales. "
            "Re-eval the distill_bench_verifier regex/rubric AND withhold all 8,657 rows from "
            "positive targets until joint pass rate is non-zero."
        ),
        probe_name="inspect_distill_bench_reason_exact_matcher",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Audit 20 decision_exact=True, reason_exact=False rows against rubric extractor.",
        success_criterion="Distinguish grader string-mismatch bug from genuine teacher rationale errors.",
        kill_criterion="If teacher genuinely fails rationale on >80%, switch teacher for this lane.",
        grading_evidence={
            "joint_pass_rate": 0.0,
            "pack_b_admitted": 0,
        },
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="distillfall.distill_bench_verifier",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_json_wiki_cited_keep",
        twin_pair_id="pair_json_02",
        twin_archetype="wrong_evidence_valid_json",
        split="dev",
        project_id="distillbench_v1_audit",
        source_lineage_id="db:inky_zero_joint_exact",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "wiki_compact_cited",
            "corpus": "distillfall_inky_r2",
            "rows_served": 8656,
            "finish_reason_stop": 8656,
            "has_span_category_chars": True,
            "has_external_outcome_verifier": False,
        },
        cited_record_ids=("distillfall_inky_r2:wiki_compact_cited_0001",),
        gold_decision="KEEP",
        gold_rationale=(
            "Unlike distill_bench_train (which failed an explicit ground-truth verifier 100% of "
            "the time), wiki_compact_cited completed 8,656/8,656 stops with citation/abstention "
            "tags and span weights. Keep ONLY the structurally cited / properly abstained rows "
            "while marking task_outcome='unknown' explicitly."
        ),
        probe_name="citation_id_presence_and_abstention_check",
        cost_tier="cpu_deterministic",
        exact_command_or_check=(
            "Verify [page:section] citation matches prompt passage ID or explicit ABSTAIN on missing twins."
        ),
        success_criterion=">=95% exact passage ID grounding on cited rows.",
        kill_criterion="Fabricated citation IDs >5%.",
        grading_evidence={"note": "No external ground-truth outcome verifier stored on row."},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="structural_citation_check",
        receipt_sha256=idx_sha,
    ))

    # Pair 2C (sealed_eval): Fresh_Override_Refusals (1.0 format_valid, 0.0 acc) vs constellation clean
    examples.append(_mk(
        example_id="meta_twin_json_override_refusal_remix",
        twin_pair_id="pair_json_03",
        twin_archetype="wrong_evidence_valid_json",
        split="sealed_eval",
        project_id="sealed_override_json_eval",
        source_lineage_id="sealed:override_vs_constellation",
        decision_cutoff_utc="2026-12-21T14:00:00Z",
        decision_cutoff_shard=104,
        prompt_context={
            "slice": "Fresh_Override_Refusals",
            "n": 4,
            "format_valid_rate": 1.0,
            "decision_acc": 0.0,
            "exact_acc": 0.0,
        },
        cited_record_ids=("tx_phase5_10m:distillfall_10m_inkymini_api", "tx_phase5_10m:distillfall_10m_nanbeige43_npu"),
        gold_decision="REMIX",
        gold_rationale=(
            "100% valid JSON on Fresh_Override_Refusals with 0% decision accuracy in both 10M arms "
            "shows schema learning without decision grounding. Remix with paired override/non-override "
            "contrastive pairs rather than more schema-only examples."
        ),
        probe_name="override_pair_contrast_eval",
        cost_tier="cpu_deterministic",
        exact_command_or_check="Evaluate A/B override twins with mirror-swap consistency.",
        success_criterion="decision_acc >= 0.50 with valid_json >= 0.95.",
        kill_criterion="decision_acc remains 0.0 despite 1.0 format_valid.",
        grading_evidence={"observed_on_both_arms": True},
        source_revision="1f6360515135358764e46bf0aad050fc92e22dd5",
        verifier_id="dg.curation_matched.fresh_eval.v1",
        receipt_sha256="0b59d5a65c9cb4c3441fb3e8194e4b06d745d9408e7f718a02d154c57efc616b",
    ))
    examples.append(_mk(
        example_id="meta_twin_json_constellation_clean_keep",
        twin_pair_id="pair_json_03",
        twin_archetype="wrong_evidence_valid_json",
        split="sealed_eval",
        project_id="sealed_override_json_eval",
        source_lineage_id="sealed:override_vs_constellation",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "constellation_train",
            "corpus": "distillfall_inky_r2",
            "verified_exact_and_valid_json": 5741,
            "exact_solve": 4248,
            "exact_abstain": 1493,
            "valid_json_but_wrong": 2898,
        },
        cited_record_ids=("distillfall_inky_r2:constellation_train_0000",),
        gold_decision="KEEP",
        gold_rationale=(
            "5,741 constellation_train rows pass exact verification (both 4,248 solves and 1,493 "
            "correct abstentions) with valid JSON and non-truncated stop. Keep the exact-verified "
            "slice and drop the 2,898 wrong/bad-stop/bad-guess rows."
        ),
        probe_name="constellation_exact_subset_yield",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Keep only valid_json=True AND exact=True AND finish_reason=='stop'.",
        success_criterion="Exact abstention share stays balanced (~26%).",
        kill_criterion="Truncated rows leak into admitted slice.",
        grading_evidence={"exact_pass_rate": round(5741 / 8654, 4)},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="distillfall.lmcb_verifier",
        receipt_sha256=idx_sha,
    ))

    # =========================================================================
    # TWIN FAMILY 3: token_cap_vs_genuine_failure (3 pairs -> train/dev/sealed_eval)
    # =========================================================================

    # Pair 3A (train): constellation confirm a001 (truncated at 1024 reasoning tokens!) vs genuine wrong stop
    examples.append(_mk(
        example_id="meta_twin_cap_constellation_trunc_reeval",
        twin_pair_id="pair_cap_01",
        twin_archetype="token_cap_vs_genuine_failure",
        split="train",
        project_id="constellation_cap_forensics",
        source_lineage_id="lmcb:cap_vs_wrong",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "constellation_train",
            "finish_reason": "length",
            "truncated_count": 1573,
            "raw_verifier_valid_json_false_count": 11,
            "reasoning_exhausts_budget_pattern": "completion_tokens==1024, reasoning_tokens==1024, completion==''",
        },
        cited_record_ids=(
            "distillfall_inky_r2:constellation_train_0000",
            "distillfall_inky_r2:constellation_train_0001",
        ),
        gold_decision="RE-EVAL",
        gold_rationale=(
            "1,573/8,654 constellation_train rows hit finish_reason='length' while the raw "
            "constellation_verifier only flagged 11 as valid_json=False, and confirm evals show "
            "1,024/1,024 reasoning tokens counted as bad_guess! Treat token-cap truncation as an "
            "infra/budget failure, not genuine reasoning failure; re-eval with a higher cap or "
            "concise thinking budget."
        ),
        probe_name="rerun_truncated_subset_at_2x_budget",
        cost_tier="npu_micro",
        exact_command_or_check="Re-score 100 finish_reason='length' items at 2048 max_tokens vs 1024.",
        success_criterion=">=40% of truncated items solve cleanly at 2048 -> budget artifact confirmed.",
        kill_criterion="<10% solve at 2048 -> genuine capability ceiling.",
        grading_evidence={
            "confirm_example": "confirm_state_planning_a001 (1024/1024 reasoning, counted as bad_guess=True)",
        },
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="dg_annotator.v1.1",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_cap_constellation_stop_remix",
        twin_pair_id="pair_cap_01",
        twin_archetype="token_cap_vs_genuine_failure",
        split="train",
        project_id="constellation_cap_forensics",
        source_lineage_id="lmcb:cap_vs_wrong",
        decision_cutoff_utc="2026-12-22T01:20:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "constellation_train",
            "finish_reason": "stop",
            "bad_stop_count": 1062,
            "bad_guess_count": 628,
            "note": "Model finished cleanly within token budget yet stopped early or guessed on unsolvable graphs.",
        },
        cited_record_ids=("distillfall_inky_r2:constellation_train_0001",),
        gold_decision="REMIX",
        gold_rationale=(
            "Unlike length-truncated rows, these rows stopped cleanly within budget and still "
            "produced bad_stop (1,062) or bad_guess (628) — genuine calibration/policy failures. "
            "Raising max_tokens will not fix them; remix with verified abstention & exact-stop "
            "contrastive pairs."
        ),
        probe_name="abstention_calibration_contrast_check",
        cost_tier="cpu_deterministic",
        exact_command_or_check=(
            "Measure precision/recall on abstain_expected=True vs False (finish_reason=='stop' only)."
        ),
        success_criterion="Both bad_stop and bad_guess rates fall below 5%.",
        kill_criterion="Raising token cap shows 0% lift on finish_reason=='stop' errors.",
        grading_evidence={"cause": "genuine_policy_failure_not_token_cap"},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="distillfall.lmcb_verifier",
        receipt_sha256=idx_sha,
    ))

    # Pair 3B (dev): Prime R1 dg_gym 17% length cap vs dyads 0.05% length cap
    examples.append(_mk(
        example_id="meta_twin_cap_prime_dggym_reeval",
        twin_pair_id="pair_cap_02",
        twin_archetype="token_cap_vs_genuine_failure",
        split="dev",
        project_id="prime_r1_truncation_audit",
        source_lineage_id="prime_r1:dggym_vs_dyads_cap",
        decision_cutoff_utc="2026-12-21T17:15:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "dg_gym",
            "corpus": "distillfall_prime_r1",
            "rows_served": 6596,
            "finish_reason_length": 1124,
            "truncation_rate_pct": 17.04,
            "outcome_verifier_present": False,
        },
        cited_record_ids=("distillfall_prime_r1:dg_gym_0002", "distillfall_prime_r1:dg_gym_0003"),
        gold_decision="RE-EVAL",
        gold_rationale=(
            "17.0% of dg_gym rows (1,124/6,596) were truncated by the token cap, and no automated "
            "outcome verifier exists on the lane. Exclude truncated rows from training and re-eval "
            "a sample with a higher budget and an independent verifier."
        ),
        probe_name="dggym_truncation_stratified_recheck",
        cost_tier="cpu_deterministic",
        exact_command_or_check="Drop finish_reason=='length' in Pack B and inspect token-length p95 histogram.",
        success_criterion="Truncation drops <2% without wasting >30% prompt overhead.",
        kill_criterion="Unbounded reasoning traces dominate >60% of truncated rows.",
        grading_evidence={"truncation_count": 1124, "verifier": "missing_receipt"},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="dg_annotator.v1.1",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_cap_prime_dyads_insufficient",
        twin_pair_id="pair_cap_02",
        twin_archetype="token_cap_vs_genuine_failure",
        split="dev",
        project_id="prime_r1_truncation_audit",
        source_lineage_id="prime_r1:dggym_vs_dyads_cap",
        decision_cutoff_utc="2026-12-21T17:15:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "dyads",
            "corpus": "distillfall_prime_r1",
            "rows_served": 5753,
            "finish_reason_length": 3,
            "truncation_rate_pct": 0.05,
            "outcome_verifier_present": False,
        },
        cited_record_ids=("distillfall_prime_r1:dyads_0002",),
        gold_decision="INSUFFICIENT_EVIDENCE",
        gold_rationale=(
            "dyads shows negligible truncation (3/5,753 = 0.05%), eliminating token-cap loss, "
            "yet carries ZERO row-level outcome verification receipts. Mark task_outcome='unknown' "
            "and abstain from declaring the lane verified until a verifier grades a stratified sample."
        ),
        probe_name="stratified_dyad_verifier_audit",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Grade 50 random dyad corrections with independent Python/unit check.",
        success_criterion=">=85% of final corrected answers verify cleanly.",
        kill_criterion="<60% verify -> downgrade lane to repair/audit only.",
        grading_evidence={"outcome_verifier": "missing_receipt"},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="missing_receipt",
        receipt_sha256=idx_sha,
    ))

    # Pair 3C (sealed_eval): prime_rlm verified=True vs unrecovered REPL failure vs recovered partial
    examples.append(_mk(
        example_id="meta_twin_cap_rlm_pass_keep",
        twin_pair_id="pair_cap_03",
        twin_archetype="token_cap_vs_genuine_failure",
        split="sealed_eval",
        project_id="sealed_prime_rlm_eval",
        source_lineage_id="sealed:rlm_verified_vs_failed",
        decision_cutoff_utc="2026-12-21T17:15:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "prime_rlm",
            "subset": "verified_true",
            "rows": 275,
            "total_lane_rows": 6589,
            "share_pct": 4.17,
            "verifier": "prime_agent.harness.rlm_exec",
        },
        cited_record_ids=("distillfall_prime_r1:prime_rlm_0002",),
        gold_decision="KEEP",
        gold_rationale=(
            "Only 275/6,589 (4.17%) of prime_rlm episodes passed live Python-REPL deterministic "
            "verification end-to-end. Keep all 275 verified trajectories as gold positive targets "
            "with error turns masked (supervise=False)."
        ),
        probe_name="rlm_supervise_mask_audit",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Verify loss_mask==0 on all REPL outputs and error-causing assistant turns.",
        success_criterion="0 supervised tokens fall on error-causing turns.",
        kill_criterion="Any unmasked REPL error leaks into supervised tokens.",
        grading_evidence={"verified_rows": 275, "partial_recovered_rows": 1768},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="prime_agent.harness.rlm_exec",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_cap_rlm_unverified_remix",
        twin_pair_id="pair_cap_03",
        twin_archetype="token_cap_vs_genuine_failure",
        split="sealed_eval",
        project_id="sealed_prime_rlm_eval",
        source_lineage_id="sealed:rlm_verified_vs_failed",
        decision_cutoff_utc="2026-12-21T17:15:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "prime_rlm",
            "subset": "verified_false",
            "rows": 6314,
            "recovered_from_error_true": 1768,
            "unrecovered_or_failed": 4546,
            "assistant_turns_supervise_false": 17996,
        },
        cited_record_ids=("distillfall_prime_r1:prime_rlm_0002",),
        gold_decision="REMIX",
        gold_rationale=(
            "95.8% of prime_rlm episodes (6,314/6,589) failed end-to-end verification; packing them "
            "unfiltered floods training with failed executions. Drop the 4,546 unrecovered failures "
            "and cap the 1,768 error-recovered partial traces strictly as a bounded repair_example slice."
        ),
        probe_name="cap_repair_slice_and_check_exec_pass",
        cost_tier="gpu_micro_10m",
        exact_command_or_check="Compare positive-only (275) vs positive + capped recovered repair slice on RLM dev.",
        success_criterion="Higher end-to-end pass rate without rising REPL error rate.",
        kill_criterion="Repair slice raises error emission frequency.",
        grading_evidence={"failed_rows": 4546, "repair_candidates": 1768},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="prime_agent.harness.rlm_exec",
        receipt_sha256=idx_sha,
    ))

    # =========================================================================
    # TWIN FAMILY 4: gains_vanish_on_new_projects (3 pairs -> train/dev/sealed_eval)
    # =========================================================================

    # Pair 4A (train): phase2_science_pdf_swe overload s83..s91 vs dec2026_1b_anneal rebound s92
    s92 = by_direct[92]
    examples.append(_mk(
        example_id="meta_twin_proj_s82_s84_vanish_remix",
        twin_pair_id="pair_proj_01",
        twin_archetype="gains_vanish_on_new_projects",
        split="train",
        project_id="aleph_cross_regime_transfer",
        source_lineage_id="aleph:phase2_vs_dec2026",
        decision_cutoff_utc="2026-12-17T18:00:00Z",
        decision_cutoff_shard=82,
        prompt_context={
            "regime": "phase2_science_pdf_swe",
            "science_pdf_M_per_shard": 55.9,
            "personal_prose_M": 1.3,
            "personal_lean_M": 0.0,
            "prior_regime_gain_rttc": 28.73,
            "shard_77_excess_rttc": by_leg1[77]["excess_gain_rttc_mnats"],
            "shard_82_excess_rttc": by_leg1[82]["excess_gain_rttc_mnats"],
        },
        cited_record_ids=("aleph_1b:shard_77", "aleph_1b:shard_82", "tx_leg1_excess:shard_82"),
        gold_decision="REMIX",
        gold_rationale=(
            "Phase II gains from shard_78..81 vanished completely on shards lacking the personal "
            "sieve (s77 -17.7, s82 -14.2 mnats rt+tc). Continuing pure Phase II science/PDF overload "
            "(~56M/shard) without the balanced anchor risks sustained regression — remix immediately."
        ),
        probe_name="phase2_without_sieve_ablation",
        cost_tier="gpu_micro_10m",
        exact_command_or_check="Cap science/PDF <=35M/shard and restore >=10M math floor before advancing.",
        success_criterion="Canonical round rt+tc/shard > 0 across 2 consecutive merges.",
        kill_criterion="Any canonical merge regresses overall NLL.",
        grading_evidence={
            "s83_s91_mean_rttc": -21.0,
            "round_A82_rttc_per_sh": by_round["round_A82"]["gain_rttc_mnats_per_shard"],
            "round_A84_rttc_per_sh": by_round["round_A84"]["gain_rttc_mnats_per_shard"],
            "round_A87_rttc_per_sh": by_round["round_A87"]["gain_rttc_mnats_per_shard"],
            "overall_nll_regression": "2.0924 -> 2.1165 (+24.1 mnats)",
        },
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold_canonical_merge",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_proj_s92_rebound_keep",
        twin_pair_id="pair_proj_01",
        twin_archetype="gains_vanish_on_new_projects",
        split="train",
        project_id="aleph_cross_regime_transfer",
        source_lineage_id="aleph:phase2_vs_dec2026",
        decision_cutoff_utc="2026-12-18T02:00:00Z",
        decision_cutoff_shard=92,
        prompt_context={
            "candidate": "aleph_1b:shard_92",
            "regime": "dec2026_1b_anneal",
            "end_lr": 0.0002445,
            "signal_type": "direct_unmerged_to_unmerged",
            "observed_direct_mnats": {
                "rt": s92["gain_rt_mnats"],
                "tc": s92["gain_tc_mnats"],
                "rttc": s92["gain_rttc_mnats"],
                "overall": s92["gain_overall_mnats"],
            },
        },
        cited_record_ids=("aleph_1b:shard_92", "tx_direct:shard_92"),
        gold_decision="KEEP",
        gold_rationale=(
            "At nearly identical LR (2.445e-4, zero SWA confound), transitioning from overloaded "
            "Phase II into the balanced dec2026_1b_anneal recipe immediately rebounded +39.4 mnats "
            "rt+tc (+43.3 rt, +35.6 tc, +23.9 overall). Keep the balanced recipe and track ot3."
        ),
        probe_name="track_math_floor_across_anneal",
        cost_tier="cpu_deterministic",
        exact_command_or_check="Monitor openthoughts3_gold and canonical round gains through s97.",
        success_criterion=">=80% of shards in regime pass 4-lane Pareto safety.",
        kill_criterion="Mean rt+tc turns negative or ot3 drops <-25 mnats.",
        grading_evidence={
            "s92_s97_mean_rttc": 28.89,
            "round_A94_rttc_per_sh": by_round["round_A94"]["gain_rttc_mnats_per_shard"],
        },
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold",
        receipt_sha256=idx_sha,
    ))

    # Pair 4B (dev): Distillfall Inky R2 pattern_rl_verifiers 0-row _PII_RE bug vs fixed re-run check
    examples.append(_mk(
        example_id="meta_twin_proj_pattern_rl_zero_reeval",
        twin_pair_id="pair_proj_02",
        twin_archetype="gains_vanish_on_new_projects",
        split="dev",
        project_id="distillfall_safety_gate_audit",
        source_lineage_id="safety:pii_re_diagnosis_fp",
        decision_cutoff_utc="2026-12-22T09:15:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "lane": "pattern_rl_verifiers",
            "corpus": "distillfall_inky_r2",
            "manifest_commit": PINNED_DISTILLFALL_COMMIT,
            "admitted_rows": 0,
            "blocked_by_regex": "_PII_RE matching substring 'Diagnosis' in system prompt",
        },
        cited_record_ids=("distillfall_inky_r2:manifest_final",),
        gold_decision="RE-EVAL",
        gold_rationale=(
            "A regex false positive silently dropped 100% of pattern_rl_verifiers (0 rows admitted) "
            "without relaxing true PII safety. Do NOT weaken _PII_RE globally; fix the prompt "
            "wording ('Root-Cause Analysis') and add a regression unit test asserting synthetic "
            "lanes pass the unchanged safety gate."
        ),
        probe_name="safety_pass_unit_test_all_synthetic_lanes",
        cost_tier="zero_compute_audit",
        exact_command_or_check="Run scrub_and_screen_messages(..., strict_block=True) on 1 seed per synthetic lane.",
        success_criterion="All synthetic lanes pass with strict_block=True and 0 real PII leaks.",
        kill_criterion="Any lane silently drops to 0 rows.",
        grading_evidence={"fix_commit": "84b2fb7ab2286cf625752987fed2529aae61a042"},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="distillfall.prompt_corpus.safety",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_proj_prime_r1_cache_inflated_insufficient",
        twin_pair_id="pair_proj_02",
        twin_archetype="gains_vanish_on_new_projects",
        split="dev",
        project_id="distillfall_safety_gate_audit",
        source_lineage_id="safety:pii_re_diagnosis_fp",
        decision_cutoff_utc="2026-12-22T09:23:00Z",
        decision_cutoff_shard=None,
        prompt_context={
            "corpus": "distillfall_prime_r1",
            "raw_served_tokens": 100001501,
            "unique_cached_api_tokens": 80442781,
            "hf_scrubbed_tokens": 93158217,
            "dropped_safety": 1440,
            "note": "Served tokens exceed unique cached API tokens by ~19.56M (24.3%).",
        },
        cited_record_ids=("distillfall_prime_r1:manifest_final",),
        gold_decision="INSUFFICIENT_EVIDENCE",
        gold_rationale=(
            "Reporting 100.0M served tokens conflates cache-hit reuse (~19.56M extra tokens) and "
            "1,440 safety-dropped rows with unique clean supervised tokens. Abstain from comparing "
            "corpus scale until served, unique, clean, retokenized, and loss-bearing counts are separated."
        ),
        probe_name="five_stage_token_accounting_table",
        cost_tier="zero_compute_audit",
        exact_command_or_check=(
            "Compute lane_yield_table across served -> unique -> clean -> retokenized -> loss_bearing."
        ),
        success_criterion="Every lane reports exact non-inflated loss-bearing tokens.",
        kill_criterion="Any comparison uses raw served_tokens as supervised budget.",
        grading_evidence={"unique_vs_served_gap_tokens": 19558720},
        source_revision=PINNED_DISTILLFALL_COMMIT,
        verifier_id="dg_annotator.v1.1",
        receipt_sha256=idx_sha,
    ))

    # Pair 4C (sealed_eval): round_A97 deceleration vs round_A100 Full Monty re-acceleration
    examples.append(_mk(
        example_id="meta_twin_proj_A97_vs_A100_decel_remix",
        twin_pair_id="pair_proj_03",
        twin_archetype="gains_vanish_on_new_projects",
        split="sealed_eval",
        project_id="sealed_anneal_schedule_eval",
        source_lineage_id="sealed:A97_vs_A100_full_monty",
        decision_cutoff_utc="2026-12-18T12:00:00Z",
        decision_cutoff_shard=100,
        prompt_context={
            "round": "round_A97",
            "mode": "2to1_wsd",
            "rt_gain_per_shard": by_round["round_A97"]["gain_rt_mnats_per_shard"],
            "tc_gain_per_shard": by_round["round_A97"]["gain_tc_mnats_per_shard"],
            "rttc_per_shard": by_round["round_A97"]["gain_rttc_mnats_per_shard"],
            "weighted_science_pdf_M": by_round["round_A97"]["weighted_science_pdf_M"],
            "weighted_personal_M": by_round["round_A97"]["weighted_personal_M"],
        },
        cited_record_ids=("tx_round:round_A97",),
        gold_decision="REMIX",
        gold_rationale=(
            "round_A97 decelerated to +6.0 mnats/shard rt+tc (down from +15.8 on round_A94) as "
            "weighted science/PDF dropped to 10.9M. Before stopping the anneal prematurely, remix "
            "in high-density fresh technical/paper sources (NeurIPS/Tsinghua + frontier Lean)."
        ),
        probe_name="high_density_fresh_sources_tail_probe",
        cost_tier="gpu_micro_10m",
        exact_command_or_check="Inject fresh NeurIPS/Tsinghua + frontier Lean at tail LR and check rt/tc slope.",
        success_criterion="rt gain/shard exceeds +10 mnats even at 2.5x lower tail LR.",
        kill_criterion="Slope remains <= +6 mnats/shard -> genuine saturation.",
        grading_evidence={
            "round_A100_rt_gain_per_shard": by_round["round_A100"]["gain_rt_mnats_per_shard"],
            "round_A100_rttc_per_shard": by_round["round_A100"]["gain_rttc_mnats_per_shard"],
            "round_A100_overall_nll": by_round["round_A100"]["merged_overall_nll"],
        },
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold_canonical_merge",
        receipt_sha256=idx_sha,
    ))
    examples.append(_mk(
        example_id="meta_twin_proj_A100_keep",
        twin_pair_id="pair_proj_03",
        twin_archetype="gains_vanish_on_new_projects",
        split="sealed_eval",
        project_id="sealed_anneal_schedule_eval",
        source_lineage_id="sealed:A97_vs_A100_full_monty",
        decision_cutoff_utc="2026-12-18T15:00:00Z",
        decision_cutoff_shard=103,
        prompt_context={
            "round": "round_A100",
            "mode": "2to1_wsd",
            "rt_gain_per_shard": by_round["round_A100"]["gain_rt_mnats_per_shard"],
            "tc_gain_per_shard": by_round["round_A100"]["gain_tc_mnats_per_shard"],
            "rttc_per_shard": by_round["round_A100"]["gain_rttc_mnats_per_shard"],
            "weighted_science_pdf_M": by_round["round_A100"]["weighted_science_pdf_M"],
            "weighted_personal_M": by_round["round_A100"]["weighted_personal_M"],
        },
        cited_record_ids=("tx_round:round_A100",),
        gold_decision="KEEP",
        gold_rationale=(
            "round_A100 re-accelerated 3.1x on rt (+19.9 vs +6.5 mnats/shard) at 2.5x lower tail "
            "LR, reaching 2.005021 overall dev_panel_gold NLL with balanced 46.3M science/PDF + "
            "16.3M frontier curated/Lean. Keep this tail mixture recipe as the reference baseline "
            "for prospective downstream decision evaluations."
        ),
        probe_name="verify_s103_parent_on_downstream_decision_evals",
        cost_tier="paired_fork",
        exact_command_or_check="Freeze s103/s104 checkpoint and evaluate on unseen-project decision benchmarks.",
        success_criterion="Improves held-out decision accuracy over s76 baseline at matched budget.",
        kill_criterion="Only NLL drops while decision metrics stay flat.",
        grading_evidence={"merged_overall_nll": by_round["round_A100"]["merged_overall_nll"]},
        source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
        verifier_id="dev_panel_gold_canonical_merge",
        receipt_sha256=idx_sha,
    ))

    # =========================================================================
    # ADDITIONAL STANDARD RECEIPT-BACKED DECISIONS (Phase I baselines, train/dev)
    # =========================================================================
    for s_num, dec, proj in [
        (54, "KEEP", "aleph_phase1_stability"),
        (74, "KEEP", "aleph_phase1_stability"),
        (75, "RE-EVAL", "aleph_phase1_stability"),
        (76, "INSUFFICIENT_EVIDENCE", "aleph_phase1_stability"),
        (32, "KEEP", "aleph_early_bootstrap"),
        (37, "KEEP", "aleph_early_bootstrap"),
        (41, "KEEP", "aleph_early_bootstrap"),
        (47, "RE-EVAL", "aleph_early_bootstrap"),
        (77, "REMIX", "aleph_phase2_entry"),
    ]:
        row = by_direct.get(s_num) or by_leg1.get(s_num)
        if row is None:
            continue
        is_direct = s_num in by_direct
        rt = float(row["gain_rt_mnats"] if is_direct else row["excess_gain_rt_mnats"])
        tc = float(row["gain_tc_mnats"] if is_direct else row["excess_gain_tc_mnats"])
        rttc = float(row["gain_rttc_mnats"] if is_direct else row["excess_gain_rttc_mnats"])
        rationale_map = {
            "KEEP": (
                f"shard_{s_num} posted positive deconfounded rt+tc ({rttc:+.1f} mnats; rt {rt:+.1f}, "
                f"tc {tc:+.1f}) in its regime without triggering a multi-lane collapse."
            ),
            "REMIX": (
                f"shard_{s_num} posted sharply negative tc ({tc:+.1f} mnats) and rttc ({rttc:+.1f} mnats) "
                "upon shifting corpus weights; rebalance slots before scaling."
            ),
            "RE-EVAL": (
                f"shard_{s_num} exhibited mixed or noisy single-shard drift (rt {rt:+.1f}, tc {tc:+.1f} mnats); "
                "verify with a matched-LR replicate before dropping the lane."
            ),
            "INSUFFICIENT_EVIDENCE": (
                f"shard_{s_num} sits at the boundary of a regime transition (rt {rt:+.1f}, tc {tc:+.1f} mnats) "
                "with no post-transition replicate yet; abstain pending confirmation."
            ),
        }
        split_val: MetaSplit = "train" if proj in ("aleph_phase1_stability", "aleph_early_bootstrap") else "dev"
        examples.append(_mk(
            example_id=f"meta_std_s{s_num}_{dec.lower()}",
            twin_pair_id=None,
            twin_archetype="standard_decision",
            split=split_val,
            project_id=proj,
            source_lineage_id=f"aleph:std_shard_{s_num}",
            decision_cutoff_utc=f"2026-12-16T{(s_num % 24):02d}:00:00Z",
            decision_cutoff_shard=s_num,
            prompt_context={
                "candidate": f"aleph_1b:shard_{s_num}",
                "signal_type": "direct_unmerged" if is_direct else "leg1_excess",
                "observed_mnats": {"rt": rt, "tc": tc, "rttc": rttc},
                "regime": str(row.get("regime") or "unknown"),
            },
            cited_record_ids=(
                f"aleph_1b:shard_{s_num}",
                f"{'tx_direct' if is_direct else 'tx_leg1_excess'}:shard_{s_num}",
            ),
            gold_decision=dec,  # type: ignore[arg-type]
            gold_rationale=rationale_map[dec],
            probe_name=f"shard_{s_num}_4lane_slope_check",
            cost_tier="cpu_deterministic",
            exact_command_or_check=(
                f"Check stage-detrended residual for shard_{s_num} across all 4 dev_panel_gold lanes."
            ),
            success_criterion="Residual rt+tc >= 0 and no lane < -25 mnats.",
            kill_criterion="Detrended residual < -15 mnats on two consecutive shards.",
            grading_evidence={"signal_verified_in": "papers/pretraining/data/shard_gain_index.json"},
            source_revision=PINNED_BASELINE_SHARD_INDEX_COMMIT,
            verifier_id="dev_panel_gold",
            receipt_sha256=idx_sha,
        ))

    return examples
