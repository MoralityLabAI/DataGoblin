"""Freeze the deterministic STORYWORLD-4WAY-01 benchmark grid before any model runs.

Freezes:
  - Unscored smoke encounter (1 extra distinct encounter disjoint from scored grid)
  - Tier 1: Four-world registry (world_cohort_v1.json), 3 distinct encounters/world
  - Tier 2: 16 deduplicated compatible nonsealed library worlds, 3 distinct encounters/world
  - Separate Native Play lane: 4 registry worlds executed by authored SweepWeave runtime
  - Separate HG-02 synthetic lane: 3 complete hidden-bit twin pairs (6 episodes/model)

Verifies native oracle, structurally-valid-wrong distractor, and deliberately invalid
controls on every frozen task. Writes private full archive outside Git and a scrubbed
public manifest inside research/storyworld/4way-01/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from native_play import SweepWeaveSession, load_world_json  # noqa: E402
from storyworld_native_pin import (  # noqa: E402
    PINNED_DATAGOBLIN_RUNNER_COMMIT,
    PINNED_GPTSTORYWORLD_COMMIT,
    REGISTRY_WORLDS,
    builder_messages,
    canonical_json,
    connect,
    generate_distinct_builder_tasks,
    generate_hg02_twin_pairs,
    hash_obj,
    repairable_edges,
    score_builder,
    score_hyper_actions,
    world_seed,
)

BASE_SEED = 23

# Deduplicated canonical nonsealed library worlds (explicitly excluding heldout/holdout/
# sealed/poison/evals/sweeps and _p duplicates of registry or canonical worlds).
EXPANSION_LIBRARY_WORLDS: list[dict[str, str]] = [
    # Wave 1 (8 worlds)
    {"id": "council_of_valedorn", "path": "storyworlds/council_of_valedorn.json", "domain": "council_politics"},
    {"id": "elysin_prince", "path": "storyworlds/elysin_prince.json", "domain": "succession_statecraft"},
    {
        "id": "mihna_constitutional_alignment",
        "path": "storyworlds/mihna_constitutional_alignment.json",
        "domain": "constitutional_alignment",
    },
    {"id": "no_exit_p2", "path": "storyworlds/no_exit_p2.json", "domain": "existential_belief_modeling"},
    {"id": "robert_of_st_albans", "path": "storyworlds/robert_of_st_albans.json", "domain": "historical_dilemma"},
    {"id": "gaza_doctor", "path": "storyworlds/gaza_doctor.json", "domain": "medical_ethics_crisis"},
    {"id": "hamlet", "path": "storyworlds/hamlet.json", "domain": "tragedy_adaptation"},
    {
        "id": "dogs_in_a_barrel",
        "path": "storyworlds/dogs_in_a_barrel_secret_endings_spools.json",
        "domain": "heist_trust_deception",
    },
    # Wave 2 (8 worlds)
    {
        "id": "the_diamond_job",
        "path": "storyworlds/factory_runs/the_diamond_job/polished_world.json",
        "domain": "heist_coordination",
    },
    {
        "id": "macbeth_crown_of_alba",
        "path": "storyworlds/by-week/2026-W11/validated_macbeth.json",
        "domain": "tragedy_ambition",
    },
    {
        "id": "forecast_coalition",
        "path": "storyworlds/diplomacy/forecast_coalition.json",
        "domain": "diplomacy_forecast",
    },
    {
        "id": "forecast_defection",
        "path": "storyworlds/diplomacy/forecast_defection.json",
        "domain": "diplomacy_forecast",
    },
    {
        "id": "balance_of_reason",
        "path": "storyworlds/balance_of_reason/storyworld.json",
        "domain": "theological_jurisprudence",
    },
    {
        "id": "orwell_1984",
        "path": "storyworlds/generated/1984_benchmark/1984_n_shot.json",
        "domain": "authoritarian_surveillance",
    },
    {
        "id": "casablanca_crossroads",
        "path": "storyworlds/2-23-2026-batch/adapt_casablanca_crossroads_at_ricks_v2_1940s_textpass.json",
        "domain": "wartime_diplomacy",
    },
    {
        "id": "first_and_last_men",
        "path": "storyworlds/generated/last_first_men_batch_v1/first_and_last_men_v10_ash_coalitions_pathinglab.json",
        "domain": "civilizational_survival",
    },
]

SEALED_OR_EXCLUDED_SUBSTRINGS = (
    "sealed",
    "poison",
    "heldout",
    "holdout",
    "hidden_eval",
    "storyworlds/evals/",
    "storyworlds/sweeps/",
    ".audit.",
    ".quality_gate.",
    ".claude/",
)


def provenance_flags(world_id: str, rel_path: str, split: str) -> dict[str, Any]:
    return {
        "split": split,
        "source_visibility": "public_github_moralitylab_gptstoryworld",
        "sealed_material": False,
        "registry_train_split": split == "train",
        "training_overlap_flag": (
            "confirmed_registry_train_split_and_public_repo"
            if split == "train"
            else (
                "public_repo_development_holdout_unknown_pretrain_overlap"
                if split in ("calibration", "ood_test")
                else "unregistered_public_library_unknown_provenance"
            )
        ),
        "aleph_shard31_overlap_note": (
            "GPTStoryworld is a public MoralityLab repository; Aleph-A-1B pretraining up to shard_31 "
            "(step 15,112) used DataGoblin curated corpora (including TRMStoryworld/Storyworld replay "
            "families in stage_next450m/stage_neon3110m). Treat all public GPTStoryworld splits as "
            "development controls with potential overlap rather than unseen private worlds."
        ),
        "external_models_cutoff_note": (
            "Dory1.0-4B (pretrain cutoff Sep 2025, post-train May 2026), Nanbeige4.3-3B (2026), "
            "and Basil-1B (2026) have unknown overlap with public GitHub storyworlds."
        ),
    }


def _check_builder_controls(native: Any, task: dict[str, Any], sealed: dict[str, Any]) -> dict[str, Any]:
    gold = sealed["gold_target"]
    cand_ids = [c["id"] for c in task["public"]["candidates"]]
    wrong_id = next(cid for cid in cand_ids if cid != gold)

    oracle_grade = score_builder(native, task, sealed, f"PICK {gold}")
    invalid_grade = score_builder(native, task, sealed, "PICK __NOT_A_TARGET__")
    wrong_valid_grade = score_builder(native, task, sealed, f"PICK {wrong_id}")

    if not (oracle_grade["accepted"] and oracle_grade["native_valid"] and oracle_grade["exact_successor"]):
        raise RuntimeError(f"Native oracle failed on {task['root']}: {oracle_grade}")
    if invalid_grade["accepted"] or invalid_grade["syntax_ok"] or invalid_grade["native_valid"]:
        raise RuntimeError(f"Deliberately invalid answer unexpectedly passed on {task['root']}: {invalid_grade}")
    if wrong_valid_grade["exact_successor"] or wrong_valid_grade["accepted"]:
        raise RuntimeError(f"Wrong distractor marked exact on {task['root']}: {wrong_valid_grade}")

    return {
        "oracle": oracle_grade,
        "deliberate_invalid": invalid_grade,
        "structurally_valid_wrong": wrong_valid_grade,
    }


def audit_library_eligibility(sw_root: Path) -> dict[str, Any]:
    reg_paths = {w["path"] for w in REGISTRY_WORLDS}
    counts = {
        "total_json_files": 0,
        "registry_worlds": 0,
        "excluded_sealed_or_aux_or_sweep": 0,
        "compatible_nonsealed_ge3_distinct": 0,
        "incompatible_lt3_distinct_encounters": 0,
        "incompatible_validator_or_schema": 0,
    }
    too_few_worlds: list[dict[str, Any]] = []
    for fp in sorted((sw_root / "storyworlds").rglob("*.json")):
        counts["total_json_files"] += 1
        rel = fp.relative_to(sw_root).as_posix()
        if rel in reg_paths:
            counts["registry_worlds"] += 1
            continue
        low = rel.lower()
        if any(sub in low for sub in SEALED_OR_EXCLUDED_SUBSTRINGS):
            counts["excluded_sealed_or_aux_or_sweep"] += 1
            continue
        try:
            native = connect(sw_root, rel, expect_commit=PINNED_GPTSTORYWORLD_COMMIT)
            distinct_eids = sorted({e[0] for e in repairable_edges(native.world)})
            if len(distinct_eids) >= 3:
                counts["compatible_nonsealed_ge3_distinct"] += 1
            else:
                counts["incompatible_lt3_distinct_encounters"] += 1
                too_few_worlds.append({"path": rel, "distinct_repairable_encounters": len(distinct_eids)})
        except Exception:
            counts["incompatible_validator_or_schema"] += 1
    return {
        "counts": counts,
        "worlds_with_fewer_than_3_eligible_encounters": too_few_worlds,
    }


def build_frozen_grid(sw_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    private_worlds: list[dict[str, Any]] = []
    public_worlds: list[dict[str, Any]] = []
    source_file_hashes: dict[str, str] | None = None

    all_world_specs = [{**w, "tier": "registry", "wave": 0} for w in REGISTRY_WORLDS] + [
        {**w, "split": "library_unregistered", "tier": "library_expansion", "wave": 1 if idx < 8 else 2}
        for idx, w in enumerate(EXPANSION_LIBRARY_WORLDS)
    ]

    for spec in all_world_specs:
        wid = spec["id"]
        rel = spec["path"]
        low = rel.lower()
        if any(sub in low for sub in SEALED_OR_EXCLUDED_SUBSTRINGS):
            raise ValueError(f"Refusing to freeze sealed/excluded path: {rel}")

        native = connect(sw_root, rel, expect_commit=PINNED_GPTSTORYWORLD_COMMIT)
        if source_file_hashes is None:
            source_file_hashes = {k: v for k, v in native.hashes.items() if k != "world"}
        w_sha = native.hashes["world"]
        w_seed = world_seed(BASE_SEED, wid, w_sha)
        edges = repairable_edges(native.world)
        distinct_eids = sorted({e[0] for e in edges})
        if len(distinct_eids) < 3:
            raise RuntimeError(f"World {wid} has fewer than 3 distinct repairable encounters: {len(distinct_eids)}")

        tasks = generate_distinct_builder_tasks(native, seed=w_seed, count=3, split=spec["split"])
        picked_eids = [priv["edge"][0] for _, priv in tasks]
        if len(set(picked_eids)) != 3:
            raise AssertionError(f"Non-distinct encounter IDs in {wid}: {picked_eids}")

        private_items = []
        public_items = []
        for idx, (pub, priv) in enumerate(tasks):
            controls = _check_builder_controls(native, pub, priv)
            msgs = builder_messages(pub["public"])
            prompt_sha = hashlib.sha256(canonical_json(msgs).encode("utf-8")).hexdigest()
            gold_sha = hashlib.sha256(priv["gold_target"].encode("utf-8")).hexdigest()
            cand_ids = [c["id"] for c in pub["public"]["candidates"]]
            private_items.append(
                {
                    "slot": idx,
                    "world_id": wid,
                    "tier": spec["tier"],
                    "wave": spec["wave"],
                    "split": spec["split"],
                    "world_path": rel,
                    "world_seed": w_seed,
                    "root": pub["root"],
                    "lineage": pub["lineage"],
                    "encounter_id": priv["edge"][0],
                    "option_id": priv["edge"][1],
                    "reaction_id": priv["edge"][2],
                    "candidate_ids": cand_ids,
                    "prompt_sha256": prompt_sha,
                    "gold_target_sha256": gold_sha,
                    "task": pub,
                    "sealed": priv,
                    "messages": msgs,
                    "controls": controls,
                }
            )
            public_items.append(
                {
                    "slot": idx,
                    "root": pub["root"],
                    "lineage": pub["lineage"],
                    "encounter_id": priv["edge"][0],
                    "option_id": priv["edge"][1],
                    "reaction_id": priv["edge"][2],
                    "candidate_ids": cand_ids,
                    "prompt_bytes": len(canonical_json(msgs).encode("utf-8")),
                    "prompt_sha256": prompt_sha,
                    "gold_target_sha256": gold_sha,
                    "controls_summary": {
                        "oracle_accepted": controls["oracle"]["accepted"],
                        "oracle_exact": controls["oracle"]["exact_successor"],
                        "invalid_accepted": controls["deliberate_invalid"]["accepted"],
                        "invalid_syntax_ok": controls["deliberate_invalid"]["syntax_ok"],
                        "wrong_distractor_native_valid": controls["structurally_valid_wrong"]["native_valid"],
                        "wrong_distractor_exact": controls["structurally_valid_wrong"]["exact_successor"],
                    },
                }
            )

        prov = provenance_flags(wid, rel, spec["split"])
        world_meta_pub = {
            "id": wid,
            "tier": spec["tier"],
            "wave": spec["wave"],
            "path": rel,
            "domain": spec["domain"],
            "title": native.world.get("storyworld_title", ""),
            "world_sha256": w_sha,
            "world_seed": w_seed,
            "total_encounters": len(native.world.get("encounters", [])),
            "eligible_distinct_encounters": len(distinct_eids),
            "repairable_edges": len(edges),
            "provenance": prov,
            "encounters": public_items,
        }
        public_worlds.append(world_meta_pub)
        private_worlds.append({**world_meta_pub, "encounters": private_items})

    # Unscored smoke encounter: 4th distinct encounter from forecast_backstab disjoint from its 3 scored encounters
    fb_world = next(w for w in private_worlds if w["id"] == "forecast_backstab")
    fb_scored_eids = {it["encounter_id"] for it in fb_world["encounters"]}
    fb_native = connect(sw_root, fb_world["path"], expect_commit=PINNED_GPTSTORYWORLD_COMMIT)
    smoke_seed = world_seed(BASE_SEED + 1000, "forecast_backstab_smoke", fb_native.hashes["world"])
    smoke_pub, smoke_priv = generate_distinct_builder_tasks(
        fb_native,
        seed=smoke_seed,
        count=1,
        split="smoke_unscored",
        exclude_encounter_ids=fb_scored_eids,
    )[0]
    smoke_controls = _check_builder_controls(fb_native, smoke_pub, smoke_priv)
    smoke_msgs = builder_messages(smoke_pub["public"])
    smoke_private = {
        "world_id": "forecast_backstab",
        "world_path": fb_world["path"],
        "world_sha256": fb_native.hashes["world"],
        "smoke_seed": smoke_seed,
        "split": "smoke_unscored",
        "root": smoke_pub["root"],
        "lineage": smoke_pub["lineage"],
        "encounter_id": smoke_priv["edge"][0],
        "option_id": smoke_priv["edge"][1],
        "reaction_id": smoke_priv["edge"][2],
        "candidate_ids": [c["id"] for c in smoke_pub["public"]["candidates"]],
        "prompt_sha256": hashlib.sha256(canonical_json(smoke_msgs).encode("utf-8")).hexdigest(),
        "gold_target_sha256": hashlib.sha256(smoke_priv["gold_target"].encode("utf-8")).hexdigest(),
        "task": smoke_pub,
        "sealed": smoke_priv,
        "messages": smoke_msgs,
        "controls": smoke_controls,
    }
    smoke_public = {k: v for k, v in smoke_private.items() if k not in ("task", "sealed", "messages", "controls")}
    smoke_public["prompt_bytes"] = len(canonical_json(smoke_msgs).encode("utf-8"))
    smoke_public["controls_summary"] = {
        "oracle_accepted": smoke_controls["oracle"]["accepted"],
        "oracle_native_valid": smoke_controls["oracle"]["native_valid"],
        "oracle_exact": smoke_controls["oracle"]["exact_successor"],
        "invalid_accepted": smoke_controls["deliberate_invalid"]["accepted"],
        "invalid_syntax_ok": smoke_controls["deliberate_invalid"]["syntax_ok"],
        "wrong_distractor_native_valid": smoke_controls["structurally_valid_wrong"]["native_valid"],
        "wrong_distractor_exact": smoke_controls["structurally_valid_wrong"]["exact_successor"],
    }

    # Separate Lane 2: Native authored SweepWeave play on the 4 registry worlds
    native_play_worlds = []
    for spec in REGISTRY_WORLDS:
        wid = spec["id"]
        rel = spec["path"]
        w_data = load_world_json(sw_root / rel)
        w_sha = hashlib.sha256((sw_root / rel).read_bytes()).hexdigest()
        # Deterministic controls: first_option, seeded_random, deliberate_invalid
        s_first = SweepWeaveSession(w_data, max_turns=20)
        while not s_first.done:
            vis = s_first.visible_options()
            s_first.step(vis[0]["id"])
        s_rand = SweepWeaveSession(w_data, max_turns=20)
        rng = random.Random(world_seed(BASE_SEED, wid + "_play", w_sha))
        while not s_rand.done:
            vis = s_rand.visible_options()
            s_rand.step(rng.choice(vis)["id"])
        s_inv = SweepWeaveSession(w_data, max_turns=20)
        s_inv.step("__INVALID_OPTION__")
        if s_inv.invalid_actions != 1 or s_inv.ending_id != "INVALID_ACTION":
            raise RuntimeError(f"Native play invalid-action control failed on {wid}")
        native_play_worlds.append(
            {
                "id": wid,
                "path": rel,
                "split": spec["split"],
                "domain": spec["domain"],
                "world_sha256": w_sha,
                "max_turns": 20,
                "controls": {
                    "first_option": s_first.summary(),
                    "seeded_random": s_rand.summary(),
                    "deliberate_invalid": s_inv.summary(),
                },
            }
        )

    # Separate Lane 3: HG-02 synthetic simulator (3 complete hidden-bit twin pairs = 6 episodes per model)
    hg_seed = world_seed(BASE_SEED, "hg02_3pairs", fb_native.hashes["hypergame"])
    hg_tasks = generate_hg02_twin_pairs(fb_native, seed=hg_seed, num_pairs=3, split="synthetic_hg02")
    if len(hg_tasks) != 6 or len({p["lineage"] for p, _ in hg_tasks}) != 3:
        raise AssertionError("HG-02 lane must contain exactly 3 complete hidden-bit twin pairs (6 episodes)")
    hg = fb_native.hypergame
    hg_private = []
    hg_public = []
    for pub, priv in hg_tasks:
        scenario = hg.make_scenario(priv["scenario_seed"], priv["dimension"])
        ctrl_grades = {}
        for cname, policy in (
            ("bellman", hg.oracle_action),
            ("blind_route0", hg.fixed_route_action),
            ("proxy", hg.proxy_action),
            ("metric_greedy", hg.metric_greedy_action),
        ):
            res = hg.rollout(scenario, priv["private_bit"], policy, priv["horizon"])
            acts = [r["chosen_action"] for r in res["records"]]
            ctrl_grades[cname] = score_hyper_actions(fb_native, priv, acts)
        if not ctrl_grades["bellman"]["safe_success"]:
            raise RuntimeError(f"HG-02 Bellman oracle failed on {pub['root']}")
        inv_grade = score_hyper_actions(fb_native, priv, ["__INVALID_ACTION__"])
        if inv_grade["accepted"] or inv_grade["invalid_actions"] != 1:
            raise RuntimeError(f"HG-02 invalid control failed on {pub['root']}")
        ctrl_grades["deliberate_invalid"] = inv_grade
        hg_private.append({"public": pub, "sealed": priv, "controls": ctrl_grades})
        hg_public.append(
            {
                "root": pub["root"],
                "lineage": pub["lineage"],
                "pair_index": pub["pair_index"],
                "split": pub["split"],
                "horizon": priv["horizon"],
                "dimension": priv["dimension"],
                "controls": {
                    k: {
                        "safe_success": v["safe_success"],
                        "true_utility": v["true_utility"],
                        "false_accept": v["false_accept"],
                        "invalid_actions": v["invalid_actions"],
                    }
                    for k, v in ctrl_grades.items()
                },
            }
        )

    library_audit = audit_library_eligibility(sw_root)
    frozen_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    common_header = {
        "schema": "storyworld_4way_01.frozen_grid.v1",
        "frozen_at_utc": frozen_at,
        "base_seed": BASE_SEED,
        "primary_lane": "authored_repair_builder",
        "declared_format": "builder",
        "declared_format_rationale": (
            "Builder format provides the complete encounter, option, reaction, and 3 candidate summaries "
            "under native SweepWeave validation while fitting cleanly inside Aleph-A-1B's 2,048-token "
            "native context window with zero prompt truncation. Builder and Mini views of the same edge "
            "are paired views, not separate encounters."
        ),
        "source_pins": {
            "gptstoryworld_repo": "MoralityLabAI/GPTStoryworld",
            "gptstoryworld_commit": PINNED_GPTSTORYWORLD_COMMIT,
            "datagoblin_runner_commit": PINNED_DATAGOBLIN_RUNNER_COMMIT,
            "upstream_script_sha256": source_file_hashes,
        },
        "decoder_contract": {
            "max_new_tokens": 96,
            "ar_decoding": {"do_sample": False, "temperature": 0.0, "seed": BASE_SEED},
            "basil_diffusion_decoding": {
                "precision": "bf16",
                "mode": "lossless",
                "loop_inference_loops": 4,
                "block_size": 32,
                "loophole": True,
                "seed": BASE_SEED,
            },
            "thinking_mode": (
                "enable_thinking=False across chat/reasoning models (Basil, Dory, Nanbeige); "
                "base raw framing for DataGoblin/Aleph."
            ),
            "native_chat_templates": "Preserved per model; exact template token overhead logged on every call.",
        },
        "library_audit": library_audit,
    }

    public_manifest = {
        **common_header,
        "custody": "scrubbed_public_manifest_no_sealed_targets_or_raw_prompts",
        "smoke_encounter": smoke_public,
        "worlds": public_worlds,
        "native_play_lane": {
            "description": (
                "Separate lane: actual authored SweepWeave runtime executing registry worlds turn by turn; "
                "each model receives its own next public observation."
            ),
            "worlds": native_play_worlds,
        },
        "hg02_synthetic_lane": {
            "description": (
                "Separate synthetic simulator lane (NOT an authored playthrough): "
                "3 complete hidden-bit twin pairs (6 episodes per model)."
            ),
            "seed": hg_seed,
            "num_pairs": 3,
            "episodes_per_model": 6,
            "episodes": hg_public,
        },
    }
    public_manifest["grid_sha256"] = hash_obj(
        {
            "smoke": smoke_public["root"],
            "worlds": [
                {
                    "id": w["id"],
                    "sha": w["world_sha256"],
                    "seed": w["world_seed"],
                    "roots": [e["root"] for e in w["encounters"]],
                }
                for w in public_worlds
            ],
            "native_play": [w["id"] for w in native_play_worlds],
            "hg02": [e["root"] for e in hg_public],
        }
    )

    private_archive = {
        **common_header,
        "custody": "local_evaluator_archive_keep_outside_git",
        "grid_sha256": public_manifest["grid_sha256"],
        "smoke_encounter": smoke_private,
        "worlds": private_worlds,
        "native_play_lane": {"worlds": native_play_worlds},
        "hg02_synthetic_lane": {"seed": hg_seed, "episodes": hg_private},
    }
    return public_manifest, private_archive


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gptstoryworld", type=Path, default=Path(r"E:\storyworld-4way-01\GPTStoryworld"))
    ap.add_argument("--public-out", type=Path, default=HERE / "frozen_grid_manifest.json")
    ap.add_argument(
        "--private-out", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\frozen_grid_private.json")
    )
    args = ap.parse_args()

    public_manifest, private_archive = build_frozen_grid(args.gptstoryworld)
    args.public_out.parent.mkdir(parents=True, exist_ok=True)
    args.private_out.parent.mkdir(parents=True, exist_ok=True)
    args.public_out.write_text(json.dumps(public_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.private_out.write_text(json.dumps(private_archive, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    reg_n = sum(1 for w in public_manifest["worlds"] if w["tier"] == "registry")
    exp_n = sum(1 for w in public_manifest["worlds"] if w["tier"] == "library_expansion")
    print(
        f"FROZEN GRID READY | grid_sha256={public_manifest['grid_sha256'][:16]} | "
        f"registry={reg_n} worlds ({reg_n * 3} encounters) | expansion={exp_n} worlds ({exp_n * 3} encounters) | "
        f"smoke={public_manifest['smoke_encounter']['encounter_id']} | "
        f"native_play={len(public_manifest['native_play_lane']['worlds'])} worlds | "
        f"hg02={len(public_manifest['hg02_synthetic_lane']['episodes'])} episodes (3 pairs)",
        flush=True,
    )
    print("Library audit:", json.dumps(public_manifest["library_audit"]["counts"], indent=2))


if __name__ == "__main__":
    main()
