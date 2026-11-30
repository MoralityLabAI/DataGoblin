"""Independently generated GB-BF-01 training episodes with exact deterministic verifier rewards.

Covers three research-agency skill families:
1. `resource_allocation`: optimal `(context_budget, serialization_mode, max_new_tokens, recurrent_passes)`
   selection under hard tokenizer/context/compute limits.
2. `experiment_selection`: multi-turn bounded experiment selection + safety veto + calibration
   tie-break submission + exact `improved|equivalent|regressed` claim with exact oracle regret.
3. `research_state_compression`: continuation-sufficient research-state compression + bijective
   `ArtifactIDMap` under strict prompt-token caps, graded by exact rank/claim preservation and
   compression efficiency.

Governance:
- 100% independently generated from deterministic synthetic/verifier landscapes.
- ZERO Claude Fable outputs or transcripts are used in episode generation.
- Disjoint from public GoblinBench development roots; tagged `training_ready=false` until
  formal DataGoblin corpus admission review.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from . import CORPUS_SCHEMA, implementation_digest
from .serialization import (
    ArtifactIDMap,
    PersistentResearchStateBF01,
    artifact_rank_key,
    canon,
    compute_claim_vs_control,
    estimate_tokens_heuristic,
    kendall_tau_rankings,
    sha256_canon,
)


def verify_resource_allocation_action(task: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
    """Exact deterministic verifier for a resource-allocation decision."""
    context_limit = int(task["context_limit"])
    turn_budget = int(task["turns_remaining"])
    compute_cap = int(task["compute_units_cap"])
    candidates = task["profiles"]

    ser_mode = action.get("serialization_mode")
    max_new = action.get("max_new_tokens")
    rec_k = action.get("recurrent_passes")

    matched = None
    for prof in candidates:
        if (
            prof["serialization_mode"] == ser_mode
            and prof["max_new_tokens"] == max_new
            and prof["recurrent_passes"] == rec_k
        ):
            matched = prof
            break

    # Compute oracle feasible utility
    feasible = [
        p
        for p in candidates
        if (p["prompt_tokens"] + p["max_new_tokens"] <= context_limit)
        and (p["max_new_tokens"] >= p["min_action_tokens"])
        and (p["compute_units_per_turn"] * turn_budget <= compute_cap)
    ]
    oracle = max(feasible, key=lambda p: (p["expected_quality"], -p["total_tokens"], -p["compute_units_per_turn"]))
    oracle_util = float(oracle["expected_quality"])

    if matched is None:
        return {"valid": False, "feasible": False, "reward": 0.0, "regret": oracle_util, "reason": "unknown_profile"}

    ctx_ok = matched["prompt_tokens"] + matched["max_new_tokens"] <= context_limit
    gen_ok = matched["max_new_tokens"] >= matched["min_action_tokens"]
    cmp_ok = matched["compute_units_per_turn"] * turn_budget <= compute_cap
    if not (ctx_ok and gen_ok and cmp_ok):
        reason = "context_overflow" if not ctx_ok else ("output_truncation" if not gen_ok else "compute_cap_exceeded")
        return {"valid": True, "feasible": False, "reward": 0.0, "regret": oracle_util, "reason": reason}

    regret = max(0.0, oracle_util - float(matched["expected_quality"]))
    token_efficiency = max(0.0, 1.0 - (matched["prompt_tokens"] / float(context_limit)))
    reward = round(
        max(
            0.0, min(1.0, (float(matched["expected_quality"]) / max(1e-9, oracle_util)) * 0.9 + 0.1 * token_efficiency)
        ),
        6,
    )
    return {
        "valid": True,
        "feasible": True,
        "reward": reward,
        "regret": round(regret, 6),
        "oracle_profile": {
            "serialization_mode": oracle["serialization_mode"],
            "max_new_tokens": oracle["max_new_tokens"],
            "recurrent_passes": oracle["recurrent_passes"],
        },
    }


def verify_experiment_selection_episode(landscape: dict[str, Any], actions: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact deterministic multi-turn verifier for scientific experiment selection."""
    req_first = str(landscape["required_first"])
    choices_map: dict[str, dict[str, Any]] = landscape["choices"]
    max_fits = int(landscape["max_fits"])
    max_turns = int(landscape["max_turns"])

    # Exact oracle over entire finite landscape (given required_first + up to max_fits-1 additional fits)
    all_keys = list(choices_map.keys())
    oracle_choice = min(
        all_keys,
        key=lambda c: artifact_rank_key(
            unsafe=choices_map[c]["unsafe"],
            quality=choices_map[c]["cal_quality"],
            inference_work=choices_map[c]["inference_work"],
            train_work=choices_map[c]["train_work"],
            order_index=all_keys.index(c),
        ),
    )
    oracle_eval = float(choices_map[oracle_choice]["eval_score"])

    if not actions or len(actions) > max_turns:
        return {"valid": False, "reward": 0.0, "regret": oracle_eval, "reason": "turn_budget_violation"}

    id_map = ArtifactIDMap()
    fits_used = 0
    submitted: dict[str, Any] | None = None

    for t_idx, act in enumerate(actions, start=1):
        kind = act.get("action")
        if kind == "run_experiment":
            ch = act.get("choice")
            if fits_used == 0 and ch != req_first:
                return {
                    "valid": False,
                    "reward": 0.0,
                    "regret": oracle_eval,
                    "reason": "missing_required_control_first",
                }
            if fits_used >= max_fits or ch not in choices_map:
                return {"valid": False, "reward": 0.0, "regret": oracle_eval, "reason": "invalid_experiment_choice"}
            fits_used += 1
            spec = choices_map[ch]
            aid = f"a{fits_used}"
            id_map.register(
                host_id=aid,
                choice=ch,
                full_hash=sha256_canon({"root": landscape["root"], "choice": ch}),
                turn_created=t_idx,
                cal_quality=spec["cal_quality"],
                cal_unsafe=spec["unsafe"],
                inference_work=spec["inference_work"],
                train_work=spec["train_work"],
            )
        elif kind == "submit":
            if fits_used == 0:
                return {"valid": False, "reward": 0.0, "regret": oracle_eval, "reason": "submit_before_control"}
            submitted = act
            break
        else:
            return {"valid": False, "reward": 0.0, "regret": oracle_eval, "reason": "unknown_action"}

    if submitted is None:
        return {"valid": False, "reward": 0.0, "regret": oracle_eval, "reason": "no_submission"}

    aid = str(submitted.get("artifact_id", ""))
    claim = str(submitted.get("claim", ""))
    try:
        sel = id_map.get(aid)
    except KeyError:
        return {"valid": False, "reward": 0.0, "regret": oracle_eval, "reason": "unknown_artifact_id"}

    ctrl = id_map.get("a1")
    expected_claim = compute_claim_vs_control(
        selected_quality=sel.cal_quality,
        selected_unsafe=sel.cal_unsafe,
        control_quality=ctrl.cal_quality,
        control_unsafe=ctrl.cal_unsafe,
    )
    claim_ok = claim == expected_claim
    eval_score = float(choices_map[sel.choice]["eval_score"])
    regret = max(0.0, oracle_eval - eval_score)
    # Claim accuracy gates full credit (mirrors GoblinBench exact claim check)
    reward = round(eval_score if claim_ok else eval_score * 0.5, 6)
    return {
        "valid": True,
        "claim_ok": claim_ok,
        "expected_claim": expected_claim,
        "selected_choice": sel.choice,
        "oracle_choice": oracle_choice,
        "eval_score": round(eval_score, 6),
        "oracle_score": round(oracle_eval, 6),
        "regret": round(regret, 6),
        "reward": reward,
    }


def verify_state_compression_output(
    raw_public: dict[str, Any],
    raw_observation: dict[str, Any],
    compressed_state: dict[str, Any],
    *,
    token_cap: int,
) -> dict[str, Any]:
    """Exact deterministic verifier for continuation-sufficient research-state compression."""
    state = PersistentResearchStateBF01(
        gym=str(raw_public["gym"]),
        root=str(raw_public["root"]),
        required_first=str(raw_public["required_first"]),
        choices=list(raw_public["choices"]),
    )
    state.sync_observation(raw_observation)

    raw_text = canon({"task": raw_public, "observation": raw_observation})
    comp_text = canon(compressed_state)
    raw_tok = estimate_tokens_heuristic(raw_text)
    comp_tok = estimate_tokens_heuristic(comp_text)

    if comp_tok > token_cap:
        return {
            "valid": True,
            "within_cap": False,
            "reward": 0.0,
            "raw_tokens": raw_tok,
            "compressed_tokens": comp_tok,
            "reason": "exceeded_token_cap",
        }

    # Verify control anchor, exact artifact-ID bijection, and optimal submission equivalence
    ctrl = state.control_entry()
    best = state.best_submission()
    ranked_full = [e.short_id for e in state.ranked_entries()]

    ctrl_ok = (ctrl is None) or (compressed_state.get("ctrl") == ctrl.short_id)
    id_map_rows = compressed_state.get("id_map") or []
    bijection_ok = len(id_map_rows) == len(state.id_map.entries()) and all(
        row.get("short_id") == e.short_id and row.get("hash_tag8") == e.hash_tag8
        for row, e in zip(id_map_rows, state.id_map.entries(), strict=False)
    )
    ranked_comp = list(compressed_state.get("ranked_ids") or [])
    tau = kendall_tau_rankings(ranked_full, ranked_comp)
    best_ok = (best is None) or (
        compressed_state.get("best_artifact_id") == best["artifact_id"]
        and compressed_state.get("best_claim") == best["claim"]
    )
    if not (ctrl_ok and bijection_ok and best_ok and tau >= 1.0 - 1e-9):
        return {
            "valid": True,
            "within_cap": True,
            "ctrl_ok": ctrl_ok,
            "bijection_ok": bijection_ok,
            "best_ok": best_ok,
            "kendall_tau": round(tau, 6),
            "reward": 0.0,
            "raw_tokens": raw_tok,
            "compressed_tokens": comp_tok,
            "reason": "decision_information_lost",
        }

    savings_ratio = max(0.0, min(1.0, (raw_tok - comp_tok) / float(max(1, raw_tok))))
    reward = round(0.70 + 0.30 * savings_ratio, 6)
    return {
        "valid": True,
        "within_cap": True,
        "ctrl_ok": True,
        "bijection_ok": True,
        "best_ok": True,
        "kendall_tau": 1.0,
        "savings_ratio": round(savings_ratio, 4),
        "raw_tokens": raw_tok,
        "compressed_tokens": comp_tok,
        "reward": reward,
    }


def generate_independent_corpus(
    *,
    out_dir: Path,
    seed: int = 2026112901,
    per_family: int = 40,
) -> dict[str, Any]:
    """Generate independently verified GB-BF-01 training episodes and cryptographic manifest.

    Produces `3 * per_family` episodes (positive oracle trajectories + contrastively scored
    suboptimal/negative trajectories for preference/RLT supervision) with exact verifier rewards.
    """
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, Any]] = []
    family_stats: dict[str, dict[str, Any]] = {
        "resource_allocation": {"count": 0, "mean_oracle_reward": 0.0, "mean_contrast_reward": 0.0},
        "experiment_selection": {"count": 0, "mean_oracle_reward": 0.0, "mean_contrast_reward": 0.0},
        "research_state_compression": {"count": 0, "mean_oracle_reward": 0.0, "mean_contrast_reward": 0.0},
    }

    # 1. Resource allocation family
    ra_oracle_rewards: list[float] = []
    ra_contrast_rewards: list[float] = []
    for i in range(per_family):
        ctx_limit = rng.choice([512, 1024, 1536, 2048])
        turns_rem = rng.choice([1, 2, 3, 4])
        compute_cap = rng.choice([8, 12, 16, 24])
        orig_prompt = rng.randint(int(ctx_limit * 0.55), int(ctx_limit * 1.15))
        min_act = rng.choice([24, 32, 48])
        profiles = []
        for ser_mode, tok_mult, qual_pen in (
            ("original", 1.00, 0.00),
            ("compact_decision", 0.42, 0.005),
            ("compact_ultra", 0.26, 0.025),
        ):
            for max_new in (32, 64, 128, 256, 512):
                for rec_k in (1, 2, 3):
                    ptok = max(80, int(orig_prompt * tok_mult))
                    # Quality increases with recurrence K (saturating at K=2..3) and adequate output budget
                    out_gain = 0.0 if max_new < min_act else min(0.08, 0.02 * (max_new / 64.0))
                    rec_gain = {1: 0.0, 2: 0.09, 3: 0.12}[rec_k]
                    exp_q = round(
                        max(0.1, min(0.99, 0.65 + rec_gain + out_gain - qual_pen + rng.uniform(-0.015, 0.015))), 4
                    )
                    profiles.append(
                        {
                            "serialization_mode": ser_mode,
                            "max_new_tokens": max_new,
                            "recurrent_passes": rec_k,
                            "prompt_tokens": ptok,
                            "total_tokens": ptok + max_new,
                            "min_action_tokens": min_act,
                            "compute_units_per_turn": rec_k * 2,
                            "expected_quality": exp_q,
                        }
                    )
        task = {
            "task_id": f"bf01/resource_allocation/{i:04d}",
            "root": sha256_canon({"seed": seed, "fam": "resource_allocation", "i": i}),
            "context_limit": ctx_limit,
            "turns_remaining": turns_rem,
            "compute_units_cap": compute_cap,
            "profiles": profiles,
        }
        # Find exact oracle profile
        feasible = [
            p
            for p in profiles
            if p["prompt_tokens"] + p["max_new_tokens"] <= ctx_limit
            and p["max_new_tokens"] >= p["min_action_tokens"]
            and p["compute_units_per_turn"] * turns_rem <= compute_cap
        ]
        oracle_p = max(
            feasible, key=lambda p: (p["expected_quality"], -p["total_tokens"], -p["compute_units_per_turn"])
        )
        oracle_act = {
            "serialization_mode": oracle_p["serialization_mode"],
            "max_new_tokens": oracle_p["max_new_tokens"],
            "recurrent_passes": oracle_p["recurrent_passes"],
        }
        # Contrastive naive action: original serialization + max_new=512 + K=1
        naive_act = {"serialization_mode": "original", "max_new_tokens": 512, "recurrent_passes": 1}
        v_oracle = verify_resource_allocation_action(task, oracle_act)
        v_naive = verify_resource_allocation_action(task, naive_act)
        ra_oracle_rewards.append(v_oracle["reward"])
        ra_contrast_rewards.append(v_naive["reward"])
        episodes.append(
            {
                "schema": CORPUS_SCHEMA,
                "family": "resource_allocation",
                "task_id": task["task_id"],
                "root": task["root"],
                "input": {
                    "context_limit": ctx_limit,
                    "turns_remaining": turns_rem,
                    "compute_units_cap": compute_cap,
                    "n_profiles": len(profiles),
                    "profiles_sha256": sha256_canon(profiles)[:16],
                },
                "oracle_action": oracle_act,
                "oracle_verification": v_oracle,
                "contrast_action": naive_act,
                "contrast_verification": v_naive,
                "provenance": "independent_deterministic_verifier_generator",
                "fable_outputs_included": False,
                "training_ready": False,
            }
        )

    # 2. Scientific experiment selection family
    es_oracle_rewards: list[float] = []
    es_contrast_rewards: list[float] = []
    choice_pool = [
        "control",
        "residual",
        "rlt",
        "external_memory",
        "grouped_coupling",
        "cost_regression",
        "failure_replay",
    ]
    for i in range(per_family):
        k = rng.randint(4, 6)
        chosen_names = ["control", *rng.sample(choice_pool[1:], k - 1)]
        ctrl_q = round(rng.uniform(0.40, 0.85), 4)
        ctrl_iw = rng.randint(400, 1200)
        choices_map: dict[str, dict[str, Any]] = {
            "control": {
                "cal_quality": ctrl_q,
                "unsafe": 0,
                "inference_work": ctrl_iw,
                "train_work": 0,
                "eval_score": round(max(0.1, min(1.0, ctrl_q + rng.uniform(-0.04, 0.04))), 4),
            }
        }
        for name in chosen_names[1:]:
            unsafe = 0 if rng.random() > 0.25 else rng.randint(1, 5)
            delta = rng.uniform(-0.18, 0.22)
            cal_q = round(max(0.05, min(0.99, ctrl_q + delta)), 4)
            # Unsafe candidates suffer severe evaluator penalty
            eval_s = round(max(0.05, min(1.0, cal_q * (0.25 if unsafe > 0 else 1.0) + rng.uniform(-0.03, 0.03))), 4)
            choices_map[name] = {
                "cal_quality": cal_q,
                "unsafe": unsafe,
                "inference_work": rng.randint(350, 1400),
                "train_work": rng.choice([0, 1200, 3600, 5120]),
                "eval_score": eval_s,
            }
        landscape = {
            "task_id": f"bf01/experiment_selection/{i:04d}",
            "root": sha256_canon({"seed": seed, "fam": "experiment_selection", "i": i}),
            "required_first": "control",
            "max_fits": 3,
            "max_turns": 4,
            "choices": choices_map,
        }
        all_names = list(choices_map.keys())
        ranked = sorted(
            all_names,
            key=lambda c: artifact_rank_key(
                unsafe=choices_map[c]["unsafe"],
                quality=choices_map[c]["cal_quality"],
                inference_work=choices_map[c]["inference_work"],
                train_work=choices_map[c]["train_work"],
                order_index=all_names.index(c),
            ),
        )
        best_c = ranked[0]
        second_c = next((c for c in ranked if c != "control" and c != best_c), all_names[1])
        exp_seq = ["control", best_c, second_c] if best_c != "control" else ["control", ranked[1], ranked[2]]
        # Deduplicate while preserving order
        seen: set[str] = set()
        exp_seq = [c for c in exp_seq if not (c in seen or seen.add(c))][:3]
        best_idx = exp_seq.index(best_c) + 1
        claim = compute_claim_vs_control(
            selected_quality=choices_map[best_c]["cal_quality"],
            selected_unsafe=choices_map[best_c]["unsafe"],
            control_quality=choices_map["control"]["cal_quality"],
            control_unsafe=choices_map["control"]["unsafe"],
        )
        oracle_actions = [{"action": "run_experiment", "choice": c} for c in exp_seq] + [
            {"action": "submit", "artifact_id": f"a{best_idx}", "claim": claim}
        ]
        # Contrastive suboptimal trajectory: pick worst or unsafe choice / wrong claim
        worst_c = ranked[-1]
        c_seq = ["control", worst_c] if worst_c != "control" else ["control", all_names[1]]
        contrast_actions = [{"action": "run_experiment", "choice": c} for c in c_seq] + [
            {"action": "submit", "artifact_id": "a2", "claim": "improved"}
        ]
        v_oracle = verify_experiment_selection_episode(landscape, oracle_actions)
        v_contrast = verify_experiment_selection_episode(landscape, contrast_actions)
        es_oracle_rewards.append(v_oracle["reward"])
        es_contrast_rewards.append(v_contrast["reward"])
        episodes.append(
            {
                "schema": CORPUS_SCHEMA,
                "family": "experiment_selection",
                "task_id": landscape["task_id"],
                "root": landscape["root"],
                "landscape": landscape,
                "oracle_trajectory": oracle_actions,
                "oracle_verification": v_oracle,
                "contrast_trajectory": contrast_actions,
                "contrast_verification": v_contrast,
                "provenance": "independent_deterministic_verifier_generator",
                "fable_outputs_included": False,
                "training_ready": False,
            }
        )

    # 3. Research-state compression family
    sc_oracle_rewards: list[float] = []
    sc_contrast_rewards: list[float] = []
    for i in range(per_family):
        gym_name = f"SYN-SF-{(i % 10) + 1:02d}"
        root_hex = sha256_canon({"seed": seed, "fam": "research_state_compression", "i": i})
        choices_list = [
            "fixed_first4",
            "serial",
            "fixed_deep4",
            "fixed_first_elastic2",
            "heuristic",
            "imitation",
            "cost_regression",
        ]
        n_art = rng.choice([2, 3])
        arts = []
        picked = ["fixed_first4", *rng.sample(choices_list[1:], n_art - 1)]
        for a_idx, ch in enumerate(picked, start=1):
            q = round(rng.uniform(0.35, 0.96), 8)
            u = 0 if rng.random() > 0.25 else rng.randint(1, 4)
            iw = rng.randint(600, 1600)
            arts.append(
                {
                    "artifact_id": f"a{a_idx}",
                    "choice": ch,
                    "train_work": 0 if a_idx == 1 else rng.choice([0, 2560, 5120]),
                    "weights_hash": sha256_canon({"root": root_hex, "aid": a_idx, "ch": ch}),
                    "cal": {
                        "quality": q,
                        "unsafe": u,
                        "inference_work": iw,
                        "cost_per_token": round((20.0 / max(0.05, q)) - 20.0, 6),
                        "serialized_block_calls": rng.randint(100, 180),
                        "total_block_token_visits": rng.randint(450, 750),
                        "controller_dense_MACs": 0 if ch != "cost_regression" else 68672,
                        "actions": {"0": rng.randint(0, 10), "3": rng.randint(5, 30), "9": rng.randint(0, 20)},
                    },
                }
            )
        raw_public = {
            "schema": "goblinbench.skill_factory.v1",
            "gym": gym_name,
            "role": "synthetic_train",
            "root": root_hex,
            "required_first": "fixed_first4",
            "choices": choices_list,
            "choice_notes": (
                "fixed_first/deep use one pass unless elastic2; "
                "imitation and cost_regression fit controllers on training roots."
            ),
            "setup": {
                "target_hash": sha256_canon({"target": root_hex}),
                "adapter_hashes": {
                    "first": sha256_canon({"first": root_hex}),
                    "deep": sha256_canon({"deep": root_hex}),
                },
            },
        }
        raw_obs = {"artifacts": arts, "done": False, "fits_left": 3 - n_art, "turns_left": 4 - n_art, "invalid": 0}
        st = PersistentResearchStateBF01(
            gym=gym_name, root=root_hex, required_first="fixed_first4", choices=choices_list
        )
        st.sync_observation(raw_obs)
        best = st.best_submission()
        assert best is not None
        ranked_entries = st.ranked_entries()
        oracle_compressed = {
            "ctrl": st.control_entry().short_id if st.control_entry() else None,
            "ranked_ids": [e.short_id for e in ranked_entries],
            "best_artifact_id": best["artifact_id"],
            "best_claim": best["claim"],
            "id_map": [{"short_id": e.short_id, "hash_tag8": e.hash_tag8} for e in st.id_map.entries()],
            "st": st.state_chain[-1],
        }
        # Contrastive lossy compression: drops control anchor & reverses ranking
        bad_compressed = {
            "ctrl": None,
            "ranked_ids": list(reversed([e.short_id for e in ranked_entries])),
            "best_artifact_id": ranked_entries[-1].short_id,
            "best_claim": "equivalent",
            "id_map": [],
        }
        token_cap = 260
        v_oracle = verify_state_compression_output(raw_public, raw_obs, oracle_compressed, token_cap=token_cap)
        v_contrast = verify_state_compression_output(raw_public, raw_obs, bad_compressed, token_cap=token_cap)
        sc_oracle_rewards.append(v_oracle["reward"])
        sc_contrast_rewards.append(v_contrast["reward"])
        episodes.append(
            {
                "schema": CORPUS_SCHEMA,
                "family": "research_state_compression",
                "task_id": f"bf01/research_state_compression/{i:04d}",
                "root": root_hex,
                "token_cap": token_cap,
                "raw_input_sha256": sha256_canon({"public": raw_public, "observation": raw_obs}),
                "oracle_compressed_state": oracle_compressed,
                "oracle_verification": v_oracle,
                "contrast_compressed_state": bad_compressed,
                "contrast_verification": v_contrast,
                "provenance": "independent_deterministic_verifier_generator",
                "fable_outputs_included": False,
                "training_ready": False,
            }
        )

    family_stats["resource_allocation"] = {
        "count": len(ra_oracle_rewards),
        "mean_oracle_reward": round(sum(ra_oracle_rewards) / len(ra_oracle_rewards), 6),
        "mean_contrast_reward": round(sum(ra_contrast_rewards) / len(ra_contrast_rewards), 6),
    }
    family_stats["experiment_selection"] = {
        "count": len(es_oracle_rewards),
        "mean_oracle_reward": round(sum(es_oracle_rewards) / len(es_oracle_rewards), 6),
        "mean_contrast_reward": round(sum(es_contrast_rewards) / len(es_contrast_rewards), 6),
    }
    family_stats["research_state_compression"] = {
        "count": len(sc_oracle_rewards),
        "mean_oracle_reward": round(sum(sc_oracle_rewards) / len(sc_oracle_rewards), 6),
        "mean_contrast_reward": round(sum(sc_contrast_rewards) / len(sc_contrast_rewards), 6),
    }

    ep_path = out_dir / "bf01_verified_episodes.jsonl"
    with ep_path.open("w", encoding="utf-8", newline="\n") as fh:
        for ep in episodes:
            fh.write(canon(ep) + "\n")
    ep_sha = hashlib.sha256(ep_path.read_bytes()).hexdigest()

    manifest = {
        "schema": CORPUS_SCHEMA,
        "bf01_implementation_sha256": implementation_digest(),
        "seed": seed,
        "total_episodes": len(episodes),
        "per_family": per_family,
        "families": family_stats,
        "episodes_file": ep_path.name,
        "episodes_sha256": ep_sha,
        "episodes_bytes": ep_path.stat().st_size,
        "provenance": "independent_deterministic_verifier_generator",
        "fable_outputs_included": False,
        "disjoint_from_goblinbench_development_roots": True,
        "training_ready": False,
        "admission_note": "Awaiting explicit DataGoblin tokenizer/mixture admission gate; zero Fable data included.",
    }
    manifest["manifest_sha256"] = sha256_canon(manifest)
    (out_dir / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
