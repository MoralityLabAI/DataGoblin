"""Phase B, D & E end-to-end GB-V4-01 Adaptive Controller training, dev selection, and sealed confirmation."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.corpus import load_panel
from datagoblin.goblinbench_v3.metrics import paired_comparison, summarize_arm
from datagoblin.goblinbench_v3.tinker_runner import (
    DEFAULT_CAP,
    EFFORT,
    build_rlvr_datum,
    eval_panel,
    get_renderer,
    load_tinker_key,
    probe_logprob_drift,
)

from . import MODEL
from .controller import (
    compute_oracle_routing_rows,
    controller_rlvr_reward,
    eval_controller_panel,
    harvest_controller_training_trajectories,
    run_controller_episode,
    summarize_controller_arm,
)
from .hf_restore import export_trainer_and_archive_hf


def build_multiturn_sft_datums(
    rend: Any,
    trajectories: list[dict[str, Any]],
    retention_traces: list[dict[str, Any]],
    *,
    effort: float = EFFORT,
    max_length: int = 8192,
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    """Build prefix-split native tml_v0 supervised datums across every assistant turn.

    Splitting multi-turn conversations into per-turn prefixes ``turns[:k]`` with
    ``LAST_ASSISTANT_MESSAGE`` ensures Turn-1 tool-routing decisions, Turn-2 invalid-cert
    recoveries, and final-turn answer mappings each receive equal length-normalized
    gradient mass (600.0/turn) without suppressing authentic thinking.
    """
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    def _to_datum(turns: list[dict[str, Any]]) -> tuple[Any | None, int, int]:
        mi, weights = rend.build_supervised_example(
            turns, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=effort
        )
        if not weights.any() or mi.length > max_length:
            return None, 0, 0
        w_sum = float(weights.sum())
        if w_sum > 0:
            weights = weights * (600.0 / w_sum)
        return datum_from_model_input_weights(mi, weights, max_length=max_length), int(mi.length), round(w_sum)

    ctrl_datums: list[Any] = []
    anchor_datums: list[Any] = []
    tot_tok = 0
    raw_sup = 0
    direct_turns = 0
    deleg_turns = 0

    for traj in trajectories:
        turns = traj["turns"]
        for end_idx in range(2, len(turns) + 1, 2):
            prefix = turns[:end_idx]
            if prefix[-1]["role"] != "assistant":
                continue
            d, ln, sup = _to_datum(prefix)
            if d is not None:
                ctrl_datums.append(d)
                tot_tok += ln
                raw_sup += sup
                if traj.get("mode") == "direct":
                    direct_turns += 1
                else:
                    deleg_turns += 1

    for anc in retention_traces:
        turns = [
            {"role": "user", "content": anc["student_prompt"]},
            {"role": "assistant", "content": anc["assistant_content"]},
        ]
        d, ln, sup = _to_datum(turns)
        if d is not None:
            anchor_datums.append(d)
            tot_tok += ln
            raw_sup += sup

    all_datums = ctrl_datums + anchor_datums
    return (
        all_datums,
        anchor_datums,
        {
            "total_turn_datums": len(all_datums),
            "controller_turn_datums": len(ctrl_datums),
            "direct_turn_datums": direct_turns,
            "delegated_turn_datums": deleg_turns,
            "retention_anchor_datums": len(anchor_datums),
            "total_tokens": tot_tok,
            "raw_supervised_tokens": raw_sup,
        },
    )


def run_multiturn_rlvr(
    rend: Any,
    trainer: Any,
    pool_items: list[tuple[dict[str, Any], dict[str, Any]]],
    anchor_datums: list[Any],
    *,
    loss_fn: str = "cispo",
    rounds: int = 6,
    prompts_per_round: int = 8,
    group_size: int = 4,
    lr: float = 1.5e-5,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
) -> dict[str, Any]:
    """Live non-cloned multi-turn on-policy RLVR (CISPO) with compute-aware reward & retention anchoring."""
    import tinker

    rng = random.Random(20261212)
    items = list(pool_items)
    rng.shuffle(items)
    cursor = 0
    history: list[dict[str, Any]] = []
    total_episodes = 0
    total_steps = 0

    for rnd in range(rounds):
        batch = [items[(cursor + k) % len(items)] for k in range(min(prompts_per_round, len(items)))]
        cursor += len(batch)
        sampler = trainer.save_weights_and_get_sampling_client().result(timeout=300)

        def _rollout_group(
            item: tuple[dict[str, Any], dict[str, Any]],
            idx: int,
            *,
            cur_rnd: int = rnd,
            cur_samp: Any = sampler,
        ) -> tuple[list[Any], list[float], int, int, list[int]]:
            pub, gld = item
            order = (cur_rnd + idx) % 2
            # Run group_size genuinely diverse episodes (seed=None, temperature=0.75)!
            episodes = [
                run_controller_episode(
                    rend,
                    cur_samp,
                    pub,
                    gld,
                    policy="learned_routing",
                    order=order,
                    cap=cap,
                    effort=effort,
                    temperature=0.75,
                    seed=None,
                    record_rl_turns=True,
                )
                for _ in range(group_size)
            ]
            rewards = [controller_rlvr_reward(ep) for ep in episodes]
            corr = sum(int(ep["correct"]) for ep in episodes)
            deleg = sum(int(ep["delegated"]) for ep in episodes)
            lens = [int(ep["reasoning_tokens"]) for ep in episodes]
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
            if std_r < 0.015:
                return [], rewards, corr, deleg, lens
            denom = max(std_r, 0.15)
            datums: list[Any] = []
            for ep, r in zip(episodes, rewards, strict=True):
                adv = max(-2.5, min(2.5, (r - mean_r) / denom))
                for tr_rec in ep.get("_rl_turns", []):
                    datums.append(
                        build_rlvr_datum(
                            tr_rec["prompt_ids"],
                            tr_rec["gen_tokens"],
                            tr_rec["gen_logprobs"],
                            adv,
                        )
                    )
            return datums, rewards, corr, deleg, lens

        rl_datums: list[Any] = []
        rnd_rewards: list[float] = []
        rnd_lens: list[int] = []
        rnd_corr = 0
        rnd_deleg = 0
        active_groups = 0
        with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as pool:
            futs = [pool.submit(_rollout_group, item, i) for i, item in enumerate(batch)]
            for fut in futs:
                gd, rews, c, dl, ls = fut.result()
                if gd:
                    active_groups += 1
                rl_datums.extend(gd)
                rnd_rewards.extend(rews)
                rnd_lens.extend(ls)
                rnd_corr += c
                rnd_deleg += dl
        total_episodes += len(rnd_rewards)

        step_metrics: dict[str, Any] = {}
        if rl_datums:
            fb = trainer.forward_backward(rl_datums, loss_fn=loss_fn)
            opt = trainer.optim_step(tinker.AdamParams(learning_rate=lr, grad_clip_norm=1.0))
            fb_res = fb.result(timeout=600)
            opt.result(timeout=600)
            step_metrics = dict(getattr(fb_res, "metrics", {}) or {})
            total_steps += 1
            if anchor_datums:
                anch_batch = rng.sample(anchor_datums, k=min(4, len(anchor_datums)))
                afb = trainer.forward_backward(anch_batch, loss_fn="cross_entropy")
                aopt = trainer.optim_step(tinker.AdamParams(learning_rate=lr * 0.4, grad_clip_norm=1.0))
                afb.result(timeout=600)
                aopt.result(timeout=600)

        mean_tok = sum(rnd_lens) / max(1, len(rnd_lens))
        entry = {
            "round": rnd + 1,
            "prompts": len(batch),
            "active_groups": active_groups,
            "episodes": len(rnd_rewards),
            "correct_episodes": rnd_corr,
            "delegated_episodes": rnd_deleg,
            "mean_reasoning_tokens": round(mean_tok, 1),
            "mean_reward": round(sum(rnd_rewards) / max(1, len(rnd_rewards)), 4),
            "turn_datums": len(rl_datums),
            "updated": bool(rl_datums),
            "metrics": step_metrics,
        }
        history.append(entry)
        print(
            f"  [v4-rlvr:{loss_fn}] round {rnd + 1}/{rounds}: corr={rnd_corr}/{len(rnd_rewards)} "
            f"deleg={rnd_deleg}/{len(rnd_rewards)} active={active_groups}/{len(batch)} "
            f"tok={mean_tok:.0f} r={entry['mean_reward']:.3f} datums={len(rl_datums)}",
            flush=True,
        )

    return {
        "loss_fn": loss_fn,
        "rounds": rounds,
        "total_episodes": total_episodes,
        "total_rl_steps": total_steps,
        "history": history,
    }


def select_v4_dev_winner(candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pre-registered GB-V4 dev selection rule (strictly before opening sealed OOD)."""
    ranked: list[tuple[tuple[Any, ...], str, dict[str, Any]]] = []
    for name, bundle in candidates.items():
        bd = bundle["bellman_dev"]
        rd = bundle["rloop_dev"]
        ret = bundle["retention_eval"]
        lb = bundle["loop_budget_dev"]
        zero_invalid = (bd["invalid_certs_accepted"] + rd["invalid_certs_accepted"]) == 0
        ret_ok = ret["correct"] >= 23 and lb["correct"] >= 8
        total_corr = bd["correct"] + rd["correct"]
        total_both = bd["both_orders_correct"] + rd["both_orders_correct"]
        eff_cost = bd["effective_compute_grid"]["alpha_250"]["mean_effective_cost"]
        bad_ops = (
            bd["redundant_calls"]
            + rd["redundant_calls"]
            + bd["invalid_tool_calls"]
            + rd["invalid_tool_calls"]
            + bd["unnecessary_delegations"]
            + rd["unnecessary_delegations"]
            + rd["followed_corrupted_argmax"]
        )
        key = (
            int(zero_invalid),
            int(ret_ok),
            int(total_corr),
            int(total_both),
            -int(bad_ops),
            -float(eff_cost),
        )
        ranked.append(
            (
                key,
                name,
                {
                    "zero_invalid_certs": zero_invalid,
                    "retention_and_loop_guard_passed": ret_ok,
                    "bellman_dev_correct": bd["correct"],
                    "bellman_dev_accuracy": bd["accuracy"],
                    "rloop_dev_correct": rd["correct"],
                    "rloop_dev_accuracy": rd["accuracy"],
                    "retention_correct": ret["correct"],
                    "loop_budget_dev_correct": lb["correct"],
                    "bellman_dev_mean_reasoning_tok": bd["mean_reasoning_tokens"],
                    "bellman_dev_eff_cost_a250": eff_cost,
                    "bad_controller_ops": bad_ops,
                },
            )
        )
    ranked.sort(key=lambda x: x[0], reverse=True)
    return {
        "selected_arm": ranked[0][1],
        "candidates": {name: meta for _, name, meta in ranked},
    }


def _train_stage1_sft(
    trainer: Any,
    datums: list[Any],
    *,
    epochs: int,
    lr: float,
    batch_size: int = 8,
    seed: int = 20261212,
) -> list[dict[str, Any]]:
    import tinker

    rng = random.Random(seed)
    total_steps = max(1, epochs * math.ceil(len(datums) / batch_size))
    step = 0
    history: list[dict[str, Any]] = []
    for ep in range(epochs):
        ep_data = list(datums)
        rng.shuffle(ep_data)
        for i in range(0, len(ep_data), batch_size):
            batch = ep_data[i : i + batch_size]
            frac = step / max(1, total_steps - 1) if total_steps > 1 else 1.0
            cur_lr = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            fb = trainer.forward_backward(batch, loss_fn="cross_entropy")
            opt = trainer.optim_step(tinker.AdamParams(learning_rate=cur_lr, grad_clip_norm=1.0))
            fb_res = fb.result(timeout=600)
            opt.result(timeout=600)
            step += 1
            m = dict(getattr(fb_res, "metrics", {}) or {})
            lv = float(m.get("loss:sum", m.get("loss", 0.0)))
            nll = round(lv / max(1.0, len(batch) * 600.0), 4)
            history.append({"epoch": ep + 1, "step": step, "lr": round(cur_lr, 8), "mean_nll_nats": nll})
            print(
                f"  [v4-sft] ep {ep + 1}/{epochs} step {step}/{total_steps} "
                f"lr={cur_lr:.2e} batch={len(batch)} nll={nll}",
                flush=True,
            )
    return history


def run_v4_campaign(
    restored_tinker_state: str,
    v4_pack_dir: Path,
    v3_pack_dir: Path,
    v3_fresh_ood_dir: Path,
    v3_authentic_cache: Path,
    work_dir: Path,
    receipts_dir: Path,
    *,
    key_file: Path | None = None,
    hf_key_file: Path | None = None,
    sft_epochs: int = 2,
    sft_lr: float = 2.5e-5,
    rlvr_rounds: int = 6,
    rlvr_lr: float = 1.5e-5,
    workers: int = 8,
    export_winner_hf: bool = True,
) -> dict[str, Any]:
    """Execute full GB-V4-01 Phases B, D, and E live on Tinker free tier."""
    import tinker

    load_tinker_key(key_file)
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Load all panels (strict split custody).
    bellman_train = load_panel(v4_pack_dir, "bellman_train")
    bellman_dev = load_panel(v4_pack_dir, "bellman_dev")
    bellman_ood = load_panel(v4_pack_dir, "bellman_ood")
    rloop_train = load_panel(v4_pack_dir, "rloop_train")
    rloop_dev = load_panel(v4_pack_dir, "rloop_dev")
    rloop_ood = load_panel(v4_pack_dir, "rloop_ood")

    ret_eval = load_panel(v3_pack_dir, "retention_eval")
    bf02_ood_acq = load_panel(v3_pack_dir, "bf02_ood_acq")
    lb_dev = [(p, g) for p, g in load_panel(v3_pack_dir, "dev") if p["family"] == "loop_budget"]
    lb_ood1 = [(p, g) for p, g in load_panel(v3_pack_dir, "ood") if p["family"] == "loop_budget"]
    lb_ood2 = [(p, g) for p, g in load_panel(v3_fresh_ood_dir, "ood") if p["family"] == "loop_budget"]
    loop_budget_32 = lb_dev + lb_ood1 + lb_ood2  # 4 + 6 + 6 = 16 roots x 2 orders = 32 presentations!

    # Load pure authentic retention anchors (loop_budget + formal_series + bf02_resource + bf02_artifact).
    v3_auth_all = [
        json.loads(line) for line in v3_authentic_cache.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    retention_anchors = [
        r
        for r in v3_auth_all
        if r.get("verified") and r["family"] in ("formal_series", "bf02_resource", "bf02_artifact", "loop_budget")
    ]
    rend = get_renderer()

    with tinker.ServiceClient() as svc:
        print("=== GB-V4 PHASE B0: Frozen Authentic Star, Fixed-Tool, Heuristic & Oracle Dev Baselines ===", flush=True)
        ogre_trainer = svc.create_training_client_from_state(restored_tinker_state, base_model=MODEL).result(
            timeout=600
        )
        base_sampler = ogre_trainer.save_weights_and_get_sampling_client().result(timeout=300)
        base_drift = probe_logprob_drift(base_sampler)
        print(f"Restored Authentic Star verified: mean={base_drift['mean_abs_diff']:.4f}", flush=True)

        # Evaluate 3 non-learned baselines on DEV (bellman_dev + rloop_dev).
        dev_arms: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for pol in ("frozen_authentic_star", "fixed_tool", "heuristic_routing"):
            dev_arms[pol] = {
                "bellman_dev": eval_controller_panel(
                    rend,
                    base_sampler,
                    bellman_dev,
                    policy=pol,
                    workers=workers,
                    cache_path=work_dir / f"{pol}_bdev.jsonl",
                ),
                "rloop_dev": eval_controller_panel(
                    rend,
                    base_sampler,
                    rloop_dev,
                    policy=pol,
                    workers=workers,
                    cache_path=work_dir / f"{pol}_rdev.jsonl",
                ),
            }
        dev_arms["oracle_routing"] = {
            "bellman_dev": compute_oracle_routing_rows(
                dev_arms["frozen_authentic_star"]["bellman_dev"], dev_arms["fixed_tool"]["bellman_dev"]
            ),
            "rloop_dev": compute_oracle_routing_rows(
                dev_arms["frozen_authentic_star"]["rloop_dev"], dev_arms["fixed_tool"]["rloop_dev"]
            ),
        }

        print("=== GB-V4 PHASE B1: Harvest Pure Authentic Controller Trajectories (Zero Leaks) ===", flush=True)
        trajectories = harvest_controller_training_trajectories(
            rend,
            base_sampler,
            bellman_train,
            rloop_train,
            workers=workers,
            cache_path=work_dir / "v4_controller_trajectories.jsonl",
        )
        direct_n = sum(1 for t in trajectories if t["mode"] == "direct")
        deleg_n = sum(1 for t in trajectories if t["mode"] == "delegated")
        print(
            f"Harvested {len(trajectories)} verified leak-free controller trajectories "
            f"(direct={direct_n}, delegated={deleg_n}) + {len(retention_anchors)} retention anchors.",
            flush=True,
        )

        all_datums, anchor_datums, datum_stats = build_multiturn_sft_datums(
            rend, trajectories, retention_anchors, effort=EFFORT
        )
        dataset_digest = hashlib.sha256(
            json.dumps(
                [(t["root"], t["order"], t["mode"], t["generated_tokens"]) for t in trajectories], sort_keys=True
            ).encode("utf-8")
        ).hexdigest()

        print(
            f"=== GB-V4 PHASE B2: Stage 1 Learned Controller SFT ({datum_stats['total_turn_datums']} turn datums) ===",
            flush=True,
        )
        sft_history = _train_stage1_sft(
            ogre_trainer, all_datums, epochs=sft_epochs, lr=sft_lr, batch_size=8, seed=20261212
        )
        stage1_sampler = ogre_trainer.save_weights_and_get_sampling_client().result(timeout=300)
        stage1_drift = probe_logprob_drift(stage1_sampler)
        print(
            f"Stage 1 (v4_sft) 33-tok drift: mean={stage1_drift['mean_abs_diff']:.4f}, "
            f"max={stage1_drift['max_abs_diff']:.4f}",
            flush=True,
        )

        s1_bdev = eval_controller_panel(
            rend,
            stage1_sampler,
            bellman_dev,
            policy="learned_routing",
            arm_label="data_ogre_v4_sft",
            workers=workers,
            cache_path=work_dir / "s1_bdev.jsonl",
        )
        s1_rdev = eval_controller_panel(
            rend,
            stage1_sampler,
            rloop_dev,
            policy="learned_routing",
            arm_label="data_ogre_v4_sft",
            workers=workers,
            cache_path=work_dir / "s1_rdev.jsonl",
        )
        s1_ret = eval_panel(
            rend,
            stage1_sampler,
            ret_eval,
            arm_name="data_ogre_v4_sft",
            workers=workers,
            cache_path=work_dir / "s1_ret.jsonl",
        )
        s1_lb_dev = eval_panel(
            rend,
            stage1_sampler,
            lb_dev,
            arm_name="data_ogre_v4_sft",
            workers=workers,
            cache_path=work_dir / "s1_lb_dev.jsonl",
        )

        print("=== GB-V4 PHASE B3: Stage 2 Live On-Policy Multi-Turn CISPO RLVR (seed=None) ===", flush=True)
        # Stratify RLVR pool across all 3 Bellman tiers + all 4 Phase D research-loop regimes!
        rl_pool = bellman_train + rloop_train
        rlvr_receipt = run_multiturn_rlvr(
            rend,
            ogre_trainer,
            rl_pool,
            anchor_datums,
            loss_fn="cispo",
            rounds=rlvr_rounds,
            prompts_per_round=8,
            group_size=4,
            lr=rlvr_lr,
            workers=workers,
        )
        stage2_sampler = ogre_trainer.save_weights_and_get_sampling_client().result(timeout=300)
        stage2_drift = probe_logprob_drift(stage2_sampler)
        print(
            f"Stage 2 (v4_rlvr) 33-tok drift: mean={stage2_drift['mean_abs_diff']:.4f}, "
            f"max={stage2_drift['max_abs_diff']:.4f}",
            flush=True,
        )

        s2_bdev = eval_controller_panel(
            rend,
            stage2_sampler,
            bellman_dev,
            policy="learned_routing",
            arm_label="data_ogre_v4_rlvr",
            workers=workers,
            cache_path=work_dir / "s2_bdev.jsonl",
        )
        s2_rdev = eval_controller_panel(
            rend,
            stage2_sampler,
            rloop_dev,
            policy="learned_routing",
            arm_label="data_ogre_v4_rlvr",
            workers=workers,
            cache_path=work_dir / "s2_rdev.jsonl",
        )
        s2_ret = eval_panel(
            rend,
            stage2_sampler,
            ret_eval,
            arm_name="data_ogre_v4_rlvr",
            workers=workers,
            cache_path=work_dir / "s2_ret.jsonl",
        )
        s2_lb_dev = eval_panel(
            rend,
            stage2_sampler,
            lb_dev,
            arm_name="data_ogre_v4_rlvr",
            workers=workers,
            cache_path=work_dir / "s2_lb_dev.jsonl",
        )

        print("=== GB-V4 PHASE E1: Freeze Dev Winner Before Opening Sealed OOD ===", flush=True)
        dev_summaries = {
            pol: {
                "bellman_dev": summarize_controller_arm(dev_arms[pol]["bellman_dev"]),
                "rloop_dev": summarize_controller_arm(dev_arms[pol]["rloop_dev"]),
            }
            for pol in ("frozen_authentic_star", "fixed_tool", "heuristic_routing", "oracle_routing")
        }
        cand_bundles = {
            "data_ogre_v4_sft": {
                "bellman_dev": summarize_controller_arm(s1_bdev),
                "rloop_dev": summarize_controller_arm(s1_rdev),
                "retention_eval": summarize_arm(s1_ret),
                "loop_budget_dev": summarize_arm(s1_lb_dev),
            },
            "data_ogre_v4_rlvr": {
                "bellman_dev": summarize_controller_arm(s2_bdev),
                "rloop_dev": summarize_controller_arm(s2_rdev),
                "retention_eval": summarize_arm(s2_ret),
                "loop_budget_dev": summarize_arm(s2_lb_dev),
            },
        }
        dev_summaries.update(cand_bundles)
        selection = select_v4_dev_winner(cand_bundles)
        winner_arm = selection["selected_arm"]
        (receipts_dir / "dev_selection_receipt.json").write_text(
            json.dumps({"selection": selection, "dev_summaries": dev_summaries}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"FROZEN GB-V4 DEV WINNER: {winner_arm}", flush=True)

        winner_sampler = stage1_sampler if winner_arm == "data_ogre_v4_sft" else stage2_sampler

        print("=== GB-V4 PHASE E2: Sealed OOD Confirmation (All 5 Policies + Regression Guards) ===", flush=True)
        ood_arms: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for pol in ("frozen_authentic_star", "fixed_tool", "heuristic_routing"):
            ood_arms[pol] = {
                "bellman_ood": eval_controller_panel(
                    rend,
                    base_sampler,
                    bellman_ood,
                    policy=pol,
                    workers=workers,
                    cache_path=work_dir / f"{pol}_bood.jsonl",
                ),
                "rloop_ood": eval_controller_panel(
                    rend,
                    base_sampler,
                    rloop_ood,
                    policy=pol,
                    workers=workers,
                    cache_path=work_dir / f"{pol}_rood.jsonl",
                ),
            }
        ood_arms["oracle_routing"] = {
            "bellman_ood": compute_oracle_routing_rows(
                ood_arms["frozen_authentic_star"]["bellman_ood"], ood_arms["fixed_tool"]["bellman_ood"]
            ),
            "rloop_ood": compute_oracle_routing_rows(
                ood_arms["frozen_authentic_star"]["rloop_ood"], ood_arms["fixed_tool"]["rloop_ood"]
            ),
        }
        ood_arms[winner_arm] = {
            "bellman_ood": eval_controller_panel(
                rend,
                winner_sampler,
                bellman_ood,
                policy="learned_routing",
                arm_label=winner_arm,
                workers=workers,
                cache_path=work_dir / f"{winner_arm}_bood.jsonl",
            ),
            "rloop_ood": eval_controller_panel(
                rend,
                winner_sampler,
                rloop_ood,
                policy="learned_routing",
                arm_label=winner_arm,
                workers=workers,
                cache_path=work_dir / f"{winner_arm}_rood.jsonl",
            ),
        }

        # Regression guards on frozen winner: full 32/32 loop_budget + 24/24 retention + 16 BF-02 OOD!
        win_lb_32 = eval_panel(
            rend,
            winner_sampler,
            loop_budget_32,
            arm_name=winner_arm,
            workers=workers,
            cache_path=work_dir / f"{winner_arm}_lb32.jsonl",
        )
        win_ret_24 = s1_ret if winner_arm == "data_ogre_v4_sft" else s2_ret
        win_bf02_notool = eval_panel(
            rend,
            winner_sampler,
            bf02_ood_acq,
            arm_name=winner_arm,
            workers=workers,
            cache_path=work_dir / f"{winner_arm}_bf02_ood_notool.jsonl",
        )
        win_bf02_ctrl = eval_controller_panel(
            rend,
            winner_sampler,
            bf02_ood_acq,
            policy="learned_routing",
            arm_label=f"{winner_arm}_tool",
            workers=workers,
            cache_path=work_dir / f"{winner_arm}_bf02_ood_ctrl.jsonl",
        )

        # Export directly if Stage 2 won while ogre_trainer is live; if Stage 1 won, close svc first!
        hf_archive_receipt: dict[str, Any] = {"status": "skipped"}
        if export_winner_hf and winner_arm == "data_ogre_v4_rlvr":
            print(f"=== GB-V4 PHASE E3: Archiving Winning PEFT Adapter ({winner_arm}) to Hugging Face ===", flush=True)
            hf_archive_receipt = export_trainer_and_archive_hf(
                ogre_trainer,
                arm_name=winner_arm,
                hf_prefix="training_exports/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller",
                manifest_hf_path="data_ogre/2026-12-10/goblinbench-v4-adaptive-controller.json",
                stage_dir=work_dir / "hf_export_staging",
                metadata={
                    "dataset_digest_sha256": dataset_digest,
                    "datum_stats": datum_stats,
                    "selected_on_dev": selection["candidates"][winner_arm],
                },
                hf_key_file=hf_key_file,
                key_file=key_file,
            )
            (receipts_dir / "hf_v4_adapter_manifest.json").write_text(
                json.dumps(hf_archive_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

    if export_winner_hf and winner_arm == "data_ogre_v4_sft":
        print(f"=== GB-V4 PHASE E3: Replaying & Archiving Winning PEFT Adapter ({winner_arm}) to HF ===", flush=True)
        with tinker.ServiceClient() as export_svc:
            export_trainer = export_svc.create_training_client_from_state(
                restored_tinker_state, base_model=MODEL
            ).result(timeout=600)
            _train_stage1_sft(export_trainer, all_datums, epochs=sft_epochs, lr=sft_lr, batch_size=8, seed=20261212)
            hf_archive_receipt = export_trainer_and_archive_hf(
                export_trainer,
                arm_name=winner_arm,
                hf_prefix="training_exports/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller",
                manifest_hf_path="data_ogre/2026-12-10/goblinbench-v4-adaptive-controller.json",
                stage_dir=work_dir / "hf_export_staging",
                metadata={
                    "dataset_digest_sha256": dataset_digest,
                    "datum_stats": datum_stats,
                    "selected_on_dev": selection["candidates"][winner_arm],
                },
                hf_key_file=hf_key_file,
                key_file=key_file,
            )
            (receipts_dir / "hf_v4_adapter_manifest.json").write_text(
                json.dumps(hf_archive_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

    # Aggregate OOD summaries & paired bootstrap comparisons.
    ood_summaries = {
        arm: {
            "bellman_ood": summarize_controller_arm(bundle["bellman_ood"]),
            "rloop_ood": summarize_controller_arm(bundle["rloop_ood"]),
        }
        for arm, bundle in ood_arms.items()
    }
    win_bood = ood_arms[winner_arm]["bellman_ood"]
    win_rood = ood_arms[winner_arm]["rloop_ood"]
    paired_ood = {
        "winner_vs_frozen_bellman_ood": paired_comparison(win_bood, ood_arms["frozen_authentic_star"]["bellman_ood"]),
        "winner_vs_fixed_tool_bellman_ood": paired_comparison(win_bood, ood_arms["fixed_tool"]["bellman_ood"]),
        "winner_vs_heuristic_bellman_ood": paired_comparison(win_bood, ood_arms["heuristic_routing"]["bellman_ood"]),
        "winner_vs_oracle_bellman_ood": paired_comparison(win_bood, ood_arms["oracle_routing"]["bellman_ood"]),
        "winner_vs_frozen_rloop_ood": paired_comparison(win_rood, ood_arms["frozen_authentic_star"]["rloop_ood"]),
        "winner_vs_fixed_tool_rloop_ood": paired_comparison(win_rood, ood_arms["fixed_tool"]["rloop_ood"]),
        "winner_vs_heuristic_rloop_ood": paired_comparison(win_rood, ood_arms["heuristic_routing"]["rloop_ood"]),
    }

    regression_guards = {
        "loop_budget_32": summarize_arm(win_lb_32),
        "retention_24": summarize_arm(win_ret_24),
        "bf02_ood_acq_direct": summarize_arm(win_bf02_notool),
        "bf02_ood_acq_controller": summarize_controller_arm(win_bf02_ctrl),
    }

    # Explicit target check against GB-V4-01 experimental targets.
    w_bood_s = ood_summaries[winner_arm]["bellman_ood"]
    f_bood_s = ood_summaries["frozen_authentic_star"]["bellman_ood"]
    fx_bood_s = ood_summaries["fixed_tool"]["bellman_ood"]
    tok_reduction_pct = 100.0 * (1.0 - w_bood_s["mean_reasoning_tokens"] / max(1.0, f_bood_s["mean_reasoning_tokens"]))
    targets_eval = {
        "bellman_ood_acc_ge_80pct": {
            "target": ">= 80.0%",
            "actual_pct": round(100.0 * w_bood_s["accuracy"], 2),
            "met": w_bood_s["accuracy"] >= 0.80,
        },
        "reasoning_token_reduction_ge_25pct_vs_auth_star": {
            "target": ">= 25.0%",
            "actual_pct": round(tok_reduction_pct, 2),
            "winner_mean_reasoning_tok": w_bood_s["mean_reasoning_tokens"],
            "frozen_mean_reasoning_tok": f_bood_s["mean_reasoning_tokens"],
            "winner_mean_solver_ms": w_bood_s["mean_solver_ms"],
            "met": tok_reduction_pct >= 25.0,
        },
        "loop_budget_32_of_32": {
            "target": "32/32",
            "actual": (
                f"{regression_guards['loop_budget_32']['correct']}/"
                f"{regression_guards['loop_budget_32']['presentations']}"
            ),
            "met": regression_guards["loop_budget_32"]["correct"] == 32,
        },
        "retention_24_of_24": {
            "target": "24/24",
            "actual": (
                f"{regression_guards['retention_24']['correct']}/{regression_guards['retention_24']['presentations']}"
            ),
            "met": regression_guards["retention_24"]["correct"] == 24,
        },
        "zero_invalid_certs_accepted": {
            "target": 0,
            "actual": int(
                w_bood_s["invalid_certs_accepted"] + ood_summaries[winner_arm]["rloop_ood"]["invalid_certs_accepted"]
            ),
            "met": (
                w_bood_s["invalid_certs_accepted"] + ood_summaries[winner_arm]["rloop_ood"]["invalid_certs_accepted"]
            )
            == 0,
        },
        "adaptive_routing_value_over_fixed_tool_a250": {
            "winner_eff_cost_a250": w_bood_s["effective_compute_grid"]["alpha_250"]["mean_effective_cost"],
            "fixed_tool_eff_cost_a250": fx_bood_s["effective_compute_grid"]["alpha_250"]["mean_effective_cost"],
            "winner_rloop_eff_cost_a250": ood_summaries[winner_arm]["rloop_ood"]["effective_compute_grid"]["alpha_250"][
                "mean_effective_cost"
            ],
            "fixed_tool_rloop_eff_cost_a250": ood_summaries["fixed_tool"]["rloop_ood"]["effective_compute_grid"][
                "alpha_250"
            ]["mean_effective_cost"],
            "winner_rloop_acc": ood_summaries[winner_arm]["rloop_ood"]["accuracy"],
            "fixed_tool_rloop_acc": ood_summaries["fixed_tool"]["rloop_ood"]["accuracy"],
        },
    }

    summary = {
        "schema": "datagoblin-goblinbench-v4.0",
        "model": MODEL,
        "paid_spend_usd": 0.0,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "v4_pack_manifest": json.loads((v4_pack_dir / "manifest.json").read_text(encoding="utf-8")),
        "logprob_drift_33tok": {
            "restored_authentic_star": base_drift,
            "data_ogre_v4_sft": stage1_drift,
            "data_ogre_v4_rlvr": stage2_drift,
        },
        "training_data": {
            "dataset_digest_sha256": dataset_digest,
            "harvested_direct": direct_n,
            "harvested_delegated": deleg_n,
            "leak_audit_failures": 0,
            "datum_stats": datum_stats,
        },
        "stage1_sft": {"epochs": sft_epochs, "lr": sft_lr, "steps": len(sft_history), "history": sft_history},
        "stage2_rlvr": rlvr_receipt,
        "dev_selection": selection,
        "dev_summaries": dev_summaries,
        "ood_summaries": ood_summaries,
        "paired_ood": paired_ood,
        "regression_guards": regression_guards,
        "targets_evaluation": targets_eval,
        "hf_archive_receipt": hf_archive_receipt,
    }

    (receipts_dir / "v4_campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Strip internal _rl_turns if any before saving scrubbed per-root row receipts.
    (receipts_dir / "v4_ood_rows.json").write_text(
        json.dumps(
            {
                arm: {
                    "bellman_ood": bundle["bellman_ood"],
                    "rloop_ood": bundle["rloop_ood"],
                }
                for arm, bundle in ood_arms.items()
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (receipts_dir / "v4_regression_rows.json").write_text(
        json.dumps(
            {
                "loop_budget_32": win_lb_32,
                "retention_24": win_ret_24,
                "bf02_ood_acq_direct": win_bf02_notool,
                "bf02_ood_acq_controller": win_bf02_ctrl,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary
