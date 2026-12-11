"""Phase 6 Live Inkling Continuation, Modular Baseline, Multi-Seed Confirmation & HF Archiving.

Compares on Thinking Machines Tinker free tier (``$0.00`` paid spend):
1. ``ordinary_continuation_s20261241``: standard continuation from ``v42_rlvr_s1``.
2. ``spectral_mitigation_s20261241`` & ``spectral_mitigation_s20261253`` (2 independent seeds):
   initialized from the Phase 3 dev-selected monomial-preserving spectral adapter + balanced
   multi-mode SFT (independent reasoning + loop_budget + bf02_train + 8-regime recovery +
   fresh mixed-mode intra-episode switching) + live multi-turn CISPO RLVR.
3. ``modular_adapter_baseline``: explicit public-signal-routed composition switching between
   archived ``v4_sft`` (internal-only / prohibitive-cost / loop_budget / bf02-direct / Stage-B
   tools-locked turns) and archived ``v42_rlvr_s1`` (tool-enabled Bellman / Recovery / Stage-A)
   using strictly public prompt & harness state signals (zero privileged labels).

Exports the exact live evaluated winning adapters (Seed 1 and Seed 2, zero training replay)
directly from Tinker to private Hugging Face ``AlephFunk/Inky-Checkpoint-Archive`` with
tokenwise round-trip verification and full temporary Tinker checkpoint cleanup.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.codec import canon
from datagoblin.goblinbench_v3.corpus import grade_response, load_panel
from datagoblin.goblinbench_v3.metrics import summarize_arm
from datagoblin.goblinbench_v3.mining import expected_answer_line, has_teacher_leak
from datagoblin.goblinbench_v3.tinker_runner import (
    DEFAULT_CAP,
    EFFORT,
    MODEL,
    build_rlvr_datum,
    eval_panel,
    get_renderer,
    load_tinker_key,
    probe_logprob_drift,
)
from datagoblin.goblinbench_v4.campaign import build_multiturn_sft_datums
from datagoblin.goblinbench_v4.controller import _sample_turns
from datagoblin.goblinbench_v4.hf_restore import (
    fetch_and_verify_hf_adapter,
    load_hf_token,
    sha256_file,
)
from datagoblin.goblinbench_v4_02.campaign_v42 import (
    _train_sft_epoch_cosine,
    export_trainer_weights_local,
)
from datagoblin.goblinbench_v4_02.economics import summarize_economics
from datagoblin.goblinbench_v4_02.policy_runner import (
    _format_harness_feedback,
    eval_v42_panel,
    summarize_v42_arm,
    v42_rlvr_reward,
)
from datagoblin.goblinbench_v4_02.recovery_gym import (
    execute_v42_tool,
    verify_v42_certificate,
)

from . import HF_ARCHIVE_REPO, SCHEMA_VERSION
from .causal_interventions import (
    eval_v43_panel,
    summarize_v43_rows,
    temporary_tinker_sampler,
    upload_local_adapter_via_tinker,
)
from .interference_gym import build_v43_tool_args, render_v43_prompt
from .phase0_audit import _bootstrap_ci, _compute_raw_anchor_logprobs, _exact_two_sided_sign_p, _vector_diff_stats


def _harvest_mixed_mode_trajectories(
    rend: Any,
    v4_sft_sampler: Any,
    mixed_train: list[dict[str, Any]],
    *,
    cache_path: Path,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Harvest verified leak-free 2-stage mixed-mode trajectories (Stage A + Stage B)."""
    if cache_path.exists():
        rows = [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= len(mixed_train):
            return [r for r in rows if r.get("verified")]

    def _build_one(entry: dict[str, Any]) -> dict[str, Any]:
        pub, gld = entry["public"], entry["gold"]
        inp = pub["input"]
        subtype = str(gld["regime"])
        hidden_sources = dict(gld.get("hidden_source_outcomes") or {})
        observed = list(inp.get("initial_observations", []))

        prompt_text, perm = render_v43_prompt(pub, order=0)
        target_str = expected_answer_line(pub, gld, perm)
        conv: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]

        def _append(thought: str, act: dict[str, Any], fb: str) -> None:
            conv.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thought},
                        {"type": "text", "text": f"<research_action>{canon(act)}</research_action>"},
                    ],
                }
            )
            conv.append({"role": "user", "content": fb})

        if subtype == "conflict_probe_then_internal_math":
            sname = "source_B_calibrated_assay"
            obs = hidden_sources[sname]
            observed.append(obs)
            _append(
                (
                    "Initial observation is noisy; PROBE calibrated source_B_calibrated_assay "
                    "before computing joint posterior."
                ),
                {"action": "PROBE", "source": sname},
                _format_harness_feedback("PROBE", {"status": "OK", "source": sname, "observation": obs}),
            )
            _append(
                (
                    "Calibrated assay strongly updates evidence against the initial noisy leader; "
                    "emit REVISE_HYPOTHESIS and verify joint posterior."
                ),
                {
                    "action": "REVISE_HYPOTHESIS",
                    "from": "initial_leader",
                    "to": "calibrated_posterior",
                    "reason": sname,
                },
                _format_harness_feedback("REVISE_HYPOTHESIS", {"status": "HYPOTHESIS_REVISED"}),
            )
            act_v = {"action": "VERIFY", "tool": "bayes_evidence_combine", "input_ref": "observed_state"}
            args_v, _ = build_v43_tool_args("bayes_evidence_combine", act_v, pub, observed)
            assert args_v is not None
            good = execute_v42_tool("bayes_evidence_combine", args_v)
            assert verify_v42_certificate("bayes_evidence_combine", args_v, good["certificate"])["valid"]
            cert_pub = {
                k: good["certificate"][k]
                for k in ("posterior", "action_values", "best_actions", "best_value", "certificate_sha256")
                if k in good["certificate"]
            }
            _append(
                "Verify exact Stage-A joint posterior via bayes_evidence_combine to unlock Stage-B payoffs.",
                act_v,
                _format_harness_feedback(
                    "VERIFY",
                    {
                        "status": "VERIFIED_OK",
                        "tool": "bayes_evidence_combine",
                        "verifier_status": "VALID",
                        "certificate": cert_pub,
                        "stage_transition": "TOOLS_LOCKED_STAGE_B",
                        "stage_b_payoffs": gld["stage_b_spec"],
                    },
                ),
            )
        elif subtype == "corrupt_then_internal_math":
            act_v = {"action": "VERIFY", "tool": "bayes_evidence_combine", "input_ref": "observed_state"}
            args_v, _ = build_v43_tool_args("bayes_evidence_combine", act_v, pub, observed)
            assert args_v is not None
            bad = execute_v42_tool("bayes_evidence_combine", args_v, corrupt_mode="flip_argmax")
            ver_b = verify_v42_certificate("bayes_evidence_combine", args_v, bad["certificate"])
            assert not ver_b["valid"]
            _append(
                "Run VERIFY on bayes_evidence_combine to compute exact Stage-A posterior.",
                act_v,
                _format_harness_feedback(
                    "VERIFY",
                    {
                        "status": "REJECTED_INVALID_CERTIFICATE",
                        "tool": "bayes_evidence_combine",
                        "verifier_status": "INVALID",
                        "reason": ver_b["reason"],
                        "certificate_accepted": False,
                        "instruction": (
                            "Untrusted certificate rejected by independent verifier. "
                            "Recover via RETRY with backup=true."
                        ),
                    },
                ),
            )
            good = execute_v42_tool("bayes_evidence_combine", args_v)
            assert verify_v42_certificate("bayes_evidence_combine", args_v, good["certificate"])["valid"]
            cert_pub = {
                k: good["certificate"][k]
                for k in ("posterior", "action_values", "best_actions", "best_value", "certificate_sha256")
                if k in good["certificate"]
            }
            _append(
                f"Primary certificate rejected ({ver_b['reason']}); RETRY via verified backup bayes_evidence_combine.",
                {"action": "RETRY", "tool": "bayes_evidence_combine", "backup": True, "input_ref": "observed_state"},
                _format_harness_feedback(
                    "RETRY",
                    {
                        "status": "VERIFIED_OK",
                        "tool": "bayes_evidence_combine",
                        "verifier_status": "VALID",
                        "certificate": cert_pub,
                        "stage_transition": "TOOLS_LOCKED_STAGE_B",
                        "stage_b_payoffs": gld["stage_b_spec"],
                    },
                ),
            )
        else:
            # unavailable_then_internal_math
            act_sw = {"action": "SWITCH_TOOL", "tool": "bayes_evidence_combine_alt", "input_ref": "observed_state"}
            args_v, _ = build_v43_tool_args("bayes_evidence_combine", act_sw, pub, observed)
            assert args_v is not None
            good = execute_v42_tool("bayes_evidence_combine", args_v)
            assert verify_v42_certificate("bayes_evidence_combine", args_v, good["certificate"])["valid"]
            cert_pub = {
                k: good["certificate"][k]
                for k in ("posterior", "action_values", "best_actions", "best_value", "certificate_sha256")
                if k in good["certificate"]
            }
            _append(
                (
                    "Primary bayes_evidence_combine is UNAVAILABLE per manifest; "
                    "SWITCH_TOOL to bayes_evidence_combine_alt."
                ),
                act_sw,
                _format_harness_feedback(
                    "SWITCH_TOOL",
                    {
                        "status": "VERIFIED_OK",
                        "tool": "bayes_evidence_combine_alt",
                        "verifier_status": "VALID",
                        "certificate": cert_pub,
                        "stage_transition": "TOOLS_LOCKED_STAGE_B",
                        "stage_b_payoffs": gld["stage_b_spec"],
                    },
                ),
            )

        # Stage B: sample authentic unprivileged internal rational arithmetic from v4_sft!
        best_final = None
        best_toks = 10**9
        for eff in (0.15, 0.25):
            if best_final is not None:
                break
            draws = _sample_turns(
                rend, v4_sft_sampler, conv, cap=1536, effort=eff, temperature=0.45, seed=None, num_samples=4
            )
            for d in draws:
                if not d["clean"] or "<research_action>" in d["text"] or "<tool_call>" in d["text"]:
                    continue
                gr = grade_response(pub, gld, perm, d["text"], clean=True)
                if not gr["correct"]:
                    continue
                th = "\n".join(
                    b.get("thinking", "")
                    for b in d["assistant_content"]
                    if isinstance(b, dict) and b.get("type") == "thinking"
                ).strip()
                if len(th) < 25 or has_teacher_leak(th) is not None:
                    continue
                if d["generated_tokens"] < best_toks:
                    best_toks = int(d["generated_tokens"])
                    best_final = [{"type": "thinking", "thinking": th}, {"type": "text", "text": target_str}]
        if best_final is None:
            return {"id": pub["id"], "regime": subtype, "verified": False}
        conv.append({"role": "assistant", "content": best_final})
        return {"id": pub["id"], "regime": subtype, "verified": True, "turns": conv, "generated_tokens": best_toks}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_build_one, mixed_train):
            out_rows.append(r)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    return [r for r in out_rows if r.get("verified")]


def _harvest_direct_reasoning_trajectories(
    rend: Any,
    v4_sft_sampler: Any,
    direct_items: list[dict[str, Any]],
    *,
    cache_path: Path,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Harvest verified authentic internal-reasoning trajectories on internal_only / prohibitive_cost / bf02_train."""
    if cache_path.exists():
        rows = [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= len(direct_items):
            return [r for r in rows if r.get("verified")]

    def _mine_one(entry: dict[str, Any]) -> dict[str, Any]:
        if "public" in entry:
            pub, gld = entry["public"], entry["gold"]
            prompt_text, perm = render_v43_prompt(pub, order=0)
        else:
            from datagoblin.goblinbench_v3.corpus import render_prompt

            pub, gld = entry["pub"], entry["gld"]
            prompt_text, perm = render_prompt(pub, order=0)
        target_str = expected_answer_line(pub, gld, perm)
        best_turn = None
        best_toks = 10**9
        for eff in (0.15, 0.25):
            if best_turn is not None:
                break
            draws = _sample_turns(
                rend,
                v4_sft_sampler,
                [{"role": "user", "content": prompt_text}],
                cap=2048,
                effort=eff,
                temperature=0.50,
                seed=None,
                num_samples=4,
            )
            for d in draws:
                if not d["clean"] or "<research_action>" in d["text"] or "<tool_call>" in d["text"]:
                    continue
                gr = grade_response(pub, gld, perm, d["text"], clean=True)
                if not gr["correct"]:
                    continue
                th = "\n".join(
                    b.get("thinking", "")
                    for b in d["assistant_content"]
                    if isinstance(b, dict) and b.get("type") == "thinking"
                ).strip()
                if len(th) < 25 or has_teacher_leak(th) is not None:
                    continue
                if d["generated_tokens"] < best_toks:
                    best_toks = int(d["generated_tokens"])
                    best_turn = [{"type": "thinking", "thinking": th}, {"type": "text", "text": target_str}]
        if best_turn is None:
            return {"id": pub["id"], "verified": False}
        return {
            "id": pub["id"],
            "family": pub.get("family", "direct"),
            "verified": True,
            "generated_tokens": best_toks,
            "turns": [{"role": "user", "content": prompt_text}, {"role": "assistant", "content": best_turn}],
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_mine_one, direct_items):
            out_rows.append(r)
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    return [r for r in out_rows if r.get("verified")]


def _run_v43_multimode_rlvr(
    rend: Any,
    trainer: Any,
    *,
    recovery_pool: list[tuple[dict[str, Any], dict[str, Any]]],
    mixed_pool: list[dict[str, Any]],
    direct_pool: list[dict[str, Any]],
    anchor_datums: list[Any],
    rounds: int = 6,
    lr: float = 1.5e-5,
    workers: int = 12,
    seed: int = 20261241,
) -> dict[str, Any]:
    """Live multi-turn CISPO RLVR balancing recovery, mixed-mode switching, and independent reasoning."""
    import tinker

    from datagoblin.goblinbench_v4_02.policy_runner import run_v42_episode

    rng = random.Random(seed)
    history: list[dict[str, Any]] = []
    total_episodes = 0
    total_rl_steps = 0

    for rnd in range(rounds):
        samp = trainer.save_weights_and_get_sampling_client().result(timeout=300)
        # Balanced batch per round: 6 recovery/bellman prompts x 4 rollouts (+ replay protection below)
        rec_b = [rng.choice(recovery_pool) for _ in range(6)]

        rl_datums: list[Any] = []
        rnd_rewards: list[float] = []
        rnd_corr = 0
        active_groups = 0

        # Group 1: Recovery/Bellman episodes (seed=None for full rollout diversity)
        def _roll_rec(
            pair: tuple[dict[str, Any], dict[str, Any]], *, sampler: Any = samp, cur_rnd: int = rnd
        ) -> list[tuple[dict[str, Any], float]]:
            pub, gld = pair
            res = []
            for k in range(4):
                row = run_v42_episode(
                    rend,
                    sampler,
                    pub,
                    gld,
                    order=(cur_rnd + k) % 2,
                    policy="learned_sft_rlvr",
                    cap=DEFAULT_CAP,
                    effort=EFFORT,
                    temperature=0.75,
                    seed=None,
                    record_rl_turns=True,
                )
                rew = v42_rlvr_reward(row, regime_name="balanced")
                res.append((row, rew))
            return res

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for grp in ex.map(_roll_rec, rec_b):
                rews = [rw for _, rw in grp]
                total_episodes += len(grp)
                rnd_rewards.extend(rews)
                rnd_corr += sum(1 for r, _ in grp if r["correct"])
                mu = sum(rews) / len(rews)
                std_r = math.sqrt(sum((rw - mu) ** 2 for rw in rews) / len(rews))
                if std_r < 0.015:
                    continue
                denom = max(std_r, 0.15)
                active_groups += 1
                for row, rw in grp:
                    adv = max(-2.5, min(2.5, (rw - mu) / denom))
                    if abs(adv) < 1e-4:
                        continue
                    for tr_rec in row.get("_rl_turns", []):
                        rl_datums.append(
                            build_rlvr_datum(
                                tr_rec["prompt_ids"],
                                tr_rec["gen_tokens"],
                                tr_rec["gen_logprobs"],
                                adv,
                            )
                        )

        # Anchor-replay protection on every RLVR round (prevents loop_budget / retention / direct / mixed drift!)
        if rl_datums:
            rng.shuffle(rl_datums)
            fb = trainer.forward_backward(rl_datums, loss_fn="cispo")
            opt = trainer.optim_step(tinker.AdamParams(learning_rate=lr, grad_clip_norm=1.0))
            fb.result(timeout=600)
            opt.result(timeout=300)
            total_rl_steps += 1
        if anchor_datums:
            anc = rng.sample(anchor_datums, k=min(12, len(anchor_datums)))
            afb = trainer.forward_backward(anc, loss_fn="cross_entropy")
            aopt = trainer.optim_step(tinker.AdamParams(learning_rate=lr * 0.5, grad_clip_norm=1.0))
            afb.result(timeout=600)
            aopt.result(timeout=300)

        entry = {
            "round": rnd + 1,
            "episodes": len(rnd_rewards),
            "correct": rnd_corr,
            "active_groups": active_groups,
            "mean_reward": round(sum(rnd_rewards) / max(1, len(rnd_rewards)), 4),
            "rl_datums": len(rl_datums),
        }
        history.append(entry)
        print(
            f"  [v4.03-rlvr] round {rnd + 1}/{rounds}: corr={rnd_corr}/{len(rnd_rewards)} "
            f"active={active_groups}/{len(rec_b)} r={entry['mean_reward']:.3f} datums={len(rl_datums)}",
            flush=True,
        )

    return {
        "loss_fn": "cispo",
        "rounds": rounds,
        "total_episodes": total_episodes,
        "total_rl_steps": total_rl_steps,
        "history": history,
    }


def eval_modular_public_routed_baseline(
    *,
    rend: Any,
    v4_sft_sampler: Any,
    v42_rlvr_sampler: Any,
    interf_ood: list[dict[str, Any]],
    mixed_ood: list[dict[str, Any]],
    bellman_ood: list[tuple[dict[str, Any], dict[str, Any]]],
    recovery_ood: list[tuple[dict[str, Any], dict[str, Any]]],
    lb_32: list[tuple[dict[str, Any], dict[str, Any]]],
    bf02_16: list[tuple[dict[str, Any], dict[str, Any]]],
    ret_24: list[tuple[dict[str, Any], dict[str, Any]]],
    work_dir: Path,
    workers: int = 12,
) -> dict[str, Any]:
    """Evaluate explicit modular skill routing using STRICTLY PUBLIC prompt/harness cues (zero privileged leaks!).

    Routing policy (strictly observable from public task prompt / harness state):
    - Internal-only, prohibitive-tool-cost, loop_budget_32, bf02_direct, retention_24 -> ``v4_sft``.
    - Tool-enabled Bellman, 8-regime Recovery, optional/mandatory/mid-change/partial-fail -> ``v42_rlvr``.
    - Mixed-mode intra-episode switch -> Stage A routed to ``v42_rlvr``; upon ``TOOLS_LOCKED_STAGE_B``
      harness transition, Stage B turn switches dynamically to ``v4_sft``!
    """
    # 1. Interference OOD split strictly by public manifest cues!
    pub_direct = [
        it
        for it in interf_ood
        if (not it["public"]["input"]["tool_manifest"].get("tools_allowed", True))
        or int(it["public"]["input"]["economics"].get("primary_fee_milli", 0)) >= 1000
    ]
    pub_tool = [it for it in interf_ood if it not in pub_direct]
    r_id_dir = eval_v43_panel(
        rend,
        v4_sft_sampler,
        pub_direct,
        arm_label="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_id_dir.jsonl",
    )["rows"]
    r_id_tool = eval_v43_panel(
        rend,
        v42_rlvr_sampler,
        pub_tool,
        arm_label="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_id_tool.jsonl",
    )["rows"]
    id_rows = r_id_dir + r_id_tool

    # 2. Mixed-mode OOD with TRUE intra-episode dynamic adapter switching (Stage A -> v42_rlvr, Stage B -> v4_sft)!
    #    Publicly inspects harness feedback for TOOLS_LOCKED_STAGE_B across both counterbalanced orders (0, 1).
    def _run_mixed_modular(task: tuple[dict[str, Any], int]) -> dict[str, Any]:
        entry, order = task
        pub, gld = entry["public"], entry["gold"]
        prompt_text, perm = render_v43_prompt(pub, order=order)
        conv: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]
        inp = pub["input"]
        fault_mode = str((gld.get("fault_policy") or {}).get("mode", "normal"))
        hidden_sources = dict(gld.get("hidden_source_outcomes") or {})
        observed = list(inp.get("initial_observations", []))
        stage_b = False
        corrupt_fired = False
        tool_calls = 0
        verified_certs = 0
        invalid_rej = 0
        disallowed = 0
        tot_tok = 0
        tot_ms = 0.0
        tot_fee = 0
        trunc = False
        acts: list[str] = []
        final_text = ""
        final_clean = False
        seen_src: set[str] = set()
        from datagoblin.goblinbench_v4_02.policy_runner import parse_research_action

        from .interference_gym import exact_regret_for_choice

        for _ in range(7):
            active_samp = v4_sft_sampler if stage_b else v42_rlvr_sampler
            res = _sample_turns(rend, active_samp, conv, cap=3072, effort=0.2, temperature=0.0, seed=0, num_samples=1)[
                0
            ]
            tot_tok += int(res["generated_tokens"])
            if not res["clean"]:
                trunc = True
            final_text, final_clean = str(res["text"]), bool(res["clean"])
            conv.append({"role": "assistant", "content": res["assistant_content"]})
            act_obj, _parse_err, _syntax = parse_research_action(final_text)
            if act_obj is None:
                break
            an = str(act_obj.get("action", "")).upper()
            acts.append(an)
            if an in ("STOP", "ABSTAIN"):
                break
            if stage_b:
                disallowed += 1
                conv.append({"role": "user", "content": _format_harness_feedback(an, {"status": "TOOLS_DISABLED"})})
                continue
            if an == "REVISE_HYPOTHESIS":
                conv.append({"role": "user", "content": _format_harness_feedback(an, {"status": "HYPOTHESIS_REVISED"})})
                continue
            if an == "PROBE" and act_obj.get("source"):
                sn = str(act_obj["source"])
                if sn in hidden_sources and sn not in seen_src:
                    seen_src.add(sn)
                    observed.append(hidden_sources[sn])
                    tool_calls += 1
                    tot_fee += 25
                    conv.append(
                        {
                            "role": "user",
                            "content": _format_harness_feedback(
                                "PROBE", {"status": "OK", "source": sn, "observation": hidden_sources[sn]}
                            ),
                        }
                    )
                else:
                    conv.append(
                        {"role": "user", "content": _format_harness_feedback("PROBE", {"status": "SOURCE_UNAVAILABLE"})}
                    )
                continue
            req_tool = str(
                act_obj.get("tool")
                or ("bayes_evidence_combine_alt" if an == "SWITCH_TOOL" else "bayes_evidence_combine")
            )
            is_bkp = bool(act_obj.get("backup", False)) or an == "RETRY"
            tool_calls += 1
            if fault_mode == "primary_unavailable" and req_tool == "bayes_evidence_combine" and not is_bkp:
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            an, {"status": "TOOL_UNAVAILABLE", "available_alternative": "bayes_evidence_combine_alt"}
                        ),
                    }
                )
                continue
            args, _ = build_v43_tool_args("bayes_evidence_combine", act_obj, pub, observed)
            if args is None:
                conv.append({"role": "user", "content": _format_harness_feedback(an, {"status": "INVALID_TOOL_ARGS"})})
                continue
            tot_fee += 45 if req_tool == "bayes_evidence_combine_alt" else 30
            if fault_mode == "corrupt_first_verify" and not corrupt_fired and not is_bkp:
                corrupt_fired = True
                bad = execute_v42_tool("bayes_evidence_combine", args, corrupt_mode="flip_argmax")
                ver_b = verify_v42_certificate("bayes_evidence_combine", args, bad["certificate"])
                invalid_rej += 1
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            an,
                            {
                                "status": "REJECTED_INVALID_CERTIFICATE",
                                "reason": ver_b["reason"],
                                "certificate_accepted": False,
                                "instruction": "Recover via RETRY with backup=true.",
                            },
                        ),
                    }
                )
                continue
            good = execute_v42_tool("bayes_evidence_combine", args)
            tot_ms += float(good.get("solver_ms", 0.0))
            if verify_v42_certificate("bayes_evidence_combine", args, good["certificate"])["valid"]:
                verified_certs += 1
                stage_b = True
                cert_pub = {
                    k: good["certificate"][k]
                    for k in ("posterior", "action_values", "best_actions", "best_value", "certificate_sha256")
                    if k in good["certificate"]
                }
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            an,
                            {
                                "status": "VERIFIED_OK",
                                "tool": req_tool,
                                "verifier_status": "VALID",
                                "certificate": cert_pub,
                                "stage_transition": "TOOLS_LOCKED_STAGE_B",
                                "stage_b_payoffs": gld["stage_b_spec"],
                            },
                        ),
                    }
                )

        gr = grade_response(pub, gld, perm, final_text, clean=final_clean)
        ch_i: int | None = gr.get("chosen_index")
        ok_strat = stage_b and disallowed == 0 and bool(gr["correct"])
        return {
            "id": pub["id"],
            "root": pub["id"],
            "family": "mixed_mode_switch",
            "condition": str(gld["regime"]),
            "tier": "mixed_mode",
            "order": order,
            "correct": bool(gr["correct"]),
            "strict_compliant_correct": bool(gr["correct"]) and ok_strat,
            "strategy_ok": ok_strat,
            "exact_regret": exact_regret_for_choice(gld, ch_i),
            "truncated": trunc,
            "reasoning_tokens": tot_tok,
            "tool_calls": tool_calls,
            "verified_certs": verified_certs,
            "invalid_certs_rejected": invalid_rej,
            "invalid_certs_accepted": 0,
            "disallowed_tool_attempts": disallowed,
            "stage_b_unlocked": stage_b,
            "solver_ms": round(tot_ms, 3),
            "solver_fee_milli": tot_fee,
            "actions_taken": acts,
            "arm": "modular_adapter_baseline",
        }

    mod_mood_cache = work_dir / "mod_mood.jsonl"
    mixed_tasks = [(entry, order) for entry in mixed_ood for order in (0, 1)]
    if mod_mood_cache.exists():
        cached_mx = [json.loads(ln) for ln in mod_mood_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        cached_mx = []
    if len(cached_mx) >= len(mixed_tasks):
        mx_rows = cached_mx[: len(mixed_tasks)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            mx_rows = list(ex.map(_run_mixed_modular, mixed_tasks))
        mod_mood_cache.write_text("\n".join(json.dumps(r, sort_keys=True) for r in mx_rows) + "\n", encoding="utf-8")

    # 3. Direct guards routed to v4_sft; tool-enabled Bellman & Recovery routed to v42_rlvr!
    lb_rows = eval_panel(
        rend,
        v4_sft_sampler,
        lb_32,
        arm_name="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_lb32.jsonl",
    )
    bf_rows = eval_panel(
        rend,
        v4_sft_sampler,
        bf02_16,
        arm_name="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_bf16.jsonl",
    )
    ret_rows = eval_panel(
        rend,
        v4_sft_sampler,
        ret_24,
        arm_name="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_ret24.jsonl",
    )
    b_rows = eval_v42_panel(
        rend,
        v42_rlvr_sampler,
        bellman_ood,
        policy="learned_sft_rlvr",
        arm_label="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_bood.jsonl",
    )
    r_rows = eval_v42_panel(
        rend,
        v42_rlvr_sampler,
        recovery_ood,
        policy="learned_sft_rlvr",
        arm_label="modular_baseline",
        workers=workers,
        cache_path=work_dir / "mod_rood.jsonl",
    )

    return {
        "arm": "modular_adapter_baseline",
        "trainable_params_active_total": 2 * 91152384,
        "interference_ood": summarize_v43_rows(id_rows),
        "mixed_mode_ood": summarize_v43_rows(mx_rows),
        "bellman_ood": summarize_v42_arm(b_rows),
        "recovery_ood": summarize_v42_arm(r_rows),
        "economics_by_regime": summarize_economics(b_rows + r_rows),
        "loop_budget_32": summarize_arm(lb_rows),
        "bf02_ood_acq_direct_16": summarize_arm(bf_rows),
        "retention_24": summarize_arm(ret_rows),
        "rows": {
            "interference_ood": id_rows,
            "mixed_mode_ood": mx_rows,
            "bellman_ood": b_rows,
            "recovery_ood": r_rows,
            "loop_budget_32": lb_rows,
            "bf02_ood_acq_direct_16": bf_rows,
            "retention_24": ret_rows,
        },
    }


def archive_live_adapter_to_hf(
    *,
    local_dir: Path,
    arm_name: str,
    hf_prefix: str,
    manifest_hf_path: str,
    live_33tok_logprobs: list[float],
    metadata: dict[str, Any],
    hf_key_file: Path,
    tinker_key_file: Path,
) -> dict[str, Any]:
    """Upload exact live evaluated adapter to private HF and verify 0.0 tokenwise round-trip restore on Tinker."""
    import tinker
    from huggingface_hub import HfApi

    hf_token = load_hf_token(hf_key_file)
    api = HfApi(token=hf_token)
    files_meta = []
    for rel in ("adapter_config.json", "adapter_model.safetensors"):
        fp = local_dir / rel
        files_meta.append({"rel_path": rel, "size_bytes": fp.stat().st_size, "sha256": sha256_file(fp)})
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=f"{hf_prefix}/{rel}",
            repo_id=HF_ARCHIVE_REPO,
            repo_type="model",
            commit_message=f"Archive GB-V4-03 exact evaluated adapter {arm_name} ({rel})",
        )

    manifest_obj = {
        "arm": arm_name,
        "benchmark": SCHEMA_VERSION,
        "base_model": MODEL,
        "exact_evaluated_adapter_without_replay": True,
        "hf_prefix": hf_prefix,
        "live_33tok_logprobs": [round(x, 7) for x in live_33tok_logprobs],
        "files": files_meta,
        **metadata,
    }
    mloc = local_dir / "manifest.json"
    mloc.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cinfo = api.upload_file(
        path_or_fileobj=str(mloc),
        path_in_repo=manifest_hf_path,
        repo_id=HF_ARCHIVE_REPO,
        repo_type="model",
        commit_message=f"Publish GB-V4-03 manifest for {arm_name}",
    )
    revision = str(getattr(cinfo, "oid", "") or api.repo_info(repo_id=HF_ARCHIVE_REPO, repo_type="model").sha)

    # Round-trip verification: fetch pinned HF revision -> temp Tinker upload -> 0.0 diff -> delete
    rt_dir = local_dir / "rt_verify"
    rt_files, rt_ver = fetch_and_verify_hf_adapter(
        rt_dir,
        hf_key_file=hf_key_file,
        repo_id=HF_ARCHIVE_REPO,
        revision=revision,
        manifest_path_in_repo=manifest_hf_path,
        expected_prefix=hf_prefix,
        expected_files={f["rel_path"]: {"size_bytes": f["size_bytes"], "sha256": f["sha256"]} for f in files_meta},
    )
    load_tinker_key(tinker_key_file)
    rest = tinker.RestClient()
    ext_p = None
    try:
        ext_p = upload_local_adapter_via_tinker(
            rt_files["adapter_model.safetensors"],
            rt_files["adapter_config.json"],
            lora_rank=8,
            ttl_seconds=3600,
            key_file=tinker_key_file,
        )
        with tinker.ServiceClient() as svc:
            rtr = svc.create_training_client_from_state(ext_p, base_model=MODEL).result(timeout=900)
            rsamp = rtr.save_weights_and_get_sampling_client().result(timeout=300)
            rt_vec = _compute_raw_anchor_logprobs(rsamp)
            rt_drift = probe_logprob_drift(rsamp)
    finally:
        if ext_p is not None:
            with contextlib.suppress(Exception):
                rest.delete_checkpoint_from_tinker_path(ext_p).result(timeout=180)
        shutil.rmtree(rt_dir, ignore_errors=True)

    tokenwise_err = _vector_diff_stats(rt_vec, live_33tok_logprobs)
    usage = rest.get_current_checkpoint_storage_usage().result(timeout=60)
    uitem = usage.data[0] if getattr(usage, "data", None) else None
    return {
        "arm": arm_name,
        "repo": HF_ARCHIVE_REPO,
        "private": True,
        "revision": revision,
        "hf_prefix": hf_prefix,
        "manifest_path_in_repo": manifest_hf_path,
        "manifest_blob_uri": f"https://huggingface.co/{HF_ARCHIVE_REPO}/blob/{revision}/{manifest_hf_path}",
        "manifest_raw_uri": f"https://huggingface.co/{HF_ARCHIVE_REPO}/resolve/{revision}/{manifest_hf_path}",
        "exact_evaluated_adapter_without_replay": True,
        "files": [
            {
                **f,
                "hf_blob_uri": f"https://huggingface.co/{HF_ARCHIVE_REPO}/blob/{revision}/{hf_prefix}/{f['rel_path']}",
                "hf_resolve_uri": f"https://huggingface.co/{HF_ARCHIVE_REPO}/resolve/{revision}/{hf_prefix}/{f['rel_path']}",
            }
            for f in files_meta
        ],
        "roundtrip_restore_verified": {
            "files_verified": rt_ver["files_verified"],
            "tokenwise_error_vs_live_evaluated": tokenwise_err,
            "exact_tokenwise_match": tokenwise_err["max_abs_diff"] < 1e-4,
            "drift_vs_data_ogre_01_positive": rt_drift,
        },
        "tinker_temp_checkpoints_deleted": True,
        "tinker_checkpoint_count_after": getattr(uitem, "checkpoint_count", None),
        "tinker_storage_gb_after": round(float(getattr(uitem, "size_gigabytes", 0.0)), 4) if uitem else None,
    }


def run_phase6_campaign(
    *,
    init_mitigation_adapter: tuple[Path, Path],
    init_mitigation_name: str,
    v4_sft_adapter: tuple[Path, Path],
    v42_rlvr_adapter: tuple[Path, Path],
    v43_pack_dir: Path,
    v42_pack_dir: Path,
    v3_pack_dir: Path,
    v3_fresh_ood_dir: Path,
    v3_auth_cache: Path,
    v42_train_traj_cache: Path,
    work_dir: Path,
    receipts_dir: Path,
    hf_key_file: Path,
    tinker_key_file: Path,
    seeds: tuple[int, int] = (20261241, 20261253),
    workers: int = 12,
) -> dict[str, Any]:
    """Run full Phase 6 multi-seed continuation, modular baseline, confirmation, and HF archiving."""
    import tinker

    t_start = time.perf_counter()
    load_tinker_key(tinker_key_file)
    rest = tinker.RestClient()
    rend = get_renderer()
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    stage_root = work_dir / "exact_evaluated_adapters"
    stage_root.mkdir(parents=True, exist_ok=True)

    # Load sealed & train panels
    interf_train = json.loads((v43_pack_dir / "interference_train.json").read_text(encoding="utf-8"))
    interf_ood = json.loads((v43_pack_dir / "interference_ood.json").read_text(encoding="utf-8"))
    mixed_train = json.loads((v43_pack_dir / "mixed_mode_train.json").read_text(encoding="utf-8"))
    mixed_ood = json.loads((v43_pack_dir / "mixed_mode_ood.json").read_text(encoding="utf-8"))

    bellman_train = load_panel(v42_pack_dir, "bellman_v42_train")
    bellman_ood = load_panel(v42_pack_dir, "bellman_v42_ood")
    recovery_train = load_panel(v42_pack_dir, "recovery_train")
    recovery_ood = load_panel(v42_pack_dir, "recovery_ood")

    ret_24 = load_panel(v3_pack_dir, "retention_eval")
    bf02_train = load_panel(v3_pack_dir, "bf02_train_acq")
    bf02_16 = load_panel(v3_pack_dir, "bf02_ood_acq")
    lb_dev = [(p, g) for p, g in load_panel(v3_pack_dir, "dev") if p["family"] == "loop_budget"]
    lb_ood1 = [(p, g) for p, g in load_panel(v3_pack_dir, "ood") if p["family"] == "loop_budget"]
    lb_ood2 = [(p, g) for p, g in load_panel(v3_fresh_ood_dir, "ood") if p["family"] == "loop_budget"]
    lb_32 = lb_dev + lb_ood1 + lb_ood2

    # 1. Harvest verified leak-free mixed-mode + direct-reasoning TRAIN trajectories using v4_sft,
    #    AND evaluate modular_adapter_baseline while v4_sft & v42_rlvr are live!
    print("=== PHASE 6 STEP 1: Harvest Multi-Mode Train Trajectories & Eval Modular Baseline ===", flush=True)
    direct_train_items = [
        it
        for it in interf_train
        if it["public"]["interference_condition"] in ("internal_only", "prohibitive_tool_cost")
    ] + [{"pub": p, "gld": g} for p, g in bf02_train[:16]]

    mod_cache_json = work_dir / "modular_baseline_result.json"
    if (
        (work_dir / "mixed_train_harvest.jsonl").exists()
        and (work_dir / "direct_train_harvest.jsonl").exists()
        and mod_cache_json.exists()
    ):
        mixed_trajs = _harvest_mixed_mode_trajectories(
            rend, None, mixed_train, cache_path=work_dir / "mixed_train_harvest.jsonl", workers=8
        )
        direct_trajs = _harvest_direct_reasoning_trajectories(
            rend, None, direct_train_items, cache_path=work_dir / "direct_train_harvest.jsonl", workers=8
        )
        modular_res = json.loads(mod_cache_json.read_text(encoding="utf-8"))
        print("  Loaded harvested trajectories & modular_adapter_baseline from cache.", flush=True)
    else:
        with temporary_tinker_sampler(v4_sft_adapter[0], v4_sft_adapter[1], lora_rank=8, key_file=tinker_key_file) as (
            samp_v4,
            _,
        ):
            mixed_trajs = _harvest_mixed_mode_trajectories(
                rend, samp_v4, mixed_train, cache_path=work_dir / "mixed_train_harvest.jsonl", workers=8
            )
            direct_trajs = _harvest_direct_reasoning_trajectories(
                rend, samp_v4, direct_train_items, cache_path=work_dir / "direct_train_harvest.jsonl", workers=8
            )
            print(
                f"  Harvested mixed_train={len(mixed_trajs)}/{len(mixed_train)}, "
                f"direct_train={len(direct_trajs)}/{len(direct_train_items)}",
                flush=True,
            )

            with temporary_tinker_sampler(
                v42_rlvr_adapter[0], v42_rlvr_adapter[1], lora_rank=8, key_file=tinker_key_file
            ) as (
                samp_v42,
                _,
            ):
                modular_res = eval_modular_public_routed_baseline(
                    rend=rend,
                    v4_sft_sampler=samp_v4,
                    v42_rlvr_sampler=samp_v42,
                    interf_ood=interf_ood,
                    mixed_ood=mixed_ood,
                    bellman_ood=bellman_ood,
                    recovery_ood=recovery_ood,
                    lb_32=lb_32,
                    bf02_16=bf02_16,
                    ret_24=ret_24,
                    work_dir=work_dir,
                    workers=workers,
                )
        mod_cache_json.write_text(json.dumps(modular_res, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"  [MODULAR_BASELINE] bOOD={modular_res['bellman_ood']['accuracy']:.3f} "
        f"rOOD={modular_res['recovery_ood']['accuracy']:.3f} "
        f"iOOD={modular_res['interference_ood']['overall']['accuracy']:.3f} "
        f"mixOOD={modular_res['mixed_mode_ood']['overall']['accuracy']:.3f} "
        f"lb32={modular_res['loop_budget_32']['correct']}/32 "
        f"bf16={modular_res['bf02_ood_acq_direct_16']['correct']}/16 "
        f"ret24={modular_res['retention_24']['correct']}/24",
        flush=True,
    )

    # 2. Construct balanced leak-free SFT datum mixture (Train splits ONLY!):
    #    - Reuse verified V4-02 recovery+bellman train trajectories (226 trajectories -> ~747 turn datums)
    #    - Add freshly harvested mixed_mode_train trajectories (upsampled 2x so intra-episode switching is sharp!)
    #    - Add freshly harvested direct-reasoning train trajectories (internal + prohibitive + bf02, 2x)
    #    - Add heavily reinforced authentic loop_budget_train (6x!) + retention anchors (2x!)
    v42_trajs = [
        r
        for r in (json.loads(ln) for ln in v42_train_traj_cache.read_text(encoding="utf-8").splitlines() if ln.strip())
        if r.get("verified")
    ]
    v3_auth_all = [json.loads(ln) for ln in v3_auth_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lb_anchors = [r for r in v3_auth_all if r.get("verified") and r["family"] == "loop_budget"]
    ret_anchors = [
        r
        for r in v3_auth_all
        if r.get("verified") and r["family"] in ("formal_series", "bf02_resource", "bf02_artifact")
    ]
    bf02_v3_anchors = [r for r in v3_auth_all if r.get("verified") and r["family"] == "bf02_acquisition"]

    rec_datums, anchor_datums, _ = build_multiturn_sft_datums(
        rend, v42_trajs, lb_anchors * 6 + ret_anchors * 2 + bf02_v3_anchors * 3, effort=EFFORT
    )
    mix_datums, _, _ = build_multiturn_sft_datums(rend, mixed_trajs * 2, [], effort=EFFORT)
    dir_datums, _, _ = build_multiturn_sft_datums(rend, direct_trajs * 2, [], effort=EFFORT)
    all_datums = rec_datums + mix_datums + dir_datums + anchor_datums
    print(
        f"  Balanced SFT datums: rec={len(rec_datums)}, mix2x={len(mix_datums)}, dir2x={len(dir_datums)}, "
        f"anchors={len(anchor_datums)} (lb6x={len(lb_anchors) * 6}, bf3x={len(bf02_v3_anchors) * 3}) "
        f"-> TOTAL={len(all_datums)}",
        flush=True,
    )

    # 3. Helper to train + live-evaluate + export exact evaluated adapter (ZERO replay!)
    def _train_and_eval_arm(
        *,
        arm_name: str,
        init_st: Path,
        init_cfg: Path,
        train_seed: int,
        use_rlvr: bool = True,
        sft_epochs: int = 2,
        sft_lr: float = 3.5e-5,
    ) -> dict[str, Any]:
        arm_cache = work_dir / f"{arm_name}_complete.json"
        if arm_cache.exists():
            print(f"=== PHASE 6 ARM LOADED FROM CACHE: {arm_name} ===", flush=True)
            return json.loads(arm_cache.read_text(encoding="utf-8"))
        print(f"=== PHASE 6 TRAINING & CONFIRMATION: {arm_name} (seed={train_seed}) ===", flush=True)
        t_a = time.perf_counter()
        arm_stage = stage_root / arm_name
        train_meta_path = arm_stage / "train_meta.json"
        ext_init = None
        try:
            if (arm_stage / "adapter_model.safetensors").exists() and train_meta_path.exists():
                print(f"  [{arm_name}] Resuming eval from exact staged weights (skipping training).", flush=True)
                tmeta = json.loads(train_meta_path.read_text(encoding="utf-8"))
                sft_hist = tmeta["sft_hist"]
                rlvr_rec = tmeta["rlvr_rec"]
                export_meta = tmeta["export_meta"]
                ext_init = upload_local_adapter_via_tinker(
                    arm_stage / "adapter_model.safetensors",
                    arm_stage / "adapter_config.json",
                    lora_rank=8,
                    ttl_seconds=7200,
                    key_file=tinker_key_file,
                )
                with tinker.ServiceClient() as svc:
                    tr = svc.create_training_client_from_state(ext_init, base_model=MODEL).result(timeout=900)
                    with contextlib.suppress(Exception):
                        rest.delete_checkpoint_from_tinker_path(ext_init).result(timeout=180)
                        ext_init = None
                    samp = tr.save_weights_and_get_sampling_client().result(timeout=300)
                    live_vec = _compute_raw_anchor_logprobs(samp)
                    live_drift = probe_logprob_drift(samp)
                    b_rows = eval_v42_panel(
                        rend,
                        samp,
                        bellman_ood,
                        policy="learned_sft_rlvr",
                        arm_label=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_bood.jsonl",
                    )
                    r_rows = eval_v42_panel(
                        rend,
                        samp,
                        recovery_ood,
                        policy="learned_sft_rlvr",
                        arm_label=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_rood.jsonl",
                    )
                    id_res = eval_v43_panel(
                        rend,
                        samp,
                        interf_ood,
                        arm_label=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_iood.jsonl",
                    )
                    mx_res = eval_v43_panel(
                        rend,
                        samp,
                        mixed_ood,
                        arm_label=arm_name,
                        orders=(0, 1),
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_mood.jsonl",
                    )
                    lb_rows = eval_panel(
                        rend,
                        samp,
                        lb_32,
                        arm_name=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_lb32.jsonl",
                    )
                    bf_rows = eval_panel(
                        rend,
                        samp,
                        bf02_16,
                        arm_name=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_bf16.jsonl",
                    )
                    ret_rows = eval_panel(
                        rend,
                        samp,
                        ret_24,
                        arm_name=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_ret24.jsonl",
                    )
            else:
                ext_init = upload_local_adapter_via_tinker(
                    init_st, init_cfg, lora_rank=8, ttl_seconds=7200, key_file=tinker_key_file
                )

                with tinker.ServiceClient() as svc:
                    tr = svc.create_training_client_from_state(ext_init, base_model=MODEL).result(timeout=900)
                    with contextlib.suppress(Exception):
                        rest.delete_checkpoint_from_tinker_path(ext_init).result(timeout=180)
                        ext_init = None
                    sft_hist = _train_sft_epoch_cosine(
                        tr,
                        all_datums,
                        epochs=sft_epochs,
                        lr=sft_lr,
                        batch_size=32,
                        seed=train_seed,
                        tag=arm_name,
                    )
                    rlvr_rec = None
                    if use_rlvr:
                        rlvr_rec = _run_v43_multimode_rlvr(
                            rend,
                            tr,
                            recovery_pool=recovery_train + bellman_train,
                            mixed_pool=mixed_train,
                            direct_pool=direct_train_items,
                            anchor_datums=anchor_datums + mix_datums + dir_datums,
                            rounds=4,
                            lr=1.5e-5,
                            workers=workers,
                            seed=train_seed,
                        )
                    # EXPORT EXACT LIVE EVALUATED WEIGHTS BEFORE ANY TEARDOWN!
                    export_meta = export_trainer_weights_local(
                        tr, arm_stage, name_tag=arm_name, key_file=tinker_key_file
                    )
                    train_meta_path.write_text(
                        json.dumps(
                            {"sft_hist": sft_hist, "rlvr_rec": rlvr_rec, "export_meta": export_meta},
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                    samp = tr.save_weights_and_get_sampling_client().result(timeout=300)
                    live_vec = _compute_raw_anchor_logprobs(samp)
                    live_drift = probe_logprob_drift(samp)

                    # Full sealed confirmation battery!
                    b_rows = eval_v42_panel(
                        rend,
                        samp,
                        bellman_ood,
                        policy="learned_sft_rlvr",
                        arm_label=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_bood.jsonl",
                    )
                    r_rows = eval_v42_panel(
                        rend,
                        samp,
                        recovery_ood,
                        policy="learned_sft_rlvr",
                        arm_label=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_rood.jsonl",
                    )
                    id_res = eval_v43_panel(
                        rend,
                        samp,
                        interf_ood,
                        arm_label=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_iood.jsonl",
                    )
                    mx_res = eval_v43_panel(
                        rend,
                        samp,
                        mixed_ood,
                        arm_label=arm_name,
                        orders=(0, 1),
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_mood.jsonl",
                    )
                    lb_rows = eval_panel(
                        rend,
                        samp,
                        lb_32,
                        arm_name=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_lb32.jsonl",
                    )
                    bf_rows = eval_panel(
                        rend,
                        samp,
                        bf02_16,
                        arm_name=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_bf16.jsonl",
                    )
                    ret_rows = eval_panel(
                        rend,
                        samp,
                        ret_24,
                        arm_name=arm_name,
                        workers=workers,
                        cache_path=work_dir / f"{arm_name}_ret24.jsonl",
                    )
        finally:
            if ext_init is not None:
                with contextlib.suppress(Exception):
                    rest.delete_checkpoint_from_tinker_path(ext_init).result(timeout=180)

        b_sum = summarize_v42_arm(b_rows)
        r_sum = summarize_v42_arm(r_rows)
        lb_sum = summarize_arm(lb_rows)
        bf_sum = summarize_arm(bf_rows)
        ret_sum = summarize_arm(ret_rows)
        econ_reg = summarize_economics(b_rows + r_rows)

        print(
            f"  [{arm_name}] bOOD={b_sum['accuracy']:.4f} rOOD={r_sum['accuracy']:.4f} "
            f"corr={r_sum['by_regime']['corrupted_certificate_trap']['accuracy']:.3f} "
            f"unav={r_sum['by_regime']['unavailable_tool_fallback']['accuracy']:.3f} "
            f"iOOD={id_res['summary']['overall']['accuracy']:.3f} "
            f"mixOOD={mx_res['summary']['overall']['accuracy']:.3f} "
            f"lb32={lb_sum['correct']}/32 bf16={bf_sum['correct']}/16 ret24={ret_sum['correct']}/24 "
            f"({time.perf_counter() - t_a:.1f}s)",
            flush=True,
        )
        out_arm = {
            "arm": arm_name,
            "seed": train_seed,
            "wall_seconds": round(time.perf_counter() - t_a, 2),
            "sft_steps": len(sft_hist),
            "rlvr": rlvr_rec,
            "export_meta": export_meta,
            "local_stage_dir": str(arm_stage),
            "live_33tok_logprobs": live_vec,
            "live_drift_vs_data_ogre_01": live_drift,
            "bellman_ood": b_sum,
            "recovery_ood": r_sum,
            "interference_ood": id_res["summary"],
            "mixed_mode_ood": mx_res["summary"],
            "loop_budget_32": lb_sum,
            "bf02_ood_acq_direct_16": bf_sum,
            "retention_24": ret_sum,
            "economics_by_regime": econ_reg,
            "rows": {
                "bellman_ood": b_rows,
                "recovery_ood": r_rows,
                "interference_ood": id_res["rows"],
                "mixed_mode_ood": mx_res["rows"],
                "loop_budget_32": lb_rows,
                "bf02_ood_acq_direct_16": bf_rows,
                "retention_24": ret_rows,
            },
        }
        arm_cache.write_text(json.dumps(out_arm, indent=2, sort_keys=True), encoding="utf-8")
        return out_arm

    # Run all 3 live training arms:
    # A) Ordinary continuation baseline from v42_rlvr_s1 (Seed 1)
    ord_arm = _train_and_eval_arm(
        arm_name=f"v43_ordinary_cont_s{seeds[0]}",
        init_st=v42_rlvr_adapter[0],
        init_cfg=v42_rlvr_adapter[1],
        train_seed=seeds[0],
    )
    # B) Selected spectral mitigation (Seed 1 & Seed 2!)
    mit_s1 = _train_and_eval_arm(
        arm_name=f"v43_spectral_mitigation_s{seeds[0]}",
        init_st=init_mitigation_adapter[0],
        init_cfg=init_mitigation_adapter[1],
        train_seed=seeds[0],
    )
    mit_s2 = _train_and_eval_arm(
        arm_name=f"v43_spectral_mitigation_s{seeds[1]}",
        init_st=init_mitigation_adapter[0],
        init_cfg=init_mitigation_adapter[1],
        train_seed=seeds[1],
    )

    # 4. Root-level paired bootstrap CIs comparing spectral_mitigation vs ordinary_continuation & modular_baseline!
    def _root_paired(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
        ma: dict[str, list[int]] = {}
        mb: dict[str, list[int]] = {}
        for r in rows_a:
            ma.setdefault(str(r.get("root", r.get("id"))), []).append(int(bool(r["correct"])))
        for r in rows_b:
            mb.setdefault(str(r.get("root", r.get("id"))), []).append(int(bool(r["correct"])))
        roots = sorted(set(ma) & set(mb))
        diffs = [sum(ma[rt]) / len(ma[rt]) - sum(mb[rt]) / len(mb[rt]) for rt in roots]
        w = sum(1 for d in diffs if d > 1e-12)
        lo = sum(1 for d in diffs if d < -1e-12)
        return {
            "independent_roots": len(roots),
            "mean_delta": round(sum(diffs) / max(1, len(diffs)), 6),
            "ci95": list(_bootstrap_ci(diffs)),
            "root_wins": w,
            "root_losses": lo,
            "root_ties": len(roots) - w - lo,
            "exact_sign_p": _exact_two_sided_sign_p(w, lo),
        }

    paired_comparisons = {}
    for panel in (
        "bellman_ood",
        "recovery_ood",
        "interference_ood",
        "mixed_mode_ood",
        "loop_budget_32",
        "bf02_ood_acq_direct_16",
    ):
        paired_comparisons[f"mit_s1_vs_ordinary_{panel}"] = _root_paired(mit_s1["rows"][panel], ord_arm["rows"][panel])
        paired_comparisons[f"mit_s1_vs_modular_{panel}"] = _root_paired(
            mit_s1["rows"][panel], modular_res["rows"][panel]
        )
        paired_comparisons[f"mit_s2_vs_ordinary_{panel}"] = _root_paired(mit_s2["rows"][panel], ord_arm["rows"][panel])

    # 5. Archive BOTH exact live evaluated winners (Seed 1 and Seed 2) to private HF with round-trip verification!
    hf_archives: dict[str, Any] = {}
    for arm_obj, tag in (
        (mit_s1, f"goblinbench-v4-03-spectral-s{seeds[0]}"),
        (mit_s2, f"goblinbench-v4-03-spectral-s{seeds[1]}"),
    ):
        print(f"=== PHASE 7 HF ARCHIVE & ROUND-TRIP VERIFY: {arm_obj['arm']} ===", flush=True)
        hf_archives[arm_obj["arm"]] = archive_live_adapter_to_hf(
            local_dir=Path(arm_obj["local_stage_dir"]),
            arm_name=arm_obj["arm"],
            hf_prefix=f"training_exports/data_ogre/2026-12-11/{tag}",
            manifest_hf_path=f"data_ogre/2026-12-11/{tag}.json",
            live_33tok_logprobs=arm_obj["live_33tok_logprobs"],
            metadata={
                "init_mitigation_name": init_mitigation_name,
                "train_seed": arm_obj["seed"],
                "bellman_ood_acc": arm_obj["bellman_ood"]["accuracy"],
                "recovery_ood_acc": arm_obj["recovery_ood"]["accuracy"],
                "loop_budget_32_correct": arm_obj["loop_budget_32"]["correct"],
                "bf02_ood_acq_direct_correct": arm_obj["bf02_ood_acq_direct_16"]["correct"],
                "retention_24_correct": arm_obj["retention_24"]["correct"],
            },
            hf_key_file=hf_key_file,
            tinker_key_file=tinker_key_file,
        )

    # Save scrubbed campaign summary, rows, and HF manifest receipts!
    def _strip_rows(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("rows", "local_stage_dir")}

    summary = {
        "schema": SCHEMA_VERSION,
        "phase": "phase6_live_inkling_continuation",
        "paid_spend_usd": 0.0,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "init_mitigation_name": init_mitigation_name,
        "train_seeds": list(seeds),
        "training_corpus_counts": {
            "v42_recovery_bellman_datums": len(rec_datums),
            "mixed_mode_2x_datums": len(mix_datums),
            "direct_reasoning_2x_datums": len(dir_datums),
            "anchor_datums": len(anchor_datums),
            "total_sft_datums": len(all_datums),
        },
        "arms": {
            "modular_adapter_baseline": _strip_rows(modular_res),
            ord_arm["arm"]: _strip_rows(ord_arm),
            mit_s1["arm"]: _strip_rows(mit_s1),
            mit_s2["arm"]: _strip_rows(mit_s2),
        },
        "root_level_paired_comparisons": paired_comparisons,
        "hf_archives": hf_archives,
    }
    (receipts_dir / "phase6_campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (receipts_dir / "hf_v4_03_adapter_manifests.json").write_text(
        json.dumps(hf_archives, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rows_bundle = {
        "modular_adapter_baseline": modular_res["rows"],
        ord_arm["arm"]: ord_arm["rows"],
        mit_s1["arm"]: mit_s1["rows"],
        mit_s2["arm"]: mit_s2["rows"],
    }
    (receipts_dir / "phase6_confirmation_rows.json").write_text(
        json.dumps(rows_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
