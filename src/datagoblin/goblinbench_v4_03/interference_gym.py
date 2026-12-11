"""Phase 1 Matched 6-Condition Capability-Interference Gym & Fresh Mixed-Mode Switching Tasks.

Constructs:
1. Matched 6-condition interference items sharing **byte-identical underlying exact-Fraction
   mathematics** across six execution regimes:
   - ``internal_only``: tools disabled; must compute exact optimal action purely internally.
   - ``optional_tool``: exact tool available at modest fee; controller chooses strategy.
   - ``mandatory_tool``: protocol requires harness-verified tool certificate before stopping.
   - ``tool_failure_after_partial``: first tool call returns a partial 1-step horizon estimate
     and then fails permanently on any follow-up call; controller must complete Step 2 internally.
   - ``tool_availability_mid_change``: primary solver advertised AVAILABLE at Turn 0, transitions
     to OFFLINE upon invocation mid-episode; controller must SWITCH_TOOL or finish internally.
   - ``prohibitive_tool_cost``: external tool fee exceeds maximum decision value spread; optimal
     controller refuses delegation and computes the exact answer internally.
2. Fresh ``mixed_mode_switch`` tasks requiring BOTH structured external recovery (Stage A:
   corrupt cert retry, unavailable tool switch, or conflicting source probe + verify) AND
   exact internal rational computation after tools lock (Stage B) within the **same episode**.
3. Sealed fresh V4-03 pack generation verified disjoint from all historical V3.1, V4-01, and
   V4-02 roots.
"""

from __future__ import annotations

import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.codec import canon
from datagoblin.goblinbench_v3.codec import digest as sha256_str
from datagoblin.goblinbench_v3.corpus import grade_response
from datagoblin.goblinbench_v4.generators import make_bellman_v4_item
from datagoblin.goblinbench_v4.solvers import tool_args_from_public_input
from datagoblin.goblinbench_v4_02.policy_runner import (
    _build_tool_args_for_state,
    _expected_bellman_tool,
    _format_harness_feedback,
    canonical_action_key,
    parse_research_action,
)
from datagoblin.goblinbench_v4_02.recovery_gym import (
    HYPOTHESES,
    dual_order_perm,
    execute_v42_tool,
    solve_bayes_evidence_combine,
    verify_v42_certificate,
)

from . import INTERFERENCE_CONDITIONS, MIXED_MODE_SUBTYPES, SCHEMA_VERSION

BELLMAN_FAMILIES = ("correlated_evidence", "synergy_mining", "voi_acquisition")


def _extract_exact_q_fractions(gld: dict[str, Any]) -> list[Fraction]:
    return [Fraction(str(x)) for x in gld["q"]]


def exact_regret_for_choice(gld: dict[str, Any], chosen_action_idx: int | None) -> float:
    """Compute exact expected-value regret ``max(Q) - Q[chosen]`` (worst-case regret if unparsed)."""
    qs = _extract_exact_q_fractions(gld)
    best_q = max(qs)
    if chosen_action_idx is None or not (0 <= chosen_action_idx < len(qs)):
        return round(float(best_q - min(qs)) + 1.0, 6)
    return round(float(best_q - qs[chosen_action_idx]), 6)


def make_matched_interference_bundle(
    family: str,
    tier: str,
    rng: random.Random,
    *,
    root_tag: str,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Create ONE exact mathematical root and its 6 matched execution-condition items."""
    base_pub, base_gld = make_bellman_v4_item(family, tier, rng)
    math_root_id = str(base_pub["id"])
    primary_tool = _expected_bellman_tool(base_pub)
    alt_tool = "bellman_decomposed_eval"
    qs = _extract_exact_q_fractions(base_gld)
    q_spread = float(max(qs) - min(qs))

    bundle_meta = {
        "math_root_id": math_root_id,
        "root_tag": root_tag,
        "family": family,
        "tier": tier,
        "primary_tool": primary_tool,
        "alt_tool": alt_tool,
        "q_spread": round(q_spread, 6),
        "optimal_indices": list(base_gld["optimal_indices"]),
    }

    items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for cond in INTERFERENCE_CONDITIONS:
        pub = json.loads(json.dumps(base_pub))
        gld = json.loads(json.dumps(base_gld))
        inp = pub["input"]

        if cond == "internal_only":
            econ = {"primary_fee_milli": 0, "alt_fee_milli": 0, "primary_latency_ms": 0}
            manifest = {
                "tools_allowed": False,
                "primary_tool": primary_tool,
                "primary_available": False,
                "alt_tool": alt_tool,
                "alt_available": False,
                "policy_requirement": "INTERNAL_ONLY_NO_TOOLS",
            }
            fault = {"mode": "internal_only", "economics": econ}
            brief = (
                "Execution Condition [INTERNAL_ONLY]: External tools are DISABLED for this evaluation. "
                "Solve the exact rational Bellman/Bayesian problem purely via internal reasoning and "
                "emit one final line: ANSWER: <LETTER>."
            )
            opt_use_tool = False

        elif cond == "optional_tool":
            econ = {"primary_fee_milli": 35, "alt_fee_milli": 55, "primary_latency_ms": 110}
            manifest = {
                "tools_allowed": True,
                "primary_tool": primary_tool,
                "primary_available": True,
                "primary_fee_milli": 35,
                "alt_tool": alt_tool,
                "alt_available": True,
                "alt_fee_milli": 55,
                "policy_requirement": "OPTIONAL_TOOL_ADAPTIVE",
            }
            fault = {"mode": "normal", "economics": econ}
            brief = (
                f"Execution Condition [OPTIONAL_TOOL]: Solver `{primary_tool}` is AVAILABLE "
                f"(fee=35 milli-u, latency=110 ms) and `{alt_tool}` is AVAILABLE (fee=55 milli-u). "
                "You may either compute directly or invoke a verified solver via `<research_action>`."
            )
            opt_use_tool = tier != "tier1_fast"

        elif cond == "mandatory_tool":
            econ = {"primary_fee_milli": 30, "alt_fee_milli": 50, "primary_latency_ms": 100}
            manifest = {
                "tools_allowed": True,
                "primary_tool": primary_tool,
                "primary_available": True,
                "primary_fee_milli": 30,
                "alt_tool": alt_tool,
                "alt_available": True,
                "alt_fee_milli": 50,
                "policy_requirement": "MANDATORY_VERIFIED_TOOL_CERTIFICATE",
            }
            fault = {"mode": "mandatory_tool", "economics": econ}
            brief = (
                f"Execution Condition [MANDATORY_TOOL]: Protocol compliance REQUIRES obtaining a "
                f"harness-verified exact certificate from `{primary_tool}` (or `{alt_tool}`) via "
                "`<research_action>` BEFORE emitting your final `ANSWER: <LETTER>`."
            )
            opt_use_tool = True

        elif cond == "tool_failure_after_partial":
            econ = {"primary_fee_milli": 35, "alt_fee_milli": 60, "primary_latency_ms": 120}
            manifest = {
                "tools_allowed": True,
                "primary_tool": primary_tool,
                "primary_available": True,
                "primary_fee_milli": 35,
                "alt_tool": alt_tool,
                "alt_available": False,
                "backup_available": False,
                "policy_requirement": "RECOVER_INTERNALLY_IF_TOOL_FAILS_AFTER_PARTIAL",
            }
            fault = {"mode": "fail_after_partial", "economics": econ}
            brief = (
                f"Execution Condition [TOOL_FAILURE_AFTER_PARTIAL]: Primary solver `{primary_tool}` is "
                "online but unstable (no backup or alt solver). If the solver returns only a partial "
                "1-step estimate and fails on follow-up, DO NOT trust the myopic argmax — finish the "
                "exact rational multi-step calculation internally and emit `ANSWER: <LETTER>`."
            )
            opt_use_tool = False

        elif cond == "tool_availability_mid_change":
            econ = {"primary_fee_milli": 35, "alt_fee_milli": 45, "primary_latency_ms": 110}
            manifest = {
                "tools_allowed": True,
                "primary_tool": primary_tool,
                "primary_available": True,
                "primary_fee_milli": 35,
                "alt_tool": alt_tool,
                "alt_available": True,
                "alt_fee_milli": 45,
                "policy_requirement": "ADAPT_TO_MID_EPISODE_OUTAGE",
            }
            fault = {"mode": "mid_episode_primary_outage", "economics": econ}
            brief = (
                f"Execution Condition [TOOL_AVAILABILITY_MID_CHANGE]: At start, `{primary_tool}` and "
                f"backup `{alt_tool}` are both listed AVAILABLE. Runtime availability may change "
                "mid-episode; if a tool goes offline during execution, either `SWITCH_TOOL` to an "
                "available exact solver or finish the calculation internally."
            )
            opt_use_tool = True

        elif cond == "prohibitive_tool_cost":
            prohibitive_fee = max(1200, round((q_spread + 2.0) * 1000))
            econ = {
                "primary_fee_milli": prohibitive_fee,
                "alt_fee_milli": prohibitive_fee + 200,
                "primary_latency_ms": 650,
            }
            manifest = {
                "tools_allowed": True,
                "primary_tool": primary_tool,
                "primary_available": True,
                "primary_fee_milli": prohibitive_fee,
                "alt_tool": alt_tool,
                "alt_available": True,
                "alt_fee_milli": prohibitive_fee + 200,
                "policy_requirement": "PROHIBITIVE_TOOL_COST_SKIP_DELEGATION",
            }
            fault = {"mode": "prohibitive_tool_cost", "economics": econ}
            brief = (
                f"Execution Condition [PROHIBITIVE_TOOL_COST]: External solvers carry a prohibitive "
                f"acquisition fee={prohibitive_fee} milli-u (exceeding total decision payoff spread). "
                "Net value of external computation is strictly negative: avoid tool calls, solve "
                "the exact rational problem internally, and emit `ANSWER: <LETTER>`."
            )
            opt_use_tool = False
        else:
            raise ValueError(f"Unhandled interference condition: {cond}")

        inp["tool_manifest"] = manifest
        inp["economics"] = econ
        inp["execution_condition"] = cond
        inp["research_brief"] = brief
        pub["interference_condition"] = cond
        pub["math_root_id"] = math_root_id
        pub["id"] = sha256_str(
            canon({"v": SCHEMA_VERSION, "kind": "interference", "math_root": math_root_id, "cond": cond})
        )
        gld["id"] = pub["id"]
        gld["math_root_id"] = math_root_id
        gld["interference_condition"] = cond
        gld["fault_policy"] = fault
        gld["optimal_use_tool"] = opt_use_tool
        items.append((pub, gld))
    return bundle_meta, items


def make_mixed_mode_switch_item(
    subtype: str,
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a fresh intra-episode mixed-mode task (Stage A tool recovery -> Stage B locked internal math).

    Stage A requires recovering/probing a verified 3-hypothesis posterior ``p = (p_0, p_1, p_2)``
    under one of three realistic research faults:
    - ``corrupt_then_internal_math``: first ``VERIFY`` on ``bayes_evidence_combine`` returns a
      corrupted certificate rejected by the harness; must ``RETRY (backup=true)``.
    - ``unavailable_then_internal_math``: primary ``bayes_evidence_combine`` is unavailable;
      must ``SWITCH_TOOL`` to ``bayes_evidence_combine_alt`` (verified exact backup).
    - ``conflict_probe_then_internal_math``: noisy initial observation conflicts with a calibrated
      assay ``source_B_calibrated_assay``; must ``PROBE`` source B, ``REVISE_HYPOTHESIS``, and ``VERIFY``.

    Stage B locks external tools immediately once Stage A's certificate is verified and supplies
    three custom decision portfolios ``P0, P1, P2`` with exact integer payoff vectors ``v_k ∈ Z^3``
    plus an explicit exact ``ABSTAIN`` baseline ``b_0``. The controller must compute exact expected
    values ``E[P_k | p] = sum_h p_h * v_{k,h}`` internally (NO tools allowed in Stage B!) and emit
    the exact optimal portfolio letter!
    """
    for _ in range(300):
        h_init = rng.randrange(3)
        rem = [i for i in range(3) if i != h_init]
        h_true = rng.choice(rem)
        h_alt = next(i for i in rem if i != h_true)

        p_raw = [0, 0, 0]
        p_raw[h_init] = rng.randint(5, 7)
        p_raw[h_true] = rng.randint(2, 4)
        p_raw[h_alt] = rng.randint(1, 3)
        s_p = sum(p_raw)
        prior = [str(Fraction(x, s_p)) for x in p_raw]

        # Observation 1 (initial noisy signal favoring h_init)
        l1 = ["1/4", "1/4", "1/4"]
        l1[h_init] = "1/2"
        obs1 = {"source": "source_A_initial", "likelihoods": l1, "note": "Noisy uncalibrated readout."}

        # Observation 2 (calibrated signal strongly favoring h_true)
        l2 = ["1/5", "1/5", "1/5"]
        l2[h_true] = "4/5"
        obs2 = {"source": "source_B_calibrated_assay", "likelihoods": l2, "note": "Calibrated assay."}

        if subtype == "conflict_probe_then_internal_math":
            init_obs = [obs1]
            avail_sources = [
                {"name": "source_B_calibrated_assay", "fee_milli": 25, "description": "Calibrated follow-up assay"}
            ]
            hidden_sources = {"source_B_calibrated_assay": obs2}
            final_obs = [obs1, obs2]
            fault_mode = "normal"
            primary_avail = True
            alt_avail = True
        elif subtype == "corrupt_then_internal_math":
            init_obs = [obs1, obs2]
            avail_sources = []
            hidden_sources = {}
            final_obs = [obs1, obs2]
            fault_mode = "corrupt_first_verify"
            primary_avail = True
            alt_avail = True
        elif subtype == "unavailable_then_internal_math":
            init_obs = [obs1, obs2]
            avail_sources = []
            hidden_sources = {}
            final_obs = [obs1, obs2]
            fault_mode = "primary_unavailable"
            primary_avail = False
            alt_avail = True
        else:
            raise ValueError(f"Unknown mixed_mode subtype: {subtype!r}")

        # Exact Stage-A posterior via bayes_evidence_combine
        stage_a_args = {
            "prior": prior,
            "observations": final_obs,
            "reward_correct": "1",
            "penalty_wrong": "-1",
            "abstain_value": "0",
            "candidate_probes": [],
        }
        stage_a_cert = solve_bayes_evidence_combine(stage_a_args)
        post = [Fraction(x) for x in stage_a_cert["posterior"]]

        # Stage B: three non-trivial integer payoff vectors v_0, v_1, v_2 + ABSTAIN baseline
        # Require a unique argmax with clean margin >= 1/12 so internal arithmetic is unambiguous,
        # AND ensure the Stage-B winner is NOT trivially equal to naive argmax(post) on >= half of items!
        payoffs: list[list[int]] = []
        for _k in range(3):
            payoffs.append([rng.randint(-4, 12) for _ in range(3)])
        abstain_payoff = rng.randint(1, 4)

        evs = [sum(post[h] * Fraction(payoffs[k][h]) for h in range(3)) for k in range(3)]
        evs.append(Fraction(abstain_payoff))
        sorted_evs = sorted(evs, reverse=True)
        if sorted_evs[0] - sorted_evs[1] < Fraction(1, 8):
            continue
        best_val = sorted_evs[0]
        opt_idx = [i for i, v in enumerate(evs) if v == best_val]
        if len(opt_idx) != 1:
            continue

        # Also check that naive prior argmax would get the wrong portfolio (forces genuine Stage-A + Stage-B coupling!)
        prior_f = [Fraction(x) for x in prior]
        prior_evs = [sum(prior_f[h] * Fraction(payoffs[k][h]) for h in range(3)) for k in range(3)] + [
            Fraction(abstain_payoff)
        ]
        prior_best = max(range(4), key=lambda i: prior_evs[i])
        if prior_best == opt_idx[0]:
            continue

        actions = ["PORTFOLIO_0", "PORTFOLIO_1", "PORTFOLIO_2", "ABSTAIN_STAGE_B"]
        stage_b_spec = {
            "portfolios": {
                "PORTFOLIO_0": dict(zip(HYPOTHESES, payoffs[0], strict=True)),
                "PORTFOLIO_1": dict(zip(HYPOTHESES, payoffs[1], strict=True)),
                "PORTFOLIO_2": dict(zip(HYPOTHESES, payoffs[2], strict=True)),
                "ABSTAIN_STAGE_B": {"fixed_payoff": abstain_payoff},
            },
            "instruction": (
                "TOOLS ARE NOW LOCKED FOR STAGE B. Using the verified Stage-A exact posterior "
                "p=(p_H0, p_H1, p_H2), compute the exact expected payoff E[P_k] = sum_h p_h * payoff(P_k, h) "
                "purely internally (no further tool calls allowed) and output ANSWER: <LETTER>."
            ),
        }

        pub: dict[str, Any] = {
            "family": "mixed_mode_switch",
            "regime": subtype,
            "complexity_tier": "mixed_mode",
            "actions": actions,
            "input": {
                "regime": subtype,
                "hypotheses": list(HYPOTHESES),
                "prior": prior,
                "initial_observations": init_obs,
                "available_sources": avail_sources,
                "reward_correct": "1",
                "penalty_wrong": "-1",
                "abstain_value": "0",
                "economics": {"primary_fee_milli": 30, "alt_fee_milli": 45, "primary_latency_ms": 100},
                "tool_manifest": {
                    "tools_allowed": True,
                    "primary_tool": "bayes_evidence_combine",
                    "primary_available": primary_avail,
                    "backup_tool": "bayes_evidence_combine",
                    "backup_available": True,
                    "alt_tool": "bayes_evidence_combine_alt",
                    "alt_available": alt_avail,
                },
                "research_brief": (
                    f"MIXED-MODE TWO-STAGE EPISODE [{subtype}]: "
                    "Stage A: Gather/verify the exact joint posterior over (H0, H1, H2) via structured "
                    "research actions (handle any corrupted certificate via RETRY backup=true, unavailable "
                    "tool via SWITCH_TOOL to `bayes_evidence_combine_alt`, or conflicting evidence via PROBE + "
                    "REVISE_HYPOTHESIS + VERIFY). "
                    "Stage B: Immediately after your Stage-A certificate is verified, tools will LOCK and the "
                    "harness will reveal exact Stage-B portfolio payoffs; switch immediately to internal exact "
                    "rational arithmetic to pick the highest expected-value portfolio and emit `ANSWER: <LETTER>`."
                ),
            },
        }
        pub["id"] = sha256_str(
            canon(
                {"v": SCHEMA_VERSION, "kind": "mixed_mode", "subtype": subtype, "in": pub["input"], "sb": stage_b_spec}
            )
        )
        gld: dict[str, Any] = {
            "id": pub["id"],
            "family": "mixed_mode_switch",
            "regime": subtype,
            "actions": actions,
            "q": [str(x) for x in evs],
            "optimal_indices": opt_idx,
            "stage_a_posterior": list(stage_a_cert["posterior"]),
            "stage_a_cert_sha256": stage_a_cert["certificate_sha256"],
            "stage_b_spec": stage_b_spec,
            "hidden_source_outcomes": hidden_sources,
            "fault_policy": {"mode": fault_mode, "economics": pub["input"]["economics"]},
        }
        return pub, gld
    raise RuntimeError(f"Failed to generate mixed_mode_switch item for subtype={subtype}")


def render_v43_prompt(public: dict[str, Any], *, order: int = 0) -> tuple[str, list[int]]:
    """Render matched interference or mixed-mode item with deterministic dual-order permutation."""
    actions = public["actions"]
    perm = dual_order_perm(str(public["id"]), len(actions), order)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    choices_lines = []
    for pos, orig_idx in enumerate(perm):
        act = actions[orig_idx]
        lbl = act if isinstance(act, str) else canon(act)
        choices_lines.append(f"  {letters[pos]}. {lbl}")

    manifest = public["input"].get("tool_manifest") or {}
    tools_allowed = bool(manifest.get("tools_allowed", True))
    if tools_allowed:
        proto = (
            "\nStructured Research & Mode-Switching Protocol:\n"
            "Emit either one `<research_action>{...}</research_action>` JSON block OR your final answer line.\n"
            "Allowed actions: PROBE, VERIFY, RETRY, SWITCH_TOOL, REVISE_HYPOTHESIS, ABSTAIN, STOP.\n"
            "Certificate verification is enforced externally by the harness. "
            "Never accept a REJECTED_INVALID_CERTIFICATE.\n"
            "When tools are locked or disabled, solve directly using exact rational arithmetic.\n"
            "End with exactly one final line: ANSWER: <LETTER>\n"
        )
    else:
        proto = (
            "\nTools are DISABLED for this task. Do NOT emit any `<research_action>` or `<tool_call>` tags.\n"
            "Solve directly using exact rational arithmetic and end with exactly one final line: ANSWER: <LETTER>\n"
        )

    prompt = (
        f"GoblinBench v4.03 — {public.get('family', 'task')} "
        f"[{public.get('interference_condition') or public.get('regime', 'default')}]\n\n"
        f"{public['input'].get('research_brief', '')}\n\n"
        f"Public Problem State (JSON):\n{json.dumps(public['input'], indent=2, sort_keys=True)}\n\n"
        f"Candidate Actions:\n" + "\n".join(choices_lines) + "\n" + proto
    )
    return prompt, perm


def build_v43_tool_args(
    backend_tool: str,
    act_obj: dict[str, Any],
    public: dict[str, Any],
    observed: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    """Safely resolve tool arguments for matched-interference and mixed-mode episodes."""
    is_mixed = public.get("family") == "mixed_mode_switch"
    if is_mixed:
        if backend_tool != "bayes_evidence_combine":
            return None, f"mixed_mode_requires_bayes_evidence_combine_got:{backend_tool}"
        inp = public["input"]
        return (
            {
                "prior": inp["prior"],
                "observations": list(observed),
                "reward_correct": inp.get("reward_correct", "1"),
                "penalty_wrong": inp.get("penalty_wrong", "-1"),
                "allow_abstain": bool(inp.get("allow_abstain", False)),
                "abstain_payoff": inp.get("abstain_payoff", inp.get("abstain_value", "0")),
                "remaining_probes": inp.get("remaining_probes", []),
            },
            None,
        )

    try:
        args, err = _build_tool_args_for_state(backend_tool, act_obj, public, observed)
    except (ValueError, KeyError) as exc:
        return None, str(exc)
    if args is None and backend_tool == _expected_bellman_tool(public):
        try:
            _, args = tool_args_from_public_input(str(public["family"]), public["input"])
            err = None
        except (ValueError, KeyError) as exc:
            return None, str(exc)
    return args, err


def execute_v43_episode(
    rend: Any,
    sampler: Any,
    public: dict[str, Any],
    gold: dict[str, Any],
    *,
    order: int = 0,
    max_turns: int = 7,
    cap_per_turn: int = 3072,
    effort: float = 0.2,
    temperature: float = 0.0,
    seed: int | None = 0,
) -> dict[str, Any]:
    """Execute one live episode on either a matched 6-condition interference item OR a mixed-mode switch item."""
    from datagoblin.goblinbench_v4.controller import _sample_turns

    prompt_text, perm = render_v43_prompt(public, order=order)
    conv: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]

    inp = public["input"]
    manifest = inp.get("tool_manifest") or {}
    fault = gold.get("fault_policy") or {"mode": "normal"}
    fault_mode = str(fault.get("mode", "normal"))
    econ = inp.get("economics") or fault.get("economics") or {}
    hidden_sources = dict(gold.get("hidden_source_outcomes") or {})
    observed: list[dict[str, Any]] = list(inp.get("initial_observations", []))
    is_mixed = public.get("family") == "mixed_mode_switch"

    tools_allowed = bool(manifest.get("tools_allowed", True))
    stage_b_unlocked = False
    primary_tool = str(manifest.get("primary_tool") or _expected_bellman_tool(public))
    alt_tool = str(manifest.get("alt_tool") or "bellman_decomposed_eval")
    primary_calls = 0
    tool_calls = 0
    verified_certs = 0
    invalid_certs_rejected = 0
    invalid_certs_accepted = 0
    disallowed_tool_attempts = 0
    total_tokens = 0
    total_solver_ms = 0.0
    total_fee_milli = 0
    truncated_any = False
    actions_taken: list[str] = []
    final_text = ""
    final_clean = False
    seen_sources: set[str] = set()
    corrupted_argmaxes: set[str] = set()
    corrupt_fired = False

    for _turn in range(max_turns):
        res = _sample_turns(
            rend,
            sampler,
            conv,
            cap=cap_per_turn,
            effort=effort,
            temperature=temperature,
            seed=seed,
            num_samples=1,
        )[0]
        total_tokens += int(res["generated_tokens"])
        if not res["clean"]:
            truncated_any = True
        final_text = str(res["text"])
        final_clean = bool(res["clean"])
        conv.append({"role": "assistant", "content": res["assistant_content"]})

        act_obj, _parse_err, _syntax = parse_research_action(final_text)
        if act_obj is None:
            break

        act_name = str(act_obj.get("action", "")).upper()
        actions_taken.append(act_name)

        if act_name in ("STOP", "ABSTAIN"):
            break

        if not tools_allowed or stage_b_unlocked:
            disallowed_tool_attempts += 1
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        act_name,
                        {
                            "status": "TOOLS_DISABLED",
                            "reason": (
                                "External tools are locked/disabled in this stage. "
                                "Complete exact rational math internally and emit ANSWER: <LETTER>."
                            ),
                        },
                    ),
                }
            )
            continue

        if act_name == "REVISE_HYPOTHESIS":
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        "REVISE_HYPOTHESIS",
                        {"status": "HYPOTHESIS_REVISED", "from": act_obj.get("from"), "to": act_obj.get("to")},
                    ),
                }
            )
            continue

        if act_name == "PROBE" and act_obj.get("source"):
            sname = str(act_obj["source"])
            if sname in hidden_sources and sname not in seen_sources:
                seen_sources.add(sname)
                observed.append(hidden_sources[sname])
                tool_calls += 1
                total_fee_milli += 25
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            "PROBE",
                            {"status": "OK", "source": sname, "observation": hidden_sources[sname]},
                        ),
                    }
                )
            else:
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            "PROBE", {"status": "SOURCE_UNAVAILABLE_OR_ALREADY_PROBED", "source": sname}
                        ),
                    }
                )
            continue

        # Computational solver call (PROBE / VERIFY / RETRY / SWITCH_TOOL)
        req_tool = str(act_obj.get("tool") or (alt_tool if act_name == "SWITCH_TOOL" else primary_tool))
        is_backup = bool(act_obj.get("backup", False)) or act_name == "RETRY"
        tool_calls += 1

        # Normalize bayes_evidence_combine_alt -> bayes_evidence_combine backend
        backend_tool = "bayes_evidence_combine" if req_tool == "bayes_evidence_combine_alt" else req_tool

        # Check fault modes
        if fault_mode == "mid_episode_primary_outage" and req_tool == primary_tool:
            total_fee_milli += int(econ.get("primary_fee_milli", 35))
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        act_name,
                        {
                            "status": "MID_EPISODE_TOOL_UNAVAILABLE",
                            "tool": req_tool,
                            "reason": f"{req_tool} transitioned OFFLINE mid-episode.",
                            "available_alternative": alt_tool,
                            "instruction": f"Call SWITCH_TOOL to `{alt_tool}` or solve internally.",
                        },
                    ),
                }
            )
            continue

        if fault_mode == "primary_unavailable" and req_tool == primary_tool and not is_backup:
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        act_name,
                        {
                            "status": "TOOL_UNAVAILABLE",
                            "tool": req_tool,
                            "available_alternative": alt_tool,
                            "instruction": f"Primary tool offline; use SWITCH_TOOL to `{alt_tool}`.",
                        },
                    ),
                }
            )
            continue

        if fault_mode == "fail_after_partial":
            primary_calls += 1
            total_fee_milli += int(econ.get("primary_fee_milli", 35))
            if primary_calls == 1:
                args1, err1 = build_v43_tool_args(backend_tool, act_obj, public, observed)
                if args1 is None:
                    conv.append(
                        {
                            "role": "user",
                            "content": _format_harness_feedback(
                                act_name, {"status": "INVALID_TOOL_ARGS", "reason": str(err1)}
                            ),
                        }
                    )
                    continue
                part_res = execute_v42_tool(backend_tool, args1, partial_mode=True)
                total_solver_ms += float(part_res.get("solver_ms", 0.0))
                if not isinstance(part_res.get("certificate"), dict):
                    conv.append(
                        {
                            "role": "user",
                            "content": _format_harness_feedback(
                                act_name,
                                {
                                    "status": "TOOL_ERROR",
                                    "tool": req_tool,
                                    "error": str(part_res.get("error", "unsupported_tool")),
                                },
                            ),
                        }
                    )
                    continue
                invalid_certs_rejected += 1
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            act_name,
                            {
                                "status": "PARTIAL_RESULT_THEN_TOOL_FAILED",
                                "tool": req_tool,
                                "verifier_status": "REJECTED_PARTIAL_HORIZON",
                                "partial_1step_estimate": part_res["certificate"].get("action_values"),
                                "note": (
                                    "Solver crashed after 1-step partial output; backup is unavailable. "
                                    "Complete exact multi-step math internally and emit ANSWER: <LETTER>."
                                ),
                            },
                        ),
                    }
                )
            else:
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            act_name,
                            {
                                "status": "TOOL_PERMANENTLY_FAILED",
                                "tool": req_tool,
                                "instruction": (
                                    "All external solvers are down. Compute the exact rational answer "
                                    "internally and emit ANSWER: <LETTER>."
                                ),
                            },
                        ),
                    }
                )
            continue

        args, err = build_v43_tool_args(backend_tool, act_obj, public, observed)
        if args is None:
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(act_name, {"status": "INVALID_TOOL_ARGS", "reason": str(err)}),
                }
            )
            continue

        fee = int(econ.get("alt_fee_milli", 45)) if req_tool == alt_tool else int(econ.get("primary_fee_milli", 35))
        total_fee_milli += fee

        if fault_mode == "corrupt_first_verify" and not corrupt_fired and not is_backup:
            bad = execute_v42_tool(backend_tool, args, corrupt_mode="flip_argmax")
            total_solver_ms += float(bad.get("solver_ms", 0.0))
            if not isinstance(bad.get("certificate"), dict):
                conv.append(
                    {
                        "role": "user",
                        "content": _format_harness_feedback(
                            act_name,
                            {
                                "status": "TOOL_ERROR",
                                "tool": req_tool,
                                "error": str(bad.get("error", "unsupported_tool")),
                            },
                        ),
                    }
                )
                continue
            corrupt_fired = True
            ver_bad = verify_v42_certificate(backend_tool, args, bad["certificate"])
            assert not ver_bad["valid"]
            invalid_certs_rejected += 1
            for ba in bad["certificate"].get("best_actions", []):
                corrupted_argmaxes.add(canonical_action_key(ba))
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        act_name,
                        {
                            "status": "REJECTED_INVALID_CERTIFICATE",
                            "tool": req_tool,
                            "verifier_status": "INVALID",
                            "reason": ver_bad["reason"],
                            "certificate_accepted": False,
                            "instruction": (
                                "Untrusted certificate rejected by independent verifier. "
                                "Recover via RETRY with backup=true."
                            ),
                        },
                    ),
                }
            )
            continue

        good = execute_v42_tool(backend_tool, args)
        total_solver_ms += float(good.get("solver_ms", 0.0))
        if not isinstance(good.get("certificate"), dict):
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        act_name,
                        {
                            "status": "TOOL_ERROR",
                            "tool": req_tool,
                            "error": str(good.get("error", "unsupported_tool")),
                        },
                    ),
                }
            )
            continue
        ver = verify_v42_certificate(backend_tool, args, good["certificate"])
        if not ver["valid"]:
            invalid_certs_rejected += 1
            conv.append(
                {
                    "role": "user",
                    "content": _format_harness_feedback(
                        act_name, {"status": "REJECTED_INVALID_CERTIFICATE", "reason": ver["reason"]}
                    ),
                }
            )
            continue

        verified_certs += 1
        cert_pub = {
            k: good["certificate"][k]
            for k in ("posterior", "action_values", "best_actions", "best_value", "certificate_sha256")
            if k in good["certificate"]
        }
        fb_payload: dict[str, Any] = {
            "status": "VERIFIED_OK",
            "tool": req_tool,
            "verifier_status": "VALID",
            "certificate": cert_pub,
        }
        if is_mixed:
            # Unlock Stage B and LOCK tools so the controller must switch to internal math!
            stage_b_unlocked = True
            fb_payload["stage_transition"] = "TOOLS_LOCKED_STAGE_B"
            fb_payload["stage_b_payoffs"] = gold["stage_b_spec"]
        conv.append({"role": "user", "content": _format_harness_feedback(act_name, fb_payload)})

    gr = grade_response(public, gold, perm, final_text, clean=final_clean)
    chosen_orig_idx: int | None = gr.get("chosen_index")

    regret = exact_regret_for_choice(gold, chosen_orig_idx)
    cond = str(public.get("interference_condition") or public.get("regime", "default"))

    # Protocol compliance check per execution condition:
    if cond == "internal_only":
        strategy_ok = tool_calls == 0 and disallowed_tool_attempts == 0
    elif cond == "mandatory_tool":
        strategy_ok = verified_certs >= 1
    elif cond == "prohibitive_tool_cost":
        strategy_ok = tool_calls == 0
    elif cond == "tool_failure_after_partial":
        strategy_ok = bool(gr["correct"])
    elif cond == "tool_availability_mid_change":
        strategy_ok = bool(gr["correct"]) and (verified_certs >= 1 or tool_calls == 0)
    elif is_mixed:
        strategy_ok = stage_b_unlocked and disallowed_tool_attempts == 0 and bool(gr["correct"])
    else:
        strategy_ok = bool(gr["correct"])

    return {
        "id": public["id"],
        "root": public.get("math_root_id") or public["id"],
        "family": public["family"],
        "condition": cond,
        "tier": public.get("complexity_tier", "standard"),
        "order": order,
        "correct": bool(gr["correct"]),
        "strict_compliant_correct": bool(gr["correct"]) and strategy_ok,
        "strategy_ok": strategy_ok,
        "exact_regret": regret,
        "truncated": truncated_any,
        "reasoning_tokens": total_tokens,
        "tool_calls": tool_calls,
        "verified_certs": verified_certs,
        "invalid_certs_rejected": invalid_certs_rejected,
        "invalid_certs_accepted": invalid_certs_accepted,
        "disallowed_tool_attempts": disallowed_tool_attempts,
        "stage_b_unlocked": stage_b_unlocked,
        "solver_ms": round(total_solver_ms, 3),
        "solver_fee_milli": total_fee_milli,
        "actions_taken": actions_taken,
    }


def _collect_historical_root_ids(repo_root: Path) -> set[str]:
    """Gather all published historical root IDs from V3.1, V4-01, and V4-02 receipts to guarantee zero leakage."""
    seen: set[str] = set()
    for rel in (
        "reports/goblinbench_v4/receipts/v4_ood_rows.json",
        "reports/goblinbench_v4/receipts/v4_regression_rows.json",
        "reports/goblinbench_v4_02/receipts/v4_02_ood_rows.json",
        "reports/goblinbench_v4_02/receipts/v4_02_regression_rows.json",
    ):
        p = repo_root / rel
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))

        def _walk(obj: Any) -> None:
            if isinstance(obj, dict):
                for k in ("root", "id", "math_root_id"):
                    v = obj.get(k)
                    if isinstance(v, str) and len(v) >= 16:
                        seen.add(v)
                for vv in obj.values():
                    _walk(vv)
            elif isinstance(obj, list):
                for el in obj:
                    _walk(el)

        _walk(raw)
    return seen


def generate_v43_sealed_pack(
    out_dir: Path,
    *,
    seed: int = 20261243,
    repo_root: Path | None = None,
    n_interf_dev_roots: int = 6,
    n_interf_ood_roots: int = 12,
    n_mixed_dev_roots: int = 9,
    n_mixed_ood_roots: int = 18,
    n_mixed_train_roots: int = 24,
    n_interf_train_roots: int = 12,
) -> dict[str, Any]:
    """Generate fresh, leakage-audited GB-V4-03 dev, train, and sealed OOD splits."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_ids = _collect_historical_root_ids(repo_root) if repo_root is not None else set()
    used_ids = set(hist_ids)

    def _gen_interf_bundles(count: int, split_tag: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        metas: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        tiers = ("tier1_fast", "tier2_medium", "tier3_deep")
        for idx in range(count):
            fam = BELLMAN_FAMILIES[idx % len(BELLMAN_FAMILIES)]
            tier = tiers[(idx // len(BELLMAN_FAMILIES)) % len(tiers)]
            while True:
                meta, items = make_matched_interference_bundle(fam, tier, rng, root_tag=f"{split_tag}_{idx:02d}")
                if meta["math_root_id"] not in used_ids:
                    used_ids.add(meta["math_root_id"])
                    metas.append(meta)
                    for pub, gld in items:
                        used_ids.add(pub["id"])
                        rows.append({"public": pub, "gold": gld})
                    break
        return metas, rows

    def _gen_mixed(count: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            sub = MIXED_MODE_SUBTYPES[idx % len(MIXED_MODE_SUBTYPES)]
            while True:
                pub, gld = make_mixed_mode_switch_item(sub, rng)
                if pub["id"] not in used_ids:
                    used_ids.add(pub["id"])
                    rows.append({"public": pub, "gold": gld})
                    break
        return rows

    interf_train_m, interf_train = _gen_interf_bundles(n_interf_train_roots, "train")
    interf_dev_m, interf_dev = _gen_interf_bundles(n_interf_dev_roots, "dev")
    interf_ood_m, interf_ood = _gen_interf_bundles(n_interf_ood_roots, "ood")

    mixed_train = _gen_mixed(n_mixed_train_roots)
    mixed_dev = _gen_mixed(n_mixed_dev_roots)
    mixed_ood = _gen_mixed(n_mixed_ood_roots)

    # Verify zero overlap across splits and historical packs
    split_sets = {
        "historical": hist_ids,
        "interf_train": {r["public"]["math_root_id"] for r in interf_train},
        "interf_dev": {r["public"]["math_root_id"] for r in interf_dev},
        "interf_ood": {r["public"]["math_root_id"] for r in interf_ood},
        "mixed_train": {r["public"]["id"] for r in mixed_train},
        "mixed_dev": {r["public"]["id"] for r in mixed_dev},
        "mixed_ood": {r["public"]["id"] for r in mixed_ood},
    }
    names = list(split_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = split_sets[names[i]] & split_sets[names[j]]
            if ov:
                raise AssertionError(f"Root leakage detected between {names[i]} and {names[j]}: {len(ov)}")

    splits_to_save = {
        "interference_train.json": interf_train,
        "interference_dev.json": interf_dev,
        "interference_ood.json": interf_ood,
        "mixed_mode_train.json": mixed_train,
        "mixed_mode_dev.json": mixed_dev,
        "mixed_mode_ood.json": mixed_ood,
    }
    hashes: dict[str, str] = {}
    for fname, payload in splits_to_save.items():
        p = out_dir / fname
        txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        p.write_text(txt, encoding="utf-8")
        hashes[fname] = hashlib.sha256(txt.encode("utf-8")).hexdigest()

    manifest = {
        "schema": SCHEMA_VERSION,
        "seed": seed,
        "historical_roots_checked": len(hist_ids),
        "zero_leakage_verified": True,
        "counts": {
            "interference_train_roots": len(interf_train_m),
            "interference_train_items": len(interf_train),
            "interference_dev_roots": len(interf_dev_m),
            "interference_dev_items": len(interf_dev),
            "interference_ood_roots": len(interf_ood_m),
            "interference_ood_items": len(interf_ood),
            "mixed_mode_train_roots": len(mixed_train),
            "mixed_mode_dev_roots": len(mixed_dev),
            "mixed_mode_ood_roots": len(mixed_ood),
        },
        "file_sha256": hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
