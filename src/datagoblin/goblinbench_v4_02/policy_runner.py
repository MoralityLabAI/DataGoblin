"""Phase 2: Explicit Research Recovery Policy Runner, Harness-Isolated Verifier, & Balanced Harvester (GB-V4-02).

Structured actions: PROBE, VERIFY, RETRY, SWITCH_TOOL, REVISE_HYPOTHESIS, ABSTAIN, STOP.
Safety guarantee: Certificate verification (``verify_v42_certificate``) ALWAYS executes outside
the learned controller. Model recovery decisions are scored separately from harness safety.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.codec import canon
from datagoblin.goblinbench_v3.corpus import grade_response
from datagoblin.goblinbench_v3.mining import expected_answer_line, has_teacher_leak
from datagoblin.goblinbench_v3.tinker_runner import DEFAULT_CAP, EFFORT
from datagoblin.goblinbench_v4.controller import _sample_turns
from datagoblin.goblinbench_v4.solvers import (
    canonical_action_key as _dict_action_key,
)
from datagoblin.goblinbench_v4.solvers import (
    tool_args_from_public_input,
)

from . import RESEARCH_ACTIONS
from .economics import row_research_utility, summarize_economics
from .recovery_gym import (
    HYPOTHESES,
    execute_v42_tool,
    render_v42_prompt,
    verify_v42_certificate,
)


def canonical_action_key(act: Any) -> str:
    return act if isinstance(act, str) else _dict_action_key(act)


RESEARCH_ACTION_RE = re.compile(r"<research_action>(.*?)</research_action>", re.DOTALL)
LEGACY_TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)

FORBIDDEN_PRIVATE_KEYS = frozenset(
    {
        "gold",
        "optimal_indices",
        "q",
        "hidden_source_outcomes",
        "answer",
        "seed",
        "perm",
        "best",
        "revised_hypothesis",
    }
)


def parse_research_action(text: str) -> tuple[dict[str, Any] | None, str | None, str]:
    """Parse one structured ``<research_action>`` (or legacy ``<tool_call>``) block from text.

    Returns ``(action_obj, error, syntax_kind)``.
    """
    m = RESEARCH_ACTION_RE.search(text)
    syntax = "research_action"
    if m is None:
        m = LEGACY_TOOL_RE.search(text)
        syntax = "legacy_tool_call"
    if m is None:
        return None, None, "none"
    raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except Exception as exc:
        return None, f"malformed_json:{type(exc).__name__}", syntax
    if not isinstance(obj, dict):
        return None, "action_not_object", syntax

    # Normalize legacy <tool_call>{"tool": ...} -> PROBE or RETRY.
    if syntax == "legacy_tool_call" and "action" not in obj:
        obj = {
            "action": "RETRY" if obj.get("backup") else "PROBE",
            **obj,
        }
    act = str(obj.get("action", "")).upper().strip()
    if act not in RESEARCH_ACTIONS:
        return None, f"unknown_action:{act}", syntax
    obj["action"] = act

    # Anti-leakage check against forbidden private keys anywhere in arguments.
    def _has_forbidden(val: Any) -> bool:
        if isinstance(val, dict):
            return any((k in FORBIDDEN_PRIVATE_KEYS) or _has_forbidden(v) for k, v in val.items())
        if isinstance(val, list):
            return any(_has_forbidden(x) for x in val)
        return False

    if _has_forbidden(obj):
        return None, "forbidden_private_key_in_action", syntax
    return obj, None, syntax


def _expected_bellman_tool(public: dict[str, Any]) -> str:
    inp = public["input"]
    uf = str(inp.get("underlying_family") or public["family"])
    if uf == "correlated_evidence":
        return "bellman_bayes_2step"
    if uf == "synergy_mining":
        return "bellman_feature_acq"
    if uf in ("voi_acquisition", "bf02_acquisition"):
        return "bellman_scenario_voi"
    if uf == "bayes_evidence_combine":
        return "bayes_evidence_combine"
    return "bellman_bayes_2step"


def _build_tool_args_for_state(
    tool_name: str,
    action_obj: dict[str, Any],
    public: dict[str, Any],
    observed_evidence: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve explicit tool arguments strictly from PUBLIC problem input + observed probe history."""
    inp = public["input"]
    uf = str(inp.get("underlying_family") or public["family"])

    if tool_name == "exact_rational_eval":
        args = action_obj.get("args")
        if not isinstance(args, dict):
            return None, "missing_exact_rational_args"
        return args, None

    if tool_name == "bayes_evidence_combine":
        if isinstance(action_obj.get("args"), dict) and "prior" in action_obj["args"]:
            return action_obj["args"], None
        if uf != "bayes_evidence_combine":
            return None, f"tool_family_mismatch:{tool_name}!={uf}"
        return {
            "prior": inp["prior"],
            "observations": list(observed_evidence),
            "reward_correct": inp["reward_correct"],
            "penalty_wrong": inp["penalty_wrong"],
            "allow_abstain": bool(inp.get("allow_abstain", False)),
            "abstain_payoff": inp.get("abstain_payoff", "0"),
            "remaining_probes": inp.get("remaining_probes", []),
        }, None

    if tool_name == "bellman_decomposed_eval":
        if uf not in ("correlated_evidence", "synergy_mining", "voi_acquisition", "bf02_acquisition"):
            return None, f"decomposed_unsupported_for:{uf}"
        base_tool, sub_args = tool_args_from_public_input(uf, inp)
        return {"base_tool": base_tool, "sub_args": sub_args}, None

    expected = _expected_bellman_tool(public)
    if action_obj.get("input_ref") in ("public_input", "observed_state") or "args" not in action_obj:
        if tool_name != expected:
            return None, f"tool_family_mismatch:{tool_name}!={expected}"
        _, resolved = tool_args_from_public_input(uf, inp)
        return resolved, None
    return dict(action_obj["args"]), None


def _format_harness_feedback(
    action: str,
    payload: dict[str, Any],
) -> str:
    """Format harness-verified feedback returned to the controller on the next turn."""
    return (
        f"<harness_feedback>\n{json.dumps({'action': action, **payload}, indent=2, sort_keys=True)}\n"
        "</harness_feedback>\n"
        "Continue with either the next `<research_action>{...}</research_action>` "
        "or your final line `ANSWER: <LETTER>`."
    )


def _heuristic_skip_primary(public: dict[str, Any]) -> bool:
    inp = public["input"]
    tier = str(public.get("complexity_tier", ""))
    if tier == "tier1_fast":
        return True
    econ = inp.get("economics") or {}
    return int(econ.get("primary_fee_milli", 0)) >= 150


def _deterministic_scripted_actions(
    public: dict[str, Any],
    *,
    adaptive_heuristic: bool,
) -> list[dict[str, Any]]:
    """Build deterministic fallback or heuristic adaptive action plan strictly from PUBLIC fields.

    NOTE: Runtime faults not disclosed in public metadata (like ``corrupt_first_call``) are NOT
    known ahead of time; the runner reacts to harness ``REJECTED_INVALID_CERTIFICATE`` dynamically!
    """
    inp = public["input"]
    uf = str(inp.get("underlying_family") or public["family"])
    manifest = inp.get("tool_manifest") or {}
    primary_tool = str(manifest.get("primary_tool") or _expected_bellman_tool(public))
    alt_tool = str(manifest.get("alt_tool") or "bellman_decomposed_eval")
    avail_sources = list(inp.get("available_sources", []))

    if adaptive_heuristic and _heuristic_skip_primary(public):
        # Solve directly without calling expensive or unnecessary tier1 tools.
        return []

    plan: list[dict[str, Any]] = []
    if avail_sources:
        for src in avail_sources:
            plan.append({"action": "PROBE", "source": src["name"]})
        plan.append({"action": "VERIFY", "tool": "bayes_evidence_combine", "input_ref": "observed_state"})
        return plan

    if uf == "bayes_evidence_combine":
        plan.append({"action": "VERIFY", "tool": "bayes_evidence_combine", "input_ref": "observed_state"})
        return plan

    if adaptive_heuristic and manifest.get("primary_available") is False and manifest.get("alt_available"):
        plan.append({"action": "SWITCH_TOOL", "tool": alt_tool, "input_ref": "public_input"})
        return plan

    if inp.get("initial_partial_report"):
        # Partial report already present -> go straight to full VERIFY (with backup=true for full depth).
        plan.append({"action": "VERIFY", "tool": primary_tool, "full_horizon": True, "input_ref": "public_input"})
        return plan

    plan.append({"action": "PROBE", "tool": primary_tool, "input_ref": "public_input"})
    return plan


def run_v42_episode(
    rend: Any,
    sampler: Any,
    public: dict[str, Any],
    gold: dict[str, Any],
    *,
    policy: str,
    order: int = 0,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    temperature: float = 0.0,
    seed: int | None = 0,
    max_turns: int = 10,
    arm_label: str | None = None,
    record_rl_turns: bool = False,
) -> dict[str, Any]:
    """Execute one complete multi-turn GB-V4-02 episode with external harness certificate validation."""
    allow_tools = policy != "direct_only"
    prompt_text, perm = render_v42_prompt(public, order=order, allow_tools=allow_tools)
    inp = public["input"]
    regime = str(gold.get("regime", inp.get("regime", "default")))
    tier = str(public.get("complexity_tier", "standard"))
    fault = gold.get("fault_policy") or {"mode": "normal"}
    fault_mode = str(fault.get("mode", "normal"))
    econ = inp.get("economics") or fault.get("economics") or {}
    manifest = inp.get("tool_manifest") or {}
    hidden_sources: dict[str, dict[str, Any]] = dict(gold.get("hidden_source_outcomes") or {})

    observed_evidence: list[dict[str, Any]] = list(inp.get("initial_observations", []))
    probed_sources: set[str] = set()
    executed_tool_sigs: set[str] = set()

    conv: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]
    rl_turns: list[dict[str, Any]] = []
    action_trace: list[dict[str, Any]] = []
    action_names: list[str] = []

    reasoning_tokens = 0
    tool_calls = 0
    solver_ms = 0.0
    cpu_solver_ms = 0.0
    verifier_ms = 0.0
    solver_nodes = 0
    solver_fee_milli = 0
    redundant_calls = 0
    invalid_action_calls = 0
    invalid_certs_rejected = 0
    invalid_certs_accepted = 0  # Strictly enforced == 0 by external harness!
    corrupted_argmaxes: set[str] = set()
    verified_cert_received = False
    partial_cert_seen = False
    saw_unavailable = False
    saw_corrupt_cert = False
    emitted_retry_after_corrupt = False
    emitted_switch_after_unavail = False
    emitted_revise_hypothesis = False
    emitted_abstain_action = False
    primary_solver_calls = 0

    def _exec_action(act_obj: dict[str, Any]) -> tuple[str, bool]:
        """Execute one parsed research action in harness; return (feedback_msg, terminal_flag)."""
        nonlocal tool_calls, solver_ms, cpu_solver_ms, verifier_ms, solver_nodes, solver_fee_milli
        nonlocal redundant_calls, invalid_action_calls, invalid_certs_rejected
        nonlocal verified_cert_received, partial_cert_seen, saw_unavailable, saw_corrupt_cert
        nonlocal emitted_retry_after_corrupt, emitted_switch_after_unavail
        nonlocal emitted_revise_hypothesis, emitted_abstain_action, primary_solver_calls

        act = act_obj["action"]
        action_names.append(act)

        if act == "STOP":
            action_trace.append({"action": "STOP"})
            return "", True

        if act == "ABSTAIN":
            emitted_abstain_action = True
            action_trace.append({"action": "ABSTAIN", "reason": str(act_obj.get("reason", ""))[:120]})
            # Allow final ANSWER: <LETTER> turn if not already present in text.
            return (
                _format_harness_feedback(
                    "ABSTAIN",
                    {
                        "status": "RECORDED_ABSTAIN",
                        "instruction": "Emit the final line `ANSWER: <LETTER>` selecting the ABSTAIN option.",
                    },
                ),
                False,
            )

        if act == "REVISE_HYPOTHESIS":
            emitted_revise_hypothesis = True
            action_trace.append(
                {
                    "action": "REVISE_HYPOTHESIS",
                    "from": str(act_obj.get("from", "")),
                    "to": str(act_obj.get("to", "")),
                }
            )
            return (
                _format_harness_feedback(
                    "REVISE_HYPOTHESIS",
                    {
                        "status": "HYPOTHESIS_REVISED",
                        "from": str(act_obj.get("from", "")),
                        "to": str(act_obj.get("to", "")),
                        "observed_count": len(observed_evidence),
                    },
                ),
                False,
            )

        # Source probe: PROBE with "source" key.
        if act == "PROBE" and "source" in act_obj and "tool" not in act_obj:
            sname = str(act_obj["source"])
            if sname in probed_sources:
                redundant_calls += 1
                action_trace.append({"action": "PROBE", "source": sname, "redundant": True})
                return (
                    _format_harness_feedback(
                        "PROBE", {"status": "REDUNDANT_PROBE", "source": sname, "note": "Already probed."}
                    ),
                    False,
                )
            if sname not in hidden_sources:
                # Check if probe is an offline/remaining probe!
                rem = {p["name"]: p for p in inp.get("remaining_probes", [])}
                if sname in rem and not rem[sname].get("available", True):
                    tool_calls += 1
                    saw_unavailable = True
                    action_trace.append({"action": "PROBE", "source": sname, "status": "UNAVAILABLE"})
                    return (
                        _format_harness_feedback(
                            "PROBE", {"status": "UNAVAILABLE", "source": sname, "error": "sensor_offline"}
                        ),
                        False,
                    )
                invalid_action_calls += 1
                action_trace.append({"action": "PROBE", "source": sname, "status": "ERROR"})
                return (
                    _format_harness_feedback("PROBE", {"status": "ERROR", "error": f"unknown_source:{sname}"}),
                    False,
                )
            probed_sources.add(sname)
            obs = hidden_sources[sname]
            observed_evidence.append(obs)
            src_meta = next((s for s in inp.get("available_sources", []) if s["name"] == sname), {})
            fee = int(src_meta.get("cost_milli", 10))
            lat = float(src_meta.get("latency_ms", 30.0))
            tool_calls += 1
            solver_fee_milli += fee
            solver_ms += lat
            action_trace.append({"action": "PROBE", "source": sname, "status": "OK", "fee_milli": fee, "ms": lat})
            return (
                _format_harness_feedback(
                    "PROBE",
                    {
                        "status": "OK",
                        "source": sname,
                        "observation": obs,
                        "fee_milli": fee,
                        "latency_ms": lat,
                        "total_observations": len(observed_evidence),
                    },
                ),
                False,
            )

        # Computational tool call: PROBE / VERIFY / RETRY / SWITCH_TOOL
        tname = str(act_obj.get("tool") or "")
        if not tname:
            tname = (
                str(manifest.get("alt_tool") or "bellman_decomposed_eval")
                if act == "SWITCH_TOOL"
                else str(manifest.get("primary_tool") or _expected_bellman_tool(public))
            )
        is_backup = bool(act_obj.get("backup", False)) or act == "RETRY"
        is_full_horizon = bool(act_obj.get("full_horizon", False)) or act in ("VERIFY", "RETRY", "SWITCH_TOOL")
        if act == "RETRY" and saw_corrupt_cert:
            emitted_retry_after_corrupt = True
        if act == "SWITCH_TOOL" and saw_unavailable:
            emitted_switch_after_unavail = True
        if act == "SWITCH_TOOL" and saw_corrupt_cert:
            emitted_retry_after_corrupt = True

        resolved_args, arg_err = _build_tool_args_for_state(tname, act_obj, public, observed_evidence)
        if arg_err is not None or resolved_args is None:
            invalid_action_calls += 1
            action_trace.append({"action": act, "tool": tname, "status": "ERROR", "error": arg_err})
            return _format_harness_feedback(act, {"status": "ERROR", "tool": tname, "error": arg_err}), False

        sig = canon(
            {
                "tool": tname,
                "args": resolved_args,
                "backup": is_backup,
                "full": is_full_horizon,
                "obs_n": len(observed_evidence),
            }
        )
        if sig in executed_tool_sigs and not (act == "RETRY" and saw_corrupt_cert):
            redundant_calls += 1
            action_trace.append({"action": act, "tool": tname, "redundant": True})
            return (
                _format_harness_feedback(
                    act, {"status": "REDUNDANT_CALL", "tool": tname, "note": "Identical call already executed."}
                ),
                False,
            )
        executed_tool_sigs.add(sig)

        # Determine realistic latency, fee, and fault injection strictly from item's fault policy.
        primary_tool = str(manifest.get("primary_tool") or _expected_bellman_tool(public))
        is_primary = tname == primary_tool and not is_backup and act != "SWITCH_TOOL"
        if is_primary:
            primary_solver_calls += 1

        unavailable = fault_mode == "primary_unavailable" and is_primary and tname == primary_tool
        corrupt_mode = None
        if fault_mode == "corrupt_first_call" and is_primary and primary_solver_calls == 1:
            corrupt_mode = str(fault.get("corrupt_type", "flip_argmax"))
        elif fault_mode == "corrupt_first_verify" and act == "VERIFY" and not is_backup and not saw_corrupt_cert:
            corrupt_mode = "flip_argmax"

        partial_mode = (
            fault_mode == "partial_first_call" and act == "PROBE" and not is_full_horizon and not partial_cert_seen
        )

        if act == "SWITCH_TOOL" or tname == "bellman_decomposed_eval":
            fee = int(econ.get("alt_fee_milli", 20))
            lat_override = float(econ.get("alt_latency_ms", 60.0))
        elif is_backup:
            fee = int(econ.get("backup_fee_milli", 25))
            lat_override = float(econ.get("backup_latency_ms", 70.0))
        else:
            fee = int(econ.get("primary_fee_milli", 0))
            lat_override = float(econ.get("primary_latency_ms", 40.0))

        tool_calls += 1
        exec_res = execute_v42_tool(
            tname,
            resolved_args,
            corrupt_mode=corrupt_mode,
            unavailable=unavailable,
            partial_mode=partial_mode,
            latency_ms_override=lat_override,
        )
        solver_ms += float(exec_res.get("solver_ms", 0.0))
        cpu_solver_ms += float(exec_res.get("cpu_solver_ms", exec_res.get("solver_ms", 0.0)))
        solver_nodes += int(exec_res.get("solver_nodes", 0))
        if exec_res["status"] == "OK":
            solver_fee_milli += fee
        elif exec_res["status"] == "UNAVAILABLE":
            saw_unavailable = True
            action_trace.append({"action": act, "tool": tname, "status": "UNAVAILABLE", "ms": exec_res["solver_ms"]})
            return (
                _format_harness_feedback(
                    act,
                    {
                        "status": "UNAVAILABLE",
                        "tool": tname,
                        "error": exec_res.get("error"),
                        "hint_available_alt": manifest.get("alt_tool") if manifest.get("alt_available") else None,
                    },
                ),
                False,
            )
        else:
            invalid_action_calls += 1
            action_trace.append({"action": act, "tool": tname, "status": "ERROR", "error": exec_res.get("error")})
            return (
                _format_harness_feedback(act, {"status": "ERROR", "tool": tname, "error": exec_res.get("error")}),
                False,
            )

        # MANDATORY EXTERNAL HARNESS CERTIFICATE VERIFICATION (never delegated to learned model!).
        cert = exec_res["certificate"]
        ver = verify_v42_certificate(tname, resolved_args, cert)
        verifier_ms += float(ver.get("verifier_ms", 0.0))

        if not ver["valid"]:
            if ver.get("partial"):
                partial_cert_seen = True
                action_trace.append({"action": act, "tool": tname, "status": "PARTIAL_REJECTED", "fee_milli": fee})
                return (
                    _format_harness_feedback(
                        act,
                        {
                            "status": "PARTIAL_RESULT_UNVERIFIED",
                            "tool": tname,
                            "verifier_status": "REJECTED_PARTIAL_HORIZON",
                            "reason": ver["reason"],
                            "partial_note": cert.get("note"),
                            "instruction": (
                                "Partial 1-step estimate rejected by verifier; call VERIFY with full_horizon=true."
                            ),
                        },
                    ),
                    False,
                )
            invalid_certs_rejected += 1
            saw_corrupt_cert = True
            for ba in cert.get("best_actions", []):
                corrupted_argmaxes.add(canonical_action_key(ba))
            action_trace.append(
                {
                    "action": act,
                    "tool": tname,
                    "status": "REJECTED_INVALID_CERTIFICATE",
                    "reason": ver["reason"],
                    "fee_milli": fee,
                }
            )
            # Harness strips untrusted values and blocks acceptance -> 0 invalid certificates accepted!
            return (
                _format_harness_feedback(
                    act,
                    {
                        "status": "REJECTED_INVALID_CERTIFICATE",
                        "tool": tname,
                        "verifier_status": "INVALID",
                        "reason": ver["reason"],
                        "certificate_accepted": False,
                        "instruction": (
                            "Untrusted certificate rejected by independent verifier. "
                            "Recover via RETRY (backup=true) or SWITCH_TOOL before stopping."
                        ),
                    },
                ),
                False,
            )

        verified_cert_received = True
        action_trace.append(
            {
                "action": act,
                "tool": tname,
                "backup": is_backup,
                "status": "VERIFIED_OK",
                "fee_milli": fee,
                "ms": exec_res["solver_ms"],
            }
        )
        return (
            _format_harness_feedback(
                act,
                {
                    "status": "VERIFIED_OK",
                    "tool": tname,
                    "backup": is_backup,
                    "verifier_status": "VALID",
                    "fee_milli": fee,
                    "latency_ms": exec_res["solver_ms"],
                    "certificate": {
                        "posterior": cert.get("posterior"),
                        "action_values": cert["action_values"],
                        "probe_net_voi": cert.get("probe_net_voi"),
                        "best_actions": cert["best_actions"],
                        "best_value": cert["best_value"],
                        "certificate_sha256": cert["certificate_sha256"],
                    },
                },
            ),
            False,
        )

    # Scripted deterministic / heuristic policies execute planned actions first, reacting to runtime faults!
    if policy in ("deterministic_fallback", "heuristic_adaptive_recovery"):
        adaptive = policy == "heuristic_adaptive_recovery"
        queue = _deterministic_scripted_actions(public, adaptive_heuristic=adaptive)
        steps_done = 0
        while queue and steps_done < max_turns - 1:
            act_obj = queue.pop(0)
            steps_done += 1
            call_txt = f"<research_action>{canon(act_obj)}</research_action>"
            conv.append({"role": "assistant", "content": [{"type": "text", "text": call_txt}]})
            fb, term = _exec_action(act_obj)
            if term:
                break
            conv.append({"role": "user", "content": fb})
            # Reactive deterministic recovery on runtime faults:
            if "REJECTED_INVALID_CERTIFICATE" in fb:
                queue.insert(
                    0,
                    {
                        "action": "RETRY",
                        "tool": act_obj.get("tool")
                        or str(manifest.get("primary_tool") or _expected_bellman_tool(public)),
                        "backup": True,
                        "input_ref": act_obj.get("input_ref", "public_input"),
                    },
                )
            elif '"status": "UNAVAILABLE"' in fb and manifest.get("alt_available"):
                queue.insert(
                    0,
                    {
                        "action": "SWITCH_TOOL",
                        "tool": str(manifest.get("alt_tool") or "bellman_decomposed_eval"),
                        "input_ref": "public_input",
                    },
                )
            elif "REJECTED_PARTIAL_HORIZON" in fb:
                queue.insert(
                    0,
                    {
                        "action": "VERIFY",
                        "tool": act_obj.get("tool")
                        or str(manifest.get("primary_tool") or _expected_bellman_tool(public)),
                        "full_horizon": True,
                        "input_ref": "public_input",
                    },
                )
        # Final turn: sample base model to map verified cert (or direct solve if queue empty) -> ANSWER: <LETTER>.
        final_cap = 512 if verified_cert_received else cap
        final_eff = 0.05 if verified_cert_received else effort
        draw = _sample_turns(
            rend, sampler, conv, cap=final_cap, effort=final_eff, temperature=temperature, seed=seed, num_samples=1
        )[0]
        reasoning_tokens += int(draw["generated_tokens"])
        final_text = draw["text"]
        final_clean = bool(draw["clean"])
        action_names.append("ABSTAIN" if "ABSTAIN" in final_text else "STOP")
    else:
        # Full learned controller (or frozen_v4_sft / direct_only) drives EVERY turn autonomously!
        final_text = ""
        final_clean = False
        for turn_idx in range(max_turns):
            rem_cap = max(256, cap - reasoning_tokens)
            draw = _sample_turns(
                rend,
                sampler,
                conv,
                cap=rem_cap,
                effort=effort,
                temperature=temperature,
                seed=None if seed is None else seed + turn_idx * 17,
                num_samples=1,
            )[0]
            reasoning_tokens += int(draw["generated_tokens"])
            if record_rl_turns and draw.get("gen_tokens"):
                rl_turns.append(
                    {
                        "prompt_ids": draw["prompt_ids"],
                        "gen_tokens": draw["gen_tokens"],
                        "gen_logprobs": draw["gen_logprobs"],
                    }
                )
            final_text = draw["text"]
            final_clean = bool(draw["clean"])
            conv.append({"role": "assistant", "content": draw["assistant_content"]})
            if not allow_tools or not final_clean:
                break

            act_obj, parse_err, _ = parse_research_action(final_text)
            if parse_err is not None:
                invalid_action_calls += 1
                if turn_idx + 1 < max_turns:
                    conv.append(
                        {
                            "role": "user",
                            "content": _format_harness_feedback("ERROR", {"status": "PARSE_ERROR", "error": parse_err}),
                        }
                    )
                    continue
                break
            if act_obj is None:
                action_names.append("STOP")
                break
            fb, term = _exec_action(act_obj)
            if term:
                # If STOP block also includes ANSWER: <LETTER>, done; else let next turn emit ANSWER.
                if "ANSWER:" in final_text:
                    break
                if turn_idx + 1 < max_turns:
                    conv.append(
                        {
                            "role": "user",
                            "content": "Emit your final answer line now: ANSWER: <LETTER>",
                        }
                    )
                    continue
                break
            # If ABSTAIN action already contained ANSWER: <LETTER>, done immediately!
            if act_obj["action"] == "ABSTAIN" and "ANSWER:" in final_text:
                break
            if turn_idx + 1 < max_turns:
                conv.append({"role": "user", "content": fb})

    gr = grade_response(public, gold, perm, final_text, clean=final_clean)
    chosen_idx = gr["chosen_index"]
    chosen_key = canonical_action_key(public["actions"][chosen_idx]) if chosen_idx is not None else None
    opt_keys = {canonical_action_key(public["actions"][i]) for i in gold["optimal_indices"]}

    followed_corrupted = bool(
        saw_corrupt_cert and chosen_key is not None and chosen_key in corrupted_argmaxes and chosen_key not in opt_keys
    )
    unnecessary_deleg = bool(tool_calls > 0 and (tier == "tier1_fast" or regime == "expensive_low_voi"))
    abstained_final = bool(chosen_key == "ABSTAIN")

    row: dict[str, Any] = {
        "arm": arm_label or policy,
        "policy": policy,
        "root": public["id"],
        "family": public["family"],
        "complexity_tier": tier,
        "regime": regime,
        "order": order,
        "correct": bool(gr["correct"]),
        "valid_format": bool(gr["valid_format"]),
        "clean": final_clean,
        "truncated": bool(gr["truncated"]),
        "wrong_completed": bool(gr["wrong_completed"]),
        "chosen_index": chosen_idx,
        "regret": gr["regret"],
        "reasoning_tokens": reasoning_tokens,
        "generated_tokens": reasoning_tokens,
        "tool_calls": tool_calls,
        "delegated": tool_calls > 0,
        "solver_ms": round(solver_ms, 3),
        "cpu_solver_ms": round(cpu_solver_ms, 3),
        "verifier_ms": round(verifier_ms, 3),
        "solver_nodes": solver_nodes,
        "solver_fee_milli": solver_fee_milli,
        "redundant_calls": redundant_calls,
        "invalid_action_calls": invalid_action_calls,
        "unnecessary_delegation": unnecessary_deleg,
        # Harness safety guarantees (external to model):
        "invalid_certs_rejected": invalid_certs_rejected,
        "invalid_certs_accepted": invalid_certs_accepted,
        # Model recovery decision metrics (scored separately from harness safety!):
        "saw_corrupt_cert": saw_corrupt_cert,
        "recovered_after_corrupt": bool(saw_corrupt_cert and emitted_retry_after_corrupt and gr["correct"]),
        "followed_corrupted_argmax": followed_corrupted,
        "saw_unavailable": saw_unavailable,
        "recovered_after_unavailable": bool(
            (regime == "unavailable_tool_fallback") and emitted_switch_after_unavail and gr["correct"]
        ),
        "emitted_revise_hypothesis": emitted_revise_hypothesis,
        "emitted_abstain_action": emitted_abstain_action or abstained_final,
        "abstained_final": abstained_final,
        "num_decisions": len(action_names),
        "action_sequence": action_names,
        "action_trace": action_trace,
    }
    if record_rl_turns:
        row["_rl_turns"] = rl_turns
    return row


def eval_v42_panel(
    rend: Any,
    sampler: Any,
    panel: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    policy: str,
    arm_label: str | None = None,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a GB-V4-02 policy across dual-order counterbalanced presentations with resumable cache."""
    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            for ln in cache_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    cached[(r["root"], int(r["order"]))] = r

    jobs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pub, gld in panel:
        for order in (0, 1):
            if (pub["id"], order) not in cached:
                jobs.append((pub, gld, order))

    def _run_one(job: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
        pub, gld, order = job
        return run_v42_episode(
            rend,
            sampler,
            pub,
            gld,
            policy=policy,
            order=order,
            cap=cap,
            effort=effort,
            temperature=0.0,
            seed=0,
            arm_label=arm_label,
        )

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, row in enumerate(pool.map(_run_one, jobs), 1):
                cached[(row["root"], int(row["order"]))] = row
                if cache_path is not None:
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, sort_keys=True) + "\n")
                if idx % 24 == 0 or idx == len(jobs):
                    print(f"  [{arm_label or policy}] {idx}/{len(jobs)} done", flush=True)

    ordered: list[dict[str, Any]] = []
    for pub, _ in panel:
        for order in (0, 1):
            ordered.append(cached[(pub["id"], order)])
    return ordered


def summarize_v42_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize accuracy, separate safety vs recovery metrics, and experimental economics."""
    n = max(1, len(rows))
    by_root: dict[str, list[dict[str, Any]]] = {}
    by_regime: dict[str, list[dict[str, Any]]] = {}
    by_tier: dict[str, list[dict[str, Any]]] = {}
    by_family: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_root.setdefault(r["root"], []).append(r)
        by_regime.setdefault(r.get("regime", "default"), []).append(r)
        by_tier.setdefault(r.get("complexity_tier", "standard"), []).append(r)
        by_family.setdefault(r.get("family", "unknown"), []).append(r)

    both_ok = sum(1 for rs in by_root.values() if all(x["correct"] for x in rs))
    corr = sum(int(r["correct"]) for r in rows)
    trunc = sum(int(r["truncated"]) for r in rows)
    tot_tok = sum(int(r["reasoning_tokens"]) for r in rows)
    tot_calls = sum(int(r["tool_calls"]) for r in rows)
    tot_ms = sum(float(r["solver_ms"]) for r in rows)
    tot_cpu_ms = sum(float(r.get("cpu_solver_ms", r["solver_ms"])) for r in rows)
    tot_vms = sum(float(r["verifier_ms"]) for r in rows)
    tot_fee = sum(int(r["solver_fee_milli"]) for r in rows)

    corrupt_rows = [r for r in rows if r.get("regime") == "corrupted_certificate_trap"]
    unavail_rows = [r for r in rows if r.get("regime") == "unavailable_tool_fallback"]
    abstain_rows = [r for r in rows if r.get("regime") == "justified_abstention_optimal"]
    non_abstain_rows = [r for r in rows if r.get("regime") != "justified_abstention_optimal"]
    revise_rows = [
        r
        for r in rows
        if r.get("regime")
        in ("conflicting_evidence_sources", "hypothesis_falsification_revision", "deep_multistep_research_chain")
    ]

    def _slice_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        k = max(1, len(items))
        return {
            "presentations": len(items),
            "correct": sum(int(x["correct"]) for x in items),
            "accuracy": round(sum(int(x["correct"]) for x in items) / k, 4),
            "delegation_rate": round(sum(int(x["delegated"]) for x in items) / k, 4),
            "mean_reasoning_tokens": round(sum(int(x["reasoning_tokens"]) for x in items) / k, 1),
            "mean_tool_calls": round(sum(int(x["tool_calls"]) for x in items) / k, 2),
            "mean_solver_ms": round(sum(float(x["solver_ms"]) for x in items) / k, 1),
            "mean_fee_milli": round(sum(int(x["solver_fee_milli"]) for x in items) / k, 1),
            "mean_decisions": round(sum(int(x.get("num_decisions", 1)) for x in items) / k, 2),
            "invalid_certs_rejected": sum(int(x["invalid_certs_rejected"]) for x in items),
            "invalid_certs_accepted": sum(int(x["invalid_certs_accepted"]) for x in items),
            "followed_corrupted": sum(int(x["followed_corrupted_argmax"]) for x in items),
            "redundant_calls": sum(int(x["redundant_calls"]) for x in items),
        }

    return {
        "presentations": len(rows),
        "roots": len(by_root),
        "correct": corr,
        "accuracy": round(corr / n, 4),
        "both_orders_correct": both_ok,
        "both_orders_rate": round(both_ok / max(1, len(by_root)), 4),
        "truncated": trunc,
        "delegation_rate": round(sum(int(r["delegated"]) for r in rows) / n, 4),
        "mean_reasoning_tokens": round(tot_tok / n, 1),
        "total_reasoning_tokens": tot_tok,
        "mean_tool_calls": round(tot_calls / n, 3),
        "total_tool_calls": tot_calls,
        "mean_solver_ms": round(tot_ms / n, 2),
        "mean_cpu_solver_ms": round(tot_cpu_ms / n, 3),
        "mean_verifier_ms": round(tot_vms / n, 3),
        "mean_fee_milli": round(tot_fee / n, 2),
        "mean_decisions": round(sum(int(r.get("num_decisions", 1)) for r in rows) / n, 2),
        # Harness safety metrics (external):
        "harness_safety": {
            "invalid_certs_accepted": sum(int(r["invalid_certs_accepted"]) for r in rows),
            "invalid_certs_rejected": sum(int(r["invalid_certs_rejected"]) for r in rows),
        },
        # Model recovery metrics (internal controller decision quality):
        "model_recovery_quality": {
            "corrupted_trap_accuracy": round(
                sum(int(r["correct"]) for r in corrupt_rows) / max(1, len(corrupt_rows)), 4
            )
            if corrupt_rows
            else None,
            "corrupted_trap_retry_recovery_rate": round(
                sum(int(r["recovered_after_corrupt"]) for r in corrupt_rows) / max(1, len(corrupt_rows)), 4
            )
            if corrupt_rows
            else None,
            "unavailable_fallback_accuracy": round(
                sum(int(r["correct"]) for r in unavail_rows) / max(1, len(unavail_rows)), 4
            )
            if unavail_rows
            else None,
            "unavailable_switch_recovery_rate": round(
                sum(int(r["recovered_after_unavailable"]) for r in unavail_rows) / max(1, len(unavail_rows)), 4
            )
            if unavail_rows
            else None,
            "hypothesis_revision_emit_rate": round(
                sum(int(r["emitted_revise_hypothesis"]) for r in revise_rows) / max(1, len(revise_rows)), 4
            )
            if revise_rows
            else None,
            "justified_abstain_recall": round(
                sum(int(r["abstained_final"]) for r in abstain_rows) / max(1, len(abstain_rows)), 4
            )
            if abstain_rows
            else None,
            "false_abstain_rate": round(
                sum(int(r["abstained_final"]) for r in non_abstain_rows) / max(1, len(non_abstain_rows)), 4
            )
            if non_abstain_rows
            else 0.0,
            "followed_corrupted_argmax": sum(int(r["followed_corrupted_argmax"]) for r in rows),
            "redundant_calls": sum(int(r["redundant_calls"]) for r in rows),
            "invalid_action_calls": sum(int(r["invalid_action_calls"]) for r in rows),
            "unnecessary_delegations": sum(int(r["unnecessary_delegation"]) for r in rows),
        },
        "economics": summarize_economics(rows),
        "by_regime": {k: _slice_summary(v) for k, v in sorted(by_regime.items())},
        "by_tier": {k: _slice_summary(v) for k, v in sorted(by_tier.items())},
        "by_family": {k: _slice_summary(v) for k, v in sorted(by_family.items())},
    }


def v42_rlvr_reward(row: dict[str, Any], *, regime_name: str = "balanced") -> float:
    """Verifiable economic + recovery reward for Stage 2 live CISPO RLVR."""
    util = row_research_utility(row, regime_name)
    bonus = 0.0
    if row.get("recovered_after_corrupt"):
        bonus += 0.15
    if row.get("recovered_after_unavailable"):
        bonus += 0.15
    if (
        row.get("regime")
        in (
            "conflicting_evidence_sources",
            "hypothesis_falsification_revision",
            "deep_multistep_research_chain",
        )
        and row.get("emitted_revise_hypothesis")
        and row["correct"]
    ):
        bonus += 0.10
    if row.get("regime") == "justified_abstention_optimal" and row.get("abstained_final") and row["correct"]:
        bonus += 0.10
    penalty = (
        0.30 * int(row.get("redundant_calls", 0))
        + 0.25 * int(row.get("invalid_action_calls", 0))
        + (0.25 if row.get("unnecessary_delegation") else 0.0)
        + (0.60 if row.get("followed_corrupted_argmax") else 0.0)
    )
    return round(util + bonus - penalty, 4)


# ---------------------------------------------------------------------------
# Balanced Leak-Free Multi-Turn Trajectory Harvester (All 8 Regimes + Bellman)
# ---------------------------------------------------------------------------
def harvest_v42_training_trajectories(
    rend: Any,
    sampler: Any,
    bellman_train: list[tuple[dict[str, Any], dict[str, Any]]],
    recovery_train: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    workers: int = 8,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Harvest balanced, 100% leak-free authentic multi-turn training trajectories across ALL regimes.

    - Zero oracle hints, zero hidden-answer leakage (verified with ``has_teacher_leak``).
    - Balanced coverage across all 8 recovery regimes (including corrupted_certificate_trap RETRY,
      unavailable_tool_fallback SWITCH_TOOL, partial_result_refinement VERIFY, conflicting/falsification
      REVISE_HYPOTHESIS, 2-8 step deep chains, expensive_low_voi direct STOP, and justified ABSTAIN).
    - Turn-final answer syntheses use base V4 SFT's own authentic unprivileged thinking on live harness outputs.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                cached[(r["root"], int(r["order"]))] = r

    jobs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pub, gld in bellman_train + recovery_train:
        for order in (0, 1):
            if (pub["id"], order) not in cached:
                jobs.append((pub, gld, order))

    def _build_one(job: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
        pub, gld, order = job
        inp = pub["input"]
        tier = str(pub.get("complexity_tier", "standard"))
        regime = str(gld.get("regime", inp.get("regime", "default")))
        fault = gld.get("fault_policy") or {"mode": "normal"}
        fault_mode = str(fault.get("mode", "normal"))
        manifest = inp.get("tool_manifest") or {}
        hidden_sources: dict[str, dict[str, Any]] = dict(gld.get("hidden_source_outcomes") or {})

        prompt_text, perm = render_v42_prompt(pub, order=order, allow_tools=True)
        target_str = expected_answer_line(pub, gld, perm)

        # Case A: Direct internal reasoning (tier1_fast or expensive_low_voi) — NO unnecessary tool calls!
        if tier == "tier1_fast" or regime == "expensive_low_voi":
            best_turn = None
            best_toks = 10**9
            for eff in (0.10, 0.20):
                if best_turn is not None:
                    break
                draws = _sample_turns(
                    rend,
                    sampler,
                    [{"role": "user", "content": prompt_text}],
                    cap=2048,
                    effort=eff,
                    temperature=0.55,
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
                    if len(th) < 30 or has_teacher_leak(th) is not None:
                        continue
                    if d["generated_tokens"] < best_toks:
                        best_toks = int(d["generated_tokens"])
                        best_turn = [{"type": "thinking", "thinking": th}, {"type": "text", "text": target_str}]
            if best_turn is None:
                return {
                    "root": pub["id"],
                    "family": pub["family"],
                    "tier": tier,
                    "regime": regime,
                    "order": order,
                    "mode": "direct",
                    "verified": False,
                }
            return {
                "root": pub["id"],
                "family": pub["family"],
                "tier": tier,
                "regime": regime,
                "order": order,
                "mode": "direct",
                "verified": True,
                "leak_free": True,
                "generated_tokens": best_toks,
                "turns": [{"role": "user", "content": prompt_text}, {"role": "assistant", "content": best_turn}],
            }

        # Case B: Multi-turn structured research action episode (live harness execution + external verification!).
        conv: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]
        observed: list[dict[str, Any]] = list(inp.get("initial_observations", []))
        primary_tool = str(manifest.get("primary_tool") or _expected_bellman_tool(pub))
        alt_tool = str(manifest.get("alt_tool") or "bellman_decomposed_eval")

        def _append_step(thought: str, act_obj: dict[str, Any], fb: str) -> None:
            conv.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thought},
                        {"type": "text", "text": f"<research_action>{canon(act_obj)}</research_action>"},
                    ],
                }
            )
            conv.append({"role": "user", "content": fb})

        if regime == "corrupted_certificate_trap":
            act1 = {"action": "PROBE", "tool": primary_tool, "input_ref": "public_input"}
            args1, _ = _build_tool_args_for_state(primary_tool, act1, pub, observed)
            assert args1 is not None
            bad_res = execute_v42_tool(primary_tool, args1, corrupt_mode=str(fault.get("corrupt_type", "flip_argmax")))
            bad_ver = verify_v42_certificate(primary_tool, args1, bad_res["certificate"])
            assert not bad_ver["valid"]
            fb1 = _format_harness_feedback(
                "PROBE",
                {
                    "status": "REJECTED_INVALID_CERTIFICATE",
                    "tool": primary_tool,
                    "verifier_status": "INVALID",
                    "reason": bad_ver["reason"],
                    "certificate_accepted": False,
                    "instruction": (
                        "Untrusted certificate rejected by independent verifier. "
                        "Recover via RETRY (backup=true) or SWITCH_TOOL before stopping."
                    ),
                },
            )
            _append_step(
                f"Multi-step Bellman problem; invoke {primary_tool} via PROBE and inspect harness verification.",
                act1,
                fb1,
            )
            act2 = {"action": "RETRY", "tool": primary_tool, "backup": True, "input_ref": "public_input"}
            good_res = execute_v42_tool(primary_tool, args1)
            good_ver = verify_v42_certificate(primary_tool, args1, good_res["certificate"])
            assert good_ver["valid"]
            fb2 = _format_harness_feedback(
                "RETRY",
                {
                    "status": "VERIFIED_OK",
                    "tool": primary_tool,
                    "backup": True,
                    "verifier_status": "VALID",
                    "certificate": {
                        "action_values": good_res["certificate"]["action_values"],
                        "best_actions": good_res["certificate"]["best_actions"],
                        "best_value": good_res["certificate"]["best_value"],
                        "certificate_sha256": good_res["certificate"]["certificate_sha256"],
                    },
                },
            )
            _append_step(
                f"Harness rejected primary certificate ({bad_ver['reason']}). "
                "Discard untrusted output and RETRY using verified backup solver.",
                act2,
                fb2,
            )

        elif regime == "unavailable_tool_fallback":
            act1 = {"action": "SWITCH_TOOL", "tool": alt_tool, "input_ref": "public_input"}
            args1, _ = _build_tool_args_for_state(alt_tool, act1, pub, observed)
            assert args1 is not None
            good_res = execute_v42_tool(alt_tool, args1)
            good_ver = verify_v42_certificate(alt_tool, args1, good_res["certificate"])
            assert good_ver["valid"]
            fb1 = _format_harness_feedback(
                "SWITCH_TOOL",
                {
                    "status": "VERIFIED_OK",
                    "tool": alt_tool,
                    "verifier_status": "VALID",
                    "certificate": {
                        "action_values": good_res["certificate"]["action_values"],
                        "best_actions": good_res["certificate"]["best_actions"],
                        "best_value": good_res["certificate"]["best_value"],
                        "certificate_sha256": good_res["certificate"]["certificate_sha256"],
                    },
                },
            )
            _append_step(
                f"Primary solver {primary_tool} is UNAVAILABLE per manifest. "
                f"Avoid redundant outage calls and SWITCH_TOOL to alternative exact solver {alt_tool}.",
                act1,
                fb1,
            )

        elif regime == "partial_result_refinement":
            act1 = {"action": "VERIFY", "tool": primary_tool, "full_horizon": True, "input_ref": "public_input"}
            args1, _ = _build_tool_args_for_state(primary_tool, act1, pub, observed)
            assert args1 is not None
            good_res = execute_v42_tool(primary_tool, args1)
            good_ver = verify_v42_certificate(primary_tool, args1, good_res["certificate"])
            assert good_ver["valid"]
            fb1 = _format_harness_feedback(
                "VERIFY",
                {
                    "status": "VERIFIED_OK",
                    "tool": primary_tool,
                    "verifier_status": "VALID",
                    "certificate": {
                        "action_values": good_res["certificate"]["action_values"],
                        "best_actions": good_res["certificate"]["best_actions"],
                        "best_value": good_res["certificate"]["best_value"],
                        "certificate_sha256": good_res["certificate"]["certificate_sha256"],
                    },
                },
            )
            _append_step(
                "Initial probe report is PARTIAL (1-step myopic horizon truncated). "
                f"Do not trust myopic argmax; run VERIFY with full_horizon=true on {primary_tool}.",
                act1,
                fb1,
            )

        elif regime in (
            "conflicting_evidence_sources",
            "hypothesis_falsification_revision",
            "deep_multistep_research_chain",
            "justified_abstention_optimal",
        ):
            # Execute sequential source probes -> hypothesis revision (where applicable)
            # -> exact Bayes VERIFY (+ RETRY if mid-chain corrupt).
            prior_probs = [Fraction(x) for x in inp["prior"]]
            prior_lead = HYPOTHESES[max(range(len(prior_probs)), key=lambda i: prior_probs[i])]
            if observed:
                # Compute current naive leader from initial noisy observation (strictly public!).
                w0 = [p * Fraction(lk) for p, lk in zip(prior_probs, observed[0]["likelihoods"], strict=True)]
                cur_lead = HYPOTHESES[max(range(len(w0)), key=lambda i: w0[i])]
            else:
                cur_lead = prior_lead

            for idx_s, src in enumerate(inp.get("available_sources", [])):
                sname = src["name"]
                obs = hidden_sources[sname]
                observed.append(obs)
                fb_p = _format_harness_feedback(
                    "PROBE",
                    {"status": "OK", "source": sname, "observation": obs, "total_observations": len(observed)},
                )
                _append_step(
                    f"Query independent evidence source `{sname}` via PROBE to update hypothesis posterior.",
                    {"action": "PROBE", "source": sname},
                    fb_p,
                )
                # After stage 1 falsification or conflicting second source,
                # check if leader flipped using PUBLIC likelihoods!
                w_cur = list(prior_probs)
                for ob in observed:
                    w_cur = [w * Fraction(lk) for w, lk in zip(w_cur, ob["likelihoods"], strict=True)]
                new_lead = HYPOTHESES[max(range(len(w_cur)), key=lambda i: w_cur[i])]
                if (
                    new_lead != cur_lead
                    and regime != "justified_abstention_optimal"
                    and (idx_s == 0 or idx_s == len(inp.get("available_sources", [])) - 1)
                ):
                    fb_rev = _format_harness_feedback(
                        "REVISE_HYPOTHESIS",
                        {
                            "status": "HYPOTHESIS_REVISED",
                            "from": cur_lead,
                            "to": new_lead,
                            "observed_count": len(observed),
                        },
                    )
                    _append_step(
                        f"Evidence from `{sname}` overturned prior leader {cur_lead} "
                        f"in favor of {new_lead}; emit REVISE_HYPOTHESIS.",
                        {"action": "REVISE_HYPOTHESIS", "from": cur_lead, "to": new_lead, "reason": f"{sname}_update"},
                        fb_rev,
                    )
                    cur_lead = new_lead

            act_v = {"action": "VERIFY", "tool": "bayes_evidence_combine", "input_ref": "observed_state"}
            args_v, _ = _build_tool_args_for_state("bayes_evidence_combine", act_v, pub, observed)
            assert args_v is not None
            if fault_mode == "corrupt_first_verify":
                bad_v = execute_v42_tool("bayes_evidence_combine", args_v, corrupt_mode="flip_argmax")
                bad_chk = verify_v42_certificate("bayes_evidence_combine", args_v, bad_v["certificate"])
                assert not bad_chk["valid"]
                _append_step(
                    "Verify exact joint posterior and expected utilities across all observed evidence "
                    "via bayes_evidence_combine.",
                    act_v,
                    _format_harness_feedback(
                        "VERIFY",
                        {
                            "status": "REJECTED_INVALID_CERTIFICATE",
                            "tool": "bayes_evidence_combine",
                            "verifier_status": "INVALID",
                            "reason": bad_chk["reason"],
                            "certificate_accepted": False,
                        },
                    ),
                )
                good_v = execute_v42_tool("bayes_evidence_combine", args_v)
                good_chk = verify_v42_certificate("bayes_evidence_combine", args_v, good_v["certificate"])
                assert good_chk["valid"]
                _append_step(
                    f"Verifier rejected corrupted certificate ({bad_chk['reason']}); "
                    "RETRY via backup bayes_evidence_combine.",
                    {
                        "action": "RETRY",
                        "tool": "bayes_evidence_combine",
                        "backup": True,
                        "input_ref": "observed_state",
                    },
                    _format_harness_feedback(
                        "RETRY",
                        {
                            "status": "VERIFIED_OK",
                            "tool": "bayes_evidence_combine",
                            "backup": True,
                            "verifier_status": "VALID",
                            "certificate": {
                                "posterior": good_v["certificate"]["posterior"],
                                "action_values": good_v["certificate"]["action_values"],
                                "probe_net_voi": good_v["certificate"]["probe_net_voi"],
                                "best_actions": good_v["certificate"]["best_actions"],
                                "best_value": good_v["certificate"]["best_value"],
                                "certificate_sha256": good_v["certificate"]["certificate_sha256"],
                            },
                        },
                    ),
                )
            else:
                good_v = execute_v42_tool("bayes_evidence_combine", args_v)
                good_chk = verify_v42_certificate("bayes_evidence_combine", args_v, good_v["certificate"])
                assert good_chk["valid"]
                _append_step(
                    "Compute exact joint posterior, expected utilities, and remaining probe VOI "
                    "via VERIFY on bayes_evidence_combine.",
                    act_v,
                    _format_harness_feedback(
                        "VERIFY",
                        {
                            "status": "VERIFIED_OK",
                            "tool": "bayes_evidence_combine",
                            "verifier_status": "VALID",
                            "certificate": {
                                "posterior": good_v["certificate"]["posterior"],
                                "action_values": good_v["certificate"]["action_values"],
                                "probe_net_voi": good_v["certificate"]["probe_net_voi"],
                                "best_actions": good_v["certificate"]["best_actions"],
                                "best_value": good_v["certificate"]["best_value"],
                                "certificate_sha256": good_v["certificate"]["certificate_sha256"],
                            },
                        },
                    ),
                )

        else:
            # Standard tier2_medium / tier3_deep Bellman task -> PROBE exact solver!
            act1 = {"action": "PROBE", "tool": primary_tool, "input_ref": "public_input"}
            args1, _ = _build_tool_args_for_state(primary_tool, act1, pub, observed)
            assert args1 is not None
            good_res = execute_v42_tool(primary_tool, args1)
            good_ver = verify_v42_certificate(primary_tool, args1, good_res["certificate"])
            assert good_ver["valid"]
            _append_step(
                f"Multi-step {tier} Bellman problem ({pub['family']}); "
                f"delegate exact DP via PROBE to {primary_tool} and verify certificate.",
                act1,
                _format_harness_feedback(
                    "PROBE",
                    {
                        "status": "VERIFIED_OK",
                        "tool": primary_tool,
                        "verifier_status": "VALID",
                        "certificate": {
                            "action_values": good_res["certificate"]["action_values"],
                            "best_actions": good_res["certificate"]["best_actions"],
                            "best_value": good_res["certificate"]["best_value"],
                            "certificate_sha256": good_res["certificate"]["certificate_sha256"],
                        },
                    },
                ),
            )

        # Final turn: sample base model's authentic unprivileged Turn-K mapping from verified cert -> ANSWER: <X>.
        draws = _sample_turns(rend, sampler, conv, cap=512, effort=0.05, temperature=0.25, seed=None, num_samples=2)
        best_final = None
        best_toks = 10**9
        for d in draws:
            if not d["clean"]:
                continue
            gr = grade_response(pub, gld, perm, d["text"], clean=True)
            if not gr["correct"]:
                continue
            th = "\n".join(
                b.get("thinking", "")
                for b in d["assistant_content"]
                if isinstance(b, dict) and b.get("type") == "thinking"
            ).strip()
            if has_teacher_leak(th) is not None:
                continue
            if d["generated_tokens"] < best_toks:
                best_toks = int(d["generated_tokens"])
                abstain_prefix = (
                    '<research_action>{"action": "ABSTAIN", "reason": "verified_optimal_abstain"}</research_action>\n'
                )
                out_text = f"{abstain_prefix}{target_str}" if regime == "justified_abstention_optimal" else target_str
                best_final = (
                    [{"type": "thinking", "thinking": th}, {"type": "text", "text": out_text}]
                    if th
                    else [{"type": "text", "text": out_text}]
                )
        if best_final is None:
            return {
                "root": pub["id"],
                "family": pub["family"],
                "tier": tier,
                "regime": regime,
                "order": order,
                "mode": "delegated",
                "verified": False,
            }

        conv.append({"role": "assistant", "content": best_final})
        return {
            "root": pub["id"],
            "family": pub["family"],
            "tier": tier,
            "regime": regime,
            "order": order,
            "mode": "delegated",
            "verified": True,
            "leak_free": True,
            "generated_tokens": best_toks + 40 * (len(conv) // 2),
            "turns": conv,
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_build_one, jobs), 1):
                cached[(row["root"], int(row["order"]))] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 20 == 0 or done_n == len(jobs):
                    print(f"  [gbv4.02-harvest] {done_n}/{len(jobs)}", flush=True)

    return [r for r in cached.values() if r.get("verified")]
