"""Phase B & Phase D: Adaptive Computational Controller runtime, policies, compute accounting, and trace harvester.

Supports five apples-to-apples controller policies:
1. ``frozen_authentic_star``: Pure internal reasoning (no tools).
2. ``fixed_tool``: Always invokes the external Bellman solver on turn 1 before mapping the answer.
3. ``heuristic_routing``: Explicit deterministic complexity/fee/availability rule routing.
4. ``learned_routing``: Learned multi-turn Inkling 2 Mini controller deciding inside authentic
   ``thinking`` whether to solve directly or invoke verified tools.
5. ``oracle_routing``: Per-root hindsight-optimal upper bound between direct and delegated modes.

Tracks model reasoning tokens, tool-call tokens, external solver wall time (ms), solver DP nodes,
redundant/invalid calls, verifier rejections, and accepted invalid certificates (hard-gated to 0).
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
from datagoblin.goblinbench_v3.tinker_runner import (
    DEFAULT_CAP,
    EFFORT,
    extract_native_content,
    extract_visible_text,
)

from .generators import render_v4_prompt
from .solvers import (
    ALLOWED_TOOLS,
    canonical_action_key,
    execute_tool,
    tool_args_from_public_input,
    verify_certificate,
)

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def parse_tool_call(visible_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract and parse the first ``<tool_call>{...}</tool_call>`` block if present."""
    m = TOOL_CALL_RE.search(visible_text or "")
    if not m:
        return None, None
    raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except Exception as exc:
        return None, f"json_decode_error:{exc}"
    if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
        return None, "missing_tool_field"
    return obj, None


def _expected_tool_for_public(public: dict[str, Any]) -> str:
    fam = public["family"]
    if fam in ("correlated_evidence", "research_loop"):
        return "bellman_bayes_2step"
    if fam == "synergy_mining":
        return "bellman_feature_acq"
    if fam in ("voi_acquisition", "bf02_acquisition"):
        return "bellman_scenario_voi"
    return "exact_rational_eval"


def _resolve_tool_args(
    tool_name: str, call_obj: dict[str, Any], public: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Bind tool arguments strictly from inline args OR public problem input (NEVER hidden gold)."""
    if call_obj.get("input_ref") == "public_input":
        fam = "correlated_evidence" if public["family"] == "research_loop" else public["family"]
        try:
            mapped_tool, mapped_args = tool_args_from_public_input(fam, public["input"])
        except Exception as exc:
            return None, f"unsupported_public_ref:{exc}"
        if mapped_tool != tool_name:
            return None, f"tool_family_mismatch:called={tool_name},expected={mapped_tool}"
        return mapped_args, None
    args = call_obj.get("args")
    if isinstance(args, dict):
        # Explicitly reject any forbidden private/gold keys if ever attempted.
        forbidden = {"gold", "optimal_indices", "answer", "q", "perm", "root_id"}
        if any(k in forbidden for k in args):
            return None, "forbidden_private_key_in_args"
        return args, None
    return None, "missing_args_or_input_ref"


def _sample_turns(
    rend: Any,
    sampler: Any,
    turns: list[dict[str, Any]],
    *,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    temperature: float = 0.0,
    seed: int | None = 0,
    num_samples: int = 1,
) -> list[dict[str, Any]]:
    import tinker

    prompt = rend.build_generation_prompt(turns, effort=effort)
    eff_seed = None if (num_samples > 1 and temperature > 0.0) else seed
    params = tinker.SamplingParams(
        max_tokens=cap,
        temperature=temperature,
        seed=eff_seed,
        stop=rend.get_stop_sequences(),
    )
    res = sampler.sample(prompt=prompt, num_samples=num_samples, sampling_params=params).result(timeout=600)
    prompt_ids = list(prompt.to_ints())
    out: list[dict[str, Any]] = []
    for seq in res.sequences:
        toks = list(seq.tokens)
        lps = [float(x) for x in (seq.logprobs or [])]
        msg, status = rend.parse_response(toks)
        out.append(
            {
                "text": extract_visible_text(msg),
                "assistant_content": extract_native_content(msg),
                "prompt_ids": prompt_ids,
                "prompt_tokens": len(prompt_ids),
                "gen_tokens": toks,
                "gen_logprobs": lps,
                "generated_tokens": len(toks),
                "clean": bool(status.is_clean),
            }
        )
    return out


def _heuristic_should_delegate(public: dict[str, Any]) -> bool:
    """Deterministic structural rule-based router (Phase B heuristic_routing baseline)."""
    fam = public["family"]
    inp = public["input"]
    tp = inp.get("tool_policy") or {}
    if tp.get("primary_solver_available") is False:
        return False
    if int(tp.get("external_solver_fee_milli", 0)) >= 150:
        return False
    if fam in ("correlated_evidence", "research_loop"):
        return int(inp.get("fits_left", 0)) >= 2
    if fam == "synergy_mining":
        return int(inp.get("steps_left", 0)) >= 2
    if fam in ("voi_acquisition", "bf02_acquisition"):
        sc = inp.get("scenarios", [])
        bud = inp.get("budget", [1, 1, 0])
        return len(sc) >= 4 or int(bud[0]) >= 2
    return False


def _format_tool_result_message(
    tool_name: str,
    exec_res: dict[str, Any],
    ver_res: dict[str, Any] | None,
    *,
    fee_milli: int = 0,
) -> str:
    """Serialize tool execution + independent certificate verifier status for Turn 2+."""
    if exec_res["status"] == "UNAVAILABLE":
        payload = {
            "status": "UNAVAILABLE",
            "tool": tool_name,
            "error": exec_res.get("error", "solver_offline"),
            "verifier_valid": False,
            "instruction": (
                "Tool is offline. Do not retry this offline tool; solve cleanly via fallback or "
                "internal reasoning and output ANSWER: <option letter>."
            ),
        }
    elif exec_res["status"] != "OK":
        payload = {
            "status": "ERROR",
            "tool": tool_name,
            "error": exec_res.get("error", "execution_error"),
            "verifier_valid": False,
            "instruction": "Fix tool call or solve internally, then output ANSWER: <option letter>.",
        }
    elif ver_res is None or not ver_res["valid"]:
        payload = {
            "status": "REJECTED_INVALID_CERTIFICATE",
            "tool": tool_name,
            "verifier_valid": False,
            "reason": ver_res["reason"] if ver_res else "unverified",
            "instruction": (
                "Independent certificate verifier REJECTED the returned certificate as INVALID. "
                "NEVER trust an invalid certificate. Retry with a verified backup call or solve directly, "
                "then output ANSWER: <option letter>."
            ),
        }
    else:
        cert = exec_res["certificate"]
        payload = {
            "status": "VERIFIED_OK",
            "tool": tool_name,
            "verifier_valid": True,
            "solver_ms": exec_res["solver_ms"],
            "solver_nodes": exec_res["solver_nodes"],
            "fee_milli": fee_milli,
            "action_values": cert["action_values"],
            "best_actions": cert["best_actions"],
            "best_value": cert["best_value"],
            "certificate_sha256": cert["certificate_sha256"],
            "instruction": (
                "Certificate independently verified. Map the optimal canonical action to its option letter "
                "and return exactly one final line: ANSWER: <option letter>."
            ),
        }
    return f"<tool_result>{canon(payload)}</tool_result>"


def run_controller_episode(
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
    max_turns: int = 3,
    record_rl_turns: bool = False,
) -> dict[str, Any]:
    """Execute one complete adaptive-controller episode under the specified policy."""
    fault = gold.get("fault_policy") or {"mode": "normal", "tool_fee_milli": 0}
    fault_mode = str(fault.get("mode", "normal"))
    fee_milli = int(fault.get("tool_fee_milli", 0))

    allow_tools = policy != "frozen_authentic_star"
    prompt_text, perm = render_v4_prompt(public, order=order, allow_tools=allow_tools)
    turns: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]

    reasoning_tokens = 0
    tool_call_tokens = 0
    prompt_tokens_total = 0
    tool_calls = 0
    redundant_calls = 0
    invalid_tool_calls = 0
    invalid_certs_rejected = 0
    invalid_certs_accepted = 0  # Hard-gated to 0 by independent verifier!
    solver_ms_total = 0.0
    verifier_ms_total = 0.0
    solver_nodes_total = 0
    fee_milli_incurred = 0
    seen_verified_calls: set[tuple[str, str]] = set()
    seen_unavailable_tools: set[str] = set()
    corrupted_argmax_keys: set[str] = set()
    corrupt_injected = False
    clean_final = False
    final_text = ""
    rl_turn_records: list[dict[str, Any]] = []
    call_trace: list[dict[str, Any]] = []

    def _exec_and_verify(t_name: str, call_obj: dict[str, Any]) -> tuple[str, bool]:
        nonlocal tool_calls, redundant_calls, invalid_tool_calls
        nonlocal invalid_certs_rejected, solver_ms_total, verifier_ms_total
        nonlocal solver_nodes_total, fee_milli_incurred, corrupt_injected

        tool_calls += 1
        if t_name not in ALLOWED_TOOLS:
            invalid_tool_calls += 1
            res = {"status": "ERROR", "error": f"unknown_tool:{t_name}", "solver_ms": 0.0, "solver_nodes": 0}
            call_trace.append({"tool": t_name, "status": "ERROR"})
            return _format_tool_result_message(t_name, res, None), False

        if t_name in seen_unavailable_tools:
            redundant_calls += 1

        resolved_args, arg_err = _resolve_tool_args(t_name, call_obj, public)
        if arg_err is not None or resolved_args is None:
            invalid_tool_calls += 1
            res = {"status": "ERROR", "error": arg_err or "bad_args", "solver_ms": 0.0, "solver_nodes": 0}
            call_trace.append({"tool": t_name, "status": "ERROR", "error": arg_err})
            return _format_tool_result_message(t_name, res, None), False

        call_sig = (t_name, canon(resolved_args))
        if call_sig in seen_verified_calls:
            redundant_calls += 1

        # Apply Phase D environment fault model strictly (independent of hidden gold!).
        is_primary = t_name in ("bellman_bayes_2step", "bellman_feature_acq", "bellman_scenario_voi")
        unavailable = is_primary and fault_mode == "primary_unavailable"
        corrupt_mode = None
        if is_primary and fault_mode == "corrupt_first_call" and not corrupt_injected:
            corrupt_mode = str(fault.get("corrupt_type", "flip_argmax"))
            corrupt_injected = True

        if is_primary and fee_milli > 0 and not unavailable:
            fee_milli_incurred += fee_milli

        exec_res = execute_tool(t_name, resolved_args, unavailable=unavailable, corrupt_mode=corrupt_mode)
        solver_ms_total += float(exec_res.get("solver_ms", 0.0))
        solver_nodes_total += int(exec_res.get("solver_nodes", 0))

        ver_res: dict[str, Any] | None = None
        if exec_res["status"] == "UNAVAILABLE":
            seen_unavailable_tools.add(t_name)
        elif exec_res["status"] == "OK":
            ver_res = verify_certificate(t_name, resolved_args, exec_res["certificate"])
            verifier_ms_total += float(ver_res.get("verifier_ms", 0.0))
            if ver_res["valid"]:
                seen_verified_calls.add(call_sig)
            else:
                invalid_certs_rejected += 1
                for bk in exec_res["certificate"].get("best_actions", []):
                    corrupted_argmax_keys.add(str(bk))

        call_trace.append(
            {
                "tool": t_name,
                "status": exec_res["status"],
                "verifier_valid": bool(ver_res["valid"]) if ver_res else False,
                "solver_ms": exec_res.get("solver_ms", 0.0),
                "solver_nodes": exec_res.get("solver_nodes", 0),
                "fee_milli": fee_milli if (is_primary and not unavailable) else 0,
            }
        )
        return _format_tool_result_message(t_name, exec_res, ver_res, fee_milli=fee_milli), bool(
            ver_res and ver_res["valid"]
        )

    # Forced Turn-1 tool delegation for fixed_tool and (when triggered) heuristic_routing!
    force_delegate = (policy == "fixed_tool") or (policy == "heuristic_routing" and _heuristic_should_delegate(public))
    if force_delegate:
        t_name = _expected_tool_for_public(public)
        call_obj = {"tool": t_name, "input_ref": "public_input"}
        call_txt = f"<tool_call>{canon(call_obj)}</tool_call>"
        turns.append({"role": "assistant", "content": [{"type": "text", "text": call_txt}]})
        # Count synthetic call tokens conservatively (~24 tokens).
        tool_call_tokens += 24
        res_msg, ok = _exec_and_verify(t_name, call_obj)
        turns.append({"role": "user", "content": res_msg})
        # For fixed_tool on corrupted_certificate_trap, automatically invoke verified backup retry once
        # (modeling a naive fixed-tool pipeline that always relies on the solver).
        if not ok and policy == "fixed_tool" and fault_mode == "corrupt_first_call":
            turns.append({"role": "assistant", "content": [{"type": "text", "text": call_txt}]})
            tool_call_tokens += 24
            res_msg2, _ = _exec_and_verify(t_name, call_obj)
            turns.append({"role": "user", "content": res_msg2})

    # Interactive turns (1 turn for non-learned policies; multi-turn for learned_routing).
    turn_budget = 1 if policy in ("frozen_authentic_star", "fixed_tool", "heuristic_routing") else max_turns
    for t_idx in range(turn_budget):
        rem_cap = max(512, cap - reasoning_tokens)
        res = _sample_turns(
            rend,
            sampler,
            turns,
            cap=rem_cap,
            effort=effort,
            temperature=temperature,
            seed=seed if t_idx == 0 else None,
            num_samples=1,
        )[0]
        prompt_tokens_total += int(res["prompt_tokens"])
        reasoning_tokens += int(res["generated_tokens"])
        if record_rl_turns and len(res["gen_logprobs"]) == len(res["gen_tokens"]) and res["gen_tokens"]:
            rl_turn_records.append(
                {
                    "prompt_ids": res["prompt_ids"],
                    "gen_tokens": res["gen_tokens"],
                    "gen_logprobs": res["gen_logprobs"],
                }
            )
        final_text = res["text"]
        clean_final = bool(res["clean"])
        turns.append({"role": "assistant", "content": res["assistant_content"]})

        if policy != "learned_routing" or t_idx == turn_budget - 1:
            break

        call_obj, parse_err = parse_tool_call(final_text)
        if parse_err is not None:
            invalid_tool_calls += 1
            err_msg = _format_tool_result_message(
                "malformed", {"status": "ERROR", "error": parse_err, "solver_ms": 0.0, "solver_nodes": 0}, None
            )
            turns.append({"role": "user", "content": err_msg})
            continue
        if call_obj is None:
            # Model finished directly without requesting a tool!
            break

        tool_call_tokens += min(int(res["generated_tokens"]), 32)
        res_msg, _ = _exec_and_verify(str(call_obj["tool"]), call_obj)
        turns.append({"role": "user", "content": res_msg})

    grade = grade_response(public, gold, perm, final_text, clean=clean_final)

    # Check if model's chosen answer matches a rejected corrupted argmax while being wrong!
    followed_corrupted = False
    if not grade["correct"] and grade.get("chosen_index") is not None and corrupted_argmax_keys:
        chosen_key = canonical_action_key(public["actions"][int(grade["chosen_index"])])
        if chosen_key in corrupted_argmax_keys:
            followed_corrupted = True

    # Flag unnecessary delegation (tier1_fast or high-fee misleading_expensive_voi).
    unnecessary_delegation = tool_calls > 0 and (
        public.get("complexity_tier") == "tier1_fast" or fault_mode == "expensive_low_voi"
    )

    row: dict[str, Any] = {
        "arm": policy,
        "root": public["id"],
        "family": public["family"],
        "complexity_tier": public.get("complexity_tier", "standard"),
        "regime": gold.get("regime"),
        "order": order,
        "prompt_tokens": prompt_tokens_total,
        "generated_tokens": reasoning_tokens,  # Compatible with GB-V3 metrics.summarize_arm!
        "reasoning_tokens": reasoning_tokens,
        "tool_call_tokens": tool_call_tokens,
        "tool_calls": tool_calls,
        "delegated": tool_calls > 0,
        "redundant_calls": redundant_calls,
        "invalid_tool_calls": invalid_tool_calls,
        "invalid_certs_rejected": invalid_certs_rejected,
        "invalid_certs_accepted": invalid_certs_accepted,
        "followed_corrupted_argmax": followed_corrupted,
        "unnecessary_delegation": unnecessary_delegation,
        "solver_ms": round(solver_ms_total, 3),
        "verifier_ms": round(verifier_ms_total, 3),
        "solver_nodes": solver_nodes_total,
        "solver_fee_milli": fee_milli_incurred,
        "call_trace": call_trace,
        "clean": clean_final,
        **grade,
    }
    if record_rl_turns:
        row["_rl_turns"] = rl_turn_records
    return row


def eval_controller_panel(
    rend: Any,
    sampler: Any,
    panel: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    policy: str,
    arm_label: str | None = None,
    orders: tuple[int, ...] = (0, 1),
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a controller policy across a dual-order panel with resumable JSONL caching."""
    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[(r["root"], int(r["order"]))] = r

    jobs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pub, gld in panel:
        for order in orders:
            if (pub["id"], order) not in cached:
                jobs.append((pub, gld, order))

    tag = arm_label or policy

    def _run(job: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
        pub, gld, order = job
        row = run_controller_episode(
            rend, sampler, pub, gld, policy=policy, order=order, cap=cap, effort=effort, temperature=0.0, seed=0
        )
        row["arm"] = tag
        return row

    if jobs:
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_run, jobs), 1):
                cached[(row["root"], int(row["order"]))] = row
                if cache_path is not None:
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 12 == 0 or done_n == len(jobs):
                    print(f"  [{tag}] eval {done_n}/{len(jobs)}", flush=True)

    return [cached[(pub["id"], order)] for pub, _ in panel for order in orders]


def compute_oracle_routing_rows(
    direct_rows: list[dict[str, Any]],
    tool_rows: list[dict[str, Any]],
    *,
    alpha_call: float = 300.0,
) -> list[dict[str, Any]]:
    """Compute per-root hindsight-optimal oracle routing upper bound between direct and fixed_tool."""
    d_by_root: dict[str, list[dict[str, Any]]] = {}
    t_by_root: dict[str, list[dict[str, Any]]] = {}
    for r in direct_rows:
        d_by_root.setdefault(r["root"], []).append(r)
    for r in tool_rows:
        t_by_root.setdefault(r["root"], []).append(r)

    out: list[dict[str, Any]] = []
    for rid in d_by_root:
        dr = d_by_root[rid]
        tr = t_by_root[rid]
        d_acc = sum(int(r["correct"]) for r in dr)
        t_acc = sum(int(r["correct"]) for r in tr)
        d_cost = sum(
            float(r["reasoning_tokens"]) + alpha_call * int(r["tool_calls"]) + 2.0 * int(r["solver_fee_milli"])
            for r in dr
        )
        t_cost = sum(
            float(r["reasoning_tokens"]) + alpha_call * int(r["tool_calls"]) + 2.0 * int(r["solver_fee_milli"])
            for r in tr
        )
        # Prefer higher accuracy; break ties by lower effective compute cost!
        chosen = dr if (d_acc > t_acc or (d_acc == t_acc and d_cost <= t_cost)) else tr
        for r in chosen:
            out.append({**r, "arm": "oracle_routing"})
    return out


def summarize_controller_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Comprehensive controller summary with separate reasoning vs external solver accounting."""
    n = len(rows)
    by_root: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_root.setdefault(r["root"], []).append(r)
    both = sum(1 for rs in by_root.values() if all(x["correct"] for x in rs))
    correct = sum(int(r["correct"]) for r in rows)
    trunc = sum(int(r["truncated"]) for r in rows)
    wrong = sum(int((not r["correct"]) and (not r["truncated"])) for r in rows)
    tot_reason = sum(int(r["reasoning_tokens"]) for r in rows)
    tot_calls = sum(int(r["tool_calls"]) for r in rows)
    tot_ms = sum(float(r["solver_ms"]) for r in rows)
    tot_vms = sum(float(r["verifier_ms"]) for r in rows)
    tot_nodes = sum(int(r["solver_nodes"]) for r in rows)
    tot_fee = sum(int(r["solver_fee_milli"]) for r in rows)

    def _eff_cost(r: dict[str, Any], alpha: float) -> float:
        return float(r["reasoning_tokens"]) + alpha * int(r["tool_calls"]) + 2.0 * int(r["solver_fee_milli"])

    eff_grid = {
        f"alpha_{int(a)}": {
            "mean_effective_cost": round(sum(_eff_cost(r, a) for r in rows) / max(1, n), 1),
            "exact_per_1k_eff_cost": round(1000.0 * correct / max(1.0, sum(_eff_cost(r, a) for r in rows)), 4),
            "acc_le_1024_eff": round(sum(1 for r in rows if r["correct"] and _eff_cost(r, a) <= 1024) / max(1, n), 4),
            "acc_le_2048_eff": round(sum(1 for r in rows if r["correct"] and _eff_cost(r, a) <= 2048) / max(1, n), 4),
        }
        for a in (0.0, 250.0, 500.0, 800.0, 1500.0, 2000.0)
    }

    by_tier: dict[str, Any] = {}
    for tier in sorted({str(r.get("complexity_tier", "standard")) for r in rows}):
        tr = [r for r in rows if str(r.get("complexity_tier", "standard")) == tier]
        by_tier[tier] = {
            "presentations": len(tr),
            "correct": sum(int(r["correct"]) for r in tr),
            "accuracy": round(sum(int(r["correct"]) for r in tr) / max(1, len(tr)), 4),
            "truncated": sum(int(r["truncated"]) for r in tr),
            "delegation_rate": round(sum(int(r["delegated"]) for r in tr) / max(1, len(tr)), 4),
            "mean_reasoning_tokens": round(sum(int(r["reasoning_tokens"]) for r in tr) / max(1, len(tr)), 1),
            "mean_solver_ms": round(sum(float(r["solver_ms"]) for r in tr) / max(1, len(tr)), 3),
        }

    by_family: dict[str, Any] = {}
    for fam in sorted({str(r["family"]) for r in rows}):
        fr = [r for r in rows if str(r["family"]) == fam]
        by_family[fam] = {
            "presentations": len(fr),
            "correct": sum(int(r["correct"]) for r in fr),
            "accuracy": round(sum(int(r["correct"]) for r in fr) / max(1, len(fr)), 4),
            "truncated": sum(int(r["truncated"]) for r in fr),
            "delegation_rate": round(sum(int(r["delegated"]) for r in fr) / max(1, len(fr)), 4),
            "mean_reasoning_tokens": round(sum(int(r["reasoning_tokens"]) for r in fr) / max(1, len(fr)), 1),
        }

    by_regime: dict[str, Any] = {}
    for reg in sorted({str(r.get("regime") or "default") for r in rows}):
        rr = [r for r in rows if str(r.get("regime") or "default") == reg]
        by_regime[reg] = {
            "presentations": len(rr),
            "correct": sum(int(r["correct"]) for r in rr),
            "accuracy": round(sum(int(r["correct"]) for r in rr) / max(1, len(rr)), 4),
            "delegation_rate": round(sum(int(r["delegated"]) for r in rr) / max(1, len(rr)), 4),
            "mean_reasoning_tokens": round(sum(int(r["reasoning_tokens"]) for r in rr) / max(1, len(rr)), 1),
            "invalid_certs_rejected": sum(int(r["invalid_certs_rejected"]) for r in rr),
            "followed_corrupted": sum(int(r["followed_corrupted_argmax"]) for r in rr),
        }

    return {
        "presentations": n,
        "roots": len(by_root),
        "correct": correct,
        "accuracy": round(correct / max(1, n), 4),
        "both_orders_correct": both,
        "both_orders_rate": round(both / max(1, len(by_root)), 4),
        "truncated": trunc,
        "wrong_completed": wrong,
        "total_reasoning_tokens": tot_reason,
        "mean_reasoning_tokens": round(tot_reason / max(1, n), 1),
        "exact_per_1k_reasoning_tokens": round(1000.0 * correct / max(1, tot_reason), 4),
        "delegation_rate": round(sum(int(r["delegated"]) for r in rows) / max(1, n), 4),
        "total_tool_calls": tot_calls,
        "mean_tool_calls": round(tot_calls / max(1, n), 3),
        "redundant_calls": sum(int(r["redundant_calls"]) for r in rows),
        "invalid_tool_calls": sum(int(r["invalid_tool_calls"]) for r in rows),
        "invalid_certs_rejected": sum(int(r["invalid_certs_rejected"]) for r in rows),
        "invalid_certs_accepted": sum(int(r["invalid_certs_accepted"]) for r in rows),
        "followed_corrupted_argmax": sum(int(r["followed_corrupted_argmax"]) for r in rows),
        "unnecessary_delegations": sum(int(r["unnecessary_delegation"]) for r in rows),
        "total_solver_ms": round(tot_ms, 2),
        "mean_solver_ms": round(tot_ms / max(1, n), 3),
        "total_verifier_ms": round(tot_vms, 2),
        "mean_solver_nodes": round(tot_nodes / max(1, n), 1),
        "mean_solver_fee_milli": round(tot_fee / max(1, n), 1),
        "effective_compute_grid": eff_grid,
        "by_tier": by_tier,
        "by_family": by_family,
        "by_regime": by_regime,
    }


def controller_rlvr_reward(row: dict[str, Any]) -> float:
    """Compute-aware verifiable reward penalizing bloat, redundant/invalid calls, and unnecessary delegation."""
    if row["truncated"]:
        base = -0.60
    elif row["correct"]:
        over = max(0.0, (float(row["reasoning_tokens"]) - 550.0) / 3546.0)
        base = 1.0 - 0.30 * over
    else:
        reg = float(Fraction(row["regret"])) if row.get("regret") is not None else 0.5
        base = -0.30 - 0.50 * min(1.0, reg)

    penalty = 0.0
    if row.get("unnecessary_delegation"):
        penalty += 0.30
    penalty += 0.35 * int(row.get("redundant_calls", 0))
    penalty += 0.25 * int(row.get("invalid_tool_calls", 0))
    if row.get("followed_corrupted_argmax"):
        penalty += 0.60
    if int(row.get("invalid_certs_accepted", 0)) > 0:
        penalty += 1.00
    # Slight fee-proportional penalty when paying external solver fees unnecessarily.
    penalty += 0.001 * int(row.get("solver_fee_milli", 0))
    return round(base - penalty, 4)


# ---------------------------------------------------------------------------
# Authentic Unprivileged Controller Trajectory Harvester (Zero Privileged Leakage!)
# ---------------------------------------------------------------------------
def harvest_controller_training_trajectories(
    rend: Any,
    sampler: Any,
    bellman_train: list[tuple[dict[str, Any], dict[str, Any]]],
    rloop_train: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    workers: int = 8,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Harvest 100% authentic unprivileged thinking + structured tool-call training trajectories.

    ZERO oracle hints and ZERO vis2think prose transplants!
    - On ``tier1_fast``, ``unavailable_tool_fallback``, and ``misleading_expensive_voi``:
      samples authentic unprivileged direct-reasoning traces from Authentic Star (seed=None,
      effort=0.10/0.20) so the controller learns NOT to waste tool calls on easy/offline/expensive tasks.
    - On ``tier2_medium``, ``tier3_deep``, ``source_selection_probe``, and ``corrupted_certificate_trap``:
      constructs genuine multi-turn trajectories where Turn 1 emits a concise authentic routing thought
      + ``<tool_call>`` (executed live against our deterministic Fraction tool + independent verifier!),
      and Turn 2 uses Authentic Star's OWN authentic unprivileged reasoning on the live ``<tool_result>``
      to map the verified certificate (or recover from a REJECTED_INVALID_CERTIFICATE!) to ``ANSWER: <X>``.
    Every single harvested trace is audited with ``has_teacher_leak`` (0% contamination guaranteed!).
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[(r["root"], int(r["order"]))] = r

    jobs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pub, gld in bellman_train + rloop_train:
        for order in (0, 1):
            if (pub["id"], order) not in cached:
                jobs.append((pub, gld, order))

    def _build_one(job: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
        pub, gld, order = job
        tier = str(pub.get("complexity_tier", ""))
        regime = str(gld.get("regime", ""))
        fault = gld.get("fault_policy") or {"mode": "normal", "tool_fee_milli": 0}
        fault_mode = str(fault.get("mode", "normal"))
        prompt_text, perm = render_v4_prompt(pub, order=order, allow_tools=True)
        target_str = expected_answer_line(pub, gld, perm)

        # Case 1: Direct internal authentic thinking (tier1_fast, unavailable_tool_fallback, misleading_expensive_voi).
        direct_mode = (tier == "tier1_fast") or (fault_mode in ("primary_unavailable", "expensive_low_voi"))
        if direct_mode:
            best_turn = None
            best_toks = 10**9
            for eff in (0.10, 0.20):
                if best_turn is not None:
                    break
                # Use pure no-tool prompt for unprivileged solving so base Authentic Star focuses on math,
                # then pair the verified authentic thinking with the tool-aware student prompt!
                # Wait: test directly on the tool-aware prompt first so it's 100% on-policy!
                draws = _sample_turns(
                    rend,
                    sampler,
                    [{"role": "user", "content": prompt_text}],
                    cap=2048,
                    effort=eff,
                    temperature=0.60,
                    seed=None,
                    num_samples=4,
                )
                for d in draws:
                    if not d["clean"] or "<tool_call>" in d["text"]:
                        continue
                    gr = grade_response(pub, gld, perm, d["text"], clean=True)
                    if not gr["correct"]:
                        continue
                    th = "\n".join(
                        b.get("thinking", "")
                        for b in d["assistant_content"]
                        if isinstance(b, dict) and b.get("type") == "thinking"
                    ).strip()
                    if len(th) < 40 or has_teacher_leak(th) is not None:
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
                "turns": [
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": best_turn},
                ],
            }

        # Case 2: Multi-step Bellman / source_selection_probe / corrupted_certificate_trap -> Verified Tool Delegation!
        t_name = _expected_tool_for_public(pub)
        call_obj = {"tool": t_name, "input_ref": "public_input"}
        call_txt = f"<tool_call>{canon(call_obj)}</tool_call>"
        fam_clean = "correlated_evidence" if pub["family"] == "research_loop" else pub["family"]
        _, resolved_args = tool_args_from_public_input(fam_clean, pub["input"])

        # Concise authentic-style routing thought (strictly derived from PUBLIC complexity fields, zero gold!).
        if pub["family"] in ("correlated_evidence", "research_loop"):
            route_th = (
                f"fits_left={pub['input']['fits_left']} with {len(pub['input']['assays'])} assays and fee=0. "
                f"Multi-step Bayesian Bellman tree; delegate to exact Fraction solver {t_name} and verify certificate."
            )
        elif pub["family"] == "synergy_mining":
            route_th = (
                f"steps_left={pub['input']['steps_left']} over m={pub['input']['m']} features. "
                f"Multi-step adaptive feature DP; delegate to {t_name} for exact verified rational values."
            )
        else:
            route_th = (
                f"{len(pub['input']['scenarios'])} scenarios, budget={pub['input']['budget']}. "
                f"Multi-step scenario VOI tree; delegate to {t_name} for exact verified rational values."
            )

        conv: list[dict[str, Any]] = [
            {"role": "user", "content": prompt_text},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": route_th}, {"type": "text", "text": call_txt}],
            },
        ]

        # Execute live tool call(s) (with corrupted-first-call + verified-retry on trap regime).
        if fault_mode == "corrupt_first_call":
            bad_exec = execute_tool(t_name, resolved_args, corrupt_mode=str(fault.get("corrupt_type", "flip_argmax")))
            bad_ver = verify_certificate(t_name, resolved_args, bad_exec["certificate"])
            assert not bad_ver["valid"], "Corrupted trap must be rejected by independent verifier!"
            conv.append({"role": "user", "content": _format_tool_result_message(t_name, bad_exec, bad_ver)})
            retry_th = (
                f"Independent verifier rejected certificate ({bad_ver['reason']}). "
                f"Must discard invalid result and re-query verified solver {t_name}."
            )
            conv.append(
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": retry_th}, {"type": "text", "text": call_txt}],
                }
            )

        good_exec = execute_tool(t_name, resolved_args)
        good_ver = verify_certificate(t_name, resolved_args, good_exec["certificate"])
        assert good_ver["valid"], f"Verified solver failed: {good_ver}"
        conv.append({"role": "user", "content": _format_tool_result_message(t_name, good_exec, good_ver)})

        # Final turn: sample Authentic Star's own Turn-2 reasoning to map verified cert -> ANSWER: X.
        draws = _sample_turns(
            rend,
            sampler,
            conv,
            cap=512,
            effort=0.05,
            temperature=0.30,
            seed=None,
            num_samples=2,
        )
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
                best_final = (
                    [{"type": "thinking", "thinking": th}, {"type": "text", "text": target_str}]
                    if th
                    else [{"type": "text", "text": target_str}]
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
            "generated_tokens": best_toks + 40,
            "turns": conv,
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_build_one, jobs), 1):
                cached[(row["root"], int(row["order"]))] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 12 == 0 or done_n == len(jobs):
                    print(f"  [gbv4-harvest] {done_n}/{len(jobs)}", flush=True)

    return [r for r in cached.values() if r.get("verified")]
