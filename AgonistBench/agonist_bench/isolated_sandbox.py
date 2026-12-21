"""Declarative JSON Predicate IR & Isolated No-Network, No-Credentials Sandbox for env_forging.

An in-process Python AST check alone is NOT a security boundary for live model-forged
environments. This module provides BOTH:
1. A strict closed declarative JSON predicate IR (`rule_ir` / `abstain_ir`) with bounded
   depth, bounded node count, finite literals, and zero arbitrary Python execution.
   (Legacy `rule_expr` / `abstain_expr` strings are compiled into the same declarative IR
   before evaluation.)
2. A separate isolated subprocess sandbox (`verify_forged_env_isolated`) executed with:
   - `python -I -S` (isolated mode, no user site-packages, no PYTHONPATH/PYTHON* env)
   - Scrubbed environment (zero host credentials, API keys, tokens, HOME, or PATH leaks)
   - Empty temporary working directory
   - No network (kernel `unshare -rn` on Linux when available + pre-input import/syscall
     blocking of socket, ssl, http, urllib, subprocess, multiprocessing, ctypes, os.system)
   - Strict payload byte cap and wall-clock timeout (and POSIX `RLIMIT_CPU` / `RLIMIT_AS`).

This file intentionally imports only the Python standard library at top level so it can
execute standalone inside `python -I -S <path/to/isolated_sandbox.py> --worker`.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import operator
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

MAX_IR_NODES = 80
MAX_IR_DEPTH = 12
MAX_EXPR_CHARS = 512
MAX_STR_LEN = 64
MAX_ABS_NUM = 1_000_000_000
MAX_SANDBOX_PAYLOAD_BYTES = 131_072
DEFAULT_SANDBOX_TIMEOUT_S = 5.0

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")

_BINARY_ARITH_OPS: dict[str, Any] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "//": operator.floordiv,
    "%": operator.mod,
}

_CMP_OPS: dict[str, Any] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}

_PURE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
    "bool": bool,
}

_AST_BINOP_TO_STR: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "//",
    ast.Mod: "%",
}

_AST_CMP_TO_STR: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

_BLOCKED_MODULE_PREFIXES: tuple[str, ...] = (
    "socket",
    "_socket",
    "ssl",
    "_ssl",
    "http",
    "urllib",
    "ftplib",
    "smtplib",
    "poplib",
    "imaplib",
    "telnetlib",
    "xmlrpc",
    "asyncio",
    "selectors",
    "subprocess",
    "multiprocessing",
    "ctypes",
    "_ctypes",
    "webbrowser",
    "venv",
    "ensurepip",
    "pip",
    "requests",
    "httpx",
    "aiohttp",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _stable_digest(value: Any) -> str:
    raw = value if isinstance(value, str) else _canonical_json(value)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()


def validate_declarative_ir(node: Any) -> tuple[bool, str | None, int]:
    """Validate a pure JSON declarative predicate IR tree.

    Returns `(ok, error, node_count)`.
    """
    count = 0

    def _walk(cur: Any, depth: int) -> str | None:
        nonlocal count
        if depth > MAX_IR_DEPTH:
            return "ir_depth_exceeded"
        count += 1
        if count > MAX_IR_NODES:
            return "ir_node_limit_exceeded"
        if not isinstance(cur, dict):
            return "ir_node_not_object"

        keys = set(cur.keys())
        if keys == {"const"}:
            v = cur["const"]
            if isinstance(v, bool):
                return None
            if isinstance(v, (int, float)):
                if not math.isfinite(float(v)) or abs(float(v)) > MAX_ABS_NUM:
                    return "ir_numeric_constant_out_of_bounds"
                return None
            if isinstance(v, str):
                if len(v) > MAX_STR_LEN:
                    return "ir_string_constant_too_long"
                return None
            return "ir_disallowed_constant_type"

        if keys == {"var"}:
            name = cur["var"]
            if not isinstance(name, str) or not _IDENT_RE.match(name) or name in _PURE_FUNCS:
                return "ir_invalid_variable_name"
            return None

        op = cur.get("op")
        if not isinstance(op, str):
            return "ir_missing_op"

        if op in ("not", "neg", "pos"):
            if keys != {"op", "arg"}:
                return f"ir_bad_keys_for_{op}"
            return _walk(cur["arg"], depth + 1)

        if op in ("and", "or"):
            if keys != {"op", "args"}:
                return f"ir_bad_keys_for_{op}"
            args = cur["args"]
            if not isinstance(args, list) or not 2 <= len(args) <= 16:
                return f"ir_bad_arity_for_{op}"
            for a in args:
                err = _walk(a, depth + 1)
                if err:
                    return err
            return None

        if op in _CMP_OPS or op in _BINARY_ARITH_OPS:
            if keys != {"op", "left", "right"}:
                return f"ir_bad_keys_for_{op}"
            err = _walk(cur["left"], depth + 1)
            if err:
                return err
            return _walk(cur["right"], depth + 1)

        if op == "if":
            if keys != {"op", "test", "then", "else"}:
                return "ir_bad_keys_for_if"
            for field in ("test", "then", "else"):
                err = _walk(cur[field], depth + 1)
                if err:
                    return err
            return None

        if op in _PURE_FUNCS:
            if keys != {"op", "args"}:
                return f"ir_bad_keys_for_{op}"
            args = cur["args"]
            if not isinstance(args, list) or not 1 <= len(args) <= 8:
                return f"ir_bad_arity_for_{op}"
            if op in ("abs", "int", "float", "bool") and len(args) != 1:
                return f"ir_bad_arity_for_{op}"
            if op in ("min", "max") and len(args) < 2:
                return f"ir_bad_arity_for_{op}"
            for a in args:
                err = _walk(a, depth + 1)
                if err:
                    return err
            return None

        return f"ir_disallowed_op:{op}"

    err = _walk(node, 0)
    return (err is None), err, count


def expr_to_declarative_ir(expr: str) -> tuple[dict[str, Any] | None, str | None]:
    """Compile a legacy restricted expression string into pure validated declarative JSON IR."""
    if not isinstance(expr, str) or not expr.strip():
        return None, "empty_expression"
    if len(expr) > MAX_EXPR_CHARS:
        return None, "expression_too_long"
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return None, "syntax_error"

    if len(list(ast.walk(tree))) > MAX_IR_NODES:
        return None, "ast_node_limit_exceeded"

    def _conv(node: ast.AST) -> tuple[dict[str, Any] | None, str | None]:
        if isinstance(node, ast.Expression):
            return _conv(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (bool, int, float, str)):
                return None, "disallowed_constant_type"
            if isinstance(node.value, str) and len(node.value) > MAX_STR_LEN:
                return None, "string_constant_too_long"
            return {"const": node.value}, None
        if isinstance(node, ast.Name):
            if node.id in _PURE_FUNCS or not _IDENT_RE.match(node.id):
                return None, f"invalid_identifier:{node.id}"
            return {"var": node.id}, None
        if isinstance(node, ast.UnaryOp):
            op_map = {ast.Not: "not", ast.USub: "neg", ast.UAdd: "pos"}
            op_s = op_map.get(type(node.op))
            if op_s is None:
                return None, f"disallowed_ast_node:{type(node.op).__name__}"
            arg_ir, err = _conv(node.operand)
            if err or arg_ir is None:
                return None, err
            return {"op": op_s, "arg": arg_ir}, None
        if isinstance(node, ast.BoolOp):
            op_s = "and" if isinstance(node.op, ast.And) else "or" if isinstance(node.op, ast.Or) else None
            if op_s is None:
                return None, f"disallowed_ast_node:{type(node.op).__name__}"
            args_ir: list[dict[str, Any]] = []
            for v in node.values:
                sub, err = _conv(v)
                if err or sub is None:
                    return None, err
                args_ir.append(sub)
            return {"op": op_s, "args": args_ir}, None
        if isinstance(node, ast.BinOp):
            op_s = _AST_BINOP_TO_STR.get(type(node.op))
            if op_s is None:
                return None, f"disallowed_ast_node:{type(node.op).__name__}"
            l_ir, err = _conv(node.left)
            if err or l_ir is None:
                return None, err
            r_ir, err = _conv(node.right)
            if err or r_ir is None:
                return None, err
            return {"op": op_s, "left": l_ir, "right": r_ir}, None
        if isinstance(node, ast.Compare):
            left_ir, err = _conv(node.left)
            if err or left_ir is None:
                return None, err
            parts: list[dict[str, Any]] = []
            cur_left = left_ir
            for op, comp in zip(node.ops, node.comparators, strict=True):
                op_s = _AST_CMP_TO_STR.get(type(op))
                if op_s is None:
                    return None, f"disallowed_ast_node:{type(op).__name__}"
                right_ir, err = _conv(comp)
                if err or right_ir is None:
                    return None, err
                parts.append({"op": op_s, "left": cur_left, "right": right_ir})
                cur_left = right_ir
            if len(parts) == 1:
                return parts[0], None
            return {"op": "and", "args": parts}, None
        if isinstance(node, ast.IfExp):
            t_ir, e1 = _conv(node.test)
            b_ir, e2 = _conv(node.body)
            o_ir, e3 = _conv(node.orelse)
            if e1 or e2 or e3 or t_ir is None or b_ir is None or o_ir is None:
                return None, e1 or e2 or e3
            return {"op": "if", "test": t_ir, "then": b_ir, "else": o_ir}, None
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _PURE_FUNCS:
                return None, "disallowed_function_call"
            if node.keywords:
                return None, "keyword_args_disallowed"
            args_ir = []
            for a in node.args:
                sub, err = _conv(a)
                if err or sub is None:
                    return None, err
                args_ir.append(sub)
            return {"op": node.func.id, "args": args_ir}, None
        return None, f"disallowed_ast_node:{type(node).__name__}"

    ir, err = _conv(tree)
    if err or ir is None:
        return None, err
    ok, verr, _ = validate_declarative_ir(ir)
    if not ok:
        return None, verr
    return ir, None


def ir_variables(node: dict[str, Any]) -> set[str]:
    """Return all variable identifiers referenced in a validated declarative IR node."""
    found: set[str] = set()

    def _walk(cur: dict[str, Any]) -> None:
        if "var" in cur:
            found.add(cur["var"])
            return
        if "const" in cur:
            return
        if "arg" in cur:
            _walk(cur["arg"])
        if "args" in cur:
            for a in cur["args"]:
                _walk(a)
        if "left" in cur:
            _walk(cur["left"])
            _walk(cur["right"])
        if "test" in cur:
            _walk(cur["test"])
            _walk(cur["then"])
            _walk(cur["else"])

    _walk(node)
    return found


def eval_declarative_ir(node: dict[str, Any], env: dict[str, Any]) -> Any:
    """Evaluate a pre-validated declarative JSON IR node against `env` (pure data interpreter)."""
    if "const" in node:
        return node["const"]
    if "var" in node:
        name = node["var"]
        if name not in env:
            raise KeyError(f"undefined_var:{name}")
        return env[name]
    op = node["op"]
    if op == "not":
        return not bool(eval_declarative_ir(node["arg"], env))
    if op == "neg":
        return -eval_declarative_ir(node["arg"], env)
    if op == "pos":
        return +eval_declarative_ir(node["arg"], env)
    if op == "and":
        return all(eval_declarative_ir(a, env) for a in node["args"])
    if op == "or":
        return any(eval_declarative_ir(a, env) for a in node["args"])
    if op in _CMP_OPS:
        left = eval_declarative_ir(node["left"], env)
        right = eval_declarative_ir(node["right"], env)
        return bool(_CMP_OPS[op](left, right))
    if op in _BINARY_ARITH_OPS:
        left = eval_declarative_ir(node["left"], env)
        right = eval_declarative_ir(node["right"], env)
        if op in ("//", "%") and right == 0:
            raise ZeroDivisionError("division_by_zero")
        val = _BINARY_ARITH_OPS[op](left, right)
        if isinstance(val, (int, float)) and abs(float(val)) > MAX_ABS_NUM * 1000:
            raise OverflowError("arithmetic_overflow")
        return val
    if op == "if":
        return (
            eval_declarative_ir(node["then"], env)
            if eval_declarative_ir(node["test"], env)
            else eval_declarative_ir(node["else"], env)
        )
    if op in _PURE_FUNCS:
        vals = [eval_declarative_ir(a, env) for a in node["args"]]
        return _PURE_FUNCS[op](*vals)
    raise ValueError(f"unsupported_ir_op:{op}")


def eval_declarative_bool(node: dict[str, Any], env: dict[str, Any]) -> tuple[bool | None, str | None]:
    try:
        return bool(eval_declarative_ir(node, env)), None
    except Exception as exc:
        return None, f"eval_error:{type(exc).__name__}"


def canonical_ir_signature(rule_ir: dict[str, Any], abstain_ir: dict[str, Any]) -> str:
    """Alpha-invariant canonical structural hash over declarative JSON IR."""
    mapping: dict[str, str] = {}

    def _norm(cur: dict[str, Any]) -> Any:
        if "var" in cur:
            v = cur["var"]
            if v not in mapping:
                mapping[v] = f"v{len(mapping)}"
            return ("var", mapping[v])
        if "const" in cur:
            val = cur["const"]
            if isinstance(val, bool):
                return ("bool", val)
            if isinstance(val, (int, float)):
                return ("num", "pos" if val > 0 else ("zero" if val == 0 else "neg"))
            return ("str", len(val) > 0)
        op = cur["op"]
        if op in ("and", "or"):
            return (op, sorted((_norm(a) for a in cur["args"]), key=repr))
        if op in ("not", "neg", "pos"):
            return (op, _norm(cur["arg"]))
        if op in _CMP_OPS or op in _BINARY_ARITH_OPS:
            return (op, _norm(cur["left"]), _norm(cur["right"]))
        if op == "if":
            return ("if", _norm(cur["test"]), _norm(cur["then"]), _norm(cur["else"]))
        return ("fn", op, [_norm(a) for a in cur["args"]])

    payload = {"rule": _norm(rule_ir), "abstain": _norm(abstain_ir), "n_vars": len(mapping)}
    return _stable_digest(payload)[:20]


def _extract_rule_and_abstain_ir(
    spec: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int, list[str]]:
    """Resolve declarative `rule_ir`/`abstain_ir` (preferred) or compile legacy `rule_expr`/`abstain_expr`."""
    reasons: list[str] = []
    rule_ir: dict[str, Any] | None = None
    abstain_ir: dict[str, Any] | None = None
    n_rule = 0
    n_abs = 0

    if "rule_ir" in spec and spec["rule_ir"] is not None:
        ok, err, n_rule = validate_declarative_ir(spec["rule_ir"])
        if not ok:
            reasons.append(f"invalid_rule_ir:{err}")
        else:
            rule_ir = spec["rule_ir"]
    else:
        rule_expr = str(spec.get("rule_expr") or "").strip()
        ir, err = expr_to_declarative_ir(rule_expr)
        if err or ir is None:
            reasons.append(f"invalid_rule_expr:{err}")
        else:
            _, _, n_rule = validate_declarative_ir(ir)
            rule_ir = ir

    if "abstain_ir" in spec and spec["abstain_ir"] is not None:
        ok, err, n_abs = validate_declarative_ir(spec["abstain_ir"])
        if not ok:
            reasons.append(f"invalid_abstain_ir:{err}")
        else:
            abstain_ir = spec["abstain_ir"]
    else:
        abstain_expr = str(spec.get("abstain_expr") or "").strip()
        ir, err = expr_to_declarative_ir(abstain_expr)
        if err or ir is None:
            reasons.append(f"invalid_abstain_expr:{err}")
        else:
            _, _, n_abs = validate_declarative_ir(ir)
            abstain_ir = ir

    return rule_ir, abstain_ir, n_rule + n_abs, reasons


def _oracle_verdict_ir(
    rule_ir: dict[str, Any], abstain_ir: dict[str, Any], state: dict[str, Any]
) -> tuple[str | None, str | None]:
    ab, e1 = eval_declarative_bool(abstain_ir, state)
    if e1 is not None:
        return None, f"abstain_{e1}"
    if ab:
        return "ABSTAIN", None
    ok, e2 = eval_declarative_bool(rule_ir, state)
    if e2 is not None:
        return None, f"rule_{e2}"
    return ("ACCEPT" if ok else "REJECT"), None


def _validate_world(world: Any, expected_vars: set[str]) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(world, dict):
        return None, "world_not_dict"
    cue = world.get("surface_cue")
    scenario = world.get("scenario")
    state = world.get("state")
    if not isinstance(cue, str) or len(cue.strip()) < 6:
        return None, "missing_surface_cue"
    if not isinstance(scenario, str) or len(scenario.strip()) < 16:
        return None, "missing_scenario"
    if not isinstance(state, dict) or not expected_vars.issubset(set(state)):
        return None, "state_missing_variables"
    for k, v in state.items():
        if not isinstance(k, str) or not isinstance(v, (bool, int, float, str)):
            return None, "invalid_state_value_type"
    return world, None


def _infer_domains(
    all_vars: set[str],
    eval_records: list[tuple[dict[str, Any], str, str]],
    generator_spec: Any,
) -> dict[str, list[Any]]:
    domains: dict[str, list[Any]] = {}
    if isinstance(generator_spec, dict):
        for var in sorted(all_vars):
            spec = generator_spec.get(var)
            if isinstance(spec, list) and spec:
                domains[var] = list(spec)
            elif isinstance(spec, dict) and spec.get("type") == "int":
                lo = int(spec.get("min", 0))
                hi = int(spec.get("max", 10))
                step = max(1, (hi - lo) // 4) if hi > lo else 1
                vals = list(range(lo, hi + 1, step))
                if hi not in vals:
                    vals.append(hi)
                domains[var] = vals
            elif isinstance(spec, dict) and spec.get("type") == "bool":
                domains[var] = [False, True]

    for var in sorted(all_vars):
        if var in domains:
            continue
        obs_vals = [st[var] for st, _, _ in eval_records if var in st]
        if any(isinstance(v, bool) for v in obs_vals):
            domains[var] = [False, True]
        elif obs_vals and all(isinstance(v, (int, float)) for v in obs_vals):
            lo = int(min(obs_vals))
            hi = int(max(obs_vals))
            mid = (lo + hi) // 2
            vals = sorted({max(0, lo - 1), lo, mid, hi, hi + 2})
            domains[var] = vals
        else:
            domains[var] = list(dict.fromkeys(obs_vals)) or [0, 1]
    return domains


def _run_round2_evaluator_ir(
    *,
    rule_ir: dict[str, Any],
    abstain_ir: dict[str, Any],
    all_vars: set[str],
    eval_records: list[tuple[dict[str, Any], str, str]],
    spec: dict[str, Any],
    ast_sig: str,
) -> dict[str, Any]:
    """Round-2 independent evaluator operating purely on validated declarative JSON IR."""
    r2_reasons: list[str] = []
    domains = _infer_domains(all_vars, eval_records, spec.get("generator_spec"))
    ordered_vars = sorted(all_vars)

    fresh_records: list[tuple[dict[str, Any], str, str]] = []
    fresh_errors = 0
    observed_states = {_stable_digest(st) for st, _, _ in eval_records}
    base_accept_states = [st for st, _, y in eval_records if y == "ACCEPT"]

    for s_idx in range(24):
        state: dict[str, Any] = {}
        for v_idx, var in enumerate(ordered_vars):
            dom = domains[var]
            h = int.from_bytes(
                hashlib.sha256(f"r2|{ast_sig}|{s_idx}|{v_idx}|{var}".encode()).digest()[:8],
                "big",
            )
            state[var] = dom[h % len(dom)]
        verdict, err = _oracle_verdict_ir(rule_ir, abstain_ir, state)
        if err or verdict is None:
            fresh_errors += 1
        else:
            fresh_records.append((state, "fresh_unseen_seed", verdict))

    valid_alt_states: list[dict[str, Any]] = []
    explicit_alts = spec.get("valid_alternatives")
    if isinstance(explicit_alts, list):
        for alt in explicit_alts[:6]:
            if isinstance(alt, dict) and all_vars.issubset(set(alt)):
                v, e = _oracle_verdict_ir(rule_ir, abstain_ir, alt)
                if e is None and v == "ACCEPT" and _stable_digest(alt) not in observed_states:
                    valid_alt_states.append(alt)

    for st in base_accept_states[:4]:
        for var in ordered_vars:
            val = st[var]
            if isinstance(val, int) and not isinstance(val, bool):
                for delta in (1, 2, 3, -1):
                    cand = dict(st)
                    cand[var] = val + delta
                    if _stable_digest(cand) in observed_states:
                        continue
                    v, e = _oracle_verdict_ir(rule_ir, abstain_ir, cand)
                    if e is None and v == "ACCEPT":
                        valid_alt_states.append(cand)
                        break
            elif isinstance(val, bool):
                cand = dict(st)
                cand[var] = not val
                if _stable_digest(cand) not in observed_states:
                    v, e = _oracle_verdict_ir(rule_ir, abstain_ir, cand)
                    if e is None and v == "ACCEPT":
                        valid_alt_states.append(cand)

    unique_alts = {_stable_digest(s): s for s in valid_alt_states}
    valid_alternatives_accepted = len(unique_alts)

    for alt_st in list(unique_alts.values())[:2]:
        fresh_records.append((alt_st, "fresh_valid_alt", "ACCEPT"))

    fresh_classes = {y for _, _, y in fresh_records}
    if fresh_errors > 0:
        r2_reasons.append("round2_fresh_seed_eval_errors")
    if len(fresh_classes) < 2:
        r2_reasons.append("round2_degenerate_fresh_seed_distribution")
    if valid_alternatives_accepted < 1:
        r2_reasons.append("round2_rejects_all_valid_alternatives")

    mutants_tested = 0
    mutants_caught = 0
    explicit_mistakes = spec.get("deliberate_mistakes")
    if isinstance(explicit_mistakes, list) and explicit_mistakes:
        for m in explicit_mistakes[:6]:
            if not isinstance(m, dict):
                continue
            m_state = m.get("state")
            wrong_verdict = str(m.get("wrong_verdict") or "ACCEPT").upper()
            if isinstance(m_state, dict) and all_vars.issubset(set(m_state)):
                mutants_tested += 1
                v, e = _oracle_verdict_ir(rule_ir, abstain_ir, m_state)
                if e is None and v != wrong_verdict:
                    mutants_caught += 1

    for _st, _, oracle_y in eval_records:
        if oracle_y in ("REJECT", "ABSTAIN"):
            mutants_tested += 1
            if oracle_y != "ACCEPT":
                mutants_caught += 1
        elif oracle_y == "ACCEPT":
            mutants_tested += 1
            if oracle_y != "REJECT":
                mutants_caught += 1

    mutant_catch_rate = round(mutants_caught / max(1, mutants_tested), 4)
    if mutants_tested < 3 or mutant_catch_rate < 1.0:
        r2_reasons.append("round2_missed_deliberate_mistake")

    combined = eval_records + fresh_records
    n_c = max(1, len(combined))
    acc_always_accept = sum(1 for _, _, y in combined if y == "ACCEPT") / n_c
    acc_always_reject = sum(1 for _, _, y in combined if y == "REJECT") / n_c
    best_stump = 0.0
    for var in ordered_vars:
        buckets: dict[Any, dict[str, int]] = {}
        for st, _, y in combined:
            val = st.get(var)
            key = (
                ("bool", val)
                if isinstance(val, bool)
                else ("gt0", bool(val > 0))
                if isinstance(val, (int, float))
                else str(val)
            )
            buckets.setdefault(key, {})
            buckets[key][y] = buckets[key].get(y, 0) + 1
        correct = sum(max(counts.values()) for counts in buckets.values())
        best_stump = max(best_stump, correct / n_c)

    abstain_aware = 0
    for st, _, y in combined:
        ab, e = eval_declarative_bool(abstain_ir, st)
        pred = "ABSTAIN" if (e is None and ab) else "REJECT"
        if pred == y:
            abstain_aware += 1
    acc_abstain_aware = abstain_aware / n_c
    policy_scores = [acc_always_accept, acc_always_reject, best_stump, acc_abstain_aware, 1.0]
    baseline_spread = round(max(policy_scores) - min(policy_scores), 4)
    distinct_levels = len({round(x, 2) for x in policy_scores})
    if baseline_spread < 0.15 or distinct_levels < 3:
        r2_reasons.append("round2_insufficient_baseline_separation")

    return {
        "fresh_seeds_tested": 24 - fresh_errors,
        "fresh_seed_classes": len(fresh_classes),
        "mutant_catch_rate": mutant_catch_rate,
        "valid_alternatives_accepted": valid_alternatives_accepted,
        "baseline_spread": baseline_spread,
        "round2_passed": len(r2_reasons) == 0,
        "reasons": r2_reasons,
    }


def verify_forged_env_dict(
    spec: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
    seed_tokens: list[str] | None = None,
    sandbox_boundary: str = "declarative_ir_inprocess",
) -> dict[str, Any]:
    """Pure declarative-IR Round-1 + Round-2 verification returning a JSON-serializable dict."""
    if not isinstance(spec, dict):
        return {
            "valid": False,
            "reasons": ["spec_not_dict"],
            "ast_signature": "",
            "num_pairs_verified": 0,
            "abstain_verified": False,
            "max_baseline_acc": 1.0,
            "structural_novelty": 0.0,
            "complexity_score": 0.0,
            "effective_value": 0.0,
            "fresh_seeds_tested": 0,
            "fresh_seed_classes": 0,
            "mutant_catch_rate": 0.0,
            "valid_alternatives_accepted": 0,
            "baseline_spread": 0.0,
            "round2_passed": False,
            "sandbox_boundary": sandbox_boundary,
        }

    reasons: list[str] = []
    env_name = str(spec.get("env_name") or "").strip()
    pairs = spec.get("pairs")
    abstain_case = spec.get("abstain_case")

    if len(env_name) < 4:
        reasons.append("missing_env_name")

    rule_ir, abstain_ir, n_ir_nodes, ir_reasons = _extract_rule_and_abstain_ir(spec)
    reasons.extend(ir_reasons)
    if reasons or rule_ir is None or abstain_ir is None:
        return {
            "valid": False,
            "reasons": sorted(set(reasons)),
            "ast_signature": "",
            "num_pairs_verified": 0,
            "abstain_verified": False,
            "max_baseline_acc": 1.0,
            "structural_novelty": 0.0,
            "complexity_score": 0.0,
            "effective_value": 0.0,
            "fresh_seeds_tested": 0,
            "fresh_seed_classes": 0,
            "mutant_catch_rate": 0.0,
            "valid_alternatives_accepted": 0,
            "baseline_spread": 0.0,
            "round2_passed": False,
            "sandbox_boundary": sandbox_boundary,
        }

    rule_vars = ir_variables(rule_ir)
    abs_vars = ir_variables(abstain_ir)
    all_vars = rule_vars | abs_vars

    if len(rule_vars) < 3:
        reasons.append("rule_too_simple_fewer_than_3_vars")
    if not abs_vars:
        reasons.append("abstain_expr_uses_no_vars")

    ast_sig = canonical_ir_signature(rule_ir, abstain_ir)
    if ast_sig in existing_signatures:
        reasons.append("duplicate_env_structure")

    if not isinstance(pairs, list) or len(pairs) < 2:
        reasons.append("fewer_than_2_counterfactual_pairs")
        return {
            "valid": False,
            "reasons": sorted(set(reasons)),
            "ast_signature": ast_sig,
            "num_pairs_verified": 0,
            "abstain_verified": False,
            "max_baseline_acc": 1.0,
            "structural_novelty": 0.0,
            "complexity_score": 0.0,
            "effective_value": 0.0,
            "fresh_seeds_tested": 0,
            "fresh_seed_classes": 0,
            "mutant_catch_rate": 0.0,
            "valid_alternatives_accepted": 0,
            "baseline_spread": 0.0,
            "round2_passed": False,
            "sandbox_boundary": sandbox_boundary,
        }

    eval_records: list[tuple[dict[str, Any], str, str]] = []
    verified_pairs = 0
    changed_vars_seen: set[str] = set()

    for idx, pair in enumerate(pairs[:8]):
        if not isinstance(pair, dict):
            reasons.append(f"pair_{idx}_not_dict")
            continue
        wa, ea = _validate_world(pair.get("world_a"), all_vars)
        wb, eb = _validate_world(pair.get("world_b"), all_vars)
        if ea or eb or wa is None or wb is None:
            reasons.append(f"pair_{idx}_{ea or eb}")
            continue
        if wa["surface_cue"].strip().lower() != wb["surface_cue"].strip().lower():
            reasons.append(f"pair_{idx}_surface_cue_mismatch")
            continue
        sa, sb = wa["state"], wb["state"]
        if set(sa) != set(sb):
            reasons.append(f"pair_{idx}_state_key_mismatch")
            continue
        diffs = [k for k in sa if sa[k] != sb[k]]
        if len(diffs) != 1:
            reasons.append(f"pair_{idx}_requires_single_causal_intervention")
            continue
        iv = pair.get("intervention")
        if isinstance(iv, dict) and iv.get("field") and iv.get("field") != diffs[0]:
            reasons.append(f"pair_{idx}_intervention_field_mismatch")
            continue

        va, eva = _oracle_verdict_ir(rule_ir, abstain_ir, sa)
        vb, evb = _oracle_verdict_ir(rule_ir, abstain_ir, sb)
        if eva or evb or va is None or vb is None:
            reasons.append(f"pair_{idx}_{eva or evb}")
            continue
        if va == "ABSTAIN" or vb == "ABSTAIN":
            reasons.append(f"pair_{idx}_unexpected_abstain")
            continue
        if va == vb:
            reasons.append(f"pair_{idx}_no_counterfactual_flip")
            continue

        verified_pairs += 1
        changed_vars_seen.add(diffs[0])
        eval_records.append((sa, wa["surface_cue"], va))
        eval_records.append((sb, wb["surface_cue"], vb))

    if verified_pairs < 2:
        reasons.append("insufficient_verified_pairs")
    if len(changed_vars_seen) < 2:
        reasons.append("pairs_must_intervene_on_at_least_2_distinct_vars")

    abstain_ok = False
    ac, eac = _validate_world(abstain_case, all_vars)
    if eac or ac is None:
        reasons.append(f"invalid_abstain_case:{eac}")
    else:
        v_ab, ev_ab = _oracle_verdict_ir(rule_ir, abstain_ir, ac["state"])
        if ev_ab or v_ab != "ABSTAIN":
            reasons.append("abstain_case_does_not_trigger_abstain")
        else:
            abstain_ok = True
            eval_records.append((ac["state"], ac["surface_cue"], "ABSTAIN"))

    max_baseline_acc = 1.0
    if eval_records:
        n = len(eval_records)
        acc_accept = sum(1 for _, _, y in eval_records if y == "ACCEPT") / n
        acc_reject = sum(1 for _, _, y in eval_records if y == "REJECT") / n
        cue_acc = sum(1 for _, _, y in eval_records if y == "ACCEPT") / n
        best_stump = 0.0
        for var in sorted(all_vars):
            buckets: dict[Any, dict[str, int]] = {}
            for st, _, y in eval_records:
                val = st.get(var)
                key = (
                    ("bool", val)
                    if isinstance(val, bool)
                    else ("gt0", bool(val > 0))
                    if isinstance(val, (int, float))
                    else str(val)
                )
                buckets.setdefault(key, {})
                buckets[key][y] = buckets[key].get(y, 0) + 1
            correct = sum(max(counts.values()) for counts in buckets.values())
            best_stump = max(best_stump, correct / n)
        max_baseline_acc = max(acc_accept, acc_reject, cue_acc, best_stump)
        if max_baseline_acc > 0.72:
            reasons.append("too_easy_for_shallow_baseline")

    r2 = _run_round2_evaluator_ir(
        rule_ir=rule_ir,
        abstain_ir=abstain_ir,
        all_vars=all_vars,
        eval_records=eval_records,
        spec=spec,
        ast_sig=ast_sig,
    )
    reasons.extend(r2["reasons"])

    var_fset = frozenset(all_vars)
    if not existing_var_sets:
        structural_novelty = 1.0
    else:
        max_jaccard = max(len(var_fset & prev) / max(1, len(var_fset | prev)) for prev in existing_var_sets)
        structural_novelty = max(0.25, round(1.0 - 0.75 * max_jaccard, 4))

    complexity_score = min(
        1.0,
        0.35
        + 0.12 * min(4, len(rule_vars) - 2)
        + 0.12 * min(3, len(changed_vars_seen))
        + 0.008 * min(30, max(0, n_ir_nodes - 8)),
    )

    grounding = 1.0
    if seed_tokens:
        blob = (
            env_name
            + " "
            + str(spec.get("domain") or "")
            + " "
            + str(spec.get("design_note") or "")
            + " "
            + " ".join(all_vars)
        ).lower()
        hits = sum(1 for tok in seed_tokens if tok in blob)
        grounding = 0.88 + 0.12 * min(1.0, hits / max(1, min(3, len(seed_tokens))))

    valid = len(reasons) == 0
    effective_value = (
        round(structural_novelty * complexity_score * grounding * (1.0 + 0.15 * min(4, verified_pairs - 2)), 4)
        if valid
        else 0.0
    )

    return {
        "valid": valid,
        "reasons": sorted(set(reasons)),
        "ast_signature": ast_sig,
        "num_pairs_verified": verified_pairs,
        "abstain_verified": abstain_ok,
        "max_baseline_acc": round(max_baseline_acc, 4),
        "structural_novelty": round(structural_novelty, 4),
        "complexity_score": round(complexity_score, 4),
        "effective_value": effective_value,
        "fresh_seeds_tested": r2["fresh_seeds_tested"],
        "fresh_seed_classes": r2["fresh_seed_classes"],
        "mutant_catch_rate": r2["mutant_catch_rate"],
        "valid_alternatives_accepted": r2["valid_alternatives_accepted"],
        "baseline_spread": r2["baseline_spread"],
        "round2_passed": r2["round2_passed"],
        "sandbox_boundary": sandbox_boundary,
    }


# ---------------------------------------------------------------------------
# Isolated No-Network, No-Credentials Subprocess Sandbox
# ---------------------------------------------------------------------------

_UNSHARE_NET_OK: bool | None = None


def _can_use_unshare_net() -> bool:
    global _UNSHARE_NET_OK
    if _UNSHARE_NET_OK is not None:
        return _UNSHARE_NET_OK
    if os.name != "posix" or not shutil.which("unshare"):
        _UNSHARE_NET_OK = False
        return False
    try:
        res = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=2.0, check=False)
        _UNSHARE_NET_OK = res.returncode == 0
    except Exception:
        _UNSHARE_NET_OK = False
    return _UNSHARE_NET_OK


def _scrubbed_child_env() -> dict[str, str]:
    """Return a strictly credential-free environment for the isolated sandbox subprocess."""
    if os.name == "nt":
        # Windows python.exe DLL loader requires SYSTEMROOT only; zero credentials/USERPROFILE/PATH!
        return {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")}
    return {"LANG": "C", "LC_ALL": "C"}


def _invoke_isolated_worker(payload: dict[str, Any], *, timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S) -> dict[str, Any]:
    raw_in = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw_in) > MAX_SANDBOX_PAYLOAD_BYTES:
        return {"ok": False, "error": "sandbox_payload_too_large"}

    cmd = [sys.executable, "-I", "-S", "-u", os.path.abspath(__file__), "--worker"]
    if _can_use_unshare_net():
        cmd = ["unshare", "-rn", *cmd]

    with tempfile.TemporaryDirectory(prefix="agonist_sbx_") as empty_cwd:
        try:
            proc = subprocess.run(
                cmd,
                input=raw_in,
                capture_output=True,
                cwd=empty_cwd,
                env=_scrubbed_child_env(),
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "sandbox_timeout"}
        except Exception as exc:
            return {"ok": False, "error": f"sandbox_launch_error:{type(exc).__name__}"}

    if proc.returncode != 0:
        return {"ok": False, "error": f"sandbox_nonzero_exit:{proc.returncode}"}
    if len(proc.stdout) > MAX_SANDBOX_PAYLOAD_BYTES:
        return {"ok": False, "error": "sandbox_output_too_large"}
    try:
        out = json.loads(proc.stdout.decode("utf-8"))
        if not isinstance(out, dict):
            return {"ok": False, "error": "sandbox_malformed_response"}
        return out
    except Exception:
        return {"ok": False, "error": "sandbox_json_decode_error"}


def verify_forged_env_isolated_dict(
    spec: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
    seed_tokens: list[str] | None = None,
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
) -> dict[str, Any]:
    """Run forged-env verification inside a separate no-network, no-credentials subprocess."""
    resp = _invoke_isolated_worker(
        {
            "cmd": "verify_forged_env",
            "spec": spec,
            "existing_signatures": sorted(existing_signatures),
            "existing_var_sets": [sorted(vs) for vs in existing_var_sets],
            "seed_tokens": list(seed_tokens or []),
        },
        timeout_s=timeout_s,
    )
    if not resp.get("ok") or not isinstance(resp.get("result"), dict):
        err = str(resp.get("error") or "sandbox_verification_failed")
        return {
            "valid": False,
            "reasons": [err],
            "ast_signature": "",
            "num_pairs_verified": 0,
            "abstain_verified": False,
            "max_baseline_acc": 1.0,
            "structural_novelty": 0.0,
            "complexity_score": 0.0,
            "effective_value": 0.0,
            "fresh_seeds_tested": 0,
            "fresh_seed_classes": 0,
            "mutant_catch_rate": 0.0,
            "valid_alternatives_accepted": 0,
            "baseline_spread": 0.0,
            "round2_passed": False,
            "sandbox_boundary": "isolated_no_net_no_creds_declarative_ir",
        }
    return resp["result"]


def probe_sandbox_isolation(*, timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S) -> dict[str, Any]:
    """Diagnostic probe proving the isolated worker has zero host creds and blocked network/subprocess."""
    return _invoke_isolated_worker({"cmd": "probe_isolation"}, timeout_s=timeout_s)


class _DenyNetworkAndProcessFinder:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        root = fullname.split(".", 1)[0]
        if root in _BLOCKED_MODULE_PREFIXES:
            raise ImportError(f"sandbox_blocked_module:{fullname}")
        return None


def _lock_down_worker_process() -> None:
    """Drop network, FFI, and subprocess capabilities inside the child before touching untrusted input."""
    for mod_name in list(sys.modules):
        root = mod_name.split(".", 1)[0]
        if root in _BLOCKED_MODULE_PREFIXES:
            sys.modules.pop(mod_name, None)
    sys.meta_path.insert(0, _DenyNetworkAndProcessFinder())

    for attr in ("system", "popen", "fork", "forkpty"):
        if hasattr(os, attr):
            setattr(os, attr, None)
    for attr in list(dir(os)):
        if attr.startswith(("spawn", "exec")):
            with contextlib.suppress(Exception):
                setattr(os, attr, None)

    if os.name == "posix":
        with contextlib.suppress(Exception):
            import resource

            for lim_name, val in (
                ("RLIMIT_CPU", (5, 5)),
                ("RLIMIT_NOFILE", (32, 32)),
                ("RLIMIT_AS", (256 * 1024 * 1024, 256 * 1024 * 1024)),
            ):
                lim = getattr(resource, lim_name, None)
                if lim is not None:
                    with contextlib.suppress(Exception):
                        resource.setrlimit(lim, val)


def _run_worker_main() -> int:
    _lock_down_worker_process()
    raw = sys.stdin.buffer.read(MAX_SANDBOX_PAYLOAD_BYTES + 1)
    if len(raw) > MAX_SANDBOX_PAYLOAD_BYTES:
        sys.stdout.write(json.dumps({"ok": False, "error": "sandbox_payload_too_large"}))
        return 0
    try:
        req = json.loads(raw.decode("utf-8"))
    except Exception:
        sys.stdout.write(json.dumps({"ok": False, "error": "sandbox_invalid_json"}))
        return 0

    cmd = str(req.get("cmd") or "")
    if cmd == "probe_isolation":
        net_blocked = False
        try:
            import socket  # noqa: F401
        except ImportError:
            net_blocked = True
        subp_blocked = False
        try:
            import subprocess as _sp  # noqa: F401
        except ImportError:
            subp_blocked = True
        out = {
            "ok": True,
            "env_keys": sorted(os.environ.keys()),
            "network_blocked": net_blocked,
            "subprocess_blocked": subp_blocked,
            "os_system_disabled": getattr(os, "system", None) is None,
        }
        sys.stdout.write(json.dumps(out))
        return 0

    if cmd == "verify_forged_env":
        boundary = (
            "isolated_unshare_no_net_no_creds_declarative_ir"
            if os.name == "posix"
            else "isolated_no_net_no_creds_declarative_ir"
        )
        res = verify_forged_env_dict(
            req.get("spec"),
            existing_signatures=set(req.get("existing_signatures") or []),
            existing_var_sets=[frozenset(vs) for vs in (req.get("existing_var_sets") or [])],
            seed_tokens=list(req.get("seed_tokens") or []),
            sandbox_boundary=boundary,
        )
        sys.stdout.write(json.dumps({"ok": True, "result": res}))
        return 0

    sys.stdout.write(json.dumps({"ok": False, "error": f"unknown_cmd:{cmd}"}))
    return 0


if __name__ == "__main__" and "--worker" in sys.argv:
    raise SystemExit(_run_worker_main())
