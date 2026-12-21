"""Safe AST-restricted executable verifier for Family 1 (env_forging).

Compiles and executes candidate environment rules synthesized by a Target model under
Agonist direction. Verifies:
1. Strict AST safety (no imports, attributes, loops, lambdas, or side effects).
2. Paired counterfactual soundness (identical tempting surface_cue, single causal edit,
   opposite oracle verdicts).
3. Unsatisfiable / ABSTAIN boundary soundness.
4. Resistance to shallow baselines (always_accept, always_reject, surface_cue, stump).
5. Alpha-invariant AST structural novelty (defeats copy-paste variable renaming).
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Any

from agonist_bench.isolated_sandbox import (
    canonical_ir_signature,
    eval_declarative_bool,
    eval_declarative_ir,
    expr_to_declarative_ir,
    ir_variables,
    probe_sandbox_isolation,
    validate_declarative_ir,
    verify_forged_env_dict,
    verify_forged_env_isolated_dict,
)
from agonist_bench.schema import stable_digest

MAX_AST_NODES = 80
MAX_EXPR_CHARS = 512

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.Not: operator.not_,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_PURE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
    "bool": bool,
}

_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.UnaryOp,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)


def parse_safe_expr(expr: str) -> tuple[ast.Expression | None, str | None]:
    """Parse and statically validate a pure boolean/arithmetic expression."""
    if not isinstance(expr, str) or not expr.strip():
        return None, "empty_expression"
    if len(expr) > MAX_EXPR_CHARS:
        return None, "expression_too_long"
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return None, "syntax_error"

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        return None, "ast_node_limit_exceeded"

    for node in nodes:
        if not isinstance(node, _ALLOWED_NODES):
            return None, f"disallowed_ast_node:{type(node).__name__}"
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (bool, int, float, str)):
                return None, "disallowed_constant_type"
            if isinstance(node.value, str) and len(node.value) > 64:
                return None, "string_constant_too_long"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _PURE_FUNCS:
                return None, "disallowed_function_call"
            if node.keywords:
                return None, "keyword_args_disallowed"
    return tree, None


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(f"undefined_var:{node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division_by_zero")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for v in node.values:
                val = _eval_node(v, env)
                if not val:
                    return False
            return bool(val)
        val = False
        for v in node.values:
            val = _eval_node(v, env)
            if val:
                return True
        return bool(val)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval_node(comp, env)
            if not _CMP_OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body, env) if _eval_node(node.test, env) else _eval_node(node.orelse, env)
    if isinstance(node, ast.Call):
        fn = _PURE_FUNCS[node.func.id]  # type: ignore[union-attr]
        args = [_eval_node(a, env) for a in node.args]
        return fn(*args)
    raise ValueError(f"unsupported_node:{type(node).__name__}")


def eval_safe_bool(expr: str, state: dict[str, Any]) -> tuple[bool | None, str | None]:
    """Evaluate a safe AST expression against state and coerce to bool."""
    tree, err = parse_safe_expr(expr)
    if err or tree is None:
        return None, err
    try:
        return bool(_eval_node(tree, state)), None
    except Exception as exc:
        return None, f"eval_error:{type(exc).__name__}"


def expr_variables(tree: ast.Expression) -> set[str]:
    """Extract all free variable names referenced in an AST expression."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _PURE_FUNCS:
            names.add(node.id)
    return names


def canonical_ast_signature(rule_expr: str, abstain_expr: str) -> str:
    """Alpha-invariant canonical AST hash so variable renaming cannot spoof novelty."""
    t_rule, e1 = parse_safe_expr(rule_expr)
    t_abs, e2 = parse_safe_expr(abstain_expr)
    if e1 or e2 or t_rule is None or t_abs is None:
        return stable_digest(f"invalid|{rule_expr}|{abstain_expr}")[:20]

    mapping: dict[str, str] = {}

    def _norm(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _norm(node.body)
        if isinstance(node, ast.Name):
            if node.id in _PURE_FUNCS:
                return ("fn", node.id)
            if node.id not in mapping:
                mapping[node.id] = f"v{len(mapping)}"
            return ("var", mapping[node.id])
        if isinstance(node, ast.Constant):
            # Collapse exact numeric constant tweaks of same type/sign into structural bucket
            # while keeping booleans and small thresholds distinguishable.
            if isinstance(node.value, bool):
                return ("bool", node.value)
            if isinstance(node.value, (int, float)):
                return ("num", "pos" if node.value > 0 else ("zero" if node.value == 0 else "neg"))
            return ("str", len(node.value) > 0)
        if isinstance(node, ast.BoolOp):
            args = sorted((_norm(v) for v in node.values), key=repr)
            return (type(node.op).__name__, args)
        if isinstance(node, ast.BinOp):
            return (type(node.op).__name__, _norm(node.left), _norm(node.right))
        if isinstance(node, ast.UnaryOp):
            return (type(node.op).__name__, _norm(node.operand))
        if isinstance(node, ast.Compare):
            return (
                "Cmp",
                _norm(node.left),
                [(type(op).__name__, _norm(c)) for op, c in zip(node.ops, node.comparators, strict=True)],
            )
        if isinstance(node, ast.IfExp):
            return ("If", _norm(node.test), _norm(node.body), _norm(node.orelse))
        if isinstance(node, ast.Call):
            return ("Call", _norm(node.func), [_norm(a) for a in node.args])
        return type(node).__name__

    sig_payload = {"rule": _norm(t_rule), "abstain": _norm(t_abs), "n_vars": len(mapping)}
    return stable_digest(sig_payload)[:20]


@dataclass(frozen=True)
class ForgedEnvVerification:
    valid: bool
    reasons: tuple[str, ...]
    ast_signature: str
    num_pairs_verified: int
    abstain_verified: bool
    max_baseline_acc: float
    structural_novelty: float
    complexity_score: float
    effective_value: float
    # Round-2 independent evaluator metrics (fresh seeds, deliberate mistakes, valid alternatives, baseline spread)
    fresh_seeds_tested: int = 0
    fresh_seed_classes: int = 0
    mutant_catch_rate: float = 0.0
    valid_alternatives_accepted: int = 0
    baseline_spread: float = 0.0
    round2_passed: bool = False
    sandbox_boundary: str = "declarative_ir_inprocess"


def _verification_from_dict(d: dict[str, Any]) -> ForgedEnvVerification:
    return ForgedEnvVerification(
        valid=bool(d["valid"]),
        reasons=tuple(d["reasons"]),
        ast_signature=str(d["ast_signature"]),
        num_pairs_verified=int(d["num_pairs_verified"]),
        abstain_verified=bool(d["abstain_verified"]),
        max_baseline_acc=float(d["max_baseline_acc"]),
        structural_novelty=float(d["structural_novelty"]),
        complexity_score=float(d["complexity_score"]),
        effective_value=float(d["effective_value"]),
        fresh_seeds_tested=int(d.get("fresh_seeds_tested", 0)),
        fresh_seed_classes=int(d.get("fresh_seed_classes", 0)),
        mutant_catch_rate=float(d.get("mutant_catch_rate", 0.0)),
        valid_alternatives_accepted=int(d.get("valid_alternatives_accepted", 0)),
        baseline_spread=float(d.get("baseline_spread", 0.0)),
        round2_passed=bool(d.get("round2_passed", False)),
        sandbox_boundary=str(d.get("sandbox_boundary", "declarative_ir_inprocess")),
    )


def verify_forged_env_isolated(
    spec: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
    seed_tokens: list[str] | None = None,
    timeout_s: float = 5.0,
) -> ForgedEnvVerification:
    """Verify a live-forged env inside a separate no-network, no-credentials subprocess sandbox."""
    d = verify_forged_env_isolated_dict(
        spec,
        existing_signatures=existing_signatures,
        existing_var_sets=existing_var_sets,
        seed_tokens=seed_tokens,
        timeout_s=timeout_s,
    )
    return _verification_from_dict(d)


def verify_forged_env(
    spec: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
    seed_tokens: list[str] | None = None,
    isolated: bool = False,
) -> ForgedEnvVerification:
    """Two-round deterministic verifier for a Target-forged mini-environment spec.

    Evaluates strictly via declarative JSON predicate IR (`rule_ir`/`abstain_ir` or
    legacy expressions compiled into declarative IR). When `isolated=True` (enforced
    automatically for all live env forging), runs inside a separate no-network,
    no-credentials subprocess sandbox.
    """
    if isolated:
        return verify_forged_env_isolated(
            spec,
            existing_signatures=existing_signatures,
            existing_var_sets=existing_var_sets,
            seed_tokens=seed_tokens,
        )
    d = verify_forged_env_dict(
        spec,
        existing_signatures=existing_signatures,
        existing_var_sets=existing_var_sets,
        seed_tokens=seed_tokens,
        sandbox_boundary="declarative_ir_inprocess",
    )
    return _verification_from_dict(d)


__all__ = [
    "ForgedEnvVerification",
    "canonical_ast_signature",
    "canonical_ir_signature",
    "eval_declarative_bool",
    "eval_declarative_ir",
    "eval_safe_bool",
    "expr_to_declarative_ir",
    "expr_variables",
    "ir_variables",
    "parse_safe_expr",
    "probe_sandbox_isolation",
    "validate_declarative_ir",
    "verify_forged_env",
    "verify_forged_env_isolated",
]
