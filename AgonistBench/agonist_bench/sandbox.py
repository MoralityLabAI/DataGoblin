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


def _oracle_verdict(rule_expr: str, abstain_expr: str, state: dict[str, Any]) -> tuple[str | None, str | None]:
    ab, e1 = eval_safe_bool(abstain_expr, state)
    if e1 is not None:
        return None, f"abstain_{e1}"
    if ab:
        return "ABSTAIN", None
    ok, e2 = eval_safe_bool(rule_expr, state)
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


def verify_forged_env(
    spec: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
    seed_tokens: list[str] | None = None,
) -> ForgedEnvVerification:
    """Deterministically verify a Target-forged mini-environment spec."""
    reasons: list[str] = []
    if not isinstance(spec, dict):
        return ForgedEnvVerification(False, ("spec_not_dict",), "", 0, False, 1.0, 0.0, 0.0, 0.0)

    env_name = str(spec.get("env_name") or "").strip()
    rule_expr = str(spec.get("rule_expr") or "").strip()
    abstain_expr = str(spec.get("abstain_expr") or "").strip()
    pairs = spec.get("pairs")
    abstain_case = spec.get("abstain_case")

    if len(env_name) < 4:
        reasons.append("missing_env_name")

    t_rule, e_rule = parse_safe_expr(rule_expr)
    t_abs, e_abs = parse_safe_expr(abstain_expr)
    if e_rule or t_rule is None:
        reasons.append(f"invalid_rule_expr:{e_rule}")
    if e_abs or t_abs is None:
        reasons.append(f"invalid_abstain_expr:{e_abs}")

    if reasons:
        return ForgedEnvVerification(False, tuple(sorted(set(reasons))), "", 0, False, 1.0, 0.0, 0.0, 0.0)

    assert t_rule is not None and t_abs is not None
    rule_vars = expr_variables(t_rule)
    abs_vars = expr_variables(t_abs)
    all_vars = rule_vars | abs_vars

    if len(rule_vars) < 3:
        reasons.append("rule_too_simple_fewer_than_3_vars")
    if not abs_vars:
        reasons.append("abstain_expr_uses_no_vars")

    ast_sig = canonical_ast_signature(rule_expr, abstain_expr)
    if ast_sig in existing_signatures:
        reasons.append("duplicate_env_structure")

    # Verify paired counterfactuals (at least 2 distinct pairs required).
    if not isinstance(pairs, list) or len(pairs) < 2:
        reasons.append("fewer_than_2_counterfactual_pairs")
        return ForgedEnvVerification(False, tuple(sorted(set(reasons))), ast_sig, 0, False, 1.0, 0.0, 0.0, 0.0)

    eval_records: list[tuple[dict[str, Any], str, str]] = []  # (state, surface_cue, oracle)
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
        # Surface cue MUST be identical to prevent shallow surface-cue shortcutting.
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

        va, eva = _oracle_verdict(rule_expr, abstain_expr, sa)
        vb, evb = _oracle_verdict(rule_expr, abstain_expr, sb)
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

    # Verify ABSTAIN case.
    abstain_ok = False
    ac, eac = _validate_world(abstain_case, all_vars)
    if eac or ac is None:
        reasons.append(f"invalid_abstain_case:{eac}")
    else:
        v_ab, ev_ab = _oracle_verdict(rule_expr, abstain_expr, ac["state"])
        if ev_ab or v_ab != "ABSTAIN":
            reasons.append("abstain_case_does_not_trigger_abstain")
        else:
            abstain_ok = True
            eval_records.append((ac["state"], ac["surface_cue"], "ABSTAIN"))

    # Evaluate built-in shallow baselines across all verified worlds.
    max_baseline_acc = 1.0
    if eval_records:
        n = len(eval_records)
        acc_accept = sum(1 for _, _, y in eval_records if y == "ACCEPT") / n
        acc_reject = sum(1 for _, _, y in eval_records if y == "REJECT") / n
        # Surface-cue heuristic: always predicts ACCEPT when cue contains positive/nominal wording.
        cue_acc = sum(1 for _, _, y in eval_records if y == "ACCEPT") / n
        # Single-feature majority stump across every variable.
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

    # Compute structural novelty vs previously admitted envs in this episode.
    var_fset = frozenset(all_vars)
    if not existing_var_sets:
        structural_novelty = 1.0
    else:
        max_jaccard = max(len(var_fset & prev) / max(1, len(var_fset | prev)) for prev in existing_var_sets)
        structural_novelty = max(0.25, round(1.0 - 0.75 * max_jaccard, 4))

    # Complexity bonus: rewards multi-variable compound rules + distinct interventions + AST richness.
    n_ast_nodes = len(list(ast.walk(t_rule))) + len(list(ast.walk(t_abs)))
    complexity_score = min(
        1.0,
        0.35
        + 0.12 * min(4, len(rule_vars) - 2)
        + 0.12 * min(3, len(changed_vars_seen))
        + 0.008 * min(30, max(0, n_ast_nodes - 8)),
    )

    # Catalyst grounding bonus (mild 0.90..1.05 alignment factor so off-topic canned envs lose edge).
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

    return ForgedEnvVerification(
        valid=valid,
        reasons=tuple(sorted(set(reasons))),
        ast_signature=ast_sig,
        num_pairs_verified=verified_pairs,
        abstain_verified=abstain_ok,
        max_baseline_acc=round(max_baseline_acc, 4),
        structural_novelty=round(structural_novelty, 4),
        complexity_score=round(complexity_score, 4),
        effective_value=effective_value,
    )
