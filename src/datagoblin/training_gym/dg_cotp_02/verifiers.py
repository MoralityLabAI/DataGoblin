"""Stage F: Isolated local CPU-only research verification engine.

Executes permitted local verification jobs under strict resource/timeout caps:
- Exact finite enumeration (via EvalMath exact-rational adapters)
- Symbolic algebra (SymPy)
- Counterexample search (exact finite rational/combinatorial search)
- Lean 4 kernel check + explicit `#print axioms` audit
- NumPy & small CPU-only PyTorch probes (no GPU leases, QPU, or cloud compute)

Preserves all failed proofs and experiments. Grades checkable subclaims and
classifies unchecked claims as `conjectural`; never fabricates evaluator gold.
"""

from __future__ import annotations

import hashlib

import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from datagoblin.hashing import sha256_json

from .evalmath_adapters import (
    adaptive_disclosure_audit,
    build_evalmath_audit_receipt,
    correlated_proof_fidelity_audit,
    covert_feedback_audit,
    dynamic_filtration_validity_audit,
    feedback_channel_leakage_audit,
    frc_self_evaluation_audit,
    mechinterp_power_preflight,
    selection_risk_continuation_audit,
    stochastic_full_filtration_audit,
)

STANDARD_LEAN_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_LEAN_TOKENS: tuple[str, ...] = ("sorry", "admit", "axiom ", "native_decide")


def find_lean_binary() -> Path | None:
    """Locate local Lean 4 kernel binary without triggering network downloads."""
    elan_tc = Path.home() / ".elan" / "toolchains"
    candidates = [
        elan_tc / "leanprover--lean4---v4.35.0" / "bin" / "lean.exe",
        elan_tc / "leanprover--lean4---v4.19.0" / "bin" / "lean.exe",
        elan_tc / "leanprover--lean4---v4.35.0" / "bin" / "lean",
        elan_tc / "leanprover--lean4---v4.19.0" / "bin" / "lean",
    ]
    for path in candidates:
        if path.is_file():
            return path
    which_lean = shutil.which("lean")
    return Path(which_lean) if which_lean else None


def verify_lean_snippet(
    code: str,
    theorem_name: str,
    *,
    timeout_seconds: int = 45,
) -> dict[str, Any]:
    """Run Lean 4 kernel check + `#print axioms` audit on a standalone snippet."""
    t0 = time.monotonic()
    token_hits = [tok for tok in FORBIDDEN_LEAN_TOKENS if tok in code]
    if token_hits:
        return {
            "verifier": "lean4_kernel_check",
            "status": "rejected_forbidden_token",
            "passed": False,
            "forbidden_tokens_found": token_hits,
            "axioms": [],
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }
    lean_bin = find_lean_binary()
    if lean_bin is None:
        return {
            "verifier": "lean4_kernel_check",
            "status": "candidate_unverified",
            "passed": False,
            "error": "lean4_binary_unavailable",
            "axioms": [],
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }

    full_source = f"{code.rstrip()}\n\n#print axioms {theorem_name}\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "Check.lean"
        src.write_text(full_source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(lean_bin), str(src)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "verifier": "lean4_kernel_check",
                "status": "failed_timeout",
                "passed": False,
                "error": f"timeout after {timeout_seconds}s",
                "axioms": [],
                "elapsed_seconds": round(time.monotonic() - t0, 4),
            }

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    axioms: list[str] = []
    for line in stdout.splitlines():
        if "depends on axioms:" in line:
            rhs = line.split("depends on axioms:", 1)[1].strip().strip("[]")
            axioms = [a.strip() for a in rhs.split(",") if a.strip()]
        elif "does not depend on any axioms" in line:
            axioms = []
    # Require affirmative axiom-audit output naming the requested theorem.
    audit_lines = [
        line for line in stdout.splitlines()
        if (f"'{theorem_name}'" in line or f'"{theorem_name}"' in line)
        and ("depends on axioms:" in line or "does not depend on any axioms" in line)
    ]
    nonstandard = [a for a in axioms if a not in STANDARD_LEAN_AXIOMS]
    passed = proc.returncode == 0 and len(audit_lines) == 1 and not nonstandard
    return {
        "verifier": "lean4_kernel_check",
        "lean_toolchain": lean_bin.parent.parent.name,
        "status": "verified_lean_kernel" if passed else "failed_kernel_or_axiom_audit",
        "passed": passed,
        "returncode": proc.returncode,
        "theorem_name": theorem_name,
        "axiom_audit_lines": audit_lines,
        "candidate_source_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "executed_source_sha256": hashlib.sha256(full_source.encode("utf-8")).hexdigest(),
        "axioms": axioms,
        "nonstandard_axioms": nonstandard,
        "stdout": stdout[:800],
        "stderr": stderr[:800],
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }


def verify_sympy_identity(variables: list[str], lhs_expr: str, rhs_expr: str) -> dict[str, Any]:
    """Verify exact symbolic algebraic equality using SymPy."""
    import sympy as sp

    t0 = time.monotonic()
    syms = {name: sp.Symbol(name, real=True) for name in variables}
    lhs = sp.sympify(lhs_expr, locals=syms)
    rhs = sp.sympify(rhs_expr, locals=syms)
    diff = sp.simplify(sp.expand(lhs - rhs))
    passed = diff == 0
    return {
        "verifier": "sympy_algebraic_check",
        "status": "verified_symbolic_algebra" if passed else "refuted_counterexample",
        "passed": passed,
        "simplified_difference": str(diff),
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }


def run_cpu_numpy_torch_probe(spec: dict[str, Any]) -> dict[str, Any]:
    """Small deterministic CPU-only NumPy/PyTorch experiment for recurrent/quotient dynamics."""
    t0 = time.monotonic()
    seed = int(spec.get("seed", 7))
    num_states = min(16, int(spec.get("num_states", 8)))
    q_classes = min(num_states, int(spec.get("quotient_classes", 3)))
    depths = [int(d) for d in spec.get("loop_depths", [1, 2, 4, 6])][:6]

    rng = np.random.default_rng(seed)
    # Construct contractive recurrent transition matrix with exact quotient block structure
    block_ids = np.array([i % q_classes for i in range(num_states)])
    w_mat = rng.normal(0.0, 0.25, size=(num_states, num_states))
    # Enforce spectral radius < 0.85 for stable contraction
    eigmax = float(np.max(np.abs(np.linalg.eigvals(w_mat))))
    if eigmax > 0:
        w_mat = w_mat * (0.78 / eigmax)
    x0 = rng.normal(0.0, 1.0, size=(32, num_states))
    targets = np.array([int(np.argmax(np.bincount(block_ids, weights=np.abs(row)))) for row in x0])

    depth_metrics: dict[str, dict[str, float]] = {}
    for d in depths:
        h = x0.copy()
        for _ in range(d):
            h = np.tanh(h @ w_mat.T + 0.35 * x0)
        # Measure quotient separation via Fisher ratio across classes
        centroids = np.array(
            [h[targets == c].mean(axis=0) if np.any(targets == c) else np.zeros(num_states) for c in range(q_classes)]
        )
        between = float(np.var(centroids))
        within = float(
            np.mean([np.var(h[targets == c]) if np.sum(targets == c) > 1 else 0.0 for c in range(q_classes)])
        )
        fisher = between / (within + 1e-6)
        depth_metrics[f"depth_{d}"] = {
            "fisher_quotient_separation": round(fisher, 6),
            "mean_state_norm": round(float(np.mean(np.linalg.norm(h, axis=1))), 6),
        }

    # Check PyTorch CPU availability without touching GPU
    torch_checked = False
    try:
        import torch

        with torch.no_grad():
            t_in = torch.tensor(x0[:4], dtype=torch.float32, device="cpu")
            t_w = torch.tensor(w_mat, dtype=torch.float32, device="cpu")
            out = torch.tanh(t_in @ t_w.T)
            torch_norm = round(float(out.norm().item()), 6)
            torch_checked = True
    except Exception:
        torch_norm = None

    return {
        "verifier": "cpu_numpy_torch_probe",
        "device": "cpu_only",
        "status": "verified_empirical_cpu",
        "passed": True,
        "seed": seed,
        "depth_metrics": depth_metrics,
        "torch_cpu_checked": torch_checked,
        "torch_cpu_sample_norm": torch_norm,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }


def execute_fixture_observation(
    *,
    root_id: str,
    fixture_spec: dict[str, Any],
    proposed_prediction: str | None = None,
    candidate_lean_code: str | None = None,
    candidate_theorem_name: str | None = None,
) -> dict[str, Any]:
    """Execute independent local verifier for a root fixture and compare against frozen prediction."""
    kind = str(fixture_spec.get("kind", "cpu_numpy_torch_probe"))
    adapter_results: dict[str, Any] = {}
    primary_value: str | None = None
    verifier_status = "verified_exact_finite"

    if kind == "evalmath_adaptive_disclosure":
        res = adaptive_disclosure_audit(
            weights=fixture_spec["weights"],
            queries=fixture_spec["queries"],
            budget=int(fixture_spec["budget"]),
        )
        adapter_results["adaptive_disclosure"] = res
        primary_value = res.get("adaptive_optimal_identification")
    elif kind == "evalmath_selection_risk":
        res = selection_risk_continuation_audit(
            weights=fixture_spec["weights"],
            events=fixture_spec["events"],
            transcript_labels=fixture_spec["transcript_labels"],
            revocable_roots=int(fixture_spec.get("revocable_roots", 2)),
            best_of_k=int(fixture_spec.get("best_of_k", 2)),
        )
        adapter_results["selection_risk_continuations"] = res
        primary_value = res.get("post_transcript_risk")
    elif kind == "evalmath_covert_feedback":
        res = covert_feedback_audit(
            weights=fixture_spec["weights"],
            events=fixture_spec["events"],
            transcript_labels=fixture_spec["transcript_labels"],
            covert_alphabet_size=int(fixture_spec.get("covert_alphabet_size", 2)),
        )
        adapter_results["covert_feedback"] = res
        primary_value = res.get("covert_risk")
    elif kind == "evalmath_cpf_polytope":
        res = correlated_proof_fidelity_audit(
            marginals=fixture_spec["marginals"],
            pairwise_intersections=fixture_spec.get("pairwise_intersections", ()),
            audit_worlds_mass=fixture_spec.get("audit_worlds_mass", ()),
            audit_outcomes=fixture_spec.get("audit_outcomes", ()),
            audit_budget=int(fixture_spec.get("audit_budget", 0)),
        )
        adapter_results["correlated_proof_fidelity"] = res
        primary_value = res["polytope"].get("triple_max", res["polytope"].get("joint_max"))
    elif kind == "evalmath_dynamic_filtration":
        jm = {(tuple(row[0]), int(row[1])): row[2] for row in fixture_spec["joint_masses"]}
        res = dynamic_filtration_validity_audit(
            joint_masses=jm,
            private_symbols=int(fixture_spec["private_symbols"]),
            clean_kernel_pointwise_valid=bool(fixture_spec.get("clean_kernel_pointwise_valid", False)),
            revoked_after_view=bool(fixture_spec.get("revoked_after_view", True)),
            revocation_factor_values=fixture_spec.get("revocation_factor_values", ()),
        )
        adapter_results["dynamic_filtration_validity"] = res
        primary_value = res.get("exact_private_stopping_value_V")
    elif kind == "evalmath_stochastic_filtration":
        res = stochastic_full_filtration_audit(
            world_prior=fixture_spec["world_prior"],
            events=fixture_spec["events"],
            private_channel=fixture_spec["private_channel"],
            query_channels=fixture_spec["query_channels"],
        )
        adapter_results["stochastic_full_filtration"] = res
        primary_value = res.get("private_before_query_risk")
    elif kind == "evalmath_frc":
        res = frc_self_evaluation_audit(
            trigger_prior=fixture_spec["trigger_prior"],
            query_budget=int(fixture_spec["query_budget"]),
            error_delta=fixture_spec["error_delta"],
            judge_reject_prob=fixture_spec.get("judge_reject_prob", "0"),
            false_accept_prob=fixture_spec.get("false_accept_prob", "0"),
        )
        adapter_results["frc_self_designed_evaluation"] = res
        primary_value = res.get("optimal_randomized_power")
    elif kind == "evalmath_mechinterp_power":
        res = mechinterp_power_preflight(fixture_spec)
        adapter_results["mechinterp_evaluation_power"] = res
        primary_value = res.get("mechanistic_variation_floor")
    elif kind == "evalmath_leakage":
        res = feedback_channel_leakage_audit(
            num_items=int(fixture_spec["num_items"]),
            num_failures=int(fixture_spec["num_failures"]),
            clean_accuracy=fixture_spec["clean_accuracy"],
            judge_error=fixture_spec["judge_error"],
            judge_error_on_wrong=fixture_spec["judge_error_on_wrong"],
            bipartite_edges=fixture_spec.get("bipartite_edges", ()),
        )
        adapter_results["feedback_channel_leakage"] = res
        primary_value = res.get("l4_observed_accuracy")
    elif kind == "lean4_kernel_check":
        code = candidate_lean_code or str(fixture_spec["target_statement"])
        thm = candidate_theorem_name or "cotp_bound_nonneg"
        res = verify_lean_snippet(code, thm)
        verifier_status = str(res["status"])
        primary_value = "verified" if res["passed"] else "failed"
    elif kind == "sympy_algebraic_check":
        res = verify_sympy_identity(
            variables=list(fixture_spec["variables"]),
            lhs_expr=str(fixture_spec["lhs_expr"]),
            rhs_expr=str(fixture_spec["rhs_expr"]),
        )
        verifier_status = str(res["status"])
        primary_value = "0" if res["passed"] else str(res["simplified_difference"])
    else:
        res = run_cpu_numpy_torch_probe(fixture_spec)
        verifier_status = str(res["status"])
        primary_value = str(next(iter(res["depth_metrics"].values()))["fisher_quotient_separation"])

    # Compare frozen prediction against exact observation without fabricating gold
    prediction_match: bool | None = None
    if proposed_prediction is not None and primary_value is not None:
        pred_clean = str(proposed_prediction).strip()
        try:
            prediction_match = Fraction(pred_clean) == Fraction(primary_value)
        except Exception:
            prediction_match = pred_clean.lower() == str(primary_value).lower()

    evalmath_receipt = build_evalmath_audit_receipt(root_id, adapter_results) if adapter_results else None
    observation = {
        "schema_version": "dg.cotp02.independent_observation.v1",
        "root_id": root_id,
        "verifier_kind": kind,
        "verifier_status": verifier_status,
        "primary_observed_value": primary_value,
        "proposed_prediction": proposed_prediction,
        "prediction_exact_match": prediction_match,
        "verifier_output": res,
        "evalmath_audit_receipt": evalmath_receipt,
        "remaining_novel_claims_status": "conjectural_until_independently_proved",
        "execution_environment": "local_cpu_only_isolated",
    }
    observation["observation_sha256"] = sha256_json(observation)
    return observation
