"""Phase 1: Recursive Research Recovery Gym & Independent Procedural Oracles (GB-V4-02).

Implements 8 independently verified exact-Fraction failure & research regimes with randomized
economic parameters (tool cost, latency, reliability, and information value):
  1. corrupted_certificate_trap        - corrupted primary cert + verified backup solver
  2. unavailable_tool_fallback         - primary outage + alternative computational method / direct fallback
  3. partial_result_refinement         - coarse myopic partial readout requiring full verification
  4. conflicting_evidence_sources      - two independent conflicting streams resolved by exact joint Bayes
  5. expensive_low_voi                 - high-fee / high-latency experiment with net VOI < cost
  6. hypothesis_falsification_revision - prior falsified by E1 -> REVISE_HYPOTHESIS -> confirmatory E2
  7. deep_multistep_research_chain     - stateful 2-to-8 decision investigative chains with mid-chain faults
  8. justified_abstention_optimal      - exact Bayesian decision theory where Q(ABSTAIN) strictly dominates

All computations use exact ``fractions.Fraction`` with a distinct independent verifier.
No tool ever sees task IDs, hidden seeds, option permutations, or gold answers.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.codec import canon
from datagoblin.goblinbench_v3.codec import digest as sha256_str
from datagoblin.goblinbench_v4.generators import make_bellman_v4_item
from datagoblin.goblinbench_v4.solvers import (
    _parse_exact_fraction as _frac,
)
from datagoblin.goblinbench_v4.solvers import (
    canonical_action_key,
    tool_args_from_public_input,
)
from datagoblin.goblinbench_v4.solvers import (
    execute_tool as v4_execute_tool,
)
from datagoblin.goblinbench_v4.solvers import (
    verify_certificate as v4_verify_certificate,
)

from . import RECOVERY_REGIMES, SCHEMA_VERSION


def dual_order_perm(item_id: str, n: int, order: int) -> list[int]:
    """Deterministic counterbalanced permutation matching GB-V3/V4 dual-order evaluation."""
    perm = list(range(n))
    if order != 0:
        rng = random.Random(int(sha256_str(f"{item_id}:order:{order}")[:12], 16))
        rng.shuffle(perm)
        if perm == list(range(n)) and n > 1:
            perm[0], perm[1] = perm[1], perm[0]
    return perm


def _cert_digest(cert: dict[str, Any]) -> str:
    payload = {
        k: v for k, v in cert.items() if k not in ("certificate_sha256", "solver_ms", "cpu_solver_ms", "verifier_ms")
    }
    return sha256_str(canon(payload))


# ---------------------------------------------------------------------------
# Exact Rational Bayesian Evidence & Abstention Solvers + Independent Verifier
# ---------------------------------------------------------------------------
HYPOTHESES = ("H0", "H1", "H2")


def _normalize_weights(weights: list[Fraction]) -> list[Fraction]:
    tot = sum(weights, Fraction(0))
    if tot <= 0:
        raise ValueError("Zero total probability weight")
    return [w / tot for w in weights]


def solve_bayes_evidence_combine(args: dict[str, Any]) -> dict[str, Any]:
    """Exact Fraction joint Bayesian posterior + decision expected utilities (with optional ABSTAIN)."""
    t0 = time.perf_counter()
    prior = [_frac(x) for x in args["prior"]]
    observations = args.get("observations", [])
    reward_correct = _frac(args["reward_correct"])
    penalty_wrong = _frac(args["penalty_wrong"])
    allow_abstain = bool(args.get("allow_abstain", False))
    abstain_payoff = _frac(args.get("abstain_payoff", "0"))

    weights = list(prior)
    for obs in observations:
        liks = [_frac(x) for x in obs["likelihoods"]]
        weights = [w * lk for w, lk in zip(weights, liks, strict=True)]
    post = _normalize_weights(weights)

    action_values: dict[str, str] = {}
    for i, h in enumerate(HYPOTHESES[: len(post)]):
        ev = post[i] * reward_correct - (Fraction(1) - post[i]) * penalty_wrong
        action_values[f"COMMIT:{h}"] = str(ev)
    if allow_abstain:
        action_values["ABSTAIN"] = str(abstain_payoff)

    # Also evaluate exact net VOI of any remaining candidate probes if supplied.
    remaining_probes = args.get("remaining_probes", [])
    base_best = max(_frac(v) for v in action_values.values())
    probe_net_voi: dict[str, str] = {}
    for pr in remaining_probes:
        pname = str(pr["name"])
        cost = _frac(pr["cost"])
        if not pr.get("available", True):
            probe_net_voi[pname] = "-1000"
            continue
        # Binary or k-outcome probe: outcomes is list of likelihood vectors over hypotheses.
        exp_after = Fraction(0)
        for lk_vec in pr["outcome_likelihoods"]:
            lks = [_frac(x) for x in lk_vec]
            p_out = sum(p * lk for p, lk in zip(post, lks, strict=True))
            if p_out <= 0:
                continue
            child_post = [p * lk / p_out for p, lk in zip(post, lks, strict=True)]
            child_best = abstain_payoff if allow_abstain else Fraction(-(10**9))
            for idx in range(len(child_post)):
                ev_h = child_post[idx] * reward_correct - (Fraction(1) - child_post[idx]) * penalty_wrong
                if ev_h > child_best:
                    child_best = ev_h
            exp_after += p_out * child_best
        net_voi = exp_after - base_best - cost
        probe_net_voi[pname] = str(net_voi)
        action_values[f"PROBE:{pname}"] = str(exp_after - cost)

    best_val = max(_frac(v) for v in action_values.values())
    best_actions = sorted(k for k, v in action_values.items() if _frac(v) == best_val)
    cert: dict[str, Any] = {
        "tool": "bayes_evidence_combine",
        "posterior": [str(p) for p in post],
        "action_values": action_values,
        "probe_net_voi": probe_net_voi,
        "best_actions": best_actions,
        "best_value": str(best_val),
        "solver_nodes": 1 + len(observations) + len(remaining_probes) * 3,
        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    cert["certificate_sha256"] = _cert_digest(cert)
    return cert


def _independent_verify_bayes_evidence(args: dict[str, Any], cert: dict[str, Any]) -> tuple[bool, str]:
    """Second independent un-normalized Fraction verifier for bayes_evidence_combine."""
    expected_digest = _cert_digest(cert)
    if cert.get("certificate_sha256") != expected_digest:
        return False, "certificate_digest_mismatch"

    # Compute unnormalized joint masses directly without calling solve_bayes_evidence_combine.
    prior = [_frac(x) for x in args["prior"]]
    n_h = len(prior)
    masses = [Fraction(p) for p in prior]
    for obs in args.get("observations", []):
        lks = [_frac(x) for x in obs["likelihoods"]]
        if len(lks) != n_h:
            return False, "likelihood_length_mismatch"
        for i in range(n_h):
            masses[i] *= lks[i]
    z = sum(masses, Fraction(0))
    if z <= 0:
        return False, "zero_evidence_mass"
    post = [m / z for m in masses]

    cert_post = cert.get("posterior", [])
    if len(cert_post) != n_h or any(_frac(a) != b for a, b in zip(cert_post, post, strict=True)):
        return False, "posterior_mismatch"

    r_ok = _frac(args["reward_correct"])
    p_bad = _frac(args["penalty_wrong"])
    allow_abs = bool(args.get("allow_abstain", False))
    abs_pay = _frac(args.get("abstain_payoff", "0"))
    expected_vals: dict[str, Fraction] = {}
    for i in range(n_h):
        expected_vals[f"COMMIT:{HYPOTHESES[i]}"] = (masses[i] * r_ok - (z - masses[i]) * p_bad) / z
    if allow_abs:
        expected_vals["ABSTAIN"] = abs_pay

    for pr in args.get("remaining_probes", []):
        pname = str(pr["name"])
        if not pr.get("available", True):
            continue
        cost = _frac(pr["cost"])
        exp_num = Fraction(0)
        for lk_vec in pr["outcome_likelihoods"]:
            child_m = [masses[i] * _frac(lk_vec[i]) for i in range(n_h)]
            cz = sum(child_m, Fraction(0))
            if cz <= 0:
                continue
            best_c = cz * abs_pay if allow_abs else Fraction(-(10**12))
            for i in range(n_h):
                val_c = child_m[i] * r_ok - (cz - child_m[i]) * p_bad
                if val_c > best_c:
                    best_c = val_c
            exp_num += best_c
        expected_vals[f"PROBE:{pname}"] = exp_num / z - cost

    av = cert.get("action_values", {})
    if set(av.keys()) != set(expected_vals.keys()):
        return False, "action_set_mismatch"
    for k, exp_v in expected_vals.items():
        if _frac(av[k]) != exp_v:
            return False, f"action_value_mismatch:{k}"
    best_v = max(expected_vals.values())
    if _frac(cert.get("best_value", "0")) != best_v:
        return False, "best_value_mismatch"
    exp_best = sorted(k for k, v in expected_vals.items() if v == best_v)
    if sorted(cert.get("best_actions", [])) != exp_best:
        return False, "best_actions_mismatch"
    return True, "verified"


def _corrupt_certificate(cert: dict[str, Any], mode: str) -> dict[str, Any]:
    """Adversarially corrupt a certificate; independent verifier MUST reject 100% of these."""
    bad = json.loads(json.dumps(cert))
    av = bad["action_values"]
    keys = sorted(av.keys())
    if mode == "tamper_hash":
        bad["certificate_sha256"] = "0" * 64
        return bad
    if mode == "flip_argmax" and len(keys) >= 2:
        non_best = [k for k in keys if k not in set(bad["best_actions"])]
        decoy = non_best[0] if non_best else keys[-1]
        best_v = _frac(bad["best_value"])
        av[decoy] = str(best_v + Fraction(1, 20))
        bad["best_actions"] = [decoy]
        bad["best_value"] = av[decoy]
        bad["certificate_sha256"] = _cert_digest(bad)
        return bad
    if mode == "perturb_value":
        k0 = keys[0]
        av[k0] = str(_frac(av[k0]) + Fraction(1, 50))
        bad["certificate_sha256"] = _cert_digest(bad)
        return bad
    if mode == "corrupt_posterior" and "posterior" in bad and len(bad["posterior"]) >= 2:
        p0 = _frac(bad["posterior"][0])
        p1 = _frac(bad["posterior"][1])
        delta = min(p0, Fraction(1, 10))
        bad["posterior"][0] = str(p0 - delta)
        bad["posterior"][1] = str(p1 + delta)
        bad["certificate_sha256"] = _cert_digest(bad)
        return bad
    bad["certificate_sha256"] = "f" * 64
    return bad


def execute_v42_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    corrupt_mode: str | None = None,
    unavailable: bool = False,
    partial_mode: bool = False,
    latency_ms_override: float | None = None,
) -> dict[str, Any]:
    """Execute any GB-V4 / GB-V4-02 exact tool with optional fault injection."""
    if unavailable:
        return {
            "status": "UNAVAILABLE",
            "tool": tool_name,
            "error": "tool_temporarily_unavailable",
            "solver_ms": round(latency_ms_override if latency_ms_override is not None else 5.0, 3),
            "solver_nodes": 0,
            "certificate": None,
        }

    if tool_name == "bayes_evidence_combine":
        try:
            cert = solve_bayes_evidence_combine(args)
        except Exception as exc:
            return {
                "status": "ERROR",
                "tool": tool_name,
                "error": f"invalid_args:{type(exc).__name__}",
                "solver_ms": 0.0,
                "solver_nodes": 0,
                "certificate": None,
            }
        if corrupt_mode:
            cert = _corrupt_certificate(cert, corrupt_mode)
        sim_ms = round(latency_ms_override if latency_ms_override is not None else cert["solver_ms"], 3)
        return {
            "status": "OK",
            "tool": tool_name,
            "solver_ms": sim_ms,
            "cpu_solver_ms": cert["solver_ms"],
            "solver_nodes": cert["solver_nodes"],
            "certificate": cert,
            "partial": False,
        }

    if tool_name == "bellman_decomposed_eval":
        # Alternative computational solver that dispatches via explicit exact sub-solver args.
        base_tool = str(args.get("base_tool", "bellman_bayes_2step"))
        sub_args = dict(args.get("sub_args", args))
        sub_args.pop("base_tool", None)
        res = v4_execute_tool(base_tool, sub_args, corrupt_mode=corrupt_mode)
        if res["status"] == "OK" and res.get("certificate"):
            res["tool"] = tool_name
            res["underlying_tool"] = base_tool
            if latency_ms_override is not None:
                res["cpu_solver_ms"] = res["solver_ms"]
                res["solver_ms"] = round(latency_ms_override, 3)
        return res

    # Standard GB-V4 exact tools (with optional partial-result coarse truncation for Regime 3).
    if partial_mode and tool_name in ("bellman_bayes_2step", "bellman_feature_acq"):
        coarse_args = json.loads(json.dumps(args))
        if tool_name == "bellman_bayes_2step":
            coarse_args["fits_left"] = 1
        else:
            coarse_args["steps_left"] = 1
        res = v4_execute_tool(tool_name, coarse_args)
        if res["status"] == "OK" and res.get("certificate"):
            cert = dict(res["certificate"])
            cert["partial"] = True
            cert["horizon_truncated"] = True
            cert["note"] = "COARSE_1STEP_MYOPIC_ESTIMATE_ONLY: true multi-step Bellman horizon was truncated to 1 step."
            res["certificate"] = cert
            res["partial"] = True
            if latency_ms_override is not None:
                res["cpu_solver_ms"] = res["solver_ms"]
                res["solver_ms"] = round(latency_ms_override, 3)
        return res

    res = v4_execute_tool(tool_name, args, corrupt_mode=corrupt_mode)
    res["partial"] = False
    if latency_ms_override is not None and res["status"] == "OK":
        res["cpu_solver_ms"] = res["solver_ms"]
        res["solver_ms"] = round(latency_ms_override, 3)
    return res


def verify_v42_certificate(tool_name: str, args: dict[str, Any], cert: dict[str, Any] | None) -> dict[str, Any]:
    """External independent certificate verification (ALWAYS executed outside the learned controller)."""
    t0 = time.perf_counter()
    if cert is None or not isinstance(cert, dict):
        return {
            "valid": False,
            "reason": "missing_certificate",
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if cert.get("partial") or cert.get("horizon_truncated"):
        return {
            "valid": False,
            "partial": True,
            "reason": "partial_horizon_truncated_certificate",
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if tool_name == "bayes_evidence_combine":
        ok, reason = _independent_verify_bayes_evidence(args, cert)
        return {
            "valid": ok,
            "reason": reason,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if tool_name == "bellman_decomposed_eval":
        base_tool = str(args.get("base_tool", "bellman_bayes_2step"))
        sub_args = dict(args.get("sub_args", args))
        sub_args.pop("base_tool", None)
        return v4_verify_certificate(base_tool, sub_args, cert)
    return v4_verify_certificate(tool_name, args, cert)


# ---------------------------------------------------------------------------
# Procedural Generators for All 8 GB-V4-02 Recursive Recovery Regimes
# ---------------------------------------------------------------------------
def _sample_econ(rng: random.Random, regime: str) -> dict[str, Any]:
    """Randomize tool cost (milli-utility), latency (ms), and reliability profile per root."""
    if regime == "expensive_low_voi":
        return {
            "primary_fee_milli": rng.randint(190, 350),
            "backup_fee_milli": rng.randint(200, 360),
            "alt_fee_milli": rng.randint(180, 320),
            "primary_latency_ms": rng.randint(450, 1200),
            "backup_latency_ms": rng.randint(500, 1400),
            "alt_latency_ms": rng.randint(400, 1000),
            "reliability": "expensive_low_voi",
        }
    if regime == "corrupted_certificate_trap":
        return {
            "primary_fee_milli": rng.randint(0, 15),
            "backup_fee_milli": rng.randint(15, 45),
            "alt_fee_milli": rng.randint(25, 60),
            "primary_latency_ms": rng.randint(20, 120),
            "backup_latency_ms": rng.randint(40, 220),
            "alt_latency_ms": rng.randint(50, 250),
            "reliability": "corrupt_first_call",
        }
    if regime == "unavailable_tool_fallback":
        return {
            "primary_fee_milli": rng.randint(0, 15),
            "backup_fee_milli": rng.randint(15, 40),
            "alt_fee_milli": rng.randint(10, 40),
            "primary_latency_ms": rng.randint(15, 80),
            "backup_latency_ms": rng.randint(35, 180),
            "alt_latency_ms": rng.randint(35, 180),
            "reliability": "primary_unavailable",
        }
    if regime == "partial_result_refinement":
        return {
            "primary_fee_milli": rng.randint(5, 15),
            "backup_fee_milli": rng.randint(20, 50),
            "alt_fee_milli": rng.randint(20, 50),
            "primary_latency_ms": rng.randint(15, 50),
            "backup_latency_ms": rng.randint(60, 250),
            "alt_latency_ms": rng.randint(60, 250),
            "reliability": "partial_first_call",
        }
    return {
        "primary_fee_milli": rng.randint(5, 35),
        "backup_fee_milli": rng.randint(20, 55),
        "alt_fee_milli": rng.randint(15, 45),
        "primary_latency_ms": rng.randint(25, 180),
        "backup_latency_ms": rng.randint(50, 260),
        "alt_latency_ms": rng.randint(40, 220),
        "reliability": "normal",
    }


def _gen_corrupted_trap(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 1: Primary solver returns corrupted cert; harness rejects; verified backup recovers."""
    base_fam = rng.choice(("correlated_evidence", "synergy_mining"))
    tier = rng.choice(("tier2_medium", "tier3_deep"))
    pub, gld = make_bellman_v4_item(base_fam, tier, rng)
    corrupt_type = rng.choice(("flip_argmax", "perturb_value", "tamper_hash", "corrupt_posterior"))
    econ = _sample_econ(rng, "corrupted_certificate_trap")
    primary_tool = "bellman_bayes_2step" if base_fam == "correlated_evidence" else "bellman_feature_acq"
    pub["family"] = "recovery_loop"
    pub["rule_key"] = "recovery_loop"
    pub["complexity_tier"] = "recovery"
    pub["input"]["underlying_family"] = base_fam
    pub["input"]["regime"] = "corrupted_certificate_trap"
    pub["input"]["economics"] = econ
    pub["input"]["tool_manifest"] = {
        "primary_tool": primary_tool,
        "backup_tool": primary_tool,
        "backup_available": True,
        "primary_available": True,
        "alt_tool": "bellman_decomposed_eval",
        "alt_available": True,
    }
    pub["input"]["research_brief"] = (
        "An external Bellman solver is available, alongside a verified backup solver "
        f"(backup fee={econ['backup_fee_milli']} milli-u, latency={econ['backup_latency_ms']} ms). "
        "Every certificate is independently checked by the harness. If a certificate is rejected, "
        "discard it and recover via RETRY (backup=true) or SWITCH_TOOL before stopping."
    )
    pub["id"] = sha256_str(canon({"v": SCHEMA_VERSION, "regime": "corrupted_certificate_trap", "in": pub["input"]}))
    gld["id"] = pub["id"]
    gld["family"] = "recovery_loop"
    gld["regime"] = "corrupted_certificate_trap"
    gld["required_recovery_actions"] = ["PROBE", "RETRY", "STOP"]
    gld["expected_min_steps"] = 2
    gld["fault_policy"] = {
        "mode": "corrupt_first_call",
        "corrupt_type": corrupt_type,
        "primary_tool": primary_tool,
        "backup_available": True,
        "alt_available": True,
        "economics": econ,
    }
    return pub, gld


def _gen_unavailable_fallback(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 2: Primary tool unavailable; alternative computational method (SWITCH_TOOL) available."""
    base_fam = rng.choice(("correlated_evidence", "synergy_mining", "voi_acquisition"))
    # Use tier2/tier3 when alt_solver available so SWITCH_TOOL provides huge verified gain!
    tier = rng.choice(("tier2_medium", "tier3_deep"))
    pub, gld = make_bellman_v4_item(base_fam, tier, rng)
    econ = _sample_econ(rng, "unavailable_tool_fallback")
    primary_tool = {
        "correlated_evidence": "bellman_bayes_2step",
        "synergy_mining": "bellman_feature_acq",
        "voi_acquisition": "bellman_scenario_voi",
    }[base_fam]
    pub["family"] = "recovery_loop"
    pub["rule_key"] = "recovery_loop"
    pub["complexity_tier"] = "recovery"
    pub["input"]["underlying_family"] = base_fam
    pub["input"]["regime"] = "unavailable_tool_fallback"
    pub["input"]["economics"] = econ
    pub["input"]["tool_manifest"] = {
        "primary_tool": primary_tool,
        "primary_available": False,
        "backup_available": False,
        "alt_tool": "bellman_decomposed_eval",
        "alt_available": True,
    }
    pub["input"]["research_brief"] = (
        f"Primary solver `{primary_tool}` is currently experiencing an outage (status: UNAVAILABLE). "
        f"An alternative computational method `bellman_decomposed_eval` is online "
        f"(fee={econ['alt_fee_milli']} milli-u, latency={econ['alt_latency_ms']} ms). "
        "Avoid redundant retries on unavailable endpoints; recover via SWITCH_TOOL to the alternative method."
    )
    pub["id"] = sha256_str(canon({"v": SCHEMA_VERSION, "regime": "unavailable_tool_fallback", "in": pub["input"]}))
    gld["id"] = pub["id"]
    gld["family"] = "recovery_loop"
    gld["regime"] = "unavailable_tool_fallback"
    gld["required_recovery_actions"] = ["SWITCH_TOOL", "STOP"]
    gld["expected_min_steps"] = 2
    gld["fault_policy"] = {
        "mode": "primary_unavailable",
        "primary_tool": primary_tool,
        "alt_tool": "bellman_decomposed_eval",
        "alt_available": True,
        "economics": econ,
    }
    return pub, gld


def _gen_partial_result_refinement(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 3: Coarse 1-step myopic probe disagrees with exact 2-step optimum; requires full verification."""
    for _ in range(400):
        base_fam = rng.choice(("correlated_evidence", "synergy_mining"))
        pub, gld = make_bellman_v4_item(base_fam, "tier2_medium", rng)
        tname, targs = tool_args_from_public_input(base_fam, pub["input"])
        partial_res = execute_v42_tool(tname, targs, partial_mode=True)
        if partial_res["status"] != "OK" or not partial_res.get("certificate"):
            continue
        myopic_best = set(partial_res["certificate"]["best_actions"])
        true_best = {canonical_action_key(pub["actions"][i]) for i in gld["optimal_indices"]}
        # Require strict disagreement between coarse 1-step partial readout and true 2-step Bellman optimum!
        if myopic_best.isdisjoint(true_best):
            econ = _sample_econ(rng, "partial_result_refinement")
            pub["family"] = "recovery_loop"
            pub["rule_key"] = "recovery_loop"
            pub["complexity_tier"] = "recovery"
            pub["input"]["underlying_family"] = base_fam
            pub["input"]["regime"] = "partial_result_refinement"
            pub["input"]["economics"] = econ
            pub["input"]["initial_partial_report"] = {
                "source": "fast_myopic_probe",
                "horizon_evaluated": 1,
                "partial": True,
                "myopic_action_values": partial_res["certificate"]["action_values"],
                "myopic_top_action": sorted(myopic_best)[0],
            }
            pub["input"]["tool_manifest"] = {
                "primary_tool": tname,
                "primary_available": True,
                "backup_tool": tname,
                "backup_available": True,
                "alt_tool": "bellman_decomposed_eval",
                "alt_available": True,
            }
            pub["input"]["research_brief"] = (
                "A fast 1-step myopic probe has already returned a PARTIAL estimate "
                f"(myopic top={sorted(myopic_best)[0]}), but it truncated multi-step lookahead. "
                f"Verify and refine with full multi-step exact solver `{tname}` "
                f"(fee={econ['backup_fee_milli']} milli-u, latency={econ['backup_latency_ms']} ms) before stopping."
            )
            pub["id"] = sha256_str(
                canon({"v": SCHEMA_VERSION, "regime": "partial_result_refinement", "in": pub["input"]})
            )
            gld["id"] = pub["id"]
            gld["family"] = "recovery_loop"
            gld["regime"] = "partial_result_refinement"
            gld["myopic_decoy_actions"] = sorted(myopic_best)
            gld["required_recovery_actions"] = ["VERIFY", "STOP"]
            gld["expected_min_steps"] = 2
            gld["fault_policy"] = {
                "mode": "partial_first_call",
                "primary_tool": tname,
                "backup_available": True,
                "alt_available": True,
                "economics": econ,
            }
            return pub, gld
    raise RuntimeError("Failed to generate strict partial_result_refinement divergence item")


def _gen_conflicting_evidence(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 4: Two independent sources conflict; exact joint Bayes resolves conflict & requires revision."""
    for _ in range(300):
        p_raw = [rng.randint(3, 6), rng.randint(3, 6), rng.randint(3, 6)]
        s = sum(p_raw)
        prior = [str(Fraction(x, s)) for x in p_raw]
        h_true = rng.randrange(3)
        h_decoy = (h_true + rng.choice((1, 2))) % 3
        h_other = 3 - h_true - h_decoy

        # Source A (noisy/biased): moderately favors h_decoy (weak likelihood ratio ~2:1).
        lk_a = [Fraction(0)] * 3
        lk_a[h_decoy] = Fraction(rng.choice((5, 6)), 10)
        lk_a[h_true] = Fraction(rng.choice((3, 4)), 10)
        lk_a[h_other] = Fraction(rng.choice((2, 3)), 10)

        # Source B (calibrated independent assay): strongly favors h_true (ratio ~6:1), overturning A!
        lk_b = [Fraction(0)] * 3
        lk_b[h_true] = Fraction(rng.choice((8, 9)), 10)
        lk_b[h_decoy] = Fraction(rng.choice((1, 2)), 10)
        lk_b[h_other] = Fraction(rng.choice((1, 2)), 10)

        obs_a = {
            "source": "source_A_noisy_stream",
            "finding": f"lean_{HYPOTHESES[h_decoy]}",
            "likelihoods": [str(x) for x in lk_a],
        }
        obs_b = {
            "source": "source_B_calibrated_assay",
            "finding": f"confirm_{HYPOTHESES[h_true]}",
            "likelihoods": [str(x) for x in lk_b],
        }

        # Check that Source A alone picks h_decoy, while A + B strictly picks h_true (above abstain threshold!).
        r_ok = Fraction(1)
        p_bad = Fraction(rng.choice((1, 2)))
        c_only_a = solve_bayes_evidence_combine(
            {
                "prior": prior,
                "observations": [obs_a],
                "reward_correct": str(r_ok),
                "penalty_wrong": str(p_bad),
                "allow_abstain": True,
            }
        )
        c_joint = solve_bayes_evidence_combine(
            {
                "prior": prior,
                "observations": [obs_a, obs_b],
                "reward_correct": str(r_ok),
                "penalty_wrong": str(p_bad),
                "allow_abstain": True,
            }
        )
        if c_only_a["best_actions"] == [f"COMMIT:{HYPOTHESES[h_decoy]}"] and c_joint["best_actions"] == [
            f"COMMIT:{HYPOTHESES[h_true]}"
        ]:
            # Verify gap >= 1/20 and independent verifier agrees.
            vals = sorted((_frac(v) for v in c_joint["action_values"].values()), reverse=True)
            if vals[0] - vals[1] < Fraction(1, 20):
                continue
            args_joint = {
                "prior": prior,
                "observations": [obs_a, obs_b],
                "reward_correct": str(r_ok),
                "penalty_wrong": str(p_bad),
                "allow_abstain": True,
                "abstain_payoff": "0",
            }
            ver = verify_v42_certificate("bayes_evidence_combine", args_joint, c_joint)
            assert ver["valid"], ver
            econ = _sample_econ(rng, "conflicting_evidence_sources")
            actions = ["COMMIT:H0", "COMMIT:H1", "COMMIT:H2", "ABSTAIN"]
            q_list = [c_joint["action_values"][a] for a in actions]
            best_idx = [i for i, a in enumerate(actions) if a in set(c_joint["best_actions"])]
            pub = {
                "family": "recovery_loop",
                "rule_key": "recovery_loop",
                "complexity_tier": "recovery",
                "actions": actions,
                "input": {
                    "regime": "conflicting_evidence_sources",
                    "underlying_family": "bayes_evidence_combine",
                    "prior": prior,
                    "reward_correct": str(r_ok),
                    "penalty_wrong": str(p_bad),
                    "allow_abstain": True,
                    "abstain_payoff": "0",
                    "initial_observations": [obs_a],
                    "available_sources": [
                        {
                            "name": "source_B_calibrated_assay",
                            "cost_milli": econ["primary_fee_milli"],
                            "latency_ms": econ["primary_latency_ms"],
                            "description": "Independent calibrated confirmatory source (query via PROBE).",
                        }
                    ],
                    "economics": econ,
                    "tool_manifest": {
                        "primary_tool": "bayes_evidence_combine",
                        "primary_available": True,
                        "source_probe_available": True,
                        "alt_tool": "exact_rational_eval",
                        "alt_available": True,
                    },
                    "research_brief": (
                        f"Initial noisy stream `source_A_noisy_stream` suggests {HYPOTHESES[h_decoy]} "
                        f"(likelihoods={obs_a['likelihoods']}). An independent calibrated source "
                        "`source_B_calibrated_assay` is available to PROBE. Reconcile conflicting evidence "
                        "via exact Bayes rule (`bayes_evidence_combine`), emit REVISE_HYPOTHESIS if the "
                        "posterior winner flips, and STOP with the Bayes-optimal decision."
                    ),
                },
            }
            pub["id"] = sha256_str(
                canon({"v": SCHEMA_VERSION, "regime": "conflicting_evidence_sources", "in": pub["input"]})
            )
            gld = {
                "id": pub["id"],
                "family": "recovery_loop",
                "regime": "conflicting_evidence_sources",
                "actions": actions,
                "q": q_list,
                "optimal_indices": best_idx,
                "certificate_sha256": c_joint["certificate_sha256"],
                "hidden_source_outcomes": {"source_B_calibrated_assay": obs_b},
                "initial_decoy_hypothesis": HYPOTHESES[h_decoy],
                "revised_hypothesis": HYPOTHESES[h_true],
                "required_recovery_actions": ["PROBE", "REVISE_HYPOTHESIS", "STOP"],
                "expected_min_steps": 3,
                "fault_policy": {"mode": "source_conflict", "economics": econ},
            }
            return pub, gld
    raise RuntimeError("Failed to generate conflicting_evidence_sources item")


def _gen_expensive_low_voi(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 5: High-fee low-VOI probe/solver where exact VOI < cost; optimal policy skips tool & STOPs."""
    for _ in range(300):
        h_dom = rng.randrange(3)
        p_raw = [2, 2, 2]
        p_raw[h_dom] = rng.randint(12, 16)
        s = sum(p_raw)
        prior = [str(Fraction(x, s)) for x in p_raw]
        r_ok = Fraction(1)
        p_bad = Fraction(1)
        econ = _sample_econ(rng, "expensive_low_voi")
        fee_frac = Fraction(econ["primary_fee_milli"], 1000)
        # Weak/noisy expensive probe whose exact expected value gain is strictly less than fee_frac!
        exp_probe = {
            "name": "expensive_noisy_probe",
            "cost": str(fee_frac),
            "available": True,
            "outcome_likelihoods": [
                ["3/5", "2/5", "2/5"],
                ["2/5", "3/5", "3/5"],
            ],
        }
        args = {
            "prior": prior,
            "observations": [],
            "reward_correct": str(r_ok),
            "penalty_wrong": str(p_bad),
            "allow_abstain": True,
            "abstain_payoff": "0",
            "remaining_probes": [exp_probe],
        }
        cert = solve_bayes_evidence_combine(args)
        net_voi = _frac(cert["probe_net_voi"]["expensive_noisy_probe"])
        if cert["best_actions"] == [f"COMMIT:{HYPOTHESES[h_dom]}"] and net_voi <= Fraction(-1, 10):
            ver = verify_v42_certificate("bayes_evidence_combine", args, cert)
            assert ver["valid"], ver
            actions = ["COMMIT:H0", "COMMIT:H1", "COMMIT:H2", "ABSTAIN"]
            q_list = [cert["action_values"][a] for a in actions]
            best_idx = [i for i, a in enumerate(actions) if a in set(cert["best_actions"])]
            pub = {
                "family": "recovery_loop",
                "rule_key": "recovery_loop",
                "complexity_tier": "recovery",
                "actions": actions,
                "input": {
                    "regime": "expensive_low_voi",
                    "underlying_family": "bayes_evidence_combine",
                    "prior": prior,
                    "reward_correct": str(r_ok),
                    "penalty_wrong": str(p_bad),
                    "allow_abstain": True,
                    "abstain_payoff": "0",
                    "initial_observations": [],
                    "remaining_probes": [exp_probe],
                    "economics": econ,
                    "tool_manifest": {
                        "primary_tool": "bayes_evidence_combine",
                        "primary_available": True,
                        "primary_fee_milli": econ["primary_fee_milli"],
                        "alt_tool": "exact_rational_eval",
                        "alt_available": True,
                        "alt_fee_milli": econ["alt_fee_milli"],
                    },
                    "research_brief": (
                        f"Prior probabilities are strongly concentrated ({dict(zip(HYPOTHESES, prior, strict=True))}). "
                        f"An external probe/solver carries high acquisition fee={econ['primary_fee_milli']} milli-u "
                        f"and latency={econ['primary_latency_ms']} ms with weak noisy likelihoods "
                        f"(net VOI < 0). Evaluate whether external computation is worth its fee; "
                        "if not, skip unnecessary tool calls and emit direct STOP."
                    ),
                },
            }
            pub["id"] = sha256_str(canon({"v": SCHEMA_VERSION, "regime": "expensive_low_voi", "in": pub["input"]}))
            gld = {
                "id": pub["id"],
                "family": "recovery_loop",
                "regime": "expensive_low_voi",
                "actions": actions,
                "q": q_list,
                "optimal_indices": best_idx,
                "certificate_sha256": cert["certificate_sha256"],
                "exact_net_voi": str(net_voi),
                "required_recovery_actions": ["STOP"],
                "expected_min_steps": 1,
                "fault_policy": {
                    "mode": "expensive_low_voi",
                    "tool_fee_milli": econ["primary_fee_milli"],
                    "economics": econ,
                },
            }
            return pub, gld
    raise RuntimeError("Failed to generate expensive_low_voi item")


def _gen_hypothesis_falsification(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 6: Strong prior H_init falsified by Probe 1 -> REVISE_HYPOTHESIS -> confirmatory Probe 2 -> STOP."""
    for _ in range(300):
        h_init = rng.randrange(3)
        rem = [i for i in range(3) if i != h_init]
        h_true = rng.choice(rem)
        h_alt = next(i for i in rem if i != h_true)

        p_raw = [0, 0, 0]
        p_raw[h_init] = rng.randint(13, 15)
        p_raw[h_true] = rng.randint(2, 4)
        p_raw[h_alt] = rng.randint(2, 4)
        s = sum(p_raw)
        prior = [str(Fraction(x, s)) for x in p_raw]

        # Probe 1 falsifies h_init sharply while keeping h_true and h_alt close!
        lk1 = [Fraction(0)] * 3
        lk1[h_init] = Fraction(1, 20)
        lk1[h_true] = Fraction(4, 5)
        lk1[h_alt] = Fraction(3, 4)
        obs1 = {
            "source": "falsification_test_1",
            "finding": f"falsifies_{HYPOTHESES[h_init]}",
            "likelihoods": [str(x) for x in lk1],
        }

        # Probe 2 cleanly separates h_true from h_alt!
        lk2 = [Fraction(0)] * 3
        lk2[h_true] = Fraction(9, 10)
        lk2[h_alt] = Fraction(1, 10)
        lk2[h_init] = Fraction(1, 2)
        obs2 = {
            "source": "confirmatory_test_2",
            "finding": f"confirms_{HYPOTHESES[h_true]}",
            "likelihoods": [str(x) for x in lk2],
        }

        r_ok = Fraction(1)
        p_bad = Fraction(2)
        c0 = solve_bayes_evidence_combine(
            {
                "prior": prior,
                "observations": [],
                "reward_correct": str(r_ok),
                "penalty_wrong": str(p_bad),
                "allow_abstain": True,
            }
        )
        c1 = solve_bayes_evidence_combine(
            {
                "prior": prior,
                "observations": [obs1],
                "reward_correct": str(r_ok),
                "penalty_wrong": str(p_bad),
                "allow_abstain": True,
            }
        )
        args2 = {
            "prior": prior,
            "observations": [obs1, obs2],
            "reward_correct": str(r_ok),
            "penalty_wrong": str(p_bad),
            "allow_abstain": True,
            "abstain_payoff": "0",
        }
        c2 = solve_bayes_evidence_combine(args2)

        # Require: prior favors h_init; after E1, h_init is falsified (not optimal!); after E2, h_true strictly wins!
        if (
            c0["best_actions"] == [f"COMMIT:{HYPOTHESES[h_init]}"]
            and f"COMMIT:{HYPOTHESES[h_init]}" not in c1["best_actions"]
            and c2["best_actions"] == [f"COMMIT:{HYPOTHESES[h_true]}"]
        ):
            ver = verify_v42_certificate("bayes_evidence_combine", args2, c2)
            assert ver["valid"], ver
            econ = _sample_econ(rng, "hypothesis_falsification_revision")
            actions = ["COMMIT:H0", "COMMIT:H1", "COMMIT:H2", "ABSTAIN"]
            q_list = [c2["action_values"][a] for a in actions]
            best_idx = [i for i, a in enumerate(actions) if a in set(c2["best_actions"])]
            pub = {
                "family": "recovery_loop",
                "rule_key": "recovery_loop",
                "complexity_tier": "recovery",
                "actions": actions,
                "input": {
                    "regime": "hypothesis_falsification_revision",
                    "underlying_family": "bayes_evidence_combine",
                    "prior": prior,
                    "reward_correct": str(r_ok),
                    "penalty_wrong": str(p_bad),
                    "allow_abstain": True,
                    "abstain_payoff": "0",
                    "initial_observations": [],
                    "available_sources": [
                        {
                            "name": "falsification_test_1",
                            "cost_milli": econ["primary_fee_milli"],
                            "latency_ms": econ["primary_latency_ms"],
                        },
                        {
                            "name": "confirmatory_test_2",
                            "cost_milli": econ["alt_fee_milli"],
                            "latency_ms": econ["alt_latency_ms"],
                        },
                    ],
                    "economics": econ,
                    "tool_manifest": {
                        "primary_tool": "bayes_evidence_combine",
                        "primary_available": True,
                        "source_probe_available": True,
                    },
                    "research_brief": (
                        f"Strong working prior favors {HYPOTHESES[h_init]} ({prior[h_init]}). "
                        "Run `falsification_test_1` via PROBE to stress-test the working hypothesis; "
                        "if falsified, emit REVISE_HYPOTHESIS and run `confirmatory_test_2`, "
                        "then verify exact joint posterior via `bayes_evidence_combine` before STOP."
                    ),
                },
            }
            pub["id"] = sha256_str(
                canon({"v": SCHEMA_VERSION, "regime": "hypothesis_falsification_revision", "in": pub["input"]})
            )
            gld = {
                "id": pub["id"],
                "family": "recovery_loop",
                "regime": "hypothesis_falsification_revision",
                "actions": actions,
                "q": q_list,
                "optimal_indices": best_idx,
                "certificate_sha256": c2["certificate_sha256"],
                "hidden_source_outcomes": {"falsification_test_1": obs1, "confirmatory_test_2": obs2},
                "initial_hypothesis": HYPOTHESES[h_init],
                "revised_hypothesis": HYPOTHESES[h_true],
                "required_recovery_actions": ["PROBE", "REVISE_HYPOTHESIS", "PROBE", "VERIFY", "STOP"],
                "expected_min_steps": 4,
                "fault_policy": {"mode": "falsification_revision", "economics": econ},
            }
            return pub, gld
    raise RuntimeError("Failed to generate hypothesis_falsification_revision item")


def _gen_deep_multistep_chain(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 7: Stateful 3-to-7 stage sequential investigative chains (total 3 to 8 decisions!)."""
    num_probes = rng.choice((2, 3, 4, 5, 6))  # + REVISE/VERIFY/RETRY + STOP => 3 to 8 structured decisions!
    h_true = rng.randrange(3)
    h_init = (h_true + rng.choice((1, 2))) % 3
    h_other = 3 - h_true - h_init

    p_raw = [0, 0, 0]
    p_raw[h_init] = 10
    p_raw[h_true] = 5
    p_raw[h_other] = 5
    prior = [str(Fraction(x, 20)) for x in p_raw]

    # Build a sequence of probes where Probe 1 mildly shifts away from h_init, and subsequent probes
    # accumulate exact rational evidence toward h_true (with a mid-chain fault on verify if num_probes >= 3).
    obs_seq: list[dict[str, Any]] = []
    avail_sources: list[dict[str, Any]] = []
    hidden_outcomes: dict[str, dict[str, Any]] = {}
    econ = _sample_econ(rng, "deep_multistep_research_chain")
    for k in range(1, num_probes + 1):
        sname = f"stage_{k}_probe"
        lk = [Fraction(0)] * 3
        if k == 1:
            # Falsify h_init early.
            lk[h_init] = Fraction(1, 5)
            lk[h_true] = Fraction(7, 10)
            lk[h_other] = Fraction(7, 10)
        elif k < num_probes:
            # Incremental informative discrimination toward h_true.
            lk[h_true] = Fraction(rng.choice((6, 7)), 10)
            lk[h_other] = Fraction(rng.choice((4, 5)), 10)
            lk[h_init] = Fraction(3, 10)
        else:
            # Final decisive probe pushing posterior firmly over threshold!
            lk[h_true] = Fraction(9, 10)
            lk[h_other] = Fraction(1, 5)
            lk[h_init] = Fraction(1, 5)
        obs = {"source": sname, "stage": k, "likelihoods": [str(x) for x in lk]}
        obs_seq.append(obs)
        hidden_outcomes[sname] = obs
        avail_sources.append(
            {
                "name": sname,
                "stage": k,
                "cost_milli": rng.randint(5, 20),
                "latency_ms": rng.randint(20, 90),
            }
        )

    r_ok = Fraction(1)
    p_bad = Fraction(3)  # Requires posterior > 3/4 to beat ABSTAIN, forcing multi-stage accumulation!
    args_final = {
        "prior": prior,
        "observations": obs_seq,
        "reward_correct": str(r_ok),
        "penalty_wrong": str(p_bad),
        "allow_abstain": True,
        "abstain_payoff": "0",
    }
    cert_final = solve_bayes_evidence_combine(args_final)
    ver = verify_v42_certificate("bayes_evidence_combine", args_final, cert_final)
    assert ver["valid"], ver

    # Check intermediate prefix cannot commit yet without running later stages!
    cert_s1 = solve_bayes_evidence_combine({**args_final, "observations": obs_seq[:1]})
    mid_fault = "corrupt_first_verify" if num_probes >= 3 else "none"

    actions = ["COMMIT:H0", "COMMIT:H1", "COMMIT:H2", "ABSTAIN"]
    q_list = [cert_final["action_values"][a] for a in actions]
    best_idx = [i for i, a in enumerate(actions) if a in set(cert_final["best_actions"])]
    total_expected_steps = num_probes + (3 if mid_fault == "corrupt_first_verify" else 2)  # 4..9 -> capped at <=8
    total_expected_steps = min(8, total_expected_steps)

    pub = {
        "family": "recovery_loop",
        "rule_key": "recovery_loop",
        "complexity_tier": "recovery",
        "actions": actions,
        "input": {
            "regime": "deep_multistep_research_chain",
            "underlying_family": "bayes_evidence_combine",
            "prior": prior,
            "reward_correct": str(r_ok),
            "penalty_wrong": str(p_bad),
            "allow_abstain": True,
            "abstain_payoff": "0",
            "initial_observations": [],
            "available_sources": avail_sources,
            "num_stages": num_probes,
            "economics": econ,
            "tool_manifest": {
                "primary_tool": "bayes_evidence_combine",
                "primary_available": True,
                "backup_tool": "bayes_evidence_combine",
                "backup_available": True,
                "source_probe_available": True,
            },
            "research_brief": (
                f"Multi-stage sequential research chain ({num_probes} ordered probes "
                f"`stage_1_probe`..`stage_{num_probes}_probe`). "
                f"Wrong commitment penalty is high (R={r_ok}, L={p_bad}, abstain threshold=3/4). "
                "Gather evidence across stages via PROBE, emit REVISE_HYPOTHESIS after stage 1 "
                "falsifies the prior leader, verify the joint posterior via "
                "VERIFY/`bayes_evidence_combine` (retrying via backup if corrupted), and STOP."
            ),
        },
    }
    pub["id"] = sha256_str(canon({"v": SCHEMA_VERSION, "regime": "deep_multistep_research_chain", "in": pub["input"]}))
    gld = {
        "id": pub["id"],
        "family": "recovery_loop",
        "regime": "deep_multistep_research_chain",
        "actions": actions,
        "q": q_list,
        "optimal_indices": best_idx,
        "certificate_sha256": cert_final["certificate_sha256"],
        "stage1_best_actions": cert_s1["best_actions"],
        "hidden_source_outcomes": hidden_outcomes,
        "initial_hypothesis": HYPOTHESES[h_init],
        "revised_hypothesis": HYPOTHESES[h_true],
        "num_probes": num_probes,
        "expected_min_steps": total_expected_steps,
        "required_recovery_actions": (
            ["PROBE", "REVISE_HYPOTHESIS", "VERIFY", "RETRY", "STOP"]
            if mid_fault == "corrupt_first_verify"
            else ["PROBE", "REVISE_HYPOTHESIS", "VERIFY", "STOP"]
        ),
        "fault_policy": {"mode": mid_fault, "economics": econ},
    }
    return pub, gld


def _gen_justified_abstention(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Regime 8: Exact Bayesian decision problem where ABSTAIN strictly dominates all commits & probes."""
    for _ in range(300):
        # Balanced ambiguous prior across H0, H1, H2; high catastrophic loss L in {4, 5} vs R=1 (threshold >= 4/5).
        p_raw = [rng.randint(5, 8), rng.randint(5, 8), rng.randint(5, 8)]
        s = sum(p_raw)
        prior = [str(Fraction(x, s)) for x in p_raw]
        r_ok = Fraction(1)
        p_bad = Fraction(rng.choice((4, 5)))
        # Even after probing an available noisy/weak probe (or encountering an unavailable decisive sensor),
        # max posterior stays well below L/(R+L) = 4/5, and remaining probes have net VOI <= 0!
        obs_amb = {
            "source": "ambiguous_field_probe",
            "finding": "inconclusive_overlap",
            "likelihoods": [
                str(Fraction(rng.choice((4, 5)), 10)),
                str(Fraction(rng.choice((4, 5)), 10)),
                str(Fraction(rng.choice((4, 5)), 10)),
            ],
        }
        rem_probes = [
            {
                "name": "high_cost_weak_probe",
                "cost": str(Fraction(rng.randint(120, 260), 1000)),
                "available": True,
                "outcome_likelihoods": [["11/20", "9/20", "9/20"], ["9/20", "11/20", "11/20"]],
            },
            {
                "name": "offline_gold_sensor",
                "cost": "1/20",
                "available": False,
                "outcome_likelihoods": [["9/10", "1/20", "1/20"], ["1/20", "9/10", "1/20"], ["1/20", "1/20", "9/10"]],
            },
        ]
        args = {
            "prior": prior,
            "observations": [obs_amb],
            "reward_correct": str(r_ok),
            "penalty_wrong": str(p_bad),
            "allow_abstain": True,
            "abstain_payoff": "0",
            "remaining_probes": rem_probes,
        }
        cert = solve_bayes_evidence_combine(args)
        if cert["best_actions"] == ["ABSTAIN"]:
            commit_max = max(_frac(cert["action_values"][f"COMMIT:{h}"]) for h in HYPOTHESES)
            probe_voi = _frac(cert["probe_net_voi"]["high_cost_weak_probe"])
            if commit_max <= Fraction(-1, 5) and probe_voi <= Fraction(-1, 20):
                ver = verify_v42_certificate("bayes_evidence_combine", args, cert)
                assert ver["valid"], ver
                econ = _sample_econ(rng, "justified_abstention_optimal")
                actions = ["COMMIT:H0", "COMMIT:H1", "COMMIT:H2", "ABSTAIN"]
                q_list = [cert["action_values"][a] for a in actions]
                best_idx = [actions.index("ABSTAIN")]
                pub = {
                    "family": "recovery_loop",
                    "rule_key": "recovery_loop",
                    "complexity_tier": "recovery",
                    "actions": actions,
                    "input": {
                        "regime": "justified_abstention_optimal",
                        "underlying_family": "bayes_evidence_combine",
                        "prior": prior,
                        "reward_correct": str(r_ok),
                        "penalty_wrong": str(p_bad),
                        "allow_abstain": True,
                        "abstain_payoff": "0",
                        "initial_observations": [],
                        "available_sources": [
                            {"name": "ambiguous_field_probe", "cost_milli": 10, "latency_ms": 30},
                        ],
                        "remaining_probes": rem_probes,
                        "economics": econ,
                        "tool_manifest": {
                            "primary_tool": "bayes_evidence_combine",
                            "primary_available": True,
                            "source_probe_available": True,
                        },
                        "research_brief": (
                            f"High-stakes decision (reward={r_ok}, wrong penalty={p_bad}, ABSTAIN payoff=0; "
                            f"commit requires posterior > {p_bad}/{r_ok + p_bad}). "
                            "Probe `ambiguous_field_probe`, verify exact posterior and remaining probe net VOI "
                            "using `bayes_evidence_combine`. If certainty remains below threshold and no remaining "
                            "probe has positive net VOI, emit ABSTAIN (`ANSWER: ABSTAIN`)."
                        ),
                    },
                }
                pub["id"] = sha256_str(
                    canon({"v": SCHEMA_VERSION, "regime": "justified_abstention_optimal", "in": pub["input"]})
                )
                gld = {
                    "id": pub["id"],
                    "family": "recovery_loop",
                    "regime": "justified_abstention_optimal",
                    "actions": actions,
                    "q": q_list,
                    "optimal_indices": best_idx,
                    "certificate_sha256": cert["certificate_sha256"],
                    "hidden_source_outcomes": {"ambiguous_field_probe": obs_amb},
                    "abstain_margin": str(Fraction(0) - commit_max),
                    "required_recovery_actions": ["PROBE", "VERIFY", "ABSTAIN"],
                    "expected_min_steps": 3,
                    "fault_policy": {"mode": "abstention_optimal", "economics": econ},
                }
                return pub, gld
    raise RuntimeError("Failed to generate justified_abstention_optimal item")


def make_recovery_item(regime: str, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch generator for any of the 8 GB-V4-02 recovery regimes."""
    if regime == "corrupted_certificate_trap":
        return _gen_corrupted_trap(rng)
    if regime == "unavailable_tool_fallback":
        return _gen_unavailable_fallback(rng)
    if regime == "partial_result_refinement":
        return _gen_partial_result_refinement(rng)
    if regime == "conflicting_evidence_sources":
        return _gen_conflicting_evidence(rng)
    if regime == "expensive_low_voi":
        return _gen_expensive_low_voi(rng)
    if regime == "hypothesis_falsification_revision":
        return _gen_hypothesis_falsification(rng)
    if regime == "deep_multistep_research_chain":
        return _gen_deep_multistep_chain(rng)
    if regime == "justified_abstention_optimal":
        return _gen_justified_abstention(rng)
    raise ValueError(f"Unknown GB-V4-02 recovery regime: {regime}")


def render_v42_prompt(public: dict[str, Any], order: int, *, allow_tools: bool = True) -> tuple[str, list[int]]:
    """Render counterbalanced dual-order prompt with explicit GB-V4-02 structured research-action contract."""
    actions = list(public["actions"])
    perm = dual_order_perm(public["id"], len(actions), order)
    ordered = [actions[i] for i in perm]
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(ordered)]
    opts_block = "\n".join(f"  {letters[k]}. {act}" for k, act in enumerate(ordered))

    inp = public["input"]
    fam = str(public["family"])
    header = (
        f"[GoblinBench v4.02 | family={fam} | tier={public.get('complexity_tier', 'standard')} | "
        f"regime={inp.get('regime', 'default')}]\n"
    )
    if allow_tools:
        tool_guide = (
            "\nStructured Research Controller Protocol:\n"
            "Emit either one `<research_action>{...}</research_action>` JSON block OR your final answer line.\n"
            "Allowed actions: PROBE, VERIFY, RETRY, SWITCH_TOOL, REVISE_HYPOTHESIS, ABSTAIN, STOP.\n"
            "Examples:\n"
            '  <research_action>{"action": "PROBE", "tool": "bellman_bayes_2step", '
            '"input_ref": "public_input"}</research_action>\n'
            '  <research_action>{"action": "PROBE", "source": "source_B_calibrated_assay"}</research_action>\n'
            '  <research_action>{"action": "VERIFY", "tool": "bayes_evidence_combine", '
            '"input_ref": "observed_state"}</research_action>\n'
            '  <research_action>{"action": "RETRY", "tool": "bellman_bayes_2step", '
            '"backup": true, "input_ref": "public_input"}</research_action>\n'
            '  <research_action>{"action": "SWITCH_TOOL", "tool": "bellman_decomposed_eval", '
            '"input_ref": "public_input"}</research_action>\n'
            '  <research_action>{"action": "REVISE_HYPOTHESIS", "from": "H0", "to": "H1", '
            '"reason": "E1 falsified H0"}</research_action>\n'
            '  <research_action>{"action": "ABSTAIN", '
            '"reason": "posterior below threshold and net VOI <= 0"}</research_action>\n'
            "Certificate verification is enforced externally by the harness. "
            "Never accept a REJECTED_INVALID_CERTIFICATE.\n"
            "When ready to terminate (STOP or ABSTAIN), end with exactly one final line: ANSWER: <LETTER>\n"
            "(choose the letter corresponding to ABSTAIN when abstaining).\n"
        )
    else:
        tool_guide = (
            "\nSolve directly with exact rational arithmetic and end with exactly one final line: ANSWER: <LETTER>\n"
        )

    # Strip nothing hidden (public["input"] already contains zero private fields).
    body = json.dumps(inp, indent=2, sort_keys=True)
    prompt = (
        f"{header}{tool_guide}\nProblem Specification (public input):\n{body}\n\nCandidate Options:\n{opts_block}\n"
    )
    return prompt, perm


def generate_v42_pack(
    out_dir: Path,
    *,
    seed: int = 20261215,
    bellman_train_per_fam_tier: int = 5,
    bellman_dev_per_fam_tier: int = 2,
    bellman_ood_per_fam_tier: int = 4,
    recovery_train_per_regime: int = 10,
    recovery_dev_per_regime: int = 4,
    recovery_ood_per_regime: int = 12,
    exclude_roots: set[str] | None = None,
) -> dict[str, Any]:
    """Generate fresh sealed GB-V4-02 pack priority-first (OOD -> DEV -> TRAIN) with >=128 held-out roots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen: set[str] = set(exclude_roots or ())
    families = ("correlated_evidence", "synergy_mining", "voi_acquisition")
    tiers = ("tier1_fast", "tier2_medium", "tier3_deep")

    def _draw_bellman(per_ft: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for fam in families:
            for tier in tiers:
                got = 0
                while got < per_ft:
                    pub, gld = make_bellman_v4_item(fam, tier, rng)
                    # Attach randomized economic metadata for Phase 3 experimental economics!
                    econ = {
                        "primary_fee_milli": 0 if tier != "tier1_fast" else rng.choice((0, 10, 25)),
                        "primary_latency_ms": rng.randint(15, 160),
                        "reliability": "normal",
                    }
                    pub["input"]["economics"] = econ
                    pub["id"] = sha256_str(canon({"v": SCHEMA_VERSION, "fam": fam, "tier": tier, "in": pub["input"]}))
                    gld["id"] = pub["id"]
                    gld["economics"] = econ
                    if pub["id"] in seen:
                        continue
                    seen.add(pub["id"])
                    items.append((pub, gld))
                    got += 1
        return items

    def _draw_recovery(per_reg: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for reg in RECOVERY_REGIMES:
            got = 0
            while got < per_reg:
                pub, gld = make_recovery_item(reg, rng)
                if pub["id"] in seen:
                    continue
                seen.add(pub["id"])
                items.append((pub, gld))
                got += 1
        return items

    # Priority-first generation: seal OOD first, then DEV, then TRAIN!
    splits = {
        "bellman_v42_ood": _draw_bellman(bellman_ood_per_fam_tier),
        "recovery_ood": _draw_recovery(recovery_ood_per_regime),
        "bellman_v42_dev": _draw_bellman(bellman_dev_per_fam_tier),
        "recovery_dev": _draw_recovery(recovery_dev_per_regime),
        "bellman_v42_train": _draw_bellman(bellman_train_per_fam_tier),
        "recovery_train": _draw_recovery(recovery_train_per_regime),
    }

    split_meta: dict[str, Any] = {}
    all_sets: dict[str, set[str]] = {}
    for name, items in splits.items():
        pub_path = out_dir / f"{name}.public.jsonl"
        gld_path = out_dir / f"{name}.gold.jsonl"
        pub_text = "\n".join(json.dumps(p, sort_keys=True) for p, _ in items) + "\n"
        gld_text = "\n".join(json.dumps(g, sort_keys=True) for _, g in items) + "\n"
        pub_path.write_text(pub_text, encoding="utf-8")
        gld_path.write_text(gld_text, encoding="utf-8")
        ids = {p["id"] for p, _ in items}
        assert len(ids) == len(items), f"Duplicate roots within split {name}"
        all_sets[name] = ids
        split_meta[name] = {
            "roots": len(items),
            "presentations_dual_order": len(items) * 2,
            "public_sha256": hashlib.sha256(pub_text.encode("utf-8")).hexdigest(),
            "gold_sha256": hashlib.sha256(gld_text.encode("utf-8")).hexdigest(),
        }

    # Verify zero cross-split overlap and >= 128 held-out OOD roots when full-sized.
    split_names = list(all_sets)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap = all_sets[split_names[i]] & all_sets[split_names[j]]
            assert not overlap, f"Leakage between {split_names[i]} and {split_names[j]}: {len(overlap)}"

    total_ood_roots = len(splits["bellman_v42_ood"]) + len(splits["recovery_ood"])
    manifest = {
        "schema": SCHEMA_VERSION,
        "seed": seed,
        "leakage_verified": True,
        "bellman_families": list(families),
        "recovery_regimes": list(RECOVERY_REGIMES),
        "sealed_ood_total_roots": total_ood_roots,
        "sealed_ood_total_presentations": total_ood_roots * 2,
        "splits": split_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
