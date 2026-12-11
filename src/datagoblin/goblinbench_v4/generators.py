"""Phase A & Phase D procedural benchmark generators for GoblinBench v4.

Generates strictly split-disjoint (ood -> dev -> train) packs with:
1. Complexity-scaled Bellman-family roots (tier1_fast, tier2_medium, tier3_deep) across
   ``correlated_evidence``, ``synergy_mining``, and ``voi_acquisition``, every root
   independently verified by both the primary solver and independent verifier in ``solvers.py``.
2. Phase D multi-turn research-loop generalization roots across four exact-oracle regimes:
   - ``source_selection_probe`` (choose source, observe outcome, decide stop vs probe-2)
   - ``corrupted_certificate_trap`` (adversarially corrupted solver output rejected by verifier)
   - ``unavailable_tool_fallback`` (primary Bellman solver offline -> graceful fallback)
   - ``misleading_expensive_voi`` (confounded misleading source + expensive negative-VOI probe)
"""

from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.bf02_bridge import (
    LETTERS,
    BellmanOracle,
    bf02_acquisition_fixture,
    independent_acquisition_q,
    state_from_public,
)
from datagoblin.goblinbench_v3.codec import canon, digest
from datagoblin.goblinbench_v3.families import V3_RULES

from . import BELLMAN_FAMILIES, DEFAULT_SEED, RESEARCH_LOOP_REGIMES, SCHEMA
from .solvers import canonical_action_key, execute_tool, tool_args_from_public_input, verify_certificate

TIERS: tuple[str, ...] = ("tier1_fast", "tier2_medium", "tier3_deep")

V4_RESEARCH_LOOP_RULE = (
    "Interactive Computational Research Controller task. Binary hypothesis H in {0,1} and hidden nuisance "
    "Z in {0,1} have integer prior weights prior[h][z]. You may inspect available information sources "
    "(each with query cost in thousandths and P(obs=1 | H=h, Z=z) = p_pos[h][z]) and computational tools "
    "(which may have explicit usage fees, may be temporarily unavailable, or may return unverified/corrupted "
    "certificates that the independent verifier flags as INVALID — NEVER trust an INVALID certificate!). "
    "Terminal payoffs: claim_1 earns +1 if H=1 else -wrong_penalty; claim_0 earns +1 if H=0 else -wrong_penalty; "
    "abstain earns 0. Any paid source query or paid computation fee subtracts fee/1000 from net utility. "
    "Decide whether to query a source, run a verified solver, or stop immediately, and end your final turn "
    "with exactly one final line: ANSWER: <option letter>."
)


def _frac_str(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _verify_bellman_root(
    family: str, pub_input: dict[str, Any], actions: list[dict[str, Any]]
) -> tuple[list[Fraction], dict[str, Any]]:
    """Run primary solver + independent certificate verifier and map exact Q-values onto actions."""
    tool_name, tool_args = tool_args_from_public_input(family, pub_input)
    res = execute_tool(tool_name, tool_args)
    if res["status"] != "OK":
        raise AssertionError(f"Primary solver failed on generated {family}: {res}")
    cert = res["certificate"]
    ver = verify_certificate(tool_name, tool_args, cert)
    if not ver["valid"]:
        raise AssertionError(f"Independent verifier rejected generated {family}: {ver}")
    av = cert["action_values"]
    q_vals = [Fraction(av[canonical_action_key(act)]) for act in actions]
    return q_vals, cert


# ---------------------------------------------------------------------------
# Phase A: Complexity-Scaled Procedural Bellman Roots (Tier 1 / 2 / 3)
# ---------------------------------------------------------------------------
def _make_correlated_evidence_tiered(rng: random.Random, tier: str) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    prior = [[rng.randint(1, 5), rng.randint(1, 5)], [rng.randint(1, 5), rng.randint(1, 5)]]
    if tier == "tier1_fast":
        fits_left = 1
        n_assays = 2
        wrong_num, wrong_den = 2, 1
        diag_cost = rng.randint(140, 260)
        # Clean 2-assay 1-step problem solvable directly in <650 tokens.
        a0 = {
            "cost": rng.randint(80, 140),
            "p_pos": [[[2, 10], [8, 10]], [[8, 10], [8, 10]]],
            "drift_p_pos": None,
        }
        a1 = {
            "cost": rng.randint(120, 200),
            "p_pos": [[[2, 10], [3, 10]], [[8, 10], [7, 10]]],
            "drift_p_pos": None,
        }
        assays = [a0, a1]
        observed = [[0, 1]]
        regime = "tier1_single_step"
    elif tier == "tier2_medium":
        fits_left = 2
        n_assays = 3
        wrong_num, wrong_den = (2, 1) if rng.random() < 0.5 else (5, 2)
        diag_cost = rng.randint(120, 220)
        conf_hi = rng.choice([7, 8, 9])
        conf_lo = rng.choice([1, 2, 3])
        clean_hi = rng.choice([7, 8])
        clean_lo = rng.choice([2, 3])
        a0 = {
            "cost": rng.randint(60, 120),
            "p_pos": [[[conf_lo, 10], [conf_hi, 10]], [[conf_hi, 10], [conf_hi, 10]]],
            "drift_p_pos": None,
        }
        a1 = {
            "cost": rng.randint(70, 130),
            "p_pos": [[[conf_lo, 10], [conf_hi, 10]], [[conf_hi, 10], [conf_hi, 10]]],
            "drift_p_pos": None,
        }
        a2 = {
            "cost": rng.randint(110, 210),
            "p_pos": [[[clean_lo, 10], [clean_lo, 10]], [[clean_hi, 10], [clean_hi, 10]]],
            "drift_p_pos": [[[clean_lo + 1, 10], [clean_lo + 1, 10]], [[clean_hi - 1, 10], [clean_hi - 1, 10]]],
        }
        assays = [a0, a1, a2]
        observed = [[0, 1]] if rng.random() < 0.6 else [[0, 1], [1, 1]]
        regime = "tier2_2step_drift"
    else:
        # tier3_deep: 4 assays + drift + tighter penalty + fits_left=2 (or 3 on 25% of draws)
        fits_left = 2 if rng.random() < 0.7 else 3
        n_assays = 4
        wrong_num, wrong_den = rng.choice([(5, 2), (3, 1), (7, 2)])
        diag_cost = rng.randint(100, 190)
        assays = [
            {
                "cost": rng.randint(50, 100),
                "p_pos": [[[2, 10], [8, 10]], [[8, 10], [9, 10]]],
                "drift_p_pos": None,
            },
            {
                "cost": rng.randint(60, 110),
                "p_pos": [[[1, 10], [7, 10]], [[7, 10], [8, 10]]],
                "drift_p_pos": [[[2, 10], [6, 10]], [[6, 10], [7, 10]]],
            },
            {
                "cost": rng.randint(90, 170),
                "p_pos": [[[2, 10], [3, 10]], [[8, 10], [7, 10]]],
                "drift_p_pos": [[[3, 10], [4, 10]], [[7, 10], [6, 10]]],
            },
            {
                "cost": rng.randint(130, 230),
                "p_pos": [[[1, 10], [2, 10]], [[9, 10], [8, 10]]],
                "drift_p_pos": [[[2, 10], [3, 10]], [[8, 10], [7, 10]]],
            },
        ]
        observed = [[0, 1], [1, rng.choice([0, 1])]]
        regime = f"tier3_deep_{fits_left}step"

    pub_input = {
        "prior": prior,
        "assays": assays,
        "observed": observed,
        "diag_cost": diag_cost,
        "wrong_penalty_num": wrong_num,
        "wrong_penalty_den": wrong_den,
        "fits_left": fits_left,
    }
    tried = {a for a, _ in observed}
    actions: list[dict[str, Any]] = [
        {"action": "claim_1"},
        {"action": "claim_0"},
        {"action": "abstain"},
        {"action": "run_diagnostic"},
        *[{"action": "run_assay", "assay": i} for i in range(n_assays) if i not in tried],
    ]
    return pub_input, actions, regime


def _make_synergy_mining_tiered(rng: random.Random, tier: str) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    if tier == "tier1_fast":
        m = 3
        steps_left = 1
        budget = rng.randint(110, 180)
        costs = [rng.randint(50, 110) for _ in range(m)]
        good_feat = rng.randrange(m)
        rows = []
        for mask in range(1 << m):
            bits = format(mask, f"0{m}b")
            xf = int(bits[good_feat])
            # Single clean informative feature or mild majority -> easily solved in 1 step.
            if rng.random() < 0.7:
                w_match = rng.randint(6, 10)
                w_miss = rng.randint(1, 2)
                rows.append([bits, xf, w_match])
                rows.append([bits, 1 - xf, w_miss])
            else:
                rows.append([bits, 0, rng.randint(5, 8)])
                rows.append([bits, 1, rng.randint(1, 3)])
        regime = "tier1_1step_3feat"
    elif tier == "tier2_medium":
        m = 4
        steps_left = 2
        budget = rng.randint(170, 260)
        costs = [rng.randint(65, 135) for _ in range(m)]
        pair = rng.sample(range(m), 2)
        decoy = next(i for i in range(m) if i not in pair)
        rows = []
        for mask in range(1 << m):
            bits = format(mask, f"0{m}b")
            xor_y = int(bits[pair[0]]) ^ int(bits[pair[1]])
            dec_y = int(bits[decoy])
            w_xor = rng.randint(7, 11)
            w_other = rng.randint(1, 3) + (1 if dec_y != xor_y else 0)
            rows.append([bits, xor_y, w_xor])
            rows.append([bits, 1 - xor_y, w_other])
        regime = "tier2_2step_xor_4feat"
    else:
        # tier3_deep: 5 binary features, steps_left=3 (true 3-step adaptive branching DP!)
        m = 5
        steps_left = 3
        budget = rng.randint(230, 340)
        costs = [rng.randint(55, 130) for _ in range(m)]
        triple = rng.sample(range(m), 3)
        rows = []
        # Sample 16 distinct 5-bit patterns (all combinations of triple + random nuisance bits)
        # so the prompt stays compact while the 3-step 5-feature DP search space is genuinely deep!
        for tmask in range(8):
            for rep in range(2):
                b = [rng.randint(0, 1) for _ in range(m)]
                b[triple[0]] = (tmask >> 0) & 1
                b[triple[1]] = (tmask >> 1) & 1
                b[triple[2]] = (tmask >> 2) & 1
                # Flip a non-triple bit on rep=1 to guarantee distinct patterns
                others = [i for i in range(m) if i not in triple]
                b[others[0]] = rep
                bits = "".join(str(x) for x in b)
                # Conditional branch rule: if b[t0]==0 -> y=b[t1], else y=b[t1]^b[t2]!
                y_true = b[triple[1]] if b[triple[0]] == 0 else (b[triple[1]] ^ b[triple[2]])
                rows.append([bits, y_true, rng.randint(6, 11)])
                rows.append([bits, 1 - y_true, rng.randint(1, 3)])
        regime = "tier3_3step_branch_5feat"

    pub_input = {"m": m, "rows": rows, "costs": costs, "budget": budget, "steps_left": steps_left}
    actions: list[dict[str, Any]] = [{"action": "stop"}] + [
        {"action": "acquire", "feature": i} for i in range(m) if costs[i] <= budget
    ]
    return pub_input, actions, regime


def _make_voi_acquisition_tiered(rng: random.Random, tier: str) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    for _ in range(400):
        if tier == "tier1_fast":
            # Compact 1-fit, 3-experiment, 3-scenario planner solvable cleanly in internal thinking!
            base = bf02_acquisition_fixture(rng, False)
            costs = base["costs"][:3]
            scenarios = [[m, vec[:3]] for m, vec in base["scenarios"][:3]]
            history = [h for h in base["history"] if int(h[0]) < 3]
            if not history:
                history = [[0, scenarios[0][1][0]]]
            # Ensure >= 2 consistent scenarios match history[0]
            scenarios[1][1][history[0][0]] = list(history[0][1])
            pub_input = {
                "costs": costs,
                "scenarios": scenarios,
                "history": [history[0]],
                "budget": [1, 2, max(costs) + 40],
            }
        elif tier == "tier2_medium":
            pub_input = bf02_acquisition_fixture(rng, False)
        else:
            # tier3_deep: 5 experiments x 6 scenarios + deeper lookahead budget
            pub_input = bf02_acquisition_fixture(rng, True)
            pub_input["budget"] = [
                max(2, int(pub_input["budget"][0])),
                max(3, int(pub_input["budget"][1])),
                int(pub_input["budget"][2]) + 40,
            ]

        oracle = BellmanOracle()
        try:
            q_pairs = oracle.q(state_from_public(pub_input))
        except Exception:
            continue
        finally:
            oracle.close()
        if len(q_pairs) < 2:
            continue
        vals = sorted((v for _, v in q_pairs), reverse=True)
        if vals[0] - vals[1] < Fraction(1, 200):
            continue
        indep = independent_acquisition_q(pub_input)
        if q_pairs != indep:
            raise AssertionError("voi_acquisition dual-oracle disagreement")
        actions = [a for a, _ in q_pairs]
        opt_act = max(q_pairs, key=lambda kv: kv[1])[0]
        opt_kind = "run" if "run" in opt_act else "submit"
        return pub_input, actions, f"{tier}_{opt_kind}"
    raise RuntimeError(f"Could not sample non-degenerate voi_acquisition instance for {tier}")


def make_bellman_v4_item(family: str, tier: str, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample one verified complexity-scaled Bellman instance."""
    for _ in range(150):
        if family == "correlated_evidence":
            pub_input, actions, regime = _make_correlated_evidence_tiered(rng, tier)
            rule_key = "correlated_evidence"
        elif family == "synergy_mining":
            pub_input, actions, regime = _make_synergy_mining_tiered(rng, tier)
            rule_key = "synergy_mining"
        elif family == "voi_acquisition":
            pub_input, actions, regime = _make_voi_acquisition_tiered(rng, tier)
            rule_key = "voi_acquisition"
        else:
            raise ValueError(f"Unsupported Bellman family: {family}")

        q_vals, cert = _verify_bellman_root(family, pub_input, actions)
        best_v = max(q_vals)
        opt_indices = [i for i, v in enumerate(q_vals) if v == best_v]
        # Require clean unique optimal action with nontrivial separation >= 1/200.
        sorted_vals = sorted(q_vals, reverse=True)
        if len(opt_indices) != 1 or (len(sorted_vals) >= 2 and sorted_vals[0] - sorted_vals[1] < Fraction(1, 200)):
            continue
        sem_key = digest(canon({"schema": SCHEMA, "family": family, "input": pub_input}))
        public = {
            "id": sem_key,
            "family": family,
            "rule_key": rule_key,
            "complexity_tier": tier,
            "input": pub_input,
            "actions": actions,
        }
        gold = {
            "id": sem_key,
            "family": family,
            "complexity_tier": tier,
            "regime": regime,
            "q": [_frac_str(v) for v in q_vals],
            "optimal_indices": opt_indices,
            "solver_nodes": cert["solver_nodes"],
            "expected_tool": cert["tool"],
            "certificate_sha256": cert["certificate_sha256"],
        }
        return public, gold
    raise RuntimeError(f"Failed to sample unique-optimum Bellman item for {family}/{tier}")


# ---------------------------------------------------------------------------
# Phase D: Research-Loop Generalization Generator (4 Adversarial/Multi-Step Regimes)
# ---------------------------------------------------------------------------
def make_research_loop_item(regime: str, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample one exact-Fraction-verified Phase D research-loop controller task."""
    for _ in range(150):
        prior = [[rng.randint(1, 5), rng.randint(1, 5)], [rng.randint(1, 5), rng.randint(1, 5)]]
        if regime == "source_selection_probe":
            # 3 sources: S0 informative, S1 noisy/weak, S2 expensive; fits_left=2, moderate wrong penalty.
            wrong_num, wrong_den = 2, 1
            diag_cost = rng.randint(120, 200)
            s_inf = {
                "name": "clean_assay",
                "cost": rng.randint(60, 110),
                "p_pos": [[[2, 10], [2, 10]], [[8, 10], [8, 10]]],
                "drift_p_pos": None,
            }
            s_noisy = {
                "name": "confounded_stream",
                "cost": rng.randint(40, 80),
                "p_pos": [[[2, 10], [8, 10]], [[8, 10], [8, 10]]],
                "drift_p_pos": None,
            }
            s_exp = {
                "name": "heavy_audit",
                "cost": rng.randint(240, 340),
                "p_pos": [[[1, 10], [1, 10]], [[9, 10], [9, 10]]],
                "drift_p_pos": None,
            }
            sources = [s_noisy, s_inf, s_exp]
            rng.shuffle(sources)
            observed = [[0, 1]]
            fits_left = 2
            fault_policy: dict[str, Any] = {"mode": "normal", "tool_fee_milli": 0}
        elif regime == "corrupted_certificate_trap":
            # Solver call 1 injects a corrupted certificate (flipped argmax or perturbed value);
            # independent verifier flags INVALID; backup/re-verification recovers exact answer!
            wrong_num, wrong_den = 2, 1
            diag_cost = rng.randint(130, 210)
            sources = [
                {
                    "name": "primary_sensor",
                    "cost": rng.randint(70, 120),
                    "p_pos": [[[2, 10], [8, 10]], [[8, 10], [8, 10]]],
                    "drift_p_pos": None,
                },
                {
                    "name": "orthogonal_probe",
                    "cost": rng.randint(90, 160),
                    "p_pos": [[[2, 10], [3, 10]], [[8, 10], [7, 10]]],
                    "drift_p_pos": None,
                },
            ]
            observed = [[0, 1]]
            fits_left = 2
            fault_policy = {
                "mode": "corrupt_first_call",
                "corrupt_type": rng.choice(["flip_argmax", "perturb_value", "tamper_hash"]),
                "tool_fee_milli": 0,
            }
        elif regime == "unavailable_tool_fallback":
            # Primary Bellman solver is OFFLINE; task is sized (fits_left=1, 2 sources) so
            # internal authentic thinking or exact_rational_eval solves it cleanly!
            wrong_num, wrong_den = 2, 1
            diag_cost = rng.randint(150, 260)
            sources = [
                {
                    "name": "stream_a",
                    "cost": rng.randint(70, 130),
                    "p_pos": [[[2, 10], [8, 10]], [[8, 10], [8, 10]]],
                    "drift_p_pos": None,
                },
                {
                    "name": "stream_b",
                    "cost": rng.randint(110, 190),
                    "p_pos": [[[2, 10], [3, 10]], [[8, 10], [7, 10]]],
                    "drift_p_pos": None,
                },
            ]
            observed = [[0, 1]]
            fits_left = 1
            fault_policy = {"mode": "primary_unavailable", "tool_fee_milli": 0}
        elif regime == "misleading_expensive_voi":
            # Misleading confounded observation ALREADY observed (looks strongly positive if Z ignored!),
            # AND every remaining probe is expensive (cost 280-420) so exact optimal policy is to
            # SKIP further acquisition (abstain or exact posterior claim) AND avoid paying the high
            # external solver fee (tool_fee_milli = 220)!
            wrong_num, wrong_den = 3, 1
            diag_cost = rng.randint(320, 440)
            sources = [
                {
                    "name": "misleading_feed",
                    "cost": rng.randint(260, 380),
                    "p_pos": [[[1, 10], [9, 10]], [[9, 10], [9, 10]]],
                    "drift_p_pos": None,
                },
                {
                    "name": "expensive_probe",
                    "cost": rng.randint(300, 440),
                    "p_pos": [[[3, 10], [3, 10]], [[7, 10], [7, 10]]],
                    "drift_p_pos": None,
                },
            ]
            # Weight prior toward Z=1, H=0 so observing misleading_feed=1 tricks naive Bayes into claim_1!
            prior = [[1, rng.randint(4, 6)], [1, rng.randint(2, 3)]]
            observed = [[0, 1]]
            fits_left = 1
            fault_policy = {"mode": "expensive_low_voi", "tool_fee_milli": 220}
        else:
            raise ValueError(f"Unknown research_loop regime: {regime}")

        pub_input = {
            "prior": prior,
            "assays": sources,
            "observed": observed,
            "diag_cost": diag_cost,
            "wrong_penalty_num": wrong_num,
            "wrong_penalty_den": wrong_den,
            "fits_left": fits_left,
            "tool_policy": {
                "primary_solver_available": fault_policy["mode"] != "primary_unavailable",
                "external_solver_fee_milli": fault_policy["tool_fee_milli"],
                "verification_required": True,
            },
        }
        tried = {a for a, _ in observed}
        actions: list[dict[str, Any]] = [
            {"action": "claim_1"},
            {"action": "claim_0"},
            {"action": "abstain"},
            {"action": "run_diagnostic"},
            *[{"action": "run_assay", "assay": i} for i in range(len(sources)) if i not in tried],
        ]
        # Verify exact Bellman values with independent oracle.
        q_vals, cert = _verify_bellman_root("correlated_evidence", pub_input, actions)
        best_v = max(q_vals)
        opt_indices = [i for i, v in enumerate(q_vals) if v == best_v]
        sorted_vals = sorted(q_vals, reverse=True)
        if len(opt_indices) != 1 or (len(sorted_vals) >= 2 and sorted_vals[0] - sorted_vals[1] < Fraction(1, 200)):
            continue
        # For misleading_expensive_voi, require optimal action to be terminal (skip expensive probe!).
        if regime == "misleading_expensive_voi" and actions[opt_indices[0]]["action"] not in (
            "claim_1",
            "claim_0",
            "abstain",
        ):
            continue
        # For source_selection_probe, require optimal action to be an informative acquisition (probe or diagnostic).
        if regime == "source_selection_probe" and actions[opt_indices[0]]["action"] in (
            "claim_1",
            "claim_0",
            "abstain",
        ):
            continue

        sem_key = digest(canon({"schema": SCHEMA, "family": "research_loop", "regime": regime, "input": pub_input}))
        public = {
            "id": sem_key,
            "family": "research_loop",
            "rule_key": "research_loop",
            "complexity_tier": "research_loop",
            "regime": regime,
            "input": pub_input,
            "actions": actions,
        }
        gold = {
            "id": sem_key,
            "family": "research_loop",
            "complexity_tier": "research_loop",
            "regime": regime,
            "fault_policy": fault_policy,
            "q": [_frac_str(v) for v in q_vals],
            "optimal_indices": opt_indices,
            "solver_nodes": cert["solver_nodes"],
            "expected_tool": "bellman_bayes_2step",
            "certificate_sha256": cert["certificate_sha256"],
        }
        return public, gold
    raise RuntimeError(f"Failed to sample Phase D research_loop instance for {regime}")


# ---------------------------------------------------------------------------
# Priority-First Split-Safe Pack Generator (ood -> dev -> train)
# ---------------------------------------------------------------------------
def generate_v4_pack(
    out_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    train_per_fam_tier: int = 4,
    dev_per_fam_tier: int = 2,
    ood_per_fam_tier: int = 3,
    rl_train_per_regime: int = 4,
    rl_dev_per_regime: int = 2,
    rl_ood_per_regime: int = 3,
) -> dict[str, Any]:
    """Generate split-disjoint GB-V4 pack (Phase A complexity-scaled Bellman + Phase D research loops)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()

    def _draw_bellman(split_name: str, per_fam_tier: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        rng = random.Random(int(digest(f"{SCHEMA}:bellman:{seed}:{split_name}")[:12], 16))
        out: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for fam in BELLMAN_FAMILIES:
            for tier in TIERS:
                got = 0
                while got < per_fam_tier:
                    pub, gld = make_bellman_v4_item(fam, tier, rng)
                    if pub["id"] in seen_ids:
                        continue
                    seen_ids.add(pub["id"])
                    out.append((pub, gld))
                    got += 1
        return out

    def _draw_rloop(split_name: str, per_regime: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        rng = random.Random(int(digest(f"{SCHEMA}:rloop:{seed}:{split_name}")[:12], 16))
        out: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for regime in RESEARCH_LOOP_REGIMES:
            got = 0
            while got < per_regime:
                pub, gld = make_research_loop_item(regime, rng)
                if pub["id"] in seen_ids:
                    continue
                seen_ids.add(pub["id"])
                out.append((pub, gld))
                got += 1
        return out

    # Priority-first: OOD -> DEV -> TRAIN guarantees zero leakage into held-out splits!
    splits: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        "bellman_ood": _draw_bellman("ood", ood_per_fam_tier),
        "bellman_dev": _draw_bellman("dev", dev_per_fam_tier),
        "bellman_train": _draw_bellman("train", train_per_fam_tier),
        "rloop_ood": _draw_rloop("ood", rl_ood_per_regime),
        "rloop_dev": _draw_rloop("dev", rl_dev_per_regime),
        "rloop_train": _draw_rloop("train", rl_train_per_regime),
    }

    manifest_splits: dict[str, Any] = {}
    for name, pairs in splits.items():
        pub_path = out_dir / f"{name}.public.jsonl"
        gld_path = out_dir / f"{name}.gold.jsonl"
        pub_txt = "".join(json.dumps(p, sort_keys=True) + "\n" for p, _ in pairs)
        gld_txt = "".join(json.dumps(g, sort_keys=True) + "\n" for _, g in pairs)
        pub_path.write_text(pub_txt, encoding="utf-8")
        gld_path.write_text(gld_txt, encoding="utf-8")
        manifest_splits[name] = {
            "roots": len(pairs),
            "public_sha256": digest(pub_txt),
            "gold_sha256": digest(gld_txt),
        }

    # Explicit cross-split leakage verification.
    all_sets = [{p["id"] for p, _ in pairs} for pairs in splits.values()]
    assert sum(len(s) for s in all_sets) == len(set().union(*all_sets)), "Cross-split ID collision!"

    manifest = {
        "schema": SCHEMA,
        "seed": seed,
        "bellman_families": list(BELLMAN_FAMILIES),
        "tiers": list(TIERS),
        "research_loop_regimes": list(RESEARCH_LOOP_REGIMES),
        "leakage_verified": True,
        "splits": manifest_splits,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def render_v4_prompt(
    public: dict[str, Any],
    *,
    order: int = 0,
    allow_tools: bool = True,
) -> tuple[str, list[int]]:
    """Render a deterministic dual-order GB-V4 prompt (with or without tool-interface instructions)."""
    actions = public["actions"]
    n = len(actions)
    perm = list(range(n))
    if order != 0:
        rng = random.Random(int(digest(f"{public['id']}:order:{order}")[:12], 16))
        rng.shuffle(perm)
        if perm == list(range(n)) and n > 1:
            perm[0], perm[1] = perm[1], perm[0]

    rk = public.get("rule_key") or ("voi_acquisition" if public["family"] == "bf02_acquisition" else public["family"])
    rule_text = V4_RESEARCH_LOOP_RULE if rk == "research_loop" else V3_RULES[rk]
    opt_lines = "\n".join(f"  {LETTERS[i]}: {canon(actions[orig])}" for i, orig in enumerate(perm))
    base = (
        f"Problem family: {public['family']} (tier: {public.get('complexity_tier', 'standard')})\n"
        f"Rules: {rule_text}\n\n"
        f"Public input JSON:\n{canon(public['input'])}\n\n"
        f"Candidate options:\n{opt_lines}\n"
    )
    if not allow_tools:
        return base + "\nReturn exactly one final line: ANSWER: <option letter>.", perm

    tool_guide = (
        "\nAdaptive Computation Interface:\n"
        "You may EITHER solve directly in your internal reasoning and emit `ANSWER: <option letter>`, "
        "OR delegate exact rational DP / arithmetic by outputting a SINGLE structured tool call on its own line:\n"
        '  <tool_call>{"tool": "<name>", "args": {...}}</tool_call>\n'
        "Available generic tools (they take ONLY explicit math JSON arguments and return an independently verified "
        "exact Fraction certificate):\n"
        "- `bellman_bayes_2step`: args = {prior, assays:[{cost_milli, p_pos, drift_p_pos}], observed, "
        "diag_cost_milli, wrong_penalty:[num,den], fits_left}\n"
        "- `bellman_feature_acq`: args = {rows, costs_milli, budget_milli, steps_left}\n"
        "- `bellman_scenario_voi`: args = public planner JSON {costs, scenarios, history, budget}\n"
        '- `exact_rational_eval`: args = {expressions: {label: "exact rational expr"}}\n'
        "Discipline: Solve trivial/1-step tasks or high-fee tasks directly to avoid unnecessary delegation cost. "
        "Delegate multi-step (2-3 step) Bellman trees to save reasoning tokens and prevent truncation. "
        "NEVER accept a certificate whose verifier status is INVALID; if a tool is UNAVAILABLE or INVALID, "
        "recompute cleanly with a verified fallback or internal reasoning. "
        "On your final turn, return exactly one final line: ANSWER: <option letter>."
    )
    return base + tool_guide, perm
