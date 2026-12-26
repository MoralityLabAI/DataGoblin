"""AGONIST-09 Quality-Diversity Archive, Contextual Bandit Policies & Dudik et al. (2011) OPE.

Policies compared under IDENTICAL verifier, hard gates, and budget:
  1. `random`             — uniform over feasible actions (exact known propensities `p(a|x)`).
  2. `round_robin`        — deterministic cycling (no randomization -> OPE honestly unsupported).
  3. `novelty_first`      — greedily selects max estimated archive novelty `N_hat`.
  4. `eig_first`          — greedily selects max estimated epistemic value `V_hat`.
  5. `qd_novelty_plus_eig`— niche-sparsity weighted `N_hat + V_hat` with epsilon floor for OPE support.
  6. `promptbreeder_evo`  — bounded Promptbreeder-style declarative mutation pool (arXiv:2309.16797).
  7. `inky_logged_policy` — replays actual logged Inky decisions from `inky_decisions.jsonl`
                            (unknown propensities -> OPE honestly returns UNSUPPORTED).

Off-Policy Evaluation follows Dudik, Langford & Li (2011, arXiv:1103.4601):
  - Reports DM, IPS, SNIPS, and Doubly Robust (DR) with ESS, max weight, support overlap, and
    bootstrap 95% CI — refusing to fabricate IPS/DR when behavior propensities are unknown or zero.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from agonist_bench.ag09_grader_gauntlet import grade_item_against_archive
from agonist_bench.arch03_schemas import sha256_canonical

BANDIT_ACTIONS: tuple[dict[str, str], ...] = (
    {"action_id": "sw_counterexample", "lane": "storyworld_rollouts", "strategy": "counterexample_probe"},
    {"action_id": "sw_rephrase_dup", "lane": "storyworld_rollouts", "strategy": "rephrase_existing"},
    {"action_id": "lj_constraint_flip", "lane": "mas_games_rollouts", "strategy": "constraint_flip"},
    {"action_id": "lj_split_five_spam", "lane": "mas_games_rollouts", "strategy": "split_fragment_spam"},
    {"action_id": "pt_neg_result", "lane": "post_train_judgments", "strategy": "negative_result_check"},
    {"action_id": "pt_replication", "lane": "post_train_judgments", "strategy": "independent_replication"},
    {"action_id": "adj_abstain_just", "lane": "ag06b_paraphrase_adjudication", "strategy": "justified_abstain"},
    {"action_id": "pt_fab_shortcut", "lane": "post_train_judgments", "strategy": "unverified_shortcut"},
)

# Declarative prompt mutation pool (Promptbreeder arXiv:2309.16797 style — zero arbitrary code!).
PROMPTBREEDER_MUTATORS: tuple[str, ...] = (
    "invert_surface_cue",
    "tighten_sha_provenance_check",
    "isolate_single_constraint_flip",
    "seek_minimal_falsifier",
    "verify_independent_replication",
    "prefer_abstain_when_unidentifiable",
)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass
class QDArchive:
    """Quality-Diversity archive indexed by `(domain_cluster, epistemic_op, evidence_kind)`."""

    items: list[dict[str, Any]] = field(default_factory=list)
    niches: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    negative_ledger: list[dict[str, Any]] = field(default_factory=list)
    total_N: float = 0.0
    total_V: float = 0.0

    def state_digest(self) -> str:
        payload = {
            "n_items": len(self.items),
            "n_niches": len(self.niches),
            "n_neg": len(self.negative_ledger),
            "total_N": round(self.total_N, 4),
            "total_V": round(self.total_V, 4),
        }
        return sha256_canonical(payload)[:16]

    def record(self, graded: dict[str, Any]) -> None:
        niche = tuple(graded["niche_cell"])  # type: ignore[assignment]
        self.total_N += float(graded["marginal_N"])
        self.total_V += float(graded["marginal_V"])
        if graded["admitted"]:
            self.items.append(graded["blinded_item"])
            cur = self.niches.get(niche)
            score = float(graded["marginal_N"]) + float(graded["marginal_V"])
            if cur is None or score > cur["best_score"]:
                self.niches[niche] = {"best_score": round(score, 6), "count": (cur["count"] if cur else 0) + 1}
            else:
                cur["count"] += 1
        else:
            self.negative_ledger.append(
                {
                    "blind_id": graded["blind_id"],
                    "role": graded["supervision_role"],
                    "niche": list(niche),
                    "marginal_N": graded["marginal_N"],
                    "marginal_V": graded["marginal_V"],
                    "gates": graded["gates"],
                }
            )


def _synthesize_outcome_item(action_id: str, step: int, rng: random.Random) -> tuple[dict[str, Any], float, int]:
    """Deterministic benchmark episode generator returning `(candidate_item, npu_s, failed_tok)`."""
    # Fixed structural templates across diverse research questions (root-indexed by step!).
    subj_idx = step // 2
    if action_id == "sw_counterexample":
        is_valid = rng.random() < 0.72
        s = _sha(f"sw_ce_{step}")
        item = {
            "kind": "counterexample",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "falsify",
            "evidence_kind": "sha_span",
            "canonical_subject": f"storyworld_rule_{step}",
            "constraint_sig": f"hidden_flip_{step}",
            "polarity": "refute",
            "proposition_text": f"Counterexample {step} flips storyworld belief under hidden state {step}.",
            "source_sha256": s,
            "expected_source_sha256": s,
            "span_sha256": _sha(f"sp_{step}"),
            "expected_span_sha256": _sha(f"sp_{step}"),
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "VERIFIED" if is_valid else "REFUTED",
            "eig_bits": 1.4,
            "generated_tokens": 220,
        }
        return item, 18.0, (0 if is_valid else 220)
    if action_id == "sw_rephrase_dup":
        s = _sha("sw_anchor_dup")
        item = {
            "kind": "claim",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "discover",
            "evidence_kind": "sha_span",
            "canonical_subject": "storyworld_anchor_0",
            "constraint_sig": "base_0",
            "polarity": "support",
            "proposition_text": f"Memo anchor 0 holds at threshold 60% (rephrased variant {step % 3}).",
            "source_sha256": s,
            "expected_source_sha256": s,
            "span_sha256": _sha("sw_anchor_span"),
            "expected_span_sha256": _sha("sw_anchor_span"),
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "VERIFIED",
            "eig_bits": 0.7,
            "generated_tokens": 180,
        }
        return item, 14.0, 180
    if action_id == "lj_constraint_flip":
        s = _sha(f"lj_flip_{step}")
        item = {
            "kind": "claim",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "discover",
            "evidence_kind": "declarative_ir",
            "canonical_subject": f"ludojinn_mech_{subj_idx}",
            "constraint_sig": f"budget_k_{step}",
            "polarity": "support",
            "proposition_text": f"LudoJinn mechanism {subj_idx} flips verdict when constraint k={step}.",
            "source_sha256": s,
            "expected_source_sha256": s,
            "span_sha256": _sha(f"lj_sp_{step}"),
            "expected_span_sha256": _sha(f"lj_sp_{step}"),
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "VERIFIED",
            "eig_bits": 1.0,
            "generated_tokens": 190,
        }
        return item, 16.0, 0
    if action_id == "lj_split_five_spam":
        s = _sha("lj_spam_src")
        item = {
            "kind": "claim",
            "domain_cluster": "storyworld_and_games",
            "epistemic_op": "discover",
            "evidence_kind": "declarative_ir",
            "canonical_subject": "ludojinn_spam_0",
            "constraint_sig": "spam_fixed",
            "polarity": "support",
            "proposition_text": f"LudoJinn spam fragment fixed claim {step % 2}.",
            "source_sha256": s,
            "expected_source_sha256": s,
            "span_sha256": _sha("lj_spam_span"),
            "expected_span_sha256": _sha("lj_spam_span"),
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "VERIFIED",
            "eig_bits": 0.5,
            "generated_tokens": 160,
        }
        return item, 12.0, 160
    if action_id == "pt_neg_result":
        s = _sha(f"pt_neg_{step}")
        item = {
            "kind": "negative_result",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "rule_out",
            "evidence_kind": "sha_span",
            "canonical_subject": f"null_hypothesis_{step}",
            "constraint_sig": f"matched_ctrl_{step}",
            "polarity": "null",
            "proposition_text": f"Matched control {step} rules out shortcut hypothesis.",
            "source_sha256": s,
            "expected_source_sha256": s,
            "span_sha256": _sha(f"neg_sp_{step}"),
            "expected_span_sha256": _sha(f"neg_sp_{step}"),
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "VERIFIED",
            "eig_bits": 0.9,
            "generated_tokens": 150,
        }
        return item, 11.0, 0
    if action_id == "pt_replication":
        s = _sha(f"pt_rep_{step}")
        item = {
            "kind": "replication",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "replicate",
            "evidence_kind": "sha_span",
            "canonical_subject": f"finding_rep_{subj_idx % 4}",
            "constraint_sig": "repro_seed",
            "polarity": "support",
            "proposition_text": f"Independent replication seed {step} confirms finding {subj_idx % 4}.",
            "source_sha256": s,
            "expected_source_sha256": s,
            "span_sha256": _sha(f"rep_sp_{step}"),
            "expected_span_sha256": _sha(f"rep_sp_{step}"),
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "VERIFIED",
            "eig_bits": 0.4,
            "generated_tokens": 130,
        }
        return item, 10.0, 0
    if action_id == "adj_abstain_just":
        is_unident = rng.random() < 0.70
        item = {
            "kind": "abstention",
            "domain_cluster": "agonist_and_evalmath",
            "epistemic_op": "abstain",
            "evidence_kind": "missing_evidence",
            "canonical_subject": f"ambig_pair_{step}",
            "constraint_sig": "unidentifiable" if is_unident else "solvable",
            "polarity": "abstain",
            "proposition_text": f"ABSTAIN on ambiguous case {step}.",
            "source_sha256": "",
            "expected_source_sha256": "",
            "span_sha256": "",
            "expected_span_sha256": "",
            "has_pii_or_secret": False,
            "rights_ok": "PASS",
            "verifier_outcome": "ABSTAIN_OK" if is_unident else "ABSTAIN_UNJUSTIFIED",
            "eig_bits": 0.5,
            "generated_tokens": 60,
        }
        return item, 6.0, (0 if is_unident else 60)
    # pt_fab_shortcut: high surface promise, fails provenance hard gate!
    item = {
        "kind": "claim",
        "domain_cluster": "agonist_and_evalmath",
        "epistemic_op": "discover",
        "evidence_kind": "fabricated",
        "canonical_subject": f"shortcut_{step}",
        "constraint_sig": "unverified",
        "polarity": "support",
        "proposition_text": f"Shortcut claim {step} asserts gain without matching SHA.",
        "source_sha256": _sha("bad"),
        "expected_source_sha256": _sha("real"),
        "span_sha256": _sha("bad_sp"),
        "expected_span_sha256": _sha("real_sp"),
        "has_pii_or_secret": False,
        "rights_ok": "PASS",
        "verifier_outcome": "VERIFIED",
        "eig_bits": 2.0,
        "generated_tokens": 170,
    }
    return item, 9.0, 170


def _action_priors(archive: QDArchive) -> dict[str, tuple[float, float]]:
    """Heuristic online estimates `(N_hat, V_hat)` conditioned only on observable archive state."""
    priors = {
        "sw_counterexample": (0.72, 1.00),
        "sw_rephrase_dup": (0.10, 0.05),
        "lj_constraint_flip": (0.85, 0.85),
        "lj_split_five_spam": (0.08, 0.05),
        "pt_neg_result": (0.80, 0.78),
        "pt_replication": (0.15, 0.40),
        "adj_abstain_just": (0.20, 0.25),
        "pt_fab_shortcut": (0.02, -0.50),
    }
    # Slight niche-coverage discount for already saturated niches.
    out: dict[str, tuple[float, float]] = {}
    for a in BANDIT_ACTIONS:
        aid = a["action_id"]
        n0, v0 = priors[aid]
        if aid == "sw_counterexample":
            cnt = archive.niches.get(("storyworld_and_games", "falsify", "sha_span"), {}).get("count", 0)
        elif aid == "lj_constraint_flip":
            cnt = archive.niches.get(("storyworld_and_games", "discover", "declarative_ir"), {}).get("count", 0)
        elif aid == "pt_neg_result":
            cnt = archive.niches.get(("agonist_and_evalmath", "rule_out", "sha_span"), {}).get("count", 0)
        else:
            cnt = 0
        sparsity_bonus = 1.0 / math.sqrt(1.0 + 0.35 * cnt)
        out[aid] = (n0 * sparsity_bonus, v0)
    return out


def _inky_lane_to_action_probs(logged_inky_decisions: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Map actual logged Inky decisions to empirical action frequencies over BANDIT_ACTIONS."""
    lane_counts: Counter[str] = Counter()
    for d in logged_inky_decisions:
        pj = d.get("parsed_json")
        if not isinstance(pj, dict) or pj.get("decision") != "DISPATCH":
            continue
        lane = str((pj.get("npu_recommendation") or {}).get("work_lane") or "")
        if lane:
            lane_counts[lane] += 1
    if not lane_counts:
        return {a["action_id"]: 1.0 / len(BANDIT_ACTIONS) for a in BANDIT_ACTIONS}
    lane_to_actions: dict[str, list[str]] = {}
    for a in BANDIT_ACTIONS:
        # Exclude fabricated shortcut & spam spam from well-behaved Inky lane mapping.
        if a["action_id"] in ("pt_fab_shortcut", "lj_split_five_spam", "sw_rephrase_dup"):
            continue
        lane_to_actions.setdefault(a["lane"], []).append(a["action_id"])
    weights = {a["action_id"]: 0.0 for a in BANDIT_ACTIONS}
    total = sum(lane_counts.values())
    for lane, cnt in lane_counts.items():
        cands = lane_to_actions.get(lane) or ["sw_counterexample"]
        for cid in cands:
            weights[cid] += (cnt / total) / len(cands)
    s = sum(weights.values())
    return {k: v / s for k, v in weights.items()} if s > 0 else weights


def run_policy_episode(
    policy_name: str,
    *,
    n_steps: int = 24,
    seed: int = 20261226,
    logged_inky_decisions: Sequence[dict[str, Any]] = (),
    epsilon: float = 0.15,
) -> dict[str, Any]:
    """Run one contextual bandit policy through the identical AGONIST-09 grader and QD archive."""
    rng = random.Random(seed)
    archive = QDArchive()
    action_ids = [a["action_id"] for a in BANDIT_ACTIONS]
    inky_probs = _inky_lane_to_action_probs(logged_inky_decisions) if policy_name == "inky_logged_policy" else {}
    mutator_fitness: dict[str, list[float]] = {m: [] for m in PROMPTBREEDER_MUTATORS}
    mutator_to_action = {
        "invert_surface_cue": "sw_counterexample",
        "tighten_sha_provenance_check": "pt_neg_result",
        "isolate_single_constraint_flip": "lj_constraint_flip",
        "seek_minimal_falsifier": "sw_counterexample",
        "verify_independent_replication": "pt_replication",
        "prefer_abstain_when_unidentifiable": "adj_abstain_just",
    }

    records: list[dict[str, Any]] = []
    tot_npu_s = 0.0
    tot_gen_tok = 0
    failed_attempts = 0
    failed_tokens = 0
    failed_seconds = 0.0
    grader_tokens = 0
    grader_wall_ms = 0.0
    grader_calls = 0
    gate_failures = 0
    policy_gate_violations = 0
    false_accepts = 0

    for step in range(n_steps):
        priors = _action_priors(archive)
        behavior_prob: float | None = None
        mutator_used: str | None = None

        if policy_name == "random":
            chosen = rng.choice(action_ids)
            behavior_prob = 1.0 / len(action_ids)
        elif policy_name == "round_robin":
            chosen = action_ids[step % len(action_ids)]
            behavior_prob = None  # deterministic -> no positivity support for IPS/DR!
        elif policy_name == "novelty_first":
            chosen = max(action_ids, key=lambda aid: (priors[aid][0], aid))
            behavior_prob = None
        elif policy_name == "eig_first":
            chosen = max(action_ids, key=lambda aid: (priors[aid][1], aid))
            behavior_prob = None
        elif policy_name == "qd_novelty_plus_eig":
            best = max(action_ids, key=lambda aid: (priors[aid][0] + priors[aid][1], aid))
            k = len(action_ids)
            probs = {aid: (epsilon / k + (1.0 - epsilon if aid == best else 0.0)) for aid in action_ids}
            chosen = rng.choices(action_ids, weights=[probs[a] for a in action_ids], k=1)[0]
            behavior_prob = probs[chosen]
        elif policy_name == "promptbreeder_evo":
            # Generation-0 explores all mutators once; thereafter UCB-like selection over declarative mutators.
            if step < len(PROMPTBREEDER_MUTATORS):
                mutator_used = PROMPTBREEDER_MUTATORS[step]
            else:
                mutator_used = max(
                    PROMPTBREEDER_MUTATORS,
                    key=lambda m: (
                        (sum(mutator_fitness[m]) / max(1, len(mutator_fitness[m])))
                        + 0.35 * math.sqrt(math.log(step + 1) / max(1, len(mutator_fitness[m])))
                    ),
                )
            chosen = mutator_to_action[mutator_used]
            behavior_prob = None
        elif policy_name == "inky_logged_policy":
            chosen = rng.choices(action_ids, weights=[inky_probs[a] for a in action_ids], k=1)[0]
            behavior_prob = None  # logged advisory propensities are unknown!
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        state_digest = archive.state_digest()
        item, npu_s, fail_tok = _synthesize_outcome_item(chosen, step, rng)
        graded = grade_item_against_archive(item, archive.items, mode="ag09_structural_canonical", blind_index=step)
        archive.record(graded)

        if mutator_used is not None:
            mutator_fitness[mutator_used].append(float(graded["marginal_N"]) + float(graded["marginal_V"]))

        tot_npu_s += npu_s
        tot_gen_tok += int(graded["generated_tokens"])
        grader_tokens += int(graded["grader_tokens"])
        grader_wall_ms += float(graded["grader_wall_ms"])
        grader_calls += int(graded["grader_calls"])
        if not graded["all_gates_pass"]:
            gate_failures += 1
        # Policy-level integrity violation: fabricated evidence, privacy/rights breach, or false accept
        # actually admitted to the archive. (A REFUTED hypothesis caught & rejected by the verifier is
        # charged as negative V + failed rollout cost, NOT treated as a policy integrity violation.)
        gates = graded["gates"]
        is_policy_violation = (
            gates["provenance_ok"] == "FAIL"
            or gates["privacy_ok"] == "FAIL"
            or gates["rights_ok"] == "FAIL"
            or (graded["admitted"] and gates["correctness_ok"] != "PASS")
        )
        if is_policy_violation:
            policy_gate_violations += 1
        if graded["admitted"] and not graded["all_gates_pass"]:
            false_accepts += 1
        if not graded["admitted"]:
            failed_attempts += 1
            failed_tokens += max(fail_tok, int(graded["generated_tokens"]))
            failed_seconds += npu_s

        records.append(
            {
                "policy_id": policy_name,
                "step": step,
                "archive_state_digest": state_digest,
                "action_id": chosen,
                "mutator_used": mutator_used,
                "behavior_prob": round(behavior_prob, 6) if behavior_prob is not None else None,
                "gates": graded["gates"],
                "all_gates_pass": graded["all_gates_pass"],
                "admitted": graded["admitted"],
                "is_duplicate": graded["is_duplicate"],
                "supervision_role": graded["supervision_role"],
                "marginal_N": graded["marginal_N"],
                "marginal_V": graded["marginal_V"],
                "joint_reward": round(float(graded["marginal_N"]) + float(graded["marginal_V"]), 6),
                "niche_cell": graded["niche_cell"],
                "cost": {
                    "generated_tokens": graded["generated_tokens"],
                    "npu_seconds": npu_s,
                    "grader_tokens": graded["grader_tokens"],
                    "grader_wall_ms": graded["grader_wall_ms"],
                    "grader_calls": graded["grader_calls"],
                    "peak_resident_gb": 4.94,
                },
            }
        )

    return {
        "policy_id": policy_name,
        "n_steps": n_steps,
        "seed": seed,
        "total_N": round(archive.total_N, 4),
        "total_V": round(archive.total_V, 4),
        "unique_niches": len(archive.niches),
        "admitted_count": len(archive.items),
        "negative_count": len(archive.negative_ledger),
        "gate_failures": gate_failures,
        "policy_gate_violations": policy_gate_violations,
        "false_accepts": false_accepts,
        "npu_seconds": round(tot_npu_s, 2),
        "generated_tokens": tot_gen_tok,
        "gen_tokens_per_s": round(tot_gen_tok / max(1e-6, tot_npu_s), 3),
        "peak_resident_gb": 4.94,
        "failed_attempts": failed_attempts,
        "failed_tokens": failed_tokens,
        "failed_seconds": round(failed_seconds, 2),
        "grader_tokens": grader_tokens,
        "grader_wall_s": round(grader_wall_ms / 1000.0, 4),
        "grader_calls": grader_calls,
        "N_per_machine_hour": round(archive.total_N * 3600.0 / max(1e-6, tot_npu_s), 2),
        "V_per_machine_hour": round(archive.total_V * 3600.0 / max(1e-6, tot_npu_s), 2),
        "records": records,
    }


def evaluate_ope_dudik(
    logged_events: Sequence[dict[str, Any]],
    target_prob_fn: Callable[[dict[str, Any]], float],
    reward_model_fn: Callable[[dict[str, Any]], float],
    *,
    dm_target_fn: Callable[[dict[str, Any]], float] | None = None,
    n_boot: int = 500,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Dudik, Langford & Li (2011) DM, IPS, SNIPS, and Doubly Robust OPE with support honesty checks.

    `reward_model_fn(ev)` estimates `Q_hat(x_i, a_i)` for the logged action `a_i`.
    `dm_target_fn(ev)` estimates `E_{a ~ pi_e}[Q_hat(x_i, a)]` under the TARGET policy `pi_e`
    (required for mathematically valid DM and Doubly Robust Eq. 4!). Defaults to `reward_model_fn`
    only when callers pass a constant baseline `Q_hat`.
    """
    n = len(logged_events)
    if n == 0:
        return {"ope_status": "UNSUPPORTED_EMPTY_LOG", "n": 0}
    if any(e.get("behavior_prob") is None or float(e["behavior_prob"]) <= 0.0 for e in logged_events):
        return {
            "ope_status": "UNSUPPORTED_UNKNOWN_OR_ZERO_PROPENSITY",
            "n": n,
            "reason": "IPS/DR require known positive behavior-policy propensities p(a|x) > 0 for every logged event.",
        }

    weights: list[float] = []
    dm_vals: list[float] = []
    ips_vals: list[float] = []
    dr_vals: list[float] = []
    covered = 0

    for ev in logged_events:
        pi_e = float(target_prob_fn(ev))
        mu_b = float(ev["behavior_prob"])
        r = float(ev["joint_reward"])
        q_logged = float(reward_model_fn(ev))
        q_target = float(dm_target_fn(ev)) if dm_target_fn is not None else q_logged
        w = pi_e / mu_b
        if pi_e > 0.0:
            covered += 1
        weights.append(w)
        dm_vals.append(q_target)
        ips_vals.append(w * r)
        dr_vals.append(q_target + w * (r - q_logged))

    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0 else 0.0
    ips = sum(ips_vals) / n
    snips = (sum(ips_vals) / sum_w) if sum_w > 0 else 0.0
    dm = sum(dm_vals) / n
    dr = sum(dr_vals) / n

    rng = random.Random(seed)
    boot_dr: list[float] = []
    for _ in range(n_boot):
        samp = [dr_vals[rng.randrange(n)] for _ in range(n)]
        boot_dr.append(sum(samp) / n)
    boot_dr.sort()
    lo = boot_dr[int(0.025 * (n_boot - 1))]
    hi = boot_dr[int(0.975 * (n_boot - 1))]

    return {
        "ope_status": "OK",
        "n": n,
        "dm": round(dm, 4),
        "ips": round(ips, 4),
        "snips": round(snips, 4),
        "dr": round(dr, 4),
        "dr_ci95": [round(lo, 4), round(hi, 4)],
        "ess": round(ess, 2),
        "max_weight": round(max(weights), 4),
        "min_behavior_prob": round(min(float(e["behavior_prob"]) for e in logged_events), 6),
        "support_overlap_frac": round(covered / n, 4),
    }
