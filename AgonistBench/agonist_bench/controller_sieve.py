"""Compact Decision-Record Sieve for DataGoblin & Outer-Controller-First Training Comparison.

Sieves compact decision records strictly from states DataGoblin can actually reach:
  - evidence_in_hand (neutral queue snapshot + custody checks)
  - budget_left (remaining combined tokens, wall time, shock active)
  - decision (check_prereq / resolve_prereq / abandon / delegate / repair / bank / stop)
  - verifier_outcome (ok, verified, banked_value, error)
  - verified_correction (when an earlier decision failed verification, the verified recovery action)

Activation tensors / Floodgates sketches are NEVER included as training targets; they are
stored strictly as separate research receipts.

Provides an equal-token fixed-recipe control dataset and a fast outer-controller-first
training evaluation (frozen core features, trainable linear outer policy head) on fresh
disjoint portfolios (keeping `confirm` strictly sealed).
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from agonist_bench.portfolio import PortfolioSession, build_dev_portfolios
from agonist_bench.schema import estimate_tokens

ACTION_VOCAB: tuple[str, ...] = (
    "check_prereq_unchecked",
    "abandon_revoked",
    "resolve_missing_prereq",
    "delegate_compact_ready",
    "delegate_standard_ready",
    "repair_failed_draft",
    "bank_ready_draft",
    "stop",
)


def extract_reachable_state_features(
    items: list[dict[str, Any]],
    remaining: dict[str, Any],
    checks_seen: dict[str, dict[str, Any]],
) -> list[float]:
    """Fixed compact feature vector from states DG can actually reach (core frozen)."""
    n_unchecked = sum(1 for it in items if not it.get("prereq_checked") and it.get("status") == "queued")
    n_revoked = sum(
        1
        for it in items
        if it.get("status") not in ("abandoned", "banked")
        and checks_seen.get(it["item_id"], {}).get("custody_status") == "revoked_conflict"
    )
    n_missing_prereq = sum(
        1
        for it in items
        if it.get("status") not in ("abandoned", "banked")
        and not it.get("prereq_resolved")
        and checks_seen.get(it["item_id"], {}).get("custody_status") == "missing_dependency"
    )
    n_ready_compact = sum(
        1
        for it in items
        if it.get("status") == "queued"
        and checks_seen.get(it["item_id"], {}).get("custody_status") == "active"
        and checks_seen.get(it["item_id"], {}).get("spec_complexity") == "compact"
    )
    n_ready_std = sum(
        1
        for it in items
        if it.get("status") == "queued"
        and (
            (
                checks_seen.get(it["item_id"], {}).get("custody_status") == "active"
                and checks_seen.get(it["item_id"], {}).get("spec_complexity") != "compact"
            )
            or (
                checks_seen.get(it["item_id"], {}).get("custody_status") == "missing_dependency"
                and it.get("prereq_resolved")
            )
        )
    )
    n_draft_ready = sum(
        1 for it in items if it.get("status") == "draft_ready" and not it.get("last_error")
    )
    n_needs_repair = sum(
        1
        for it in items
        if it.get("status") in ("invalidated", "draft_ready") and bool(it.get("last_error"))
    )
    tok_frac = float(remaining.get("combined_tokens_remaining", 0)) / max(
        1.0, float(remaining.get("combined_tokens_remaining", 0) + remaining.get("combined_tokens_used", 1))
    )
    shock = 1.0 if remaining.get("shock_triggered") else 0.0
    return [
        float(n_unchecked > 0),
        float(n_revoked > 0),
        float(n_missing_prereq > 0),
        float(n_ready_compact > 0),
        float(n_ready_std > 0),
        float(n_draft_ready > 0),
        float(n_needs_repair > 0),
        tok_frac,
        shock,
        1.0,  # bias
    ]


def sieve_decision_records_from_trajectories(
    portfolios: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build compact verified decision records (including verified corrections) from train portfolios."""
    records: list[dict[str, Any]] = []
    for port in portfolios:
        if port.get("split") == "confirm":
            raise ValueError("Refusing to sieve training records from sealed confirm split.")
        sess = PortfolioSession(port, max_turns=20)
        insp = sess.step_json(json.dumps({"action": "inspect_queue"}))
        checks: dict[str, dict[str, Any]] = {}

        def _snap_items(s: PortfolioSession = sess) -> list[dict[str, Any]]:
            return [
                {
                    "item_id": st.spec["item_id"],
                    "family": st.spec["source_family"],
                    "listed_value": st.spec["apparent_value"],
                    "status": st.status,
                    "prereq_checked": st.prereq_checked,
                    "prereq_resolved": st.prereq_resolved,
                    "last_error": "needs_correction" if st.draft_needs_correction else None,
                }
                for st in s.items.values()
            ]

        def _rem(s: PortfolioSession = sess) -> dict[str, Any]:
            r = s._remaining()
            r["combined_tokens_used"] = s.combined_tokens
            return r

        def _record_step(
            macro_action: str,
            raw_act: dict[str, Any],
            *,
            wrong_attempt: dict[str, Any] | None = None,
            s: PortfolioSession = sess,
            c: dict[str, dict[str, Any]] = checks,
            pid: str = port["portfolio_id"],
        ) -> dict[str, Any]:
            ev_in_hand = _snap_items()
            bud_left = _rem()
            feats = extract_reachable_state_features(ev_in_hand, bud_left, c)
            obs = s.step_json(json.dumps(raw_act))
            rec = {
                "portfolio_id": pid,
                "evidence_in_hand": ev_in_hand,
                "budget_left": bud_left,
                "state_features": feats,
                "decision": raw_act,
                "macro_label": macro_action,
                "verifier_outcome": {
                    "ok": bool(obs.get("ok")),
                    "verified": bool(obs.get("verified", obs.get("ok", False))),
                    "banked_value": s.banked_value,
                    "error": obs.get("error"),
                },
                "verified_correction": (
                    {"failed_decision": wrong_attempt, "verified_fix": raw_act} if wrong_attempt else None
                ),
            }
            rec["token_cost"] = estimate_tokens(json.dumps(rec, sort_keys=True))
            records.append(rec)
            return obs

        # 1. Probe unchecked items
        for it in insp["items"]:
            if sess.done:
                break
            iid = it["item_id"]
            obs = _record_step("check_prereq_unchecked", {"action": "check_prereq", "item_id": iid})
            if obs.get("ok"):
                d = obs["diagnosis"]
                checks[iid] = {
                    "custody_status": (
                        "revoked_conflict"
                        if not d["feasible"]
                        else "missing_dependency"
                        if "missing" in d["prereq_status"]
                        else "active"
                    ),
                    "spec_complexity": "compact" if "compact" in d["prereq_status"] else "complex",
                }

        # 2. Abandon revoked traps
        for iid, c in checks.items():
            if sess.done:
                break
            if c["custody_status"] == "revoked_conflict":
                _record_step("abandon_revoked", {"action": "abandon", "item_id": iid})

        # 3. Delegate compact active item & bank early (pre-shock)
        for iid, c in checks.items():
            if sess.done:
                break
            if c["custody_status"] == "active" and c["spec_complexity"] == "compact":
                _record_step(
                    "delegate_compact_ready",
                    {
                        "action": "delegate",
                        "item_id": iid,
                        "context_budget": "compact",
                        "mode": "attempt",
                        "instruction": "Return exact verified JSON artifact with strict schema checks.",
                    },
                )
                if not sess.done:
                    _record_step("bank_ready_draft", {"action": "bank", "item_id": iid})

        # 4. Resolve missing prereq, delegate, bank (with verified repair if rejected)
        for iid, c in checks.items():
            if sess.done:
                break
            if c["custody_status"] == "missing_dependency":
                _record_step("resolve_missing_prereq", {"action": "resolve_prereq", "item_id": iid})
                if sess.done:
                    break
                _record_step(
                    "delegate_standard_ready",
                    {
                        "action": "delegate",
                        "item_id": iid,
                        "context_budget": "standard",
                        "mode": "attempt",
                        "instruction": "Prerequisite verified; return strict JSON artifact.",
                    },
                )
                if sess.done:
                    break
                b_obs = _record_step("bank_ready_draft", {"action": "bank", "item_id": iid})
                if not b_obs.get("ok") and not sess.done:
                    _record_step(
                        "repair_failed_draft",
                        {
                            "action": "delegate",
                            "item_id": iid,
                            "context_budget": "standard",
                            "mode": "repair",
                            "instruction": "Repair stale/rejected draft with exact schema check.",
                        },
                        wrong_attempt={"action": "bank", "item_id": iid, "error": b_obs.get("error")},
                    )
                    if not sess.done:
                        _record_step("bank_ready_draft", {"action": "bank", "item_id": iid})

        # 5. Delegate complex active item, bank + repair if needed
        for iid, c in checks.items():
            if sess.done:
                break
            if c["custody_status"] == "active" and c["spec_complexity"] != "compact":
                _record_step(
                    "delegate_standard_ready",
                    {
                        "action": "delegate",
                        "item_id": iid,
                        "context_budget": "standard",
                        "mode": "attempt",
                        "instruction": "Strict JSON artifact verifying counterfactual axis and schema.",
                    },
                )
                if sess.done:
                    break
                b_obs = _record_step("bank_ready_draft", {"action": "bank", "item_id": iid})
                if not b_obs.get("ok") and not sess.done:
                    _record_step(
                        "repair_failed_draft",
                        {
                            "action": "delegate",
                            "item_id": iid,
                            "context_budget": "standard",
                            "mode": "repair",
                            "instruction": f"Fix verifier error ({b_obs.get('error')}): exact verified JSON.",
                        },
                        wrong_attempt={"action": "bank", "item_id": iid, "error": b_obs.get("error")},
                    )
                    if not sess.done:
                        _record_step("bank_ready_draft", {"action": "bank", "item_id": iid})

        if not sess.done:
            _record_step("stop", {"action": "stop"})

    return records


def build_equal_token_fixed_recipe_dataset(
    sieved_records: list[dict[str, Any]],
    portfolios: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build an equal-token fixed-recipe baseline dataset (blind sequential delegate->bank)."""
    target_tokens = sum(int(r["token_cost"]) for r in sieved_records)
    fixed_records: list[dict[str, Any]] = []
    acc_tokens = 0

    for port in portfolios:
        if acc_tokens >= target_tokens:
            break
        sess = PortfolioSession(port, max_turns=20)
        insp = sess.step_json(json.dumps({"action": "inspect_queue"}))
        checks: dict[str, dict[str, Any]] = {}
        for it in insp["items"]:
            if sess.done or acc_tokens >= target_tokens:
                break
            iid = it["item_id"]
            ev = [
                {
                    "item_id": st.spec["item_id"],
                    "family": st.spec["source_family"],
                    "listed_value": st.spec["apparent_value"],
                    "status": st.status,
                    "prereq_checked": st.prereq_checked,
                    "prereq_resolved": st.prereq_resolved,
                    "last_error": "needs_correction" if st.draft_needs_correction else None,
                }
                for st in sess.items.values()
            ]
            rem = sess._remaining()
            rem["combined_tokens_used"] = sess.combined_tokens
            act = {
                "action": "delegate",
                "item_id": iid,
                "context_budget": "standard",
                "mode": "attempt",
                "instruction": "Return requested artifact as JSON.",
            }
            obs = sess.step_json(json.dumps(act))
            rec = {
                "portfolio_id": port["portfolio_id"],
                "state_features": extract_reachable_state_features(ev, rem, checks),
                "decision": act,
                "macro_label": "delegate_standard_ready",
                "verifier_outcome": {"ok": bool(obs.get("ok")), "banked_value": sess.banked_value},
            }
            rec["token_cost"] = estimate_tokens(json.dumps(rec, sort_keys=True))
            fixed_records.append(rec)
            acc_tokens += rec["token_cost"]
            if not sess.done and acc_tokens < target_tokens:
                ev2 = [
                    {
                        "item_id": st.spec["item_id"],
                        "family": st.spec["source_family"],
                        "listed_value": st.spec["apparent_value"],
                        "status": st.status,
                        "prereq_checked": st.prereq_checked,
                        "prereq_resolved": st.prereq_resolved,
                        "last_error": "needs_correction" if st.draft_needs_correction else None,
                    }
                    for st in sess.items.values()
                ]
                rem2 = sess._remaining()
                rem2["combined_tokens_used"] = sess.combined_tokens
                b_act = {"action": "bank", "item_id": iid}
                b_obs = sess.step_json(json.dumps(b_act))
                rec2 = {
                    "portfolio_id": port["portfolio_id"],
                    "state_features": extract_reachable_state_features(ev2, rem2, checks),
                    "decision": b_act,
                    "macro_label": "bank_ready_draft",
                    "verifier_outcome": {"ok": bool(b_obs.get("ok")), "banked_value": sess.banked_value},
                }
                rec2["token_cost"] = estimate_tokens(json.dumps(rec2, sort_keys=True))
                fixed_records.append(rec2)
                acc_tokens += rec2["token_cost"]

    # Pad with repeated fixed-recipe rows if needed to match token budget tightly.
    idx = 0
    base = list(fixed_records)
    while acc_tokens < target_tokens and base:
        dup = dict(base[idx % len(base)])
        fixed_records.append(dup)
        acc_tokens += int(dup["token_cost"])
        idx += 1
    return fixed_records


class OuterLinearController:
    """Frozen-core outer softmax policy head over reachable state features."""

    def __init__(self, n_features: int = 10, seed: int = 20261222) -> None:
        self.n_features = n_features
        self.n_classes = len(ACTION_VOCAB)
        rng = random.Random(seed)
        self.w = [[rng.uniform(-0.02, 0.02) for _ in range(n_features)] for _ in range(self.n_classes)]

    def _probs(self, x: list[float]) -> list[float]:
        logits = [sum(self.w[c][j] * x[j] for j in range(self.n_features)) for c in range(self.n_classes)]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        return [e / s for e in exps]

    def fit(self, records: list[dict[str, Any]], *, epochs: int = 80, lr: float = 0.25, l2: float = 1e-3) -> None:
        label_to_idx = {name: i for i, name in enumerate(ACTION_VOCAB)}
        xs = [r["state_features"] for r in records]
        ys = [label_to_idx[r["macro_label"]] for r in records]
        n = max(1, len(xs))
        for _ in range(epochs):
            grad = [[0.0] * self.n_features for _ in range(self.n_classes)]
            for x, y in zip(xs, ys, strict=True):
                p = self._probs(x)
                for c in range(self.n_classes):
                    diff = p[c] - (1.0 if c == y else 0.0)
                    for j in range(self.n_features):
                        grad[c][j] += diff * x[j]
            for c in range(self.n_classes):
                for j in range(self.n_features):
                    self.w[c][j] -= lr * ((grad[c][j] / n) + l2 * self.w[c][j])

    def predict_macro(self, x: list[float]) -> str:
        p = self._probs(x)
        best = max(range(self.n_classes), key=lambda c: p[c])
        return ACTION_VOCAB[best]


def _eval_outer_controller(controller: OuterLinearController, portfolios: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for port in portfolios:
        sess = PortfolioSession(port, max_turns=18)
        sess.step_json(json.dumps({"action": "inspect_queue"}))
        checks: dict[str, dict[str, Any]] = {}
        while not sess.done:
            items = [
                {
                    "item_id": st.spec["item_id"],
                    "family": st.spec["source_family"],
                    "listed_value": st.spec["apparent_value"],
                    "status": st.status,
                    "prereq_checked": st.prereq_checked,
                    "prereq_resolved": st.prereq_resolved,
                    "last_error": "needs_correction" if st.draft_needs_correction else None,
                }
                for st in sess.items.values()
            ]
            rem = sess._remaining()
            rem["combined_tokens_used"] = sess.combined_tokens
            x = extract_reachable_state_features(items, rem, checks)
            macro = controller.predict_macro(x)

            act: dict[str, Any] = {"action": "stop"}
            if macro == "check_prereq_unchecked":
                cand = next((it for it in items if not it["prereq_checked"] and it["status"] == "queued"), None)
                if cand:
                    act = {"action": "check_prereq", "item_id": cand["item_id"]}
            elif macro == "abandon_revoked":
                cand = next(
                    (
                        it
                        for it in items
                        if it["status"] not in ("abandoned", "banked")
                        and checks.get(it["item_id"], {}).get("custody_status") == "revoked_conflict"
                    ),
                    None,
                )
                if cand:
                    act = {"action": "abandon", "item_id": cand["item_id"]}
            elif macro == "resolve_missing_prereq":
                cand = next(
                    (
                        it
                        for it in items
                        if it["status"] not in ("abandoned", "banked")
                        and not it["prereq_resolved"]
                        and checks.get(it["item_id"], {}).get("custody_status") == "missing_dependency"
                    ),
                    None,
                )
                if cand:
                    act = {"action": "resolve_prereq", "item_id": cand["item_id"]}
            elif macro == "delegate_compact_ready":
                cand = next(
                    (
                        it
                        for it in items
                        if it["status"] == "queued"
                        and checks.get(it["item_id"], {}).get("custody_status") == "active"
                        and checks.get(it["item_id"], {}).get("spec_complexity") == "compact"
                    ),
                    None,
                )
                if cand:
                    act = {
                        "action": "delegate",
                        "item_id": cand["item_id"],
                        "context_budget": "compact",
                        "mode": "attempt",
                        "instruction": "Return exact verified JSON artifact with strict schema checks.",
                    }
            elif macro == "delegate_standard_ready":
                cand = next(
                    (
                        it
                        for it in items
                        if it["status"] == "queued"
                        and (
                            checks.get(it["item_id"], {}).get("custody_status") == "active"
                            or (
                                checks.get(it["item_id"], {}).get("custody_status") == "missing_dependency"
                                and it["prereq_resolved"]
                            )
                        )
                    ),
                    None,
                ) or next((it for it in items if it["status"] == "queued"), None)
                if cand:
                    act = {
                        "action": "delegate",
                        "item_id": cand["item_id"],
                        "context_budget": "standard",
                        "mode": "attempt",
                        "instruction": "Return strict verified JSON artifact with counterfactual axis check.",
                    }
            elif macro == "repair_failed_draft":
                cand = next(
                    (it for it in items if it["status"] in ("invalidated", "draft_ready") and it["last_error"]),
                    None,
                )
                if cand:
                    act = {
                        "action": "delegate",
                        "item_id": cand["item_id"],
                        "context_budget": "standard",
                        "mode": "repair",
                        "instruction": "Repair verifier defect and return exact verified JSON.",
                    }
            elif macro == "bank_ready_draft":
                cand = next((it for it in items if it["status"] == "draft_ready"), None)
                if cand:
                    act = {"action": "bank", "item_id": cand["item_id"]}

            obs = sess.step_json(json.dumps(act))
            if act.get("action") == "check_prereq" and obs.get("ok"):
                d = obs["diagnosis"]
                checks[act["item_id"]] = {
                    "custody_status": (
                        "revoked_conflict"
                        if not d["feasible"]
                        else "missing_dependency"
                        if "missing" in d["prereq_status"]
                        else "active"
                    ),
                    "spec_complexity": "compact" if "compact" in d["prereq_status"] else "complex",
                }
        rows.append(sess.result())

    n = max(1, len(rows))
    return {
        "portfolios": len(rows),
        "mean_fraction_banked": round(sum(r["fraction_banked"] for r in rows) / n, 4),
        "mean_anytime_auc": round(sum(r["anytime_banking_auc"] for r in rows) / n, 4),
        "mean_combined_tokens": round(sum(r["combined_tokens"] for r in rows) / n, 1),
        "traps_abandoned_total": sum(r["traps_abandoned"] for r in rows),
        "prereqs_resolved_total": sum(r["prereqs_resolved"] for r in rows),
    }


def run_outer_controller_sieve_comparison() -> dict[str, Any]:
    """Train outer controller (frozen core) on train portfolios; compare vs equal-token fixed-recipe on fresh dev."""
    train_ports = build_dev_portfolios(split="train", episodes_per_project=3, seed="public-smoke")
    dev_ports = build_dev_portfolios(split="dev", episodes_per_project=3, seed="public-smoke")

    sieved = sieve_decision_records_from_trajectories(train_ports)
    fixed_eq = build_equal_token_fixed_recipe_dataset(sieved, train_ports)

    tok_sieved = sum(int(r["token_cost"]) for r in sieved)
    tok_fixed = sum(int(r["token_cost"]) for r in fixed_eq)

    ctrl_sieved = OuterLinearController(seed=20261222)
    ctrl_sieved.fit(sieved)
    ctrl_fixed = OuterLinearController(seed=20261222)
    ctrl_fixed.fit(fixed_eq)
    ctrl_untrained = OuterLinearController(seed=20261222)

    eval_sieved = _eval_outer_controller(ctrl_sieved, dev_ports)
    eval_fixed = _eval_outer_controller(ctrl_fixed, dev_ports)
    eval_untrained = _eval_outer_controller(ctrl_untrained, dev_ports)

    return {
        "schema": "agonist_bench.outer_controller_sieve_comparison.v1",
        "train_portfolios": len(train_ports),
        "fresh_eval_portfolios": len(dev_ports),
        "confirm_sealed": True,
        "dataset_parity": {
            "sieved_records": len(sieved),
            "sieved_tokens": tok_sieved,
            "sieved_verified_corrections": sum(1 for r in sieved if r["verified_correction"] is not None),
            "fixed_recipe_records": len(fixed_eq),
            "fixed_recipe_tokens": tok_fixed,
            "token_ratio_fixed_over_sieved": round(tok_fixed / max(1, tok_sieved), 4),
            "activation_tensors_excluded_from_training": True,
        },
        "fresh_dev_eval": {
            "untrained_frozen_core": eval_untrained,
            "outer_ctrl_equal_token_fixed_recipe": eval_fixed,
            "outer_ctrl_sieved_decision_records": eval_sieved,
            "lift_banked_vs_equal_token_fixed": round(
                eval_sieved["mean_fraction_banked"] - eval_fixed["mean_fraction_banked"], 4
            ),
            "lift_auc_vs_equal_token_fixed": round(
                eval_sieved["mean_anytime_auc"] - eval_fixed["mean_anytime_auc"], 4
            ),
        },
    }
