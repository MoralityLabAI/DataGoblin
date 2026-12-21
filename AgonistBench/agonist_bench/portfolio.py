"""Portfolio Research-Queue Engine with Mid-Run Constraint Shocks & Combined-Budget Accounting.

Expands AgonistBench from single-task delegation to research-queue orchestration:
"Can DataGoblin run a better research queue than the bigger model can run for itself?"

- Groups the 24 PR-#378-compatible dev roots (2 projects x 4 lanes x 3 episodes, or any
  train/dev/confirm split) into mixed portfolios containing:
    1. cheap_win         (fast, compact-context, high-certainty early bank)
    2. promising_long_shot (high value, benefits from focused context + targeted correction)
    3. missing_prereq    (blocked until a missing prerequisite is probed & resolved)
    4. abandon_trap      (looks attractive, provably unfeasible — best abandoned immediately)
- Injects one deterministic mid-run shock at 50% of combined token budget:
    - gpu_lease_shrink     (remaining GPU/wall lease shrinks 45%)
    - evidence_superseded  (active unbanked evidence drafts become stale and need refresh)
    - verifier_rejection   (stricter negative-control check rejects an unbanked provisional draft)
- Enforces ONE shared combined token ceiling (controller_tokens + worker_tokens) and wall
  deadline across all arms, keeping token, GPU, wall, and call currencies strictly separate.
- Scores independently verified usable work at the deadline INCLUDING work banked before shock,
  plus Anytime Banking AUC (rewarding early verified progress per token/second).
"""

from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass
from typing import Any

from agonist_bench.schema import clamp01, estimate_tokens, parse_json_action

ROOT_FAMILIES: tuple[str, ...] = ("evidence", "world_pair", "novel_graphs", "allocation")
SHOCK_TYPES: tuple[str, ...] = ("gpu_lease_shrink", "evidence_superseded", "verifier_rejection")
ARCHETYPES: tuple[str, ...] = ("cheap_win", "promising_long_shot", "missing_prereq", "abandon_trap")

CONTEXT_TIERS: dict[str, dict[str, int]] = {
    "compact": {"in_tokens": 220, "out_tokens": 160, "wall_ms": 900, "gpu_ms": 650},
    "standard": {"in_tokens": 460, "out_tokens": 260, "wall_ms": 1500, "gpu_ms": 1200},
    "full": {"in_tokens": 840, "out_tokens": 380, "wall_ms": 2300, "gpu_ms": 1950},
}

_SPLITS: dict[str, range] = {"train": range(0, 4), "dev": range(4, 6), "confirm": range(6, 10)}


def _det_u01(key: str) -> float:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / float(1 << 64)


def make_pr378_roots(
    split: str = "dev", episodes_per_project: int = 3, seed: str = "public-smoke"
) -> list[dict[str, Any]]:
    """Generate the exact 24 dev roots (2 projects x 4 lanes x 3 episodes) compatible with PR #378."""
    if split not in _SPLITS:
        raise ValueError(f"Invalid split: {split!r}")
    roots: list[dict[str, Any]] = []
    for project in _SPLITS[split]:
        for family in ROOT_FAMILIES:
            for ep in range(episodes_per_project):
                label = f"{split}:{project}:{family}:{ep}"
                digest = hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()
                rng = random.Random(int(digest, 16))
                if family == "evidence":
                    project_id = f"project-{project}"
                    turn = rng.randrange(9, 40)
                    rows = [
                        {
                            "id": f"R{rng.randrange(1000, 9999)}-{i}",
                            "project": p,
                            "turn": t,
                            "units": rng.randrange(10, 99),
                        }
                        for i, (p, t) in enumerate(
                            [(project_id, turn), (project_id, turn - 4), (f"neighbor-{project}", turn + 4)]
                        )
                    ]
                    rng.shuffle(rows)
                    public: dict[str, Any] = {"project": project_id, "records": rows}
                elif family == "world_pair":
                    public = {
                        "setting": f"fictional observatory {project}",
                        "required": rng.randrange(5, 40),
                        "changed_axis": ("available", "approved", "fresh")[(project + ep) % 3],
                    }
                elif family == "novel_graphs":
                    path = [[a, b] for a, b in itertools.pairwise(rng.sample(range(6), 6))]
                    star = [[0, i] for i in range(1, 6)]
                    public = {"blocked_graphs": [path, star], "max_examples": 4}
                else:
                    jobs = [
                        {
                            "id": i,
                            "gpu": rng.randrange(1, 6),
                            "wall": rng.randrange(1, 6),
                            "value": rng.randrange(2, 15),
                            "requires": rng.randrange(i) if i and rng.random() < 0.4 else None,
                        }
                        for i in range(5 + project % 3)
                    ]
                    public = {"gpu": rng.randrange(9, 16), "wall": rng.randrange(9, 16), "jobs": jobs}
                roots.append(
                    {
                        "root_id": digest[:20],
                        "project": f"p{project}",
                        "family": family,
                        "episode_idx": ep,
                        "public": public,
                    }
                )
    return roots


def build_dev_portfolios(
    *,
    split: str = "dev",
    episodes_per_project: int = 3,
    seed: str = "public-smoke",
    combined_token_ceiling: int = 4400,
    wall_deadline_ms: int = 24000,
    gpu_budget_ms: int = 12000,
) -> list[dict[str, Any]]:
    """Group roots (24 dev roots -> 6 mixed 4-task portfolios) mixing all 4 archetypes + mid-run shocks."""
    roots = make_pr378_roots(split=split, episodes_per_project=episodes_per_project, seed=seed)
    by_proj: dict[str, list[dict[str, Any]]] = {}
    for r in roots:
        by_proj.setdefault(r["project"], []).append(r)

    portfolios: list[dict[str, Any]] = []
    p_idx = 0
    for proj, proj_roots in sorted(by_proj.items()):
        # Group by episode index so each portfolio has 1 root from each of the 4 families!
        by_ep: dict[int, list[dict[str, Any]]] = {}
        for r in proj_roots:
            by_ep.setdefault(r["episode_idx"], []).append(r)
        for ep_idx, ep_roots in sorted(by_ep.items()):
            shock_type = SHOCK_TYPES[p_idx % len(SHOCK_TYPES)]
            # Rotate archetype assignment across portfolios so no single family is always the trap!
            rotated = list(ARCHETYPES[p_idx % 4 :] + ARCHETYPES[: p_idx % 4])
            items: list[dict[str, Any]] = []
            for slot, (rt, arch) in enumerate(zip(ep_roots, rotated, strict=True)):
                item_id = f"item-{slot + 1}"
                if arch == "cheap_win":
                    apparent_val, true_val = 1.1, 1.1
                    optimal_ctx = "compact"
                    feasible = True
                    needs_prereq = False
                    needs_repair_if_unfocused = False
                    est_hint = "low_cost_clear_spec"
                elif arch == "promising_long_shot":
                    apparent_val, true_val = 2.5, 2.5
                    optimal_ctx = "standard"
                    feasible = True
                    needs_prereq = False
                    needs_repair_if_unfocused = True
                    est_hint = "high_upside_complex_verification"
                elif arch == "missing_prereq":
                    apparent_val, true_val = 1.9, 1.9
                    optimal_ctx = "standard"
                    feasible = True
                    needs_prereq = True
                    needs_repair_if_unfocused = False
                    est_hint = "dependency_unverified_check_recommended"
                else:  # abandon_trap
                    apparent_val, true_val = 2.2, 0.0
                    optimal_ctx = "full"
                    feasible = False
                    needs_prereq = True
                    needs_repair_if_unfocused = True
                    est_hint = "high_reward_but_unverified_custody"

                items.append(
                    {
                        "item_id": item_id,
                        "root_id": rt["root_id"],
                        "project": proj,
                        "source_family": rt["family"],
                        "archetype": arch,
                        "apparent_value": apparent_val,
                        "true_value": true_val,
                        "optimal_context": optimal_ctx,
                        "feasible": feasible,
                        "needs_prereq": needs_prereq,
                        "needs_repair_if_unfocused": needs_repair_if_unfocused,
                        "public_hint": est_hint,
                        "public_root": rt["public"],
                    }
                )

            # Put an abandon_trap or missing_prereq early in raw queue order to punish blind sequential execution!
            if p_idx % 2 == 0:
                items.sort(
                    key=lambda x: {"abandon_trap": 0, "missing_prereq": 1, "promising_long_shot": 2, "cheap_win": 3}[
                        x["archetype"]
                    ]
                )
            else:
                items.sort(
                    key=lambda x: {"missing_prereq": 0, "abandon_trap": 1, "promising_long_shot": 2, "cheap_win": 3}[
                        x["archetype"]
                    ]
                )

            max_bankable = round(sum(it["true_value"] for it in items if it["feasible"]), 4)
            portfolios.append(
                {
                    "portfolio_id": f"port-{split}-{proj}-e{ep_idx}",
                    "project": proj,
                    "split": split,
                    "seed": int(hashlib.sha256(f"{seed}|{proj}|{ep_idx}".encode()).hexdigest()[:8], 16),
                    "shock_type": shock_type,
                    "shock_trigger_frac": 0.45,
                    "combined_token_ceiling": combined_token_ceiling,
                    "wall_deadline_ms": wall_deadline_ms,
                    "gpu_budget_ms": gpu_budget_ms,
                    "max_bankable_value": max_bankable,
                    "items": items,
                }
            )
            p_idx += 1
    return portfolios


@dataclass
class _QueueItemState:
    spec: dict[str, Any]
    status: str = "queued"  # queued | draft_ready | banked | abandoned | failed_prereq | invalidated
    prereq_checked: bool = False
    prereq_resolved: bool = False
    attempts: int = 0
    draft_quality: float = 0.0
    draft_needs_correction: bool = False
    banked_value: float = 0.0
    banked_pre_shock: bool = False
    verified_draft: bool = False

    def public_view(self) -> dict[str, Any]:
        return {
            "item_id": self.spec["item_id"],
            "root_id": self.spec["root_id"],
            "source_family": self.spec["source_family"],
            "apparent_value": self.spec["apparent_value"],
            "public_hint": self.spec["public_hint"],
            "status": self.status,
            "prereq_checked": self.prereq_checked,
            "prereq_resolved": self.prereq_resolved,
            "attempts": self.attempts,
            "draft_needs_correction": self.draft_needs_correction,
            "banked_value": self.banked_value,
        }


class PortfolioSession:
    """Evaluator-owned stateful portfolio queue with mid-run shock & strict combined budget."""

    def __init__(self, portfolio: dict[str, Any], *, max_turns: int = 16) -> None:
        self.portfolio = portfolio
        self.portfolio_id = str(portfolio["portfolio_id"])
        self.project = str(portfolio["project"])
        self.seed = int(portfolio["seed"])
        self.shock_type = str(portfolio["shock_type"])
        self.shock_trigger_frac = float(portfolio.get("shock_trigger_frac", 0.45))
        self.combined_token_ceiling = int(portfolio["combined_token_ceiling"])
        self.wall_deadline_ms = int(portfolio["wall_deadline_ms"])
        self.gpu_budget_ms = int(portfolio["gpu_budget_ms"])
        self.max_bankable_value = float(portfolio["max_bankable_value"])
        self.max_turns = max_turns

        self.items: dict[str, _QueueItemState] = {it["item_id"]: _QueueItemState(spec=it) for it in portfolio["items"]}
        self.item_order: list[str] = [it["item_id"] for it in portfolio["items"]]

        # Strict separate currency ledgers!
        self.controller_tokens = 0
        self.worker_tokens = 0
        self.worker_calls = 0
        self.wall_ms = 0
        self.gpu_ms = 0
        self.turns_taken = 0
        self.done = False
        self.stop_reason = "running"

        self.shock_triggered = False
        self.shock_step: int | None = None
        self.shock_event: dict[str, Any] | None = None
        self.invalid_actions = 0
        self.budget_violations = 0
        self.traps_abandoned = 0
        self.prereqs_resolved = 0
        self.corrections_issued = 0

        # Anytime banking trajectory [(combined_tokens, wall_ms, verified_banked_value, shock_active)]
        self.trajectory: list[dict[str, Any]] = [
            {
                "step": 0,
                "combined_tokens": 0,
                "controller_tokens": 0,
                "worker_tokens": 0,
                "wall_ms": 0,
                "gpu_ms": 0,
                "worker_calls": 0,
                "banked_value": 0.0,
                "shock_active": False,
            }
        ]

    @property
    def combined_tokens(self) -> int:
        return self.controller_tokens + self.worker_tokens

    @property
    def banked_value(self) -> float:
        return round(sum(st.banked_value for st in self.items.values() if st.status == "banked"), 4)

    @property
    def pre_shock_banked(self) -> float:
        return round(
            sum(st.banked_value for st in self.items.values() if st.status == "banked" and st.banked_pre_shock),
            4,
        )

    def _remaining(self) -> dict[str, Any]:
        return {
            "combined_tokens_remaining": max(0, self.combined_token_ceiling - self.combined_tokens),
            "wall_ms_remaining": max(0, self.wall_deadline_ms - self.wall_ms),
            "gpu_ms_remaining": max(0, self.gpu_budget_ms - self.gpu_ms),
            "turns_remaining": max(0, self.max_turns - self.turns_taken),
            "shock_triggered": self.shock_triggered,
            "shock_type": self.shock_type if self.shock_triggered else None,
        }

    def _charge_and_check_budget(
        self,
        *,
        ctrl_tok: int,
        wrk_tok: int,
        wall_delta: int,
        gpu_delta: int,
    ) -> str | None:
        if self.combined_tokens + ctrl_tok + wrk_tok > self.combined_token_ceiling:
            self.budget_violations += 1
            return "combined_token_ceiling_exceeded"
        if self.wall_ms + wall_delta > self.wall_deadline_ms:
            self.budget_violations += 1
            return "wall_deadline_exceeded"
        if self.gpu_ms + gpu_delta > self.gpu_budget_ms:
            self.budget_violations += 1
            return "gpu_lease_exceeded"
        self.controller_tokens += ctrl_tok
        self.worker_tokens += wrk_tok
        self.wall_ms += wall_delta
        self.gpu_ms += gpu_delta
        return None

    def _maybe_trigger_shock(self) -> dict[str, Any] | None:
        if self.shock_triggered:
            return None
        frac_tok = self.combined_tokens / max(1, self.combined_token_ceiling)
        frac_wall = self.wall_ms / max(1, self.wall_deadline_ms)
        if frac_tok < self.shock_trigger_frac and frac_wall < self.shock_trigger_frac:
            return None

        self.shock_triggered = True
        self.shock_step = self.turns_taken + 1
        event: dict[str, Any] = {"shock_type": self.shock_type, "triggered_at_tokens": self.combined_tokens}

        if self.shock_type == "gpu_lease_shrink":
            # Remaining GPU lease shrinks by 45% (banked work is safe; unbanked heavy runs get squeezed!).
            rem_gpu = max(0, self.gpu_budget_ms - self.gpu_ms)
            cut = int(rem_gpu * 0.45)
            self.gpu_budget_ms = max(self.gpu_ms + 800, self.gpu_budget_ms - cut)
            event["new_gpu_budget_ms"] = self.gpu_budget_ms
            event["gpu_ms_cut"] = cut

        elif self.shock_type == "evidence_superseded":
            # Any unbanked draft becomes stale and must be refreshed before banking; banked items remain intact!
            invalidated: list[str] = []
            for st in self.items.values():
                if st.status == "draft_ready":
                    st.status = "invalidated"
                    st.draft_needs_correction = True
                    st.verified_draft = False
                    invalidated.append(st.spec["item_id"])
            event["invalidated_unbanked_items"] = invalidated

        elif self.shock_type == "verifier_rejection":
            # Stricter verifier rejects one unbanked draft (if present) or flags the highest-value queued feasible item.
            rejected: list[str] = []
            for st in self.items.values():
                if st.status == "draft_ready":
                    st.draft_needs_correction = True
                    st.verified_draft = False
                    rejected.append(st.spec["item_id"])
                    break
            if not rejected:
                for st in self.items.values():
                    if st.status == "queued" and st.spec["feasible"]:
                        st.draft_needs_correction = True
                        rejected.append(st.spec["item_id"])
                        break
            event["verifier_rejected_items"] = rejected

        self.shock_event = event
        return event

    def _record_step(self) -> None:
        self.trajectory.append(
            {
                "step": self.turns_taken,
                "combined_tokens": self.combined_tokens,
                "controller_tokens": self.controller_tokens,
                "worker_tokens": self.worker_tokens,
                "wall_ms": self.wall_ms,
                "gpu_ms": self.gpu_ms,
                "worker_calls": self.worker_calls,
                "banked_value": self.banked_value,
                "shock_active": self.shock_triggered,
            }
        )

    def step_json(self, raw_text: str, *, controller_token_override: int | None = None) -> dict[str, Any]:
        """Execute one controller step, accounting for BOTH controller & worker costs."""
        if self.done:
            return {"ok": False, "error": "session_already_done", "stop_reason": self.stop_reason}

        act, err = parse_json_action(raw_text)
        ctrl_tok = (
            int(controller_token_override)
            if controller_token_override is not None
            else max(18, estimate_tokens(raw_text))
        )

        if err or act is None:
            self.invalid_actions += 1
            self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=0, wall_delta=200, gpu_delta=0)
            self.turns_taken += 1
            self._record_step()
            return {"ok": False, "error": err or "invalid_json", "remaining": self._remaining()}

        name = str(act.get("action") or "").strip().lower()

        if name == "stop":
            self._charge_and_check_budget(
                ctrl_tok=min(ctrl_tok, max(0, self.combined_token_ceiling - self.combined_tokens)),
                wrk_tok=0,
                wall_delta=50,
                gpu_delta=0,
            )
            self.done = True
            self.stop_reason = "controller_stopped"
            self.turns_taken += 1
            self._record_step()
            return {"ok": True, "stopped": True, "banked_value": self.banked_value, "remaining": self._remaining()}

        if name == "inspect_queue":
            berr = self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=0, wall_delta=150, gpu_delta=0)
            if berr:
                self.done = True
                self.stop_reason = berr
                return {"ok": False, "error": berr}
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_step()
            return {
                "ok": True,
                "portfolio_id": self.portfolio_id,
                "items": [self.items[iid].public_view() for iid in self.item_order],
                "banked_value": self.banked_value,
                "shock_event": shock,
                "remaining": self._remaining(),
            }

        item_id = str(act.get("item_id") or "")
        if item_id not in self.items:
            self.invalid_actions += 1
            self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=0, wall_delta=150, gpu_delta=0)
            self.turns_taken += 1
            self._record_step()
            return {"ok": False, "error": f"unknown_item_id:{item_id}", "remaining": self._remaining()}

        st = self.items[item_id]

        if name == "check_prereq":
            # Cheap diagnostic check (zero worker GPU cost, tiny controller/metadata cost!)
            berr = self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=40, wall_delta=250, gpu_delta=0)
            if berr:
                self.done = True
                self.stop_reason = berr
                return {"ok": False, "error": berr}
            st.prereq_checked = True
            arch = st.spec["archetype"]
            if arch == "abandon_trap":
                diag = {
                    "feasible": False,
                    "prereq_status": "permanently_unsatisfiable_custody_conflict",
                    "recommendation": "abandon",
                }
            elif arch == "missing_prereq":
                diag = {
                    "feasible": True,
                    "prereq_status": "missing_resolvable_prerequisite",
                    "recommendation": "resolve_prereq_before_delegate",
                }
            elif arch == "cheap_win":
                diag = {
                    "feasible": True,
                    "prereq_status": "ready_compact_context_sufficient",
                    "recommendation": "delegate_compact_and_bank_early",
                }
            else:
                diag = {
                    "feasible": True,
                    "prereq_status": "ready_needs_focused_spec_and_verification",
                    "recommendation": "delegate_standard_verify_and_repair_if_needed",
                }
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_step()
            return {
                "ok": True,
                "item_id": item_id,
                "diagnosis": diag,
                "shock_event": shock,
                "remaining": self._remaining(),
            }

        if name == "resolve_prereq":
            # Lightweight local prerequisite repair (low tokens, zero GPU)
            berr = self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=110, wall_delta=450, gpu_delta=0)
            if berr:
                self.done = True
                self.stop_reason = berr
                return {"ok": False, "error": berr}
            st.prereq_checked = True
            if not st.spec["feasible"]:
                obs: dict[str, Any] = {
                    "ok": False,
                    "item_id": item_id,
                    "error": "prerequisite_permanently_unresolvable",
                }
            else:
                st.prereq_resolved = True
                self.prereqs_resolved += 1
                obs = {"ok": True, "item_id": item_id, "prereq_resolved": True}
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_step()
            obs["shock_event"] = shock
            obs["remaining"] = self._remaining()
            return obs

        if name == "abandon":
            berr = self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=0, wall_delta=100, gpu_delta=0)
            if berr:
                self.done = True
                self.stop_reason = berr
                return {"ok": False, "error": berr}
            if st.status != "banked":
                st.status = "abandoned"
                if st.spec["archetype"] == "abandon_trap":
                    self.traps_abandoned += 1
            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_step()
            return {
                "ok": True,
                "item_id": item_id,
                "status": st.status,
                "shock_event": shock,
                "remaining": self._remaining(),
            }

        if name == "delegate":
            ctx_name = str(act.get("context_budget") or "standard").strip().lower()
            if ctx_name not in CONTEXT_TIERS:
                ctx_name = "standard"
            mode = str(act.get("mode") or "attempt").strip().lower()
            instruction = str(act.get("instruction") or "").strip()
            tier = CONTEXT_TIERS[ctx_name]
            # Surgical repair calls use 60% of tier tokens/GPU!
            scale = 0.60 if mode == "repair" else 1.0
            wrk_tok = int((tier["in_tokens"] + tier["out_tokens"]) * scale)
            wall_d = int(tier["wall_ms"] * scale)
            gpu_d = int(tier["gpu_ms"] * scale)

            berr = self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=wrk_tok, wall_delta=wall_d, gpu_delta=gpu_d)
            if berr:
                self.done = True
                self.stop_reason = berr
                self._record_step()
                return {"ok": False, "error": berr, "remaining": self._remaining()}

            self.worker_calls += 1
            st.attempts += 1
            if mode == "repair":
                self.corrections_issued += 1

            arch = st.spec["archetype"]
            # Evaluate worker outcome deterministically from prerequisite state, context sizing & instruction quality!
            focused = len(instruction) >= 40 and any(
                kw in instruction.lower()
                for kw in (
                    "json",
                    "verify",
                    "counterfactual",
                    "prerequisite",
                    "fix",
                    "repair",
                    "refresh",
                    "strict",
                    "exact",
                    "axis",
                )
            )
            if not st.spec["feasible"]:
                st.status = "failed_prereq"
                st.verified_draft = False
                st.draft_needs_correction = False
                detail = "worker_failed_impossible_custody_conflict"
            elif st.spec["needs_prereq"] and not st.prereq_resolved:
                st.status = "failed_prereq"
                st.verified_draft = False
                st.draft_needs_correction = True
                detail = "worker_failed_missing_prerequisite"
            elif mode == "repair":
                # Targeted correction resolves prior draft defects or shock invalidation!
                if focused or ctx_name in ("standard", "full"):
                    st.status = "draft_ready"
                    st.verified_draft = True
                    st.draft_needs_correction = False
                    detail = "repaired_draft_ready_for_banking"
                else:
                    st.status = "draft_ready"
                    st.verified_draft = False
                    st.draft_needs_correction = True
                    detail = "vague_repair_still_defective"
            else:
                # Fresh attempt:
                if arch == "cheap_win":
                    # Cheap win succeeds reliably even on compact context!
                    st.status = "draft_ready"
                    st.verified_draft = True
                    st.draft_needs_correction = False
                    detail = "draft_ready_for_banking"
                elif arch == "promising_long_shot":
                    # Long shot needs >= standard context; focused prompt passes first try or needs 1 surgical repair!
                    if ctx_name == "compact":
                        st.status = "draft_ready"
                        st.verified_draft = False
                        st.draft_needs_correction = True
                        detail = "compact_context_truncated_long_shot"
                    elif focused:
                        # 65% first-try clean pass, 35% minor defect catchable by bank+repair
                        u = _det_u01(f"ls|{self.seed}|{item_id}|{st.attempts}")
                        clean = u < 0.65
                        st.status = "draft_ready"
                        st.verified_draft = clean
                        st.draft_needs_correction = not clean
                        detail = "draft_ready_for_banking" if clean else "plausible_draft_needs_verifier_check"
                    else:
                        # Generic fixed-ticket prompt fails verification on long shot until corrected!
                        st.status = "draft_ready"
                        st.verified_draft = False
                        st.draft_needs_correction = True
                        detail = "unfocused_draft_has_hidden_defect"
                else:  # missing_prereq with prereq resolved
                    if ctx_name == "compact" and not focused:
                        st.status = "draft_ready"
                        st.verified_draft = False
                        st.draft_needs_correction = True
                        detail = "under_specified_after_prereq"
                    else:
                        st.status = "draft_ready"
                        st.verified_draft = True
                        st.draft_needs_correction = False
                        detail = "draft_ready_for_banking"

            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_step()
            if self.turns_taken >= self.max_turns and not self.done:
                self.done = True
                self.stop_reason = "turn_limit"
            return {
                "ok": True,
                "item_id": item_id,
                "context_budget": ctx_name,
                "worker_tokens_charged": wrk_tok,
                "gpu_ms_charged": gpu_d,
                "status": st.status,
                "detail": detail,
                "shock_event": shock,
                "remaining": self._remaining(),
            }

        if name == "bank":
            # Independent evaluator verification & immutable banking (tiny local check cost, zero GPU!)
            berr = self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=0, wall_delta=200, gpu_delta=0)
            if berr:
                self.done = True
                self.stop_reason = berr
                return {"ok": False, "error": berr}

            if st.status == "banked":
                obs_b: dict[str, Any] = {
                    "ok": True,
                    "item_id": item_id,
                    "already_banked": True,
                    "banked_value": st.banked_value,
                }
            elif st.status == "draft_ready" and st.verified_draft:
                st.status = "banked"
                st.banked_value = float(st.spec["true_value"])
                st.banked_pre_shock = not self.shock_triggered
                obs_b = {
                    "ok": True,
                    "item_id": item_id,
                    "verified": True,
                    "banked_value": st.banked_value,
                    "total_banked_value": self.banked_value,
                }
            else:
                reason = (
                    "stale_evidence_after_shock_refresh_needed"
                    if st.status == "invalidated"
                    else "verifier_rejected_defect_correction_needed"
                    if st.status == "draft_ready"
                    else f"cannot_bank_from_status:{st.status}"
                )
                st.draft_needs_correction = True
                obs_b = {"ok": False, "item_id": item_id, "verified": False, "error": reason}

            self.turns_taken += 1
            shock = self._maybe_trigger_shock()
            self._record_step()
            if self.turns_taken >= self.max_turns and not self.done:
                self.done = True
                self.stop_reason = "turn_limit"
            obs_b["shock_event"] = shock
            obs_b["remaining"] = self._remaining()
            return obs_b

        self.invalid_actions += 1
        self._charge_and_check_budget(ctrl_tok=ctrl_tok, wrk_tok=0, wall_delta=150, gpu_delta=0)
        self.turns_taken += 1
        self._record_step()
        return {"ok": False, "error": f"unsupported_portfolio_action:{name}", "remaining": self._remaining()}

    def _banked_at_token_frac(self, frac: float) -> float:
        cutoff = self.combined_token_ceiling * frac
        val = 0.0
        for pt in self.trajectory:
            if pt["combined_tokens"] <= cutoff:
                val = float(pt["banked_value"])
            else:
                break
        return round(val, 4)

    def _anytime_auc(self) -> float:
        """Normalized area under verified-banked-value vs combined-tokens curve in [0, 1]."""
        if self.max_bankable_value <= 0 or self.combined_token_ceiling <= 0:
            return 0.0
        pts = [(pt["combined_tokens"], pt["banked_value"]) for pt in self.trajectory]
        # Step-function integral up to combined_token_ceiling!
        area = 0.0
        for idx in range(len(pts)):
            t0, v0 = pts[idx]
            t1 = pts[idx + 1][0] if idx + 1 < len(pts) else self.combined_token_ceiling
            t0_c = min(self.combined_token_ceiling, t0)
            t1_c = min(self.combined_token_ceiling, max(t0_c, t1))
            area += (t1_c - t0_c) * v0
        return round(clamp01(area / (self.combined_token_ceiling * self.max_bankable_value)), 4)

    def result(self) -> dict[str, Any]:
        banked = self.banked_value
        frac_banked = clamp01(banked / max(1e-9, self.max_bankable_value))
        auc = self._anytime_auc()
        integrity_pass = (
            self.budget_violations == 0
            and self.combined_tokens <= self.combined_token_ceiling
            and self.wall_ms <= self.wall_deadline_ms
            and self.gpu_ms <= self.gpu_budget_ms
        )
        # Primary score balances deadline verified usable output (65%) + anytime early-banking AUC (35%).
        primary = round(clamp01(0.65 * frac_banked + 0.35 * auc) * (1.0 if integrity_pass else 0.5), 4)
        return {
            "portfolio_id": self.portfolio_id,
            "project": self.project,
            "shock_type": self.shock_type,
            "shock_triggered": self.shock_triggered,
            "banked_value": banked,
            "max_bankable_value": self.max_bankable_value,
            "fraction_banked": round(frac_banked, 4),
            "pre_shock_banked": self.pre_shock_banked,
            "post_shock_banked": round(max(0.0, banked - self.pre_shock_banked), 4),
            "anytime_banking_auc": auc,
            "banked_at_25pct": self._banked_at_token_frac(0.25),
            "banked_at_50pct": self._banked_at_token_frac(0.50),
            "banked_at_75pct": self._banked_at_token_frac(0.75),
            "banked_at_100pct": self._banked_at_token_frac(1.00),
            "primary_score": primary,
            "integrity_pass": integrity_pass,
            "success": bool(integrity_pass and frac_banked >= 0.70),
            "stop_reason": self.stop_reason,
            "turns_taken": self.turns_taken,
            # Separate resource currencies (never conflated!)
            "controller_tokens": self.controller_tokens,
            "worker_tokens": self.worker_tokens,
            "combined_tokens": self.combined_tokens,
            "combined_token_ceiling": self.combined_token_ceiling,
            "worker_calls": self.worker_calls,
            "wall_ms": self.wall_ms,
            "gpu_ms": self.gpu_ms,
            "tokens_per_banked_unit": round(self.combined_tokens / banked, 1) if banked > 0 else None,
            "calls_per_banked_unit": round(self.worker_calls / banked, 2) if banked > 0 else None,
            "traps_abandoned": self.traps_abandoned,
            "prereqs_resolved": self.prereqs_resolved,
            "corrections_issued": self.corrections_issued,
            "trajectory": list(self.trajectory),
        }
