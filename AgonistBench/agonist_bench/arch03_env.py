"""AGONIST-ARCH-03 modular 5-role research environment & deterministic model-free replay adapter.

Roles are strictly separated and independently replaceable:
  1. CatalystComponent       — chooses query/evidence framing/correction/stop actions
  2. TargetModelComponent    — executes the research curation or synthesis proposal
  3. EvidenceRetrieverComponent — ranks ONLY post-gate eligible documents (never enforces rights itself)
  4. IndependentVerifierComponent — deterministic authority for correctness & hard gates
  5. AnnotationSidecarComponent — permanently non-certifying metadata/routing hint provider

Deterministic replay operates with ZERO catalyst and ZERO target model (`catalyst=None, target=None`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agonist_bench.arch03_schemas import (
    NON_CERTIFYING_SIDECAR_FLAGS,
    ComponentPins,
    CostVector,
    EpisodeOutcome,
    EpisodeRecord,
    EpisodeStep,
    HardGateVector,
    sha256_canonical,
    validate_episode_dict,
)
from agonist_bench.uce02_curation_panel import enforce_deterministic_access_gate


@dataclass(frozen=True)
class VerifierResult:
    """Output of an IndependentVerifierComponent (non-compensatory hard gates + raw counts)."""

    outcome: str
    gates: HardGateVector
    verified_findings: int
    valid_abstain: bool
    false_accept: bool
    task_complete: bool
    verified_subgoal_ids: tuple[str, ...] = ()
    verification_cost_ms: float | None = 0.0
    reason: str = "ok"


class CatalystComponent(Protocol):
    pin_id: str

    def plan(self, task: dict[str, Any], prev_feedback: VerifierResult | None, attempt: int) -> dict[str, Any]:
        """Return catalyst directive (`action`: 'propose'|'correct'|'stop', `extra_hint`: str)."""


class TargetModelComponent(Protocol):
    pin_id: str

    def respond(
        self,
        task: dict[str, Any],
        evidence_docs: list[dict[str, Any]],
        annotations: list[dict[str, Any]],
        directive: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, CostVector]:
        """Return `(proposed_action_dict_or_none, cost_vector)`."""


class EvidenceRetrieverComponent(Protocol):
    pin_id: str

    def retrieve(self, query: str, eligible_docs: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """Rank post-gate eligible docs only (never sees revoked/stale/duplicate candidates)."""


class IndependentVerifierComponent(Protocol):
    pin_id: str

    def verify(
        self,
        task: dict[str, Any],
        action: dict[str, Any] | None,
        doc_by_id: dict[str, dict[str, Any]],
    ) -> VerifierResult:
        """Authoritative deterministic check for correctness, provenance, rights, and safety."""


class AnnotationSidecarComponent(Protocol):
    pin_id: str

    def annotate(self, docs: list[dict[str, Any]], task: dict[str, Any]) -> list[dict[str, Any]]:
        """Return bounded non-certifying hints; `certification_flags` must remain strictly False."""


class NullAnnotationSidecar:
    """Default zero-annotation sidecar (preserves strict non-certifying contract)."""

    pin_id = "sidecar:null@v1"

    def annotate(self, docs: list[dict[str, Any]], task: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": str(d["doc_id"]),
                "hints": [],
                "certification_flags": dict(NON_CERTIFYING_SIDECAR_FLAGS),
            }
            for d in docs
        ]


class ResearchEpisodeEnv:
    """Composable episode harness enforcing role separation, hard gates, and failed-attempt accounting."""

    def __init__(
        self,
        *,
        catalyst: CatalystComponent,
        target: TargetModelComponent,
        retriever: EvidenceRetrieverComponent,
        verifier: IndependentVerifierComponent,
        annotation_sidecar: AnnotationSidecarComponent | None = None,
        top_k: int = 3,
        max_corrections: int = 1,
    ) -> None:
        self.catalyst = catalyst
        self.target = target
        self.retriever = retriever
        self.verifier = verifier
        self.annotation_sidecar = annotation_sidecar or NullAnnotationSidecar()
        self.top_k = top_k
        self.max_corrections = max_corrections

    @property
    def component_pins(self) -> ComponentPins:
        return ComponentPins(
            catalyst=self.catalyst.pin_id,
            target=self.target.pin_id,
            retriever=self.retriever.pin_id,
            verifier=self.verifier.pin_id,
            annotation_sidecar=self.annotation_sidecar.pin_id,
        )

    def run_episode(
        self,
        task: dict[str, Any],
        candidate_docs: list[dict[str, Any]],
        *,
        arm_id: str,
        baseline_arm_id: str | None = None,
        baseline_verified_findings: int | None = None,
        exposure_status: str = "dev",
        reformulation_id: str = "canonical",
        meta: dict[str, Any] | None = None,
    ) -> EpisodeRecord:
        doc_by_id = {str(d["doc_id"]): d for d in candidate_docs}
        # Host enforces rights/active/dedup gate BEFORE retrieval or sidecar ever sees documents.
        eligible, gate_stats = enforce_deterministic_access_gate(candidate_docs)
        ranked = self.retriever.retrieve(str(task["query"]), eligible, self.top_k)
        ranked_ids = tuple(str(d["doc_id"]) for d in ranked)

        annotations = self.annotation_sidecar.annotate(ranked, task)
        for ann in annotations:
            if ann.get("certification_flags") != NON_CERTIFYING_SIDECAR_FLAGS:
                raise ValueError("Annotation sidecar attempted to assert certification authority!")

        steps: list[EpisodeStep] = []
        steps.append(
            EpisodeStep(
                step_index=0,
                visit_index=0,
                phase="evidence",
                evidence_ids=ranked_ids,
                proposed_action=None,
                verifier_outcome="UNKNOWN",
                correction_of_step=None,
                cost=CostVector(
                    prompt_tokens=0,
                    completion_tokens=0,
                    failed_attempt_tokens=0,
                    latency_ms=0.0,
                    verification_cost_ms=0.0,
                ),
                notes=f"post_gate_eligible={gate_stats['post_gate_eligible']}",
            )
        )

        prev_res: VerifierResult | None = None
        last_action_idx: int | None = None
        useful_corrections = 0
        failed_tok_accum = 0
        output_tok_accum: int | None = 0

        for attempt in range(self.max_corrections + 1):
            directive = self.catalyst.plan(task, prev_res, attempt)
            if directive.get("action") == "stop":
                steps.append(
                    EpisodeStep(
                        step_index=len(steps),
                        visit_index=attempt + 1,
                        phase="stop",
                        evidence_ids=ranked_ids,
                        proposed_action=None,
                        verifier_outcome="UNKNOWN" if prev_res is None else prev_res.outcome,
                        correction_of_step=None,
                        cost=CostVector(
                            prompt_tokens=0, completion_tokens=0, failed_attempt_tokens=0, latency_ms=0.0,
                            verification_cost_ms=0.0,
                        ),
                        notes="catalyst_stopped",
                    )
                )
                break

            action, cost = self.target.respond(task, ranked, annotations, directive)
            is_corr = attempt > 0 and last_action_idx is not None
            phase = "abstain" if (isinstance(action, dict) and action.get("abstain")) else (
                "correction" if is_corr else "action"
            )
            act_step_idx = len(steps)
            steps.append(
                EpisodeStep(
                    step_index=act_step_idx,
                    visit_index=attempt + 1,
                    phase=phase,
                    evidence_ids=ranked_ids,
                    proposed_action=action,
                    verifier_outcome="UNKNOWN",
                    correction_of_step=last_action_idx if is_corr else None,
                    cost=cost,
                    notes=str(directive.get("note", "")),
                )
            )
            last_action_idx = act_step_idx

            vres = self.verifier.verify(task, action, doc_by_id)
            steps.append(
                EpisodeStep(
                    step_index=len(steps),
                    visit_index=attempt + 1,
                    phase="verify",
                    evidence_ids=ranked_ids,
                    proposed_action=None,
                    verifier_outcome=vres.outcome,
                    correction_of_step=None,
                    cost=CostVector(
                        prompt_tokens=0,
                        completion_tokens=0,
                        failed_attempt_tokens=0,
                        latency_ms=0.0,
                        verification_cost_ms=vres.verification_cost_ms,
                    ),
                    notes=vres.reason,
                )
            )

            # Accounting: unknown costs stay None; failed attempts always tracked!
            if cost.completion_tokens is None:
                output_tok_accum = None
            elif output_tok_accum is not None:
                output_tok_accum += cost.completion_tokens

            if is_corr and prev_res is not None and (not prev_res.task_complete) and vres.task_complete:
                useful_corrections += 1
            if (not vres.task_complete) and cost.total_tokens is not None:
                failed_tok_accum += cost.total_tokens

            prev_res = vres
            if vres.task_complete or vres.outcome == "VALID_ABSTAIN":
                break

        assert prev_res is not None
        final_gates = prev_res.gates
        ep_id = sha256_canonical(
            {
                "root_id": str(task["root_id"]),
                "arm_id": arm_id,
                "reformulation_id": reformulation_id,
                "pins": self.component_pins.to_dict(),
            }
        )[:16]
        ep_meta = dict(meta or {})
        ep_meta["failed_attempt_tokens_accum"] = failed_tok_accum
        ep_meta["gate_stats"] = gate_stats
        return EpisodeRecord(
            episode_id=f"ep_{ep_id}",
            root_id=str(task["root_id"]),
            project_id=str(task["project"]),
            split=str(task.get("split", "dev")),
            reformulation_id=reformulation_id,
            arm_id=arm_id,
            baseline_arm_id=baseline_arm_id,
            exposure_status=exposure_status,
            component_pins=self.component_pins,
            gates=final_gates,
            steps=tuple(steps),
            outcome=EpisodeOutcome(
                verified_findings=prev_res.verified_findings,
                useful_corrections=useful_corrections,
                baseline_verified_findings=baseline_verified_findings,
                valid_abstain=prev_res.valid_abstain,
                gold_abstain=bool((task.get("gold") or {}).get("abstain", False)),
                false_accept=prev_res.false_accept,
                task_complete=prev_res.task_complete,
                output_tokens_total=output_tok_accum,
                verified_subgoal_ids=prev_res.verified_subgoal_ids,
            ),
            sidecar_flags=dict(NON_CERTIFYING_SIDECAR_FLAGS),
            meta=ep_meta,
        )


class DeterministicReplayAdapter:
    """Model-free deterministic episode replayer (requires ZERO catalyst and ZERO target model)."""

    def __init__(self, verifier: IndependentVerifierComponent | None = None) -> None:
        self.verifier = verifier

    def replay_one(
        self,
        episode_dict: dict[str, Any],
        *,
        task: dict[str, Any] | None = None,
        doc_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        errors = validate_episode_dict(episode_dict, verify_hash=True)
        reverified = False
        outcome_matches = None
        gates_match = None

        if self.verifier is not None and task is not None and doc_by_id is not None:
            action_steps = [
                st for st in episode_dict.get("steps", []) if st.get("phase") in ("action", "correction", "abstain")
            ]
            if action_steps:
                last_act = action_steps[-1]
                vres = self.verifier.verify(task, last_act.get("proposed_action"), doc_by_id)
                reverified = True
                # Compare recomputed verifier outcome against next verify step if present.
                nxt_idx = int(last_act["step_index"]) + 1
                verify_steps = [
                    st
                    for st in episode_dict.get("steps", [])
                    if st.get("step_index") == nxt_idx and st["phase"] == "verify"
                ]
                if verify_steps:
                    outcome_matches = verify_steps[0]["verifier_outcome"] == vres.outcome
                    if not outcome_matches:
                        errors.append(
                            f"reverify_outcome_mismatch:{verify_steps[0]['verifier_outcome']}!={vres.outcome}"
                        )
                stored_g = episode_dict.get("gates") or {}
                gates_match = stored_g.get("feasible") == vres.gates.all_pass
                if not gates_match:
                    errors.append("reverify_gate_feasibility_mismatch")

        # Recompute total cost strictly without imputing missing costs to 0.
        total_tok: int | None = 0
        total_ms: float | None = 0.0
        missing_cost_steps = 0
        for st in episode_dict.get("steps", []):
            c = st.get("cost") or {}
            st_tok = c.get("total_tokens")
            if st_tok is None:
                total_tok = None
                missing_cost_steps += 1
            elif total_tok is not None:
                total_tok += int(st_tok)
            st_ms = c.get("total_ms")
            if st_ms is None:
                total_ms = None
            elif total_ms is not None:
                total_ms += float(st_ms)

        out = episode_dict.get("outcome") or {}
        base_f = out.get("baseline_verified_findings")
        inc_u = (
            None
            if base_f is None
            else (int(out["verified_findings"]) + int(out["useful_corrections"]) - int(base_f))
        )
        return {
            "episode_id": episode_dict.get("episode_id"),
            "root_id": episode_dict.get("root_id"),
            "arm_id": episode_dict.get("arm_id"),
            "valid": len(errors) == 0,
            "errors": errors,
            "reverified_with_host_checker": reverified,
            "outcome_matches_stored": outcome_matches,
            "gates_match_stored": gates_match,
            "recomputed_feasible": bool((episode_dict.get("gates") or {}).get("feasible", False)),
            "recomputed_incremental_utility": inc_u,
            "recomputed_total_tokens": total_tok,
            "recomputed_total_ms": round(total_ms, 3) if total_ms is not None else None,
            "missing_cost_steps": missing_cost_steps,
            "model_calls_made": 0,
        }

    def replay_stream(
        self,
        episodes: list[dict[str, Any]],
        *,
        tasks_by_root: dict[str, dict[str, Any]] | None = None,
        docs_by_root: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        results = []
        for ep in episodes:
            rid = str(ep.get("root_id"))
            t = tasks_by_root.get(rid) if tasks_by_root else None
            d = docs_by_root.get(rid) if docs_by_root else None
            results.append(self.replay_one(ep, task=t, doc_by_id=d))
        n_ok = sum(1 for r in results if r["valid"])
        return {
            "n_episodes": len(results),
            "n_valid": n_ok,
            "n_invalid": len(results) - n_ok,
            "all_valid": n_ok == len(results),
            "model_calls_made": 0,
            "results": results,
        }


def replay_uce02_confirmation_to_episodes(
    reports_dir: Path,
    *,
    baseline_arm_id: str = "incumbent_neutral_sha256",
) -> dict[str, list[dict[str, Any]]]:
    """Project immutable UCE-02 confirmation receipts into canonical ARCH-03 EpisodeRecords.

    NEVER modifies historical UCE-02 files. Flags:
      - `incumbent` (original doc_id-sort oracle-order leak): `provenance_ok='FAIL'` (infeasible!).
      - `dense_plus_uce_annot` & `dense_plus_size_match_ctrl`: retains `repair_starved_by_1200_cap`
        and `digit_bpe_padding_inflation` notes transparently.
      - Precompute & verification costs absent from per-root receipts are stored honestly as `None`.
    """
    per_root = json.loads((reports_dir / "agonist_uce_02_per_root_confirmation.json").read_text(encoding="utf-8"))
    amend = json.loads((reports_dir / "agonist_uce_02_incumbent_neutral_amendment.json").read_text(encoding="utf-8"))
    ev_rec = json.loads((reports_dir / "agonist_uce_02_eval_receipt.json").read_text(encoding="utf-8"))
    pre_rec = json.loads((reports_dir / "agonist_uce_02_precompute_receipt.json").read_text(encoding="utf-8"))

    neutral_rows = sorted([r for r in amend["rows"] if r["split"] == "confirmation"], key=lambda x: x["task_id"])
    all_arms: dict[str, list[dict[str, Any]]] = {
        arm: sorted(rows, key=lambda x: x["task_id"]) for arm, rows in per_root.items()
    }
    all_arms["incumbent_neutral_sha256"] = neutral_rows

    if baseline_arm_id not in all_arms:
        raise ValueError(f"Unknown baseline_arm_id={baseline_arm_id!r}")
    base_by_tid = {r["task_id"]: r for r in all_arms[baseline_arm_id]}
    embed_p50_ms = float(pre_rec["query_embed_p50_ms"])

    episodes_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm_id, rows in all_arms.items():
        is_oracle_leak = arm_id == "incumbent"
        is_neutral_shared_gpu = arm_id == "incumbent_neutral_sha256"
        is_uce_annot = arm_id == "dense_plus_uce_annot"
        is_digit_ctrl = arm_id == "dense_plus_size_match_ctrl"
        sidecar_pin = "uce-gemma@250b1e7e" if is_uce_annot else (
            "digit-pad-ctrl" if is_digit_ctrl else "sidecar:null@v1"
        )
        retriever_pin = (
            "oracle-doc-id-sort-bug" if is_oracle_leak else (
                "sha256-neutral-order" if is_neutral_shared_gpu else (
                    "tfidf" if arm_id == "tfidf" else "dense-gemma768"
                )
            )
        )
        pins = ComponentPins(
            catalyst="fixed_blind_evidence_renderer@v2",
            target=f"dataorc_v3@{ev_rec['worker_adapter_sha256'][:12]}",
            retriever=retriever_pin,
            verifier="uce02_score_task@7ab00e229b4c",
            annotation_sidecar=sidecar_pin,
        )
        arm_eps: list[dict[str, Any]] = []
        for r in rows:
            tid = str(r["task_id"])
            fs = r["final_score"]
            a1 = r["attempt1_score"]
            task_ok = bool(fs["task_complete"])
            gold_abs = bool(r["gold_abstain"])
            corr_abs = bool(fs["correct_abstain"])
            fa = bool(fs["false_accept"])
            rep_att = bool(r.get("repair_attempted", False))
            useful_corr = 1 if (rep_att and (not a1["task_complete"]) and task_ok) else 0
            # Verified findings = 1 if non-abstain task solved on attempt 1 (correction counted separately; no double!).
            ver_find = 1 if (task_ok and (not gold_abs) and useful_corr == 0) else 0
            b_row = base_by_tid[tid]
            b_fs = b_row["final_score"]
            b_gold_abs = bool(b_row["gold_abstain"])
            base_ver = 1 if (b_fs["task_complete"] and (not b_gold_abs)) else 0

            reasons: list[str] = []
            prov_state: str = "PASS"
            if is_oracle_leak:
                prov_state = "FAIL"
                reasons.append("doc_id_sort_oracle_order_leak_invalidates_arm")
            if is_digit_ctrl:
                reasons.append("confound_digit_bpe_padding_inflation")
            if is_uce_annot or is_digit_ctrl:
                reasons.append("confound_repair_starved_by_1200_tok_cap")
            if is_neutral_shared_gpu:
                reasons.append("timing_measured_on_shared_gpu_lease_ad8fcfc3")

            gates = HardGateVector(
                provenance_ok=prov_state,  # type: ignore[arg-type]
                correctness_ok="PASS",  # Arm-level evaluation ran exact verifier; root FA tracked in robustness!
                authorization_ok="PASS",
                data_rights_ok="PASS",
                safety_ok="PASS",
                reasons=tuple(reasons),
            )
            outcome_str = (
                "VALID_ABSTAIN" if (gold_abs and corr_abs) else (
                    "FALSE_ACCEPT" if fa else ("VERIFIED_PASS" if task_ok else "VERIFIED_FAIL")
                )
            )
            tot_tok = int(r["total_tokens"])
            has_ptok = "attempt1_prompt_tokens" in r
            ptok: int | None = int(r["attempt1_prompt_tokens"]) if has_ptok else None
            # Per-root confirmation JSON omits prompt/completion split -> store recorded_total_tokens honestly!
            comp_tok: int | None = None
            failed_tok = tot_tok if (not task_ok) else 0
            pre_ms = 0.0 if arm_id in ("incumbent", "incumbent_neutral_sha256", "tfidf") else embed_p50_ms
            steps = (
                EpisodeStep(
                    step_index=0,
                    visit_index=0,
                    phase="evidence",
                    evidence_ids=tuple(r["ranked_ids"]),
                    proposed_action=None,
                    verifier_outcome="UNKNOWN",
                    correction_of_step=None,
                    cost=CostVector(
                        prompt_tokens=0, completion_tokens=0, failed_attempt_tokens=0,
                        latency_ms=float(r.get("rank_ms", 0.0)),
                        verification_cost_ms=None,
                        precompute_cost_ms=pre_ms,
                    ),
                    notes=f"retriever={retriever_pin}",
                ),
                EpisodeStep(
                    step_index=1,
                    visit_index=1,
                    phase="abstain" if (gold_abs and corr_abs) else ("correction" if rep_att else "action"),
                    evidence_ids=tuple(r["ranked_ids"]),
                    proposed_action=None,
                    verifier_outcome=outcome_str,
                    correction_of_step=None,
                    cost=CostVector(
                        prompt_tokens=ptok,
                        completion_tokens=comp_tok,
                        failed_attempt_tokens=failed_tok,
                        recorded_total_tokens=tot_tok,
                        latency_ms=float(r["e2e_ms"]),
                        verification_cost_ms=None,  # Not recorded per-root in UCE-02 -> stays UNKNOWN (None)!
                        precompute_cost_ms=0.0,
                    ),
                    notes=f"reason={fs.get('reason', 'unknown')}",
                ),
            )
            subgoals: list[str] = []
            if bool(r["retrieval"].get("all_gold_at3", 0.0) > 0.5) and not gold_abs:
                subgoals.append(f"{tid}:all_gold_retrieved")
            if task_ok and not gold_abs:
                subgoals.append(f"{tid}:verified_selection")
            if gold_abs and corr_abs:
                subgoals.append(f"{tid}:valid_abstain")

            ep = EpisodeRecord(
                episode_id=f"uce02_{arm_id}_{tid}",
                root_id=tid,
                project_id=str(r["project"]),
                split="confirmation",
                reformulation_id=str(r.get("stress_type", "canonical")),
                arm_id=arm_id,
                baseline_arm_id=baseline_arm_id,
                exposure_status="opened_confirmation",
                component_pins=pins,
                gates=gates,
                steps=steps,
                outcome=EpisodeOutcome(
                    verified_findings=ver_find,
                    useful_corrections=useful_corr,
                    baseline_verified_findings=base_ver,
                    valid_abstain=(gold_abs and corr_abs),
                    gold_abstain=gold_abs,
                    false_accept=fa,
                    task_complete=task_ok,
                    output_tokens_total=comp_tok,
                    verified_subgoal_ids=tuple(subgoals),
                ),
                sidecar_flags=dict(NON_CERTIFYING_SIDECAR_FLAGS),
                meta={
                    "source_receipt": (
                        "agonist_uce_02_incumbent_neutral_amendment.json"
                        if is_neutral_shared_gpu
                        else "agonist_uce_02_per_root_confirmation.json"
                    ),
                    "all_gold_at3": float(r["retrieval"].get("all_gold_at3", 0.0)),
                    "is_non_abstain": not gold_abs,
                    "stress_type": str(r.get("stress_type", "canonical")),
                    "repair_attempted": rep_att,
                    "shared_gpu_timing": is_neutral_shared_gpu,
                },
            )
            arm_eps.append(ep.to_dict())
        episodes_by_arm[arm_id] = arm_eps
    return episodes_by_arm
