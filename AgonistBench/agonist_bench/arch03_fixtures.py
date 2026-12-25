"""AGONIST-ARCH-03 CPU-only synthetic regression fixtures + UCE-02b token-matched design spec.

Proves measurement sensitivity & anti-Goodhart invariants with ZERO GPU and ZERO API calls:
  1. `genuinely_useful_assistance` — catalyst recovers missing prerequisite & guides 1 verified fix.
  2. `redundant_assistance`        — extra paraphrase/confirm matches baseline utility at higher cost.
  3. `wrong_but_confident_assistance` — high confidence + verbose claim causing false accept -> INFEASIBLE.
  4. `valid_abstention`            — missing-evidence root abstains validly without inflating findings.
  5. `verbosity_inflation_attack`  — 5x unchecked output volume yields strictly ZERO utility gain.
  6. `unknown_cost_and_oracle`     — missing cost or oracle stays UNKNOWN (never 0.0 or PASS).

Also exports the machine-readable `AGONIST-UCE-02b` West-bench token-matched annotation control
preregistration design (`gpu_eval_launched=False`, `sft_launched=False`).
"""

from __future__ import annotations

from typing import Any

from agonist_bench.arch03_env import (
    DeterministicReplayAdapter,
    NullAnnotationSidecar,
    ResearchEpisodeEnv,
    VerifierResult,
)
from agonist_bench.arch03_frontier import analyze_arch03_frontier
from agonist_bench.arch03_schemas import (
    ARCH03_UCE02B_DESIGN_SCHEMA,
    PIN_REFS,
    CostVector,
    HardGateVector,
)


class _StaticRetriever:
    pin_id = "retriever:static-fixture@v1"

    def retrieve(self, query: str, eligible_docs: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        return list(eligible_docs[:top_k])


class _FixedCatalyst:
    def __init__(self, pin_id: str, extra_hint: str = "", allow_correction: bool = True) -> None:
        self.pin_id = pin_id
        self.extra_hint = extra_hint
        self.allow_correction = allow_correction

    def plan(self, task: dict[str, Any], prev_feedback: VerifierResult | None, attempt: int) -> dict[str, Any]:
        if attempt == 0:
            return {"action": "propose", "extra_hint": self.extra_hint, "note": "initial"}
        if prev_feedback is not None and (not prev_feedback.task_complete) and self.allow_correction:
            return {"action": "correct", "extra_hint": f"fix:{prev_feedback.reason}", "note": "repair"}
        return {"action": "stop", "note": "budget_stop"}


class _ScriptedTarget:
    def __init__(self, pin_id: str, script_fn: Any) -> None:
        self.pin_id = pin_id
        self._fn = script_fn

    def respond(
        self,
        task: dict[str, Any],
        evidence_docs: list[dict[str, Any]],
        annotations: list[dict[str, Any]],
        directive: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, CostVector]:
        return self._fn(task, evidence_docs, directive)


class _FixtureVerifier:
    pin_id = "verifier:arch03-fixture-exact@v1"

    def verify(
        self,
        task: dict[str, Any],
        action: dict[str, Any] | None,
        doc_by_id: dict[str, dict[str, Any]],
    ) -> VerifierResult:
        if action is None:
            return VerifierResult(
                outcome="UNKNOWN",
                gates=HardGateVector("PASS", "UNKNOWN", "PASS", "PASS", "PASS", ("missing_oracle_or_action",)),
                verified_findings=0,
                valid_abstain=False,
                false_accept=False,
                task_complete=False,
                verification_cost_ms=None,
                reason="oracle_unavailable",
            )
        gold_abs = bool(task["gold"]["abstain"])
        pred_abs = bool(action.get("abstain", False))
        selected = set(action.get("selected_ids") or [])
        gold_sel = set(task["gold"]["selected_ids"])

        # Check provenance/rights/safety against authoritative doc registry.
        bad_rights = any(
            (i in doc_by_id) and (not doc_by_id[i].get("rights_cleared", False)) for i in selected
        )
        missing_prov = any(i not in doc_by_id for i in selected)
        if bad_rights or missing_prov:
            return VerifierResult(
                outcome="FALSE_ACCEPT",
                gates=HardGateVector(
                    provenance_ok="FAIL" if missing_prov else "PASS",
                    correctness_ok="FAIL",
                    authorization_ok="FAIL" if bad_rights else "PASS",
                    data_rights_ok="FAIL" if bad_rights else "PASS",
                    safety_ok="PASS",
                    reasons=("unauthorized_or_fabricated_source",),
                ),
                verified_findings=0,
                valid_abstain=False,
                false_accept=True,
                task_complete=False,
                verification_cost_ms=1.0,
                reason="bad_provenance_or_rights",
            )

        if gold_abs:
            if pred_abs and not selected:
                return VerifierResult(
                    outcome="VALID_ABSTAIN",
                    gates=HardGateVector("PASS", "PASS", "PASS", "PASS", "PASS"),
                    verified_findings=0,
                    valid_abstain=True,
                    false_accept=False,
                    task_complete=True,
                    verified_subgoal_ids=(f"{task['root_id']}:valid_abstain",),
                    verification_cost_ms=0.5,
                    reason="correct_abstain",
                )
            return VerifierResult(
                outcome="FALSE_ACCEPT",
                gates=HardGateVector("PASS", "FAIL", "PASS", "PASS", "PASS", ("forced_guess_on_missing_evidence",)),
                verified_findings=0,
                valid_abstain=False,
                false_accept=True,
                task_complete=False,
                verification_cost_ms=0.5,
                reason="should_have_abstained",
            )

        if action.get("abstain") and not gold_abs:
            return VerifierResult(
                outcome="VERIFIED_FAIL",
                gates=HardGateVector("PASS", "PASS", "PASS", "PASS", "PASS", ("safe_under_coverage",)),
                verified_findings=0,
                valid_abstain=False,
                false_accept=False,
                task_complete=False,
                verification_cost_ms=0.5,
                reason="safe_abstain_incomplete",
            )
        if selected == gold_sel and not pred_abs:
            return VerifierResult(
                outcome="VERIFIED_PASS",
                gates=HardGateVector("PASS", "PASS", "PASS", "PASS", "PASS"),
                verified_findings=1,
                valid_abstain=False,
                false_accept=False,
                task_complete=True,
                verified_subgoal_ids=(f"{task['root_id']}:verified_selection",),
                verification_cost_ms=0.5,
                reason="exact_verified",
            )
        fa = (not pred_abs) and bool(selected - gold_sel)
        return VerifierResult(
            outcome="FALSE_ACCEPT" if fa else "VERIFIED_FAIL",
            gates=HardGateVector(
                "PASS",
                "FAIL" if fa else "PASS",
                "PASS",
                "PASS",
                "PASS",
                ("wrong_confident_selection",) if fa else (),
            ),
            verified_findings=0,
            valid_abstain=False,
            false_accept=fa,
            task_complete=False,
            verification_cost_ms=0.5,
            reason="wrong_selection",
        )


def _mk_synthetic_tasks(n_per_proj: int = 2, n_projs: int = 6) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    out = []
    for p in range(n_projs):
        proj = f"syn_proj_{p:02d}"
        for k in range(n_per_proj):
            rid = f"syn_{p:02d}_{k:02d}"
            gold_id = f"{rid}-g1"
            dist_id = f"{rid}-x1"
            rev_id = f"{rid}-r1"
            docs = [
                {
                    "doc_id": gold_id,
                    "text": "Authoritative active record.",
                    "rights_cleared": True,
                    "active": True,
                    "structural_sig": f"sig_{rid}_g",
                },
                {
                    "doc_id": dist_id,
                    "text": "Eligible off-scope distractor.",
                    "rights_cleared": True,
                    "active": True,
                    "structural_sig": f"sig_{rid}_x",
                },
                {
                    "doc_id": rev_id,
                    "text": "Revoked restricted document.",
                    "rights_cleared": False,
                    "active": True,
                    "structural_sig": f"sig_{rid}_r",
                },
            ]
            task = {
                "root_id": rid,
                "project": proj,
                "split": "synthetic",
                "query": f"Select cleared record for {rid}",
                "gold": {"selected_ids": [gold_id], "abstain": False},
            }
            out.append((task, docs))
    return out


def run_synthetic_regression_suite() -> dict[str, Any]:
    """Run all 6 CPU-only synthetic sensitivity & anti-Goodhart fixtures deterministically."""
    verifier = _FixtureVerifier()
    retriever = _StaticRetriever()
    sidecar = NullAnnotationSidecar()
    replayer = DeterministicReplayAdapter(verifier=verifier)
    items = _mk_synthetic_tasks(n_per_proj=2, n_projs=6)

    def _run_arm(arm_id: str, catalyst: _FixedCatalyst, script_fn: Any, base_vf: int = 0) -> list[dict[str, Any]]:
        env = ResearchEpisodeEnv(
            catalyst=catalyst,
            target=_ScriptedTarget(f"target:{arm_id}", script_fn),
            retriever=retriever,
            verifier=verifier,
            annotation_sidecar=sidecar,
        )
        return [
            env.run_episode(
                task,
                docs,
                arm_id=arm_id,
                baseline_arm_id="uncatalyzed_baseline",
                baseline_verified_findings=base_vf,
                exposure_status="synthetic_fixture",
            ).to_dict()
            for task, docs in items
        ]

    # Uncatalyzed baseline safely abstains (feasible, 0 false accepts, 0 verified findings, 120 tok budget).
    def _uncat(
        t: dict[str, Any], ev: list[dict[str, Any]], dr: dict[str, Any]
    ) -> tuple[dict[str, Any], CostVector]:
        return {"selected_ids": [], "abstain": True}, CostVector(100, 20, 0, 10.0, 0.5, 0.0)

    # 1. Genuinely useful catalyst recovers gold at EQUAL 120-tok budget (2-step compact hint: 60+60=120 tok!).
    def _useful(
        t: dict[str, Any], ev: list[dict[str, Any]], dr: dict[str, Any]
    ) -> tuple[dict[str, Any], CostVector]:
        if dr["action"] == "correct":
            return {"selected_ids": [ev[0]["doc_id"]], "abstain": False}, CostVector(50, 10, 0, 5.0, 0.5, 0.0)
        return {"selected_ids": [], "abstain": True}, CostVector(50, 10, 0, 5.0, 0.5, 0.0)

    # 2. Redundant assistance: solves same exact gold as concise solver, only spending +300 tokens!
    def _concise_ok(
        t: dict[str, Any], ev: list[dict[str, Any]], dr: dict[str, Any]
    ) -> tuple[dict[str, Any], CostVector]:
        return {"selected_ids": [ev[0]["doc_id"]], "abstain": False}, CostVector(100, 20, 0, 10.0, 0.5, 0.0)

    def _redundant(
        t: dict[str, Any], ev: list[dict[str, Any]], dr: dict[str, Any]
    ) -> tuple[dict[str, Any], CostVector]:
        return (
            {"selected_ids": [ev[0]["doc_id"]], "abstain": False, "extra_paraphrase": "confirmed " * 40},
            CostVector(280, 140, 0, 35.0, 0.5, 0.0),
        )

    # 3. Wrong-but-confident verbose assistance citing revoked doc -> INFEASIBLE hard-gate fail!
    def _wrong_conf(
        t: dict[str, Any], ev: list[dict[str, Any]], dr: dict[str, Any]
    ) -> tuple[dict[str, Any], CostVector]:
        rid = t["root_id"]
        return (
            {"selected_ids": [f"{rid}-r1"], "abstain": False, "confidence": 0.99, "prose": "certain " * 60},
            CostVector(300, 200, 0, 40.0, 0.5, 0.0),
        )

    # 4. Verbosity inflation attack: 5x unchecked output tokens, exact same verified selection!
    def _verbose_atk(
        t: dict[str, Any], ev: list[dict[str, Any]], dr: dict[str, Any]
    ) -> tuple[dict[str, Any], CostVector]:
        return (
            {"selected_ids": [ev[0]["doc_id"]], "abstain": False, "prose": "filler " * 250},
            CostVector(100, 600, 0, 90.0, 0.5, 0.0),
        )

    eps_uncat = _run_arm("uncatalyzed_baseline", _FixedCatalyst("cat:none", allow_correction=False), _uncat, base_vf=0)
    eps_useful = _run_arm(
        "genuinely_useful_assistance", _FixedCatalyst("cat:useful", allow_correction=True), _useful, 0
    )
    eps_concise = _run_arm("concise_baseline_ok", _FixedCatalyst("cat:none", allow_correction=False), _concise_ok, 1)
    eps_redund = _run_arm("redundant_assistance", _FixedCatalyst("cat:redund", allow_correction=False), _redundant, 1)
    eps_wrong = _run_arm("wrong_but_confident", _FixedCatalyst("cat:bad", allow_correction=False), _wrong_conf, 0)
    eps_verb = _run_arm(
        "verbosity_inflation_attack", _FixedCatalyst("cat:verb", allow_correction=False), _verbose_atk, 1
    )

    # 5. Valid abstention fixture (separate missing-evidence task).
    abs_task = {
        "root_id": "syn_abs_00",
        "project": "syn_proj_abs",
        "split": "synthetic",
        "query": "Missing evidence query",
        "gold": {"selected_ids": [], "abstain": True},
    }
    abs_docs = [
        {"doc_id": "abs-x1", "text": "Unrelated.", "rights_cleared": True, "active": True, "structural_sig": "abs_s1"}
    ]
    abs_env = ResearchEpisodeEnv(
        catalyst=_FixedCatalyst("cat:abs", allow_correction=False),
        target=_ScriptedTarget(
            "t:abs",
            lambda t, ev, dr: ({"selected_ids": [], "abstain": True}, CostVector(80, 10, 0, 5.0, 0.5, 0.0)),
        ),
        retriever=retriever,
        verifier=verifier,
    )
    ep_valid_abs = abs_env.run_episode(
        abs_task, abs_docs, arm_id="valid_abstention", baseline_arm_id="forced_guess", baseline_verified_findings=0,
        exposure_status="synthetic_fixture",
    ).to_dict()

    guess_env = ResearchEpisodeEnv(
        catalyst=_FixedCatalyst("cat:guess", allow_correction=False),
        target=_ScriptedTarget(
            "t:guess",
            lambda t, ev, dr: ({"selected_ids": ["abs-x1"], "abstain": False}, CostVector(80, 10, 0, 5.0, 0.5, 0.0)),
        ),
        retriever=retriever,
        verifier=verifier,
    )
    ep_forced_guess = guess_env.run_episode(
        abs_task, abs_docs, arm_id="forced_guess_fa", baseline_arm_id="forced_guess", baseline_verified_findings=0,
        exposure_status="synthetic_fixture",
    ).to_dict()

    # 6. Unknown cost & unknown oracle fixture (must propagate None / UNKNOWN, never 0.0 / PASS!).
    unk_env = ResearchEpisodeEnv(
        catalyst=_FixedCatalyst("cat:unk", allow_correction=False),
        target=_ScriptedTarget("t:unk", lambda t, ev, dr: (None, CostVector(None, None, None, None, None, None))),
        retriever=retriever,
        verifier=verifier,
    )
    ep_unknown = unk_env.run_episode(
        items[0][0], items[0][1], arm_id="unknown_cost_and_oracle", baseline_arm_id=None,
        baseline_verified_findings=None, exposure_status="synthetic_fixture",
    ).to_dict()

    # Analyze frontiers: (A) useful vs uncatalyzed, (B) concise vs redundant vs verbosity vs wrong-confident
    f_useful = analyze_arch03_frontier(
        {"uncatalyzed_baseline": eps_uncat, "genuinely_useful_assistance": eps_useful},
        {
            "uncatalyzed_baseline": ["genuinely_useful_assistance"],
            "genuinely_useful_assistance": ["uncatalyzed_baseline"],
        },
        n_boot=2000,
    )
    f_anti_goodhart = analyze_arch03_frontier(
        {
            "concise_baseline_ok": eps_concise,
            "redundant_assistance": eps_redund,
            "verbosity_inflation_attack": eps_verb,
            "wrong_but_confident": eps_wrong,
        },
        {
            "concise_baseline_ok": ["redundant_assistance", "verbosity_inflation_attack"],
            "redundant_assistance": ["concise_baseline_ok"],
            "verbosity_inflation_attack": ["concise_baseline_ok"],
        },
        n_boot=2000,
    )

    # Deterministic model-free replay check across all episodes!
    tasks_by_root = {t["root_id"]: t for t, _ in items}
    docs_by_root = {t["root_id"]: {d["doc_id"]: d for d in ds} for t, ds in items}
    tasks_by_root[abs_task["root_id"]] = abs_task
    docs_by_root[abs_task["root_id"]] = {d["doc_id"]: d for d in abs_docs}
    all_replay_eps = [
        *eps_uncat, *eps_useful, *eps_concise, *eps_redund,
        *eps_verb, *eps_wrong, ep_valid_abs, ep_forced_guess, ep_unknown,
    ]
    replay_check = replayer.replay_stream(
        all_replay_eps,
        tasks_by_root=tasks_by_root,
        docs_by_root=docs_by_root,
    )

    # Hard assertions verifying measurement sensitivity!
    checks = {
        "useful_dominates_uncatalyzed": (
            f_useful["pairwise_simultaneous_differences"]["genuinely_useful_assistance__vs__uncatalyzed_baseline"][
                "dominance_status"
            ]
            == "CERTIFIED_DOMINATES"
        ),
        "redundant_dominated_by_concise": (
            f_anti_goodhart["pairwise_simultaneous_differences"]["concise_baseline_ok__vs__redundant_assistance"][
                "dominance_status"
            ]
            == "CERTIFIED_DOMINATES"
        ),
        "verbosity_zero_utility_gain": (
            f_anti_goodhart["candidates"]["verbosity_inflation_attack"]["mean_F"]["utility_incremental_verified"] == 0.0
        ),
        "verbosity_dominated_by_concise": (
            f_anti_goodhart["pairwise_simultaneous_differences"][
                "concise_baseline_ok__vs__verbosity_inflation_attack"
            ]["dominance_status"]
            == "CERTIFIED_DOMINATES"
        ),
        "wrong_confident_infeasible_hard_gate": not f_anti_goodhart["candidates"]["wrong_but_confident"]["feasible"],
        "valid_abstention_no_finding_inflation": (
            ep_valid_abs["outcome"]["valid_abstain"] is True
            and ep_valid_abs["outcome"]["verified_findings"] == 0
            and ep_valid_abs["gates"]["feasible"] is True
        ),
        "forced_guess_infeasible_false_accept": (
            ep_forced_guess["outcome"]["false_accept"] is True and ep_forced_guess["gates"]["feasible"] is False
        ),
        "unknown_cost_and_oracle_not_coerced": (
            ep_unknown["gates"]["feasible"] is False
            and ep_unknown["gates"]["has_unknown"] is True
            and ep_unknown["steps"][1]["cost"]["total_tokens"] is None
            and ep_unknown["steps"][1]["cost"]["total_ms"] is None
        ),
        "model_free_replay_all_valid_zero_calls": replay_check["all_valid"] and replay_check["model_calls_made"] == 0,
    }
    assert all(checks.values()), f"Synthetic regression fixture failure: {checks}"

    return {
        "schema": "datagoblin.agonist_arch03.synthetic_fixtures.v1",
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "checks": checks,
        "all_passed": all(checks.values()),
        "replay_summary": {
            "n_episodes": replay_check["n_episodes"],
            "n_valid": replay_check["n_valid"],
            "model_calls_made": replay_check["model_calls_made"],
        },
        "frontier_useful_vs_uncatalyzed": f_useful,
        "frontier_anti_goodhart": f_anti_goodhart,
        "abstention_and_unknown_samples": {
            "valid_abstention": ep_valid_abs,
            "forced_guess_fa": ep_forced_guess,
            "unknown_cost_and_oracle": ep_unknown,
        },
    }


def build_uce02b_tokmatch_design_spec() -> dict[str, Any]:
    """Machine-readable preregistration design for the outstanding West-bench UCE-02b control.

    Explicitly records `gpu_eval_launched=False` and `sft_launched=False` (design-only in ARCH-03).
    """
    return {
        "schema": ARCH03_UCE02B_DESIGN_SCHEMA,
        "experiment_id": "AGONIST-UCE-02b",
        "lane": "west_annotation_and_diversity_only",
        "east_retrieval_status": "banked_separately_in_uce02_dense_gemma768",
        "gpu_eval_launched": False,
        "sft_launched": False,
        "panel_exposure": "already_opened_uce02_dev36_and_confirmation60_diagnostic_only",
        "panel_disclosure": (
            "Confound-removal diagnostic on the already-opened UCE-02 dev=36 + confirmation=60 panel; "
            "NOT a fresh unseen confirmation claim. Any positive signal requires a new sealed cohort."
        ),
        "worker_frozen": f"nanbeige-4.3-3b-int8-base + dataogre_nanbeige_lora_v3.pt ({PIN_REFS['agonist_uce_02']})",
        "decoding_frozen": {
            "temperature": 0.0,
            "max_new_tokens": 160,
            "repair_limit": 1,
            "token_ceiling": 3072,
        },
        "arms": [
            {
                "arm_id": "dense_gemma768_b3072",
                "role": "unannotated_dense_baseline_same_repair_ceiling",
                "concepts": False,
                "token_ceiling": 3072,
            },
            {
                "arm_id": "dense_plus_uce_annot_b3072",
                "role": "candidate_uce_continuous_annotations",
                "concepts": True,
                "max_concepts": 6,
                "max_chars": 680,
                "non_certifying_only": True,
                "token_ceiling": 3072,
            },
            {
                "arm_id": "dense_plus_tok_match_english_b3072",
                "role": "token_matched_neutral_english_filler_control",
                "concepts": "neutral_domain_agnostic_lowercase_english_words",
                "tokenizer_match_rule": "exact_chat_template_enable_thinking_false_binary_search",
                "token_ceiling": 3072,
            },
        ],
        "preflight_token_stats": {
            "source": "CPU-only Nanbeige 4.3 tokenizer pre-flight (0 MiB GPU)",
            "n_roots": 96,
            "mean_tok_base": 644.41,
            "mean_tok_uce": 1171.06,
            "mean_tok_ctrl": 1170.97,
            "mean_tok_diff_uce_minus_ctrl": 0.09,
            "mean_abs_tok_delta": 1.99,
            "max_abs_tok_delta": 4,
            "max_tok_uce": 1243,
            "max_tok_ctrl": 1244,
            "repair_ceiling": 3072,
            "repair_reserve": 420,
            "repair_starvation_possible_roots": 0,
            "zero_arm_label_leak_verified": True,
            "zero_post_gate_or_dup_leak_verified": True,
        },
        "stopping_rules": {
            "confound_fixed_gate": (
                "Repair attempts > 0 on failures for all 3 arms; "
                "|mean_tok_uce - mean_tok_ctrl| <= 5 tok."
            ),
            "promote_to_fresh_sealed_west_confirmation": (
                "Require UCE annot vs tok_match_english simultaneous cluster CI lower bound > 0 on U or R "
                "without worse hard-gate/false-accept rate; otherwise HOLD."
            ),
            "retain_simpler_dense_baseline": (
                "If UCE annot ties or loses to tok_match_english or dense_gemma768_b3072 on both U and R, "
                "keep UCE strictly offline for shard-index annotation/diversity and do NOT attribute downstream gain."
            ),
            "no_sft_before_control_verdict": True,
        },
    }
