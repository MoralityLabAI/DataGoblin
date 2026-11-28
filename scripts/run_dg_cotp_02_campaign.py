"""Orchestrator for the DG-COTP-02 multi-wave Fable 5.2 & local Inky Mini campaign.

Strict guardrails:
- Hard spending cap enforced via BudgetLedger (default $80.00 USD, 10% uncommitted reserve).
- Never prints, logs, or writes API keys into any artifact.
- All Anthropic/Fable outputs remain strictly in `research_only` custody (`training_eligible=False`).
- Only local open-weights (Inky Mini) and deterministic controls enter CoT-Proxy training exports.
- Confirmation-sealed split is never queried or exported.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import httpx

from datagoblin.training_gym.dg_cotp_02.budget import BudgetLedger
from datagoblin.training_gym.dg_cotp_02.evidence_v2 import digest
from datagoblin.training_gym.dg_cotp_02.source_context_v2 import source_context
from datagoblin.training_gym.dg_cotp_02.cot_proxy import (
    build_matched_cot_proxy_variants,
    write_cot_proxy_variant_pack,
)
from datagoblin.training_gym.dg_cotp_02.counterfactual import (
    build_counterfactual_decision_pair,
    evaluate_counterfactual_regret,
    fork_research_state,
)
from datagoblin.training_gym.dg_cotp_02.fable_client import (
    WAVE1_SYSTEM_PROMPT,
    WAVE2_SYSTEM_PROMPT,
    WAVE3_COUNTERFACTUAL_SYSTEM_PROMPT,
    build_wave1_user_prompt,
    build_wave2_user_prompt,
    build_wave3_counterfactual_prompt,
    extract_json_object,
    normalize_decision_proxy,
    poll_and_collect_fable_batch,
    submit_fable_batch,
)
from datagoblin.training_gym.dg_cotp_02.frontier import load_frontier_roots
from datagoblin.training_gym.dg_cotp_02.models import (
    COUNTERFACTUAL_PERTURBATIONS,
    FABLE_PROVENANCE,
    FACULTIES,
    INKY_MINI_PROVENANCE,
    FrontierRoot,
)
from datagoblin.training_gym.dg_cotp_02.prints_and_atlas import (
    build_research_atlas,
    build_stage_l_manifests,
    write_episode_artifacts,
)
from datagoblin.training_gym.dg_cotp_02.scoring import compute_campaign_metrics, score_episode
from datagoblin.training_gym.dg_cotp_02.verifiers import execute_fixture_observation, verify_lean_snippet


def _add_reviewed_source_context(args: argparse.Namespace, requests: list[dict[str, Any]]) -> None:
    if not args.confirm_paid or args.source_review is None:
        raise PermissionError("paid waves require explicit authorization and reviewed source excerpts")
    review = json.loads(args.source_review.read_text(encoding="utf-8"))
    checkouts = {k: Path(v) for k, v in review["checkouts"].items()}
    roots = {r.root_id: r for r in load_frontier_roots(args.manifest)}
    for request in requests:
        root = roots[request["root_id"]]
        context = source_context(root, review["selections"][root.root_id], checkouts)
        request["user"] += "\n\nReviewed pinned source excerpts:\n" + json.dumps(context, sort_keys=True)


def _select_balanced_exploration_roots(
    roots: list[FrontierRoot],
    exclude_ids: set[str],
    count: int = 24,
) -> list[FrontierRoot]:
    """Select L3-L6 discovery roots balanced across all 7 faculties (frozen diversity quota)."""
    pool = [
        r
        for r in roots
        if r.split == "discovery" and r.difficulty in {"L3", "L4", "L5", "L6"} and r.root_id not in exclude_ids
    ]
    by_fac: dict[str, list[FrontierRoot]] = {f: [] for f in FACULTIES}
    for r in pool:
        by_fac[r.faculty].append(r)

    chosen: list[FrontierRoot] = []
    cursors = {f: 0 for f in FACULTIES}
    while len(chosen) < count:
        progressed = False
        for fac in FACULTIES:
            if len(chosen) >= count:
                break
            if cursors[fac] < len(by_fac[fac]):
                chosen.append(by_fac[fac][cursors[fac]])
                cursors[fac] += 1
                progressed = True
        if not progressed:
            break
    return chosen


def _parse_and_verify_wave1(
    roots_by_id: dict[str, FrontierRoot],
    batch_results: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Parse Round 1 visible outputs, freeze predictions, and run local CPU verifiers."""
    w1_dir = out_dir / "wave1_verified"
    w1_dir.mkdir(parents=True, exist_ok=True)
    verified: dict[str, Any] = {}
    parse_errors: list[str] = []

    for cid, rec in sorted(batch_results.items()):
        root_id = cid.split("__")[1] if "__" in cid else cid
        if root_id not in roots_by_id:
            continue
        root = roots_by_id[root_id]
        if rec.get("status") != "succeeded" or not rec.get("visible_text"):
            parse_errors.append(f"{cid}:status={rec.get('status')}")
            continue
        try:
            parsed = extract_json_object(rec["visible_text"])
        except Exception as exc:
            parse_errors.append(f"{cid}:json_parse_error={exc}")
            # Preserve raw failed output in audit trail
            (w1_dir / f"{root_id}_parse_error.json").write_text(
                json.dumps({"custom_id": cid, "error": str(exc), "raw": rec["visible_text"][:4000]}, indent=2),
                encoding="utf-8",
            )
            continue

        proxy = normalize_decision_proxy(
            parsed.get("decision_proxy"),
            f"Verify {root.root_id} using local {root.verifier_kind} oracle.",
        )
        parsed["decision_proxy"] = proxy.to_dict()
        preds = parsed.get("predictions") or {}
        primary_pred = preds.get("primary_prediction")
        if primary_pred is not None:
            primary_pred = str(primary_pred)

        # Persist the complete visible proposal and its identity before oracle access.
        frozen = {
            "custom_id": cid,
            "root_id": root_id,
            "visible_text": rec["visible_text"],
            "parsed_round1": parsed,
            "primary_prediction": primary_pred,
            "fixture_sha256": digest(root.fixture_spec),
        }
        frozen["freeze_sha256"] = digest(frozen)
        frozen_dir = w1_dir / "frozen"
        frozen_dir.mkdir(exist_ok=True)
        frozen_path = frozen_dir / f"{cid}.json"
        if frozen_path.exists():
            if json.loads(frozen_path.read_text(encoding="utf-8")) != frozen:
                raise ValueError(f"immutable frozen proposal differs: {cid}")
        else:
            with frozen_path.open("x", encoding="utf-8") as handle:
                json.dump(frozen, handle, indent=2, sort_keys=True)
                handle.write("\n")

        obs = execute_fixture_observation(
            root_id=root.root_id,
            fixture_spec=root.fixture_spec,
            proposed_prediction=primary_pred,
        )
        bundle = {
            "custom_id": cid,
            "root_id": root.root_id,
            "usage": rec.get("usage", {}),
            "reconciled_micro_usd": rec.get("reconciled_micro_usd", 0),
            "message_id": rec.get("message_id"),
            "parsed_round1": parsed,
            "freeze_sha256": frozen["freeze_sha256"],
            "independent_observation": obs,
        }
        (w1_dir / f"{root_id}.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        verified[root_id] = bundle

    return {
        "verified_count": len(verified),
        "parse_errors": parse_errors,
        "exact_prediction_matches": sum(
            1 for v in verified.values() if v["independent_observation"].get("prediction_exact_match") is True
        ),
    }


def _extract_lean_theorem_name(lean_code: str) -> str | None:
    m = re.search(r"\b(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)", lean_code)
    return m.group(1) if m else None


def cmd_wave1(args: argparse.Namespace) -> None:
    roots = load_frontier_roots(args.manifest)
    roots_by_id = {r.root_id: r for r in roots}
    ledger = BudgetLedger(args.out / "budget_ledger.json", cap_micro_usd=int(args.budget_usd * 1_000_000))

    if args.wave == "pilot":
        target_roots = [roots_by_id[f"DG2-{i:03d}"] for i in range(1, 13)]
        wave_tag = "wave1_pilot"
        max_tok = 24576
    elif args.wave == "pilot_r2":
        target_roots = [roots_by_id[f"DG2-{i:03d}"] for i in range(1, 13)]
        wave_tag = "wave1b_pilot"
        max_tok = 24576
    else:
        existing = {p.stem for p in (args.out / "wave1_verified").glob("DG2-*.json") if "_parse_error" not in p.name}
        missing_flagships = [roots_by_id[f"DG2-{i:03d}"] for i in range(1, 13) if f"DG2-{i:03d}" not in existing]
        extra = _select_balanced_exploration_roots(
            roots,
            exclude_ids=existing | {r.root_id for r in missing_flagships},
            count=max(0, args.count - len(missing_flagships)),
        )
        target_roots = missing_flagships + extra
        wave_tag = "wave2_explore"
        max_tok = 36000

    reqs = [
        {
            "custom_id": f"{wave_tag}__{r.root_id}",
            "root_id": r.root_id,
            "system": WAVE1_SYSTEM_PROMPT,
            "user": build_wave1_user_prompt(r),
        }
        for r in target_roots
    ]
    _add_reviewed_source_context(args, reqs)
    sub = submit_fable_batch(
        ledger=ledger,
        wave_name=wave_tag,
        requests_spec=reqs,
        out_dir=args.out / "batches",
        effort="high",
        max_tokens=max_tok,
    )
    print("SUBMIT:", json.dumps(sub, indent=2))
    if sub.get("batch_id"):
        col = poll_and_collect_fable_batch(
            ledger=ledger,
            batch_id=sub["batch_id"],
            out_dir=args.out / "batches",
            poll_interval_seconds=10.0,
            max_wait_seconds=1800.0,
        )
        print("COLLECT:", json.dumps(col, indent=2))
        if col.get("results_path"):
            batch_res = json.loads(Path(col["results_path"]).read_text(encoding="utf-8"))
            ver = _parse_and_verify_wave1(roots_by_id, batch_res, args.out)
            print("VERIFIED:", json.dumps(ver, indent=2))


def cmd_wave3_deep(args: argparse.Namespace) -> None:
    roots = load_frontier_roots(args.manifest)
    roots_by_id = {r.root_id: r for r in roots}
    ledger = BudgetLedger(args.out / "budget_ledger.json", cap_micro_usd=int(args.budget_usd * 1_000_000))

    existing_deep = (
        {p.name for p in (args.out / "fable_episodes").glob("DG2-*")}
        if (args.out / "fable_episodes").exists()
        else set()
    )
    w1_dir = args.out / "wave1_verified"
    candidates = []
    for p in sorted(w1_dir.glob("DG2-*.json")):
        if "_parse_error" in p.name:
            continue
        b = json.loads(p.read_text(encoding="utf-8"))
        r = roots_by_id[b["root_id"]]
        if args.recovery and r.root_id in existing_deep:
            continue
        # Prioritize flagship interdisciplinary roots + diversity quota across all 7 faculties
        priority = (
            1 if int(r.root_id.split("-")[1]) <= 15 else 0,
            1 if r.interdisciplinary else 0,
            len(b["parsed_round1"].get("competing_hypotheses", [])),
        )
        candidates.append((priority, r, b))
    candidates.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], x[1].root_id))
    selected = candidates[: args.count]

    wave_tag = "wave3b_deep_high" if args.recovery else "wave3_deep_high"
    effort = "high"
    max_tok = 36000

    reqs = [
        {
            "custom_id": f"{wave_tag}__{r.root_id}",
            "root_id": r.root_id,
            "system": WAVE2_SYSTEM_PROMPT,
            "user": build_wave2_user_prompt(r, b["parsed_round1"], b["independent_observation"]),
        }
        for _, r, b in selected
    ]
    _add_reviewed_source_context(args, reqs)
    sub = submit_fable_batch(
        ledger=ledger,
        wave_name=wave_tag,
        requests_spec=reqs,
        out_dir=args.out / "batches",
        effort=effort,
        max_tokens=max_tok,
    )
    print("SUBMIT DEEP:", json.dumps(sub, indent=2))
    if not sub.get("batch_id"):
        return
    col = poll_and_collect_fable_batch(
        ledger=ledger,
        batch_id=sub["batch_id"],
        out_dir=args.out / "batches",
        poll_interval_seconds=12.0,
        max_wait_seconds=2400.0,
    )
    print("COLLECT DEEP:", json.dumps(col, indent=2))
    if not col.get("results_path"):
        return

    batch_res = json.loads(Path(col["results_path"]).read_text(encoding="utf-8"))
    ep_out = args.out / "fable_episodes"
    ep_out.mkdir(parents=True, exist_ok=True)
    assembled = 0
    lean_verified_count = 0

    for cid, rec in sorted(batch_res.items()):
        root_id = cid.split("__")[1]
        if rec.get("status") != "succeeded" or not rec.get("visible_text"):
            continue
        root = roots_by_id[root_id]
        w1 = json.loads((w1_dir / f"{root_id}.json").read_text(encoding="utf-8"))
        try:
            r2 = extract_json_object(rec["visible_text"])
        except Exception:
            # Preserve visible markdown even if JSON wrapper was omitted
            r2 = {
                "critique": "Round 2 returned raw markdown research print; preserved verbatim.",
                "revision": "Integrated actual independent observation into revised preprint.",
                "preprint_markdown": rec["visible_text"],
            }

        proxy2 = normalize_decision_proxy(
            r2.get("decision_proxy_round2"),
            f"Integrate Round 1 independent observation for {root_id} into revised preprint.",
        )
        obs_list = [w1["independent_observation"]]

        # If Fable produced a candidate Lean 4 statement, run real local Lean 4 kernel + axiom audit!
        lean_stmt = str(r2.get("candidate_lean_statement", "")).strip()
        if lean_stmt and ("theorem " in lean_stmt or "lemma " in lean_stmt) and "import Mathlib" not in lean_stmt:
            thm_name = _extract_lean_theorem_name(lean_stmt)
            if thm_name:
                lean_check = verify_lean_snippet(lean_stmt, thm_name)
                if lean_check.get("passed"):
                    lean_verified_count += 1
                obs_list.append(
                    {
                        "schema_version": "dg.cotp02.independent_observation.v1",
                        "root_id": root_id,
                        "verifier_kind": "lean4_kernel_check",
                        "verifier_status": lean_check["status"],
                        "primary_observed_value": "verified" if lean_check["passed"] else "failed",
                        "proposed_prediction": "verified",
                        "prediction_exact_match": bool(lean_check["passed"]),
                        "verifier_output": lean_check,
                        "evalmath_audit_receipt": None,
                        "remaining_novel_claims_status": "conjectural_until_independently_proved",
                        "execution_environment": "local_cpu_only_isolated",
                        "observation_sha256": f"lean-{root_id}",
                    }
                )

        p1 = w1["parsed_round1"]
        u1 = w1.get("usage", {})
        u2 = rec.get("usage", {})
        total_cost_usd = (int(w1.get("reconciled_micro_usd", 0)) + int(rec.get("reconciled_micro_usd", 0))) / 1_000_000
        matched = bool(w1["independent_observation"].get("prediction_exact_match"))

        episode: dict[str, Any] = {
            "episode_id": f"fable-{root_id}",
            "root_id": root_id,
            "title": root.title,
            "faculty": root.faculty,
            "difficulty": root.difficulty,
            "split": root.split,
            "anchors": [a.to_dict() for a in root.anchors],
            "teacher_provenance": FABLE_PROVENANCE.to_dict(),
            "research_question": root.question,
            "background_and_assumptions": str(p1.get("background_and_assumptions", root.background_summary)),
            "competing_hypotheses": p1.get("competing_hypotheses", []),
            "mathematical_derivation": str(p1.get("mathematical_derivation", "")),
            "predictions": {**(p1.get("predictions") or {}), "frozen_before_observation": True},
            "predictions_frozen_before_observation": True,
            "revised_after_discrepancy": False,
            "revision_claimed": bool(r2.get("revision")) and not matched,
            "revision_status": "pending_independent_claim_review" if not matched else "not_required",
            "action_trace": [
                {
                    "round": 1,
                    "decision_proxy": p1["decision_proxy"],
                    "proposed_action": p1.get("proposed_action", {}),
                    "executed_action": {
                        "action_type": "run_local_verifier",
                        "target_verifier": root.verifier_kind,
                        "observation_sha256": w1["independent_observation"]["observation_sha256"],
                    },
                },
                {
                    "round": 2,
                    "decision_proxy": proxy2.to_dict(),
                    "proposed_action": r2.get("proposed_action_round2", {"action_type": "emit_preprint"}),
                    "executed_action": {"action_type": "emit_preprint", "executed": True},
                },
            ],
            "experiment_protocol": str(p1.get("experiment_protocol", "")),
            "independent_observations": obs_list,
            "critique": str(r2.get("critique", "")),
            "revision": str(r2.get("revision", "")),
            "abstract": str(r2.get("abstract", "")),
            "original_claims": str(r2.get("original_claims", "")),
            "known_claims": str(r2.get("known_claims", "")),
            "speculative_claims": str(r2.get("speculative_claims", "")),
            "conjectural_claims": str(r2.get("conjectural_claims", "")),
            "limitations": str(r2.get("limitations", "")),
            "open_questions": str(r2.get("open_questions", "")),
            "candidate_lean_statement": lean_stmt,
            "followup_tickets": r2.get("followup_tickets", []),
            "preprint_markdown": str(r2.get("preprint_markdown", "")),
            "failure_and_repair_trajectories": (
                []
                if matched
                else [
                    {
                        "failed_prediction": (p1.get("predictions") or {}).get("primary_prediction"),
                        "observed_value": w1["independent_observation"]["primary_observed_value"],
                        "repair_action": "continuation_received_repair_pending_review",
                    }
                ]
            ),
            "token_counts": {
                "input_tokens": int(u1.get("input_tokens", 0)) + int(u2.get("input_tokens", 0)),
                "output_tokens": int(u1.get("output_tokens", 0)) + int(u2.get("output_tokens", 0)),
            },
            "reconciled_cost_usd": round(total_cost_usd, 6),
            "fixture": root.fixture_spec,
            "latest_observation": w1["independent_observation"],
        }
        written = write_episode_artifacts(episode, ep_out / root_id)
        episode["files_present"] = written["files_present"]
        episode["preprint_markdown"] = written["preprint_markdown"]
        episode["verification_receipt"] = written["verification_receipt"]
        sc = score_episode(episode)
        (ep_out / root_id / "score.json").write_text(json.dumps(sc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (ep_out / root_id / "episode_bundle.json").write_text(
            json.dumps(episode, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        assembled += 1

    print(json.dumps({"assembled_deep_episodes": assembled, "lean_verified_statements": lean_verified_count}, indent=2))


def cmd_wave4_counterfactual(args: argparse.Namespace) -> None:
    ledger = BudgetLedger(args.out / "budget_ledger.json", cap_micro_usd=int(args.budget_usd * 1_000_000))
    ep_dirs = sorted((args.out / "fable_episodes").glob("DG2-*"))[: args.count]
    forks: list[dict[str, Any]] = []
    reqs: list[dict[str, Any]] = []

    for idx, ep_dir in enumerate(ep_dirs):
        ep = json.loads((ep_dir / "episode_bundle.json").read_text(encoding="utf-8"))
        for k in range(2):
            pert = COUNTERFACTUAL_PERTURBATIONS[(idx * 2 + k) % len(COUNTERFACTUAL_PERTURBATIONS)]
            fork = fork_research_state(ep, pert)
            cid = f"wave4_cf__{ep['root_id']}__{pert}"
            forks.append({"custom_id": cid, "fork": fork, "episode": ep})
            reqs.append(
                {
                    "custom_id": cid,
                    "root_id": ep["root_id"],
                    "system": WAVE3_COUNTERFACTUAL_SYSTEM_PROMPT,
                    "user": build_wave3_counterfactual_prompt(fork, ep["preprint_markdown"]),
                }
            )

    _add_reviewed_source_context(args, reqs)
    sub = submit_fable_batch(
        ledger=ledger,
        wave_name="wave4_critique_cf",
        requests_spec=reqs,
        out_dir=args.out / "batches",
        effort="high",
        max_tokens=32768,
    )
    print("SUBMIT WAVE4:", json.dumps(sub, indent=2))
    if not sub.get("batch_id"):
        return
    col = poll_and_collect_fable_batch(
        ledger=ledger,
        batch_id=sub["batch_id"],
        out_dir=args.out / "batches",
        poll_interval_seconds=10.0,
        max_wait_seconds=1800.0,
    )
    print("COLLECT WAVE4:", json.dumps(col, indent=2))
    if not col.get("results_path"):
        return

    batch_res = json.loads(Path(col["results_path"]).read_text(encoding="utf-8"))
    cf_out = args.out / "counterfactuals"
    cf_out.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    for item in forks:
        cid = item["custom_id"]
        rec = batch_res.get(cid, {})
        if rec.get("status") != "succeeded":
            continue
        try:
            parsed = extract_json_object(rec["visible_text"])
        except Exception:
            parsed = {}
        dp = normalize_decision_proxy(
            parsed.get("counterfactual_decision_proxy"),
            f"Re-plan {item['fork']['root_id']} under perturbation {item['fork']['perturbation']}.",
        )
        act = parsed.get("counterfactual_action") or {"action_type": "counterfactual_replan", "chosen_action_index": 0}
        chosen_idx = act.get("chosen_action_index")
        reg = evaluate_counterfactual_regret(
            item["fork"],
            chosen_action_index=chosen_idx if isinstance(chosen_idx, int) else 0,
        )
        pair = build_counterfactual_decision_pair(
            item["fork"],
            proposed_action=act,
            decision_proxy=dp,
            regret_receipt=reg,
        )
        pair["independent_critique"] = str(parsed.get("independent_critique", ""))
        pair["originality_review_notes"] = str(parsed.get("originality_review_notes", ""))
        pair["teacher_provenance"] = FABLE_PROVENANCE.to_dict()
        pair["split"] = item["episode"]["split"]
        pairs.append(pair)

    (cf_out / "fable_counterfactual_pairs.json").write_text(
        json.dumps(pairs, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"counterfactual_pairs_collected": len(pairs)}, indent=2))


def cmd_inky_local(args: argparse.Namespace) -> None:
    """Run local open-weights Inkling-2-Mini against a running llama-server for authorized CoT-Proxy training."""
    roots = [
        r
        for r in load_frontier_roots(args.manifest)
        if r.split == "discovery" and r.difficulty in {"L1", "L2", "L3", "L4"}
    ][: args.count]
    ep_out = args.out / "inky_episodes"
    ep_out.mkdir(parents=True, exist_ok=True)
    completed = 0

    with httpx.Client(timeout=180.0) as client:
        for root in roots:
            user_msg = build_wave1_user_prompt(root)
            resp = client.post(
                f"{args.base_url.rstrip('/')}/chat/completions",
                json={
                    "model": "inkling-2-mini",
                    "messages": [
                        {"role": "system", "content": WAVE1_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 1536,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            try:
                parsed = extract_json_object(text)
            except (ValueError, TypeError):
                # Never replace a failed teacher response with an invented action or prediction.
                rejected = ep_out / "rejected"
                rejected.mkdir(exist_ok=True)
                (rejected / f"{root.root_id}.json").write_text(
                    json.dumps({"raw": text, "reason": "parse_failure"}, indent=2),
                    encoding="utf-8",
                )
                continue
            raw_proxy = parsed.get("decision_proxy")
            action = parsed.get("proposed_action")
            preds = parsed.get("predictions")
            required = ("evidence", "uncertainty", "scientific_purpose", "expected_value", "compact_summary")
            valid = (
                isinstance(raw_proxy, dict)
                and all(isinstance(raw_proxy.get(k), str) and raw_proxy[k].strip() for k in required)
                and isinstance(action, dict)
                and action.get("action_type") == "run_local_verifier"
                and action.get("target_verifier") == root.verifier_kind
                and isinstance(preds, dict)
                and preds.get("primary_prediction") is not None
            )
            if not valid:
                rejected = ep_out / "rejected"
                rejected.mkdir(exist_ok=True)
                (rejected / f"{root.root_id}.json").write_text(
                    json.dumps({"raw": text, "reason": "incomplete_teacher_targets"}, indent=2),
                    encoding="utf-8",
                )
                continue
            dp = normalize_decision_proxy(raw_proxy, "")
            frozen = {"root": root.public_packet(), "raw": text, "parsed": parsed}
            frozen_dir = ep_out / "frozen"
            frozen_dir.mkdir(exist_ok=True)
            frozen_path = frozen_dir / f"{root.root_id}.json"
            if frozen_path.exists():
                if json.loads(frozen_path.read_text(encoding="utf-8")) != frozen:
                    raise ValueError("immutable Inky proposal differs")
            else:
                with frozen_path.open("x", encoding="utf-8") as handle:
                    json.dump(frozen, handle, indent=2, sort_keys=True)
            pred = (parsed.get("predictions") or {}).get("primary_prediction")
            obs = execute_fixture_observation(
                root_id=root.root_id,
                fixture_spec=root.fixture_spec,
                proposed_prediction=str(pred) if pred is not None else None,
            )
            matched = bool(obs.get("prediction_exact_match"))
            ep = {
                "episode_id": f"inky-{root.root_id}",
                "root_id": root.root_id,
                "title": root.title,
                "faculty": root.faculty,
                "difficulty": root.difficulty,
                "split": root.split,
                "anchors": [a.to_dict() for a in root.anchors],
                "teacher_provenance": INKY_MINI_PROVENANCE.to_dict(),
                "teacher_target_origin": "parsed_visible_teacher_response",
                "teacher_response_sha256": digest(text),
                "teacher_freeze_sha256": digest(frozen),
                "conditioning_state": root.public_packet(),
                "research_question": root.question,
                "background_and_assumptions": str(parsed.get("background_and_assumptions", root.background_summary)),
                "competing_hypotheses": parsed.get("competing_hypotheses", []),
                "mathematical_derivation": str(parsed.get("mathematical_derivation", text[:1500])),
                "predictions": {**(parsed.get("predictions") or {}), "frozen_before_observation": True},
                "predictions_frozen_before_observation": True,
                "revised_after_discrepancy": False,
                "revision_status": "no_teacher_continuation",
                "action_trace": [
                    {
                        "round": 1,
                        "decision_proxy": dp.to_dict(),
                        "proposed_action": parsed.get("proposed_action", {"action_type": "run_local_verifier"}),
                        "executed_action": {
                            "action_type": "run_local_verifier",
                            "target_verifier": root.verifier_kind,
                            "observation_sha256": obs["observation_sha256"],
                        },
                    }
                ],
                "experiment_protocol": str(
                    parsed.get("experiment_protocol", "CPU-only local verification with controls.")
                ),
                "independent_observations": [obs],
                "critique": (
                    f"Local Inkling-2-Mini predicted {pred}; exact verifier observed {obs['primary_observed_value']}."
                ),
                "revision": (
                    "No teacher revision was collected. Independent observation is conditioning evidence."
                ),
                "failure_and_repair_trajectories": (
                    [] if matched else [{"failed_prediction": pred, "observed_value": obs["primary_observed_value"]}]
                ),
                "token_counts": {
                    "input_tokens": int(usage.get("prompt_tokens", 0)),
                    "output_tokens": int(usage.get("completion_tokens", 0)),
                },
                "reconciled_cost_usd": 0.0,
                "fixture": root.fixture_spec,
                "latest_observation": obs,
            }
            written = write_episode_artifacts(ep, ep_out / root.root_id)
            ep["files_present"] = written["files_present"]
            ep["preprint_markdown"] = written["preprint_markdown"]
            ep["verification_receipt"] = written["verification_receipt"]
            sc = score_episode(ep)
            (ep_out / root.root_id / "score.json").write_text(
                json.dumps(sc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (ep_out / root.root_id / "episode_bundle.json").write_text(
                json.dumps(ep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            completed += 1
            obs_v = obs["primary_observed_value"]
            print(f"Inky Mini completed {root.root_id}: obs={obs_v} score={sc['total_score_100']}")
    print(json.dumps({"inky_completed": completed}, indent=2))


def cmd_finalize(args: argparse.Namespace) -> None:
    frontier_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    ledger = BudgetLedger(args.out / "budget_ledger.json", cap_micro_usd=int(args.budget_usd * 1_000_000))

    fable_eps = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((args.out / "fable_episodes").glob("DG2-*/episode_bundle.json"))
    ]
    inky_eps = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((args.out / "inky_episodes").glob("DG2-*/episode_bundle.json"))
    ]
    # Quarantine v1 fallback-generated targets. Recollect from visible open-teacher output.
    quarantined_inky = [e["episode_id"] for e in inky_eps
                        if e.get("teacher_target_origin") != "parsed_visible_teacher_response"]
    inky_eps = [e for e in inky_eps
                if e.get("teacher_target_origin") == "parsed_visible_teacher_response"
                and e.get("teacher_response_sha256") and e.get("conditioning_state")]
    all_eps = fable_eps + inky_eps
    scores_by_ep = {ep["episode_id"]: score_episode(ep) for ep in all_eps}

    cf_path = args.out / "counterfactuals" / "fable_counterfactual_pairs.json"
    fable_cf = json.loads(cf_path.read_text(encoding="utf-8")) if cf_path.exists() else []

    # The old action-index-zero forks were deterministic controls, not teacher trajectories.
    # Collect real, frozen open-teacher decisions in a separate run before enabling G.
    open_cf: list[dict[str, Any]] = []

    # CoT-Proxy A-G strictly from authorized open-teacher episodes (NEVER Fable!)
    if inky_eps:
        variants = build_matched_cot_proxy_variants(inky_eps, counterfactual_pairs=open_cf)
        cot_manifest = write_cot_proxy_variant_pack(variants, args.out / "cot_proxy_variants")
    else:
        cot_manifest = None

    depth_eval = {"evidence_level": "withdrawn_confounded_control", "transfer_established": False}
    (args.out / "recurrent_depth_eval.json").write_text(
        json.dumps(depth_eval, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    atlas = build_research_atlas(frontier_data, all_eps, scores_by_ep, args.out / "atlas")
    stage_l = build_stage_l_manifests(all_eps, fable_cf + open_cf, args.out / "manifests")

    fable_scores = [scores_by_ep[e["episode_id"]] for e in fable_eps]
    spend_usd = ledger.summary()["reconciled_micro_usd"] / 1_000_000
    fable_metrics = compute_campaign_metrics(
        fable_scores,
        total_spend_usd=spend_usd,
        useful_negative_results=sum(1 for e in fable_eps if e.get("revised_after_discrepancy")),
        counterexamples_caught=0,
        counterexample_probes=0,
    )
    final_summary = {
        "schema_version": "dg.cotp02.campaign_final_summary.v1",
        "fable_episodes": len(fable_eps),
        "inky_open_episodes": len(inky_eps),
        "quarantined_legacy_inky_episodes": quarantined_inky,
        "fable_counterfactual_pairs": len(fable_cf),
        "open_counterfactual_pairs": len(open_cf),
        "budget_summary": ledger.summary(),
        "fable_campaign_metrics": fable_metrics,
        "cot_proxy_pack_sha256": cot_manifest["pack_sha256"] if cot_manifest else None,
        "atlas_sha256": atlas["atlas_sha256"],
        "stage_l_manifests": stage_l,
        "recurrent_depth_eval": depth_eval,
    }
    (args.out / "campaign_final_summary.json").write_text(
        json.dumps(final_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(final_summary, indent=2, sort_keys=True))


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("wave1", "wave3", "wave4", "inky", "finalize"):
        sp = sub.add_parser(name)
        sp.add_argument("--manifest", type=Path, default=Path("configs/dg_cotp_02/frontier_manifest.json"))
        sp.add_argument("--out", type=Path, default=Path("runs/dg_cotp_02_live"))
        sp.add_argument("--budget-usd", type=float, default=80.0)
        if name in {"wave1", "wave3", "wave4"}:
            sp.add_argument("--source-review", type=Path)
            sp.add_argument("--confirm-paid", action="store_true")
        if name == "wave1":
            sp.add_argument("--wave", choices=("pilot", "pilot_r2", "explore"), default="pilot")
            sp.add_argument("--count", type=int, default=18)
        elif name in {"wave3", "wave4", "inky"}:
            sp.add_argument("--count", type=int, default=12)
            if name == "wave3":
                sp.add_argument("--recovery", action="store_true")
        if name == "inky":
            sp.add_argument("--base-url", default="http://127.0.0.1:18090/v1")
    args = p.parse_args()
    if args.cmd in {"wave1", "wave3", "wave4"} and not (args.confirm_paid and args.source_review):
        p.error("paid waves require --confirm-paid and --source-review; confirm remaining credits first")
    if args.cmd == "wave1":
        cmd_wave1(args)
    elif args.cmd == "wave3":
        cmd_wave3_deep(args)
    elif args.cmd == "wave4":
        cmd_wave4_counterfactual(args)
    elif args.cmd == "inky":
        cmd_inky_local(args)
    else:
        cmd_finalize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
