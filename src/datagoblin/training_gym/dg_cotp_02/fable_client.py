"""Stage D & K: Claude Fable 5.2 Message Batches client, local Inky Mini runner, and offline mock engine.

Strict compliance:
- Preserves visible API outputs only; NEVER attempts to recover private/hidden reasoning.
- Uses Anthropic Message Batches API (`/v1/messages/batches`) with `claude-fable-5-2`.
- Uses `output_config={"effort": "high"}` for Wave 1 (exploration) & Wave 3 (critique/counterfactuals)
  and `output_config={"effort": "xhigh"}` for Wave 2 (deep continuations).
- Enforces compact DecisionProxy before every proposed action, separates proposed vs executed
  actions, freezes predictions BEFORE verification, and feeds actual independent observations
  into genuine dependent Wave 2 continuation rounds.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from datagoblin.hashing import sha256_json

from .budget import FABLE_52_MODEL_ID, BudgetLedger, load_anthropic_api_key
from .models import (
    FABLE_PROVENANCE,
    MOCK_OPEN_PROVENANCE,
    DecisionProxy,
    FrontierRoot,
    validate_no_oracle_leakage,
)
from .verifiers import execute_fixture_observation

ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"

WAVE1_SYSTEM_PROMPT = (
    "You are a mathematical and mechanistic AI researcher participating in campaign DG-COTP-02. "
    "Produce public mathematical derivations, competing hypotheses, an experimental protocol, "
    "a frozen quantitative prediction BEFORE seeing independent verification results, and a proposed "
    "next verification action preceded by a compact decision proxy (<=60 words, <=400 chars, no code fences). "
    "Return a single valid JSON object with keys: "
    "`background_and_assumptions` (str), "
    "`competing_hypotheses` (list of objects with `id`, `statement`, `falsifier`), "
    "`mathematical_derivation` (str), "
    "`predictions` (object with `primary_prediction` as exact rational string or value, "
    "`confidence` float 0..1, `decision_threshold` str), `decision_proxy` (object with `evidence`, `uncertainty`, "
    "`scientific_purpose`, `expected_value`, `compact_summary`), `proposed_action` (object with `action_type`, "
    "`target_verifier`, `parameters`), `experiment_protocol` (str). "
    "Be rigorous, distinguish proved statements from conjectures, and never invent execution results."
)

WAVE2_SYSTEM_PROMPT = (
    "You are continuing an ongoing scientific investigation in campaign DG-COTP-02 after receiving "
    "an ACTUAL independently verified local CPU observation. Update your analysis honestly: if your "
    "frozen prediction differed from the observation, diagnose why and revise your argument. "
    "Return a single valid JSON object with keys: "
    "`critique` (str), `revision` (str), `decision_proxy_round2` (object with `evidence`, `uncertainty`, "
    "`scientific_purpose`, `expected_value`, `compact_summary`), `proposed_action_round2` (object with "
    "`action_type`, `target_verifier`, `parameters`), `abstract` (str), `original_claims` (str), "
    "`known_claims` (str), `speculative_claims` (str), `conjectural_claims` (str), `limitations` (str), "
    "`open_questions` (str), `candidate_lean_statement` (str), `followup_tickets` (list of objects with "
    "`ticket_id`, `priority`, `summary`), `preprint_markdown` (str containing all 10 required sections: "
    "Abstract; Scientific question and motivation; Relationship to existing literature; Definitions and assumptions; "
    "Main mathematical arguments; Experimental methods and controls; Findings; Counterexamples and limitations; "
    "Open questions; Reproducibility instructions). Never claim a theorem is Lean-verified unless an "
    "independent Lean receipt in the observations says verified_lean_kernel."
)

WAVE3_COUNTERFACTUAL_SYSTEM_PROMPT = (
    "You are performing an independent scientific critique and counterfactual decision analysis for DG-COTP-02. "
    "A single condition in the completed research state has been altered. Choose a new research action "
    "and justify it with a compact decision proxy (<=60 words, <=400 chars, no code fences). "
    "Return a single valid JSON object with keys: "
    "`independent_critique` (str), `originality_review_notes` (str), `counterfactual_decision_proxy` "
    "(object with `evidence`, `uncertainty`, `scientific_purpose`, `expected_value`, `compact_summary`), "
    "`counterfactual_action` (object with `action_type`, `chosen_action_index` int or null, `rationale`)."
)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from model visible output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: locate outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("visible response did not contain a valid JSON object")


def normalize_decision_proxy(raw: dict[str, Any] | None, fallback_summary: str) -> DecisionProxy:
    """Validate or safely normalize a DecisionProxy into CoT-Proxy length/format bounds."""
    raw = raw or {}
    summary = str(raw.get("compact_summary") or fallback_summary).strip()
    summary = summary.replace("```", "").replace("<think>", "").replace("</think>", "")
    summary = summary.replace("<summary>", "").replace("</summary>", "")
    words = summary.split()
    if len(words) > 58:
        summary = " ".join(words[:58])
    if len(summary) > 395:
        summary = summary[:395].rsplit(" ", 1)[0]
    proxy = DecisionProxy(
        evidence=str(raw.get("evidence") or "Pinned source material and public fixture specification."),
        uncertainty=str(raw.get("uncertainty") or "Exact finite bound and cross-domain generality remain open."),
        scientific_purpose=str(
            raw.get("scientific_purpose") or "Discriminate competing hypotheses via exact local verifier."
        ),
        expected_value=str(raw.get("expected_value") or "High diagnostic information per unit CPU verification cost."),
        compact_summary=summary or "Run exact local verifier to discriminate hypotheses on the public fixture.",
    )
    proxy.validate()
    return proxy


def build_wave1_user_prompt(root: FrontierRoot) -> str:
    packet = root.public_packet()
    validate_no_oracle_leakage(packet)
    return (
        "Investigate the following DG-COTP-02 research root. Freeze your primary quantitative prediction "
        "before verification and provide a compact decision proxy before your proposed verification action.\n\n"
        + json.dumps(packet, indent=2, sort_keys=True)
    )


def build_wave2_user_prompt(
    root: FrontierRoot,
    wave1_parsed: dict[str, Any],
    observation: dict[str, Any],
) -> str:
    packet = root.public_packet()
    validate_no_oracle_leakage(packet)
    payload = {
        "root_packet": packet,
        "your_frozen_round1_proposal": {
            "competing_hypotheses": wave1_parsed.get("competing_hypotheses", []),
            "predictions_frozen_before_observation": wave1_parsed.get("predictions", {}),
            "decision_proxy": wave1_parsed.get("decision_proxy", {}),
            "proposed_action": wave1_parsed.get("proposed_action", {}),
        },
        "actual_independent_observation": observation,
    }
    return (
        "You now have the ACTUAL independently generated local verification observation. "
        "Critique your Round 1 proposal, revise any discrepancy honestly, propose a Round 2 "
        "follow-up action with a compact decision proxy, and produce a publication-style preprint.\n\n"
        + json.dumps(payload, indent=2, sort_keys=True)
    )


def build_wave3_counterfactual_prompt(
    fork_record: dict[str, Any],
    preprint_excerpt: str,
) -> str:
    payload = {
        "root_id": fork_record["root_id"],
        "perturbation": fork_record["perturbation"],
        "perturbation_description": fork_record["perturbation_description"],
        "forked_fixture": fork_record["forked_state"].get("fixture", {}),
        "preprint_excerpt": preprint_excerpt[:3500],
    }
    return (
        "Perform an independent critique of the completed investigation and choose a new action "
        "for the single-condition counterfactual research state below.\n\n"
        + json.dumps(payload, indent=2, sort_keys=True)
    )


def _anthropic_headers(api_key: str) -> dict[str, str]:
    return {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }


def submit_fable_batch(
    *,
    ledger: BudgetLedger,
    wave_name: str,
    requests_spec: list[dict[str, Any]],
    out_dir: Path,
    effort: str = "high",
    max_tokens: int = 8192,
    key_file: Path | None = None,
) -> dict[str, Any]:
    """Reserve maximum cost, deduplicate, and submit a Claude Fable 5.2 Message Batch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError(f"unsupported Fable 5.2 effort: {effort}")

    batch_requests: list[dict[str, Any]] = []
    submitted_ids: list[str] = []
    skipped_duplicates: list[str] = []

    for item in requests_spec:
        cid = str(item["custom_id"])
        if ledger.has_request(cid):
            skipped_duplicates.append(cid)
            continue
        sys_prompt = str(item["system"])
        user_prompt = str(item["user"])
        # Rough conservative token count (~3.5 chars/token + overhead)
        in_tok_est = max(256, int((len(sys_prompt) + len(user_prompt)) / 3.2))
        params = {
            "model": FABLE_52_MODEL_ID,
            "max_tokens": max_tokens,
            "output_config": {"effort": effort},
            "system": sys_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        payload_hash = sha256_json(params)
        ledger.reserve_request(
            custom_id=cid,
            wave=wave_name,
            root_id=str(item["root_id"]),
            mode="batch",
            input_tokens_est=in_tok_est,
            max_output_tokens=max_tokens,
            payload_sha256=payload_hash,
        )
        batch_requests.append({"custom_id": cid, "params": params})
        submitted_ids.append(cid)

    if not batch_requests:
        return {"status": "all_deduplicated", "skipped_duplicates": skipped_duplicates, "batch_id": None}

    api_key = load_anthropic_api_key(key_file)
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{ANTHROPIC_BASE_URL}/v1/messages/batches",
            headers=_anthropic_headers(api_key),
            json={"requests": batch_requests},
        )
    if resp.status_code not in {200, 201}:
        # Reconcile failed submission as unbilled 0 so ledger stays clean, preserve error
        for cid in submitted_ids:
            ledger.reconcile_request(custom_id=cid, status="failed", usage=None, billed_on_failure=False)
        raise RuntimeError(f"Batch submit failed ({resp.status_code}): {resp.text[:500]}")

    batch_obj = resp.json()
    batch_id = str(batch_obj["id"])
    ledger.record_batch(
        batch_id=batch_id,
        wave=wave_name,
        custom_ids=submitted_ids,
        meta={"effort": effort, "max_tokens": max_tokens, "processing_status": batch_obj.get("processing_status")},
    )
    (out_dir / f"batch_{wave_name}_{batch_id}.json").write_text(
        json.dumps(batch_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "batch_id": batch_id,
        "wave": wave_name,
        "submitted_count": len(submitted_ids),
        "skipped_duplicates": skipped_duplicates,
        "processing_status": batch_obj.get("processing_status"),
        "ledger_summary": ledger.summary(),
    }


def extract_response_content(msg: dict[str, Any]) -> dict[str, Any]:
    """Extract visible text and any provider-returned thinking blocks without discarding raw blocks."""
    raw_blocks = list(msg.get("content") or [])
    visible_parts: list[str] = []
    thinking_blocks: list[dict[str, Any]] = []
    thinking_parts: list[str] = []
    has_redacted_thinking = False
    for blk in raw_blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text":
            visible_parts.append(str(blk.get("text", "")))
        elif btype == "thinking":
            thinking_blocks.append(dict(blk))
            t_text = str(blk.get("thinking") or "")
            if t_text:
                thinking_parts.append(t_text)
        elif btype == "redacted_thinking":
            thinking_blocks.append(dict(blk))
            has_redacted_thinking = True
    visible_text = "\n".join(visible_parts).strip()
    returned_thinking_text = "\n".join(thinking_parts).strip()
    stop_reason = msg.get("stop_reason")
    return {
        "visible_text": visible_text,
        "visible_chars": len(visible_text),
        "thinking_blocks": thinking_blocks,
        "returned_thinking_text": returned_thinking_text,
        "returned_thinking_chars": len(returned_thinking_text),
        "has_redacted_thinking": has_redacted_thinking,
        "raw_content_blocks": raw_blocks,
        "truncated": stop_reason == "max_tokens",
        "refused": stop_reason == "refusal",
    }


def poll_and_collect_fable_batch(
    *,
    ledger: BudgetLedger,
    batch_id: str,
    out_dir: Path,
    poll_interval_seconds: float = 10.0,
    max_wait_seconds: float = 1800.0,
    key_file: Path | None = None,
) -> dict[str, Any]:
    """Poll Anthropic Message Batch until ended, preserve complete raw responses before parsing, and reconcile ledger."""
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_anthropic_api_key(key_file)
    headers = _anthropic_headers(api_key)
    deadline = time.monotonic() + max_wait_seconds

    with httpx.Client(timeout=60.0) as client:
        status_obj: dict[str, Any] = {}
        while True:
            r = client.get(f"{ANTHROPIC_BASE_URL}/v1/messages/batches/{batch_id}", headers=headers)
            if r.status_code != 200:
                raise RuntimeError(f"Batch poll error ({r.status_code}): {r.text[:400]}")
            status_obj = r.json()
            if status_obj.get("processing_status") == "ended":
                break
            if time.monotonic() >= deadline:
                return {
                    "batch_id": batch_id,
                    "processing_status": status_obj.get("processing_status"),
                    "timed_out": True,
                }
            time.sleep(poll_interval_seconds)

        results_url = status_obj.get("results_url") or f"{ANTHROPIC_BASE_URL}/v1/messages/batches/{batch_id}/results"
        res_resp = client.get(results_url, headers=headers, timeout=120.0)
        if res_resp.status_code != 200:
            raise RuntimeError(f"Batch results error ({res_resp.status_code}): {res_resp.text[:400]}")

    # Preserve complete raw provider payloads BEFORE any parsing.
    raw_bytes = res_resp.content
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_status_path = out_dir / f"status_{batch_id}.json"
    raw_status_path.write_text(json.dumps(status_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    raw_gz_path = out_dir / f"raw_{batch_id}.jsonl.gz"
    with gzip.open(raw_gz_path, "wb", compresslevel=6) as gz_handle:
        gz_handle.write(raw_bytes)
    raw_gz_sha256 = hashlib.sha256(raw_gz_path.read_bytes()).hexdigest()

    collected: dict[str, Any] = {}
    for line in res_resp.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = str(row["custom_id"])
        result = row["result"]
        rtype = result.get("type")
        if rtype == "succeeded":
            msg = result["message"]
            usage = dict(msg.get("usage", {}))
            extracted = extract_response_content(msg)
            cost_micro = ledger.reconcile_request(
                custom_id=cid,
                status="succeeded",
                usage=usage,
                provider_message_id=msg.get("id"),
            )
            collected[cid] = {
                "custom_id": cid,
                "batch_id": batch_id,
                "status": "succeeded",
                "message_id": msg.get("id"),
                "model": msg.get("model"),
                "stop_reason": msg.get("stop_reason"),
                "stop_sequence": msg.get("stop_sequence"),
                "stop_details": msg.get("stop_details"),
                "usage": usage,
                "reconciled_micro_usd": cost_micro,
                "visible_text": extracted["visible_text"],
                "visible_chars": extracted["visible_chars"],
                "thinking_blocks": extracted["thinking_blocks"],
                "returned_thinking_text": extracted["returned_thinking_text"],
                "returned_thinking_chars": extracted["returned_thinking_chars"],
                "has_redacted_thinking": extracted["has_redacted_thinking"],
                "truncated": extracted["truncated"],
                "refused": extracted["refused"],
                "raw_content_blocks": extracted["raw_content_blocks"],
                "raw_response": row,
                "raw_jsonl_sha256": raw_sha256,
                "raw_jsonl_gz_sha256": raw_gz_sha256,
                "teacher_provenance": FABLE_PROVENANCE.to_dict(),
            }
        else:
            cost_micro = ledger.reconcile_request(
                custom_id=cid,
                status=str(rtype or "failed"),
                usage=None,
                billed_on_failure=False,
            )
            collected[cid] = {
                "custom_id": cid,
                "batch_id": batch_id,
                "status": str(rtype or "failed"),
                "error": result.get("error"),
                "reconciled_micro_usd": cost_micro,
                "visible_text": "",
                "visible_chars": 0,
                "thinking_blocks": [],
                "returned_thinking_text": "",
                "returned_thinking_chars": 0,
                "has_redacted_thinking": False,
                "truncated": False,
                "refused": False,
                "raw_content_blocks": [],
                "raw_response": row,
                "raw_jsonl_sha256": raw_sha256,
                "raw_jsonl_gz_sha256": raw_gz_sha256,
                "teacher_provenance": FABLE_PROVENANCE.to_dict(),
            }

    out_path = out_dir / f"results_{batch_id}.json"
    out_path.write_text(json.dumps(collected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "batch_id": batch_id,
        "processing_status": "ended",
        "collected_count": len(collected),
        "succeeded_count": sum(1 for v in collected.values() if v["status"] == "succeeded"),
        "truncated_count": sum(1 for v in collected.values() if v.get("truncated")),
        "refused_count": sum(1 for v in collected.values() if v.get("refused")),
        "results_path": out_path.as_posix(),
        "raw_results_gz_path": raw_gz_path.as_posix(),
        "raw_jsonl_sha256": raw_sha256,
        "raw_jsonl_gz_sha256": raw_gz_sha256,
        "ledger_summary": ledger.summary(),
    }


def run_offline_mock_episode(root: FrontierRoot, *, episode_index: int = 1) -> dict[str, Any]:
    """Run a complete deterministic offline two-round mock episode (zero API calls)."""
    packet = root.public_packet()
    validate_no_oracle_leakage(packet)

    # Round 1: intentionally imperfect frozen prediction so revision flow is genuinely exercised
    frozen_pred = "1/2" if root.verifier_kind.startswith("evalmath_") else "verified"
    proxy1 = DecisionProxy(
        evidence=f"Public packet for {root.root_id} pinned to {root.anchors[0].uri}.",
        uncertainty=f"Exact value on {root.verifier_kind} fixture is not yet computed.",
        scientific_purpose="Evaluate exact independent verifier to separate H1 (tight bound) from H2 (slack bound).",
        expected_value="Resolves finite subclaim in <1s CPU without touching sealed splits.",
        compact_summary=(
            f"Run {root.verifier_kind} on public {root.root_id} fixture to test frozen prediction {frozen_pred}."
        ),
    )
    proxy1.validate()
    proposed1 = {
        "action_type": "run_local_verifier",
        "target_verifier": root.verifier_kind,
        "parameters": {"root_id": root.root_id, "device": "cpu_only"},
    }
    obs1 = execute_fixture_observation(
        root_id=root.root_id,
        fixture_spec=root.fixture_spec,
        proposed_prediction=frozen_pred,
    )

    # Round 2: genuine continuation conditioned on actual independent observation
    actual_val = obs1["primary_observed_value"]
    matched = obs1["prediction_exact_match"]
    proxy2 = DecisionProxy(
        evidence=f"Independent verifier returned {actual_val} (prediction_match={matched}).",
        uncertainty="Cross-regime scaling beyond the tested finite fixture remains conjectural.",
        scientific_purpose="Reconcile frozen prediction with exact observation and formulate follow-up protocol.",
        expected_value="Produces auditable negative or positive finding plus minimal follow-up ticket.",
        compact_summary=f"Reconcile observed value {actual_val} against H1/H2 and emit revised research print.",
    )
    proxy2.validate()
    proposed2 = {
        "action_type": "emit_revised_print_and_ticket",
        "target_verifier": root.verifier_kind,
        "parameters": {"observed_value": actual_val, "revised_after_discrepancy": not bool(matched)},
    }

    hypotheses = [
        {
            "id": "H1",
            "statement": f"Exact fixture bound attains {frozen_pred} under pinned {root.faculty} assumptions.",
            "falsifier": f"Independent verifier returns value != {frozen_pred}.",
        },
        {
            "id": "H2",
            "statement": "Finite interaction/correlation structure shifts exact value away from baseline prediction.",
            "falsifier": f"Independent verifier matches baseline {frozen_pred} across perturbations.",
        },
    ]

    episode = {
        "episode_id": f"mock-{root.root_id}-{episode_index:03d}",
        "root_id": root.root_id,
        "title": root.title,
        "faculty": root.faculty,
        "difficulty": root.difficulty,
        "split": root.split,
        "anchors": [a.to_dict() for a in root.anchors],
        "teacher_provenance": MOCK_OPEN_PROVENANCE.to_dict(),
        "research_question": root.question,
        "background_and_assumptions": (
            f"{root.background_summary}\n\n"
            f"- Verifier family: `{root.verifier_kind}`\n"
            f"- Applicable EvalMath modules: `{', '.join(root.evalmath_modules)}`\n"
            "- Split custody: public discovery/development packet only; evaluator gold excluded."
        ),
        "competing_hypotheses": hypotheses,
        "mathematical_derivation": (
            f"We analyze `{root.root_id}` under exact rational / finite arithmetic where applicable. "
            f"Before executing the independent verifier `{root.verifier_kind}`, we freeze H1's baseline "
            f"prediction `{frozen_pred}` and formulate H2 capturing finite coupling or structural slack. "
            f"Independent execution yields exact value `{actual_val}` under status `{obs1['verifier_status']}`. "
            f"All remaining generalizations outside this finite fixture are explicitly classified as conjectural."
        ),
        "predictions": {
            "primary_prediction": frozen_pred,
            "frozen_before_observation": True,
            "decision_threshold": "exact_equality_in_Q_or_kernel_pass",
        },
        "predictions_frozen_before_observation": True,
        "revised_after_discrepancy": not bool(matched),
        "action_trace": [
            {
                "round": 1,
                "decision_proxy": proxy1.to_dict(),
                "proposed_action": proposed1,
                "executed_action": {**proposed1, "executed": True, "observation_sha256": obs1["observation_sha256"]},
            },
            {
                "round": 2,
                "decision_proxy": proxy2.to_dict(),
                "proposed_action": proposed2,
                "executed_action": {**proposed2, "executed": True},
            },
        ],
        "experiment_protocol": (
            "1. Freeze competing hypotheses H1/H2 and primary prediction before calling any verifier.\n"
            "2. Run isolated CPU-only local verifier with matched sham/negative control checks.\n"
            "3. Record exact observation SHA-256 and preserve any failed or disconfirmed prediction.\n"
            "4. Keep confirmation_sealed split untouched until human authorization and power preflight pass."
        ),
        "independent_observations": [obs1],
        "critique": (
            f"Round 1 predicted `{frozen_pred}` whereas the independent local verifier observed `{actual_val}` "
            f"(exact_match={matched}). Finite check covers only this fixture, not asymptotic claims."
        ),
        "revision": (
            f"Updated conclusion to match independently verified value `{actual_val}` (`{obs1['verifier_status']}`). "
            "Preserved original discrepancy in the audit trail and restricted claims to verified finite scope."
        ),
        "failure_and_repair_trajectories": (
            []
            if matched
            else [
                {
                    "failed_prediction": frozen_pred,
                    "observed_value": actual_val,
                    "repair_action": "revised_claim_to_verified_finite_value",
                }
            ]
        ),
        "token_counts": {"input_tokens": 0, "output_tokens": 0},
        "reconciled_cost_usd": 0.0,
        "fixture": root.fixture_spec,
        "latest_observation": obs1,
    }
    return episode
