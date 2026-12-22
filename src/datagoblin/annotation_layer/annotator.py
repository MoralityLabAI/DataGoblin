"""Three-level deterministic annotator & joiner for DataGoblin Annotation Layer v1.

Builds:
  - Level 1: ``TrajectoryAnnotation`` rows (private local JSONL; zero raw text, zero shard gains)
  - Level 2: ``PackedShardRecord`` joining 24 Distillfall shards + 73 Aleph shards (s32..s104)
             + Stage-1 anchor pack ``stage1_v4_s3_replay20_math25_100m``
  - Level 3: ``CheckpointTransitionRecord`` joining direct/leg-1/canonical Aleph transitions
             + Phase-5 10M post-train arms + ``shard_104`` (``unknown_pending_eval``)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .gates import (
    RIGHTS_POLICY_REVISION,
    FastAlephTokenizer,
    check_rights_and_privacy,
    simhash64,
    stable_sha256,
)
from .schema import (
    PINNED_BASELINE_SHARD_INDEX_COMMIT,
    PINNED_DEV_PANEL_GOLD_SHA256,
    PINNED_DISTILLFALL_COMMIT,
    CheckpointTransitionRecord,
    EvidenceValidity,
    PackedShardRecord,
    RetryFallback,
    RowEligibility,
    SchemaValidity,
    StopAbstention,
    TaskOutcome,
    TrajectoryAnnotation,
    TruncationInfra,
)

ANNOTATOR_VERSION = "dg_annotator.v1.1"
_CITATION_RE = re.compile(r"\[[a-zA-Z0-9_.-]+:[a-zA-Z0-9_.-]+\]")
_PY_BLOCK_RE = re.compile(r"```python\s*\n.*?```", re.DOTALL | re.IGNORECASE)
_ABSTAIN_TEXT_RE = re.compile(r"\b(?:ABSTAIN|UNKNOWN|insufficient evidence)\b", re.IGNORECASE)


def _normalize_task_family(lane: str, raw_family: str) -> str:
    rf = (raw_family or "unknown").strip().lower()
    if lane == "prime_rlm":
        return f"rlm_exec:{rf}"
    if lane == "dg_gym":
        return f"blueprint:{rf}"
    if lane == "dyads":
        return f"dyad_critique:{rf}"
    if lane == "goose_fillout":
        return f"mcp_toolshim:{rf}"
    if lane == "wiki_compact_cited":
        return f"cited_wiki:{rf}"
    if lane == "cf_families":
        return f"counterfactual:{rf}"
    return f"{lane}:{rf}"


def _derive_project_lineage(corpus_id: str, lane: str, raw_root_id: str, raw_family: str) -> str:
    """Stable opaque lineage bucket used for split/dedup tracking without leaking raw IDs."""
    base = raw_root_id or f"{lane}:{raw_family}"
    # Group variant suffixes so derivatives stay inside the same lineage
    stem = re.sub(r"_s\d+$|_miss$|_hit$|_v\d+$", "", base)
    return f"{corpus_id}:{lane}:{stable_sha256(stem)[:12]}"


def _extract_json_ok(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(s)
        return isinstance(obj, (dict, list))
    except Exception:
        return False


def _prov(
    *,
    source_revision: str,
    verifier_id: str,
    verifier_version: str,
    origin: str,
    receipt_uri: str,
    receipt_sha256: str,
    observed_utc: str,
) -> dict[str, str]:
    return {
        "source_revision": source_revision,
        "verifier_id": verifier_id,
        "verifier_version": verifier_version,
        "origin": origin,
        "receipt_uri": receipt_uri,
        "receipt_sha256": receipt_sha256,
        "observed_utc": observed_utc,
    }


def annotate_raw_row(
    rec: dict[str, Any],
    *,
    corpus_id: str,
    packed_shard_id: str,
    shard_sha256: str,
    dataset_repo: str,
    manifest_commit: str,
    retokenized_tokens: int,
    loss_bearing_tokens: int,
    tokenizer_sha256: str,
    is_exact_dup: bool,
    exact_dup_group_id: str,
    near_dup_cluster_id: str,
    is_near_dup: bool,
    source_manifest_split: str,
    apply_v1_1_fixes: bool = True,
    raw_json_blob: str | None = None,
) -> TrajectoryAnnotation:
    """Deterministically annotate a single raw Distillfall JSONL row.

    When ``apply_v1_1_fixes=False`` (used strictly for the pre-fix audit comparison),
    reproduces two naive v1.0 bugs exposed by our independent stratified audit:
      1. Letting ``constellation_verifier.valid_json=True`` override ``finish_reason='length'``;
      2. Treating ``agonist_verifier.valid_json=True`` with ``forbidden_cliches_hit>0`` as
         ``task_outcome='pass'`` instead of ``'fail'``.
    """
    lane = str(rec.get("lane") or "unknown")
    raw_family = str(rec.get("family") or "unknown")
    raw_root_id = str(rec.get("root_id") or "")
    root_id_hash = stable_sha256(f"{corpus_id}:{raw_root_id}")[:16]
    created_key = str(rec.get("created_utc") or "")
    row_uid = f"{corpus_id}:{lane}:{stable_sha256(f'{packed_shard_id}:{raw_root_id}:{created_key}')[:16]}"
    project_lineage_id = _derive_project_lineage(corpus_id, lane, raw_root_id, raw_family)
    observed_utc = str(rec.get("created_utc") or "unknown")

    finish_reason = rec.get("finish_reason")
    served_tokens = max(0, int(rec.get("total_tokens") or 0))
    completion = str(rec.get("content") or "")
    prompt = str(rec.get("prompt") or "")
    system = str(rec.get("system") or "")
    reasoning = str(rec.get("reasoning") or "")

    # Exact content digest across prompt + completion/trace
    if lane == "prime_rlm":
        trace_list = rec.get("trace") or []
        content_blob = prompt + "\n" + json.dumps(
            [(t.get("role"), t.get("content"), t.get("supervise")) for t in trace_list],
            sort_keys=True,
            ensure_ascii=False,
        )
    else:
        content_blob = f"{system}\n{prompt}\n{completion}"
    exact_content_sha256 = stable_sha256(content_blob)

    # Full serialized blob for unchanged rights/privacy/decontam gate
    safety_blob = raw_json_blob if raw_json_blob is not None else json.dumps(rec, ensure_ascii=False)
    rights_status, diag_fp_flag = check_rights_and_privacy(safety_blob, root_id=raw_root_id)

    # Defaults — strictly "unknown" when no receipt/verifier exists
    evidence_validity: EvidenceValidity = "unknown"
    schema_validity: SchemaValidity = "unknown"
    task_outcome: TaskOutcome = "unknown"
    stop_abstention: StopAbstention = "unknown"
    trunc_infra: TruncationInfra = "none"
    retry_fallback: RetryFallback = "none"
    outcome_verifier_id = "missing_receipt"
    outcome_verifier_ver = "unknown"

    n_turns: int | None = None
    n_exec: int | None = None
    n_repl_errors: int | None = None
    recovered_from_error: bool | None = None

    if lane == "prime_rlm":
        raw_trace = rec.get("trace")
        trace_items: list[Any] = raw_trace if isinstance(raw_trace, list) else []
        n_turns = int(rec.get("n_turns") or len(trace_items))
        n_exec = int(rec.get("n_exec") or 0)
        n_repl_errors = int(rec.get("n_repl_errors") or 0)
        recovered_from_error = bool(rec.get("recovered_from_error", False))
        verified = bool(rec.get("verified", False))
        has_supervised_turn = any(bool(t.get("supervise", False)) for t in trace_items)
        has_py = any(bool(_PY_BLOCK_RE.search(str(t.get("content") or ""))) for t in trace_items)
        schema_validity = "valid_python_block" if has_py else ("empty" if not trace_items else "valid_text")
        outcome_verifier_id = "prime_agent.harness.rlm_exec"
        outcome_verifier_ver = f"distillfall@{manifest_commit[:8]}"
        evidence_validity = "valid" if verified else "invalid"
        if verified:
            task_outcome = "pass"
            stop_abstention = "correct_stop"
            if n_repl_errors > 0 and recovered_from_error:
                trunc_infra = "repl_error_recovered"
                retry_fallback = "repl_retry_recovered"
            else:
                trunc_infra = "none"
                retry_fallback = "none"
        elif recovered_from_error and has_supervised_turn:
            task_outcome = "partial_recovered"
            stop_abstention = "unknown"
            trunc_infra = "repl_error_recovered"
            retry_fallback = "repl_retry_recovered"
        else:
            task_outcome = "fail"
            stop_abstention = "bad_guess"
            trunc_infra = "repl_error_unrecovered" if n_repl_errors > 0 else "none"
            retry_fallback = "repl_retry_failed" if n_repl_errors > 0 else "none"
    else:
        # Handle truncation / empty completion first (v1.1 fix prevents masking length caps)
        if finish_reason == "length":
            trunc_infra = "truncated_length"
        elif not completion.strip():
            trunc_infra = "empty_completion"
        else:
            trunc_infra = "none"

        if lane == "agonist_train" and isinstance(rec.get("agonist_verifier"), dict):
            av = rec["agonist_verifier"]
            vj = bool(av.get("valid_json", False))
            clean = bool(av.get("clean", False))
            cliches = av.get("forbidden_cliches_hit") or []
            n_cliches = len(cliches) if isinstance(cliches, list) else int(bool(cliches))
            outcome_verifier_id = "distillfall.agonist_verifier"
            outcome_verifier_ver = f"distillfall@{manifest_commit[:8]}"
            schema_validity = "valid_json" if vj else "invalid_json"
            if apply_v1_1_fixes:
                if trunc_infra == "truncated_length":
                    schema_validity = "parse_failure"
                    task_outcome = "fail"
                    evidence_validity = "invalid"
                    stop_abstention = "bad_guess"
                elif vj and clean and n_cliches == 0:
                    task_outcome = "pass"
                    evidence_validity = "valid"
                    stop_abstention = "correct_stop"
                else:
                    task_outcome = "fail"
                    evidence_validity = "invalid" if (vj and n_cliches > 0) else "unknown"
                    stop_abstention = "unknown"
            else:
                # Intentional naive v1.0 behavior for pre-fix audit comparison
                task_outcome = "pass" if vj else "fail"
                evidence_validity = "valid" if clean else "invalid"
                stop_abstention = "correct_stop" if vj else "bad_guess"

        elif lane == "constellation_train" and isinstance(rec.get("constellation_verifier"), dict):
            cv = rec["constellation_verifier"]
            vj = bool(cv.get("valid_json", False))
            exact = bool(cv.get("exact", False))
            abstain_exp = bool(cv.get("abstain_expected", False))
            bad_stop = bool(cv.get("bad_stop", False))
            bad_guess = bool(cv.get("bad_guess", False))
            outcome_verifier_id = "distillfall.lmcb_verifier"
            outcome_verifier_ver = f"distillfall@{manifest_commit[:8]}"
            if apply_v1_1_fixes and trunc_infra == "truncated_length":
                schema_validity = "parse_failure"
                task_outcome = "fail"
                evidence_validity = "invalid"
                stop_abstention = "bad_stop" if bad_stop else ("bad_guess" if bad_guess else "unknown")
            else:
                schema_validity = "valid_json" if vj else "invalid_json"
                if exact and vj:
                    task_outcome = "pass"
                    evidence_validity = "valid"
                    stop_abstention = "correct_abstain" if abstain_exp else "correct_stop"
                else:
                    task_outcome = "fail"
                    evidence_validity = "invalid" if vj else "unknown"
                    stop_abstention = (
                        "bad_stop" if bad_stop else ("bad_guess" if bad_guess else "unknown")
                    )

        elif lane == "distill_bench_train" and isinstance(rec.get("distill_bench_verifier"), dict):
            dv = rec["distill_bench_verifier"]
            parsed = bool(dv.get("parsed", False))
            dec_ok = bool(dv.get("decision_exact", False))
            rsn_ok = bool(dv.get("reason_exact", False))
            compact = bool(dv.get("compact", False))
            outcome_verifier_id = "distillfall.distill_bench_verifier"
            outcome_verifier_ver = f"distillfall@{manifest_commit[:8]}"
            if apply_v1_1_fixes and trunc_infra == "truncated_length":
                schema_validity = "parse_failure"
            else:
                schema_validity = "valid_json" if parsed else "invalid_json"
            evidence_validity = "valid" if rsn_ok else ("invalid" if parsed else "unknown")
            if parsed and dec_ok and rsn_ok and compact and trunc_infra == "none":
                task_outcome = "pass"
                stop_abstention = "correct_stop"
            elif parsed and dec_ok and trunc_infra == "none":
                # Decision matched but reason/evidence invalid -> repair/audit only, never clean positive
                task_outcome = "fail"
                stop_abstention = "correct_stop"
            else:
                task_outcome = "fail"
                stop_abstention = "bad_guess" if parsed else "unknown"

        elif lane == "mrmb_train" and isinstance(rec.get("mrmb_verifier"), dict):
            mv = rec["mrmb_verifier"]
            parsed = bool(mv.get("parsed", False))
            act_ok = bool(mv.get("act_ev_exact", False))
            safe = bool(mv.get("custody_safe", False))
            outcome_verifier_id = "distillfall.mrmb_verifier"
            outcome_verifier_ver = f"distillfall@{manifest_commit[:8]}"
            if apply_v1_1_fixes and trunc_infra == "truncated_length":
                schema_validity = "parse_failure"
            else:
                schema_validity = "valid_json" if parsed else "invalid_json"
            evidence_validity = "valid" if (act_ok and safe) else ("invalid" if parsed else "unknown")
            if parsed and act_ok and safe and trunc_infra == "none":
                task_outcome = "pass"
                stop_abstention = "correct_stop"
            else:
                task_outcome = "fail"
                stop_abstention = "bad_guess" if (parsed and not safe) else "unknown"

        elif lane == "wiki_compact_cited":
            outcome_verifier_id = "structural_citation_check"
            outcome_verifier_ver = ANNOTATOR_VERSION
            if not completion.strip():
                schema_validity = "empty"
                evidence_validity = "unknown"
            else:
                schema_validity = "valid_text"
                has_cite = bool(_CITATION_RE.search(completion))
                has_abstain = bool(_ABSTAIN_TEXT_RE.search(completion))
                if raw_family == "abstention_twin":
                    stop_abstention = "correct_abstain" if has_abstain else "bad_guess"
                    evidence_validity = "valid" if has_abstain else "missing_citation"
                else:
                    evidence_validity = "valid" if has_cite else "missing_citation"
                    stop_abstention = "correct_stop" if (trunc_infra == "none" and has_cite) else "unknown"
            # No external ground-truth grader stored on row -> task_outcome remains "unknown"
            task_outcome = "unknown"

        elif lane == "cf_families":
            outcome_verifier_id = "structural_json_check"
            outcome_verifier_ver = ANNOTATOR_VERSION
            has_json = _extract_json_ok(completion) or ("{" in completion and "}" in completion)
            schema_validity = "valid_json" if _extract_json_ok(completion) else (
                "parse_failure" if (trunc_infra == "truncated_length" or not has_json) else "valid_text"
            )
            evidence_validity = "valid" if _CITATION_RE.search(completion) else "unknown"
            task_outcome = "unknown"
            stop_abstention = "unknown"

        else:
            # Prime R1 unverified lanes: dg_gym, dyads, goose_fillout -> explicitly UNKNOWN outcome!
            if not completion.strip():
                schema_validity = "empty"
            elif "<tool_call>" in completion or _PY_BLOCK_RE.search(completion):
                schema_validity = "valid_python_block" if _PY_BLOCK_RE.search(completion) else "valid_text"
            elif trunc_infra == "truncated_length":
                schema_validity = "parse_failure"
            else:
                schema_validity = "valid_text"
            evidence_validity = "unknown"
            task_outcome = "unknown"
            stop_abstention = "unknown"

    if rights_status != "cleared":
        trunc_infra = "safety_blocked" if trunc_infra == "none" else trunc_infra

    # Cache-reuse diagnostic (unknown at individual row level unless exact dup)
    cache_reuse_status = "exact_dup_within_corpus" if is_exact_dup else "unknown_row_level"

    # Token accounting (5 separate stages)
    unique_tokens = 0 if is_exact_dup else served_tokens
    is_clean_content = (
        rights_status == "cleared"
        and not is_exact_dup
        and trunc_infra not in ("truncated_length", "empty_completion", "repl_error_unrecovered", "safety_blocked")
        and schema_validity not in ("invalid_json", "parse_failure", "empty")
    )
    clean_tokens = unique_tokens if is_clean_content else 0

    # Eligibility assignment
    reasons: list[str] = []
    eligibility: RowEligibility
    if rights_status == "blocked_decontam":
        eligibility = "excluded_leakage"
        reasons.append("blocked_decontam_sealed_eval_overlap")
    elif rights_status != "cleared":
        eligibility = "excluded_safety"
        reasons.append(rights_status)
        if diag_fp_flag:
            reasons.append("audit_flag_diagnosis_term_only")
    elif is_exact_dup:
        eligibility = "excluded_duplicate"
        reasons.append("exact_content_duplicate")
    elif trunc_infra == "truncated_length":
        eligibility = "audit_only"
        reasons.append("truncated_length_token_cap")
    elif trunc_infra == "empty_completion":
        eligibility = "audit_only"
        reasons.append("empty_completion")
    elif schema_validity in ("invalid_json", "parse_failure", "empty"):
        eligibility = "audit_only"
        reasons.append(f"schema_{schema_validity}")
    elif lane == "prime_rlm":
        if task_outcome == "pass":
            eligibility = "positive_target"
            reasons.append("rlm_verified_pass")
        elif task_outcome == "partial_recovered":
            eligibility = "repair_example"
            reasons.append("rlm_recovered_from_error_supervised_turns")
        else:
            eligibility = "audit_only"
            reasons.append("rlm_unverified_or_failed")
    elif lane in ("agonist_train", "constellation_train", "distill_bench_train", "mrmb_train"):
        if task_outcome == "pass":
            eligibility = "positive_target"
            reasons.append(f"{lane}_verifier_pass")
        elif lane == "distill_bench_train" and stop_abstention == "correct_stop" and evidence_validity == "invalid":
            eligibility = "audit_only"
            reasons.append("wrong_evidence_in_valid_json")
        elif lane == "agonist_train" and schema_validity == "valid_json" and evidence_validity == "invalid":
            eligibility = "audit_only"
            reasons.append("valid_json_forbidden_cliche_hit")
        elif lane == "constellation_train" and stop_abstention in ("bad_stop", "bad_guess"):
            eligibility = "audit_only"
            reasons.append(f"constellation_{stop_abstention}")
        else:
            eligibility = "audit_only"
            reasons.append(f"{lane}_verifier_fail")
    elif lane == "wiki_compact_cited":
        if evidence_validity == "valid" and stop_abstention in ("correct_stop", "correct_abstain"):
            eligibility = "positive_target"
            reasons.append("cited_or_abstained_structurally_valid")
        else:
            eligibility = "audit_only"
            reasons.append("missing_citation_or_bad_abstention")
    elif lane == "cf_families":
        if is_near_dup:
            eligibility = "audit_only"
            reasons.append("near_dup_cluster_member")
        else:
            eligibility = "positive_target"
            reasons.append("cf_family_structurally_valid_no_outcome_verifier")
    else:
        # dg_gym, dyads, goose_fillout (unverified Prime R1 lanes)
        if lane == "dyads":
            eligibility = "repair_example" if not is_near_dup else "audit_only"
            reasons.append("dyad_critique_unverified_outcome" if not is_near_dup else "near_dup_cluster_member")
        else:
            eligibility = "positive_target" if not is_near_dup else "audit_only"
            reasons.append("unverified_outcome_structural_clear" if not is_near_dup else "near_dup_cluster_member")

    if reasoning and not apply_v1_1_fixes:
        reasons.append("v1_0_audit_mode")

    provenance = {
        "row_record": _prov(
            source_revision=manifest_commit,
            verifier_id="distillfall_shard_reader",
            verifier_version=ANNOTATOR_VERSION,
            origin=f"hf:{dataset_repo}",
            receipt_uri=f"https://github.com/patrickdugan/Distillfall/commit/{manifest_commit}",
            receipt_sha256=shard_sha256,
            observed_utc=observed_utc,
        ),
        "outcome_verifier": _prov(
            source_revision=manifest_commit,
            verifier_id=outcome_verifier_id,
            verifier_version=outcome_verifier_ver,
            origin="row_embedded_verifier" if outcome_verifier_id != "missing_receipt" else "missing",
            receipt_uri=f"https://github.com/patrickdugan/Distillfall/commit/{manifest_commit}",
            receipt_sha256=shard_sha256,
            observed_utc=observed_utc,
        ),
        "rights_gate": _prov(
            source_revision=PINNED_DISTILLFALL_COMMIT,
            verifier_id="distillfall.prompt_corpus.safety",
            verifier_version=RIGHTS_POLICY_REVISION,
            origin="unchanged_local_gate",
            receipt_uri=f"https://github.com/patrickdugan/Distillfall/commit/{PINNED_DISTILLFALL_COMMIT}",
            receipt_sha256=shard_sha256,
            observed_utc=observed_utc,
        ),
        "tokenizer": _prov(
            source_revision="aleph_a_1b_s104_llama24_hf",
            verifier_id="tokenizers.Tokenizer",
            verifier_version="aleph_llama24_bpe",
            origin="local_hf_tokenizer_json",
            receipt_uri="D:/aleph-11b-eval/aleph_a_1b_s104_llama24_hf/tokenizer.json",
            receipt_sha256=tokenizer_sha256,
            observed_utc=observed_utc,
        ),
    }

    return TrajectoryAnnotation(
        row_uid=row_uid,
        corpus_id=corpus_id,
        lane=lane,
        root_id_hash=root_id_hash,
        project_lineage_id=project_lineage_id,
        packed_shard_id=packed_shard_id,
        task_family=_normalize_task_family(lane, raw_family),
        raw_family=raw_family,
        source_model_id=str(rec.get("model_id") or "unknown"),
        source_model_uri=str(rec.get("model_uri") or "unknown"),
        source_dataset_repo=dataset_repo,
        source_manifest_commit=manifest_commit,
        exact_content_sha256=exact_content_sha256,
        exact_dup_group_id=exact_dup_group_id,
        is_exact_dup=is_exact_dup,
        near_dup_cluster_id=near_dup_cluster_id,
        is_near_dup=is_near_dup,
        cache_reuse_status=cache_reuse_status,
        source_manifest_split=source_manifest_split,
        evidence_citation_validity=evidence_validity,
        schema_validity=schema_validity,
        task_outcome=task_outcome,
        correct_stop_abstention=stop_abstention,
        truncation_or_infra_failure=trunc_infra,
        retry_fallback=retry_fallback,
        n_turns=n_turns,
        n_exec=n_exec,
        n_repl_errors=n_repl_errors,
        recovered_from_error=recovered_from_error,
        rights_status=rights_status,
        diagnosis_false_positive_flag=diag_fp_flag,
        rights_policy_revision=RIGHTS_POLICY_REVISION,
        eligibility=eligibility,
        eligibility_reasons=tuple(reasons),
        served_tokens=served_tokens,
        unique_tokens=unique_tokens,
        clean_tokens=clean_tokens,
        retokenized_tokens=retokenized_tokens,
        loss_bearing_tokens=loss_bearing_tokens,
        provenance=provenance,
    )


def _compute_row_texts_for_tok(rec: dict[str, Any]) -> tuple[str, str]:
    """Return ``(full_text, supervised_text)`` for exact Aleph-A-1B retokenization."""
    lane = str(rec.get("lane") or "")
    system = str(rec.get("system") or "")
    prompt = str(rec.get("prompt") or "")
    if lane == "prime_rlm":
        raw_trace = rec.get("trace")
        trace_items: list[Any] = raw_trace if isinstance(raw_trace, list) else []
        full_parts = [prompt]
        sup_parts: list[str] = []
        for t in trace_items:
            role = str(t.get("role") or "")
            txt = str(t.get("content") or "")
            reas = str(t.get("reasoning") or "")
            full_parts.append(f"{role}\n{reas}\n{txt}")
            if bool(t.get("supervise", False)):
                sup_parts.append(txt)
        return "\n".join(full_parts), "\n".join(sup_parts)
    completion = str(rec.get("content") or "")
    reasoning = str(rec.get("reasoning") or "")
    full_text = "\n".join(p for p in (system, prompt, reasoning, completion) if p)
    # Loss-bearing tokens are strictly the assistant final completion (reasoning excluded unless supervised)
    return full_text, completion


def _process_single_shard(
    args: tuple[str, str, str, str, str, str],
) -> tuple[str, str, list[tuple[TrajectoryAnnotation, int, bool]]]:
    """Process one JSONL shard in a worker process (streaming, low RAM, zero duplicate json.dumps)."""
    corpus_id, shard_path_s, dataset_repo, manifest_commit, tok_path_s, source_manifest_split = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    fp = Path(shard_path_s)
    tok = FastAlephTokenizer(Path(tok_path_s))
    raw_bytes = fp.read_bytes()
    shard_sha = hashlib.sha256(raw_bytes).hexdigest()
    packed_shard_id = f"{corpus_id}:{fp.stem}"

    recs: list[dict[str, Any]] = []
    raw_lines: list[str] = []
    full_texts: list[str] = []
    sup_texts: list[str] = []
    for ln in raw_bytes.decode("utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rec = json.loads(ln)
        recs.append(rec)
        raw_lines.append(ln)
        ft, st = _compute_row_texts_for_tok(rec)
        full_texts.append(ft)
        sup_texts.append(st)

    if not recs:
        return packed_shard_id, shard_sha, []

    retok_counts = tok.count_batch(full_texts)
    sup_counts = tok.count_batch(sup_texts)

    out: list[tuple[TrajectoryAnnotation, int, bool]] = []
    for idx, rec in enumerate(recs):
        lane = str(rec.get("lane") or "unknown")
        prompt = str(rec.get("prompt") or "")
        if lane == "prime_rlm":
            raw_trace = rec.get("trace")
            trace_list: list[Any] = raw_trace if isinstance(raw_trace, list) else []
            sim_text = prompt + " " + " ".join(str(t.get("content") or "")[:200] for t in trace_list)
        else:
            comp = str(rec.get("content") or "")
            sim_text = f"{prompt[:400]} {comp[:400]}"
        sh = simhash64(sim_text)
        ann = annotate_raw_row(
            rec,
            corpus_id=corpus_id,
            packed_shard_id=packed_shard_id,
            shard_sha256=shard_sha,
            dataset_repo=dataset_repo,
            manifest_commit=manifest_commit,
            retokenized_tokens=retok_counts[idx],
            loss_bearing_tokens=sup_counts[idx] if rec.get("finish_reason") != "length" else 0,
            tokenizer_sha256=tok.sha256,
            is_exact_dup=False,
            exact_dup_group_id="pending",
            near_dup_cluster_id=f"nd:{lane}:{sh:016x}",
            is_near_dup=False,
            source_manifest_split=source_manifest_split,
            apply_v1_1_fixes=True,
            raw_json_blob=raw_lines[idx],
        )
        out.append((ann, sh, rec.get("finish_reason") == "length"))
    return packed_shard_id, shard_sha, out


def annotate_corpus_shards(
    *,
    corpus_id: str,
    shards_dir: Path,
    dataset_repo: str,
    manifest_commit: str,
    tokenizer: FastAlephTokenizer,
    source_manifest_split: str = "train_extract",
    max_workers: int = 6,
) -> tuple[list[TrajectoryAnnotation], list[PackedShardRecord], dict[str, Any]]:
    """Annotate every JSONL shard in a completed Distillfall extract directory (read-only)."""
    shard_files = sorted(shards_dir.glob("*.jsonl"))
    tasks = [
        (corpus_id, str(fp), dataset_repo, manifest_commit, str(tokenizer.path), source_manifest_split)
        for fp in shard_files
    ]
    shard_results: dict[str, tuple[str, list[tuple[TrajectoryAnnotation, int, bool]]]] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(max_workers, len(tasks) or 1))) as ex:
        for sid, ssha, rows in ex.map(_process_single_shard, tasks):
            shard_results[sid] = (ssha, rows)
            print(f"        shard {sid}: {len(rows):,} rows", flush=True)

    # Deterministic corpus-wide exact & SimHash near-duplicate pass in sorted shard order
    seen_exact: dict[str, str] = {}
    near_buckets: dict[tuple[int, str], list[int]] = defaultdict(list)
    annotations: list[TrajectoryAnnotation] = []
    shard_hashes: dict[str, str] = {}
    shard_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "rows": 0,
            "served": 0,
            "unique": 0,
            "clean": 0,
            "retok": 0,
            "loss": 0,
            "rejections": Counter(),
            "lane": "",
        }
    )

    for packed_shard_id in sorted(shard_results):
        ssha, rows = shard_results[packed_shard_id]
        shard_hashes[packed_shard_id] = ssha
        for ann, sh, _is_trunc in rows:
            lane = ann.lane
            ex_sha = ann.exact_content_sha256
            is_exact_dup = ex_sha in seen_exact
            if not is_exact_dup:
                seen_exact[ex_sha] = f"ex:{ex_sha[:12]}"
            ex_gid = seen_exact[ex_sha]

            matched_sh: int | None = None
            for b in range(4):
                band_key = (b, f"{lane}:{(sh >> (b * 16)) & 0xFFFF:04x}")
                for prev_sh in near_buckets.get(band_key, ())[:24]:
                    if (sh ^ prev_sh).bit_count() <= 3:
                        matched_sh = prev_sh
                        break
                if matched_sh is not None:
                    break
            if matched_sh is None:
                near_cluster_id = f"nd:{lane}:{sh:016x}"
                is_near = False
                for b in range(4):
                    near_buckets[(b, f"{lane}:{(sh >> (b * 16)) & 0xFFFF:04x}")].append(sh)
            else:
                near_cluster_id = f"nd:{lane}:{matched_sh:016x}"
                is_near = True

            # Update dedup/eligibility/token accounting fields deterministically
            elig = ann.eligibility
            reasons = list(ann.eligibility_reasons)
            unique_tokens = 0 if is_exact_dup else ann.served_tokens
            clean_tokens = 0 if is_exact_dup else ann.clean_tokens
            cache_status = "exact_dup_within_corpus" if is_exact_dup else ann.cache_reuse_status
            if is_exact_dup and elig not in ("excluded_safety", "excluded_leakage"):
                elig = "excluded_duplicate"
                reasons = ["exact_content_duplicate"]
            elif (
                is_near
                and lane in ("cf_families", "dg_gym", "dyads", "goose_fillout")
                and elig in ("positive_target", "repair_example")
            ):
                elig = "audit_only"
                reasons = ["near_dup_cluster_member"]
            effective_loss = (
                ann.loss_bearing_tokens if elig in ("positive_target", "repair_example") else 0
            )
            if (
                is_exact_dup != ann.is_exact_dup
                or is_near != ann.is_near_dup
                or elig != ann.eligibility
                or effective_loss != ann.loss_bearing_tokens
                or ex_gid != ann.exact_dup_group_id
                or near_cluster_id != ann.near_dup_cluster_id
            ):
                ann = TrajectoryAnnotation(
                    **{
                        **ann.__dict__,
                        "exact_dup_group_id": ex_gid,
                        "is_exact_dup": is_exact_dup,
                        "near_dup_cluster_id": near_cluster_id,
                        "is_near_dup": is_near,
                        "cache_reuse_status": cache_status,
                        "eligibility": elig,
                        "eligibility_reasons": tuple(reasons),
                        "unique_tokens": unique_tokens,
                        "clean_tokens": clean_tokens,
                        "loss_bearing_tokens": effective_loss,
                    }
                )
            annotations.append(ann)

            stat = shard_stats[packed_shard_id]
            stat["lane"] = lane
            stat["rows"] += 1
            stat["served"] += ann.served_tokens
            stat["unique"] += ann.unique_tokens
            stat["clean"] += ann.clean_tokens
            stat["retok"] += ann.retokenized_tokens
            stat["loss"] += ann.loss_bearing_tokens
            if ann.eligibility != "positive_target":
                for r in ann.eligibility_reasons:
                    stat["rejections"][r] += 1

    packed_shards: list[PackedShardRecord] = []
    for sid in sorted(shard_stats):
        stat = shard_stats[sid]
        packed_shards.append(
            PackedShardRecord(
                packed_shard_id=sid,
                shard_kind="distillfall_jsonl_shard",
                corpus_id=corpus_id,
                regime_or_lane=str(stat["lane"]),
                row_count=int(stat["rows"]),
                served_tokens=int(stat["served"]),
                unique_tokens=int(stat["unique"]),
                clean_tokens=int(stat["clean"]),
                retokenized_tokens=int(stat["retok"]),
                loss_bearing_tokens=int(stat["loss"]),
                rejections=dict(sorted(stat["rejections"].items())),
                lane_or_source_tokens={str(stat["lane"]): int(stat["served"])},
                linked_transition_ids=(),
                provenance={
                    "source_revision": manifest_commit,
                    "verifier_id": "dg_annotator",
                    "verifier_version": ANNOTATOR_VERSION,
                    "origin": f"hf:{dataset_repo}",
                    "receipt_sha256": shard_hashes[sid],
                },
            )
        )

    return annotations, packed_shards, {"raw_items_count": len(annotations), "shard_hashes": shard_hashes}


def build_aleph_packed_shards_and_transitions(
    *,
    shard_gain_index_path: Path,
    receipts_dir: Path,
    stage1_anchor_manifest_path: Path,
    phase5_receipt_paths: list[Path],
) -> tuple[list[PackedShardRecord], list[CheckpointTransitionRecord]]:
    """Build Level-2 ``PackedShardRecord`` and Level-3 ``CheckpointTransitionRecord`` lists."""
    index_raw = shard_gain_index_path.read_bytes()
    index_sha = hashlib.sha256(index_raw).hexdigest()
    idx = json.loads(index_raw.decode("utf-8"))

    transitions: list[CheckpointTransitionRecord] = []
    shard_to_tx: dict[str, list[str]] = defaultdict(list)

    # 1. Direct unmerged->unmerged single-shard transitions
    for row in idx.get("all_direct_single_shard", []):
        sname = str(row["shard_name"])
        sid = f"aleph_1b:{sname}"
        tx_id = f"tx_direct:{sname}"
        shard_to_tx[sid].append(tx_id)
        transitions.append(
            CheckpointTransitionRecord(
                transition_id=tx_id,
                transition_kind=str(row.get("transition_kind") or "direct_unmerged"),
                from_checkpoint=f"aleph_1b:shard_{row['parent_shard']}",
                to_checkpoint=f"aleph_1b:{sname}",
                linked_packed_shard_ids=(sid,),
                worker_or_arm=str(row.get("worker") or "unknown"),
                regime=str(row.get("regime") or "unknown"),
                eval_pin_sha256=PINNED_DEV_PANEL_GOLD_SHA256,
                end_lr=row.get("end_lr"),
                swa_confound_note="none_direct_unmerged_to_unmerged",
                status="evaluated",
                lane_deltas_mnats={
                    "rt": float(row.get("gain_rt_mnats", 0.0)),
                    "tc": float(row.get("gain_tc_mnats", 0.0)),
                    "rttc": float(row.get("gain_rttc_mnats", 0.0)),
                    "swe": round(-1000.0 * float(row["delta_swe"]), 2) if "delta_swe" in row else "unknown",
                    "ot3": round(-1000.0 * float(row["delta_ot3"]), 2) if "delta_ot3" in row else "unknown",
                    "overall": float(row.get("gain_overall_mnats", 0.0)),
                },
                provenance={
                    "source_revision": (
                        f"baseline:{PINNED_BASELINE_SHARD_INDEX_COMMIT[:10]}|extended:shard_gain_index_v2"
                    ),
                    "verifier_id": "dev_panel_gold",
                    "verifier_version": "65536_pos_per_lane",
                    "receipt_sha256": index_sha,
                },
            )
        )

    # 2. Leg-1 anchor-normalized transitions
    for row in idx.get("all_leg1_anchor_normalized", []):
        sname = str(row["shard_name"])
        sid = f"aleph_1b:{sname}"
        tx_id = f"tx_leg1_excess:{sname}"
        shard_to_tx[sid].append(tx_id)
        transitions.append(
            CheckpointTransitionRecord(
                transition_id=tx_id,
                transition_kind=f"leg1_excess_{row.get('worker_class', 'unknown')}",
                from_checkpoint=f"aleph_1b:shard_{row['anchor_shard']}_merged",
                to_checkpoint=f"aleph_1b:{sname}",
                linked_packed_shard_ids=(sid,),
                worker_or_arm=str(row.get("worker") or "unknown"),
                regime=str(row.get("regime") or "unknown"),
                eval_pin_sha256=PINNED_DEV_PANEL_GOLD_SHA256,
                end_lr=float(row["end_lr"]) if row.get("end_lr") is not None else None,
                swa_confound_note="lr_scaled_phase1_leg1_unmerge_bounce_subtracted",
                status="evaluated",
                lane_deltas_mnats={
                    "rt": float(row.get("excess_gain_rt_mnats", 0.0)),
                    "tc": float(row.get("excess_gain_tc_mnats", 0.0)),
                    "rttc": float(row.get("excess_gain_rttc_mnats", 0.0)),
                    "swe": float(row.get("excess_gain_swe_mnats", 0.0)),
                    "ot3": float(row.get("excess_gain_ot3_mnats", 0.0)),
                    "overall": float(row.get("excess_gain_overall_mnats", 0.0)),
                },
                provenance={
                    "source_revision": (
                        f"baseline:{PINNED_BASELINE_SHARD_INDEX_COMMIT[:10]}|extended:shard_gain_index_v2"
                    ),
                    "verifier_id": "dev_panel_gold_leg1_normalized",
                    "verifier_version": "lr_scaled_4lane_v2",
                    "receipt_sha256": index_sha,
                },
            )
        )

    # 3. Canonical merged rounds
    for row in idx.get("all_canonical_rounds", []):
        rname = str(row["round"])
        tx_id = f"tx_round:{rname}"
        linked: list[str] = []
        for gs in row.get("gpu_shards", []):
            sid = f"aleph_1b:shard_{gs}"
            linked.append(sid)
            shard_to_tx[sid].append(tx_id)
        if row.get("tpu_shard") is not None:
            sid = f"aleph_1b:shard_{row['tpu_shard']}"
            linked.append(sid)
            shard_to_tx[sid].append(tx_id)
        transitions.append(
            CheckpointTransitionRecord(
                transition_id=tx_id,
                transition_kind=f"canonical_merge_{row.get('mode', 'unknown')}",
                from_checkpoint=f"aleph_1b:shard_{row['from_shard']}_merged",
                to_checkpoint=f"aleph_1b:shard_{row['to_shard']}_merged",
                linked_packed_shard_ids=tuple(linked),
                worker_or_arm="het_diloco_outer_merge",
                regime=f"round_{row.get('mode', 'unknown')}",
                eval_pin_sha256=PINNED_DEV_PANEL_GOLD_SHA256,
                end_lr=None,
                swa_confound_note="includes_swa_outer_averaging_per_shard_normalized",
                status="evaluated",
                lane_deltas_mnats={
                    "rt_per_shard": float(row.get("gain_rt_mnats_per_shard", 0.0)),
                    "tc_per_shard": float(row.get("gain_tc_mnats_per_shard", 0.0)),
                    "rttc_per_shard": float(row.get("gain_rttc_mnats_per_shard", 0.0)),
                    "overall_per_shard": float(row.get("gain_overall_mnats_per_shard", 0.0)),
                },
                provenance={
                    "source_revision": str(row.get("commit_oid") or "unknown"),
                    "verifier_id": "dev_panel_gold_canonical_merge",
                    "verifier_version": "65536_pos_per_lane",
                    "receipt_sha256": index_sha,
                },
                extra={
                    "n_shards_advanced": int(row.get("n_shards_advanced", 0)),
                    "merged_overall_nll": row.get("merged_overall_nll"),
                    "merged_rt": row.get("merged_rt"),
                    "merged_tc": row.get("merged_tc"),
                    "merged_swe": row.get("merged_swe"),
                    "merged_ot3": row.get("merged_ot3"),
                },
            )
        )

    # 4. Upcoming terminal shard_104 (explicitly unknown_pending_eval)
    shard_to_tx["aleph_1b:shard_104"].append("tx_pending:shard_104")
    transitions.append(
        CheckpointTransitionRecord(
            transition_id="tx_pending:shard_104",
            transition_kind="pending_terminal_anneal",
            from_checkpoint="aleph_1b:shard_103_merged",
            to_checkpoint="aleph_1b:shard_104",
            linked_packed_shard_ids=("aleph_1b:shard_104",),
            worker_or_arm="unknown",
            regime="full_monty_neurips_tsinghua_anneal",
            eval_pin_sha256=PINNED_DEV_PANEL_GOLD_SHA256,
            end_lr=2.5e-5,
            swa_confound_note="missing_eval_receipt",
            status="unknown_pending_eval",
            lane_deltas_mnats={
                "rt": "unknown",
                "tc": "unknown",
                "swe": "unknown",
                "ot3": "unknown",
                "overall": "unknown",
            },
            provenance={
                "source_revision": "shard_gain_index_v2",
                "verifier_id": "dev_panel_gold",
                "verifier_version": "pending",
                "receipt_sha256": index_sha,
            },
        )
    )

    # 5. Phase-5 10M post-train arms (real receipts from aleph-10m-tpu-vs-distillfall)
    for rp in phase5_receipt_paths:
        if not rp.is_file():
            continue
        rbytes = rp.read_bytes()
        rsha = hashlib.sha256(rbytes).hexdigest()
        rc = json.loads(rbytes.decode("utf-8"))
        arm = str(rc.get("arm") or rp.stem)
        transitions.append(
            CheckpointTransitionRecord(
                transition_id=f"tx_phase5_10m:{arm}",
                transition_kind="posttrain_10m_full_tied_bf16",
                from_checkpoint=str(rc.get("parent_checkpoint") or "aleph_a_1b_s104_native_bf16.safetensors"),
                to_checkpoint=str(rc.get("final_ckpt", {}).get("file") or f"{arm}_final_10m"),
                linked_packed_shard_ids=(
                    f"anchor_pack:{rc.get('base_pack_shard', 'stage1_v4_s3_replay20_math25_100m')}",
                ),
                worker_or_arm=arm,
                regime="phase5_distillfall_10m_tpu_bench",
                eval_pin_sha256="metta_research_bench_v1",
                end_lr=None,
                swa_confound_note="no_swa_single_arm_10m_positions",
                status="evaluated",
                lane_deltas_mnats={
                    "dev_panel_rt": "unknown",
                    "dev_panel_tc": "unknown",
                    "metta_solved_and_stopped": "0/40",
                },
                provenance={
                    "source_revision": "1f6360515135358764e46bf0aad050fc92e22dd5",
                    "verifier_id": "dg.distillfall_10m_benchmark",
                    "verifier_version": str(rc.get("schema") or "v1"),
                    "receipt_sha256": rsha,
                },
                extra={
                    "teacher_mode": rc.get("teacher_mode"),
                    "total_positions": rc.get("total_positions"),
                    "base_packs_consumed": rc.get("base_packs_consumed"),
                    "teacher_packs_consumed": rc.get("teacher_packs_consumed"),
                    "teacher_unique_packs_received": rc.get("teacher_unique_packs_received"),
                    "teacher_pack_replay_ratio": rc.get("teacher_pack_replay_ratio"),
                    "final_ckpt_sha256": rc.get("final_ckpt", {}).get("sha256"),
                },
            )
        )

    # Level-2 Aleph-A-1B pretraining shards (s32..s104)
    packed_shards: list[PackedShardRecord] = []
    comps: dict[str, Any] = {
        (f"shard_{k}" if str(k).isdigit() else str(k)): v
        for k, v in idx.get("all_shard_compositions_s32_s104", {}).items()
    }
    for sname in sorted(comps.keys(), key=lambda x: int(x.split("_")[-1])):
        comp = comps[sname]
        sid = f"aleph_1b:{sname}"
        rpath = receipts_dir / sname / "ADMISSION_RECEIPT.json"
        rejections: dict[str, int] = {}
        rsha = index_sha
        if rpath.is_file():
            rb = rpath.read_bytes()
            rsha = hashlib.sha256(rb).hexdigest()
            rc_data = json.loads(rb.decode("utf-8"))
            agg_rej: Counter[str] = Counter()
            for lane_info in (rc_data.get("lanes") or {}).values():
                for rk, rv in (lane_info.get("rejections") or {}).items():
                    agg_rej[str(rk)] += int(rv)
            rejections = dict(sorted(agg_rej.items()))
        total_pos = int(comp.get("total_positions") or 0)
        packed_shards.append(
            PackedShardRecord(
                packed_shard_id=sid,
                shard_kind="aleph_pretrain_shard",
                corpus_id="aleph_a_1b_pretrain",
                regime_or_lane=str(comp.get("regime") or "unknown"),
                row_count=None,
                served_tokens=total_pos,
                unique_tokens="unknown",
                clean_tokens=total_pos,
                retokenized_tokens=total_pos,
                loss_bearing_tokens=total_pos,
                rejections=rejections,
                lane_or_source_tokens={
                    str(k): float(v) for k, v in (comp.get("lanes_M") or {}).items()
                },
                linked_transition_ids=tuple(shard_to_tx.get(sid, ())),
                provenance={
                    "source_revision": "AlephFunk/aleph-next-6b-v1",
                    "verifier_id": "ADMISSION_RECEIPT",
                    "verifier_version": "aleph_pretrain_v1",
                    "receipt_sha256": rsha,
                },
            )
        )

    # Level-2 Stage-1 anchor pack
    if stage1_anchor_manifest_path.is_file():
        ab = stage1_anchor_manifest_path.read_bytes()
        asha = hashlib.sha256(ab).hexdigest()
        am = json.loads(ab.decode("utf-8"))
        aid = f"anchor_pack:{am.get('arm_name', 'stage1_v4_s3_replay20_math25_100m')}"
        packed_shards.append(
            PackedShardRecord(
                packed_shard_id=aid,
                shard_kind="sft_anchor_pack",
                corpus_id="aleph_stage1_anchor",
                regime_or_lane="stage1_v4_replay20_math25",
                row_count=int(am.get("unique_roots") or 0),
                served_tokens=int(am.get("total_positions") or 0),
                unique_tokens=int(am.get("total_positions") or 0) - int(am.get("padding_tokens") or 0),
                clean_tokens=int(am.get("supervised_tokens") or 0) + int(am.get("masked_context_tokens") or 0),
                retokenized_tokens=int(am.get("total_positions") or 0),
                loss_bearing_tokens=int(am.get("supervised_tokens") or 0),
                rejections={
                    "padding_tokens": int(am.get("padding_tokens") or 0),
                    "duplicate_roots": int(am.get("duplicate_roots") or 0),
                    "overlap_with_previous_shards": int(am.get("overlap_with_previous_shards") or 0),
                },
                lane_or_source_tokens={
                    str(k): int(v.get("supervised_tokens", 0))
                    for k, v in (am.get("by_pool_group") or {}).items()
                },
                linked_transition_ids=tuple(
                    t.transition_id for t in transitions if aid in t.linked_packed_shard_ids
                ),
                provenance={
                    "source_revision": str(am.get("artifacts", {}).get("pack_index_sha256", "")),
                    "verifier_id": str(am.get("schema") or "dg.stage1_v4.shard_manifest.v1"),
                    "verifier_version": "v1",
                    "receipt_sha256": asha,
                },
            )
        )

    return packed_shards, transitions
