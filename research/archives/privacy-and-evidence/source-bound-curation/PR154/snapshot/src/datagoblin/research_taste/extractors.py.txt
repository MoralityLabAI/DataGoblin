"""Source-specific extractors for DG-ResearchTaste-100M priority sources.

Implements CPU-only deterministic extraction for:
1. Daoze/ReviewRebuttal (reviews_parquet + rebuttals_parquet; union official test holdout)
2. math-ai/StackMathQA (MathOverflow + substantive Cross Validated & Physics SE threads)
3. elifesciences/elife-article-xml (JATS XML without external entity resolution)
4. NoviScl/AI-Researcher (ideation + execution reviews linked across 43 executed ideas)
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .gates import (
    UnsafeXMLError,
    content_sha256,
    matches_eval_benchmark,
    sanitize_jats_xml,
    scan_and_redact_text,
)
from .schema import (
    FAMILY_PARENT_LANES,
    NormalizedResearchEpisode,
    empty_labels,
    make_label,
)

ACQUIRED_DATE = "2026-11-29"

# --- Shared helpers ---
_NUM_PREFIX_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_MO_POST_ID_RE = re.compile(r"https?://([^/]+)/questions/(\d+)")
_ELIFE_FNAME_RE = re.compile(r"elife-(\d+)(?:-[a-z]+)?-(?:v|r)(\d+)", re.IGNORECASE)

_RESEARCH_CRITIQUE_TERMS = re.compile(
    r"(?i)\b(?:counterexample|assumption|identifiab|asymptotic|ablation|baseline|confound|"
    r"falsif|hypothesis|generaliz|contradict|flaw|limitation|methodology|empirical|"
    r"proof|lemma|theorem|conjecture|fallacy|bias|variance|calibration|reproduc|"
    r"replicat|failed|negative result|null result|disagree|revision|rebuttal|experiment|"
    r"estimator|causal|bayesian|renormalization|perturbation|bound|convergence|soundness)\b"
)

_ELIFE_IMPORTANCE_TERMS = ("landmark", "fundamental", "important", "valuable", "useful")
_ELIFE_EVIDENCE_TERMS = ("exceptional", "compelling", "convincing", "solid", "incomplete", "inadequate")

_CC_BY_OR_CC0_RE = re.compile(
    r"(?i)(?:creativecommons\.org/licenses/by(?:/|\b)|creativecommons\.org/publicdomain/zero|\bcc[\s-]*by\b|\bcc0\b)"
)
_RESTRICTIVE_LICENSE_RE = re.compile(
    r"(?i)(?:\bby-nc\b|\bby-nd\b|non-?commercial|all rights reserved|no derivatives)"
)


def parse_leading_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    m = _NUM_PREFIX_RE.match(str(value))
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def compute_research_taste_density(text: str) -> float:
    """Count distinct research-critique / methodology signal density per 1k chars."""
    if not text:
        return 0.0
    hits = _RESEARCH_CRITIQUE_TERMS.findall(text)
    distinct = len({h.lower() for h in hits})
    rate = len(hits) / max(len(text) / 1000.0, 0.5)
    return min(10.0, distinct * 0.45 + min(rate, 6.0) * 0.6)


def normalize_ai_idea_id(raw_id: Any) -> str:
    return re.sub(r"\s*_\s*", "_", str(raw_id or "").strip())


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    return "" if s.lower() in {"null", "none", "nan"} else s


@dataclass
class ExtractionOutcome:
    source_name: str
    family: str
    episodes: list[NormalizedResearchEpisode] = field(default_factory=list)
    candidate_rows: int = 0
    exclusions: Counter[str] = field(default_factory=Counter)
    official_holdout_roots: set[str] = field(default_factory=set)
    fetched_bytes: int = 0
    rights_summary: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 1. Daoze/ReviewRebuttal Extractor
# =============================================================================
def extract_review_rebuttal_records(
    reviews_train_rows: list[dict[str, Any]],
    rebuttals_train_rows: list[dict[str, Any]],
    reviews_test_paper_ids: set[str],
    rebuttals_test_paper_ids: set[str],
    *,
    source_revision: str = "0171bacee24a9d405792a32231dabcdb3788b365",
    source_uri: str = "https://huggingface.co/datasets/Daoze/ReviewRebuttal",
    fetched_bytes: int = 0,
    max_roots: int | None = None,
) -> ExtractionOutcome:
    """Extract chronological peer-review & rebuttal episodes with strict test-union exclusion."""
    out = ExtractionOutcome(
        source_name="review_rebuttal",
        family="peer_review_revision",
        fetched_bytes=fetched_bytes,
        rights_summary={
            "source_name": "review_rebuttal",
            "source_uri": source_uri,
            "source_revision": source_revision,
            "dataset_card_license": "Apache-2.0",
            "underlying_component_rights": "OpenReview venue/author review and rebuttal terms; pending independent steward rights sign-off",
            "rights_status": "card_permissive_upstream_review",
            "attribution_required": True,
            "training_ready": False,
        },
    )
    union_test_ids = {str(x) for x in (reviews_test_paper_ids | rebuttals_test_paper_ids) if x}
    for pid in union_test_ids:
        out.official_holdout_roots.add(f"rr:paper:{pid}")
        out.official_holdout_roots.add(pid)

    # Index rebuttals_train by paper_id -> reviewer_id -> genuine chronological turns (strip msg[0], msg[1])
    rebuttal_by_paper: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(dict)
    rebuttal_conf_by_paper: dict[str, str] = {}
    for row in rebuttals_train_rows:
        out.candidate_rows += 1
        pid = _safe_str(row.get("paper_id"))
        if not pid:
            out.exclusions["malformed_missing_paper_id"] += 1
            continue
        if pid in union_test_ids:
            out.exclusions["official_test_union_overlap_rebuttal"] += 1
            continue
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3:
            out.exclusions["malformed_rebuttal_messages"] += 1
            continue
        rev_id = _safe_str(row.get("reviewer_id")) or "AnonReviewer"
        conf = _safe_str(row.get("conference_year_track"))
        if conf:
            rebuttal_conf_by_paper.setdefault(pid, conf)
        # Strip synthetic system prompt (msg[0]) and <<paper_id>> wrapper (msg[1])
        genuine_turns: list[dict[str, str]] = []
        for idx, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            role = _safe_str(m.get("role"))
            content = _safe_str(m.get("content"))
            if not content:
                continue
            if idx == 0 and role == "system":
                continue
            if idx == 1 and (f"<<{pid}>>" in content or "reviewer ID is assigned" in content):
                continue
            turn_role = (
                "reviewer_initial_review"
                if len(genuine_turns) == 0 and role == "assistant"
                else ("author_rebuttal" if role == "user" else "reviewer_followup")
            )
            genuine_turns.append({"role": turn_role, "text": content})
        if len(genuine_turns) < 2:
            out.exclusions["rebuttal_no_dialogue"] += 1
            continue
        # Keep longest thread if duplicate (paper_id, reviewer_id)
        existing = rebuttal_by_paper[pid].get(rev_id)
        if existing is None or sum(len(t["text"]) for t in genuine_turns) > sum(
            len(t["text"]) for t in existing
        ):
            rebuttal_by_paper[pid][rev_id] = genuine_turns

    seen_paper_ids: set[str] = set()
    reviews_by_paper: dict[str, dict[str, Any]] = {}
    for row in reviews_train_rows:
        out.candidate_rows += 1
        pid = _safe_str(row.get("paper_id"))
        if not pid:
            out.exclusions["malformed_missing_paper_id"] += 1
            continue
        if pid in union_test_ids:
            out.exclusions["official_test_union_overlap_review"] += 1
            continue
        if pid in reviews_by_paper:
            out.exclusions["duplicate_paper_id_within_reviews"] += 1
            continue
        reviews_by_paper[pid] = row

    all_pids = sorted(set(reviews_by_paper.keys()) | set(rebuttal_by_paper.keys()))
    if max_roots is not None:
        all_pids = all_pids[:max_roots]

    for pid in all_pids:
        if pid in seen_paper_ids:
            continue
        seen_paper_ids.add(pid)
        rrow = reviews_by_paper.get(pid)
        rthreads = rebuttal_by_paper.get(pid, {})
        conf = _safe_str((rrow or {}).get("conference_year_track")) or rebuttal_conf_by_paper.get(pid, "")
        year_m = _YEAR_RE.search(conf)
        timestamps = [f"{year_m.group(1)}-01-01"] if year_m else []

        reviews_list = (rrow or {}).get("reviews")
        if rrow is not None and not isinstance(reviews_list, list):
            out.exclusions["malformed_reviews_list"] += 1
            continue
        reviews_list = reviews_list or []

        # Collect per-reviewer structured reviews + matched chronological rebuttal turns
        chrono_events: list[dict[str, Any]] = []
        initial_scores: list[float] = []
        final_scores: list[float] = []
        score_deltas: list[float] = []
        confidences: list[float] = []
        matched_reviewers: set[str] = set()
        score_revision_sections: list[str] = []

        text_sections: list[str] = [
            f"### Research Peer-Review & Revision Episode\nVenue: {conf or 'Unknown Venue'}\nPaper ID: {pid}"
        ]

        # Phase 1 (pre-decision): Initial independent peer reviews
        order_idx = 0
        for idx, rev in enumerate(reviews_list):
            if not isinstance(rev, dict):
                continue
            rev_id = _safe_str(rev.get("reviewer_id")) or f"Reviewer_{idx + 1}"
            rev_title = _safe_str(rev.get("review_title"))
            rev_body = _safe_str(rev.get("review_content"))
            if not rev_body and rev_id in rthreads:
                rev_body = rthreads[rev_id][0]["text"]
            if len(rev_body) < 120:
                continue

            init_sc_obj = rev.get("initial_score_unified") or rev.get("initial_score") or {}
            fin_sc_obj = rev.get("final_score_unified") or rev.get("final_score") or {}
            init_r = parse_leading_float(
                init_sc_obj.get("rating") if isinstance(init_sc_obj, dict) else init_sc_obj
            )
            fin_r = parse_leading_float(
                fin_sc_obj.get("rating") if isinstance(fin_sc_obj, dict) else fin_sc_obj
            )
            conf_obj = rev.get("initial_score") or {}
            conf_v = parse_leading_float(
                conf_obj.get("confidence") if isinstance(conf_obj, dict) else None
            )
            if init_r is not None:
                initial_scores.append(init_r)
            if fin_r is not None:
                final_scores.append(fin_r)
            if init_r is not None and fin_r is not None:
                score_deltas.append(fin_r - init_r)
            if conf_v is not None:
                confidences.append(conf_v)

            header_bits = [f"[{rev_id} — Initial Review]"]
            if init_r is not None:
                header_bits.append(f"Initial Rating: {init_r:g}/10")
            if conf_v is not None:
                header_bits.append(f"Confidence: {conf_v:g}/5")
            if rev_title:
                header_bits.append(f"Title: {rev_title}")
            block = "\n".join(header_bits) + "\n" + rev_body
            text_sections.append(block)
            order_idx += 1
            chrono_events.append(
                {
                    "order": order_idx,
                    "role": "reviewer_initial_review",
                    "actor": rev_id,
                    "pre_decision": True,
                    "initial_rating": init_r,
                    "confidence": conf_v,
                }
            )

            # Attach chronological rebuttal & follow-up for this reviewer if present
            if rev_id in rthreads:
                matched_reviewers.add(rev_id)
                for turn in rthreads[rev_id][1:]:
                    order_idx += 1
                    label_role = (
                        "Author Rebuttal & Revision"
                        if turn["role"] == "author_rebuttal"
                        else "Reviewer Follow-up"
                    )
                    text_sections.append(f"[{rev_id} — {label_role}]\n{turn['text']}")
                    chrono_events.append(
                        {
                            "order": order_idx,
                            "role": turn["role"],
                            "actor": rev_id,
                            "pre_decision": True,
                        }
                    )
                if init_r is not None and fin_r is not None and abs(fin_r - init_r) > 1e-6:
                    score_revision_sections.append(
                        f"[{rev_id} — Score Revision] Initial: {init_r:g}/10 -> Final: {fin_r:g}/10 (delta {fin_r - init_r:+g})"
                    )

        # Include any unmatched rebuttal threads (e.g. rebuttal-only papers)
        for rev_id, turns in sorted(rthreads.items()):
            if rev_id in matched_reviewers:
                continue
            for turn in turns:
                if len(turn["text"]) < 60:
                    continue
                order_idx += 1
                role_label = {
                    "reviewer_initial_review": "Initial Review",
                    "author_rebuttal": "Author Rebuttal & Revision",
                    "reviewer_followup": "Reviewer Follow-up",
                }.get(turn["role"], turn["role"])
                text_sections.append(f"[{rev_id} — {role_label}]\n{turn['text']}")
                chrono_events.append(
                    {
                        "order": order_idx,
                        "role": turn["role"],
                        "actor": rev_id,
                        "pre_decision": True,
                    }
                )

        if order_idx == 0:
            out.exclusions["empty_or_too_short_review"] += 1
            continue

        pre_decision_text = "\n\n".join(text_sections)
        pre_decision_char_end = len(pre_decision_text)

        # Phase 2 (post-decision): Metareview & Editorial Decision (stored & masked separately!)
        metareview = _safe_str((rrow or {}).get("metareview"))
        decision = _safe_str((rrow or {}).get("decision"))
        # This legacy cutoff concerns editorial outcome only. Follow-up prose can
        # disclose score changes; never use it to predict review score revisions.
        post_sections: list[str] = list(score_revision_sections)
        if metareview:
            order_idx += 1
            post_sections.append(f"[Area Chair Metareview]\n{metareview}")
            chrono_events.append(
                {"order": order_idx, "role": "metareview", "actor": "AreaChair", "pre_decision": False}
            )
        if decision:
            order_idx += 1
            post_sections.append(f"[Editorial Decision]\n{decision}")
            chrono_events.append(
                {"order": order_idx, "role": "editorial_decision", "actor": "ProgramCommittee", "pre_decision": False}
            )

        full_text = pre_decision_text + ("\n\n" + "\n\n".join(post_sections) if post_sections else "")
        if len(full_text) < 400:
            out.exclusions["too_short_episode"] += 1
            continue

        if matches_eval_benchmark(pid) or matches_eval_benchmark(conf):
            out.exclusions["eval_benchmark_marker"] += 1
            continue

        scan = scan_and_redact_text(full_text)
        if not scan.ok:
            out.exclusions[scan.rejection_reason or "etiquette_rejected"] += 1
            continue
        cleaned_text = scan.cleaned_text
        # Adjust pre_decision boundary proportionally if redactions shifted length
        if len(cleaned_text) != len(full_text):
            pre_scan = scan_and_redact_text(pre_decision_text)
            pre_decision_char_end = len(pre_scan.cleaned_text)

        # Compute reviewer disagreement (spread of initial ratings) & score revision signal
        disagreement: float | None = None
        if len(initial_scores) >= 2:
            disagreement = round(max(initial_scores) - min(initial_scores), 3)
        any_score_change = any(abs(d) > 1e-6 for d in score_deltas)
        has_rebuttal = bool(rthreads)

        labels = empty_labels()
        if decision:
            labels["outcome"] = make_label(
                decision, scale="venue_editorial_decision", source="openreview_committee_human_judgment"
            )
        if disagreement is not None:
            labels["reviewer_disagreement"] = make_label(
                disagreement, scale="rating_range_0_to_10", source="openreview_initial_ratings"
            )

        taste_density = compute_research_taste_density(cleaned_text)
        quality_score = (
            taste_density
            + (2.5 if has_rebuttal else 0.0)
            + (2.0 if any_score_change else 0.0)
            + (1.5 if (disagreement is not None and disagreement >= 2.0) else 0.0)
            + (1.0 if metareview else 0.0)
        )

        ep = NormalizedResearchEpisode(
            episode_id=f"rr:{pid}",
            family="peer_review_revision",
            parent_lane=FAMILY_PARENT_LANES["peer_review_revision"],
            source_name="review_rebuttal",
            identity={
                "source_uri": source_uri,
                "source_revision": source_revision,
                "original_ids": [pid],
                "canonical_root": f"rr:paper:{pid}",
                "split_group": f"rr:paper:{pid}",
                "lineage_edges": [],
                "original_split": "train",
                "assigned_split": None,
                "content_sha256": content_sha256(cleaned_text),
                "acquired_date": ACQUIRED_DATE,
                "rights_receipt": dict(out.rights_summary),
            },
            context={
                "venue_or_domain": conf or None,
                "prior_hypotheses": None,
                "evidence_at_decision": "peer_reviews_and_rebuttal_dialogue",
                "unresolved_questions": None,
                "budget": None,
                "budget_observed": False,
                "timestamps": timestamps,
            },
            action={
                "proposed_investigation": None,
                "rationale": "chronological_peer_review_and_rebuttal",
                "alternatives": [
                    f"{e['actor']}: initial={e.get('initial_rating')}"
                    for e in chrono_events
                    if e["role"] == "reviewer_initial_review"
                ],
                "chronological_events": chrono_events,
                "outcome": decision or None,
                "post_action_observations": {
                    "metareview_present": bool(metareview),
                    "decision": decision or None,
                    "score_deltas": score_deltas,
                    "post_action_masked": True,
                },
            },
            authority={
                "primary_authority": "human_judgment",
                "claims": [
                    {
                        "component": "peer_reviews_and_metareview",
                        "authority": "human_judgment",
                        "note": "Noisy human judgment; editorial decision is not proof of truth.",
                    },
                    {
                        "component": "author_rebuttals",
                        "authority": "attributed_author_claim",
                        "note": "Attributed author defense/revision claims.",
                    },
                ],
                "rights_status": "card_permissive_upstream_review",
                "verification_status": "unverified_human_judgment",
            },
            labels=labels,
            objectives={
                "loss_mask_strategy": "ntp_full_only_until_rt02_source_event_join",
                "pre_decision_char_end": pre_decision_char_end,
                "legacy_boundary_role": "editorial_outcome_only_not_review_revision",
                "pairwise_eligible": False,
                "revision_eligible": False,
                "prospective_outcome_eligible": False,
            },
            text=cleaned_text,
            quality_score=quality_score,
            metadata={
                "num_reviews": len(reviews_list),
                "num_rebuttal_threads": len(rthreads),
                "any_score_change": any_score_change,
                "redacted_emails": scan.redacted_emails,
                "redacted_paths": scan.redacted_paths,
            },
        )
        ep.validate()
        out.episodes.append(ep)

    return out


def extract_review_rebuttal_from_dir(
    raw_dir: Path, *, max_roots: int | None = None
) -> ExtractionOutcome:
    import pyarrow.parquet as pq

    files = [
        raw_dir / "reviews_train.parquet",
        raw_dir / "reviews_test.parquet",
        raw_dir / "rebuttals_train.parquet",
        raw_dir / "rebuttals_test.parquet",
    ]
    fetched = sum(p.stat().st_size for p in files if p.is_file())
    reviews_test_ids = set(
        pq.read_table(raw_dir / "reviews_test.parquet", columns=["paper_id"])["paper_id"].to_pylist()
    )
    rebuttals_test_ids = set(
        pq.read_table(raw_dir / "rebuttals_test.parquet", columns=["paper_id"])["paper_id"].to_pylist()
    )
    reviews_train_rows = pq.read_table(raw_dir / "reviews_train.parquet").to_pylist()
    rebuttals_train_rows = pq.read_table(raw_dir / "rebuttals_train.parquet").to_pylist()
    return extract_review_rebuttal_records(
        reviews_train_rows,
        rebuttals_train_rows,
        reviews_test_ids,
        rebuttals_test_ids,
        fetched_bytes=fetched,
        max_roots=max_roots,
    )


# =============================================================================
# 2. math-ai/StackMathQA (MathOverflow + Cross Validated + Physics SE)
# =============================================================================
def extract_stackmathqa_stream(
    jsonl_paths: list[tuple[str, Path]],
    *,
    source_revision: str = "5a3e18f6fa122652e1959c3cc3e714758778fdad",
    source_uri: str = "https://huggingface.co/datasets/math-ai/StackMathQA",
    max_roots: int | None = None,
) -> ExtractionOutcome:
    """Extract grouped research-level MathOverflow + substantive Stats/Physics threads."""
    out = ExtractionOutcome(
        source_name="stackmathqa_research_math",
        family="research_math",
        fetched_bytes=sum(p.stat().st_size for _, p in jsonl_paths if p.is_file()),
        rights_summary={
            "source_name": "stackmathqa_research_math",
            "source_uri": source_uri,
            "source_revision": source_revision,
            "dataset_card_license": "CC-BY-4.0",
            "upstream_license": "CC-BY-SA-4.0 (date-dependent StackExchange CC BY-SA 2.5/3.0/4.0)",
            "attribution_note": "Original post URL and post_id preserved per record; StackMathQA dump omits original author handles and post creation dates (contains dump date 2023-03-29). Flagged for steward attribution/share-alike sign-off.",
            "rights_status": "card_permissive_upstream_review",
            "attribution_required": True,
            "share_alike": True,
            "training_ready": False,
        },
    )
    seen_roots: set[str] = set()

    for site_label, path in jsonl_paths:
        if not path.is_file():
            out.exclusions[f"missing_file_{site_label}"] += 1
            continue
        is_mo = site_label == "mathoverflow"
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if max_roots is not None and len(out.episodes) >= max_roots:
                    break
                line = line.strip()
                if not line:
                    continue
                out.candidate_rows += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    out.exclusions["malformed_json"] += 1
                    continue
                if not isinstance(row, dict):
                    out.exclusions["malformed_row_type"] += 1
                    continue
                q_text = _safe_str(row.get("Q"))
                a_list = row.get("A_list")
                meta = row.get("meta")
                if not q_text or not isinstance(a_list, list) or not isinstance(meta, dict):
                    out.exclusions["malformed_missing_fields"] += 1
                    continue
                url = _safe_str(meta.get("url"))
                m_url = _MO_POST_ID_RE.match(url)
                if not m_url:
                    out.exclusions["quarantined_missing_provenance_url"] += 1
                    continue
                host, post_id = m_url.group(1).lower(), m_url.group(2)
                root_id = f"se:{host}:{post_id}"
                if root_id in seen_roots:
                    out.exclusions["duplicate_post_id"] += 1
                    continue

                answers = [_safe_str(a) for a in a_list if isinstance(a, str) and len(_safe_str(a)) >= 80]
                if not answers:
                    out.exclusions["no_substantive_answer"] += 1
                    continue

                q_score = parse_leading_float(meta.get("question_score"))
                q_score_int = int(q_score) if q_score is not None else 0
                answer_count = len(answers)
                total_chars = len(q_text) + sum(len(a) for a in answers)

                # Research-level filter (MathOverflow primary; stricter methodological filter for Stats & Physics SE)
                if is_mo:
                    if q_score_int < 2 or total_chars < 500:
                        out.exclusions["filtered_low_signal_mo"] += 1
                        continue
                else:
                    if q_score_int < 8 or total_chars < 1200:
                        out.exclusions[f"filtered_low_signal_{site_label}"] += 1
                        continue
                    density_check = compute_research_taste_density(q_text + "\n" + answers[0])
                    if density_check < 2.2:
                        out.exclusions[f"filtered_non_methodological_{site_label}"] += 1
                        continue

                # Build chronological / multi-answer structured episode
                # Cap answers at 5 to avoid sprawling list-questions while preserving competing approaches
                kept_answers = answers[:5]
                q_section = (
                    f"### Research Question & Expert Alternatives ({host})\n"
                    f"Source URL: {url} (Post ID: {post_id})\n\n"
                    f"[Question]\n{q_text}"
                )
                pre_decision_char_end = len(q_section)
                ans_sections = [
                    f"[Expert Response {i + 1}]\n{ans}" for i, ans in enumerate(kept_answers)
                ]
                full_text = q_section + "\n\n" + "\n\n".join(ans_sections)

                if matches_eval_benchmark(url):
                    out.exclusions["eval_benchmark_marker"] += 1
                    continue

                scan = scan_and_redact_text(full_text)
                if not scan.ok:
                    out.exclusions[scan.rejection_reason or "etiquette_rejected"] += 1
                    continue
                cleaned_text = scan.cleaned_text
                if len(cleaned_text) != len(full_text):
                    pre_decision_char_end = len(scan_and_redact_text(q_section).cleaned_text)

                seen_roots.add(root_id)
                ts_raw = _safe_str(meta.get("timestamp"))
                timestamps = [ts_raw] if ts_raw else []
                taste_density = compute_research_taste_density(cleaned_text)
                quality_score = (
                    taste_density
                    + min(math.log1p(max(q_score_int, 0)), 4.0)
                    + (1.8 if answer_count >= 2 else 0.0)
                    + (1.5 if is_mo else 0.0)
                )

                labels = empty_labels()
                labels["interest"] = make_label(
                    q_score_int, scale="stackexchange_question_votes", source=f"{host}_community_votes"
                )

                ep = NormalizedResearchEpisode(
                    episode_id=f"smqa:{site_label}:{post_id}",
                    family="research_math",
                    parent_lane=FAMILY_PARENT_LANES["research_math"],
                    source_name=f"stackmathqa_{site_label}",
                    identity={
                        "source_uri": url,
                        "source_revision": source_revision,
                        "original_ids": [f"{host}:{post_id}", post_id],
                        "canonical_root": root_id,
                        "split_group": root_id,
                        "lineage_edges": [],
                        "original_split": "unsplit_upstream",
                        "assigned_split": None,
                        "content_sha256": content_sha256(cleaned_text),
                        "acquired_date": ACQUIRED_DATE,
                        "rights_receipt": {
                            **out.rights_summary,
                            "post_url": url,
                            "post_id": post_id,
                            "dump_timestamp": ts_raw or None,
                        },
                    },
                    context={
                        "venue_or_domain": host,
                        "prior_hypotheses": None,
                        "evidence_at_decision": "research_question_statement",
                        "unresolved_questions": q_text[:280],
                        "budget": None,
                        "budget_observed": False,
                        "timestamps": timestamps,
                    },
                    action={
                        "proposed_investigation": None,
                        "rationale": "multi_answer_mathematical_or_methodological_analysis",
                        "alternatives": [f"answer_{i + 1}_chars_{len(a)}" for i, a in enumerate(kept_answers)],
                        "chronological_events": [
                            {"order": 1, "role": "research_question", "pre_decision": True},
                            *[
                                {"order": i + 2, "role": "expert_answer", "pre_decision": False}
                                for i in range(len(kept_answers))
                            ],
                        ],
                        "outcome": None,
                        "post_action_observations": {
                            "num_answers": answer_count,
                            "post_action_masked": True,
                        },
                    },
                    authority={
                        "primary_authority": "human_judgment",
                        "claims": [
                            {
                                "component": "question_and_answers",
                                "authority": "human_judgment",
                                "note": "Community mathematical/methodological responses; not kernel-checked.",
                            }
                        ],
                        "rights_status": "card_permissive_upstream_review",
                        "verification_status": "unverified_human_judgment",
                    },
                    labels=labels,
                    objectives={
                        "loss_mask_strategy": "ntp_full_only_until_rt02_source_event_join",
                        "pre_decision_char_end": pre_decision_char_end,
                        "pairwise_eligible": False,
                        "revision_eligible": False,
                        "prospective_outcome_eligible": False,
                    },
                    text=cleaned_text,
                    quality_score=quality_score,
                    metadata={
                        "site": host,
                        "question_score": q_score_int,
                        "answer_count": answer_count,
                        "redacted_emails": scan.redacted_emails,
                        "redacted_paths": scan.redacted_paths,
                    },
                )
                ep.validate()
                out.episodes.append(ep)

    return out


# =============================================================================
# 3. elifesciences/elife-article-xml (JATS XML without external entities)
# =============================================================================
def _elem_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip()


def _extract_elife_assessment_terms(text: str) -> tuple[str | None, str | None]:
    """Separate eLife's strength-of-evidence rating from importance rating."""
    low = text.lower()
    importance = next((t for t in _ELIFE_IMPORTANCE_TERMS if re.search(rf"\b{t}\b", low)), None)
    evidence = next((t for t in _ELIFE_EVIDENCE_TERMS if re.search(rf"\b{t}\b", low)), None)
    return importance, evidence


def parse_elife_jats_xml(raw_xml: str | bytes, *, filename: str = "") -> dict[str, Any]:
    """Safely parse one eLife JATS XML document with zero external entity resolution."""
    clean_xml = sanitize_jats_xml(raw_xml)
    # Fast pre-check before full C-expat parse: skip articles lacking peer review / assessment sub-articles
    # (still enforce license check if <sub-article is present).
    if "<sub-article" not in clean_xml:
        return {"status": "skip", "reason": "elife_no_peer_review_or_assessment"}
    root = ET.fromstring(clean_xml)

    # License check (mandatory — exclude missing or ambiguous rights)
    license_elems = root.findall(".//permissions//license")
    license_texts: list[str] = []
    license_urls: list[str] = []
    for lic in license_elems:
        license_texts.append(_elem_text(lic))
        for k, v in lic.attrib.items():
            if "href" in k.lower() and v:
                license_urls.append(v.strip())
    combined_lic = " ".join(license_urls + license_texts)
    if not combined_lic.strip():
        return {"status": "quarantine", "reason": "elife_missing_license"}
    if _RESTRICTIVE_LICENSE_RE.search(combined_lic):
        return {"status": "reject", "reason": "elife_restrictive_license"}
    if not _CC_BY_OR_CC0_RE.search(combined_lic):
        return {"status": "quarantine", "reason": "elife_ambiguous_license"}

    # Identifiers & version
    doi = ""
    pub_id = ""
    for aid in root.findall(".//front/article-meta/article-id"):
        ptype = (aid.attrib.get("pub-id-type") or "").lower()
        val = _elem_text(aid)
        if ptype == "doi" and val:
            doi = val
        elif ptype == "publisher-id" and val:
            pub_id = val

    fname_m = _ELIFE_FNAME_RE.search(filename)
    base_id = pub_id or (fname_m.group(1) if fname_m else "")
    if not base_id and doi:
        m_doi = re.search(r"eLife\.(\d+)", doi, re.IGNORECASE)
        if m_doi:
            base_id = m_doi.group(1)
    if not base_id:
        return {"status": "reject", "reason": "elife_missing_article_id"}

    version = int(fname_m.group(2)) if fname_m else 1
    if not fname_m and doi:
        m_ver = re.search(r"eLife\.\d+\.(\d+)$", doi, re.IGNORECASE)
        if m_ver:
            version = int(m_ver.group(1))

    # Publication date
    pub_date = ""
    for pd in root.findall(".//front/article-meta/pub-date"):
        y = _elem_text(pd.find("year"))
        m = _elem_text(pd.find("month")) or "01"
        d = _elem_text(pd.find("day")) or "01"
        if y and y.isdigit():
            pub_date = f"{y}-{m.zfill(2)}-{d.zfill(2)}"
            break

    title = _elem_text(root.find(".//front/article-meta/title-group/article-title"))
    abstract = _elem_text(root.find(".//front/article-meta/abstract"))

    # Related replication / correction links
    related_links: list[str] = []
    for rel in root.findall(".//front/article-meta/related-article"):
        href = next((v for k, v in rel.attrib.items() if "href" in k.lower()), "")
        rtype = rel.attrib.get("related-article-type", "")
        if href or rtype:
            related_links.append(f"{rtype}:{href}".strip(":"))

    # Extract sub-articles: eLife assessments, public peer reviews, decision letters, author replies
    sub_articles: list[dict[str, str]] = []
    importance_term: str | None = None
    evidence_term: str | None = None

    for sub in root.findall(".//sub-article"):
        stype = (sub.attrib.get("article-type") or "").lower().strip()
        sub_title = _elem_text(sub.find(".//front-stub/title-group/article-title"))
        body_elem = sub.find("body")
        body_text = _elem_text(body_elem) if body_elem is not None else ""
        if len(body_text) < 80:
            continue
        sub_articles.append({"type": stype or "sub_article", "title": sub_title, "text": body_text})
        if stype == "editor-report" or "assessment" in sub_title.lower():
            imp, ev = _extract_elife_assessment_terms(body_text)
            if imp and not importance_term:
                importance_term = imp
            if ev and not evidence_term:
                evidence_term = ev

    if not sub_articles:
        return {"status": "skip", "reason": "elife_no_peer_review_or_assessment"}

    return {
        "status": "ok",
        "base_id": base_id,
        "doi": doi or f"10.7554/eLife.{base_id}",
        "version": version,
        "pub_date": pub_date,
        "license_url": license_urls[0] if license_urls else combined_lic[:120],
        "title": title,
        "abstract": abstract,
        "sub_articles": sub_articles,
        "importance": importance_term,
        "strength_of_evidence": evidence_term,
        "related_links": related_links,
        "filename": filename,
    }


def build_elife_episodes_from_parsed(
    parsed_docs: list[dict[str, Any]],
    *,
    source_revision: str = "ec6df58ee67da664ca6383d2ae02b69eb3e2f051",
    source_uri: str = "https://github.com/elifesciences/elife-article-xml",
    fetched_bytes: int = 0,
) -> ExtractionOutcome:
    """Group parsed eLife XML versions by base article ID, deduplicate revisions chronologically."""
    out = ExtractionOutcome(
        source_name="elife_jats_xml",
        family="scientific_evidence",
        fetched_bytes=fetched_bytes,
        rights_summary={
            "source_name": "elife_jats_xml",
            "source_uri": source_uri,
            "source_revision": source_revision,
            "license": "CC-BY-4.0 / CC0 (verified per-document from XML <permissions><license>)",
            "rights_status": "cleared_open_license",
            "attribution_required": True,
            "training_ready": False,
        },
    )

    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in parsed_docs:
        out.candidate_rows += 1
        st = doc.get("status")
        if st != "ok":
            out.exclusions[str(doc.get("reason") or "elife_rejected")] += 1
            continue
        by_base[str(doc["base_id"])].append(doc)

    for base_id in sorted(by_base.keys()):
        versions = sorted(by_base[base_id], key=lambda d: (d["version"], d.get("pub_date") or ""))
        latest = versions[-1]
        first = versions[0]
        doi = latest["doi"]

        # Context: title + abstract of earliest available version
        ctx_parts = [
            f"### Scientific Evidence, Peer Review & Revision Episode (eLife)\n"
            f"Article ID: eLife.{base_id}"
        ]
        if first["title"]:
            ctx_parts.append(f"Title: {first['title']}")
        if first["abstract"]:
            ctx_parts.append(f"[Abstract]\n{first['abstract']}")
        # Later related links are provenance only, not prospective input.

        pre_text = "\n\n".join(ctx_parts)
        pre_decision_char_end = len(pre_text)

        # Chronological version-by-version sub-articles, deduplicating identical sub-article texts across versions
        seen_sub_hashes: set[str] = set()
        body_sections: list[str] = []
        chrono_events: list[dict[str, Any]] = []
        timestamps: list[str] = []
        importance_final: str | None = None
        evidence_final: str | None = None
        has_reply = False
        has_assessment = False
        order_idx = 0

        for ver in versions:
            if ver.get("pub_date"):
                timestamps.append(ver["pub_date"])
            if ver.get("importance"):
                importance_final = ver["importance"]
            if ver.get("strength_of_evidence"):
                evidence_final = ver["strength_of_evidence"]
            for sa in ver["sub_articles"]:
                sh = content_sha256(sa["text"])
                if sh in seen_sub_hashes:
                    continue
                seen_sub_hashes.add(sh)
                order_idx += 1
                stype = sa["type"]
                if stype in {"reply", "author-comment"}:
                    has_reply = True
                if stype == "editor-report" or "assessment" in (sa["title"] or "").lower():
                    has_assessment = True
                header = f"[Version v{ver['version']} — {sa['title'] or stype}]"
                body_sections.append(f"{header}\n{sa['text']}")
                is_editorial = stype in {"editor-report", "decision-letter"} or (
                    stype == "article-commentary" and "decision" in (sa["title"] or "").lower()
                )
                chrono_events.append(
                    {
                        "order": order_idx,
                        "version": ver["version"],
                        "role": stype,
                        "timestamp": ver.get("pub_date") or None,
                        "pre_decision": not is_editorial,
                    }
                )

        if not body_sections:
            out.exclusions["elife_empty_after_revision_dedup"] += 1
            continue

        full_text = pre_text + "\n\n" + "\n\n".join(body_sections)
        if len(full_text) < 400:
            out.exclusions["elife_too_short"] += 1
            continue

        scan = scan_and_redact_text(full_text)
        if not scan.ok:
            out.exclusions[scan.rejection_reason or "etiquette_rejected"] += 1
            continue
        cleaned_text = scan.cleaned_text
        if len(cleaned_text) != len(full_text):
            pre_decision_char_end = len(scan_and_redact_text(pre_text).cleaned_text)

        labels = empty_labels()
        if importance_final:
            labels["importance"] = make_label(
                importance_final,
                scale="elife_importance_vocabulary",
                source="elife_editor_assessment",
            )
        if evidence_final:
            labels["strength_of_evidence"] = make_label(
                evidence_final,
                scale="elife_evidence_strength_vocabulary",
                source="elife_editor_assessment",
            )

        taste_density = compute_research_taste_density(cleaned_text)
        quality_score = (
            taste_density
            + (2.5 if has_assessment else 0.0)
            + (2.0 if has_reply else 0.0)
            + (1.5 if len(versions) > 1 else 0.0)
            + (1.5 if evidence_final else 0.0)
        )

        ep = NormalizedResearchEpisode(
            episode_id=f"elife:{base_id}",
            family="scientific_evidence",
            parent_lane=FAMILY_PARENT_LANES["scientific_evidence"],
            source_name="elife_jats_xml",
            identity={
                "source_uri": f"https://doi.org/{doi}",
                "source_revision": source_revision,
                "original_ids": [f"eLife.{base_id}", doi],
                "canonical_root": f"elife:{base_id}",
                "split_group": f"elife:{base_id}",
                "lineage_edges": list(latest["related_links"]),
                "original_split": "unsplit_upstream",
                "assigned_split": None,
                "content_sha256": content_sha256(cleaned_text),
                "acquired_date": ACQUIRED_DATE,
                "rights_receipt": {
                    **out.rights_summary,
                    "document_license": latest["license_url"],
                    "doi": doi,
                },
            },
            context={
                "venue_or_domain": "eLife",
                "prior_hypotheses": first["abstract"][:400] if first["abstract"] else None,
                "evidence_at_decision": "manuscript_abstract_and_peer_reviews",
                "unresolved_questions": None,
                "budget": None,
                "budget_observed": False,
                "timestamps": sorted(set(timestamps)),
            },
            action={
                "proposed_investigation": first["title"] or None,
                "rationale": "public_peer_review_assessment_and_author_revision",
                "alternatives": [],
                "chronological_events": chrono_events,
                "outcome": None,
                "post_action_observations": {
                    "versions_observed": len(versions),
                    "has_author_reply": has_reply,
                    "has_elife_assessment": has_assessment,
                    "strength_of_evidence": evidence_final,
                    "importance": importance_final,
                    "post_action_masked": True,
                },
            },
            authority={
                "primary_authority": "human_judgment",
                "claims": [
                    {
                        "component": "elife_assessment_and_peer_reviews",
                        "authority": "human_judgment",
                        "note": "Public editorial/reviewer evaluation separating strength of evidence from importance.",
                    },
                    {
                        "component": "author_responses",
                        "authority": "attributed_author_claim",
                        "note": "Attributed author defense and revision description.",
                    },
                ],
                "rights_status": "cleared_open_license",
                "verification_status": "unverified_human_judgment",
            },
            labels=labels,
            objectives={
                "loss_mask_strategy": "ntp_full_only_until_rt02_source_event_join",
                "pre_decision_char_end": pre_decision_char_end,
                "pairwise_eligible": False,
                "revision_eligible": False,
                "prospective_outcome_eligible": False,
            },
            text=cleaned_text,
            quality_score=quality_score,
            metadata={
                "num_versions": len(versions),
                "num_sub_articles": len(body_sections),
                "has_elife_assessment": has_assessment,
                "has_author_reply": has_reply,
                "redacted_emails": scan.redacted_emails,
                "redacted_paths": scan.redacted_paths,
            },
        )
        ep.validate()
        out.episodes.append(ep)

    return out


def extract_elife_from_tarball(
    tar_path: Path,
    *,
    source_revision: str = "ec6df58ee67da664ca6383d2ae02b69eb3e2f051",
    max_xml_files: int | None = None,
    max_roots: int | None = None,
) -> ExtractionOutcome:
    """Stream eLife JATS XML files directly from pinned .tar.gz without exploding onto disk."""
    parsed_docs: list[dict[str, Any]] = []
    seen_xml = 0
    seen_ok_bases: set[str] = set()
    fetched_bytes = tar_path.stat().st_size if tar_path.is_file() else 0

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith(".xml"):
                continue
            if max_xml_files is not None and seen_xml >= max_xml_files:
                break
            seen_xml += 1
            if seen_xml % 5000 == 0:
                print(
                    f"    [eLife stream] scanned {seen_xml:,} XML files, {len(seen_ok_bases):,} reviewed roots...",
                    flush=True,
                )
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw_bytes = fh.read()
            try:
                doc = parse_elife_jats_xml(raw_bytes, filename=member.name)
            except UnsafeXMLError:
                doc = {"status": "reject", "reason": "unsafe_xml_entity_or_dtd"}
            except ET.ParseError:
                doc = {"status": "reject", "reason": "malformed_xml"}
            parsed_docs.append(doc)
            if doc.get("status") == "ok":
                seen_ok_bases.add(str(doc["base_id"]))
                if max_roots is not None and len(seen_ok_bases) >= max_roots:
                    break

    return build_elife_episodes_from_parsed(
        parsed_docs,
        source_revision=source_revision,
        fetched_bytes=fetched_bytes,
    )


# =============================================================================
# 4. NoviScl/AI-Researcher (Prospective Ideation -> Realized Execution Gap)
# =============================================================================
def extract_ai_researcher_records(
    ideation_data: dict[str, list[Any]],
    execution_data: dict[str, list[Any]],
    id_to_title: dict[str, str],
    *,
    source_revision: str = "e5dd05a90bcadb436c07283c2f429367c6e525d3",
    source_uri: str = "https://github.com/NoviScl/AI-Researcher",
    fetched_bytes: int = 0,
) -> ExtractionOutcome:
    """Extract paired ideation + execution research reviews with whole-topic split custody."""
    out = ExtractionOutcome(
        source_name="stanford_ai_researcher",
        family="expert_idea_judgment",
        fetched_bytes=fetched_bytes,
        rights_summary={
            "source_name": "stanford_ai_researcher",
            "source_uri": source_uri,
            "source_revision": source_revision,
            "license": "MIT (repository LICENSE); per-row reviewer consent verified (consent=='yes')",
            "rights_status": "cleared_open_license",
            "attribution_required": True,
            "training_ready": False,
        },
    )

    def _rows_from_col_dict(d: dict[str, list[Any]]) -> list[dict[str, Any]]:
        if not d or "idea_id" not in d:
            return []
        n = len(d["idea_id"])
        keys = list(d.keys())
        return [{k: (d[k][i] if i < len(d[k]) else None) for k in keys} for i in range(n)]

    norm_titles = {normalize_ai_idea_id(k): _safe_str(v) for k, v in id_to_title.items()}

    ide_by_idea: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exe_by_idea: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for stage_name, rows, target_map in (
        ("ideation", _rows_from_col_dict(ideation_data), ide_by_idea),
        ("execution", _rows_from_col_dict(execution_data), exe_by_idea),
    ):
        for r in rows:
            out.candidate_rows += 1
            idea_id = normalize_ai_idea_id(r.get("idea_id"))
            if not idea_id:
                out.exclusions[f"malformed_missing_idea_id_{stage_name}"] += 1
                continue
            consent = _safe_str(r.get("consent")).lower()
            if consent != "yes":
                out.exclusions[f"consent_denied_{stage_name}"] += 1
                continue
            no_ai = _safe_str(r.get("no_ai")).lower()
            if no_ai != "yes":
                out.exclusions[f"ai_assisted_review_excluded_{stage_name}"] += 1
                continue
            target_map[idea_id].append(r)

    all_idea_ids = sorted(set(ide_by_idea.keys()) | set(exe_by_idea.keys()))
    for idea_id in all_idea_ids:
        ide_revs = ide_by_idea.get(idea_id, [])
        exe_revs = exe_by_idea.get(idea_id, [])
        if not ide_revs and not exe_revs:
            continue
        first_row = ide_revs[0] if ide_revs else exe_revs[0]
        topic = _safe_str(first_row.get("topic")) or "UnknownTopic"
        condition = _safe_str(first_row.get("condition")) or "UnknownCondition"
        title = norm_titles.get(idea_id, "")

        # Compute prospective ideation means & realized execution means separately!
        def _mean_field(revs: list[dict[str, Any]], key: str) -> float | None:
            vals = [parse_leading_float(r.get(key)) for r in revs]
            vals = [v for v in vals if v is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        def _spread_field(revs: list[dict[str, Any]], key: str) -> float | None:
            vals = [parse_leading_float(r.get(key)) for r in revs]
            vals = [v for v in vals if v is not None]
            return round(max(vals) - min(vals), 3) if len(vals) >= 2 else None

        ide_nov = _mean_field(ide_revs, "novelty_score")
        ide_fea = _mean_field(ide_revs, "feasibility_score")
        ide_eff = _mean_field(ide_revs, "effectiveness_score")
        ide_exc = _mean_field(ide_revs, "excitement_score")
        ide_ovr = _mean_field(ide_revs, "overall_score")
        ide_dis = _spread_field(ide_revs, "overall_score")

        exe_nov = _mean_field(exe_revs, "novelty_score")
        exe_snd = _mean_field(exe_revs, "soundness_score")
        exe_eff = _mean_field(exe_revs, "effectiveness_score")
        exe_fai = _mean_field(exe_revs, "faithfulness_score")
        exe_ovr = _mean_field(exe_revs, "overall_score")

        delta_overall = (
            round(exe_ovr - ide_ovr, 3) if (exe_ovr is not None and ide_ovr is not None) else None
        )
        delta_effectiveness = (
            round(exe_eff - ide_eff, 3) if (exe_eff is not None and ide_eff is not None) else None
        )

        # Build chronological prose: Prospective Ideation Reviews FIRST, then Realized Post-Execution Reviews!
        sections: list[str] = [
            f"### Prospective Research Idea Judgment & Realized Execution Episode (Stanford AI-Researcher)\n"
            f"Idea ID: {idea_id} | Topic: {topic}"
            + (f"\nProposal Title: {title}" if title else "")
        ]
        chrono_events: list[dict[str, Any]] = []
        timestamps: list[str] = []
        order_idx = 0

        for idx, r in enumerate(ide_revs):
            order_idx += 1
            ts = _safe_str(r.get("timestamp"))
            if ts:
                timestamps.append(ts)
            lines = [
                f"[Prospective Ideation Review #{idx + 1}] "
                f"Novelty={r.get('novelty_score')}/10, Feasibility={r.get('feasibility_score')}/10, "
                f"Effectiveness={r.get('effectiveness_score')}/10, Excitement={r.get('excitement_score')}/10, "
                f"Overall={r.get('overall_score')}/10 (Confidence={r.get('confidence_score')}/5)"
            ]
            for label_name, key in (
                ("Novelty Rationale", "novelty_rationale"),
                ("Feasibility Rationale", "feasibility_rationale"),
                ("Effectiveness Rationale", "effectiveness_rationale"),
                ("Excitement Rationale", "excitement_rationale"),
                ("Overall Rationale", "overall_rationale"),
            ):
                val = _safe_str(r.get(key))
                if val:
                    lines.append(f"- {label_name}: {val}")
            sections.append("\n".join(lines))
            chrono_events.append(
                {"order": order_idx, "role": "prospective_ideation_review", "timestamp": ts or None, "pre_decision": True}
            )

        pre_text = "\n\n".join(sections)
        pre_decision_char_end = len(pre_text)

        post_sections: list[str] = []
        if exe_revs:
            gap_summary = (
                f"[Ideation-to-Execution Longitudinal Outcome Summary]\n"
                f"Executed: yes ({len(exe_revs)} post-execution expert reviews)\n"
                f"Prospective Overall Mean: {ide_ovr} -> Realized Overall Mean: {exe_ovr} "
                f"(Delta: {delta_overall:+g})" if delta_overall is not None else
                f"[Ideation-to-Execution Longitudinal Outcome Summary]\nExecuted: yes ({len(exe_revs)} post-execution reviews)"
            )
            post_sections.append(gap_summary)
            for idx, r in enumerate(exe_revs):
                order_idx += 1
                ts = _safe_str(r.get("timestamp"))
                if ts:
                    timestamps.append(ts)
                lines = [
                    f"[Realized Post-Execution Review #{idx + 1}] "
                    f"Soundness={r.get('soundness_score')}/10, Effectiveness={r.get('effectiveness_score')}/10, "
                    f"Novelty={r.get('novelty_score')}/10, Faithfulness={r.get('faithfulness_score')}/10, "
                    f"CodebaseQuality={r.get('codebase_quality')}/10, Overall={r.get('overall_score')}/10 "
                    f"(Confidence={r.get('confidence_score')}/5)"
                ]
                for label_name, key in (
                    ("Soundness Rationale", "soundness_rationale"),
                    ("Effectiveness Rationale", "effectiveness_rationale"),
                    ("Novelty Rationale", "novelty_rationale"),
                    ("Faithfulness Rationale", "faithfulness_rationale"),
                    ("Overall Rationale", "overall_rationale"),
                ):
                    val = _safe_str(r.get(key))
                    if val:
                        lines.append(f"- {label_name}: {val}")
                post_sections.append("\n".join(lines))
                chrono_events.append(
                    {"order": order_idx, "role": "realized_execution_review", "timestamp": ts or None, "pre_decision": False}
                )

        full_text = pre_text + ("\n\n" + "\n\n".join(post_sections) if post_sections else "")
        scan = scan_and_redact_text(full_text)
        if not scan.ok:
            out.exclusions[scan.rejection_reason or "etiquette_rejected"] += 1
            continue
        cleaned_text = scan.cleaned_text
        if len(cleaned_text) != len(full_text):
            pre_decision_char_end = len(scan_and_redact_text(pre_text).cleaned_text)

        labels = empty_labels()
        if ide_nov is not None:
            labels["novelty"] = make_label(ide_nov, scale="1_to_10_prospective", source="stanford_ideation_human_review")
        if ide_exc is not None:
            labels["interest"] = make_label(ide_exc, scale="1_to_10_prospective_excitement", source="stanford_ideation_human_review")
        if ide_fea is not None:
            labels["feasibility"] = make_label(ide_fea, scale="1_to_10_prospective", source="stanford_ideation_human_review")
        if ide_dis is not None:
            labels["reviewer_disagreement"] = make_label(ide_dis, scale="overall_score_range_1_to_10", source="stanford_ideation_human_review")
        if exe_snd is not None:
            labels["soundness"] = make_label(exe_snd, scale="1_to_10_realized", source="stanford_execution_human_review")
        if exe_eff is not None:
            labels["effectiveness"] = make_label(exe_eff, scale="1_to_10_realized", source="stanford_execution_human_review")
        if exe_ovr is not None:
            labels["outcome"] = make_label(exe_ovr, scale="1_to_10_realized_overall", source="stanford_execution_human_review")
        if delta_overall is not None:
            labels["ideation_execution_delta"] = make_label(
                {"overall_delta": delta_overall, "effectiveness_delta": delta_effectiveness},
                scale="realized_minus_prospective",
                source="stanford_paired_ideation_execution",
            )

        # Whole-topic split custody per spec ("Reserve entire topics and idea families for evaluation")
        split_group = f"ai_researcher:topic:{topic.lower()}"
        quality_score = (
            compute_research_taste_density(cleaned_text)
            + (4.0 if exe_revs else 1.0)
            + (1.5 if title else 0.0)
        )

        ep = NormalizedResearchEpisode(
            episode_id=f"air:{idea_id}",
            family="expert_idea_judgment",
            parent_lane=FAMILY_PARENT_LANES["expert_idea_judgment"],
            source_name="stanford_ai_researcher",
            identity={
                "source_uri": source_uri,
                "source_revision": source_revision,
                "original_ids": [idea_id],
                "canonical_root": f"air:idea:{idea_id}",
                "split_group": split_group,
                "lineage_edges": [split_group],
                "original_split": "unsplit_upstream",
                "assigned_split": None,
                "content_sha256": content_sha256(cleaned_text),
                "acquired_date": ACQUIRED_DATE,
                "rights_receipt": dict(out.rights_summary),
            },
            context={
                "venue_or_domain": f"NLP/{topic}",
                "prior_hypotheses": title or None,
                "evidence_at_decision": "prospective_project_proposal_and_expert_rubric",
                "unresolved_questions": None,
                "budget": None,
                "budget_observed": False,
                "timestamps": timestamps,
            },
            action={
                "proposed_investigation": title or idea_id,
                "rationale": "prospective_ideation_vs_realized_execution_judgment",
                "alternatives": [f"condition:{condition}"],
                "chronological_events": chrono_events,
                "outcome": exe_ovr,
                "post_action_observations": {
                    "executed": bool(exe_revs),
                    "prospective_overall_mean": ide_ovr,
                    "realized_overall_mean": exe_ovr,
                    "overall_delta": delta_overall,
                    "effectiveness_delta": delta_effectiveness,
                    "post_action_masked": True,
                },
            },
            authority={
                "primary_authority": "human_judgment",
                "claims": [
                    {
                        "component": "prospective_ideation_reviews",
                        "authority": "human_judgment",
                        "note": "Prospective expert ratings; novelty is not realized value.",
                    },
                    {
                        "component": "realized_execution_reviews",
                        "authority": "human_judgment",
                        "note": "Post-execution human review of executed paper/codebase; separate from independent automated benchmark verification.",
                    },
                ],
                "rights_status": "cleared_open_license",
                "verification_status": "unverified_human_judgment",
            },
            labels=labels,
            objectives={
                "loss_mask_strategy": "ntp_full_only_until_rt02_source_event_join",
                "pre_decision_char_end": pre_decision_char_end,
                "pairwise_eligible": False,
                "revision_eligible": False,
                "prospective_outcome_eligible": False,
            },
            text=cleaned_text,
            quality_score=quality_score,
            metadata={
                "topic": topic,
                "condition": condition,
                "executed": bool(exe_revs),
                "num_ideation_reviews": len(ide_revs),
                "num_execution_reviews": len(exe_revs),
                "redacted_emails": scan.redacted_emails,
                "redacted_paths": scan.redacted_paths,
            },
        )
        ep.validate()
        out.episodes.append(ep)

    return out


def extract_ai_researcher_from_dir(repo_dir: Path) -> ExtractionOutcome:
    ide_path = repo_dir / "reviews_ideation" / "data_points_all_anonymized.json"
    exe_path = repo_dir / "reviews_execution" / "data_points_all_execution.json"
    map_path = repo_dir / "reviews_ideation" / "id_title_mapping.csv"
    fetched = sum(p.stat().st_size for p in (ide_path, exe_path, map_path) if p.is_file())
    ide = json.loads(ide_path.read_text(encoding="utf-8"))
    exe = json.loads(exe_path.read_text(encoding="utf-8"))
    id_to_title: dict[str, str] = {}
    if map_path.is_file():
        with map_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                id_to_title[row["ID"]] = row["Title / Filename"]
    return extract_ai_researcher_records(ide, exe, id_to_title, fetched_bytes=fetched)
