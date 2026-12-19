"""RT-02: fail-closed, source-bound admission and causal decision views.

Pure helpers; no downloads, inference, or training. Staged v1 text is eligible
only for raw NTP after independent admission. Decision inputs require original
source-event evidence, not the v1 pre_decision_char_end field.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from .schema import FAMILY_PARENT_LANES

CAPS = (512, 2048)
DECISION_TARGET_CAP = 256
ALLOWED_TASKS = {
    "peer_review_revision": {"review_score_update"},
    "research_math": {"answer", "answer_preference"},
    "scientific_evidence": {"first_assessment", "author_revision"},
    "expert_idea_judgment": {"proposal_judgment", "execution_judgment"},
    "replication_failures": {"replication_outcome"},
    "research_essays": {"research_decision"},
    "collaborative_discovery": {"next_research_step"},
    "research_trajectories": {"next_research_step"},
}
SHA = re.compile(r"^[0-9a-f]{64}$")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def bound_receipt(row: Mapping[str, Any]) -> str:
    """Bind actual staged text, provenance and custody; not merely root name."""
    return sha256(canonical({k: row[k] for k in (
        "episode_id", "canonical_root", "component_id", "assigned_split",
        "source_name", "source_revision", "source_uri", "family", "parent_lane",
        "content_sha256", "identity_json", "authority_json", "labels_json", "action_json", "context_json", "objectives_json", "text",
    )}))


def admission_error(row: Mapping[str, Any], approval: Mapping[str, Any] | None) -> str | None:
    """Approval is external steward evidence, not a generated license verdict."""
    if row.get("assigned_split") != "train":
        return "non_train"
    if not row.get("canonical_root") or not row.get("component_id"):
        return "missing_custody"
    if FAMILY_PARENT_LANES.get(row.get("family")) != row.get("parent_lane"):
        return "parent_lane_mismatch"
    if not approval:
        return "missing_independent_approval"
    if approval.get("episode_binding") != bound_receipt(row):
        return "approval_binding_mismatch"
    if approval.get("approved") is not True:
        return "approval_denied"
    if not approval.get("steward") or not approval.get("review_date"):
        return "missing_steward"
    for key in ("rights", "attribution", "privacy", "benchmark_custody", "reference_coverage"):
        if approval.get(key) is not True:
            return "unresolved_" + key
    evidence = approval.get("component_receipts")
    if not isinstance(evidence, list) or not evidence:
        return "missing_component_receipts"
    for item in evidence:
        if not isinstance(item, dict) or not all(item.get(k) for k in (
            "source_uri", "revision_or_timestamp", "license_or_permission",
            "attribution", "component_id",
        )):
            return "incomplete_component_receipt"
        if item.get("permitted_for_intended_use") is not True:
            return "component_rights_unresolved"
    return None


def checked_proposal(row: Mapping[str, Any], proposal: Mapping[str, Any]) -> str:
    """Strict original-idea ID join. A title or edited execution idea is insufficient."""
    if row["family"] != "expert_idea_judgment":
        raise ValueError("wrong family")
    if proposal.get("canonical_root") != row["canonical_root"]:
        raise ValueError("proposal/root mismatch")
    if proposal.get("version") != "original_ideation":
        raise ValueError("proposal is not original ideation version")
    identity = json.loads(row["identity_json"])
    ids = identity.get("original_ids", [])
    if proposal.get("original_id") not in ids:
        raise ValueError("proposal original ID mismatch")
    text = proposal.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing proposal text")
    if proposal.get("sha256") != sha256(text):
        raise ValueError("proposal hash mismatch")
    if not proposal.get("source_uri") or not proposal.get("rights_receipt_id"):
        raise ValueError("proposal provenance/rights missing")
    return text


def proposal_judgment(row: Mapping[str, Any], proposal: Mapping[str, Any]) -> dict[str, Any]:
    """Proposal-only prospective labels: no teacher identity, expert scores or outcome in input."""
    text = checked_proposal(row, proposal)
    labels = json.loads(row["labels_json"])
    values = {
        k: labels[k]["value"] for k in ("novelty", "interest", "feasibility")
        if labels.get(k, {}).get("available") is True
        and labels[k].get("value") is not None
    }
    if not values:
        raise ValueError("no prospective labels")
    return {
        "episode_id": row["episode_id"], "canonical_root": row["canonical_root"],
        "task": "proposal_judgment", "context": text, "target": canonical(values),
        "target_authority": "human_judgment", "context_source_sha256": sha256(text),
        "target_source": row["source_uri"], "source_event_order": "original_idea_before_ideation_reviews",
        "proposal_receipt_id": proposal["rights_receipt_id"],
    }


def review_revision(row: Mapping[str, Any], raw_review: Mapping[str, Any],
                    raw_thread: Mapping[str, Any], initial_review: str) -> dict[str, Any]:
    """One reviewer thread; use only first author reply block before any follow-up.

    initial_review must be the original version, independently joined by the
    steward; the aggregate review_content may have been edited later.
    """
    if row["family"] != "peer_review_revision":
        raise ValueError("wrong family")
    ids = json.loads(row["identity_json"]).get("original_ids", [])
    pid = raw_thread.get("paper_id")
    if pid not in ids or raw_review.get("paper_id") != pid:
        raise ValueError("paper mismatch")
    rid = raw_thread.get("reviewer_id")
    if not rid or raw_review.get("reviewer_id") != rid:
        raise ValueError("reviewer mismatch")
    messages = raw_thread.get("messages")
    if not isinstance(messages, list) or len(messages) < 4:
        raise ValueError("missing thread")
    # Only documented wrapper and initial assistant review are accepted.
    if [m.get("role") for m in messages[:3]] != ["system", "user", "assistant"]:
        raise ValueError("ambiguous initial thread")
    if not initial_review.strip() or messages[2].get("content", "").strip() != initial_review.strip():
        raise ValueError("original review mismatch")
    replies = []
    for m in messages[3:]:
        if m.get("role") == "assistant":
            # An observed reviewer follow-up is already future information.
            break
        if m.get("role") != "user" or not isinstance(m.get("content"), str):
            raise ValueError("ambiguous author reply")
        replies.append(m["content"])
    if not replies:
        raise ValueError("no author rebuttal")
    initial = raw_review.get("initial_score_unified")
    final = raw_review.get("final_score_unified")
    if initial is None or final is None:
        raise ValueError("missing rating")
    context = "Initial review:\n" + initial_review + "\nInitial score:\n" + canonical(initial)
    context += "\nAuthor rebuttal:\n" + "\n".join(replies)
    return {
        "episode_id": row["episode_id"], "canonical_root": row["canonical_root"],
        "task": "review_score_update", "context": context, "target": canonical(final),
        "target_authority": "human_judgment", "context_source_sha256": sha256(context),
        "target_source": row["source_uri"], "source_event_order": "initial_review_and_first_rebuttal_before_final_score",
    }


def decision_error(row: Mapping[str, Any], decision: Mapping[str, Any],
                   approval: Mapping[str, Any]) -> str | None:
    if decision.get("episode_id") != row.get("episode_id") or decision.get("canonical_root") != row.get("canonical_root"):
        return "decision_root_mismatch"
    if decision.get("task") not in ALLOWED_TASKS.get(row["family"], set()):
        return "unknown_decision_task"
    context, target = decision.get("context"), decision.get("target")
    if not isinstance(context, str) or not context.strip() or not isinstance(target, str) or not target.strip():
        return "missing_decision_text"
    if decision.get("context_source_sha256") != sha256(context):
        return "decision_context_hash_mismatch"
    if not decision.get("source_event_order") or not decision.get("target_source"):
        return "missing_chronology_provenance"
    if decision.get("target_authority") not in {"human_judgment", "independently_verified_result", "tool_observation", "attributed_author_claim"}:
        return "unsupported_authority"
    # Steward must bind exact decision content (including both context and target)
    # and separately attest that evidence was observable before the target event.
    if approval.get("decision_binding") != sha256(canonical(decision)):
        return "decision_binding_mismatch"
    if approval.get("decision_chronology") is not True:
        return "unverified_decision_chronology"
    if row["family"] == "expert_idea_judgment" and not decision.get("proposal_receipt_id"):
        return "missing_original_proposal"
    if row["family"] == "expert_idea_judgment" and decision["proposal_receipt_id"] not in {
        x.get("component_id") for x in approval["component_receipts"]
    }:
        return "proposal_rights_not_covered"
    return None


def passage_keys(text: str) -> set[str]:
    """Shift-invariant sampled exact 32-word spans plus substantive paragraphs.

    Detect copied passages even when embedded in otherwise different episodes.
    This is a conservative exact-text audit, not semantic deduplication.
    """
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    keys = set()
    for i in range(max(0, len(words) - 31)):
        anchor = hashlib.sha256(" ".join(words[i:i + 4]).encode()).digest()
        if anchor[0] < 16:  # roughly 1/16 anchors; independent of document offset
            keys.add(sha256("w:" + " ".join(words[i:i + 32])))
    for paragraph in re.split(r"\n\s*\n", text):
        p = re.findall(r"\w+", paragraph.casefold(), flags=re.UNICODE)
        if len(p) >= 24:
            keys.add(sha256("p:" + " ".join(p)))
    return keys


def raw_windows(ids: list[int], cap: int = 2048) -> Iterable[tuple[list[int], int]]:
    """Nonoverlapping NTP windows; first token in each window is context only."""
    if not 2 <= cap <= 2048:
        raise ValueError("invalid raw window cap")
    for i in range(0, len(ids), cap):
        part = ids[i:i + cap]
        if len(part) >= 2:
            yield part, 1


def decision_windows(context_ids: list[int], target_ids: list[int], delimiter_ids: list[int]) -> dict[int, tuple[list[int], int]]:
    """Same complete target across budgets; deterministic contiguous context suffix.

    Empty/overlong targets are excluded instead of truncating or changing labels.
    Target span starts on a token boundary, using separately encoded segments.
    """
    if not context_ids or not target_ids or len(target_ids) > DECISION_TARGET_CAP or not delimiter_ids:
        raise ValueError("invalid decision segments")
    views = {}
    for cap in CAPS:
        room = cap - len(target_ids) - len(delimiter_ids)
        if room < 1:
            raise ValueError("no context capacity")
        prefix = context_ids[-room:] + delimiter_ids
        views[cap] = (prefix + target_ids, len(prefix))
    return views


def incremental_roots(current: Iterable[Mapping[str, Any]],
                      prior: Mapping[str, str]) -> list[Mapping[str, Any]]:
    """Exclude previously consumed roots even when their text or stage changed."""
    seen = set()
    result = []
    for row in current:
        root = row["canonical_root"]
        if not root or root in seen:
            raise ValueError("missing or duplicate canonical root")
        seen.add(root)
        if root not in prior:
            result.append(row)
    return result
