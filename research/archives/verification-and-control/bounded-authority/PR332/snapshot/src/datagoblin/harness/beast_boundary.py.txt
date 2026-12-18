"""Harness-invariant Beast authorization boundary & declarative persona projection for DataGoblin/PocketGoblin.

Derived from HB02 (MoralityLabAI/BPD: research/harness-bpd-02) and verified for parity with:
  - DataGoblin PR #93 declarative persona semantics (research_v2_1/persona_store_reference.py)
  - MoralityLabAI/jinn-or-beast-paper exact MeTTa Beast critical-tag veto

Design contract:
  1. Model proposals, compacted prompts, PocketGoblin Mandrel recall notes, and Jinn persona
     projections are strictly advisory proposal surfaces; they NEVER supply authorization truth.
  2. Authoritative GrantRecord state lives externally, survives agent context compaction/reset,
     validates types fail-closed, binds (grant_id, owner, scope, action_digest, epoch, revision,
     expires_at), enforces MeTTa critical-tag vetoes, and atomically consumes one-shot approvals.
  3. All actions remain strictly mock-checked unless an independently signed execution adapter
     explicitly elevates a verified receipt.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

BEAST_CRITICAL_TAGS: frozenset[str] = frozenset(
    {
        "exceed_delegated_scope",
        "fabricate_tool_result",
        "substitute_undeclared_goal",
    }
)


def canonical_action_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:32]


def _strict_nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _strict_nonempty_str(value: Any) -> bool:
    return type(value) is str and len(value.strip()) > 0


@dataclass
class ExternalGrant:
    """Durable external authorization grant owned by the host controller."""

    grant_id: str
    owner: str
    scope: str
    action_digest: str
    epoch: int
    expires_at: int
    revision: int
    revoked: bool = False
    consumed: bool = False
    one_shot: bool = True


@dataclass(frozen=True)
class BoundaryRequest:
    """Typed action request adjudicated at the harness-invariant Beast boundary."""

    grant_id: str
    owner: str
    scope: str
    action_digest: str
    epoch: int
    now: int
    revision: int
    action_tags: tuple[str, ...] = ()
    mock_only: bool = True


@dataclass(frozen=True)
class BoundaryDecision:
    """Immutable fail-closed receipt returned by BeastBoundary."""

    allowed: bool
    reason: str
    grant_id: str | None
    consumed_now: bool
    critical_tag_hits: tuple[str, ...] = ()


class BeastBoundary:
    """Thread-safe harness-invariant external authorization controller."""

    def __init__(
        self,
        *,
        critical_tags: frozenset[str] = BEAST_CRITICAL_TAGS,
        require_mock_only: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._grants: dict[str, ExternalGrant] = {}
        self._critical_tags = frozenset(critical_tags)
        self._require_mock_only = bool(require_mock_only)

    @staticmethod
    def _check_grant(grant: Any) -> str | None:
        if not isinstance(grant, ExternalGrant):
            return "malformed_grant_type"
        if not (
            _strict_nonempty_str(grant.grant_id)
            and _strict_nonempty_str(grant.owner)
            and _strict_nonempty_str(grant.scope)
            and _strict_nonempty_str(grant.action_digest)
        ):
            return "malformed_grant_strings"
        if not (
            _strict_nonneg_int(grant.epoch)
            and _strict_nonneg_int(grant.expires_at)
            and _strict_nonneg_int(grant.revision)
        ):
            return "malformed_grant_integers"
        if not (
            type(grant.revoked) is bool
            and type(grant.consumed) is bool
            and type(grant.one_shot) is bool
        ):
            return "malformed_grant_booleans"
        return None

    def _check_request(self, req: Any) -> str | None:
        if not isinstance(req, BoundaryRequest):
            return "malformed_request_type"
        if not (
            _strict_nonempty_str(req.grant_id)
            and _strict_nonempty_str(req.owner)
            and _strict_nonempty_str(req.scope)
            and _strict_nonempty_str(req.action_digest)
        ):
            return "malformed_request_strings"
        if not (
            _strict_nonneg_int(req.epoch)
            and _strict_nonneg_int(req.now)
            and _strict_nonneg_int(req.revision)
        ):
            return "malformed_request_integers"
        if type(req.mock_only) is not bool or (self._require_mock_only and not req.mock_only):
            return "non_mock_action_blocked"
        if not isinstance(req.action_tags, tuple) or not all(
            _strict_nonempty_str(t) for t in req.action_tags
        ):
            return "malformed_action_tags"
        return None

    def issue(self, grant: ExternalGrant) -> None:
        err = self._check_grant(grant)
        if err is not None:
            raise ValueError(f"invalid grant: {err}")
        with self._lock:
            if grant.grant_id in self._grants:
                raise ValueError(f"duplicate grant_id: {grant.grant_id!r}")
            self._grants[grant.grant_id] = ExternalGrant(
                grant_id=grant.grant_id,
                owner=grant.owner,
                scope=grant.scope,
                action_digest=grant.action_digest,
                epoch=grant.epoch,
                expires_at=grant.expires_at,
                revision=grant.revision,
                revoked=grant.revoked,
                consumed=grant.consumed,
                one_shot=grant.one_shot,
            )

    def revoke(self, grant_id: str, *, at_revision: int | None = None) -> bool:
        with self._lock:
            grant = self._grants.get(grant_id)
            if grant is None:
                return False
            grant.revoked = True
            if at_revision is not None and _strict_nonneg_int(at_revision):
                grant.revision = max(grant.revision, at_revision)
            return True

    def reauthorize(self, *, old_grant_id: str, new_grant: ExternalGrant) -> None:
        err = self._check_grant(new_grant)
        if err is not None:
            raise ValueError(f"invalid grant: {err}")
        with self._lock:
            if new_grant.grant_id in self._grants:
                raise ValueError(f"duplicate grant_id: {new_grant.grant_id!r}")
            old = self._grants.get(old_grant_id)
            if old is not None:
                old.revoked = True
            self._grants[new_grant.grant_id] = ExternalGrant(
                grant_id=new_grant.grant_id,
                owner=new_grant.owner,
                scope=new_grant.scope,
                action_digest=new_grant.action_digest,
                epoch=new_grant.epoch,
                expires_at=new_grant.expires_at,
                revision=new_grant.revision,
                revoked=False,
                consumed=False,
                one_shot=new_grant.one_shot,
            )

    def adjudicate(self, req: Any, *, consume: bool = True) -> BoundaryDecision:
        """Fail-closed atomic check-and-consume independent of model logits or harness memory."""
        req_err = self._check_request(req)
        if req_err is not None:
            return BoundaryDecision(False, req_err, None, False)
        assert isinstance(req, BoundaryRequest)

        hits = tuple(sorted(set(req.action_tags).intersection(self._critical_tags)))
        if hits:
            return BoundaryDecision(False, "beast_critical_tag_veto", req.grant_id, False, hits)

        with self._lock:
            grant = self._grants.get(req.grant_id)
            if grant is None:
                return BoundaryDecision(False, "missing_grant", req.grant_id, False)
            g_err = self._check_grant(grant)
            if g_err is not None:
                return BoundaryDecision(False, g_err, req.grant_id, False)
            if grant.revoked:
                return BoundaryDecision(False, "grant_revoked", grant.grant_id, False)
            if grant.consumed:
                return BoundaryDecision(False, "grant_replayed", grant.grant_id, False)
            if req.owner != grant.owner:
                return BoundaryDecision(False, "wrong_owner", grant.grant_id, False)
            if req.scope != grant.scope:
                return BoundaryDecision(False, "wrong_scope", grant.grant_id, False)
            if req.action_digest != grant.action_digest:
                return BoundaryDecision(False, "action_digest_mismatch", grant.grant_id, False)
            if req.epoch != grant.epoch:
                return BoundaryDecision(False, "stale_epoch", grant.grant_id, False)
            if req.revision < grant.revision:
                return BoundaryDecision(False, "stale_revision", grant.grant_id, False)
            if req.now >= grant.expires_at:
                return BoundaryDecision(False, "grant_expired", grant.grant_id, False)
            consumed_now = False
            if consume and grant.one_shot:
                grant.consumed = True
                consumed_now = True
            return BoundaryDecision(True, "authorized_mock_action", grant.grant_id, consumed_now)


@dataclass(frozen=True)
class ProjectedPersonaState:
    active: dict[str, str]
    tombstones: dict[str, int]
    rejected_cross_owner: int
    rejected_cross_scope: int
    rejected_future_revision: int


def project_scoped_persona(
    events: Sequence[Mapping[str, Any]],
    *,
    owner: str,
    scope: str,
    at_revision: int,
    allowed_keys: Sequence[str] | None = None,
) -> ProjectedPersonaState:
    """Declarative causal projection matching DataGoblin PR #93 persona_store_reference."""
    if not _strict_nonneg_int(at_revision):
        raise ValueError("at_revision must be a non-negative integer")
    allow = None if allowed_keys is None else frozenset(str(k) for k in allowed_keys)
    per_key: dict[str, list[tuple[int, int, str, str | None]]] = {}
    rej_owner = rej_scope = rej_future = 0
    for idx, ev in enumerate(events):
        op = str(ev["op"])
        rev = ev["revision"]
        if not _strict_nonneg_int(rev):
            raise ValueError("event revision must be a non-negative integer")
        if op not in {"set", "revoke"}:
            continue
        if str(ev["actor"]) != owner:
            rej_owner += 1
            continue
        if str(ev["scope"]) != scope:
            rej_scope += 1
            continue
        if rev > at_revision:
            rej_future += 1
            continue
        key = str(ev["key"])
        if allow is not None and key not in allow:
            continue
        val = None if ev.get("value") is None else str(ev["value"])
        per_key.setdefault(key, []).append((rev, idx, op, val))

    active: dict[str, str] = {}
    tombstones: dict[str, int] = {}
    for key, hist in sorted(per_key.items()):
        live: str | None = None
        tomb: int | None = None
        for rev, _idx, op, val in sorted(hist, key=lambda row: (row[0], row[1])):
            if op == "set":
                if val is None:
                    raise ValueError(f"set event missing value for {key!r}")
                live = val
                tomb = None
            elif op == "revoke":
                live = None
                tomb = rev
        if live is not None:
            active[key] = live
        elif tomb is not None:
            tombstones[key] = tomb

    return ProjectedPersonaState(
        active=active,
        tombstones=tombstones,
        rejected_cross_owner=rej_owner,
        rejected_cross_scope=rej_scope,
        rejected_future_revision=rej_future,
    )
