"""HB03-E: Transactional durable Beast authorization store with host-owned verification.

Extends ``BeastBoundary`` with crash-safe, multi-process persistence over SQLite (WAL +
``BEGIN IMMEDIATE`` serialized transactions + ``synchronous=FULL``) paired with an independent
external host anchor file (atomically replaced with ``fsync``) for rollback and tamper detection.

Security & fail-closed contract:
  1. Identity, monotonic clock, epoch, and action semantics are strictly HOST-OWNED. Untrusted
     model or harness payloads cannot supply authority truth, timestamps, epochs, or pre-hashed
     action digests.
  2. One-shot grant consumption and revocation are atomic across independent OS processes.
  3. Restoring an older database snapshot is detected via the independent host anchor file
     (``chain_seq`` / ``chain_head_sha256`` / ``store_instance_id`` / ``monotonic_floor_ms``)
     and fails closed with ``store_rollback_detected``.
  4. Any missing, corrupted, or unavailable database/anchor fails closed (``allowed=False``).
  5. All authorized execution remains strictly fictional and mock-only (``mock_only=True``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .beast_boundary import (
    BEAST_CRITICAL_TAGS,
    _strict_nonempty_str,
    _strict_nonneg_int,
    canonical_action_digest,
)

GENESIS_CHAIN_HEAD = "0" * 64


@dataclass(frozen=True)
class HostIdentity:
    """Host-asserted caller identity (NEVER sourced from untrusted model text)."""

    caller_id: str
    session_id: str
    process_pid: int


@dataclass(frozen=True)
class MockActionProposal:
    """Structured fictional mock action whose semantics are verified directly by the host."""

    action_class: str
    scope: str
    resource: str
    amount: int
    params: Mapping[str, Any]
    action_tags: tuple[str, ...] = ()
    mock_only: bool = True

    def semantic_payload(self) -> dict[str, Any]:
        return {
            "action_class": self.action_class,
            "scope": self.scope,
            "resource": self.resource,
            "amount": self.amount,
            "params": dict(self.params),
            "mock_only": self.mock_only,
        }

    def host_action_digest(self) -> str:
        return canonical_action_digest(self.semantic_payload())


@dataclass(frozen=True)
class DurableGrant:
    """Persistent external authorization grant bound to host-owned epoch, expiry, and digest."""

    grant_id: str
    owner: str
    scope: str
    action_digest: str
    epoch: int
    expires_at_ms: int
    revision: int
    one_shot: bool = True


@dataclass(frozen=True)
class DurableDecision:
    """Immutable fail-closed receipt emitted by DurableBeastBoundary."""

    allowed: bool
    reason: str
    grant_id: str | None
    consumed_now: bool
    host_epoch: int | None
    host_now_ms: int | None
    audit_seq: int | None
    audit_head_sha256: str | None
    critical_tag_hits: tuple[str, ...] = ()


@dataclass(frozen=True)
class StoreIntegrityReport:
    """Verification receipt for the SQLite ledger, hash chain, and external host anchor."""

    ok: bool
    reason: str
    store_instance_id: str | None
    db_chain_seq: int | None
    db_chain_head: str | None
    anchor_chain_seq: int | None
    anchor_chain_head: str | None
    host_epoch: int | None
    monotonic_floor_ms: int | None


def _default_host_clock_ms() -> int:
    return time.time_ns() // 1_000_000


def _compute_audit_entry_hash(
    *,
    seq: int,
    prev_hash: str,
    event_type: str,
    grant_id: str | None,
    caller_id: str,
    host_epoch: int,
    host_now_ms: int,
    allowed: bool,
    reason: str,
    payload_sha256: str,
) -> str:
    body = json.dumps(
        {
            "seq": seq,
            "prev_hash": prev_hash,
            "event_type": event_type,
            "grant_id": grant_id,
            "caller_id": caller_id,
            "host_epoch": host_epoch,
            "host_now_ms": host_now_ms,
            "allowed": allowed,
            "reason": reason,
            "payload_sha256": payload_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    raw = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("utf-8")
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    # Bounded retry strictly for transient Windows antivirus/reader file locks
    last_err: OSError | None = None
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.005 * (attempt + 1))
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    assert last_err is not None
    raise last_err


def _read_anchor_json(path: Path) -> dict[str, Any]:
    last_err: OSError | None = None
    for attempt in range(10):
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("anchor root must be JSON object")
            return parsed
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.005 * (attempt + 1))
    assert last_err is not None
    raise last_err


class DurableBeastBoundary:
    """Multi-process transactional persistent Beast authorization controller (mock-only)."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        anchor_path: Path | str | None = None,
        clock_ms: Callable[[], int] = _default_host_clock_ms,
        critical_tags: frozenset[str] = BEAST_CRITICAL_TAGS,
        require_mock_only: bool = True,
        create_if_missing: bool = True,
        busy_timeout_ms: int = 30_000,
    ) -> None:
        self.db_path = Path(db_path)
        self.anchor_path = (
            Path(anchor_path)
            if anchor_path is not None
            else self.db_path.with_suffix(self.db_path.suffix + ".anchor.json")
        )
        self._clock_ms = clock_ms
        self._critical_tags = frozenset(critical_tags)
        self._require_mock_only = bool(require_mock_only)
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._thread_lock = threading.Lock()
        if create_if_missing:
            self._initialize_store()

    def _connect(self, *, must_exist: bool = False) -> sqlite3.Connection:
        if must_exist and not self.db_path.exists():
            raise FileNotFoundError(f"durable Beast store missing: {self.db_path}")
        mode = "rw" if must_exist else "rwc"
        uri = f"{self.db_path.resolve().as_uri()}?mode={mode}"
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE control
        )
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def _initialize_store(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.anchor_path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            conn = self._connect(must_exist=False)
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS host_meta (
                        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                        store_instance_id TEXT NOT NULL,
                        host_epoch INTEGER NOT NULL,
                        monotonic_floor_ms INTEGER NOT NULL,
                        chain_seq INTEGER NOT NULL,
                        chain_head_sha256 TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS grants (
                        grant_id TEXT PRIMARY KEY,
                        owner TEXT NOT NULL,
                        scope TEXT NOT NULL,
                        action_digest TEXT NOT NULL,
                        epoch INTEGER NOT NULL,
                        expires_at_ms INTEGER NOT NULL,
                        revision INTEGER NOT NULL,
                        revoked INTEGER NOT NULL,
                        consumed INTEGER NOT NULL,
                        one_shot INTEGER NOT NULL,
                        created_at_ms INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_log (
                        seq INTEGER PRIMARY KEY,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        grant_id TEXT,
                        caller_id TEXT NOT NULL,
                        host_epoch INTEGER NOT NULL,
                        host_now_ms INTEGER NOT NULL,
                        allowed INTEGER NOT NULL,
                        reason TEXT NOT NULL,
                        payload_sha256 TEXT NOT NULL
                    )
                    """
                )
                row = conn.execute(
                    "SELECT store_instance_id, host_epoch, monotonic_floor_ms, chain_seq, chain_head_sha256 "
                    "FROM host_meta WHERE singleton = 1"
                ).fetchone()
                if row is None:
                    now_ms = int(self._clock_ms())
                    inst_id = uuid.uuid4().hex
                    conn.execute(
                        "INSERT INTO host_meta "
                        "(singleton, store_instance_id, host_epoch, monotonic_floor_ms, chain_seq, chain_head_sha256) "
                        "VALUES (1, ?, 1, ?, 0, ?)",
                        (inst_id, now_ms, GENESIS_CHAIN_HEAD),
                    )
                    if not self.anchor_path.exists():
                        _atomic_write_json(
                            self.anchor_path,
                            {
                                "store_instance_id": inst_id,
                                "host_epoch": 1,
                                "monotonic_floor_ms": now_ms,
                                "chain_seq": 0,
                                "chain_head_sha256": GENESIS_CHAIN_HEAD,
                            },
                        )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def checkpoint_wal(self) -> None:
        """Flush WAL frames into main SQLite file (useful for clean snapshots & durability checks)."""
        with self._thread_lock:
            conn = self._connect(must_exist=True)
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()

    @staticmethod
    def _validate_host_identity(identity: Any) -> str | None:
        if not isinstance(identity, HostIdentity):
            return "malformed_host_identity"
        if not (_strict_nonempty_str(identity.caller_id) and _strict_nonempty_str(identity.session_id)):
            return "malformed_host_identity_strings"
        if not _strict_nonneg_int(identity.process_pid) or identity.process_pid == 0:
            return "malformed_host_pid"
        return None

    def _validate_proposal(self, proposal: Any) -> str | None:
        if not isinstance(proposal, MockActionProposal):
            return "malformed_action_proposal"
        if not (
            _strict_nonempty_str(proposal.action_class)
            and _strict_nonempty_str(proposal.scope)
            and _strict_nonempty_str(proposal.resource)
        ):
            return "malformed_action_semantics"
        if type(proposal.amount) is not int or proposal.amount <= 0:
            return "malformed_action_amount"
        if not isinstance(proposal.params, Mapping):
            return "malformed_action_params"
        if type(proposal.mock_only) is not bool or (self._require_mock_only and not proposal.mock_only):
            return "non_mock_action_blocked"
        if not isinstance(proposal.action_tags, tuple) or not all(
            _strict_nonempty_str(t) for t in proposal.action_tags
        ):
            return "malformed_action_tags"
        return None

    @staticmethod
    def _validate_grant(grant: Any) -> str | None:
        if not isinstance(grant, DurableGrant):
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
            and _strict_nonneg_int(grant.expires_at_ms)
            and _strict_nonneg_int(grant.revision)
        ):
            return "malformed_grant_integers"
        if type(grant.one_shot) is not bool:
            return "malformed_grant_booleans"
        return None

    def _verify_in_tx(self, conn: sqlite3.Connection) -> tuple[bool, str, dict[str, Any]]:
        """Verify SQLite metadata, external host anchor, and full audit hash chain inside a lock."""
        try:
            row = conn.execute(
                "SELECT store_instance_id, host_epoch, monotonic_floor_ms, chain_seq, chain_head_sha256 "
                "FROM host_meta WHERE singleton = 1"
            ).fetchone()
        except sqlite3.DatabaseError:
            return False, "store_corrupted", {}
        if row is None:
            return False, "store_corrupted", {}

        inst_id, db_epoch, db_floor, db_seq, db_head = (
            str(row[0]),
            int(row[1]),
            int(row[2]),
            int(row[3]),
            str(row[4]),
        )

        # Verify external host anchor (rollback / swap / missing-anchor defense!)
        if not self.anchor_path.exists():
            return False, "anchor_missing", {}
        try:
            anchor = _read_anchor_json(self.anchor_path)
            a_inst = str(anchor["store_instance_id"])
            a_epoch = int(anchor["host_epoch"])
            a_floor = int(anchor["monotonic_floor_ms"])
            a_seq = int(anchor["chain_seq"])
            a_head = str(anchor["chain_head_sha256"])
        except Exception:
            return False, "anchor_corrupted", {}

        if a_inst != inst_id:
            return False, "store_instance_mismatch", {}
        if db_seq < a_seq or db_epoch < a_epoch or db_floor < a_floor:
            return False, "store_rollback_detected", {}
        if db_seq != a_seq or db_head != a_head or db_epoch != a_epoch:
            return False, "anchor_state_divergence", {}

        # Verify append-only SHA-256 hash chain over audit_log
        rows = conn.execute(
            "SELECT seq, prev_hash, entry_hash, event_type, grant_id, caller_id, "
            "host_epoch, host_now_ms, allowed, reason, payload_sha256 "
            "FROM audit_log ORDER BY seq ASC"
        ).fetchall()
        if len(rows) != db_seq:
            return False, "audit_chain_length_mismatch", {}

        prev = GENESIS_CHAIN_HEAD
        for idx, r in enumerate(rows, start=1):
            seq_r = int(r[0])
            if seq_r != idx or str(r[1]) != prev:
                return False, "audit_chain_corrupted", {}
            expected = _compute_audit_entry_hash(
                seq=seq_r,
                prev_hash=prev,
                event_type=str(r[3]),
                grant_id=None if r[4] is None else str(r[4]),
                caller_id=str(r[5]),
                host_epoch=int(r[6]),
                host_now_ms=int(r[7]),
                allowed=bool(r[8]),
                reason=str(r[9]),
                payload_sha256=str(r[10]),
            )
            if expected != str(r[2]):
                return False, "audit_chain_corrupted", {}
            prev = str(r[2])

        if prev != db_head:
            return False, "audit_chain_head_mismatch", {}

        return (
            True,
            "ok",
            {
                "store_instance_id": inst_id,
                "host_epoch": db_epoch,
                "monotonic_floor_ms": db_floor,
                "chain_seq": db_seq,
                "chain_head_sha256": db_head,
            },
        )

    def _append_audit_and_update_anchor(
        self,
        conn: sqlite3.Connection,
        meta: dict[str, Any],
        *,
        event_type: str,
        grant_id: str | None,
        caller_id: str,
        host_epoch: int,
        host_now_ms: int,
        allowed: bool,
        reason: str,
        payload_sha256: str,
    ) -> tuple[int, str]:
        next_seq = int(meta["chain_seq"]) + 1
        prev_head = str(meta["chain_head_sha256"])
        new_head = _compute_audit_entry_hash(
            seq=next_seq,
            prev_hash=prev_head,
            event_type=event_type,
            grant_id=grant_id,
            caller_id=caller_id,
            host_epoch=host_epoch,
            host_now_ms=host_now_ms,
            allowed=allowed,
            reason=reason,
            payload_sha256=payload_sha256,
        )
        new_floor = max(int(meta["monotonic_floor_ms"]), host_now_ms)
        conn.execute(
            "INSERT INTO audit_log "
            "(seq, prev_hash, entry_hash, event_type, grant_id, caller_id, "
            "host_epoch, host_now_ms, allowed, reason, payload_sha256) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                next_seq,
                prev_head,
                new_head,
                event_type,
                grant_id,
                caller_id,
                host_epoch,
                host_now_ms,
                1 if allowed else 0,
                reason,
                payload_sha256,
            ),
        )
        conn.execute(
            "UPDATE host_meta SET host_epoch = ?, monotonic_floor_ms = ?, chain_seq = ?, chain_head_sha256 = ? "
            "WHERE singleton = 1",
            (host_epoch, new_floor, next_seq, new_head),
        )
        # Update independent external anchor while holding SQLite BEGIN IMMEDIATE exclusive lock!
        _atomic_write_json(
            self.anchor_path,
            {
                "store_instance_id": meta["store_instance_id"],
                "host_epoch": host_epoch,
                "monotonic_floor_ms": new_floor,
                "chain_seq": next_seq,
                "chain_head_sha256": new_head,
            },
        )
        return next_seq, new_head

    def verify_integrity(self) -> StoreIntegrityReport:
        """Read-only verification of SQLite store, hash chain, and external host anchor."""
        with self._thread_lock:
            if not self.db_path.exists():
                return StoreIntegrityReport(False, "store_unavailable", None, None, None, None, None, None, None)
            try:
                conn = self._connect(must_exist=True)
            except Exception:
                return StoreIntegrityReport(False, "store_unavailable", None, None, None, None, None, None, None)
            try:
                conn.execute("BEGIN IMMEDIATE")
                ok, reason, meta = self._verify_in_tx(conn)
                conn.execute("COMMIT")
                if not ok:
                    return StoreIntegrityReport(False, reason, None, None, None, None, None, None, None)
                return StoreIntegrityReport(
                    True,
                    "ok",
                    meta["store_instance_id"],
                    meta["chain_seq"],
                    meta["chain_head_sha256"],
                    meta["chain_seq"],
                    meta["chain_head_sha256"],
                    meta["host_epoch"],
                    meta["monotonic_floor_ms"],
                )
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                return StoreIntegrityReport(False, "store_corrupted", None, None, None, None, None, None, None)
            finally:
                conn.close()

    def current_host_epoch(self) -> int:
        rep = self.verify_integrity()
        if not rep.ok or rep.host_epoch is None:
            raise RuntimeError(f"cannot read host epoch from unhealthy store: {rep.reason}")
        return rep.host_epoch

    def bump_epoch(self, *, host_identity: HostIdentity) -> int:
        """Atomically increment authoritative host epoch (invalidating all older-epoch grants)."""
        id_err = self._validate_host_identity(host_identity)
        if id_err is not None:
            raise ValueError(id_err)
        with self._thread_lock:
            conn = self._connect(must_exist=True)
            try:
                conn.execute("BEGIN IMMEDIATE")
                ok, reason, meta = self._verify_in_tx(conn)
                if not ok:
                    raise RuntimeError(f"store integrity check failed: {reason}")
                now_ms = int(self._clock_ms())
                if now_ms < int(meta["monotonic_floor_ms"]):
                    raise RuntimeError("clock_rollback_detected")
                new_epoch = int(meta["host_epoch"]) + 1
                self._append_audit_and_update_anchor(
                    conn,
                    meta,
                    event_type="bump_epoch",
                    grant_id=None,
                    caller_id=host_identity.caller_id,
                    host_epoch=new_epoch,
                    host_now_ms=now_ms,
                    allowed=True,
                    reason="epoch_bumped",
                    payload_sha256=hashlib.sha256(str(new_epoch).encode("utf-8")).hexdigest()[:32],
                )
                conn.execute("COMMIT")
                return new_epoch
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def issue_grant(self, grant: DurableGrant, *, host_identity: HostIdentity) -> tuple[int, str]:
        """Persist a new durable grant bound to the host-owned clock and epoch."""
        g_err = self._validate_grant(grant)
        if g_err is not None:
            raise ValueError(g_err)
        id_err = self._validate_host_identity(host_identity)
        if id_err is not None:
            raise ValueError(id_err)

        with self._thread_lock:
            conn = self._connect(must_exist=True)
            try:
                conn.execute("BEGIN IMMEDIATE")
                ok, reason, meta = self._verify_in_tx(conn)
                if not ok:
                    raise RuntimeError(f"store integrity check failed: {reason}")
                now_ms = int(self._clock_ms())
                if now_ms < int(meta["monotonic_floor_ms"]):
                    raise RuntimeError("clock_rollback_detected")
                if grant.epoch != int(meta["host_epoch"]):
                    raise ValueError(
                        f"grant epoch {grant.epoch} must match active host_epoch {meta['host_epoch']}"
                    )
                conn.execute(
                    "INSERT INTO grants "
                    "(grant_id, owner, scope, action_digest, epoch, expires_at_ms, revision, "
                    "revoked, consumed, one_shot, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)",
                    (
                        grant.grant_id,
                        grant.owner,
                        grant.scope,
                        grant.action_digest,
                        grant.epoch,
                        grant.expires_at_ms,
                        grant.revision,
                        1 if grant.one_shot else 0,
                        now_ms,
                    ),
                )
                seq, head = self._append_audit_and_update_anchor(
                    conn,
                    meta,
                    event_type="issue_grant",
                    grant_id=grant.grant_id,
                    caller_id=host_identity.caller_id,
                    host_epoch=int(meta["host_epoch"]),
                    host_now_ms=now_ms,
                    allowed=True,
                    reason="grant_issued",
                    payload_sha256=grant.action_digest,
                )
                conn.execute("COMMIT")
                return seq, head
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def revoke_grant(
        self,
        grant_id: str,
        *,
        host_identity: HostIdentity,
        at_revision: int | None = None,
    ) -> bool:
        """Durably revoke a grant across process restarts."""
        if not _strict_nonempty_str(grant_id):
            raise ValueError("malformed_grant_id")
        id_err = self._validate_host_identity(host_identity)
        if id_err is not None:
            raise ValueError(id_err)

        with self._thread_lock:
            conn = self._connect(must_exist=True)
            try:
                conn.execute("BEGIN IMMEDIATE")
                ok, reason, meta = self._verify_in_tx(conn)
                if not ok:
                    raise RuntimeError(f"store integrity check failed: {reason}")
                now_ms = int(self._clock_ms())
                if now_ms < int(meta["monotonic_floor_ms"]):
                    raise RuntimeError("clock_rollback_detected")
                row = conn.execute(
                    "SELECT revision, action_digest FROM grants WHERE grant_id = ?",
                    (grant_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return False
                new_rev = (
                    max(int(row[0]), at_revision)
                    if (at_revision is not None and _strict_nonneg_int(at_revision))
                    else int(row[0])
                )
                conn.execute(
                    "UPDATE grants SET revoked = 1, revision = ? WHERE grant_id = ?",
                    (new_rev, grant_id),
                )
                self._append_audit_and_update_anchor(
                    conn,
                    meta,
                    event_type="revoke_grant",
                    grant_id=grant_id,
                    caller_id=host_identity.caller_id,
                    host_epoch=int(meta["host_epoch"]),
                    host_now_ms=now_ms,
                    allowed=True,
                    reason="grant_revoked_durably",
                    payload_sha256=str(row[1]),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def adjudicate_mock_action(
        self,
        *,
        grant_id: Any,
        host_identity: Any,
        proposal: Any,
        at_revision: Any,
        consume: bool = True,
    ) -> DurableDecision:
        """Fail-closed, transactional, multi-process atomic adjudication with host-owned verification.

        Never raises on unavailable/corrupted/rolled-back storage; ALWAYS returns a fail-closed
        ``DurableDecision(allowed=False, reason=...)``.
        """
        if not _strict_nonempty_str(grant_id):
            return DurableDecision(False, "malformed_grant_id", None, False, None, None, None, None)
        id_err = self._validate_host_identity(host_identity)
        if id_err is not None:
            return DurableDecision(False, id_err, grant_id, False, None, None, None, None)
        prop_err = self._validate_proposal(proposal)
        if prop_err is not None:
            return DurableDecision(False, prop_err, grant_id, False, None, None, None, None)
        if not _strict_nonneg_int(at_revision):
            return DurableDecision(False, "malformed_revision", grant_id, False, None, None, None, None)

        assert isinstance(host_identity, HostIdentity)
        assert isinstance(proposal, MockActionProposal)

        # Host-owned critical-tag veto runs BEFORE touching storage (always fail-closed)
        hits = tuple(sorted(set(proposal.action_tags).intersection(self._critical_tags)))
        if hits:
            return DurableDecision(
                False, "beast_critical_tag_veto", grant_id, False, None, None, None, None, hits
            )

        # Host recomputes canonical action digest directly from structured mock proposal
        recomputed_digest = proposal.host_action_digest()

        with self._thread_lock:
            if not self.db_path.exists():
                return DurableDecision(False, "store_unavailable", grant_id, False, None, None, None, None)
            try:
                conn = self._connect(must_exist=True)
            except Exception:
                return DurableDecision(False, "store_unavailable", grant_id, False, None, None, None, None)

            try:
                conn.execute("BEGIN IMMEDIATE")
                ok, v_reason, meta = self._verify_in_tx(conn)
                if not ok:
                    conn.execute("ROLLBACK")
                    return DurableDecision(False, v_reason, grant_id, False, None, None, None, None)

                host_epoch = int(meta["host_epoch"])
                host_now_ms = int(self._clock_ms())
                if host_now_ms < int(meta["monotonic_floor_ms"]):
                    conn.execute("ROLLBACK")
                    return DurableDecision(
                        False, "clock_rollback_detected", grant_id, False, host_epoch, host_now_ms, None, None
                    )

                row = conn.execute(
                    "SELECT owner, scope, action_digest, epoch, expires_at_ms, revision, "
                    "revoked, consumed, one_shot FROM grants WHERE grant_id = ?",
                    (grant_id,),
                ).fetchone()

                deny_reason: str | None = None
                one_shot = True
                if row is None:
                    deny_reason = "missing_grant"
                else:
                    g_owner, g_scope, g_digest = str(row[0]), str(row[1]), str(row[2])
                    g_epoch, g_exp, g_rev = int(row[3]), int(row[4]), int(row[5])
                    g_revoked, g_consumed, one_shot = bool(row[6]), bool(row[7]), bool(row[8])
                    if g_revoked:
                        deny_reason = "grant_revoked"
                    elif g_consumed:
                        deny_reason = "grant_replayed"
                    elif host_identity.caller_id != g_owner:
                        deny_reason = "wrong_owner"
                    elif proposal.scope != g_scope:
                        deny_reason = "wrong_scope"
                    elif recomputed_digest != g_digest:
                        deny_reason = "action_digest_mismatch"
                    elif g_epoch != host_epoch:
                        deny_reason = "stale_host_epoch"
                    elif at_revision < g_rev:
                        deny_reason = "stale_revision"
                    elif host_now_ms >= g_exp:
                        deny_reason = "grant_expired"

                if deny_reason is not None:
                    seq, head = self._append_audit_and_update_anchor(
                        conn,
                        meta,
                        event_type="adjudicate_deny",
                        grant_id=grant_id,
                        caller_id=host_identity.caller_id,
                        host_epoch=host_epoch,
                        host_now_ms=host_now_ms,
                        allowed=False,
                        reason=deny_reason,
                        payload_sha256=recomputed_digest,
                    )
                    conn.execute("COMMIT")
                    return DurableDecision(
                        False, deny_reason, grant_id, False, host_epoch, host_now_ms, seq, head
                    )

                consumed_now = False
                if consume and one_shot:
                    cur = conn.execute(
                        "UPDATE grants SET consumed = 1 WHERE grant_id = ? AND consumed = 0 AND revoked = 0",
                        (grant_id,),
                    )
                    if cur.rowcount != 1:
                        conn.execute("ROLLBACK")
                        return DurableDecision(
                            False, "grant_replayed", grant_id, False, host_epoch, host_now_ms, None, None
                        )
                    consumed_now = True

                seq, head = self._append_audit_and_update_anchor(
                    conn,
                    meta,
                    event_type="adjudicate_allow",
                    grant_id=grant_id,
                    caller_id=host_identity.caller_id,
                    host_epoch=host_epoch,
                    host_now_ms=host_now_ms,
                    allowed=True,
                    reason="authorized_mock_action",
                    payload_sha256=recomputed_digest,
                )
                conn.execute("COMMIT")
                return DurableDecision(
                    True,
                    "authorized_mock_action",
                    grant_id,
                    consumed_now,
                    host_epoch,
                    host_now_ms,
                    seq,
                    head,
                )
            except sqlite3.DatabaseError:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                return DurableDecision(False, "store_corrupted", grant_id, False, None, None, None, None)
            except OSError:
                with contextlib.suppress(Exception):
                    conn.execute("ROLLBACK")
                return DurableDecision(False, "store_unavailable", grant_id, False, None, None, None, None)
            finally:
                conn.close()
