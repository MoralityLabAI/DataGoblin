"""CAIRN-MESH-04 through 08 extensions: BitAgent capability/settlement, extended gym, controllers, and bounties."""

from __future__ import annotations

import hmac
import sqlite3
from dataclasses import dataclass
from typing import Any

from datagoblin.cairn_mesh import Store, canonical, digest, is_hex

# BitAgent launch-kernel contract (patrickdugan/BitAgent@1cfe7e01, remoteWalletProtocol.ts):
# reject any secret, raw signed transaction, or PSBT material at the capability/broker seam.
FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "mnemonic",
        "seed",
        "seedphrase",
        "privatekey",
        "wif",
        "xprv",
        "tprv",
        "rawtx",
        "signedtx",
        "signedhex",
        "finalhex",
        "psbt",
        "psbthex",
        "secret",
        "authtoken",
        "bearertoken",
    }
)


def assert_no_forbidden_keys(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            assert_no_forbidden_keys(item)
        return
    if not isinstance(value, dict):
        return
    for key, child in value.items():
        norm = "".join(ch for ch in str(key).lower() if ch.isalnum())
        if norm in FORBIDDEN_SECRET_KEYS:
            raise ValueError(f"forbidden_secret_field:{key}")
        assert_no_forbidden_keys(child)


@dataclass(frozen=True)
class CapabilityGrant:
    """Signed BitAgent/Buzz/GDK-aligned compute & simulated-settlement capability grant."""

    grant_id: str
    task_id: str
    verifier_id: str
    owner_scope: str
    allowed_actors: tuple[str, ...]
    max_cpu_seconds: float
    max_ram_mb: int
    max_bytes: int
    max_budget: int
    expires_at: int
    issuer: str
    funded_execution_allowed: bool = False

    def payload(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "task_id": self.task_id,
            "verifier_id": self.verifier_id,
            "owner_scope": self.owner_scope,
            "allowed_actors": list(self.allowed_actors),
            "max_cpu_seconds": self.max_cpu_seconds,
            "max_ram_mb": self.max_ram_mb,
            "max_bytes": self.max_bytes,
            "max_budget": self.max_budget,
            "expires_at": self.expires_at,
            "issuer": self.issuer,
            "funded_execution_allowed": self.funded_execution_allowed,
        }


def sign_capability_grant(grant: CapabilityGrant, issuer_key: bytes) -> dict[str, Any]:
    body = grant.payload()
    assert_no_forbidden_keys(body)
    return {
        "grant": body,
        "grant_hash": digest(body),
        "sig": hmac.new(issuer_key, canonical(body), "sha256").hexdigest(),
    }


def verify_capability_grant(
    signed_grant: dict[str, Any],
    issuer_keys: dict[str, bytes],
    *,
    now: int,
    actor: str,
    task_id: str,
    verifier_id: str,
    requested_cpu_s: float,
    requested_ram_mb: int,
    requested_bytes: int,
    requested_budget: int,
) -> tuple[bool, str, CapabilityGrant | None]:
    """Fail-closed capability verification matching BitAgent + Buzz default-deny + GDK resource caps."""
    try:
        if not isinstance(signed_grant, dict) or set(signed_grant) != {"grant", "grant_hash", "sig"}:
            return False, "malformed_grant", None
        assert_no_forbidden_keys(signed_grant)
        body = signed_grant["grant"]
        if not isinstance(body, dict):
            return False, "malformed_grant", None
        issuer = body.get("issuer")
        if not isinstance(issuer, str) or issuer not in issuer_keys:
            return False, "unknown_issuer", None
        if not is_hex(signed_grant["grant_hash"]) or not is_hex(signed_grant["sig"]):
            return False, "invalid_signature", None
        expected_hash = digest(body)
        expected_sig = hmac.new(issuer_keys[issuer], canonical(body), "sha256").hexdigest()
        if expected_hash != signed_grant["grant_hash"] or not hmac.compare_digest(expected_sig, signed_grant["sig"]):
            return False, "invalid_signature", None
        if body.get("funded_execution_allowed") is not False:
            return False, "production_payment_gate_closed", None
        grant = CapabilityGrant(
            grant_id=str(body["grant_id"]),
            task_id=str(body["task_id"]),
            verifier_id=str(body["verifier_id"]),
            owner_scope=str(body["owner_scope"]),
            allowed_actors=tuple(body["allowed_actors"]),
            max_cpu_seconds=float(body["max_cpu_seconds"]),
            max_ram_mb=int(body["max_ram_mb"]),
            max_bytes=int(body["max_bytes"]),
            max_budget=int(body["max_budget"]),
            expires_at=int(body["expires_at"]),
            issuer=issuer,
            funded_execution_allowed=False,
        )
    except (KeyError, TypeError, ValueError):
        return False, "malformed_grant", None

    if not grant.owner_scope or "*" in grant.allowed_actors:
        return False, "wildcard_scope_denied", None
    if actor not in grant.allowed_actors:
        return False, "unauthorized_actor", None
    if grant.task_id != task_id:
        return False, "task_mismatch", None
    if grant.verifier_id != verifier_id:
        return False, "verifier_mismatch", None
    if now > grant.expires_at:
        return False, "grant_expired", None
    if requested_cpu_s < 0 or requested_cpu_s > grant.max_cpu_seconds:
        return False, "cpu_cap_exceeded", None
    if requested_ram_mb < 0 or requested_ram_mb > grant.max_ram_mb:
        return False, "ram_cap_exceeded", None
    if requested_bytes < 0 or requested_bytes > grant.max_bytes:
        return False, "bytes_cap_exceeded", None
    if type(requested_budget) is not int or requested_budget < 0 or requested_budget > grant.max_budget:
        return False, "budget_cap_exceeded", None
    return True, "ok", grant


class DurableSettlementLedger:
    """Durable SQLite reservation/commit/release ledger for simulated BitAgent balances only.

    Production payment gate is permanently closed (`funded_execution_allowed=False`).
    """

    def __init__(self, issuer_keys: dict[str, bytes], path: str = ":memory:"):
        self.issuer_keys = dict(issuer_keys)
        self.funded_execution_allowed = False
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS accounts(
                owner_scope TEXT PRIMARY KEY,
                balance INTEGER NOT NULL,
                reserved INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS reservations(
                job_id TEXT PRIMARY KEY,
                grant_id TEXT NOT NULL,
                grant_hash TEXT NOT NULL,
                owner_scope TEXT NOT NULL,
                task_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                verifier_id TEXT NOT NULL,
                amount INTEGER NOT NULL,
                settled_amount INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                claim_id TEXT,
                receipt_hash TEXT,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settlement_claims(
                task_id TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                PRIMARY KEY(task_id, claim_id)
            );
        """)

    def close(self) -> None:
        self.db.close()

    def credit_simulated(self, owner_scope: str, amount: int) -> None:
        if not owner_scope or type(amount) is not int or amount < 0:
            raise ValueError("invalid simulated credit")
        with self.db:
            row = self.db.execute("SELECT balance FROM accounts WHERE owner_scope=?", (owner_scope,)).fetchone()
            if row is None:
                self.db.execute(
                    "INSERT INTO accounts(owner_scope, balance, reserved) VALUES (?,?,0)",
                    (owner_scope, amount),
                )
            else:
                self.db.execute("UPDATE accounts SET balance=balance+? WHERE owner_scope=?", (amount, owner_scope))

    def account_state(self, owner_scope: str) -> dict[str, int]:
        row = self.db.execute(
            "SELECT balance, reserved FROM accounts WHERE owner_scope=?", (owner_scope,)
        ).fetchone()
        if row is None:
            return {"balance": 0, "reserved": 0, "available": 0}
        return {"balance": row[0], "reserved": row[1], "available": row[0] - row[1]}

    def execute_production_payment(self, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("production_payment_gate_closed: fundedExecutionAllowed=false")

    def reserve(
        self,
        signed_grant: dict[str, Any],
        *,
        job_id: str,
        actor: str,
        task_id: str,
        verifier_id: str,
        amount: int,
        now: int,
        requested_cpu_s: float = 1.0,
        requested_ram_mb: int = 256,
        requested_bytes: int = 4096,
    ) -> dict[str, Any]:
        if not isinstance(job_id, str) or not 1 <= len(job_id) <= 128:
            return {"ok": False, "reason": "invalid_job_id"}
        ok, reason, grant = verify_capability_grant(
            signed_grant,
            self.issuer_keys,
            now=now,
            actor=actor,
            task_id=task_id,
            verifier_id=verifier_id,
            requested_cpu_s=requested_cpu_s,
            requested_ram_mb=requested_ram_mb,
            requested_bytes=requested_bytes,
            requested_budget=amount,
        )
        if not ok or grant is None:
            return {"ok": False, "reason": reason}
        with self.db:
            if self.db.execute("SELECT 1 FROM reservations WHERE job_id=?", (job_id,)).fetchone():
                return {"ok": False, "reason": "duplicate_job_id"}
            acct = self.db.execute(
                "SELECT balance, reserved FROM accounts WHERE owner_scope=?", (grant.owner_scope,)
            ).fetchone()
            if acct is None or acct[0] - acct[1] < amount:
                return {"ok": False, "reason": "insufficient_simulated_balance"}
            self.db.execute(
                "UPDATE accounts SET reserved=reserved+? WHERE owner_scope=?", (amount, grant.owner_scope)
            )
            self.db.execute(
                "INSERT INTO reservations(job_id, grant_id, grant_hash, owner_scope, task_id, actor, verifier_id, "
                "amount, settled_amount, status, claim_id, receipt_hash, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,0,'reserved',NULL,NULL,?)",
                (
                    job_id,
                    grant.grant_id,
                    signed_grant["grant_hash"],
                    grant.owner_scope,
                    task_id,
                    actor,
                    verifier_id,
                    amount,
                    now,
                ),
            )
        return {"ok": True, "reason": "reserved", "job_id": job_id, "reserved_amount": amount}

    def commit(
        self,
        job_id: str,
        store: Store,
        claim_id: str,
        *,
        verifier_id: str,
        now: int,
        actual_cost: int | None = None,
    ) -> dict[str, Any]:
        with self.db:
            row = self.db.execute(
                "SELECT grant_id, grant_hash, owner_scope, task_id, actor, verifier_id, amount, status "
                "FROM reservations WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if row is None:
                return {"ok": False, "reason": "unknown_job_id"}
            grant_id, grant_hash, owner_scope, task_id, actor, expected_verifier, reserved_amt, status = row
            if status != "reserved":
                return {"ok": False, "reason": f"duplicate_or_closed_settlement:{status}"}
            if verifier_id != expected_verifier:
                return {"ok": False, "reason": "verifier_mismatch"}
            body = store.read(claim_id)
            if body is None:
                return {"ok": False, "reason": "revoked_or_inactive_claim"}
            if body.get("task") != task_id:
                return {"ok": False, "reason": "claim_task_mismatch"}
            # Prevent duplicate settlement of the exact same (task_id, claim_id) across distinct jobs
            if self.db.execute(
                "SELECT 1 FROM settlement_claims WHERE task_id=? AND claim_id=?", (task_id, claim_id)
            ).fetchone():
                return {"ok": False, "reason": "duplicate_claim_settlement"}
            cost = reserved_amt if actual_cost is None else actual_cost
            if type(cost) is not int or not 0 <= cost <= reserved_amt:
                return {"ok": False, "reason": "invalid_actual_cost"}
            receipt_body = {
                "job_id": job_id,
                "grant_id": grant_id,
                "grant_hash": grant_hash,
                "owner_scope": owner_scope,
                "task_id": task_id,
                "actor": actor,
                "verifier_id": verifier_id,
                "claim_id": claim_id,
                "settled_amount": cost,
                "simulated_only": True,
                "committed_at": now,
            }
            receipt_hash = digest(receipt_body)
            self.db.execute(
                "UPDATE accounts SET balance=balance-?, reserved=reserved-? WHERE owner_scope=?",
                (cost, reserved_amt, owner_scope),
            )
            self.db.execute(
                "UPDATE reservations SET settled_amount=?, status='committed', claim_id=?, "
                "receipt_hash=?, updated_at=? WHERE job_id=?",
                (cost, claim_id, receipt_hash, now, job_id),
            )
            self.db.execute(
                "INSERT INTO settlement_claims(task_id, claim_id, job_id) VALUES (?,?,?)",
                (task_id, claim_id, job_id),
            )
        return {"ok": True, "reason": "committed", "receipt_hash": receipt_hash, "receipt": receipt_body}

    def release(self, job_id: str, *, now: int, reason: str = "released") -> dict[str, Any]:
        with self.db:
            row = self.db.execute(
                "SELECT owner_scope, amount, status FROM reservations WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                return {"ok": False, "reason": "unknown_job_id"}
            owner_scope, reserved_amt, status = row
            if status != "reserved":
                return {"ok": False, "reason": f"cannot_release:{status}"}
            self.db.execute(
                "UPDATE accounts SET reserved=reserved-? WHERE owner_scope=?", (reserved_amt, owner_scope)
            )
            self.db.execute(
                "UPDATE reservations SET status='released', updated_at=? WHERE job_id=?", (now, job_id)
            )
        return {"ok": True, "reason": reason, "job_id": job_id, "released_amount": reserved_amt}


class DistributedBountyMarket:
    """Stage 08 simulated research bounty escrow, independent acceptance, and fraud/duplicate attribution.

    No real transfers or production payment paths. All balances are simulated ledger entries.
    """

    def __init__(self, ledger: DurableSettlementLedger, issuer: str, issuer_key: bytes):
        self.ledger = ledger
        self.issuer = issuer
        self.issuer_key = issuer_key
        self.bounties: dict[str, dict[str, Any]] = {}
        self.worker_earnings: dict[str, int] = {}
        self.attributions: list[dict[str, Any]] = []

    def post_bounty(
        self,
        *,
        bounty_id: str,
        sponsor_scope: str,
        task_id: str,
        verifier_id: str,
        reward: int,
        allowed_workers: tuple[str, ...],
        expires_at: int,
        now: int,
    ) -> dict[str, Any]:
        if bounty_id in self.bounties:
            return {"ok": False, "reason": "duplicate_bounty_id"}
        grant = CapabilityGrant(
            grant_id=f"grant:{bounty_id}",
            task_id=task_id,
            verifier_id=verifier_id,
            owner_scope=sponsor_scope,
            allowed_actors=allowed_workers,
            max_cpu_seconds=60.0,
            max_ram_mb=512,
            max_bytes=16384,
            max_budget=reward,
            expires_at=expires_at,
            issuer=self.issuer,
            funded_execution_allowed=False,
        )
        signed_grant = sign_capability_grant(grant, self.issuer_key)
        # Reserve escrow under the bounty's unique job_id using the first authorized worker as escrow anchor
        anchor_actor = allowed_workers[0] if allowed_workers else ""
        res = self.ledger.reserve(
            signed_grant,
            job_id=bounty_id,
            actor=anchor_actor,
            task_id=task_id,
            verifier_id=verifier_id,
            amount=reward,
            now=now,
        )
        if not res["ok"]:
            return res
        self.bounties[bounty_id] = {
            "bounty_id": bounty_id,
            "sponsor_scope": sponsor_scope,
            "task_id": task_id,
            "verifier_id": verifier_id,
            "reward": reward,
            "allowed_workers": set(allowed_workers),
            "expires_at": expires_at,
            "status": "open",
            "winner": None,
            "receipt_hash": None,
        }
        return {
            "ok": True,
            "reason": "escrow_reserved",
            "bounty_id": bounty_id,
            "grant_hash": signed_grant["grant_hash"],
        }

    def submit_and_verify(
        self,
        *,
        bounty_id: str,
        worker: str,
        claim_event: dict[str, Any],
        store: Store,
        verifier_id: str,
        now: int,
    ) -> dict[str, Any]:
        bounty = self.bounties.get(bounty_id)
        if bounty is None:
            return {"ok": False, "reason": "unknown_bounty"}
        if worker not in bounty["allowed_workers"]:
            self.attributions.append(
                {"bounty_id": bounty_id, "worker": worker, "kind": "fraud_unauthorized_worker", "now": now}
            )
            return {"ok": False, "reason": "unauthorized_worker"}
        if bounty["status"] == "settled":
            self.attributions.append(
                {"bounty_id": bounty_id, "worker": worker, "kind": "duplicate_settlement_attempt", "now": now}
            )
            return {"ok": False, "reason": "bounty_already_settled"}
        if bounty["status"] != "open" or now > bounty["expires_at"]:
            return {"ok": False, "reason": "bounty_closed_or_expired"}

        ingest_status = store.ingest(claim_event)
        if ingest_status != "admitted":
            self.attributions.append(
                {
                    "bounty_id": bounty_id,
                    "worker": worker,
                    "kind": f"fraud_or_invalid_submission:{ingest_status}",
                    "now": now,
                }
            )
            return {"ok": False, "reason": f"independent_verification_failed:{ingest_status}"}

        body = claim_event.get("body") if isinstance(claim_event, dict) else None
        if not isinstance(body, dict) or body.get("author") != worker:
            self.attributions.append(
                {"bounty_id": bounty_id, "worker": worker, "kind": "fraud_author_mismatch", "now": now}
            )
            return {"ok": False, "reason": "author_mismatch"}
        claim_id = digest(body)
        commit_res = self.ledger.commit(
            bounty_id,
            store,
            claim_id,
            verifier_id=verifier_id,
            now=now,
            actual_cost=bounty["reward"],
        )
        if not commit_res["ok"]:
            self.attributions.append(
                {
                    "bounty_id": bounty_id,
                    "worker": worker,
                    "kind": f"settlement_refused:{commit_res['reason']}",
                    "claim_id": claim_id,
                    "now": now,
                }
            )
            return commit_res

        bounty["status"] = "settled"
        bounty["winner"] = worker
        bounty["receipt_hash"] = commit_res["receipt_hash"]
        self.worker_earnings[worker] = self.worker_earnings.get(worker, 0) + bounty["reward"]
        self.attributions.append(
            {
                "bounty_id": bounty_id,
                "worker": worker,
                "kind": "accepted_and_settled",
                "claim_id": claim_id,
                "receipt_hash": commit_res["receipt_hash"],
                "reward": bounty["reward"],
                "now": now,
            }
        )
        return {
            "ok": True,
            "reason": "settled",
            "winner": worker,
            "reward": bounty["reward"],
            "receipt_hash": commit_res["receipt_hash"],
        }

    def release_unsettled(self, bounty_id: str, *, now: int, reason: str = "expired_or_cancelled") -> dict[str, Any]:
        bounty = self.bounties.get(bounty_id)
        if bounty is None:
            return {"ok": False, "reason": "unknown_bounty"}
        if bounty["status"] != "open":
            return {"ok": False, "reason": f"cannot_release:{bounty['status']}"}
        rel = self.ledger.release(bounty_id, now=now, reason=reason)
        if rel["ok"]:
            bounty["status"] = "released"
            self.attributions.append({"bounty_id": bounty_id, "kind": f"escrow_released:{reason}", "now": now})
        return rel

