"""Offline research mesh with explicitly separated fixture and Nostr authentication."""

import argparse
import hashlib
import hmac
import json
import math
import random
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

MAX_BYTES = 4096
MAX_DEPS = 8
MAX_ANCESTRY = 128
MAX_JSON_DEPTH = 16
DEFAULT_MAX_CLAIMS = 10_000
DEFAULT_MAX_REVOCATIONS = 10_000
DEFAULT_MAX_TOTAL_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_RETRIES = 3
FAMILIES = ("square", "gcd", "mod", "triangular", "boolean_repair", "shortest_path")
ACTIONS = ("local", "fetch", "cold", "abstain")


def _reject_constant(token):
    raise ValueError(f"disallowed JSON constant: {token}")


def _check_depth(value, limit=MAX_JSON_DEPTH):
    if limit < 0:
        raise ValueError("nesting depth exceeded")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("non-string key")
            _check_depth(v, limit - 1)
    elif isinstance(value, list):
        for item in value:
            _check_depth(item, limit - 1)


def _nip01_escape_string(text):
    """NIP-01 string escaping: only \\\", \\\\, \\n, \\r, \\t, \\b, \\f; all other UTF-8 verbatim."""
    if not isinstance(text, str):
        raise TypeError("expected str")
    out = ['"']
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError("lone surrogate disallowed")
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def nip01_serialize(pubkey, created_at, kind, tags, content):
    """Exact NIP-01 canonical serialization [0, pubkey, created_at, kind, tags, content] as UTF-8 bytes."""
    if not is_hex(pubkey):
        raise ValueError("invalid pubkey")
    if type(created_at) is not int or not 0 <= created_at < 2**63:
        raise ValueError("invalid created_at")
    if type(kind) is not int or not 0 <= kind <= 65535:
        raise ValueError("invalid kind")
    if not isinstance(tags, list):
        raise ValueError("invalid tags")
    encoded_tags = []
    for tag in tags:
        if not isinstance(tag, list) or not all(isinstance(v, str) for v in tag):
            raise ValueError("invalid tag entry")
        encoded_tags.append("[" + ",".join(_nip01_escape_string(v) for v in tag) + "]")
    wire = (
        f"[0,{_nip01_escape_string(pubkey)},{created_at},{kind},"
        f"[{','.join(encoded_tags)}],{_nip01_escape_string(content)}]"
    )
    return wire.encode("utf-8")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def is_hex(value, length=64):
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def sign(body, key):
    return {"body": body, "id": digest(body), "sig": hmac.new(key, canonical(body), "sha256").hexdigest()}


def fixture_auth(keys):
    def authenticate(event):
        if set(event) != {"body", "id", "sig"} or not isinstance(event["body"], dict):
            return None
        body = event["body"]
        author = body.get("author")
        if not isinstance(author, str) or author not in keys or not is_hex(event["sig"]):
            return None
        expected = sign(body, keys[author])
        if expected["id"] == event["id"] and hmac.compare_digest(expected["sig"], event["sig"]):
            return body
        return None
    return authenticate


def nostr_auth(event, *, kind=7777):
    """NIP-01 envelope; experimental kind, no relay publication. Requires optional coincurve."""
    fields = {"id", "pubkey", "created_at", "kind", "tags", "content", "sig"}
    try:
        if not isinstance(event, dict) or set(event) != fields:
            return None
        _check_depth(event)
        if len(canonical(event)) > MAX_BYTES:
            return None
        if not (is_hex(event["id"]) and is_hex(event["pubkey"]) and is_hex(event["sig"], 128)):
            return None
        if type(event["created_at"]) is not int or not 0 <= event["created_at"] < 2**63:
            return None
        if type(event["kind"]) is not int or not 0 <= event["kind"] <= 65535 or event["kind"] != kind:
            return None
        if event["tags"] != []:
            return None
        if not isinstance(event["content"], str):
            return None
        encoded = nip01_serialize(event["pubkey"], event["created_at"], kind, [], event["content"])
        if hashlib.sha256(encoded).hexdigest() != event["id"]:
            return None
        body = json.loads(event["content"], parse_constant=_reject_constant)
        _check_depth(body)
        if not isinstance(body, dict) or canonical(body).decode() != event["content"]:
            return None
        if body.get("author") != event["pubkey"]:
            return None
        from coincurve import PublicKeyXOnly

        if PublicKeyXOnly(bytes.fromhex(event["pubkey"])).verify(
            bytes.fromhex(event["sig"]), bytes.fromhex(event["id"])
        ):
            return body
    except (ImportError, ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        return None
    return None


def parse_task(task):
    if not isinstance(task, str) or len(task) > 32:
        raise ValueError("invalid task")
    family, sep, raw = task.partition(":")
    if not sep or family not in FAMILIES or not raw.isascii() or not raw.isdecimal():
        raise ValueError("invalid task")
    root = int(raw)
    if str(root) != raw or not 0 <= root < 100000:
        raise ValueError("invalid root")
    return family, root


def repair_goal(x, mask):
    return mask.bit_count() % 2 == (x >> 4) % 2


def path_weights(x):
    return (1 + x % 7, 1 + (x // 7) % 7, 1 + (x // 49) % 7, 1 + (x // 343) % 7, 1 + x % 11)


def solve(task):
    family, x = parse_task(task)
    if family == "square":
        return x * x
    if family == "gcd":
        return math.gcd(x + 1, 3 * x + 9)
    if family == "mod":
        return pow(x + 2, 5, 97)
    if family == "boolean_repair":
        start = x & 15
        return min((m for m in range(16) if repair_goal(x, m)), key=lambda m: ((start ^ m).bit_count(), m))
    if family == "shortest_path":
        a, b, c, d, direct = path_weights(x)
        return min(a + b, c + d, direct)
    return x * (x + 1) // 2


def verify(task, answer):
    if type(answer) is not int:
        return False
    family, x = parse_task(task)
    if family == "square":
        return answer >= 0 and math.isqrt(answer) == x and answer == x**2
    if family == "gcd":
        a, b = x + 1, 3 * x + 9
        return answer > 0 and a % answer == b % answer == 0 and math.gcd(a // answer, b // answer) == 1
    if family == "mod":
        result = 1
        for _ in range(5):
            result = result * (x + 2) % 97
        return answer == result
    if family == "boolean_repair":
        if not 0 <= answer < 16 or not repair_goal(x, answer):
            return False
        start = x & 15
        score = ((start ^ answer).bit_count(), answer)
        return all(score <= ((start ^ m).bit_count(), m) for m in range(16) if repair_goal(x, m))
    if family == "shortest_path":
        a, b, c, d, direct = path_weights(x)
        paths = (a + b, c + d, direct)
        return answer in paths and all(answer <= p for p in paths)
    return answer >= 0 and 2 * answer == x * (x + 1)


def make_claim(author, task, *, deps=(), answer=None, visibility="public"):
    answer = solve(task) if answer is None else answer
    return {
        "v": 1, "kind": "claim", "author": author, "task": task, "answer": answer,
        "deps": list(deps), "artifact": digest([task, answer]), "visibility": visibility,
    }


def make_revoke(author, target):
    return {"v": 1, "kind": "revoke", "author": author, "target": target, "visibility": "public"}


class Store:
    """Local source of authority for reads; Cairn is a projection, never the admission gate."""

    def __init__(
        self,
        authenticate,
        path=":memory:",
        *,
        max_claims=DEFAULT_MAX_CLAIMS,
        max_revocations=DEFAULT_MAX_REVOCATIONS,
        max_total_bytes=DEFAULT_MAX_TOTAL_BYTES,
        max_retries=DEFAULT_MAX_RETRIES,
        retry_delay_s=0.005,
    ):
        if type(max_claims) is not int or max_claims < 1:
            raise ValueError("invalid max_claims")
        if type(max_revocations) is not int or max_revocations < 1:
            raise ValueError("invalid max_revocations")
        if type(max_total_bytes) is not int or max_total_bytes < 1:
            raise ValueError("invalid max_total_bytes")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("invalid max_retries")
        self.authenticate = authenticate
        self.max_claims = max_claims
        self.max_revocations = max_revocations
        self.max_total_bytes = max_total_bytes
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self.denial_counts = defaultdict(int)
        self.db = sqlite3.connect(path, timeout=5.0)
        if str(path) != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS claims(id TEXT PRIMARY KEY, body TEXT, task TEXT);
            CREATE INDEX IF NOT EXISTS by_task ON claims(task);
            CREATE TABLE IF NOT EXISTS revocations(target TEXT, author TEXT, PRIMARY KEY(target, author));
        """)

    def close(self):
        self.db.close()

    def _deny(self, reason, status="denied"):
        self.denial_counts[reason] += 1
        return status

    def _run_db(self, fn, *, write=False):
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                if write:
                    with self.db:
                        return fn()
                return fn()
            except sqlite3.OperationalError as exc:
                last_err = exc
                if attempt < self.max_retries and self.retry_delay_s > 0:
                    time.sleep(self.retry_delay_s)
        self.denial_counts["retry_exhausted"] += 1
        raise sqlite3.OperationalError(f"retries exhausted: {last_err}")

    def storage_usage(self):
        claim_count, claim_bytes = self._run_db(
            lambda: self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(body AS BLOB))), 0) FROM claims"
            ).fetchone()
        )
        rev_count = self._run_db(lambda: self.db.execute("SELECT COUNT(*) FROM revocations").fetchone()[0])
        return {"claims": claim_count, "revocations": rev_count, "claim_bytes": claim_bytes}

    def _body(self, event_id):
        row = self.db.execute("SELECT body FROM claims WHERE id=?", (event_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def active(self, event_id):
        seen = set()
        path = set()

        def walk(item):
            if item in path or len(path) >= 32:
                return False
            if item in seen:
                return True
            if len(seen) + len(path) >= MAX_ANCESTRY:
                return False
            body = self._body(item)
            if body is None:
                return False
            if self.db.execute(
                "SELECT 1 FROM revocations WHERE target=? AND author=?", (item, body["author"])
            ).fetchone():
                return False
            path.add(item)
            ok = all(walk(dep) for dep in body["deps"])
            path.remove(item)
            if ok:
                seen.add(item)
            return ok

        return walk(event_id)

    def read(self, event_id):
        return self._body(event_id) if self.active(event_id) else None

    def ingest(self, event):
        try:
            if not isinstance(event, dict):
                return self._deny("malformed")
            _check_depth(event)
            if len(canonical(event)) > MAX_BYTES:
                return self._deny("oversized")
            body = self.authenticate(event)
            if not isinstance(body, dict):
                return self._deny("auth_failed")
            _check_depth(body)
            if body.get("visibility") != "public":
                return self._deny("non_public")
            if type(body.get("v")) is not int or body["v"] != 1:
                return self._deny("invalid_schema")
            author = body.get("author")
            if not isinstance(author, str) or not 1 <= len(author) <= 64:
                return self._deny("invalid_schema")
            common = {"v", "kind", "author", "visibility"}
            if body.get("kind") == "revoke":
                if set(body) != common | {"target"} or not is_hex(body["target"]):
                    return self._deny("invalid_schema")
                exists = self._run_db(
                    lambda: self.db.execute(
                        "SELECT 1 FROM revocations WHERE target=? AND author=?", (body["target"], author)
                    ).fetchone()
                )
                if not exists:
                    rev_count = self._run_db(
                        lambda: self.db.execute("SELECT COUNT(*) FROM revocations").fetchone()[0]
                    )
                    if rev_count >= self.max_revocations:
                        return self._deny("quota_revocations", "overloaded")
                self._run_db(
                    lambda: self.db.execute(
                        "INSERT OR IGNORE INTO revocations VALUES (?,?)", (body["target"], author)
                    ),
                    write=True,
                )
                return "revoked"
            if body.get("kind") != "claim" or set(body) != common | {"task", "answer", "deps", "artifact"}:
                return self._deny("invalid_schema")
            deps = body["deps"]
            if not isinstance(deps, list) or len(deps) > MAX_DEPS or not all(is_hex(d) for d in deps):
                return self._deny("invalid_deps")
            if len(set(deps)) != len(deps):
                return self._deny("duplicate_deps")
            if body["artifact"] != digest([body["task"], body["answer"]]):
                return self._deny("invalid_artifact")
            if not verify(body["task"], body["answer"]):
                return self._deny("invalid_evidence", "invalid_evidence")
            item = digest(body)
            encoded_body = canonical(body).decode()
            exists = self._run_db(
                lambda: self.db.execute("SELECT 1 FROM claims WHERE id=?", (item,)).fetchone()
            )
            if not exists:
                usage = self.storage_usage()
                if usage["claims"] >= self.max_claims:
                    return self._deny("quota_claims", "overloaded")
                if usage["claim_bytes"] + len(encoded_body.encode("utf-8")) > self.max_total_bytes:
                    return self._deny("quota_bytes", "overloaded")
            self._run_db(
                lambda: self.db.execute(
                    "INSERT OR IGNORE INTO claims VALUES (?,?,?)", (item, encoded_body, body["task"])
                ),
                write=True,
            )
            return "admitted" if self.active(item) else "inactive"
        except sqlite3.OperationalError:
            return self._deny("overloaded", "overloaded")
        except (TypeError, ValueError, KeyError, UnicodeError, RecursionError):
            return self._deny("malformed")

    def lookup(self, task):
        for (item,) in self.db.execute("SELECT id FROM claims WHERE task=? ORDER BY id", (task,)):
            body = self.read(item)
            if body is not None:
                return item, body["answer"]
        return None


class CairnProjection:
    """MCP request planner: client must execute and acknowledge requests separately."""

    def __init__(self, store):
        self.store = store
        self.refs = {}

    def remember(self, item):
        body = self.store.read(item)
        if body is None or item in self.refs:
            return None
        content = f"Verified mesh fixture {item}: {body['task']} = {body['answer']}; artifact {body['artifact']}"
        return {"name": "remember_memory", "arguments": {"content": content, "kind": "fact"}}

    def acknowledge(self, item, memory_id, revision):
        if self.store.read(item) is None or not isinstance(memory_id, str) or type(revision) is not int:
            raise ValueError("invalid projection acknowledgement")
        if not memory_id or revision < 1:
            raise ValueError("invalid projection acknowledgement")
        self.refs[item] = (memory_id, revision)

    def forget_requests(self):
        return [
            {"name": "forget_memory", "arguments": {"memoryId": mid, "expectedRevision": rev}}
            for item, (mid, rev) in sorted(self.refs.items()) if self.store.read(item) is None
        ]

    def read(self, item):
        return self.store.read(item)


def parse_cairn_envelope(response):
    """Unwrap Cairn 0.3.11 standalone MCP JSON envelope ({ok, value: {memory: {id, revision}}, ...})."""
    if not isinstance(response, dict) or response.get("ok") is not True:
        raise ValueError("cairn response not ok")
    value = response.get("value")
    if not isinstance(value, dict):
        raise ValueError("missing cairn value envelope")
    memory = value.get("memory")
    if not isinstance(memory, dict):
        raise ValueError("missing cairn memory object")
    memory_id = memory.get("id") or memory.get("memoryId")
    revision = memory.get("revision")
    if not isinstance(memory_id, str) or not memory_id or type(revision) is not int or revision < 1:
        raise ValueError("invalid cairn memory reference")
    return memory_id, revision


class DurableCairnProjection:
    """Transactional SQLite projection mapping, outbox, and reconciliation over Store authority gate."""

    def __init__(self, store, path=None, *, max_outbox=1000):
        if type(max_outbox) is not int or max_outbox < 1:
            raise ValueError("invalid max_outbox")
        self.store = store
        self.max_outbox = max_outbox
        self._owns_db = path is not None
        self.db = sqlite3.connect(path, timeout=5.0) if path is not None else store.db
        if self._owns_db and str(path) != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS projection_refs(
                claim_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                content TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS projection_outbox(
                op_id TEXT PRIMARY KEY,
                claim_id TEXT NOT NULL,
                action TEXT NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                memory_id TEXT,
                revision INTEGER
            );
        """)

    def close(self):
        if self._owns_db:
            self.db.close()

    def _content_for(self, item, body):
        return f"Verified mesh fixture {item}: {body['task']} = {body['answer']}; artifact {body['artifact']}"

    def _check_outbox_quota(self, op_id):
        exists = self.db.execute("SELECT 1 FROM projection_outbox WHERE op_id=?", (op_id,)).fetchone()
        if exists:
            return
        pending = self.db.execute(
            "SELECT COUNT(*) FROM projection_outbox WHERE status!='acked' AND action!='forget_memory'"
        ).fetchone()[0]
        if pending >= self.max_outbox:
            raise RuntimeError("outbox_quota_exceeded")

    def plan_remember(self, item):
        body = self.store.read(item)
        if body is None:
            return None
        row = self.db.execute(
            "SELECT status FROM projection_refs WHERE claim_id=?", (item,)
        ).fetchone()
        if row and row[0] == "active":
            return None
        content = self._content_for(item, body)
        if len(content) > 600:
            raise ValueError("exceeds Cairn 600-unit content bound")
        req = {"name": "remember_memory", "arguments": {"content": content, "kind": "fact"}}
        op_id = digest(["remember", item, content])
        self._check_outbox_quota(op_id)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO projection_outbox(op_id, claim_id, action, payload, status) VALUES (?,?,?,?,?)",
                (op_id, item, "remember_memory", canonical(req).decode(), "pending"),
            )
        return op_id, req

    def plan_correct(self, item, new_content):
        body = self.store.read(item)
        if body is None:
            return None
        ref = self.db.execute(
            "SELECT memory_id, revision, status FROM projection_refs WHERE claim_id=?", (item,)
        ).fetchone()
        if not ref or ref[2] != "active":
            return None
        if not isinstance(new_content, str) or not 1 <= len(new_content) <= 600:
            raise ValueError("invalid correction content")
        req = {
            "name": "correct_memory",
            "arguments": {"memoryId": ref[0], "expectedRevision": ref[1], "content": new_content, "kind": "fact"},
        }
        op_id = digest(["correct", item, ref[0], ref[1], new_content])
        self._check_outbox_quota(op_id)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO projection_outbox"
                "(op_id, claim_id, action, payload, status, memory_id, revision) "
                "VALUES (?,?,?,?,?,?,?)",
                (op_id, item, "correct_memory", canonical(req).decode(), "pending", ref[0], ref[1]),
            )
        return op_id, req

    def plan_forgets(self):
        planned = []
        rows = self.db.execute(
            "SELECT claim_id, memory_id, revision FROM projection_refs "
            "WHERE status IN ('active', 'pending_forget') ORDER BY claim_id"
        ).fetchall()
        for claim_id, memory_id, revision in rows:
            if self.store.read(claim_id) is None:
                req = {"name": "forget_memory", "arguments": {"memoryId": memory_id, "expectedRevision": revision}}
                op_id = digest(["forget", claim_id, memory_id, revision])
                with self.db:
                    self.db.execute(
                        "INSERT OR IGNORE INTO projection_outbox"
                        "(op_id, claim_id, action, payload, status, memory_id, revision) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (op_id, claim_id, "forget_memory", canonical(req).decode(), "pending", memory_id, revision),
                    )
                planned.append((op_id, req))
        return planned

    def mark_in_flight(self, op_id):
        with self.db:
            self.db.execute(
                "UPDATE projection_outbox SET status='in_flight', attempts=attempts+1 "
                "WHERE op_id=? AND status!='acked'",
                (op_id,),
            )

    def acknowledge(self, op_id, memory_id, revision, *, enqueue_forget_if_revoked=False):
        if not isinstance(memory_id, str) or not memory_id or type(revision) is not int or revision < 1:
            raise ValueError("invalid projection acknowledgement")
        row = self.db.execute(
            "SELECT claim_id, action, payload FROM projection_outbox WHERE op_id=?", (op_id,)
        ).fetchone()
        if row is None:
            raise ValueError("unknown outbox op_id")
        claim_id, action, payload = row
        args = json.loads(payload)["arguments"]
        with self.db:
            if action in ("remember_memory", "correct_memory"):
                if self.store.read(claim_id) is None:
                    if not enqueue_forget_if_revoked:
                        raise ValueError("cannot acknowledge active ref for inactive claim")
                    # Revocation arrived during acknowledgement: bind as pending_forget and enqueue CAS forget!
                    self.db.execute(
                        "INSERT OR REPLACE INTO projection_refs(claim_id, memory_id, revision, content, status) "
                        "VALUES (?,?,?,?,?)",
                        (claim_id, memory_id, revision, args["content"], "pending_forget"),
                    )
                    self.db.execute(
                        "UPDATE projection_outbox SET status='acked', memory_id=?, revision=? WHERE op_id=?",
                        (memory_id, revision, op_id),
                    )
                    forget_req = {
                        "name": "forget_memory",
                        "arguments": {"memoryId": memory_id, "expectedRevision": revision},
                    }
                    f_op_id = digest(["forget", claim_id, memory_id, revision])
                    self.db.execute(
                        "INSERT OR IGNORE INTO projection_outbox"
                        "(op_id, claim_id, action, payload, status, memory_id, revision) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (f_op_id, claim_id, "forget_memory", canonical(forget_req).decode(), "pending",
                         memory_id, revision),
                    )
                    return f_op_id
                self.db.execute(
                    "INSERT OR REPLACE INTO projection_refs(claim_id, memory_id, revision, content, status) "
                    "VALUES (?,?,?,?,?)",
                    (claim_id, memory_id, revision, args["content"], "active"),
                )
            elif action == "forget_memory":
                self.db.execute(
                    "UPDATE projection_refs SET revision=?, status='forgotten' WHERE claim_id=?",
                    (revision, claim_id),
                )
            self.db.execute(
                "UPDATE projection_outbox SET status='acked', memory_id=?, revision=? WHERE op_id=?",
                (memory_id, revision, op_id),
            )
        return None

    def reconcile_in_flight(self, remote_active_memories):
        """Idempotently reconcile ops crashed between remote commit and local acknowledgement.

        Uses exact content matching (never ambiguous substring matching) and handles
        remember_memory, correct_memory, forget_memory, plus revocation-during-ack.
        """
        reconciled = []
        rows = self.db.execute(
            "SELECT op_id, claim_id, action, payload FROM projection_outbox WHERE status='in_flight' ORDER BY op_id"
        ).fetchall()
        for op_id, _claim_id, action, payload in rows:
            args = json.loads(payload)["arguments"]
            if action == "remember_memory":
                expected_content = args["content"]
                match = next(
                    (m for m in remote_active_memories if m.get("content") == expected_content),
                    None,
                )
                if match is not None:
                    mid = match.get("id") or match.get("memoryId")
                    rev = match.get("revision")
                    if isinstance(mid, str) and type(rev) is int:
                        self.acknowledge(op_id, mid, rev, enqueue_forget_if_revoked=True)
                        reconciled.append(op_id)
            elif action == "correct_memory":
                match = next(
                    (
                        m
                        for m in remote_active_memories
                        if (m.get("id") or m.get("memoryId")) == args["memoryId"]
                        and m.get("content") == args["content"]
                        and type(m.get("revision")) is int
                        and m["revision"] > args["expectedRevision"]
                    ),
                    None,
                )
                if match is not None:
                    self.acknowledge(op_id, args["memoryId"], match["revision"], enqueue_forget_if_revoked=True)
                    reconciled.append(op_id)
            elif action == "forget_memory":
                still_active = any(
                    (m.get("id") or m.get("memoryId")) == args["memoryId"] for m in remote_active_memories
                )
                if not still_active:
                    self.acknowledge(op_id, args["memoryId"], args["expectedRevision"] + 1)
                    reconciled.append(op_id)
        return reconciled

    def reconcile_paginated(self, list_page_fn, detail_fn, *, page_limit=20, max_pages=100):
        """Walk all pages until exhausted, fetch exact content via detail_fn, and reconcile."""
        cursor = None
        collected = []
        pages = 0
        while pages < max_pages:
            pages += 1
            page = list_page_fn(cursor=cursor, limit=page_limit)
            val = page.get("value", page)
            memories = val.get("memories", [])
            for item in memories:
                mid = item.get("id") or item.get("memoryId")
                if not mid:
                    continue
                if "content" in item and isinstance(item["content"], str):
                    collected.append(item)
                else:
                    detail = detail_fn(mid)
                    dval = detail.get("value", detail)
                    dmem = dval.get("memory", dval)
                    collected.append(
                        {
                            "id": mid,
                            "revision": dmem.get("revision", item.get("revision")),
                            "content": dmem.get("content"),
                        }
                    )
            cursor = val.get("nextCursor")
            if val.get("exhausted") or not cursor:
                break
        else:
            raise RuntimeError("pagination_not_exhausted")
        return self.reconcile_in_flight(collected), len(collected), pages

    def read(self, item):
        """All trusted reads pass strictly through the Store authority gate."""
        return self.store.read(item)


class BudgetLedger:
    """Simulated BitAgent budget and bounty; no money, private keys or network operations."""

    def __init__(self, cap):
        if type(cap) is not int or cap < 0:
            raise ValueError("invalid cap")
        self.cap = cap
        self.spent = 0
        self.settled = set()

    def debit(self, cost):
        if type(cost) is not int or cost < 0 or self.spent + cost > self.cap:
            return False
        self.spent += cost
        return True

    def settle(self, job, task, store, item, cost):
        body = store.read(item)
        if job in self.settled or body is None or body["task"] != task or not self.debit(cost):
            return False
        self.settled.add(job)
        return True


def schedule(seed, split, count):
    if split not in ("train", "dev", "test"):
        raise ValueError("split")
    offset = {"train": 0, "dev": 10000, "test": 20000}[split]
    rng = random.Random(seed)
    return [
        (str(rng.randrange(8)), f"{rng.choice(FAMILIES)}:{offset + rng.randrange(16)}",
         rng.choice((4, 8, 12, 20)), rng.randrange(4))
        for _ in range(count)
    ]


def options(local, remote, cap, cold_cost):
    """Environment-owned counterfactual reward for every action. Synthetic costs, not CPU seconds."""
    fetch_ok = remote or cap >= 4 + cold_cost
    return {
        "local": (local and cap >= 1, 1 if local and cap >= 1 else 0),
        "fetch": (fetch_ok and cap >= 4, 4 + (cold_cost if not remote and cap >= 4 + cold_cost else 0)
                  if cap >= 4 else 0),
        "cold": (cap >= cold_cost, cold_cost if cap >= cold_cost else 0),
        "abstain": (False, 0),
    }


def utility(outcome):
    correct, cost = outcome
    return 20 * int(correct) - cost


def feature(local, hint, cap, cold_cost):
    return (int(local), int(hint), cap, cold_cost)


def fit(rows):
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in rows:
        if row["split"] != "train":
            raise ValueError("training custody violation")
        for action, score in row["utilities"].items():
            cell = totals[tuple(row["features"])][action]
            cell[0] += score
            cell[1] += 1
    return {
        key: max(ACTIONS, key=lambda a: actions[a][0] / actions[a][1])
        for key, actions in totals.items()
    }


def choose(arm, local, hint, cap, cold_cost, policy):
    if arm == "cold":
        return "cold"
    if local:
        return "local"
    if arm == "local":
        return "cold"
    if arm == "mesh":
        return "fetch"
    if arm == "learned":
        return policy.get(feature(local, hint, cap, cold_cost), "cold" if cap >= cold_cost else "fetch")
    # Adaptive policy uses only advertised availability and remaining budget.
    return "fetch" if hint or cap < cold_cost else "cold"


def campaign(seed, split, count, arm, policy=None, collect=False, audit=None):
    policy = {} if policy is None else policy
    rng = random.Random(seed)
    keys = {str(i): rng.randbytes(32) for i in range(8)}
    nodes = {a: Store(fixture_auth(keys)) for a in keys}
    relay = {}
    stats = dict(correct=0, abstained=0, spend=0, cold_calls=0, fetches=0, local_hits=0,
                 relay_bytes=0, verification_calls=0, utility=0)
    rows = []
    try:
        for index, (author, task, cap, noise) in enumerate(schedule(seed, split, count)):
            node = nodes[author]
            ledger = BudgetLedger(cap)
            local = node.lookup(task) is not None
            remote = task in relay
            hint = remote if noise else not remote
            cold_cost = 8 + 4 * (parse_task(task)[1] % 2)
            outcomes = options(local, remote, cap, cold_cost)
            if collect:
                rows.append({"split": split, "root": task, "episode": index,
                             "features": list(feature(local, hint, cap, cold_cost)),
                             "utilities": {a: utility(v) for a, v in outcomes.items()}})
            action = choose(arm, local, hint, cap, cold_cost, policy)
            correct = False
            if action == "local" and local and ledger.debit(1):
                correct = True
                stats["local_hits"] += 1
            if action == "fetch" and ledger.debit(4):
                stats["fetches"] += 1
                if remote:
                    event = relay[task]
                    stats["relay_bytes"] += len(canonical(event))
                    stats["verification_calls"] += 1
                    correct = node.ingest(event) == "admitted"
            if not correct and action in ("fetch", "cold") and ledger.debit(cold_cost):
                stats["cold_calls"] += 1
                event = sign(make_claim(author, task), keys[author])
                stats["verification_calls"] += 1
                correct = node.ingest(event) == "admitted"
                if correct and arm not in ("cold", "local"):
                    relay[task] = event
            if correct != outcomes[action][0] or ledger.spent != outcomes[action][1]:
                raise AssertionError("counterfactual accounting mismatch")
            stats["correct"] += int(correct)
            stats["abstained"] += int(not correct)
            stats["spend"] += ledger.spent
            stats["utility"] += utility((correct, ledger.spent))
            if audit is not None:
                audit.append({
                    "split": split, "episode": index, "root": task, "node": author, "arm": arm,
                    "action": action, "cap": cap, "spend": ledger.spent, "verified": correct,
                })
        return stats, rows
    finally:
        for node in nodes.values():
            node.close()


def run(seed=20261201, tasks=256, audit=None):
    if not 1 <= tasks <= 4096:
        raise ValueError("task count")
    _, train = campaign(seed, "train", tasks * 2, "adaptive", collect=True)
    learned = fit(train)
    results = {}
    for offset, split in enumerate(("dev", "test"), start=1):
        results[split] = {
            arm: campaign(seed + offset, split, tasks, arm, learned, audit=audit)[0]
            for arm in ("cold", "local", "mesh", "adaptive", "learned")
        }
    return {"seed": seed, "tasks_per_arm": tasks, "cost_model": "synthetic-v1",
            "training_rows": len(train), "policy_cells": len(learned), "results": results}, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--tasks", type=int, default=256)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    audit = []
    summary, rows = run(args.seed, args.tasks, audit=audit)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.out / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        (args.out / "eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in audit), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
