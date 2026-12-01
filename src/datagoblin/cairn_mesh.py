"""Offline research mesh with explicitly separated fixture and Nostr authentication."""

import argparse
import hashlib
import hmac
import json
import math
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

MAX_BYTES = 4096
MAX_DEPS = 8
MAX_ANCESTRY = 128
FAMILIES = ("square", "gcd", "mod", "triangular", "boolean_repair", "shortest_path")
ACTIONS = ("local", "fetch", "cold", "abstain")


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
        if not isinstance(event, dict) or set(event) != fields or len(canonical(event)) > MAX_BYTES:
            return None
        if not (is_hex(event["id"]) and is_hex(event["pubkey"]) and is_hex(event["sig"], 128)):
            return None
        if type(event["created_at"]) is not int or not 0 <= event["created_at"] < 2**63:
            return None
        if type(event["kind"]) is not int or event["kind"] != kind or event["tags"] != []:
            return None
        if not isinstance(event["content"], str):
            return None
        wire = [0, event["pubkey"], event["created_at"], kind, [], event["content"]]
        encoded = json.dumps(wire, separators=(",", ":"), ensure_ascii=False).encode()
        if hashlib.sha256(encoded).hexdigest() != event["id"]:
            return None
        body = json.loads(event["content"])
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

    def __init__(self, authenticate, path=":memory:"):
        self.authenticate = authenticate
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS claims(id TEXT PRIMARY KEY, body TEXT, task TEXT);
            CREATE INDEX IF NOT EXISTS by_task ON claims(task);
            CREATE TABLE IF NOT EXISTS revocations(target TEXT, author TEXT, PRIMARY KEY(target, author));
        """)

    def close(self):
        self.db.close()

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
            if not isinstance(event, dict) or len(canonical(event)) > MAX_BYTES:
                return "denied"
            body = self.authenticate(event)
            if not isinstance(body, dict) or body.get("visibility") != "public":
                return "denied"
            if type(body.get("v")) is not int or body["v"] != 1:
                return "denied"
            author = body.get("author")
            if not isinstance(author, str) or not 1 <= len(author) <= 64:
                return "denied"
            common = {"v", "kind", "author", "visibility"}
            if body.get("kind") == "revoke":
                if set(body) != common | {"target"} or not is_hex(body["target"]):
                    return "denied"
                with self.db:
                    self.db.execute("INSERT OR IGNORE INTO revocations VALUES (?,?)", (body["target"], author))
                return "revoked"
            if body.get("kind") != "claim" or set(body) != common | {"task", "answer", "deps", "artifact"}:
                return "denied"
            deps = body["deps"]
            if not isinstance(deps, list) or len(deps) > MAX_DEPS or not all(is_hex(d) for d in deps):
                return "denied"
            if len(set(deps)) != len(deps) or body["artifact"] != digest([body["task"], body["answer"]]):
                return "denied"
            if not verify(body["task"], body["answer"]):
                return "invalid_evidence"
            item = digest(body)
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO claims VALUES (?,?,?)", (item, canonical(body).decode(), body["task"])
                )
            return "admitted" if self.active(item) else "inactive"
        except (TypeError, ValueError, KeyError, UnicodeError, RecursionError):
            return "denied"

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
