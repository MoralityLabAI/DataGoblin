"""Offline research mesh. HMAC identities are simulation-only, not Nostr keys."""
import hashlib
import hmac
import json
import random
import sqlite3


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sign(body, key):
    return {"body": body, "id": digest(body), "sig": hmac.new(key, canonical(body), "sha256").hexdigest()}


class Node:
    def __init__(self, keys, path=":memory:"):
        self.keys = keys
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS claims(id TEXT PRIMARY KEY, body TEXT);
            CREATE TABLE IF NOT EXISTS revoked(id TEXT PRIMARY KEY, author TEXT);
        """)

    def active(self, event_id, seen=None):
        seen = set() if seen is None else seen
        if event_id in seen:
            return False
        row = self.db.execute("SELECT body FROM claims WHERE id=?", (event_id,)).fetchone()
        if not row:
            return False
        body = json.loads(row[0])
        if self.db.execute("SELECT 1 FROM revoked WHERE id=? AND author=?", (event_id, body["author"])).fetchone():
            return False
        return all(self.active(dep, seen | {event_id}) for dep in body["deps"])

    def ingest(self, event):
        body = event["body"]
        key = self.keys.get(body.get("author"))
        if key is None or sign(body, key) != event or body.get("visibility") != "public":
            return "denied"
        if body.get("kind") == "revoke":
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO revoked VALUES (?,?)", (body["target"], body["author"]))
            return "revoked"
        if body.get("kind") != "claim":
            return "denied"
        x = body.get("x")
        if type(x) is not int or body.get("answer") != x * x:
            return "invalid_evidence"
        deps = body.get("deps")
        if not isinstance(deps, list) or not all(isinstance(d, str) and self.active(d) for d in deps):
            return "missing_dependency"
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO claims VALUES (?,?)", (event["id"], canonical(body).decode()))
        return "admitted" if self.active(event["id"]) else "inactive"

    def lookup(self, x):
        for event_id, raw in self.db.execute("SELECT id,body FROM claims ORDER BY id"):
            body = json.loads(raw)
            if body["x"] == x and self.active(event_id):
                return body["answer"]
        return None


def claim(author, x, key, *, deps=(), answer=None, visibility="public"):
    return sign({"kind": "claim", "author": author, "x": x, "answer": x*x if answer is None else answer,
                 "deps": list(deps), "visibility": visibility}, key)


def run(seed=20261201, tasks=256):
    rng = random.Random(seed)
    keys = {str(i): rng.randbytes(32) for i in range(8)}
    schedule = [(str(rng.randrange(8)), rng.randrange(64)) for _ in range(tasks)]
    results = {}
    for arm in ("cold", "local", "mesh"):
        nodes = {a: Node(keys) for a in keys}
        calls = hits = messages = correct = 0
        for a, x in schedule:
            node = nodes[a]
            y = None if arm == "cold" else node.lookup(x)
            if y is None:
                calls += 1
                y = x*x
                event = claim(a, x, keys[a])
                node.ingest(event)
                if arm == "mesh":
                    for peer in nodes:
                        if peer != a:
                            nodes[peer].ingest(event)
                            messages += 1
            else:
                hits += 1
            correct += y == x*x
        results[arm] = dict(tasks=tasks, correct=correct, oracle_calls=calls, hits=hits, relay_messages=messages)
        for node in nodes.values():
            node.db.close()
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
