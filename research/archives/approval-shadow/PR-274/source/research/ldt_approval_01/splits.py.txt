"""Assign whole connected session/cwd groups to time periods and quarantine repeated action families."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import orjson
from custody import digest, ro
from trajectory import token


def stream(run):
    with (run / "rows.jsonl").open("rb") as src:
        for line in src:
            yield orjson.loads(line)


def project_links(vault):
    def path_key(path):
        path = str(path or "").replace(chr(92), "/").rstrip("/")
        return token(path.casefold() if len(path) > 1 and path[1] == ":" else path)

    for meta in json.loads((vault / "manifest.json").read_bytes()):
        if "sha" not in meta:
            continue
        path = vault / "objects" / meta["sha"]
        if meta["kind"] == "desktop_sessions":
            record = orjson.loads(path.read_bytes())
            for anchor in record.get("gitAnchors") or []:
                if record.get("cwd") and anchor.get("commonDir"):
                    yield path_key(record["cwd"]), path_key(anchor["commonDir"])
        if meta["kind"] == "state" and meta["name"] == "state_5.sqlite":
            with closing(ro(path)) as db:
                for cwd, origin, project in db.execute("select cwd,git_origin_url,project_id from threads"):
                    if cwd and origin:
                        yield path_key(cwd), token(["origin", origin.casefold().removesuffix(".git")])
                    if cwd and project:
                        yield path_key(cwd), token(["project", project])


def make(run, dev, confirm, vault):
    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    windows = defaultdict(set)
    receipt = json.loads((run / "inventory.json").read_bytes())
    if digest(run / "session-bounds.json") != receipt["session_bounds_sha256"]:
        raise ValueError("session boundary digest mismatch")
    bounds = json.loads((run / "session-bounds.json").read_bytes())
    for agent, data in bounds.items():
        for sid, interval in data.items():
            for day in interval:
                windows[agent, sid].add("train" if day < dev else "dev" if day < confirm else "confirm")
    for left, right in project_links(vault):
        parents[root(left)] = root(right)
    owners = {}
    for r in stream(run):
        sid = (r["agent"], r["session"])
        parents[root(sid)] = root(r["project"])
        event = (r["agent"], r["event"])
        if event in owners:
            parents[root(sid)] = root(owners[event])
        owners[event] = sid
        windows[sid].add("train" if r["time"] < dev else "dev" if r["time"] < confirm else "confirm")
    grouped = defaultdict(set)
    for sid, periods in windows.items():
        grouped[root(sid)].update(periods)
    membership = {
        sid: next(iter(grouped[root(sid)])) if len(grouped[root(sid)]) == 1 else "quarantine" for sid in windows
    }
    families = defaultdict(set)
    for r in stream(run):
        split = membership[r["agent"], r["session"]]
        if split != "quarantine":
            families[r["action_family"]].add(split)
    seen = set()
    stats, gold = Counter(), Counter()
    with (run / "split.jsonl").open("xb") as out:
        for r in stream(run):
            sid = (r["agent"], r["session"])
            split = membership[sid]
            fam = r["action_family"]
            eligible = (
                split != "quarantine"
                and len(families[fam]) == 1
                and fam not in seen
                and r["pre"].get("availability") != "completion_only"
                and r["project"] != token("")
            )
            if eligible:
                seen.add(fam)
            stats[split + ("_eligible" if eligible else "_excluded")] += 1
            if r["post"]["tier"] == "Gold":
                gold[split + ("_eligible" if eligible else "_excluded")] += 1
            out.write(orjson.dumps([*sid, r["event"], split, eligible]) + b"\n")
    return {
        "dev_from": dev,
        "confirm_from": confirm,
        "unit": "session, cwd, repository hints and shared event IDs",
        "sessions": Counter(membership.values()),
        "rows": stats,
        "gold": gold,
        "manifest_sha256": digest(run / "split.jsonl"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("vault", type=Path)
    p.add_argument("--dev", default="2026-10-25")
    p.add_argument("--confirm", default="2026-11-15")
    a = p.parse_args()
    print(json.dumps(make(a.run, a.dev, a.confirm, a.vault), indent=2))
