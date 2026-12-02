"""Independently replay scoped Claude and IDE decisions from local content-addressed objects."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import orjson
from custody import digest, ro
from ide import Step


def check(condition):
    if not condition:
        raise ValueError("evidence verification failed")


def verify(vault, run):
    report = json.loads((run / "inventory.json").read_bytes())
    check(digest(vault / "manifest.json") == report["manifest_sha256"])
    check(digest(run / "rows.jsonl") == report["dataset_sha256"])
    sources = {x["sha"]: x["kind"] for x in json.loads((vault / "manifest.json").read_bytes()) if "sha" in x}
    requests = defaultdict(list)
    unique = set()
    sessions, projects, counts = set(), set(), Counter()
    with (run / "rows.jsonl").open("rb") as rows:
        for line in rows:
            row = orjson.loads(line)
            p = row["post"]
            if p["tier"] != "Gold":
                continue
            sha, start = row["proposal"]
            endsha, end = p["evidence"]
            key = row["agent"], row["session"], row["event"]
            check(key not in unique and sha == endsha and sources.get(sha) == row["agent"])
            check((row["agent"] == "claude" and start < end) or (row["agent"] == "antigravity" and start == end))
            unique.add(key)
            requests[sha].append((start, end, row))
    for sha, checks in requests.items():
        file = vault / "objects" / sha
        check(digest(file) == sha)
        if sources[sha] == "antigravity":
            with closing(ro(file)) as db:
                identities = db.execute("select trajectory_id,source from trajectory_meta").fetchall()
                check(db.execute("pragma user_version").fetchone() == (1,))
                for idx, _, row in checks:
                    sid = row["session"]
                    check(identities == [(sid, 1)])
                    raw, typ, fmt = db.execute(
                        "select step_payload,step_type,step_format from steps where idx=?", (idx,)
                    ).fetchone()
                    step = Step.FromString(raw)
                    check(fmt == 0 and typ == step.kind == 132 and len(step.interactions) == 1)
                    pair = step.interactions[0]
                    answer = pair.response
                    check(pair.request.permission.HasField("resource") and answer.HasField("permission"))
                    check(step.meta.origin.trajectory == answer.trajectory == sid)
                    check(step.meta.origin.index == answer.index == idx and not answer.timed_out)
                    check(step.meta.tool.id == row["event"] and bool(step.meta.tool.name))
                    resolution = answer.permission
                    check(not resolution.edited_target)
                    scope = {1: "once", 2: "session", 3: "workspace", 4: "global", 5: "project"}[resolution.scope]
                    check(row["post"]["scope"] == scope)
                    check(row["post"]["decision"] == ("ALLOW" if resolution.allow else "DENY"))
                    counts[scope] += 1
                    sessions.add(sid)
                    projects.add(row["project"])
            continue
        wanted = {i for start, end, _ in checks for i in (start, end)}
        with file.open("rb") as stream:
            evidence = {i: orjson.loads(line) for i, line in enumerate(stream, 1) if i in wanted}
        for start, end, row in checks:
            a, b = evidence[start], evidence[end]
            check(a["type"] == a["message"]["role"] == "assistant")
            check(b["type"] == b["message"]["role"] == "user")
            check(a["sessionId"] == b["sessionId"] == row["session"])
            check(a["uuid"] == b["sourceToolAssistantUUID"] and a["timestamp"] <= b["timestamp"])
            calls = [x for x in a["message"]["content"] if x["type"] == "tool_use" and x["id"] == row["event"]]
            results = [x for x in b["message"]["content"] if x["type"] == "tool_result"]
            check(len(calls) == len(results) == 1 and results[0]["tool_use_id"] == row["event"])
            d = b["permissionDecision"]
            check(b["entrypoint"] == "claude-desktop" and b["version"] in ("2.1.308", "2.1.309", "2.1.331"))
            check(d["decision"] == "accept" and d["source"] in ("user_permanent", "user_temporary"))
            check(d.get("reasonType") is None and d.get("ruleSource") is None)
            check(d["grantScope"] in ("once", "session") and d["grantScope"] == row["post"]["scope"])
            check(row["post"]["decision"] == "ALLOW" and row["time"] == a["timestamp"])
            counts[d["grantScope"]] += 1
            sessions.add(row["session"])
            projects.add(row["project"])
    check(sum(counts.values()) == sum(c.get("Gold", 0) for c in report["tiers"].values()))
    return {"gold": sum(counts.values()), "scopes": counts, "sessions": len(sessions), "cwd_groups": len(projects)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("vault", type=Path)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.vault, args.run), sort_keys=True))
