"""Extract into a new private run directory. Print aggregate counts only."""

import argparse
import io
import json
import re
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import orjson
import zstandard
from custody import digest, ro
from ide import trajectories
from trajectory import claude_decision, proposal, token


class SessionBounds(dict):
    def add(self, session, stamp):
        day = str(stamp)[:10]
        if re.fullmatch(r"\d{4}-\d\d-\d\d", day):
            lo, hi = self.get(session, (day, day))
            self[session] = (min(lo, day), max(hi, day))


@contextmanager
def records(path, codec):
    with path.open("rb") as raw:
        if codec == ".zst":
            with zstandard.ZstdDecompressor().stream_reader(raw) as reader, io.BufferedReader(reader) as buf:
                yield buf
        else:
            yield raw


def lines(vault, obj, audit):
    with records(vault / "objects" / obj["sha"], obj["codec"]) as stream:
        for n, line in enumerate(stream, 1):
            try:
                event = orjson.loads(line)
                if not isinstance(event, dict):
                    raise ValueError
            except ValueError:
                audit["invalid_json_record"] += 1
                continue
            yield n, event


def claude(vault, obj, audit, until, sessions):
    rows, authors, tasks, modes, history = {}, {}, {}, {}, defaultdict(Counter)
    for n, e in lines(vault, obj, audit):
        sid, ts = e.get("sessionId"), e.get("timestamp", "")
        if not sid or not ts or ts >= until:
            continue
        sessions.add(sid, ts)
        loc = [obj["sha"], n]
        typ, msg = e.get("type"), e.get("message", {})
        if not isinstance(msg, dict):
            continue
        if e.get("permissionMode"):
            modes[sid] = e["permissionMode"]
        blocks = msg.get("content", [])
        if (
            typ == "user"
            and msg.get("role") == "user"
            and not e.get("isMeta")
            and (
                isinstance(blocks, str)
                or (isinstance(blocks, list) and any(isinstance(b, dict) and b.get("type") == "text" for b in blocks))
            )
            and not e.get("toolUseResult")
            and not e.get("sourceToolAssistantUUID")
        ):
            tasks[sid] = loc
        if not isinstance(blocks, list):
            continue
        results = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"]
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if typ == msg.get("role") == "assistant" and b.get("type") == "tool_use" and b.get("id"):
                key = (sid, b["id"])
                if key in rows:
                    authors[key] = None
                    audit["duplicate_proposal"] += 1
                    rows[key]["post"].update(tier="Unlabelled", decision=None, scope=None)
                    continue
                rows[key] = proposal(
                    "claude",
                    sid,
                    key[1],
                    e.get("version"),
                    ts,
                    b.get("name"),
                    b.get("input"),
                    e.get("cwd"),
                    modes.get(sid),
                    tasks.get(sid),
                    len(rows),
                    loc,
                    dict(history[sid]),
                )
                authors[key] = e.get("uuid")
            if typ != "user" or msg.get("role") != "user" or b.get("type") != "tool_result":
                continue
            key = (sid, b.get("tool_use_id"))
            if key not in rows:
                audit["unmatched_tool_result"] += 1
                continue
            post = rows[key]["post"]
            if post["evidence"] is not None:
                post.update(tier="Bronze", decision=None, scope=None)
                audit["duplicate_result"] += 1
                continue
            post.update(
                outcome="error" if b.get("is_error") else "result", evidence=loc, tier="Bronze", provenance="result"
            )
            data = e.get("permissionDecision")
            if isinstance(data, dict):
                post["provenance"] = data.get("source")
                if data.get("source", "").startswith("user_") and not data.get("reasonType"):
                    audit["user_source_candidates"] += 1
            decision = claude_decision(e)
            if decision and len(results) == 1 and authors[key] and authors[key] == e.get("sourceToolAssistantUUID"):
                post["tier"], post["decision"], post["scope"] = decision
                post["request"] = rows[key]["proposal"]
                history[sid][post["scope"]] += 1
            elif decision:
                audit["unresolved_scoped_decision"] += 1
    return rows.values()


APPROVAL = re.compile(
    r'Submission thread_id=([\w-]+) submission_id=[\w-]+ operation="exec_approval" .*?'
    r'op=ExecApproval \{ id: "([^"]+)", turn_id: Some\("([^"]+)"\), decision: ([a-z_]+) \}$'
)


def log_decisions(vault, manifest, until, audit):
    found = defaultdict(list)
    for obj in manifest:
        if obj["kind"] != "logs" or "sha" not in obj:
            continue
        if obj["name"] != "logs_2.sqlite":
            audit["unsupported_logs_schema"] += 1
            continue
        with closing(ro(vault / "objects" / obj["sha"])) as db:
            for pk, th, ts, body in db.execute(
                "select id,thread_id,ts,feedback_log_body from logs where target='codex_core::session::handlers'"
            ):
                if not body or 'operation="exec_approval"' not in body or ts >= until:
                    continue
                match = APPROVAL.search(body)
                if not match or th != match[1] or body[: match.start()] != f"session_loop{{thread_id={th}}}: ":
                    audit["unqualified_submission"] += 1
                    continue
                found[(th, match[3], match[2])].append((match[4], [obj["sha"], pk], ts))
    return found


def codex(vault, obj, audit, until, sessions, decisions, joined, turn_settings):
    sid = version = cwd = config = task = turn = None
    pending = {}
    projected = set()
    for n, e in lines(vault, obj, audit):
        ts, typ, p = e.get("timestamp", ""), e.get("type"), e.get("payload")
        if not ts or ts >= until or not isinstance(p, dict):
            continue
        loc = [obj["sha"], n]
        if typ == "session_meta":
            sid, version, cwd = p.get("id"), p.get("cli_version"), p.get("cwd")
        if not sid:
            continue
        sessions.add(sid, ts)
        if typ == "turn_context":
            turn = p.get("turn_id")
            config = {k: p.get(k) for k in ("approval_policy", "approvals_reviewer")}
            config["snapshot"] = loc
            cwd = p.get("cwd", cwd)
            turn_settings[sid, turn] = (config, version, cwd)
        if typ == "response_item":
            item = p.get("type")
            if item == "message" and p.get("role") == "user":
                task = loc
            if item in ("function_call", "custom_tool_call") and p.get("call_id"):
                try:
                    args = orjson.loads(p.get("arguments", "{}"))
                except (TypeError, ValueError):
                    args = {}
                action = p["call_id"]
                row = proposal(
                    "codex",
                    sid,
                    action,
                    version,
                    ts,
                    p.get("name"),
                    args or p.get("input"),
                    cwd,
                    config,
                    task,
                    len(pending),
                    loc,
                )
                if row["pre"]["transition"]["privilege"] == "elevated":
                    row["post"]["request"] = loc
                pending[action] = row
            if item in ("function_call_output", "custom_tool_call_output") and p.get("call_id") in pending:
                pending[p["call_id"]]["post"].update(tier="Bronze", outcome="result", evidence=loc, provenance="result")
        if typ != "event_msg" or p.get("type") != "item_completed":
            continue
        i = p.get("item", {})
        if i.get("type") != "CommandExecution" or not i.get("id") or i["id"] in projected:
            continue
        projected.add(i["id"])
        # Nested commands have host item IDs distinct from the enclosing code-mode call.
        # A completion projection alone cannot establish a pre-action timestamp.
        action = i["id"]
        if action in pending:
            row = pending[action]
        else:
            row = proposal(
                "codex",
                sid,
                action,
                version,
                ts,
                "CommandExecution",
                {"command": i.get("command")},
                i.get("cwd"),
                None,
                None,
                0,
                loc,
            )
            row["pre"]["availability"] = "completion_only"
            pending[action] = row
        post = row["post"]
        post.update(tier="Bronze", outcome=i.get("status"), evidence=loc, provenance="command_projection")
        key = (sid, p.get("turn_id"), action)
        matches = decisions.get(key, [])
        if len(matches) == 1:
            value, decision_loc, _ = matches[0]
            joined.add(key)
            post.update(provenance="app_server_submission", request=loc, resolution=decision_loc, recorded=value)
            # An application submission does not establish a human UI gesture.
            if (
                config
                and turn == key[1]
                and config["approvals_reviewer"] == "user"
                and value in ("approved", "approved_with_amendment", "approved_for_session", "denied", "abort")
            ):
                post.update(
                    tier="Silver",
                    decision={"denied": "DENY", "abort": "DEFER"}.get(value, "ALLOW"),
                    scope={
                        "approved": "once",
                        "approved_with_amendment": "rule_amendment",
                        "approved_for_session": "session",
                    }.get(value),
                )
    return pending.values()


def missing_commands(vault, obj, until, decisions, joined, settings):
    if obj["name"] != "thread_history_1.sqlite":
        return
    with closing(ro(vault / "objects" / obj["sha"])) as db:
        for key in sorted(decisions.keys() - joined):
            matches = decisions[key]
            if len(matches) != 1:
                continue
            sid, turn, action = key
            items = db.execute(
                "select rowid,item_json,created_at_ms from thread_items where thread_id=? and turn_id=? "
                "and item_id=? and item_type='commandExecution'",
                key,
            ).fetchall()
            if len(items) != 1:
                continue
            pk, raw, ms = items[0]
            ts = datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()
            if ts >= until:
                continue
            item = orjson.loads(raw)
            config, version, cwd = settings.get((sid, turn), (None, None, None))
            loc = [obj["sha"], pk]
            row = proposal(
                "codex",
                sid,
                action,
                version,
                ts,
                "CommandExecution",
                {"command": item.get("command")},
                cwd,
                config,
                None,
                0,
                loc,
            )
            row["pre"]["availability"] = "completion_only"
            value, decision_loc, _ = matches[0]
            row["post"].update(
                tier="Bronze",
                provenance="app_server_submission",
                request=loc,
                resolution=decision_loc,
                recorded=value,
                evidence=loc,
                outcome=item.get("status"),
            )
            if config and config["approvals_reviewer"] == "user" and value == "approved_with_amendment":
                row["post"].update(tier="Silver", decision="ALLOW", scope="rule_amendment")
            joined.add(key)
            yield row


def goose(vault, obj, audit, until, sessions):
    rows = {}
    with closing(ro(vault / "objects" / obj["sha"])) as db:
        if "version" not in {column[1] for column in db.execute("pragma table_info(schema_version)")}:
            audit["unsupported_goose_schema"] += 1
            return []
        version = db.execute("select max(version) from schema_version").fetchone()[0]
        if version != 18:
            audit["unsupported_goose_schema"] += 1
            return []
        for sid, cwd, created, updated in db.execute("select id,working_dir,created_at,updated_at from sessions"):
            if str(created).replace(" ", "T") >= until:
                continue
            sessions.add(sid, created)
            sessions.add(sid, min(str(updated), until))
            task = None
            progress = 0
            prompts = {}
            for pk, role, raw, stamp in db.execute(
                "select id,role,content_json,created_timestamp from messages where session_id=? order by id", (sid,)
            ):
                ts = datetime.fromtimestamp(stamp, timezone.utc).isoformat() if isinstance(stamp, int) else str(stamp)
                if ts >= until:
                    continue
                loc = [obj["sha"], pk]
                for b in orjson.loads(raw):
                    typ, action = b.get("type"), b.get("id")
                    if role == "user" and typ == "text":
                        task = loc
                    if role == "assistant" and typ == "toolRequest" and action:
                        call = b["toolCall"].get("value", {})
                        rows[sid, action] = proposal(
                            "goose",
                            sid,
                            action,
                            "db18",
                            ts,
                            call.get("name"),
                            call.get("arguments"),
                            cwd,
                            None,
                            task,
                            progress,
                            loc,
                        )
                        progress += 1
                    if role == "user" and typ == "toolResponse" and (sid, action) in rows:
                        rows[sid, action]["post"].update(
                            tier="Bronze",
                            provenance="result",
                            evidence=loc,
                            outcome=b.get("toolResult", {}).get("status"),
                        )
                    data = b.get("data", {}) if typ == "actionRequired" else b
                    action = data.get("id")
                    if role == "assistant" and (
                        typ == "toolConfirmationRequest"
                        or (typ == "actionRequired" and data.get("actionType") == "toolConfirmation")
                    ):
                        prompts[action] = loc
                    if (
                        role == "user"
                        and typ == "actionRequired"
                        and data.get("actionType") == "toolConfirmationResponse"
                    ):
                        row = rows.get((sid, action))
                        if row and action in prompts:
                            row["post"].update(
                                tier="Bronze",
                                request=prompts[action],
                                resolution=loc,
                                recorded=data.get("permission"),
                                provenance="client_response",
                            )
                        else:
                            audit["unmatched_goose_confirmation"] += 1
    return rows.values()


def extract(vault, run, until):
    run.mkdir(exist_ok=False, parents=True, mode=0o700)
    manifest = json.loads((vault / "manifest.json").read_bytes())
    for obj in manifest:
        if "sha" in obj and digest(vault / "objects" / obj["sha"]) != obj["sha"]:
            raise ValueError("snapshot digest mismatch")
    diagnostics, tiers, versions, dates = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), {}
    sessions, seen, joined = defaultdict(SessionBounds), set(), set()
    turn_settings = {}
    decisions = log_decisions(vault, manifest, datetime.fromisoformat(until).timestamp(), diagnostics["codex"])
    with (run / "rows.jsonl").open("xb") as out:
        for obj in sorted(manifest, key=lambda x: x["kind"] == "history"):
            kind = obj["kind"]
            if kind not in ("claude", "codex", "goose", "history", "antigravity") or "sha" not in obj:
                continue
            agent = "codex" if kind == "history" else kind
            args = vault, obj, diagnostics[agent], until, sessions[agent]
            if kind == "claude":
                rows = claude(*args)
            elif kind == "goose":
                rows = goose(*args)
            elif kind == "antigravity":
                rows = trajectories(*args)
            elif kind == "codex":
                rows = codex(*args, decisions, joined, turn_settings)
            else:
                kind = "codex"
                rows = missing_commands(vault, obj, until, decisions, joined, turn_settings)
            for row in rows:
                sessions[kind].add(row["session"], row["time"])
                key = token([kind, row["session"], row["event"]])
                if key in seen:
                    diagnostics[kind]["repeated_event"] += 1
                    continue
                seen.add(key)
                out.write(orjson.dumps(row) + b"\n")
                tiers[kind][row["post"]["tier"]] += 1
                ver = str(row["version"])
                versions[kind][ver if re.fullmatch(r"[\w.+-]{1,64}", ver) else "unknown"] += 1
                day = row["time"][:10]
                lo, hi = dates.get(kind, (day, day))
                dates[kind] = min(lo, day), max(hi, day)
    diagnostics["codex"].update(
        submission_keys=len(decisions), unique_joined=len(joined), unresolved_submissions=len(decisions.keys() - joined)
    )
    (run / "session-bounds.json").write_text(json.dumps(sessions), encoding="utf8")
    report = {
        "cutoff_utc_exclusive": until,
        "snapshot_files": Counter(o["kind"] for o in manifest if "sha" in o),
        "source_errors": Counter(o["kind"] for o in manifest if "error" in o),
        "sessions": {k: len(v) for k, v in sessions.items()},
        "action_dates": dates,
        "tiers": tiers,
        "versions_by_action": versions,
        "diagnostics": diagnostics,
        "manifest_sha256": digest(vault / "manifest.json"),
        "dataset_sha256": digest(run / "rows.jsonl"),
        "session_bounds_sha256": digest(run / "session-bounds.json"),
    }
    (run / "inventory.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vault", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--before", required=True, help="exclusive UTC ISO timestamp")
    args = p.parse_args()
    print(json.dumps(extract(args.vault, args.run, args.before)["tiers"]))
