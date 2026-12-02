"""Read frozen diagnostic surfaces without exporting text, paths or request identifiers."""

import argparse
import json
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

import orjson
from custody import ro
from extract import log_decisions


def inspect(vault, run):
    manifest = json.loads((vault / "manifest.json").read_bytes())
    cutoff = json.loads((run / "inventory.json").read_bytes())["cutoff_utc_exclusive"]
    kinds = Counter()
    aux = Counter()
    logs = log_decisions(vault, manifest, datetime.fromisoformat(cutoff).timestamp(), Counter())
    summary = Counter()
    with (run / "rows.jsonl").open("rb") as src:
        for line in src:
            r = orjson.loads(line)
            p = r["post"]
            if p["request"]:
                summary[r["agent"] + "_requests_or_scoped_grants"] += 1
            if p["scope"]:
                summary[r["agent"] + "_" + p["scope"]] += 1
    for obj in manifest:
        if "sha" not in obj:
            continue
        path = vault / "objects" / obj["sha"]
        kind = obj["kind"]
        if kind == "history" and obj["name"] == "thread_history_1.sqlite":
            with closing(ro(path)) as db:
                aux["projected_items"] += db.execute("select count(*) from thread_items").fetchone()[0]
                for sid, turn, action in logs:
                    n = db.execute(
                        "select count(*) from thread_items where thread_id=? and turn_id=? and item_id=?"
                        " and item_type='commandExecution'",
                        (sid, turn, action),
                    ).fetchone()[0]
                    aux["submission_exact_history_join" if n == 1 else "submission_without_history_join"] += 1
        if kind == "state" and obj["name"] == "state_5.sqlite":
            with closing(ro(path)) as db:
                aux["thread_index_rows"] += db.execute("select count(*) from threads").fetchone()[0]
                aux["guardian_feedback_records"] += db.execute(
                    "select count(*) from guardian_review_feedback"
                ).fetchone()[0]
        if kind == "goose":
            with closing(ro(path)) as db:
                for typ, count in db.execute(
                    "select json_extract(j.value,'$.type'),count(*) from messages,json_each(content_json) j group by 1"
                ):
                    kinds[
                        typ
                        if typ
                        in (
                            "text",
                            "thinking",
                            "toolRequest",
                            "toolResponse",
                            "actionRequired",
                            "toolConfirmationRequest",
                        )
                        else "other"
                    ] += count
        if kind == "desktop_sessions":
            try:
                obj = orjson.loads(path.read_bytes())
                if isinstance(obj, dict) and obj.get("sessionPermissionUpdates"):
                    aux["desktop_metadata_with_permission_updates"] += 1
            except ValueError:
                aux["invalid_metadata"] += 1
        if kind in ("desktop_logs", "goose_cli_logs", "ide", "telemetry", "debug"):
            with path.open("rb") as stream:
                for line in stream:
                    if kind == "telemetry":
                        try:
                            name = orjson.loads(line).get("event_data", {}).get("event_name", "")
                            aux["telemetry_events"] += 1
                            if "permission" in name or "decision" in name:
                                aux["telemetry_decision_or_permission_events"] += 1
                        except ValueError:
                            aux["invalid_telemetry"] += 1
                    elif any(
                        s in line
                        for s in (
                            b"session/request_permission",
                            b"/requestApproval",
                            b"toolConfirmationResponse",
                            b'"permissionDecision"',
                        )
                    ):
                        aux[kind + "_candidate_lines"] += 1
    return {"auxiliary": aux, "goose_content_blocks": kinds, "trajectory_counts": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("vault", type=Path)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    print(json.dumps(inspect(args.vault, args.run), indent=2, sort_keys=True))
