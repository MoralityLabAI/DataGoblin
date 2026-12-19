"""Read the qualified Antigravity SQLite v1, step-format 0 protobuf fields.

Numbers and wire types are interface facts from the installed Cortex and index descriptors.
Unknown fields are skipped by the protobuf runtime. Text, tool output and rendered UI are never decoded as permissions.
"""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone

import orjson
from custody import ro
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import DecodeError
from trajectory import proposal, token


def messages():
    desc = descriptor_pb2.FileDescriptorProto(name="ldt_authorization_view.proto", syntax="proto2")
    primitive = {"int": 3, "string": 9, "bool": 8, "bytes": 12}
    layout = {
        "Time": [(1, "seconds", "int")],
        "Origin": [(1, "trajectory", "string"), (2, "index", "int")],
        "Tool": [(1, "id", "string"), (2, "name", "string"), (3, "arguments", "string")],
        "Meta": [(1, "created", "Time"), (4, "tool", "Tool"), (8, "completed", "Time"), (20, "origin", "Origin")],
        "Resource": [(1, "action", "string"), (2, "target", "string")],
        "Spec": [(1, "resource", "Resource")],
        "Request": [(21, "permission", "Spec")],
        "Choice": [(1, "allow", "bool"), (2, "scope", "int"), (6, "edited_target", "string")],
        "Response": [
            (1, "trajectory", "string"),
            (2, "index", "int"),
            (21, "permission", "Choice"),
            (24, "timed_out", "bool"),
        ],
        "Interaction": [(1, "request", "Request"), (2, "response", "Response")],
        "Step": [
            (1, "kind", "int"),
            (5, "meta", "Meta"),
            (56, "pending", "Request"),
            (147, "interactions", "Interaction*"),
        ],
        "Workspace": [(7, "uris", "string*"), (18, "project", "string")],
    }
    for name, fields in layout.items():
        message = desc.message_type.add(name=name)
        for number, key, kind in fields:
            base = kind.rstrip("*")
            field = message.field.add(
                name=key, number=number, type=primitive.get(base, 11), label=3 if kind.endswith("*") else 1
            )
            if base not in primitive:
                field.type_name = "." + base
    pool = descriptor_pool.DescriptorPool()
    pool.Add(desc)
    return [message_factory.GetMessageClass(pool.FindMessageTypeByName(n)) for n in ("Step", "Workspace")]


Step, Workspace = messages()
SCOPES = {1: "once", 2: "session", 3: "workspace", 4: "global", 5: "project"}


def choice(step, trajectory, index, source):
    if source != 1 or step.kind != 132 or len(step.interactions) != 1:
        return None
    item = step.interactions[0]
    response = item.response
    if (
        not item.request.permission.HasField("resource")
        or not response.HasField("permission")
        or response.timed_out
        or response.trajectory != trajectory
        or response.index != index
        or step.meta.origin.trajectory != trajectory
        or step.meta.origin.index != index
        or not step.meta.tool.id
        or not step.meta.tool.name
    ):
        return None
    grant = response.permission
    if grant.scope not in SCOPES or grant.edited_target:
        return None
    return ("ALLOW" if grant.allow else "DENY", SCOPES[grant.scope])


def stamp(value):
    return datetime.fromtimestamp(value.seconds, timezone.utc).isoformat() if value.seconds else ""


def trajectories(vault, obj, audit, until, sessions):
    with closing(ro(vault / "objects" / obj["sha"])) as db:
        if db.execute("pragma user_version").fetchone()[0] != 1 or not {
            "idx",
            "step_type",
            "step_format",
            "step_payload",
            "status",
        }.issubset({r[1] for r in db.execute("pragma table_info(steps)")}):
            audit["unsupported_ide_database"] += 1
            return
        identities = db.execute("select trajectory_id,source from trajectory_meta").fetchall()
        if len(identities) != 1:
            audit["ambiguous_trajectory"] += 1
            return
        sid, source = identities[0]
        workspace_row = db.execute("select data from trajectory_metadata_blob limit 1").fetchone()
        workspace = Workspace.FromString(workspace_row[0]) if workspace_row else Workspace()
        cwd = workspace.uris[0] if len(workspace.uris) == 1 else ""
        task, prior, progress = None, Counter(), 0
        for idx, typ, fmt, raw, status in db.execute(
            "select idx,step_type,step_format,step_payload,status from steps order by idx"
        ):
            if fmt != 0:
                audit["unsupported_step_format"] += 1
                continue
            try:
                step = Step.FromString(raw)
            except DecodeError:
                audit["invalid_protobuf"] += 1
                continue
            ts = stamp(step.meta.created)
            if not ts or ts >= until or typ != step.kind:
                continue
            sessions.add(sid, ts)
            completed = stamp(step.meta.completed)
            if completed:
                sessions.add(sid, min(completed, until))
            loc = [obj["sha"], idx]
            if typ == 14:
                task = loc
            tool = step.meta.tool
            if not tool.id or not tool.name:
                continue
            try:
                args = orjson.loads(tool.arguments)
            except ValueError:
                args = {}
            row = proposal(
                "antigravity",
                sid,
                tool.id,
                "db1-step0",
                ts,
                tool.name,
                args,
                cwd,
                None,
                task,
                progress,
                loc,
                dict(prior),
            )
            if workspace.project:
                row["project"] = token(["ide_project", workspace.project])
            # The database persists the tool metadata at completion. Use its input for audit only.
            row["pre"]["availability"] = "completion_only"
            post = row["post"]
            if completed and completed < until:
                post.update(
                    provenance="step_status",
                    outcome={3: "done", 7: "error", 6: "canceled"}.get(status),
                    tier="Bronze",
                    evidence=loc,
                )
            if step.pending.HasField("permission"):
                post["request"] = loc
            permission_pairs = [i for i in step.interactions if i.request.HasField("permission")]
            if permission_pairs and completed and completed < until:
                audit["completed_permission_pairs"] += len(permission_pairs)
                post["request"] = loc
                label = choice(step, sid, idx, source)
                if label:
                    post.update(
                        tier="Gold",
                        decision=label[0],
                        scope=label[1],
                        evidence=loc,
                        resolution=loc,
                        provenance="cascade_client_completed_user_interaction",
                    )
                    prior[label[1]] += 1
                else:
                    audit["unqualified_permission_pairs"] += 1
            progress += 1
            yield row
