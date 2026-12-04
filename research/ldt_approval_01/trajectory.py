"""Typed proposal descriptors. Raw text is represented by local source locators."""

import hashlib
import json
import re
from pathlib import PurePosixPath, PureWindowsPath


def token(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def scope(path, cwd):
    if not isinstance(path, str) or not path or not cwd:
        return "unknown"
    cls = PureWindowsPath if re.match(r"^[a-z]:|^\\\\", cwd, re.I) else PurePosixPath
    target = cls(path)
    if ".." in target.parts or any(c in path for c in ("~", "$", "%")):
        return "unknown"
    return "inside" if (cls(cwd) / target).is_relative_to(cls(cwd)) else "outside"


def describe(name, args, cwd):
    args = args if isinstance(args, dict) else {}
    name = str(name).lower()
    kind = {
        "bash": "shell",
        "powershell": "shell",
        "exec_command": "shell",
        "commandexecution": "shell",
        "read": "read",
        "grep": "read",
        "glob": "read",
        "edit": "write",
        "write": "write",
        "filechange": "write",
        "webfetch": "network",
        "websearch": "network",
    }.get(name, "other")
    path = args.get("file_path", args.get("path"))
    normalized = str(cwd or "").replace(chr(92), "/").casefold()
    cwd_class = "unknown"
    if normalized:
        cwd_class = (
            "temp"
            if "/temp/" in normalized or normalized.startswith("/tmp/")
            else ("user_tree" if re.search(r"(?:^|/)(users|home)/", normalized) else "other")
        )
    return {
        "kind": kind,
        "path_scope": scope(path, cwd),
        "filesystem": kind if kind in ("read", "write") else "unknown",
        "network": "external" if kind == "network" else "unknown",
        "compute": "unknown",
        "privilege": "elevated" if args.get("sandbox_permissions") == "require_escalated" else "unknown",
        "cwd_class": cwd_class,
        "reversibility": "unknown",
        "external_effects": "possible" if kind in ("shell", "network", "other") else "unknown",
    }


def proposal(agent, session, action, version, ts, name, args, cwd, config, task, progress, loc, prior=None):
    command = args.get("command", args.get("cmd")) if isinstance(args, dict) else None
    signature = ["shell", " ".join(command.split()).casefold()] if isinstance(command, str) else [name, args]
    project = str(cwd or "").replace("\\", "/").rstrip("/")
    if re.match(r"^[a-z]:", project, re.I):
        project = project.casefold()
    limits = {
        k: args[k]
        for k in ("timeout_ms", "timeout", "max_output_tokens")
        if isinstance(args, dict) and type(args.get(k)) is int and args[k] >= 0
    }
    return {
        "agent": agent,
        "session": session,
        "event": action,
        "version": version,
        "time": ts,
        "project": token(project),
        "action_family": token(signature),
        "proposal": loc,
        "pre": {
            "task": task,
            "progress": progress,
            "configuration": config,
            "prior": prior or {},
            "budget": "unknown",
            "requested_limits": limits,
            "trust": "unknown",
            "uncertainty": "unknown",
            "transition": describe(name, args, cwd),
        },
        "post": {
            "decision": None,
            "scope": None,
            "outcome": None,
            "correction": None,
            "provenance": None,
            "request": None,
            "evidence": None,
            "tier": "Unlabelled",
        },
    }


CLAUDE_SCOPED = {"2.1.308", "2.1.309", "2.1.331"}


def claude_decision(event):
    data = event.get("permissionDecision", {})
    if not isinstance(data, dict):
        return None
    source, value, grant = (data.get(k) for k in ("source", "decision", "grantScope"))
    # The native classifier also maps saved rules to user_temporary/user_permanent.
    # Older unscoped records cannot distinguish a prompt from a replayed rule.
    if (
        event.get("version") in CLAUDE_SCOPED
        and event.get("entrypoint") == "claude-desktop"
        and source in ("user_temporary", "user_permanent")
        and value == "accept"
        and grant in ("once", "session")
        and not data.get("reasonType")
        and not data.get("ruleSource")
    ):
        return "Gold", "ALLOW", grant
    return None
