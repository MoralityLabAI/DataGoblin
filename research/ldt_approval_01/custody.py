"""Freeze local inputs. All paths, individual hashes and evidence stay in the private vault."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

PATTERNS = {
    "antigravity": [".gemini/antigravity/conversations/*.db"],
    "goose_cli_logs": [
        "AppData/Roaming/Block/goose/data/logs/cli/**/*.*",
        ".local/state/goose/logs/**/*.*",
        "Library/Logs/Block/goose/**/*.*",
    ],
    "goose_config": ["AppData/Roaming/Block/goose/config/config.yaml", ".config/goose/config.yaml"],
    "claude": [".claude/projects/**/*.jsonl"],
    "codex": [".codex/sessions/**/rollout-*.jsonl*", ".codex/archived_sessions/**/rollout-*.jsonl*"],
    "goose": [
        "AppData/Roaming/Block/goose/data/sessions/sessions.db",
        ".local/share/goose/sessions/sessions.db",
        "Library/Application Support/Block/goose/**/sessions.db",
        "Library/Application Support/goose/**/sessions.db",
    ],
    "logs": [".codex/logs_*.sqlite"],
    "history": [".codex/thread_history_*.sqlite"],
    "state": [".codex/state_*.sqlite"],
    "claude_settings": [".claude/settings*.json", ".claude/projects/*/settings*.json"],
    "codex_settings": [".codex/config.toml", ".codex/rules/*.rules"],
    "goose_settings": [".config/goose/permissions.yaml", "AppData/Roaming/Block/goose/config/permission*.yaml"],
    "debug": [".claude/debug/*.txt", "Library/Logs/Claude/*.log"],
    "telemetry": [".claude/telemetry/*.json"],
    "desktop_sessions": [
        "AppData/Local/Claude-Data/*/claude-code-sessions/**/*.json",
        "Library/Application Support/Claude/claude-code-sessions/**/*.json",
    ],
    "desktop_logs": [
        "AppData/Local/Packages/OpenAI.Codex_*/LocalCache/Local/Codex/Logs/**/*.log",
        "Library/Logs/com.openai.codex/**/*.log",
        "AppData/Roaming/Goose/logs/*.log",
    ],
    "ide": [
        ".copilot/logs/*.log",
        ".copilot/session-state/**/events.jsonl",
        *[
            f"{base}/{app}/User/workspaceStorage/*/chatSessions/*.json*"
            for base in ("AppData/Roaming", "Library/Application Support")
            for app in ("Code", "Cursor", "Antigravity")
        ],
        *[
            f"{base}/{app}/logs/**/*.log"
            for base in ("AppData/Roaming", "Library/Application Support")
            for app in ("Code", "Cursor", "Antigravity")
        ],
    ],
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def ro(path):
    # sqlite does not accept file://?/ extended-length Windows URIs.
    normal = Path(str(path).removeprefix("\\\\?\\"))
    return sqlite3.connect(normal.resolve().as_uri() + "?mode=ro", uri=True)


def discover(home, kinds=None):
    home = home.resolve()
    if os.name == "nt" and re.match(r"^[A-Z]:", str(home), re.I):
        home = Path("\\\\?\\" + str(home))
    for kind, patterns in PATTERNS.items():
        if kinds and kind not in kinds:
            continue
        for path in sorted({p for pattern in patterns for p in home.glob(pattern) if p.is_file()}):
            yield kind, path


def freeze(home, vault, kinds=None):
    vault.mkdir(parents=True, exist_ok=False, mode=0o700)
    objects = vault / "objects"
    objects.mkdir(mode=0o700)
    manifest = []
    for kind, path in discover(home, kinds):
        item = {"kind": kind, "path": str(path), "name": path.name, "codec": path.suffix}
        tmp = vault / "pending"
        try:
            if path.suffix in (".db", ".sqlite"):
                with closing(ro(path)) as src, closing(sqlite3.connect(tmp)) as dst:
                    src.backup(dst)
            else:
                stamp = path.stat()
                with path.open("rb") as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                if (path.stat().st_mtime_ns, tmp.stat().st_size) != (stamp.st_mtime_ns, stamp.st_size):
                    raise OSError("changed while copying")
            item.update(sha=digest(tmp), size=tmp.stat().st_size)
            target = objects / item["sha"]
            if target.exists():
                tmp.unlink()
            else:
                tmp.rename(target)
        except (OSError, sqlite3.Error) as error:
            item["error"] = type(error).__name__
            tmp.unlink(missing_ok=True)
        manifest.append(item)
    (vault / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    return Counter(x["kind"] for x in manifest if "sha" in x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home(), help="profile or mounted macOS home")
    parser.add_argument("--freeze", type=Path, help="new private directory for content-addressed snapshots")
    parser.add_argument("--kinds", nargs="+", choices=sorted(PATTERNS))
    args = parser.parse_args()
    counts = (
        freeze(args.home, args.freeze, args.kinds)
        if args.freeze
        else Counter(k for k, _ in discover(args.home, args.kinds))
    )
    print(json.dumps(counts, sort_keys=True))
