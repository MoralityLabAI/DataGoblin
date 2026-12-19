"""Package source-bound FG-X5 receipts without copying local weights or logs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

BUDGETS = {"smoke": (16,), "standard": (32, 64), "full": (32, 64, 128)}
SCHEMA = "fg-x5.portable-receipt.v1"
MAX_FILE = 128 * 2**20
MAX_TOTAL = 512 * 2**20
MODEL_FILES = (
    "request.json", "identity.json", "panel.json", "fit.json", "isa_audit.json",
    "target_profiles.json", "suffix_profiles.json", "calibration.jsonl", "held.jsonl",
)
KERNEL_FILES = ("kernels.jsonl", "kernel_summary.json")
REDACT_KEYS = {"directory", "log", "tokenizer", "error", "reason", "neural_blocked", "frontier_blocked"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def dump(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def safe_label(label):
    return isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,48}", label) is not None


def scrub(value):
    """Strip known free-text/path fields; preserve statuses, hashes and numeric data."""
    if isinstance(value, dict):
        return {
            k: ("[redacted]" if v is not None else None) if k in REDACT_KEYS else scrub(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def read_safe(root, name):
    path = root / name
    require(not path.is_symlink() and not path.parent.is_symlink(), "symlink receipt rejected")
    if not path.exists():
        return None
    require(path.is_file() and path.stat().st_size <= MAX_FILE, "invalid receipt size/type")
    return path.read_bytes()


def transform(raw, name):
    """Canonicalize structured receipts; expose a truncated JSONL rather than hide it."""
    if name.endswith(".jsonl"):
        rows = []
        intact = True
        for line in raw.splitlines():
            try:
                rows.append(scrub(json.loads(line)))
            except (ValueError, UnicodeError):
                intact = False
                break
        return b"".join(json.dumps(r, sort_keys=True, allow_nan=False).encode()+b"\n" for r in rows), intact
    try:
        value = scrub(json.loads(raw))
        if name.endswith("/request.json") and value.get("model") is not None:
            label, sha, *_ = value["model"]
            value["model"] = [label, sha, "[redacted]", "[redacted]"]
        return dump(value), True
    except (ValueError, TypeError, AttributeError, UnicodeError):
        return None, False


def inventory(root):
    raw = read_safe(root, "operation.json")
    require(raw is not None, "operation.json missing")
    op = json.loads(raw)
    require(op["schema"] == "fg-x5.10.operation.v1", "unsupported operation schema")
    require(type(op["fixture"]) is bool and op["preset"] in BUDGETS, "invalid operation metadata")
    jobs = op["jobs"]
    labels = [job["label"] for job in jobs]
    require(all(safe_label(x) for x in labels) and len(set(labels)) == len(labels), "invalid job labels")
    out, records, incomplete = {}, {}, []
    total = 0
    for job in jobs:
        label = job["label"]
        if label == "build":
            continue
        names = list(KERNEL_FILES if label == "kernel" else MODEL_FILES)
        if label != "kernel":
            for steps in BUDGETS[op["preset"]]:
                names.extend(f"{stem}-{steps}.json" for stem in ("plan", "summary", "route"))
                if op.get("frontier_study"):
                    names.append(f"frontier-route-{steps}.json")
        for base in names:
            name = f"{label}/{base}"
            data = read_safe(root, name)
            if data is None:
                incomplete.append({"file": name, "reason": "missing"})
                continue
            encoded, intact = transform(data, name)
            if not intact:
                incomplete.append({"file": name, "reason": "malformed or truncated"})
            if encoded is None:
                continue
            total += len(encoded)
            require(total <= MAX_TOTAL, "receipt bundle exceeds limit")
            out[name] = encoded
            records[name] = {"sha256": hash_bytes(encoded), "original_sha256": hash_bytes(data), "bytes": len(encoded)}
        if any(x["file"].startswith(label + "/") for x in incomplete) and job["status"] == "complete":
            job["status"] = "incomplete"
    op_bytes = dump(scrub(op))
    out["operation.json"] = op_bytes
    records["operation.json"] = {"sha256": hash_bytes(op_bytes), "original_sha256": hash_bytes(raw),
                                 "bytes": len(op_bytes)}
    manifest = {"schema": SCHEMA, "scope": "fixture" if op["fixture"] else "real",
                "source_commit": op["source_commit"], "files": records, "incomplete": incomplete,
                "all_jobs_complete": all(j["status"] == "complete" for j in jobs) and not incomplete,
                "redaction": "known paths and free-text diagnostics; tokenized panel and IDs retained"}
    out["bundle-manifest.json"] = dump(manifest)
    return out, manifest


def export(root, destination):
    files, manifest = inventory(root)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(files.items()):
            # Fixed ZIP timestamp: same inputs yield the same bundle.
            entry = zipfile.ZipInfo(name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, data)
    return manifest


def verify(source):
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        names = [x.filename for x in entries]
        require(len(names) == len(set(names)), "duplicate archive entry")
        require(sum(x.file_size for x in entries) <= MAX_TOTAL, "receipt bundle exceeds limit")
        require(all(x.file_size <= MAX_FILE and not x.is_dir() for x in entries), "invalid archive entry size")
        require(all(re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)?\.jsonl?", n) for n in names),
                "invalid archive path")
        manifest = json.loads(archive.read("bundle-manifest.json"))
        require(manifest["schema"] == SCHEMA, "unsupported bundle schema")
        require(set(names) == {*manifest["files"], "bundle-manifest.json"}, "archive inventory mismatch")
        for name, info in manifest["files"].items():
            data = archive.read(name)
            require(len(data) == info["bytes"] and hash_bytes(data) == info["sha256"], "receipt digest mismatch")
        op = json.loads(archive.read("operation.json"))
        require(manifest["source_commit"] == op["source_commit"], "source commit mismatch")
        require(manifest["scope"] == ("fixture" if op["fixture"] else "real"), "scope mismatch")
        return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    make = sub.add_parser("export")
    make.add_argument("directory", type=Path)
    make.add_argument("destination", type=Path)
    check = sub.add_parser("verify")
    check.add_argument("source", type=Path)
    a = p.parse_args()
    try:
        m = export(a.directory, a.destination) if a.action == "export" else verify(a.source)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(json.dumps({"integrity": False, "error": type(exc).__name__}))
        return 2
    print(json.dumps({"integrity": True, "scope": m["scope"], "source_commit": m["source_commit"],
                      "files": len(m["files"]), "all_jobs_complete": m["all_jobs_complete"],
                      "incomplete": m["incomplete"]}, indent=2))
    return 0 if m["all_jobs_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
