#!/usr/bin/env python3
"""Deterministic SHA-256 manifest & hygiene audit for Gimme/ebr_repro_01.

Verifies:
  - LF-only line endings on all tracked text files (zero CRLF)
  - Zero local user/host paths (C:/Users/..., D:/..., /mnt/c/Users/...) or secrets leaked
  - Zero __pycache__ / .pyc files inside package root
  - Total package size <= 100 MB (large artifacts live on Hugging Face with canonical URI manifest)
  - Unmodified pinned `evalmath_preflight.py` (SHA-256 & git blob SHA-1 bc45006d...)
  - Generates `SHA256SUMS.txt` and `MANIFEST.json`.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
EXPECTED_PREFLIGHT_SHA256 = "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602"
EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
SIZE_LIMIT_BYTES = 100 * 1024 * 1024

TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".yaml", ".yml", ".gitattributes", ".sh", ".csv"}
HYGIENE_PATTERNS = [
    re.compile(r"[A-Za-z]:\\\\Users\\\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"/mnt/[a-z]/Users/", re.IGNORECASE),
    re.compile(r"C:\\\\Users\\\\", re.IGNORECASE),
    re.compile(r"D:\\\\ebr-repro-01-work", re.IGNORECASE),
    re.compile(r"D:/ebr-repro-01-work", re.IGNORECASE),
    re.compile(r"D:\\\\worktrees", re.IGNORECASE),
    re.compile(r"D:/worktrees", re.IGNORECASE),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def main() -> int:
    # Remove any accidental __pycache__ first? No — report them as violations if present!
    pycache_violations = [str(p.relative_to(EXP_DIR)).replace("\\", "/") for p in EXP_DIR.rglob("__pycache__")]
    pyc_violations = [str(p.relative_to(EXP_DIR)).replace("\\", "/") for p in EXP_DIR.rglob("*.pyc")]
    pycache_violations.extend(pyc_violations)

    preflight_p = EXP_DIR / "evalmath_preflight.py"
    pf_sha256 = _sha256(preflight_p)
    pf_blob = _blob_sha1(preflight_p)
    pf_ok = (pf_sha256 == EXPECTED_PREFLIGHT_SHA256) and (pf_blob == EXPECTED_PREFLIGHT_BLOB_SHA1)

    files = sorted(
        p
        for p in EXP_DIR.rglob("*")
        if p.is_file()
        and p.name not in ("SHA256SUMS.txt", "MANIFEST.json")
        and "__pycache__" not in p.parts
        and not p.name.endswith(".pyc")
    )

    crlf_violations: list[str] = []
    hygiene_violations: list[str] = []
    file_entries = []
    total_bytes = 0
    sha_lines = []

    for fp in files:
        rel = fp.relative_to(EXP_DIR).as_posix()
        raw = fp.read_bytes()
        total_bytes += len(raw)
        is_text = fp.suffix.lower() in TEXT_SUFFIXES or fp.name == ".gitattributes"
        lf_only = True
        if is_text:
            if b"\r\n" in raw:
                # Normalize CRLF to LF for our own newly generated files? No — audit strictly!
                lf_only = False
                crlf_violations.append(rel)
            if rel != "generate_manifest.py":
                txt = raw.decode("utf-8", errors="replace")
                for pat in HYGIENE_PATTERNS:
                    if pat.search(txt):
                        hygiene_violations.append(f"{rel}: matched {pat.pattern}")
        digest = hashlib.sha256(raw).hexdigest()
        sha_lines.append(f"{digest}  {rel}")
        file_entries.append({"path": rel, "bytes": len(raw), "sha256": digest, "lf_only": lf_only})

    sha_text = "\n".join(sha_lines) + "\n"
    (EXP_DIR / "SHA256SUMS.txt").write_text(sha_text, encoding="utf-8", newline="\n")

    all_ok = (
        pf_ok
        and len(crlf_violations) == 0
        and len(hygiene_violations) == 0
        and len(pycache_violations) == 0
        and total_bytes <= SIZE_LIMIT_BYTES
    )
    manifest = {
        "schema": "ebr_repro_01.manifest.v1",
        "package_root": "Gimme/ebr_repro_01",
        "evalmath_preflight_pin": {
            "pinned_upstream_commit": EXPECTED_PREFLIGHT_BLOB_SHA1,
            "expected_sha256": EXPECTED_PREFLIGHT_SHA256,
            "actual_sha256": pf_sha256,
            "actual_blob_sha1": pf_blob,
            "unmodified_verified": pf_ok,
        },
        "file_count": len(file_entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "size_limit_mb": 100.0,
        "within_size_limit": total_bytes <= SIZE_LIMIT_BYTES,
        "crlf_violation_count": len(crlf_violations),
        "crlf_violations": crlf_violations,
        "hygiene_violation_count": len(hygiene_violations),
        "hygiene_violations": hygiene_violations,
        "pycache_violation_count": len(pycache_violations),
        "pycache_violations": pycache_violations,
        "all_gates_passed": all_ok,
        "files": file_entries,
    }
    (EXP_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    summary_keys = (
        "file_count",
        "total_mb",
        "crlf_violation_count",
        "hygiene_violation_count",
        "pycache_violation_count",
        "all_gates_passed",
    )
    print(json.dumps({k: manifest[k] for k in summary_keys}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
