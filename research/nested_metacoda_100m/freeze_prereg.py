"""Generate and verify SHA256SUMS.json for the frozen NMC-100M-PREREG-01 tournament package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

TRACKED_FILES: tuple[str, ...] = (
    "PROTOCOL.md",
    "REGISTRATION.json",
    "evalmath_confirm_template.json",
    "lsa_schedules.py",
    "model_nested.py",
    "supervision_bpd.py",
    "eval_benchmarks.py",
    "evalmath_gates.py",
    "run_tournament.py",
    "test_tournament.py",
)


def compute_sums() -> dict[str, str]:
    sums: dict[str, str] = {}
    for name in TRACKED_FILES:
        p = HERE / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing tracked preregistration file: {name}")
        sums[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sums


def main() -> int:
    payload = {
        "schema": "NMC-100M-PREREG-01/sha256sums/v1",
        "files": compute_sums(),
    }
    out = HERE / "SHA256SUMS.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(payload['files'])} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
