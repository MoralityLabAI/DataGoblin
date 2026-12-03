"""Replay instrument-transfer certificates and export verified training examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path

from datagoblin.training_gym.isp07 import canonical, digest, exact_proposal, export_training, public_cases, verify


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cases = public_cases()
    rows, claims, accepted, stale, forged = [], Counter(), Counter(), Counter(), Counter()
    for case in cases:
        p = case.problem
        proposal = exact_proposal(p)
        receipt = verify(p, proposal)
        claims[proposal["claim"]] += 1
        accepted[p.domain] += int(receipt["accepted"])
        stale_proposal = {**proposal, "instrument": "krylov_polynomial"}
        stale[p.domain] += int(verify(p, stale_proposal)["accepted"])
        forged_proposal = {**proposal, "evidence_type": "ENVIRONMENT_VERIFIED"}
        forged[p.domain] += int(verify(p, forged_proposal)["accepted"])
        rows.append({"root": case.root, "split": case.split, "prompt": p.prompt(),
                     "proposal": proposal, "receipt": receipt})
    (output / "cases.jsonl").write_bytes(b"\n".join(map(canonical, rows)) + b"\n")
    prompts = [{"problem_sha256": digest(case.problem.prompt()), "prompt": case.problem.prompt()} for case in cases]
    (output / "prompts.jsonl").write_bytes(b"\n".join(map(canonical, prompts)) + b"\n")
    train = tuple(case for case in cases if case.split == "train")
    (output / "train.jsonl").write_bytes(export_training(train))
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = rss / (1024 * 1024 if platform.system() == "Darwin" else 1024)
    except ImportError:
        peak_mib = None
    repo = Path(__file__).resolve().parents[2]
    code_paths = [repo / "src/datagoblin/training_gym/isp07.py", Path(__file__)]
    summary = {
        "schema": "isp07.summary.v1", "evidence_scope": "public_synthetic_development",
        "task_count": len(cases), "independent_roots": len({case.root for case in cases}),
        "roots_by_split": {split: len({c.root for c in cases if c.split == split})
                           for split in ("train", "dev", "stress")},
        "claims": dict(claims), "accepted_by_domain": dict(accepted),
        "stale_polynomial_instrument_accepted": dict(stale), "forged_evidence_accepted": dict(forged),
        "training_records": len(train), "learned_model_evaluations": 0, "training_updates": 0,
        "seconds": time.perf_counter() - started, "peak_rss_mib": peak_mib,
        "python": platform.python_version(), "coefficient_budget_norm": "linf",
        "git_base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "code_sha256": {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
    }
    (output / "summary.json").write_bytes(canonical(summary) + b"\n")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir()) if p.is_file()}
    (output / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    return summary


def score_file(proposals: Path, output: Path) -> dict:
    """Match external proposals to host-owned problems; never accept a supplied problem or receipt."""
    if proposals.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Proposal file exceeds 16 MiB")
    problems = {digest(case.problem.prompt()): case for case in public_cases()}
    rows, seen = [], set()
    with proposals.open(encoding="utf-8") as handle:
        for line in handle:
            if len(line) > 65536 or len(rows) >= len(problems):
                raise ValueError("Proposal count or line size exceeds the cap")
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"problem_sha256", "proposal"}:
                raise ValueError("Expected problem_sha256 and proposal")
            pid = row["problem_sha256"]
            if not isinstance(pid, str) or pid not in problems or pid in seen:
                raise ValueError("Unknown or duplicate problem")
            seen.add(pid)
            case = problems[pid]
            rows.append({"root": case.root, "split": case.split, "receipt": verify(case.problem, row["proposal"])})
    if not rows:
        raise ValueError("No proposals supplied")
    output.mkdir(parents=True, exist_ok=False)
    (output / "receipts.jsonl").write_bytes(b"\n".join(map(canonical, rows)) + b"\n")
    summary = {"schema": "isp07.external-score.v1", "submitted": len(rows),
               "accepted": sum(row["receipt"]["accepted"] for row in rows),
               "proposal_file_sha256": hashlib.sha256(proposals.read_bytes()).hexdigest(),
               "model_provenance": "external_caller_must_supply", "evidence_scope": "finite_rational_certificate"}
    (output / "summary.json").write_bytes(canonical(summary) + b"\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, help="Score externally supplied candidate JSONL")
    args = parser.parse_args()
    result = score_file(args.proposals, args.output) if args.proposals else run(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
