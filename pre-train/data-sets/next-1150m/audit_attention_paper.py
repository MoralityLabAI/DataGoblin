"""Audit the single user-selected paper using the existing licensed-paper collector."""
import json
import sys
from pathlib import Path

import audit_verse_intake as audit

HERE = Path(__file__).resolve().parent


def main():
    plan = json.loads((HERE / "attention-paper-intake-plan.json").read_text())
    prior = HERE / "verse-intake-indexes/verse-intake-papers/selected-papers.jsonl"
    rows = [json.loads(line) for line in prior.read_text().splitlines() if line.strip()]
    paper = plan["papers"][0]
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    audit.PLAN = plan
    if any(row["id"] == paper["id"] for row in rows):
        (out / "selected-papers.jsonl").write_text("")
        result = {"counts": {"prior_id_hold": 1, "positions": 0}}
    else:
        result = audit.audit_papers(out)
        index = out / "selected-papers.jsonl"
        selected = [json.loads(line) for line in index.read_text().splitlines() if line.strip()]
        previous = {row["normalized_sha256"] for row in rows}
        kept = [
            row for row in selected
            if row["version"] == paper["version"]
            and row["license"].replace("http:", "https:").rstrip("/")
            == paper["license"].rstrip("/")
            and row["normalized_sha256"] not in previous
        ]
        index.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in kept))
        result["counts"]["positions"] = sum(row["positions"] for row in kept)
        result["counts"]["papers"] = len(kept)
        result["counts"]["post_audit_hold"] = len(selected) - len(kept)
        result["index_sha256"] = audit.sha(index.read_bytes())
    result.update({
        "schema": "aleph.user-paper-intake.receipt.v1",
        "tokenizer_sha256": plan["tokenizer_sha256"],
        "admitted_positions": 0,
        "training_ready": False,
        "boundary": "Prior Verse exact checks only; global history and eval review required.",
    })
    (out / "receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
