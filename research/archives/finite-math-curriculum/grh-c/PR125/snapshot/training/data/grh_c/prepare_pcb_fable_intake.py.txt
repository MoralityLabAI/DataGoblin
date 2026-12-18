#!/usr/bin/env python3
"""
Prepare ProofCompactBench Fable API decision traces for DataGoblin's pinned
SmolLM2 tokenizer and document-isolated 2048-token collator.

Enforces:
- Train-split custody only (zero overlap with calibration/dev_test/grh_c holdouts).
- Strict separation between verified mathematical facts, attributed teacher
  commentary, and speculative next-experiment research proposals.
- Pinned SmolLM2 tokenizer SHA-256 verification.
- Explicit provider-rights gate (training_ready=false, admitted_tokens=0; never
  mutates active pretraining manifests or runs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PINNED_SMOLLM2_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
DEFAULT_CONTEXT_LIMIT = 2048


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def format_separated_full_trace(rec: dict[str, Any]) -> tuple[str, str]:
    prompt_str = json.dumps(rec["prompt"], separators=(",", ":"), sort_keys=True)
    exp = rec["response"]["explanation"]
    payload = {
        "id": rec["id"],
        "verified_mathematical_output": {
            "answer": rec["response"]["answer"],
            "evidence": rec["response"]["evidence"],
            "alternative": rec["response"]["alternative"],
            "claimed_optimal": rec["response"]["claimed_optimal"],
            "confidence": rec["response"]["confidence"],
        },
        "attributed_teacher_commentary": {
            "decision": exp["decision"],
            "derivation": exp["derivation"],
            "alternatives": exp["alternatives"],
            "verification": exp["verification"],
            "limitations": exp["limitations"],
        },
        "speculative_research_direction": {
            "next_experiment": exp["next_experiment"],
        },
    }
    response_str = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return prompt_str, response_str


def format_verified_facts_only(rec: dict[str, Any]) -> tuple[str, str]:
    prompt_str = json.dumps(rec["prompt"], separators=(",", ":"), sort_keys=True)
    payload = {
        "id": rec["id"],
        "answer": rec["response"]["answer"],
        "evidence": rec["response"]["evidence"],
        "alternative": rec["response"]["alternative"],
        "claimed_optimal": rec["response"]["claimed_optimal"],
        "verification": rec["verification"],
    }
    response_str = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    return prompt_str, response_str


def prepare_candidates(
    candidates: list[dict[str, Any]],
    tokenizer_path: Path,
    holdout_files: list[Path],
    context_limit: int = DEFAULT_CONTEXT_LIMIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tok_sha = sha256_file(tokenizer_path)
    if tok_sha != PINNED_SMOLLM2_SHA256:
        raise ValueError(f"Pinned SmolLM2 tokenizer mismatch: {tok_sha} != {PINNED_SMOLLM2_SHA256}")

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))

    holdout_roots: set[str] = set()
    for hf in holdout_files:
        for row in read_jsonl(hf):
            if "root" in row:
                holdout_roots.add(str(row["root"]))

    full_rows: list[dict[str, Any]] = []
    ver_rows: list[dict[str, Any]] = []
    seen_full: set[str] = set()
    seen_ver: set[str] = set()

    for rec in candidates:
        if rec.get("split") != "train":
            raise ValueError(f"Non-train record refused: {rec.get('id')} ({rec.get('split')})")
        if str(rec.get("root")) in holdout_roots:
            raise ValueError(f"Holdout root leakage refused: {rec.get('root')}")

        for view_name, fmt_fn, seen, bucket in [
            ("full_decision_trace_separated", format_separated_full_trace, seen_full, full_rows),
            ("verified_facts_only", format_verified_facts_only, seen_ver, ver_rows),
        ]:
            p_txt, r_txt = fmt_fn(rec)
            digest = sha256_text(p_txt + "\n" + r_txt)
            if digest in seen:
                continue
            seen.add(digest)
            p_ids = tok.encode(p_txt).ids
            r_ids = tok.encode(r_txt).ids
            n_tot = len(p_ids) + len(r_ids)
            bucket.append(
                {
                    "schema": "datagoblin.aleph-collator-candidate-v1",
                    "id": rec["id"],
                    "root": rec["root"],
                    "split": rec["split"],
                    "family": rec["family"],
                    "view": view_name,
                    "tokenizer_name": "SmolLM2",
                    "tokenizer_sha256": tok_sha,
                    "prompt_text": p_txt,
                    "response_text": r_txt,
                    "prompt_tokens": len(p_ids),
                    "loss_bearing_response_tokens": len(r_ids),
                    "total_tokens": n_tot,
                    "fits_context_limit": n_tot <= context_limit,
                    "prompt_masked_in_loss": True,
                    "separates_verified_from_speculative": True,
                    "teacher_provenance": rec.get("teacher"),
                    "provider_rights_status": "BLOCKED_PENDING_EXPLICIT_ANTHROPIC_WRITTEN_AUTHORIZATION",
                    "training_ready": False,
                    "admitted_tokens": 0,
                }
            )

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "unique_records": len(rows),
            "unique_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "unique_loss_bearing_response_tokens": sum(r["loss_bearing_response_tokens"] for r in rows),
            "unique_total_tokens": sum(r["total_tokens"] for r in rows),
            "records_fitting_context": sum(1 for r in rows if r["fits_context_limit"]),
        }

    receipt = {
        "schema": "datagoblin.pcb-fable-intake-receipt-v1",
        "tokenizer": "SmolLM2",
        "tokenizer_sha256": tok_sha,
        "vocab_size": tok.get_vocab_size(),
        "context_limit": context_limit,
        "holdout_roots_checked": len(holdout_roots),
        "holdout_overlap_count": 0,
        "full_decision_trace_view": summarize(full_rows),
        "verified_facts_only_view": summarize(ver_rows),
        "provider_rights_status": "BLOCKED_PENDING_EXPLICIT_ANTHROPIC_WRITTEN_AUTHORIZATION",
        "active_pretraining_modified": False,
        "training_ready": False,
        "admitted_tokens": 0,
    }
    return full_rows, ver_rows, receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare ProofCompactBench Fable candidates for DataGoblin SmolLM2 collator.")
    ap.add_argument("--candidates", required=True, help="Provenance-preserving export-fable JSONL file")
    ap.add_argument("--tokenizer", required=True, help="Path to pinned SmolLM2 tokenizer.json")
    ap.add_argument("--out-dir", required=True, help="Local staging output directory (keep outside public Git)")
    ap.add_argument("--holdout-files", nargs="*", default=[], help="Holdout JSONL files to verify zero root overlap")
    ap.add_argument("--context-limit", type=int, default=DEFAULT_CONTEXT_LIMIT)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = read_jsonl(Path(args.candidates))
    full_rows, ver_rows, receipt = prepare_candidates(
        candidates=candidates,
        tokenizer_path=Path(args.tokenizer),
        holdout_files=[Path(p) for p in args.holdout_files],
        context_limit=args.context_limit,
    )
    (out_dir / "collator_candidates_full.jsonl").write_text(
        "\n".join(json.dumps(r) for r in full_rows) + ("\n" if full_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "collator_candidates_verified.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ver_rows) + ("\n" if ver_rows else ""),
        encoding="utf-8",
    )
    (out_dir / "intake_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
