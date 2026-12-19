---
name: cde-verify
description: Verify the CDE-final Lean 4 proof certificates offline — hashes, receipts, formulas and smoke checks. Never claims a pass a tool did not return.
---

# CDE Certificate Verify

This app checks the Lean 4 CDE-final research certificates against the pinned repository state. It is offline-first: it reads files, runs `git` and JSON parsing locally, and never touches a hill-climb loop or a model call.

## When to use
- You want to know whether the certificates in `research/cde-final/` still match their receipts.
- You want the verdict and the per-check breakdown, not a narrative.

## What it does
- `verify` — runs the full check suite: QUALIFICATION.json parsing, SHA256SUMS blob hashes via `git cat-file`, upstream-unchanged diff, receipt exit codes (build/replay/smoke/export/history/Controls/audit), principal formula literals in Targets.lean vs QUALIFICATION.json, smoke-word hashes vs sizes.json, and (with `--generated`) GENERATED.sha256 (70 artifacts). Returns a JSON report with `all_passed` and one entry per check.
- `read_qualification` — returns the raw QUALIFICATION.json text.
- `read_receipt` — returns a receipt file by name (e.g. `smoke`, `build`, `audit`), truncated to 96 KB.

## Rules
- Trust the JSON report. Never assert a pass beyond what `all_passed` and the per-check results show.
- Do not present the certificates as a hill-climb target or as a metric. They are evidence artifacts.
- Do not claim they prove anything the repository does not claim: kernel proofs of individual file decodes are not made, general compiler correctness is not claimed, and practical exhaustive-search costs are not bounded.
- If a tool refuses a call, read the error, fix the call or stop. Do not repeat a refused call unchanged.

## How to finish
Give a short report: what was checked, the verdict, and any failing check.
