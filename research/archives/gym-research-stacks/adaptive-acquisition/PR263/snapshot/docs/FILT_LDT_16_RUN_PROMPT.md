# FILT-LDT-16 agent run prompt: verified filtration transfer

Use DataGoblin PR #263, branch research/filt-ldt-15-acquisition-screen, stacked on PR #229. The general FILT-LDT-01–14 suite is independently available in PR #257; do not merge either branch merely to perform this gym. Record the actual checkout SHA. Read AGENTS.md, the existing GDK hill-climb skill, the LDT investigation skill, and docs/FILT_LDT_15.md before making changes.

## Objective

Qualify the exact screened acquisition selector in the real LDT proof-directed receipt replay and export pipeline. Compare the legacy rank-then-afford objective, budget-filtered scan, and lazy upper-bound heap under identical public evidence, verifier, budgets, custody, and replay inputs. Preserve exact ordered batches, proof decisions, rejected evidence, and all training-candidate output bytes. Compare real end-to-end CPU and wall cost, not just the isolated selector. The previous 4,608 selector trials established fixture batch parity. The earlier CI checkpoint 56121758 passed both workflows with 761 tests, 14 skipped, and clean Ruff; the new gym requires its own run.

## Stage A: offline reproducibility

No model calls, no GPU, no network requests from a gym, no paid API usage, no downloads, no new model server. Use one CPU worker and the existing GDK resource-cap wrapper (declared 1 GiB per recipe); enforce 300 seconds per recipe. A direct command is an alternative only under an operator-approved hard cap. Stop with the resource error if the machine has no room. Never kill another workload.

    python -m pytest tests/test_acquisition_screen.py tests/unit/test_ldt_acquisition_screen.py tests/unit/test_ldt_acquisition_transfer.py tests/unit/test_ldt_acquisition.py tests/unit/test_ldt_rollout_audit.py
    ruff check .

Use suite_status and the research_loop lane; record a diagnostic move with no promotion metric. List available recipes, then run in this sequence using fresh output directories:

    ldt_acquisition_screen_bench(roots=8)
    ldt_acquisition_transfer_gym(count=1, repeats=1)
    ldt_acquisition_transfer_gym(count=8, repeats=3)

CLI equivalent (substitute fresh operator-owned output paths):

    python -m datagoblin.ldt.acquisition_screen_bench --roots 8 --out runs/filt15-smoke
    python -m datagoblin.ldt.acquisition_transfer_gym --count 1 --repeats 1 --out runs/filt16-smoke
    python -m datagoblin.ldt.acquisition_transfer_gym --count 8 --repeats 3 --out runs/filt16-public

If the 8-root campaign passes and budget remains, run count=24,repeats=3 once. Do not change public fixture seeds to manufacture a win. The fixture includes a known two-state cover with clean, rejected-proof repair, and padding traces, additional distinct finite-machine languages, a duplicate receipt, a tampered membership result, a non-train claim, and a deliberately colliding train/dev semantic identity. Every arm uses the exact same immutable receipt file. The gym captures via the existing Service, replays via rollout_audit.export, and switches only the batch selector. The legacy comparison reproduces rank-then-afford selection using incremental remaining-budget accounting rather than the original repeated affordable() overhead. The actual existing proof verifier, mandatory signature acquisition and conformance path remain intact.

## Gate A

Require status=pass, byte_digest_parity=true, nonvacuous_cover_selection=true, nonempty_acquisition_export=true, negative_controls_pass=true, and training_ready=false/promotion_eligible=false. Verify every run has identical trace digest, five output digests and manifest. The files are sft.jsonl, repair_candidates.jsonl, acquisition_candidates.jsonl, acquisition_audit.json, manifest.json. The comparison is digest parity of the complete artifacts; ephemeral intermediate files are removed. A mismatch fails the integration. An empty acquisition export or zero exercised cover selection is inconclusive.

Report selector_calls, effect_reads, selector_cpu_ns, total CPU/wall ns, membership calls and symbols, accepted/rejected counts and reason codes; compare per-repeat times against the legacy and scan controls, and disclose any slowdown. Run full python -m pytest and Ruff before handoff. A correctness pass alone grants no acceleration or training claim. No automatic promotion. Fix at most one localized integration defect and rerun the identical failing case; preserve the failure receipt.

## Stage B: actual local agent receipts

Only proceed if Gate A passes and the operator has supplied a permitted, immutable custody manifest and raw LDT receipts, or an approved local Inkling-2-Mini endpoint plus existing receipt-capture workflow and a train-only task inventory. If any is missing, finish Stage A and report BLOCKED with the missing item. Never infer endpoint URLs or read private test configurations. Do not request a remote model or use a fixture response as a live rollout. Use the existing LDT skill, ledger approval and receipt replay; no new authority bypass. If generating new live receipts, use at most 8 distinct train-root investigations on the approved local endpoint, only if the operator's resource wrapper permits them, with existing query, symbol and tool limits. Preserve clean, rejected-proof and repaired receipts. Do not tune on independently held confirmation roots.

Run a private parity check on the existing artifacts:

    python -m datagoblin.ldt.acquisition_transfer_gym --custody /operator/private/custody.json --receipts /operator/private/receipts.jsonl --repeats 1 --out /operator/private/filt16-audit

The path arguments are placeholders; substitute only supplied operator-local paths. Or use the registered ldt_acquisition_transfer_audit recipe when permitted by GDK path custody. Private qualification uses the existing audit input limits and default export caps (128 trajectory/repair rows, 256 acquisition rows). The gym compares all candidate files and returns aggregate status and digests. It does not retain or publish private candidate rows. Input files must remain immutable for the duration of the run. Keep private reports and raw traces out of Git.

If the private result is inconclusive because no cover selection was exercised, do not claim transfer parity. Use only another already-approved bounded, cover-bearing train receipt panel or stop.

## Stage C: student transfer, conditional on Gate B

Only with explicit local training permission, approved checkpoint and CPU-compatible runner, invoke the existing receipt export (not the parity gym) and the established curation pipeline:

    python -m datagoblin.ldt.rollout_audit --custody /operator/private/custody.json --receipts /operator/private/receipts.jsonl --out /operator/private/filt16-candidates --include-repairs --include-acquisition
    python -m datagoblin.hillclimb.curate --inputs /operator/private/filt16-candidates/sft.jsonl /operator/private/filt16-candidates/repair_candidates.jsonl /operator/private/filt16-candidates/acquisition_candidates.jsonl --out /operator/private/filt16-curated --max-per-root 4

Keep proposal-conditioned acquisition actions, independently replayed proof trajectories and repair targets distinguishable. Only admit train-split roots under complete semantic/lineage custody and rights review. The existing curator does not authorize training. Freeze candidate pool, exact tokenizer, fixed token and fit compute budgets, and selection policy before running paired uniform versus proposed filtration selection with a Baby Goblin/approved student. Use the established runner and independent approval gate; if no supported runner or model is available, stop at eligible candidates. Do not merge or promote based on synthetic results, selector speed, or a training loss reduction. Confirm on independently sealed root families against uniform, calibrated greedy and the best existing certificate-aware controller; include real verifier outcomes, coverage, cost and paired uncertainty.

## Deliver

Return the branch and SHA, CI status, stage-by-stage pass/fail/blocked, counts and selector and end-to-end costs, exact digest-parity result, and any eligible train-only artifacts (operator-local paths). Include resource receipts (CPU, wall, peak RSS, zero or actual permitted GPU/model calls), negative outcomes and the first unresolved gate. Commit only source, tests, documentation, and scrubbed aggregate public receipts. No model weights, private receipts, generated rows, private fingerprints, local paths, credentials or hidden roots in Git. Keep PR #263 draft until its base and qualification are reviewed. Stop at the first genuine blocker rather than continuing speculative synthetic tuning.
