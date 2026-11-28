# DG-SRS-01: Scientific Reasoning Suite for Model Training

Status: first implementation; offline tests and local campaign preparation pending. Stacked on DG-COTP-03 (PR #127). This is a scientific companion to actual DataRecipe / native training-config identities, not a replacement for DataRecipe, ResearchMembrane, training runners, or the existing research gyms. All proposals remain advisory. No training changes, model execution, API calls, or scientific discoveries are implied by creating a dossier.

## Scientific objective

Learn to investigate *why a training recipe works* and how to choose a subsequent experiment. A dossier is attached to the immutable recipe bytes, actual checkpoint, corpus release and reviewed research context. It evolves by append-only proposal / independent observation / revision records. A recipe may have multiple checkpoint dossiers and follow-up branches without mutating its original bytes.

The researcher must use the model's actual architecture and measured results. Distinguish physical blocks, recurrent visits, executed blocks, unique weights, FLOPs, processed nonpadding positions, and loss-bearing labels. For the active Aleph direct-A recipe, the source handoff describes ten shared reasoning blocks, two reasoning visits, one answer visit, and 24 executed blocks; ten reasoning blocks are not ten recurrent visits. The 10M A100 receipt is engineering evidence. The historical four-operator ALEPH proposal is a separate architecture. Treat alternative recipes as candidates requiring independent approval.

## Seed catalog

`configs/dg_srs_01/seed_catalog.json` contains 16 research cases and 16 unique exact Git blob pins across DataGoblin, LoopedTransformers, BPD, HybridTRMLDT and EvalMath. They reference the strict-1B recipe, 10B curriculum and Colab handoff, completed engineering pilot, RLT supervision and routing, module lab, INK-ROUTE-01, LBF-19 referee audit, NC-08, HRM review, Storyworld planning and EvalMath's power guidance.

The catalog defines candidate alternatives and named metrics/units. These are 16 proposed research cases, not 16 completed runs. Expand to 100 distinct actual recipes/configurations using the local gym registration and run directories: RLT schedule/placement, BPD passwise targets, activation funnels, loss-factorial, TRM/LDT, MMS, FUSE, Floodgates, Lean, Storyworld, data mixture, backend and checkpoint continuation. For each, pin the real recipe/report source, preserve its measured or proposed status, deduplicate by recipe configuration hash, and retain historical failures. Do not fabricate recipes or present parameter sweeps as separate discoveries. Prefer source-grounded cases over achieving the target count.

## Dossier contract

Each Fable response returns public scientific writing in twelve substantial sections: theoretical foundations, architecture analysis, mechanistic hypotheses, learning dynamics, alternatives, quantitative forecasts, intervention design, counterfactual analysis, failure analysis, scientific continuation, formal mathematics, literature synthesis.

Structured companions include competing hypotheses and falsifiers, at least two feasible alternative actions, a concise decision proxy, a declared primary endpoint and meaningful effect size, paired independent units, separate matched-token/matched-compute designs (or explicit infeasibility), resource and stopping rules, forecasts with units and confidence intervals, at least four counterfactual decisions, and an inventory of claims. The verifier checks structure and hashes; independent scientific review checks substance. No keyword/length score is treated as correctness. Model-derived proofs and mathematical claims remain candidates.

A real experiment uses the existing gym on a separately approved frozen checkpoint/recipe. Keep proposed and executed actions separate. Preserve primary and failed arms. An independent reviewer supplies the metric value, unit, artifact hash, selector, independent unit and root count. The observation join checks hashes and scope identifiers, but the reviewer must confirm the numerical extraction, independence and chronology. It does not execute a trainer or parse arbitrary gym outputs. No sealed confirmation data enter prompts.

Retrospective records may explain previously observed failures and generate counterfactual scientific analyses. They cannot be counted as prospective calibration. New forecasts require a genuinely frozen prospective input and subsequently acquired independent development observations. A digest and a chronology attestation are not a trusted timestamp or cryptographic proof of acquisition order.

## Offline workflow

From the repository root, with the normal DataGoblin dev environment:

```sh
python -m pytest tests/test_dg_srs_01.py -q
python scripts/run_dg_srs_01.py --help
```

Create a private checkouts JSON mapping the full repository names in the catalog to local checkout paths. For the initial historical direct-A case, use the supplied `configs/dg_srs_01/example_aleph_10m_snapshot.json`. It deliberately leaves checkpoint and data manifest hashes null because the runtime artifacts have not been inspected by this branch. For a prospective case, obtain both actual SHA-256 identities and real position, label, backend, architecture and metric data from the local run. Unknown fields must be explicit, never imputed as observations.

Example for SRS-001:

```sh
python scripts/run_dg_srs_01.py draft-review --root SRS-001 --kind training_config --recipe training/data/aleph_10b_mix.json --snapshot configs/dg_srs_01/example_aleph_10m_snapshot.json --checkouts LOCAL_CHECKOUTS.json --out runs/srs01/001-review.json
```

Review the generated source excerpts and the actual recipe/snapshot for privacy, rights and hidden evaluator answers. Approve only safe substantive excerpts and add reviewer identity and review note at the top level and for every source. The draft starts unapproved. Edit excerpt line ranges/digests if necessary; the prepare command re-reads exact pinned Git blobs and checks bytes. A human source review is required because keyword filters cannot certify absence of leaked answers. The local checkout mapping is private and not included in the actor packet.

```sh
python scripts/run_dg_srs_01.py prepare --root SRS-001 --kind training_config --recipe training/data/aleph_10b_mix.json --snapshot configs/dg_srs_01/example_aleph_10m_snapshot.json --review runs/srs01/001-review.json --mode retrospective --out runs/srs01/001
python scripts/run_dg_srs_01.py request --case runs/srs01/001 --round 1 --out runs/srs01/001-r1-request.json
```

For native DataRecipe YAML/JSON use `--kind DataRecipe`; the canonical domain class is imported and the mixture total checked. This is companion-level validation, not the ResearchMembrane authorization gate. For a new checkpoint or changed configuration create a new case. The original case cannot be overwritten. Future expansion should make the training runner emit the snapshot automatically at each checkpoint save, without changing its training logic.

## Fable pilot (explicitly held)

Use the existing DG-COTP-02 shared budget ledger, never a fresh ledger that forgets existing spend. Confirm current promotional eligibility, remaining balance, prices, and an independent provider-side spending cap. No paid API execution is authorized by this commit. Use high effort with 36,000 maximum output tokens, including billed adaptive thinking. The first wave should be four cases: native direct-A continuation (001), tied depth (002), exact intermediate labels (004), and passwise causal targets (005 or 006). A second dependent wave follows actual reviewed gym results, not invented observations. Keep the original $80 campaign cap and $8 reserve if using that campaign's remaining credits; reconcile any other spending first.

The CLI allows at most eight requests per submission, checks approved request digests, estimates the maximum charge using the inherited token-count heuristic, and enforces a per-submission cap against the existing ledger. These estimates are not a provider-side hard guarantee. Use one operator process for the shared ledger (the SRS lock does not protect unrelated COTP processes). Reconcile ambiguous requests manually before resubmitting. Credentials remain in the local secret store; never commit raw packets or logs containing private material.

```sh
python scripts/run_dg_srs_01.py submit --ledger PATH_TO_EXISTING_BUDGET_LEDGER --requests REQUEST_JSON --approved-request REVIEWED_REQUEST_SHA256 --max-new-usd OPERATOR_APPROVED_CAP --confirm-paid --out runs/srs01/batches
python scripts/run_dg_srs_01.py collect --ledger PATH_TO_EXISTING_BUDGET_LEDGER --batch-id PROVIDER_BATCH_ID --out runs/srs01/batches
python scripts/run_dg_srs_01.py import-batch --case runs/srs01/001 --round 1 --results COLLECTED_RESULTS_JSON --ledger PATH_TO_EXISTING_BUDGET_LEDGER
```

Repeat collection when needed. Incomplete responses and malformed JSON are retained for diagnosis; no fallback research or prediction is invented. For an operator-supplied response, `freeze --case CASE --response VISIBLE_JSON --provider PROVIDER --model MODEL` preserves an explicit operator attestation.

## Actual gym feedback and scientific continuation

For each selected comparison, run existing verifiers/gyms only with appropriate separate execution approval. This module never runs arbitrary teacher-authored code or writes a training configuration. Use an independent local reviewer to prepare a receipt:

```json
{
  "freeze_sha256": "FROM_FROZEN_JSON",
  "recipe_sha256": "FROM_PACKET",
  "checkpoint_id": "FROM_SNAPSHOT",
  "checkpoint_sha256": null,
  "split": "development",
  "independent_review": true,
  "reviewer": "REVIEWER",
  "review_note": "Explain metric extraction, matched scope, missingness and provenance",
  "chronology_attested": false,
  "measurements": [
    {
      "action_id": "REGISTERED_ACTION",
      "metric_id": "REGISTERED_METRIC",
      "unit": "REGISTERED_UNIT",
      "value": 0.0,
      "independent_roots": 1,
      "independent_unit": "DECLARE_ACTUAL_UNIT",
      "artifact_path": "relative/path/to/actual/receipt.json",
      "artifact_sha256": "ACTUAL_FILE_SHA256",
      "artifact_selector": "JSON path or exact table locator"
    }
  ]
}
```

The numeric fields in this example are placeholders, not measurements. For prospective scoring, use the actual hashes and independent chronology attestation. Retain underpowered measurements with their status; do not silently convert them to confirmations.

```sh
python scripts/run_dg_srs_01.py observe --case CASE --receipt REVIEWED_RECEIPT.json --artifacts LOCAL_ARTIFACT_ROOT
python scripts/run_dg_srs_01.py request --case CASE --round 2 --out ROUND2_REQUEST.json
```

The revised dossier returns all twelve sections, claim-by-claim candidate updates, the forecast analysis, new decision proxy and a proposed next-recipe change or hold. Use `import-batch --round 2` or `revise --case CASE --response RESPONSE_JSON` then `render --case CASE --out PRINT.md`. Neither the original recipe nor the checkpoint is altered.

## EvalMath and evidence authority

`power --spec DEVELOPMENT_PILOT.json --out POWER_RECEIPT.json` invokes the existing COTP mechanistic-resolution preflight adapter, whose bounded inputs must match its declared scale (use an explicit justified normalization for quantities outside its unit interval). Its result is a planning receipt only. A separate claim ledger (one row per frozen claim, independent evidence receipt and scope attestation) can be audited with `audit --case CASE --ledger CLAIM_LEDGER.json --artifacts LOCAL_ARTIFACT_ROOT --out CLAIM_AUDIT.json`. The inherited evidence-v2 module checks exact claim joins, artifact bytes and scope flags. No verifier count is relabeled as a scientific discovery count.

## Next campaign integration

Generate research dossiers at selected checkpoint boundaries after the underlying checkpoint and metrics are verified: 100M, 200M, 500M, 1B and later milestones as applicable. These are proposed research checkpoints; the actual Aleph handoff defines its own training schedule. A separate decision suite asks the researcher to choose next actions under counterfactual evidence, compute budgets, failed objectives, recurrence regressions or unreliable evaluation. Ground decision quality in independently observed outcomes or exact finite oracles where available. Use blinded historical replay when outcomes can be withheld and prospective evaluation for claims of forecasting skill. Evaluate eventual open-teacher transfer on family-disjoint tasks with actual decision-proxy supervision.

All Fable outputs are research-only. Do not export them, paraphrases, or derived teacher targets into student training unless the applicable agreement expressly authorizes the use. Open-teacher collection is a separate permissions-reviewed workflow. No promotion, automatic recipe patch or architecture claim follows from generating a print.

## Status & completed suite deliverables

- **Offline tests & lint:** `tests/test_dg_srs_01.py` and `tests/test_dg_srs_01_suite.py` pass offline; `ruff check` passes cleanly.
- **100-configuration catalog:** `configs/dg_srs_01/expanded_catalog_100.json` (100 distinct source-grounded configs across DataGoblin, LoopedTransformers, BPD, HybridTRMLDT, EvalMath, Compactification-Theory) and `reports/dg_srs_01/recipe_inventory_manifest.json` (`100/100` unique config hashes & Git blob pins, 10 retained failures).
- **Prospective Aleph dossier:** `configs/dg_srs_01/aleph_candidate01_recipe.json` (verbatim SHA-256 `58fd8c28...`) and `configs/dg_srs_01/aleph_step341_prospective_snapshot.json` (live read-only step 341 / 89.17M positions TPU v5e-1 snapshot, ongoing pretraining untouched).
- **Wave-1 Fable 5.2 requests (HELD):** 4 reviewed high-effort `36,000`-token requests (`SRS-001`, `SRS-002`, `SRS-004`, `SRS-006`) under `reports/dg_srs_01/wave1_fable_requests/` and preflight receipt `reports/dg_srs_01/fable_wave1_preflight.json` (`paid_calls_executed: 0`, estimated max batch `\$3.1144` vs `\$28.6153` remaining usable in the shared DG-COTP budget ledger).
- **Gym adapters, EvalMath planner, checkpoint hooks & benchmark:** `src/datagoblin/training_gym/dg_srs_01_{catalog,gyms,hooks,benchmark}.py`, `scripts/build_dg_srs_01_suite.py`, `reports/dg_srs_01/{gym_adapter_receipts.json,evalmath_experiment_plan.json,research_decision_benchmark.json,checkpoint_lineage_demo/,open_teacher_lane/,DG_SRS_01_REPORT.md}`.
- **Pending:** Operator confirmation of Anthropic promotional credit eligibility and explicit authorization before running `scripts/run_dg_srs_01.py submit --confirm-paid`, followed by step-383 (100M) held-out dev panel observation and Round-2 continuation.
