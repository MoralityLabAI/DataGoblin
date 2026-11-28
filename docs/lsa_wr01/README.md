# LSA-WR-01: work-problem-conditioned architecture and data recipes

Status: **Executed end-to-end across all 8 work-problem families × 2 rounds (PR #137).** Completed regression qualification (`14/14` passing + offline mock tournament), reconciled all prior API expenditure (`$25.2539`), executed 8 Round-1 task-conditioned Fable investigations + 64-model CPU 4-cell factorial tournaments (`AA/AB/BA/BB` × seeds `137`, `163`), and executed 8 dependent Round-2 Fable revisions + 64-model fresh-seed validation tournaments (**128 real PyTorch CPU models total**, zero VRAM, live Aleph untouched, `teacher_data_included: false`).

## Executed Campaign Summary & Deliverables

- **Research Report & Full Scientific Prints (R1 + R2, All 8 Families):** [LSA_WR_01_RESEARCH_REPORT.md](../../reports/lsa_wr01/LSA_WR_01_RESEARCH_REPORT.md) (`custody: research_only`, `training_eligible: false`)
- **Campaign & Reconciled Batch Receipt:** [campaign_receipt.json](../../reports/lsa_wr01/campaign_receipt.json) (`sha256: c2a282663d6c...`; `160/160` exact work-problem probes solved across R1+R2; `16/16` exact `0`-error parameter & visit forecasts; `16/16` native `LoopedTransformers @ f86175f6...` LSA identity verifications; `LSA-WR-01` batch spend `$6.7642`, shared reconciled ledger total `$32.0180 / $129.00` usable, `$8.00` reserve intact)
- **Per-Family Frozen Proposals, Probe Scores & 4-Cell Tournament Receipts:** [reports/lsa_wr01/round1/](../../reports/lsa_wr01/round1/) and [reports/lsa_wr01/round2/](../../reports/lsa_wr01/round2/)
- **Independent Corpus Export Manifests (`teacher_data_included: false`):**
  - [independent_train_manifest.json](../../training/data/lsa_wr01/independent_train_manifest.json) (`256` rows)
  - [independent_dev_manifest.json](../../training/data/lsa_wr01/independent_dev_manifest.json) (`128` rows)
  - [independent_ood_manifest.json](../../training/data/lsa_wr01/independent_ood_manifest.json) (`128` rows)
- **Qualified 7-Source Context:** [source_context_qualified.json](../../configs/lsa_wr01/source_context_qualified.json) (retains all 7 pinned LoopedTransformers LSA/LSAD/LBF-11/LOCAL_SCALING & EvalMath SyntheticFoundry/ProofCompactBench excerpts; omits excerpts 8–10 that caused 0-token provider input refusals, transparently archived in `campaign_receipt.json`)

This gym uses the existing [Loop Schedule Algebra](https://github.com/MoralityLabAI/LoopedTransformers/blob/f86175f6a31c4d64f86f773df8e5cd78b70e5684/reports/looped_transformer_algebra_v0.md) and [LSA-02 typed architecture calculus](https://github.com/MoralityLabAI/LoopedTransformers/blob/f86175f6a31c4d64f86f773df8e5cd78b70e5684/docs/lsa_typed_architecture_calculus_v0.md), rather than inventing a competing notation.

## Scientific question

Given a class of work problems, can a scientific architect predict which recurrent computation and which data mixture jointly improve held-out performance? Prior LSAD v1 found zero qualifying novel dispatch schedules after three-seed replication. LBF-11 and the HRM/flat Lean comparisons caution against presupposing benefits of recurrence or intermediate losses.

The actor receives the registered mathematical contracts, ten exact work probes, the bounded architecture grammar, the frozen experimental budget, and ten source-pinned research excerpts in configs/lsa_wr01/source_context.json. The actor must solve the probes, formulate an architecture, predict actual trained-model results, and provide an executable training mixture plus a larger research data plan. The verifier freezes the complete proposal before scoring or fitting anything.

## Architecture

A = (S, Phi, w, rho, g, sigma, pi).

- S = (x,h,z), immutable input token stream and two mutable two-slot workspaces.
- Phi: 1..4 trainable physical modules, each attention and MLP.
- w: finite execution word of 2..12 applications, explicit read/write symbols. Example: (L^2.H)^2.
- rho: per-module rational residual coefficients for each of two residual sublayers.
- g: parameter-visible and state-retained last-k suffix; detached mutable prefix. Input may be read again by suffix visits.
- sigma: zero-based loss attachment sites, including the final visit.
- pi: no cross-example carry in this first grammar.
- Additional model context: width, declared readout register, fixed vocabulary/context.

This is a bounded trainable subset of LSA-02, not a compiler for arbitrary lattices, adaptive clocks, LoRA, or episodic plasticity. Unsupported constructs fail validation. The operator supplies the trusted LoopedTransformers checkout. Native LSA classes are loaded from the exact pinned Git archive without moving its HEAD. The independent bounded parser must agree with the upstream expanded word. Native canonical algebra hash and full architecture hash are retained separately.

A model learns an integer answer from the two-slot readout. Unique parameter count is P = 326d + 32 + K(8d²+11d). The default illustrative candidate has d=32, K=2, six visits, P=27,552. The actual model counter must agree. No architecture is considered globally novel merely because its word differs from the baseline. Candidate with identical native algebra hash is rejected.

## Eight work-problem families

| Family | Exact independent targets | Research connection |
| --- | --- | --- |
| pointer | iterated functional graph; full-map composition check | loop depth / pointer chasing |
| modular | affine modular recurrence; closed geometric sum | algorithmic recurrence |
| xor | nibble XOR; bitwise parity check | loop aliasing and compositional operations |
| horn | synchronous Horn closure; derivation-height DP | Lean proof-state propagation proxy |
| dag_peak | optimal allocation peak; subset DP vs execution-order DFS | ProofCompactBench scheduling |
| retention | maximum feasible retained intervals; occupancy DP vs subset enumeration | proof memory / RAM budgets |
| belief | exact MAP with persistent source identities; independent count formula | EvalMath shared evidence |
| revocation | XOR of kept contributions; bitwise oracle | revocation and sufficient memory proxy |

These are finite independently specified proxies for the original work problems. Horn tasks are not native Lean certification, DAG peaks are not measured RAM, revocation masks are supplied up front, and the belief tasks do not claim to solve arbitrary causal inference. Train complexity 3/4, development 5/6, OOD 7/8; OOD is a public depth/size shift, not an unseen family or sealed confirmation.

Prepare generates all planned training/evaluation data independently and freezes their digests in a host-only record. Exact input identities are disjoint across splits and the ten actor-visible probe roots. Do not give the host record, gold, or actual dev/OOD task instances to the actor.

## Data recipe

The executable pilot recipe specifies integer per-family weights summing to 1000, mixed or easy-then-hard depth curriculum, and optional intermediate-loss weight. Intermediate labels on the six trace-capable families come from the independent algorithm and are indexed by the fractional execution position. DAG and retention receive final-only targets. This loss is a hypothesis about useful learning signals, not a theorem that latent visits implement corresponding algorithm steps.

The separate scale recipe allocates a configurable unique-token target (1M/10M/20M/100M) among independently authorized work-problem data, checked owned Lean, exact EvalMath, procedural worlds, native repair, and permitted general text. Each lane specifies a verification gate, holdout rule, objective, and repeat cap. Target token counts are plans until measured using the frozen Aleph tokenizer. No automatic admission or Aleph pretraining changes.

The four-cell experiment is a factorial:

| Cell | Architecture | Data recipe |
| --- | --- | --- |
| AA | Candidate | Proposed |
| AB | Candidate | Uniform |
| BA | Matched cyclic baseline | Proposed |
| BB | Matched cyclic baseline | Uniform |

Control matches width, module count, parameter count, forward visits and loss site availability; input reads and gradient policy may differ by design. The uniform recipe has equal weights and terminal-only loss. Within recipe and seed, training examples and order are identical, and common named parameters start from the same initialization. Report actual token positions, gradient-visible visits, attention key slots and wall time; do not claim exact FLOP matching. Fixed optimizer and update count. Report target-family and macro accuracy, factorial effects and forecast errors, with censored cells preserved.

## Execute (CPU only)

Install the DataGoblin dev and neural dependencies. Set LSA_ROOT to the local trusted LoopedTransformers checkout containing the pinned commit. The upstream repo may be private; no downloading credentials or changing its HEAD.

    python -m pytest tests/test_lsa_wr01.py -q
    python scripts/run_lsa_wr01.py prepare --family horn --count 2 --eval-count 2 --steps 2 --seeds 137 --out runs/lsa_wr01/smoke
    python scripts/run_lsa_wr01.py freeze --mock --request runs/lsa_wr01/smoke/request.json --host runs/lsa_wr01/smoke/host.json --lsa-root PATH_TO_LOOPEDTRANSFORMERS --out runs/lsa_wr01/smoke/frozen
    python scripts/run_lsa_wr01.py train --frozen runs/lsa_wr01/smoke/frozen/frozen.json --lsa-root PATH_TO_LOOPEDTRANSFORMERS --out runs/lsa_wr01/smoke/fit

Mock is a plumbing check only, no provider usage. For real studies, prepare one request per target family; choose a fresh registered data seed and a bounded pilot. Suggested first wave: horn, dag_peak, belief, revocation. Start with medium effort and 16,384 maximum output tokens, use high effort only after inspecting visible-output completion. No automatic paid retry on truncation. Cost estimates use the existing shared budget ledger; confirm provider balance, expiration, current rates, reconcile all synchronous campaigns, and preserve the reserve before any submission.

    python scripts/run_lsa_wr01.py prepare --family horn --data-seed 81001 --probe-seed 91001 --steps 100 --count 32 --eval-count 16 --seeds 137 163 --out runs/lsa_wr01/horn_r1
    python scripts/run_lsa_wr01.py submit --request runs/lsa_wr01/horn_r1/request.json --approved-sha EXACT_REVIEWED_REQUEST_SHA --ledger EXISTING_SHARED_LEDGER --max-new-usd APPROVED_CAP --confirm-paid --out runs/lsa_wr01/horn_r1/batch
    python scripts/run_lsa_wr01.py collect --ledger EXISTING_SHARED_LEDGER --batch-id ACTUAL_BATCH_ID --out runs/lsa_wr01/horn_r1/batch
    python scripts/run_lsa_wr01.py freeze --request runs/lsa_wr01/horn_r1/request.json --host runs/lsa_wr01/horn_r1/host.json --results runs/lsa_wr01/horn_r1/batch/results_ACTUAL_BATCH_ID.json --lsa-root PATH_TO_LOOPEDTRANSFORMERS --out runs/lsa_wr01/horn_r1/frozen
    python scripts/run_lsa_wr01.py train --frozen runs/lsa_wr01/horn_r1/frozen/frozen.json --lsa-root PATH_TO_LOOPEDTRANSFORMERS --out runs/lsa_wr01/horn_r1/fit

Collect returns current status if not ended. When ended, it writes raw provider-returned JSONL bytes to gzip **before** parsing, including all returned content blocks and truncated responses. The raw digest binds the normalized record. It cannot recover private reasoning that was never returned. Do not commit runs/lsa_wr01. Existing runs/ ignore rule applies. One shared ledger writer at a time. Use a process-tree RAM cap; wall deadline is soft between stages. No GPU allocation and no live Aleph changes.

Dependent continuation: call prepare with --prior-frozen and --prior-report pointing to the first frozen.json and fit/report.json, new data/probe seeds, same family and budget. The new request receives prior forecasts and aggregate independently measured results, no per-root evaluator gold. The earlier forecast stays frozen. Public OOD used for feedback becomes development evidence; use fresh sealed structural families for any promotion claim.

## Independent corpus export

    python scripts/run_lsa_wr01.py export --split train --seed 81001 --count 32 --out runs/lsa_wr01/independent_train
    python scripts/run_lsa_wr01.py export --split dev --seed 81001 --count 16 --out runs/lsa_wr01/independent_dev
    python scripts/run_lsa_wr01.py export --split ood --seed 81001 --count 16 --out runs/lsa_wr01/independent_ood

Each export separates public inputs and independently computed gold and hashes both. Training eligibility requires independent source/lineage review; dev/OOD evaluation-only. Never export Fable responses, forecasts, work-probe answers, or attributed prose as student labels. Only the bounded architecture and recipe configuration direct training. This experiment makes no model-provider training-rights claim.

The next stage should measure actual architecture-specific effects on native Lean and EvalMath adapters and add typed recurrent memory and certified stopping under explicit new contracts. Keep the finite task campaign intact.
