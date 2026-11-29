# DG-LEAN-01: Lean Foundry and recurrent proof transformer

Status: **Executed end-to-end (PR #133).** Refreshed owned Lean source inventory, collated & published consolidated independently verified corpus to Hugging Face, completed Fable Round-1 architecture selection (`reread`), executed real CPU PyTorch training (`8/8` matched cells across `flat`, `tied`, `untied`, `reread` × seeds `137`, `163`), ran independent Lean 4.35 kernel-verified proof search (`312/312` closed proofs certified with zero axioms), and completed Fable Round-2 dependent scientific critique (`FRT-v2` + novel objectives `L_A/L_B/L_C/L_D` + next arm `value_aux`). All Fable artifacts remain strictly `research_only` (`training_eligible: false`); model training used exclusively independently verified Lean datasets (`teacher_data_included: false`). Zero GPU allocations, zero new purchases, live Aleph pretraining untouched.

## Executed Campaign Summary & Deliverables

- **Consolidated Verified Corpus (HF):** [AlephFunk/dg-lean-01-consolidated-corpus](https://huggingface.co/datasets/AlephFunk/dg-lean-01-consolidated-corpus) (`commit 7539f3bfde63207424fde4b76ef8f861c7a72383`; `40,122` certified roots, `366,164` action-ranking rows = `319,463` train + `6,153` dev + `40,548` reserved tests across `lcgrt_v1`, `lcgrt_mirror`, and `mathlib_pilot`; `0` cross-split leaks; `481.18 MB` uncompressed)
- **Scrubbed Repo Manifests & Receipts:**
  - [consolidated_corpus_manifest.json](../../training/data/lean_foundry/consolidated_corpus_manifest.json)
  - [refreshed_source_inventory_manifest.json](../../training/data/lean_foundry/refreshed_source_inventory_manifest.json) (`35` owned checkouts, `393` tracked Lean paths / `393` unique Git blobs / `28.57 MB`) & [refreshed_source_inventory.jsonl](../../training/data/lean_foundry/refreshed_source_inventory.jsonl)
  - [bpd_lg02_lean435_receipt.json](../../training/data/lean_foundry/bpd_lg02_lean435_receipt.json) (`384` cases = `192` positives + `192` negative refutations; `6/6` Lean files verified clean by Lean 4.35)
- **Scientific Monograph, Training Results, Model Config & Lean 4.35 Receipts:**
  - [DG_LEAN_01_MONOGRAPH.md](../../reports/dg_lean_01/DG_LEAN_01_MONOGRAPH.md) (`custody: research_only`)
  - [campaign_receipt.json](../../reports/dg_lean_01/campaign_receipt.json) (reconciled `$2.7383` sub-ledger spend across `8` requests)
  - [pilot_r1_protocol.json](../../reports/dg_lean_01/pilot_r1_protocol.json) & [pilot_r1_report.json](../../reports/dg_lean_01/pilot_r1_report.json) (`flat` `0.7812` K=4 top-1 / `0.7475` mirror vs `untied` `0.7764`, `reread` `0.7754` at `3.35x` wall time, `tied` `0.7744`)
  - [search_r1_report.json](../../reports/dg_lean_01/search_r1_report.json) & [search_r1_receipts_summary.json](../../reports/dg_lean_01/search_r1_receipts_summary.json) (`312/312` closed proofs Lean 4.35 kernel-certified with zero axioms; `flat` `389–403` actions vs `lexical` `428` and `shortest_oracle` `203`)
  - [model_config.json](../../reports/dg_lean_01/model_config.json), [decision_r1_frozen.json](../../reports/dg_lean_01/decision_r1_frozen.json), and [decision_r2_critique.json](../../reports/dg_lean_01/decision_r2_critique.json)

## Corpus inventory and ownership

DataGoblin already contained a November 19 audit of all 224 enumerated MoralityLabAI/patrickdugan default-branch repositories: 21 contained 1,219 Lean paths totaling 84,889,171 bytes. Seven enormous certificates account for 74,515,825 of those bytes. These are source counts, not token or certified proof counts.

This branch adds `training/data/lean_foundry/source_catalog.json`, copies the upstream LCGrt-v1 manifest with 26,800 reported certified theorems (24,000 train theorems and 163,124 training proof states), and commits a small actual source-reference sample across six repositories in `reference_seed.json`. The sample is quarantined; its original Git blobs are recorded. It is not a verified training release. The LCGrt gzip JSONL shards (reported 27 MB) reside on the workstation, not Git. Retrieve the actual manifest-bound shards locally; do not replace them with example_record.json.

Priority sources:
- LCGrt-v1, mirror/dependency-depth and Mathlib trace packs from LoopedTransformers. Keep original evaluation splits and the historical c4 archive evaluation-only.
- DataGoblin checked-candidate packs from the native Lean/RLT/LDT proof repair and pool audits.
- BPD-LG-02 (EvalMath canonical kernel audit, mirrored in BPD/LoopedTransformers). Regenerate the pinned audited version rather than conflating it with the older, failed BPD-LG-01-v2 fixture.
- MathCan/RH and other native Lean exports, HybridTRMLDT Cogentic, Compactification-Theory refutation gyms, EvalMath proof-fidelity and formal traces, and all other owned Lean repos.
- Raw Lean declarations, theorem statements, proof scripts, checked negative refutations, proof-state transitions, generated numeric certificates, and reference source are different record kinds. Never count mirrored files or proof certificates as independent new theorem examples.

The implemented adapters handle LCGrt shards and existing checked-candidate packs. Other trace exports need a versioned adapter or conversion into a genuinely checked pack. No parser or heuristic assigns kernel labels to raw Lean files. Never include GoblinWorld, COTP, SRS, or other Fable research-only material in the training corpus, including Lean generated by those campaigns.

## Local collation

Use the local repository parent directories and original archive paths. All paths stay local in gitignored run directories. From this branch:

```sh
python -m pytest tests/test_lean_foundry.py -q
python scripts/run_lean_foundry.py discover --roots PATH_TO_OWNED_REPOSITORIES --out runs/dg_lean01/checkouts.json
python scripts/run_lean_foundry.py scan --checkouts runs/dg_lean01/checkouts.json --out runs/dg_lean01/source_scan
```

Discovery reads Git remote origin names from supplied directories and rejects ambiguous checkouts. Scan records every tracked .lean path at HEAD with repo, commit, blob, bytes and lane. Missing repos are explicit. To cover all 224 previously enumerated repos plus newly created repos, supply their local checkouts or otherwise obtain the tracked Git trees with the operator's authenticated source inventory. This implementation does not clone missing repositories. The optional `--approved-sources` file lists exact {repo,commit,path,approved_for_reference_copy,reviewer,rights_basis} rows under sources; the scanner only copies approved normal-sized reference blobs, retaining separate quarantine for likely evaluation/research-only/certificate paths. Filename heuristics are insufficient for permissions; independent content review is required.

Create an admission JSON using actual local paths:

```json
{
  "sources": [
    {
      "id": "lcgrt_v1",
      "adapter": "lcgrt_shards",
      "manifest": "ABSOLUTE_PATH_TO_LCGrt_v1_manifest.json",
      "manifest_sha256": "EXACT_SHA256_OF_LOCAL_MANIFEST",
      "approved_for_training": false,
      "research_only": false,
      "teacher_derived": false,
      "reviewer": "",
      "rights_basis": "",
      "lineage_review": "",
      "evaluation_only": false
    }
  ]
}
```

Verify the source rights, known reserved families and upstream shard hashes, fill reviewer fields, then explicitly admit the approved independent source. For checked candidate packs set adapter to checked_candidate_pack_v1 and provide a stable lineage_namespace. Preserve original archive splits. Audit alpha-renamed and structural duplicates across distinct generator families beyond the exact/lineage check, and retain all protected roots outside training.

```sh
python scripts/run_lean_foundry.py collate --admission LOCAL_ADMISSION.json --out runs/dg_lean01/pack
```

The two-pass intake validates manifest/shard hashes, archived kernel evidence and candidate joins, preserves original split identities, quarantines exact cross-split statements/lineages, and deduplicates visible task/candidate identities. It streams full payloads on the second pass. Training and development are separate JSONL files; development proof graphs are evaluator-only. The actual row counts, source counts and digest are in manifest.json. Count actual Aleph tokens separately using its frozen tokenizer; the compact pilot uses deterministic hashed lexical IDs, which are not Aleph token counts.

Publish the refreshed source manifest and admitted pack manifest to DataGoblin; keep large shards in durable authorized storage or HF with exact source and split identities. Do not publish private gold, private sources, local paths or Fable research outputs. Existing raw source archives are not duplicated by default.

## Novel proof transformer

The prototype is a small PPT-inspired latent-slot architecture. Public theorem and current proof goal are embedded into persistent proof slots by cross-attention. A weight-tied transformer block performs recurrent self-attention, optional source reread and feed-forward refinement. Candidate tactics are ranked from the latent workspace. Multi-positive marginal ranking uses all shortest known proof steps on LCGrt or all verified closing candidates on the checked packs. An availability head distinguishes pool misses; an optional value head predicts log remaining proof work using independent transition-table labels.

| Arm | Research question |
| --- | --- |
| flat | One visit, parameter-shared reference |
| tied | Four visits of one shared block |
| untied | Four distinct blocks, same number of block applications |
| reread | Explicit source cross-attention at each visit |
| coprime | Mixed visits 3/4/5, source reread, test depth transfer |
| value_aux | Coprime arm plus known proof-cost auxiliary |
| shuffled_aux | Matched auxiliary weight with rotated known targets |
| answer_rlt | Remaining-time damping of the latent workspace |
| answer_damp | Coefficient-matched constant damping control |

This is a novel candidate, not a reproduction of the entire PPT DRAM-plastic proposal. It lacks online fast-weight learning and a native autoregressive proof generator. The corpus model sees a precomputed legal/known candidate menu; live Lean tool calls and candidate generation are a later integration gate. The direct/flat and tied/untied comparisons report actual parameter counts and block visits; source reread adds cross-attention compute and is not automatically FLOP-matched.

Run the first bounded training comparison on CPU (one Torch thread, fresh output directory). The pilot includes actual backward and AdamW updates:

```sh
python scripts/run_lean_foundry.py train --pack runs/dg_lean01/pack --arms flat tied untied reread coprime --seeds 137 163 --steps 120 --wall-seconds 900 --out runs/dg_lean01/pilot
```

Use your existing OS-level RAM/CPU watchdog or capped worker. The script has a soft wall deadline between updates/evaluations; it does not enforce a process-tree memory bound. Match examples and initialization within seeds; count executed visits and lexical positions. Report all incomplete cells, oversize rejects, pool misses and root-macro scores. Do not use old test or mirror gold for recipe selection. Start with a tiny admitted pack and two seeds, then compare more independent model roots before promotion. Evaluate 1,2,3,4,5,6,8 visits; untied repeats the final block beyond four as a declared control.

## Proof search and Lean

```sh
python scripts/run_lean_foundry.py search --pack runs/dg_lean01/pack --run runs/dg_lean01/pilot --max-roots 32 --budget 48 --loops 4 --out runs/dg_lean01/search
```

This runs the learned ranker, lexical ordering and hindsight shortest-proof oracle over archived LCGrt development transitions with an action budget. This is an accepted-menu proxy, not a measured live Lean search speedup. An optional --lean-exe argument identifies the pinned actual Lean executable for independent standalone replay of the constrained Horn theorem scripts. The statement and tactic grammar are restricted to LCGrt's source-first fragment; no model-generated arbitrary code is executed. Keep execution in an independently resource-capped local worker. Report certified closure separately from graph closure and all rejected/time-out cases. Preserve source and executable hashes.

The subsequent full native gate should use LCGrt's actual Lean REPL and certifier, compare strong symbolic search and native automation, report pool ceiling/ranking/closure separately on fresh family-disjoint mirror and mathematical source roots, and support out-of-pool proposals only through independent verification.

## Fable scientific architect

Use only confirmed remaining promotional credits from the existing shared campaign ledger. The agent receives the actual corpus counts, bounded reviewed source excerpts (including prior PPT and GoblinWorld architecture research), registered architecture menu and public development aggregates. It returns a scientific print, mathematical derivation, competing hypotheses, frozen forecast, and one proposed arm. The proposal is advisory; the operator runs the registered arm and matched controls using independent corpus data. No Fable proof, reasoning trace, or label is a student training target.

```sh
python scripts/run_lean_foundry.py draft-review --checkouts runs/dg_lean01/checkouts.json --pack runs/dg_lean01/pack --out runs/dg_lean01/review.json
```

Review actual excerpts for rights, secrets and protected data, fill approved_for_actor and reviewer/rights_basis fields. The request can include an independently reviewed training report and/or prior frozen decision and search report in a second round, with their exact hashes bound by draft-review.

```sh
python scripts/run_lean_foundry.py prepare --pack runs/dg_lean01/pack --review runs/dg_lean01/review.json --out runs/dg_lean01/request.json
python scripts/run_lean_foundry.py submit --requests runs/dg_lean01/request.json --ledger EXISTING_SHARED_LEDGER --approved-sha REVIEWED_REQUEST_SHA --max-new-usd APPROVED_CAP --confirm-paid --out runs/dg_lean01/batches
python scripts/run_lean_foundry.py collect --ledger EXISTING_SHARED_LEDGER --batch-id ACTUAL_BATCH_ID --out runs/dg_lean01/batches
python scripts/run_lean_foundry.py decision --requests runs/dg_lean01/request.json --results ACTUAL_COLLECTED_JSON --out runs/dg_lean01/decision
python scripts/run_lean_foundry.py train --pack runs/dg_lean01/pack --decision runs/dg_lean01/decision/frozen_decision.json --out runs/dg_lean01/fable_proposed_pilot
```

Use one shared-ledger writer. Confirm current actual provider credit balance, expiration, prices and hard spending limits. No new purchases. Reservations are conservative estimates, not provider-side guarantees. Submit a first 24,576-output-token high-effort review, run the real CPU pilot, then a dependent critique only if budget remains. Preserve original forecasts, failures, receipts and proposed successor recipe. Do not touch the ongoing Aleph run. Fable outputs remain research-only; use permitted independent datasets for training.
