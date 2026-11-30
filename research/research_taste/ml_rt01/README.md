# ML-RT-01 — MoralityLabAI research taste intake

2026-12-01. This is a non-destructive corpus staging pass. The source organization is unchanged.

## Current receipts

- 36 accessible repositories; 32 public repositories in the allowlist.
- 501 unique candidate repository/path pairs across 31 public repositories, in three metadata-only JSONL queues (471 + 27 + 3).
- 18 editorial decision cards across 17 source repositories and 17 experiment families; 103,690 source-file characters retrieved, 12,160 annotated prompt/response/lesson characters.
- Candidate pointers and card identifiers, normalized prompts, source blob identifiers, source ref formats, public allowlist membership and non-admission flags verified by reading the committed JSONL back.
- 0 records approved for training. No exact tokenizer count yet.
- sweepweave-ts still needs a tree inventory; indexed search did not yield a prose pointer and the pinned README lookup failed.

## Pruning contract

Prefer original research protocols, hypothesis revisions, failed experiments, resource-aware decisions, valid comparisons, proof and verifier methodology, bounded claims, counterexamples and evidence audits. Retain original outcome polarity and evidence class. Keep both successful and unsuccessful interventions.

Exclude code from the research-taste text lane. Exclude secrets and personal information, agent instruction files, raw logs and transcripts, raw or sealed benchmark items, answer keys, hidden evaluator internals, checkpoints, third-party mirrors and routine implementation chatter. Preserve licenses and per-file authorship; public visibility is insufficient authorization to train or redistribute. Forks and mixed-provenance files require specific review. No private repo source or metadata identifying private repos belongs here.

The decision cards are editorial paraphrases of selected sections; they are candidates for review, not independently validated scientific labels. Do not train on them until full-document review, provenance/license approval and deduplication against previous DataGoblin corpus lanes. Historic exposed experiment families belong to development/training candidates only. Build evaluation from new sealed families, with no shared root, prompt template or near-duplicate trajectory.

## Local screening

Python 3.9+ and Git. Supply a directory containing existing public clones named by repository basename. Do not fetch or execute source code through this runner. It reads pinned Git objects, caps file size, blocks risky paths, screens common secret patterns, emits metadata and normalized content hashes, and detects exact duplicates against other screened files and optional prior-corpus hashes. It does not export source prose or admit any record.

    python research/research_taste/ml_rt01/prune_candidates.py --root /path/to/MoralityLabAI --out ml_rt01_screened.jsonl

Optional: add --seed-hashes prior_normalized_hashes.jsonl. Use a fresh output filename. Inspect counts and quarantines, resolve missing refs from authorized public clones, then add semantic dedup, human license/privacy review, family assignment, independent scientific annotation audit and the actual DataGoblin tokenizer. Do not expand to private sources or automatically admit a row based on a secret-pattern screen.

Runner execution remains pending; no runtime test is claimed. Keyword search is not an exhaustive Git tree crawl. All training-admission flags remain false.

## Next Neon work

1. Freeze full Git tree manifests for all public allowlisted repos, including branch tips and relevant research branches; review source rights per file and exclude inherited upstream material.
2. Screen the candidate queues; report input, rejected, quarantine, duplicate and reviewed counts with source hashes.
3. Extract research-decision units with evidence grade, observed result, original promotion gate, control adequacy, compute budget, claim boundary, and next discriminating experiment. Preserve linked protocols and results within one family.
4. Run exact and near-duplicate checks across the whole DataGoblin corpus, split by research family, and independently review annotations with EvalMath-style falsification and claim-boundary tests.
5. Produce content-addressed JSONL shards and exact nonpadding token counts using the actual pretraining tokenizer. Admit only explicit approved rows. Keep raw test items and the newly sealed evaluation families isolated.
