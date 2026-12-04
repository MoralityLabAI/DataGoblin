# DG-TASTE-01: research taste acquisition

Registry has 108 discovery entries in five separate source queues. It consolidates the requested datasets, research agent repositories, companies, labs, and researchers. Sources may overlap; registry entries are neither unique documents nor measured tokens. Unresolved identities must be checked before downloading.

## Accounting
- 15,166,011 historical scheduled research-taste positions in next450m; existing corpus bytes are not independently re-counted here.
- Existing next1150m research-taste quota: 100,000,000 positions. The proposed 500,000,000 candidate target does not change that schedule.
- New measured candidate count: pending; newly admitted positions: 0.
- IdeaTaste card: 263,393 historical records, 11,566 future-reference records; 558 MB files reported. Reserve reference roots. MIT wrapper does not clear publisher abstracts.
- IdeaSeed: 11,683 eval records, 167 MB. ResearchBench: 252 MB, restricted noncommercial evaluation and no external redistribution. Neither is train material.
- Common Pile peS2o: 6,294,020 documents, 188.2 GB uncompressed, 59.5 GB files. Filter topic and document license; compare prior peS2o and research taste roots. Bytes are not token counts.

## Worker handoff

The [EvalMath v2 audit](evalmath-review/README.md) supersedes the original four-repository priority queue. Its metadata-only census, global alias closure, frozen confirmation design and fail-closed collector gate must be applied before materializing candidates. The current collector is restricted to the v2 canonical Git priority queue; other Git sources and HF streams require equivalent qualified routing and source-specific adapters.
1. Partition registry by file and acquire public source metadata; resolve Git/HF revisions to 40-hex commit IDs. Use file-level rights and source receipts; leave unknown rights, mixed-license data, and all eval payloads quarantined. For websites and papers, resolve canonical DOI/arXiv/OpenAlex identifiers and explicit per-document licenses. Do not scrape gated material. Record source and rights evidence in private reviewed manifests using the existing aleph.next1150m.source-review.v1 schema. For Git use approved path/blob pairs; for HF use an explicitly reviewed train split. Nonstandard rows (including peS2o nested metadata and IdeaTaste areas) need a source-specific adapter and documented root/split review. Do not simply relabel an eval split as train.
2. Reconcile the provisional root hints, freeze private confirmation custody, and add per-file content/root review attestations as documented in the EvalMath review. Run the wrapper from this directory on the authenticated corpus host with the exact tokenizer and private work directory:

    python collect_scrub_count.py --reviews /data/taste-reviewed --checkouts /data/taste-checkouts --work /data/aleph-next1150m --tokenizer /data/tokenizer.json --root-custody /private/root-custody.json --content-census /private/taste-content-census --semantic-review /private/semantic-review.json

   Checkouts are named by approved manifest slug. The wrapper calls the existing reviewed collectors, rejects non-prose Git files, benchmark paths, secret/local-path/contact patterns, control characters and embedded code blocks, exact-deduplicates cleaned text within this batch, then writes checksum-sealed candidate parts (16 MiB cap). Source receipts record per-source counts, discarded rows and SHA-256s. Payloads and receipts remain local, outside Git. Counts are exact encoded document tokens for this batch only, not incremental admitted or packed positions.
3. Use the existing complete prior custody verification/index and admission pipeline (../run_first3.py). Existing exact and sampled token-window overlap gates, sealed eval panels, cross-lane lineage and quota checks remain mandatory. Pack and replay through the existing frozen primitives. Publish only verified packed shards to a private HF dataset with the existing publisher, explicit destination and readback; do not start or modify training.

Research protocols, experimental reports, negative results and author-written methodology are preferred. Exclude code dumps, generated/vendor artifacts, third-party unlicensed prose, benchmark answers and test roots. Source identity and review receipt remain attached. This is a staging implementation, not a corpus delivery or GO receipt. Full source materialization, exact frozen-tokenizer census, near-duplicate checks, and whole-repo tests require the corpus host.

## Full-byte content review v3

The [development census run 46468918858](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46468918858) verified 42 pinned blobs (462,270 bytes) against Git object hashes. Frozen tokenizer: 115,198 raw tokens, 79,290 scrubbed, 74,833 normalized-unique. Six rejected documents, one normalized duplicate, one semantic review edge. Priority-routed scrubbed tokens: 73,095; held scrubbed tokens: 6,195. These are development-only measurements; no rights clearance or admission.

The bulk public census uses a fresh fixed seed to rank root hints within P0/P1, reserves the prescribed 19+64 unexposed root hints, and scans the rest. The reservation is **public and provisional**, not a sealed or reconciled confirmation set. The fixed ranking and scan are reproducible. Do not use bulk scan feedback to tune a claimed confirmatory test. No raw source text or cleaned text is uploaded. The public census cannot authorize training.

On the private host, add an exhaustive `canonical_root_by_hint` mapping to the frozen root-custody file. Reconcile aliases before authorizing anything, including public quarantine roots and their semantic relatives. Run:

    python content_scan.py --root-custody /private/root-custody.json --out /private/taste-content-census

This scans all eligible nonheld blobs and produces an exact frozen-tokenizer census and normalized/lexical/latent-semantic duplicate candidates. The normalization preserves mathematical signs, case and punctuation; cosine and shingle thresholds are discovery heuristics, never calibrated equivalence guarantees. The semantic review must adjudicate all edges touching proposed approvals. Use a JSON receipt with schema dg.taste01.semantic-review.v1, census_summary_sha256 (SHA-256 of SUMMARY.json), reviewer, review_date, and edges (a, b Git hashes, decision distinct/duplicate/unresolved, evidence_sha256, keep when duplicate). Hold unresolved groups. Do not promote normalized copies across unreconciled roots. Attach reviewed scrubbed_sha256 to each approved_file; the collector replays and checks raw SHA, scrubbed SHA and frozen-tokenizer length. Supply `--content-census /private/taste-content-census --semantic-review /private/semantic-review.json` in addition to the existing arguments. Public census or incomplete private census fails closed.

Full-text scanner and scrubber are implemented; evidence scope remains the actual run receipts, not the entire discovered inventory. Human/source-specific rights and scientific review, semantic adjudication, prior-corpus comparison and private sealed confirmation remain distinct gates.
