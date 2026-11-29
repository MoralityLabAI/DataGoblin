# DG-RT-02: causal views and admission preflight

Status: implementation draft; staged v1 corpus remains unadmitted. No source
payloads, credentials, independent steward approvals, GPU calls or paid
inference in this commit. Active 10B schedule and trainer unchanged.

## Evidence and rights findings (2026-11-29)

- [OpenReview terms, revised 2026-11-05](https://openreview.net/legal/terms):
  Comments and configuration records carry CC BY 4.0, including past
  comments from submitters agreeing to these terms. Articles retain distinct
  rights and some submissions have restricted visibility. The general
  [ReviewRebuttal card](https://huggingface.co/datasets/Daoze/ReviewRebuttal)
  is Apache-2.0; neither fact proves that each transformed row has original
  public, licensed text. Match review/rebuttal/comment IDs, versions, public
  visibility, attribution and article terms to the pinned source. No blanket
  release.
- [Stack Exchange license timeline](https://stackoverflow.com/help/licensing):
  pre-2011-04-08 CC BY-SA 2.5; from then to 2018-05-02 CC BY-SA 3.0; from
  2018-05-02 CC BY-SA 4.0. Join each question AND answer revision, its
  contributor attribution, date, source URL and applicable terms; review
  obligations for the intended downstream use. A question URL and dump date
  alone are insufficient. Source card CC BY 4.0 cannot relicense upstream
  material. Until resolved quarantine all affected rows.
- eLife v1 reported 15,011,799 train tokens as cleared per XML. Check
  article and each review/reply/assessment license; a combined XML license
  check does not establish rights for every component or third-party excerpt.
  Approvals require component records and attribution.
- [Stanford AI-Researcher](https://github.com/NoviScl/AI-Researcher#ideation-study-data):
  original human, AI and AI-plus-rerank ideas are linked as external
  downloads in the README. Executed/edited ideas are a distinct download.
  Join original proposal by source original idea ID, version, source and
  byte/content hash; no title-only match. MIT repository terms plus reviewer
  consent are insufficient by themselves to clear separately hosted proposals.
  The 43 longitudinal examples concern observed expert judgments, not
  independently verified causal benefit. Do not include condition labels in
  prospective input. No full proposal payload acquired here.

## Corrections and implementation

- V1 extractor: move explicit score-revision strings past the editorial
  boundary, remove final ratings from initial-review events, remove eLife
  latest-version links/counts from prospective text, remove retrospective
  community vote/answer counts from question headers, remove Stanford
  source condition from prospective prose. Disable legacy decision masks and
  pairwise/revision eligibility until source-event joins are checked. This
  changes future re-extraction, not already uploaded staged shards.
- RT02 explicitly rejects approval missing a bound episode receipt, component
  rights, attribution, privacy, benchmark custody or reference coverage.
  Even v1 'cleared_open_license' is staging evidence, not final admission.
- Raw chronological NTP windows are nonoverlapping up to 2048 exact
  tokenizer IDs; the first token in each window is masked. A singleton
  remainder is excluded. Decision contexts are deterministic contiguous
  suffixes; the 512 and 2048 versions carry the same entire target (at most
  256 target IDs) and a tokenized delimiter, with exact label boundary.
  Truncation can omit important earlier evidence; audit retained evidence
  before selection. No invented summaries.
- Score-update inputs use original reviewer version and author replies before
  first reviewer follow-up, from that single thread. Final score remains
  target-only. A source revision audit remains mandatory because the source
  may contain retrospective edits or earlier score disclosures.
- Proposal judgment inputs use original proposal text only, target is
  available human prospective judgment labels; execution outcomes excluded
  from this task. An execution-joint task may be added through a separately
  verified source-event sidecar. The code supports typed sidecars for
  eLife/MathOverflow/replication and other families, but source-specific
  joins for those tasks are not implemented; they must be constructed and
  checked separately. Answer popularity alone is not proof.
- Sampled exact passage overlap: normalize words, hash 32-word spans at
  content-defined anchors plus substantive paragraphs. SQLite on disk.
  Whole-root conservative rejection against prior corpus, held-out material
  and already accepted rows. This is not semantic or exhaustive detection.
  Source lineage, near duplicate review and original benchmark exclusion
  remain required. No test text is emitted.
- Incremental exposure ledger prevents root/component replay from previous
  stages; candidate ledger is NOT evidence that an arm was actually trained.
  Maintain actual consumed ledger per experiment lineage. Do not sum the
  nested v1 stage exports.

## Run locally

Use a fresh destination, the original stage_100m directory (including
restricted_test.jsonl), and the exact pinned tokenizer. The dependencies
are pyarrow and tokenizers plus the repository's existing research_taste
dependencies. Source inputs stay local. Never commit sidecars or outputs.

Build candidate decision sidecars:
```sh
python scripts/build_rt02_decisions.py \
  --join-packets /local/rt02/source_join_packets.jsonl \
  --out /local/rt02/decisions.jsonl \
  --review-queue /local/rt02/review_queue.jsonl
```

A join packet is a JSON object with kind and row (the flattened staged
Parquet row). For kind proposal_judgment add proposal: canonical_root,
original_id, version=original_ideation, text, sha256 (UTF-8 raw text),
source_uri and rights_receipt_id. For kind review_score_update add review:
paper_id, reviewer_id, initial_score_unified, final_score_unified; thread:
the original rebuttal row; original_review: the independently joined
initial text. These packets require pinned raw source verification by a
steward. The builder does not fetch external payloads or grant approval.

Create approvals.jsonl locally, one per episode_id: episode_binding as
computed by bound_receipt(row), approved, steward, review_date, rights,
attribution, privacy, benchmark_custody, reference_coverage, and nonempty
component_receipts. Each component receipt has component_id, source_uri,
revision_or_timestamp, license_or_permission, attribution, and
permitted_for_intended_use. For decision use also exact decision_binding
and decision_chronology. Record actual supporting source evidence, not
self-generated approvals; approval fields are an external trust boundary.

Create references.json with files: [{kind, path, sha256}, ...] for the
complete prior corpus, sealed evaluation material, and original local
restricted_test.jsonl, using kind prior_corpus, sealed_eval or stage_test.
Include root and component identifiers where known. All reference files
must supply text (flat Parquet or JSONL; nested identity accepted). Use
stage test digest from the original stage manifest. Include complete
reference manifests and lineage audit separately in steward review.
prior-exposure.jsonl contains canonical_root and component_id for actual
prior presentations (explicitly empty file if none).

```sh
python -m pytest tests/unit/test_research_taste_100m.py tests/unit/test_research_taste_rt02.py
python scripts/prepare_rt02.py \
  --stage /local/staged/stage_100m \
  --tokenizer /local/tokenizer.json \
  --approvals /local/rt02/approvals.jsonl \
  --decisions /local/rt02/decisions.jsonl \
  --references /local/rt02/references.json \
  --prior-exposure /local/rt02/prior-exposure.jsonl \
  --out /local/rt02/preflight_01
```

Preflight checks actual shard and custody file hashes, all train roots,
original test-reference file hash and coverage, root/component partition,
reference passage overlap, prior exposure, frozen tokenizer digest/vocab,
source-bound decisions and rights. It writes candidate token ID windows
with -100 masks, per-arm positions and proposed lane debits. The emitted
receipt keeps training_ready=false and admitted_processed_positions=0.
No final release until independent review of the resulting files. Training
integration must adapt these token IDs/masks to the actual runner and
verify that no shifted target is charged twice.

## Preregistered matched comparison: RT-02A

Use independently admitted matched roots with verified decision sidecars.
All arms are alternatives, not cumulative exposures:

- matched_raw_2048: raw chronological source tokens, 2048 context.
- compact_2048_full: extractive source decision view, all causal labels.
- decision_2048_masked: same input IDs, loss only on decision target.
- compact_512_full and decision_512_masked: same decision targets under
  shorter context budget.
- raw_2048: larger standalone corpus, excluded from causal matched comparison.

Freeze a common root cohort, split, root cap, optimizer and model seed
before fitting. Equalize processed nonpadding positions and recurrent
block visits across main arms; choose a common budget below the smallest
eligible arm, use complete windows without cutting target spans, report
realized position discrepancy and reject a comparison if above 0.5%.
Run a separate matched-loss-bearing-position comparison, since masked
objectives use fewer labels. Do not pad or recycle roots simply to force
a quota. If the common budget cannot be achieved, report a shortfall
and reduce budget or defer. Register same seed/budget evaluation of
novelty/feasibility prediction, reviewer score revision, evidence strength
vs importance, answer evaluation with independently checked labels,
and prospective research outcomes on fresh stewarded roots. Include
bootstrap intervals by root, prior simple baselines and contamination
checks. Use a true decision-time source version. Compare at constant
inference recurrence budget and report effect per million processed
positions, per million loss-bearing tokens, and per recurrent-cell call.
No training has been run; this is a preregistration.

## Deferred collection queue (33M planned)

| Lane | Candidate | Rights/collection status |
| --- | --- | --- |
| Research essays (10M) | Distill journal, https://distill.pub/journal/ | Journal requires CC BY articles; pin individual articles and exclude separately licensed assets. Priority discovery. |
| Collaborative discovery (10M) | https://polymathprojects.org/ ; Tao/Gowers project threads | Check author and comment rights before acquisition, preserve full project lineage. Discovery only. |
| Research trajectories (8M) | https://huggingface.co/datasets/aayambansall/OpenDiscoveryTrace | Verify origin, terms and nonbenchmark lineage. Preserve failures. No benchmark-derived train. Discovery only. |
| Replication failures (5M) | FORRT FLoRA v2026.11.2 https://zenodo.org/records/24477135 ; FReD https://doi.org/10.17605/OSF.IO/9R62X | FLoRA has 2,884 original-study/replication or reproduction pairs in release 2026-11-23. FReD reports CC BY 4.0; check FLoRA exact license/version and link individual original/replication texts with independent rights. Report outcome as attributed. No duplicate FReD/FLoRA roots. |

No new raw tokens collected in this change. Do not count candidate metadata
or fabricate tokens to fill shortfalls. Report actual source and parent lane
debits only upon independent admission.
