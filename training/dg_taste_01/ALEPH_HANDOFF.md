# DG-TASTE handoff to Aleph next-1.15B

## Measured expanded release

Run 46583517672, recovered artifact 15456214644, source PR merge
snapshot 9bea6436af4f12e1f470557c54c034ba1da86b47. Artifact archive
digest sha256:60d517a1ad882ac9360ce0d022f52c3794a4cc53ca72eeecd6b1f543d1548e6b.
All 12 stage jobs, assembly and recovery succeeded. 3456 source records,
16916 final documents, 45740282 fitting research-reference tokens and
1927199 separate decision-supervision tokens, 47667481 in total
(o200k_base, tiktoken 0.12.0). 118 previously quarantined parents
were recovered into 2421 documents; no quarantine remains at the
reference 10000-token limit. Expected stage-balanced research tokens
26044296 per pass, no materialized balanced sample. The earlier
count-2 release is not included in this total.

## Actual Aleph constraints

Campaign geometry: 2048-token packing context, 49152 vocabulary,
max four presentations per canonical root, minimum admitted document
length 32 tokens. SmolLM2-135M tokenizer revision
93efa2f097d58c2a74874c7e644dbc9b0cee75a2; exact JSON SHA256
9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c,
tokenizers 0.22.2, printed control token spellings treated as text.
The historical packer can cut long documents across contexts. The
adapter separately reports a permissive stream sensitivity, and
only emits complete views within 2048 tokens as a conservative
choice. Long views are not truncated. Exact-token duplicates are
removed before the four-view cap. Root identity is stage plus
original source ID (episode or entire proof stream), never a
new root per fragment. Partial view selection is for next-token
training, not complete interactive SFT or an independent evaluation.
Decision supervision stays in its own lane.

The audit rechecks release hashes, reference token counts and
manifest totals, then recounts with the frozen Aleph tokenizer and
records the SHA256 of little-endian uint32 token IDs. It reports
both all retokenized material and eligible/selected counts, by
stage, including exact-duplicate and root-cap loss. Stage balance
is an expectation, not an enacted subsample. No automatic rights
approval, admission or packed-position claim.

## Operator procedure

Download the recovered artifact to a private working directory.
Use the exact local tokenizer or the immutable public URL from the
audit workflow. From an editable installation, run:

    python pre-train/data-sets/next-1150m/taste_candidates.py \
      --input /data/taste-recovered --output /data/taste-aleph-audit \
      --tokenizer /data/tokenizer.json \
      --source-uri https://github.com/MoralityLabAI/DataGoblin/actions/runs/46583517672/artifacts/15456214644 \
      --expected-source-commit 9bea6436af4f12e1f470557c54c034ba1da86b47

Audit mode outputs inventory.jsonl and manifest.json, no intake
candidate parts. A separate operator must review the selected
document hashes, actual source rights, semantic lineage and benchmark
exclusions. The explicit review JSON must have schema
aleph.dg-taste-document-review.v1; release_manifest_sha256 from the
audit; source_uri and source_revision matching the invocation;
rights_status cleared, rights, custody train, reviewer, review_date;
semantic_lineage_reviewed true, benchmark_exclusions_reviewed true;
and approved_text_sha256 containing the reviewed subset of
strict_selected inventory hashes. The adapter validates this declaration
but cannot establish legal rights or semantic clearance independently.
Do not fabricate the declaration.

Repeat the invocation with a fresh output directory and --review
/path/to/operator-review.json. It writes checksum-sealed
candidates/research_taste/dg-taste-<manifest-prefix>/part-*.jsonl
and matching .done receipts using the existing PartWriter. Copy only
reviewed parts to the established next-1150m corpus work directory.
Run the existing verify_custody, build_custody_index and intake.py admit
with the pinned historical tokenizer/packer/stream. Prior train/eval
sampled-window checks, exact token keys, cross-root deduplication, root
assignment and quota packing are still mandatory. Use the existing
first-tranche orchestration and HOLD on insufficient admitted positions.
No live training or Hugging Face upload is started by this adapter.

The hosted audit uses a public train fixture, not a sealed test root.
It never receives a review, emits no candidate parts, and does not
access private historical corpora. Actual admission can be measured
only on the authenticated corpus host after all custody gates.

## Compact 2048-token alternative

The full receipt representation is retained. The taste_compact adapter
replays the original verified interactive parents (stages 05-08), checks
their stage manifests against the full-release manifest, and produces
at most four independently usable views per canonical parent. A query
view retains the actual selected action and exact objective values for
the chosen query and its best alternative, with an evidence summary
when it fits. The registered action is checked against the declared
reference objective. At finish retain forecasts and model evidence
where possible; a named partial forecast task is available for large
outputs. If a view does not fit, try an explicitly smaller task or
leave it out. No exact rational value is truncated. Query observations
precede the decision; no subsequent label is used. All full public
receipts are replayed before projection.

The compact workflow reuses the successful count-8 stage artifacts
instead of generating new roots. Its output is an alternative corpus
for stages 05-08 only. Its reference and actual frozen-tokenizer
counts are measured separately. It can be passed through the existing
taste_candidates audit and review workflow. Do not add compact and
original views of the same root as distinct training roots, and do not
treat a partial projected view as a full mathematical certificate.
The 2048-token cap counts serialized text before packing.

The existing full-generation workflow now automatically runs its
qualification job on PR changes, but only regenerates all 12 stage
artifacts on explicit workflow_dispatch. This avoids repeatedly
materializing the same count-8 public root on unrelated code changes.
The successful earlier artifacts remain the baseline.

## Matched-parent representation comparison

The compact workflow independently audits the original recovered release
and the alternative with the same pinned tokenizer, then runs taste_compare.
It checks audit inventories, exact parent identities, context, exact-token
uniqueness and the four-view cap. It reports original/compact interactive
root coverage, newly covered roots, original-only roots and token yield.
A separate selection ledger prefers compact for a parent with fitting
compact views and retains the original only where compact has none.
Noninteractive original selections are preserved. Cross-representation
exact-token duplicates are excluded. This ledger is an audit proposal,
not a materialized corpus or an admission receipt. The representation
preference is a fixed heuristic; evaluate actual training utility before
changing the mixture. Both source representations use the same roots.
