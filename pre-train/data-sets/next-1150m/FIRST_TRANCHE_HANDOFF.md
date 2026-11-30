# First-three-shard source bundle

The twelve-source registry records measured, screened candidate counts. It is not a training release. The upstream data and source pointers are pinned; the unified workflow assembles all indexes and the original procedural payload. The eight lane allocations are unchanged. Artifact retention is finite, so keep a local copy.

Run on the authenticated corpus host from this checkout (Python dependencies from the existing next-1150m runner):

```sh
python stage_first_tranche.py fetch --indexes /data/aleph-source-indexes
python stage_first_tranche.py verify --indexes /data/aleph-source-indexes
python stage_first_tranche.py stage --indexes /data/aleph-source-indexes \
  --work /data/aleph-next1150m --approvals /data/aleph-source-approvals \
  --approve-original-generated
```

Without a matching explicit approval receipt, an external source is replayed into review_candidates, outside live intake. To limit initial disk use, select sources with repeated --source arguments. The procedural flag is restricted to original deterministic material and revalidates every instance. Candidate promotion is atomic per source; no partial replay is visible to intake. Completed identical source stages can be reused.

External source approval format: use schema aleph.public-source.review.v1, source, exact manifest_sha256, reviewer, review_date, approved_rights, rights_status=cleared, custody=train. Git-based sources also require approved_git_repositories or approved_source_sha256s; evaluation-method material requires allow_method_review=true. Coq additionally binds evidence_sha256. The review must account for originating license notices, upstream attribution and per-file rights; no blanket approval is created here. For source-label datasets, the reviewer must check the original question rights and contamination. Code and research reports are not proof certificates.

Then run run_first3.py with the original pilot ZIP, sealed eval manifest, exact frozen tokenizer, pinned production primitives checkout, and --through 3. This authenticates and reconstructs private prior custody, rejects overlapping documents and evaluation hits, and packs the exact scheduled quotas. A shortfall must halt. Publish only verified private shards with publish_shard.py. Nothing in this bundle starts training or resets optimizer state.
