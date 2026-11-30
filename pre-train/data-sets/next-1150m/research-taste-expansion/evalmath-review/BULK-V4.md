# Bulk v4 review and reconciliation

The [successful v4 run](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46470664944) produced artifact 15403356999. Its full ZIP and member hashes were verified in the analysis runtime. v3/v4 raw source hashes, blob populations and provisional public quarantine match; all 863 previous survivors have unchanged scrubbed hashes.

Of 1,353 survivors, 82 pairs are byte-identical after scrubbing and share a provisional root hint. That permits conservative review-queue consolidation only. After rewiring every similarity edge through those representatives, 1,271 documents remain: 707 in 190 review clusters (1,406,708 tokens) and 564 outside the similarity graph (919,144 tokens). A connected component is not a semantic equivalence class. 38 clusters span provisional root hints, including three spanning repositories. The four cross-repository edges were inspected by source outline and excerpts; see cross-repo-review.jsonl. These observations do not clear rights or authorize semantic decisions.

Rebuild the review queues locally from the downloaded artifact:

    python build_review_queues.py --artifact /private/github-actions-artifact-15403356999.zip \
      --artifact-sha256 5027bb4d49de94cf96bea9931f66bb0b737cf319fdcf27c391126f1d7923438c \
      --out /private/taste-v4-review.zip

Queue builder uses only standard library, preserves original edge evidence, checks token/node/edge conservation, and holds any future normalized group whose byte hashes or root hints differ. The committed receipt was measured by a separate local metadata analysis; the committed builder itself still needs execution on checkout.

No source payload, private roots or training authorization is included. Resolve all scientific and rights issues and compare prior corpus and private eval roots before admission. Public provisional quarantine remains unchanged. The isolated queue is a review priority, not proof of semantic uniqueness. Credential/path and malformed-markup holds remain in place; no blanket relaxation. Repository-wide pytest passed; unrelated Ruff errors in research/agent_authority remain.
