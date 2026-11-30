# Repo-resident bulk source replay

Seven source indexes reside in `bulk-expansion-indexes/<source>/`. The replay adapter verifies the Git shards, original upstream revision, LFS digest, document content and attribution, and the exact tokenizer count. It needs no Actions artifact download.

```sh
python replay_bulk_expansion.py self-test
python replay_bulk_expansion.py replay --source julia --work /data/aleph-next1150m --max-positions 200000000
python replay_bulk_expansion.py replay --source doab --work /data/aleph-next1150m --max-positions 250000000
```

These commands produce review-only material. Approved sources require an explicit `--approval` JSON receipt matching the existing `aleph.public-source.review.v1` schema, with `source_pin_sha256` from the source receipt. Git records need approved repositories or individual source hashes. Book attribution is preserved. The optional position budget limits selected candidate input; screening may reduce actual staged yield. All completed staging batches are installed atomically. Julia scope uses a conservative lexical scientific-code filter, source path filters and 2M per-repository cap. Source rights and private historical corpus/eval dedup remain mandatory.
