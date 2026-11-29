# Compact LSA training documents

The quality audit measured 4,952,562 standalone repeated instruction-prefix tokens in the original 19,998,326-token candidate. The pruned candidate from PR #181 is the input to this alternative serialization. It remains pending admission review.

Each grouped document contains one unchanged family instruction and between one and eight independent problem payloads, with the original explanation and canonical answer immediately after each payload. Greedy grouping uses exact frozen Aleph tokenizer measurements and a cap of 2,046 tokens before special tokens. The two-token reserve is a conservative local choice, not a guarantee about the production packer. Ordering is deterministic by root and document hashes.

Every selected train root appears exactly once. The document view replaces the ungrouped train view; combining both would repeat roots. No evaluation records are emitted. Original dev/OOD artifacts and the separate balanced factorial challenge remain reserved. The output includes a manifest and train_documents.jsonl. Each document has its original roots, family, measured token count, and character offsets for input and target spans. These are character indices, not token masks or packed training positions.

Replay verifies the pruned source against the original pinned candidate, reconstructs all document text and spans, checks token limits and root coverage, and measures the actual difference from the standalone serialization. Shared instructions reduce repeated text without changing the payloads, explanations or answers. Grouping changes context and may influence learning, so its utility requires a controlled training comparison. The code does not modify the Aleph packer or training run.

    python -m pytest tests/test_lsa_compact_documents.py -q
    python -m datagoblin.training_gym.lsa_compact_documents --original runs/lsa_candidate --pruned runs/lsa_pruned --out runs/lsa_documents --tokenizer-path runs/aleph-tokenizer.json

All records remain pending independent admission review and broader-corpus deduplication. The workflow reuses the original candidate and the pruned artifact when available; if the latter is unavailable, it deterministically reconstructs the registered pruned selection.
