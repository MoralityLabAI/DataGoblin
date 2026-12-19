# Canonical inventory validation and hydration

The 41 indexed JSONL shards contain 39,988 candidate rows and 170,637,860 source bytes for the selected scope. From this directory:

```sh
python verify-inventory.py canonical-inventory
python verify-inventory.py canonical-inventory --repo-map local-repos.json --receipt hydration-receipt.jsonl --tokenizer /path/to/tokenizer.json
```

The repository map is a JSON object mapping exact owner/repository names to local clones holding the pinned commits. For example, map SauersML/group-approximation to its checkout path. Missing repositories and pinned commits are recorded, not counted as verified. The tokenizer argument is optional and requires the Python tokenizers package and the precise local tokenizer.json for the target model. Counts are raw whole-document counts without special tokens; no scrubbed, concatenated or packed counts are claimed. Output creation is exclusive and the receipt must use a new path. No source bodies are exported.

The local Python fixture tested actual Git tree lookup and cat-file framing, valid Unicode, invalid UTF-8, LFS pointers, missing local repositories and a bad index total. The original Node scanner CLI, full corpus hydration and tokenizer-enabled branch are untested. All candidate rows remain held for content, rights, privacy, graph and leakage reviews.
