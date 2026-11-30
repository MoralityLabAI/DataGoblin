# Functional selfhood synthetic intake

This registers original, executable reference material from SelfModels PR #13. It provides 3,072 distinct procedural reasoning texts with verified toy-policy labels and 1,259,008 text code units. This is a candidate inventory, not a released Aleph corpus. The underlying article has an arXiv non-exclusive distribution license and is registered by citation only. Its text is excluded.

Materialize the pinned generator using a local SelfModels Git checkout containing the exact commit:

```sh
python pre-train/data-sets/functional-selfhood/materialize.py --selfmodels /path/to/SelfModels --output /path/to/functional-selfhood-candidates.jsonl
```

The script checks the immutable generator blob, executes the Node export, verifies record counts, root parity, provenance, score/action agreement, exact text uniqueness and writes a SHA-256 receipt. It refuses overwriting an existing file. Before training, resolve original synthetic content rights, cross-deduplicate against the previous corpus, apply presentation caps and near-duplicate filters, count accepted tokens using the frozen Aleph tokenizer, and publish exact accepted counts. Treat the reference evaluation and gold as excluded even if accessible. Only the text field is a candidate for training. No source-code ingestion.

This small, highly templated synthetic block is intended for verified decision reasoning, not proof of learned selfhood or welfare. Additional language and stateful episode diversity should come from fresh training roots. The full learned-agent follow-up is specified in SelfModels PR #13.
