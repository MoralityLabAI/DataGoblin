# Private export intake v0.1

Conservative candidate extractor for an authorized ChatGPT export. Keep all payloads, output, SQLite indexes, source snapshots and credentials outside public GitHub. Every retained row is private_review_only; admitted_tokens remains zero pending privacy, rights, quality and dedup review. No upload or source deletion is performed.

Python 3.11+. Run on an authorized machine with an existing Hugging Face login. Install huggingface_hub, ijson and tokenizers. From this directory:

    python prune.py --repo OWNER/PRIVATE_EXPORT --revision main --output /path/outside/git/export-review-v01 --tokenizer-json /path/to/actual/pretrain/tokenizer.json

For local input substitute --source /path/to/conversations.json or a ZIP/directory. With no tokenizer specified, token counts remain null. HF downloads are pinned to the resolved source revision. Supported schemas: mapping/current_node objects and explicit messages lists; JSON arrays, JSONL, gzip variants, and ZIP members with conversation in the name. Directory and HF auto-discovery is intentionally narrow; inspect the input tree before claiming full coverage. Unsupported formats need adapters. The complete flag describes processed members only. Keep a private ledger of input member names and hashes.

The source is traversed along its active branch. Hidden/system/tool turns and non-text content are omitted. Credentials and selected personal-data patterns quarantine entire conversations before fenced-code removal. User and assistant turns retain their ordering. Technical vocabulary gates the first pass; research-taste requires two distinct research-judgment terms. Exact normalized hashes and length-gated 64-bit trigram SimHash (Hamming distance <= 3) catch identical and close documents. Semantic and cross-corpus dedup are pending. Related threads and branches must be grouped before train/eval splitting. Long user excerpts are flagged for rights review. Claims remain unverified. The heuristic screening misses names, personal narratives, obfuscated credentials, unmarked proprietary text, inline code, unsafe material and hallucinations. Human review must address these before admission. Default soft shard target: 64 MiB; oversized records may exceed it. Counts exclude BOS/EOS and packing. Never train directly on review-only output.

Run python -m unittest -v for synthetic tests. Authenticated source execution, large-array streaming and actual tokenizer tests remain pending. No real conversation data or source-specific metadata is included here.
