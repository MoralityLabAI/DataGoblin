# DataGoblin pretraining datasets

Canonical typed catalog for the Aleph pretraining corpus, 2026-11-29. Nominal cumulative prepared positions: **850,625,536**, including the 400M continuation target and 450,625,536 scheduled positions in the pinned next450m release. This is prepared capacity, not a live training counter.

| Type | Scheduled positions in next450m |
|---|---:|
| [formal-lean](formal-lean/catalog.json) | 86,223,518 |
| [frontier-reasoning](frontier-reasoning/catalog.json) | 154,962,263 |
| [general-education](general-education/catalog.json) | 104,186,557 |
| [general-mathematics](general-mathematics/catalog.json) | 14,884,019 |
| [scientific-literature](scientific-literature/catalog.json) | 29,330,803 |
| [games](games/catalog.json) | 22,661,707 |
| [titrated-synthetic](titrated-synthetic/catalog.json) | 21,279,743 |
| [research-taste](research-taste/catalog.json) | 15,166,011 |
| [native-research](native-research/catalog.json) | 1,930,915 |

The GitHub repository is public; private payloads and credentials stay outside Git. The nine immutable HF training shards remain unchanged. The [master ledger](manifests/aleph_master_corpus_ledger_20261129.json) reconciles stored and scheduled positions. Historical sources are separately indexed under [historical](historical/catalog.json); the new Lean intake remains candidate-only.

## 100 MB export

The exporter is a byte-exact archival view, not a repacker. It downloads authenticated private members at the pinned revision, checks the release index and MEMBERS ledger against their committed SHA-256 values, verifies the member hashes, and partitions lane-member bytes into parts of at most 100,000,000 bytes. A generated manifest describes original paths, offsets and hashes for lossless reconstruction. The parts can split a source file; they are not standalone training JSONL. The original training quotas and unconsumed tail remain intact. Use the original release index for training.

Run with a private output directory outside the repository and an existing Hugging Face login (or HF_TOKEN environment variable):

```sh
python -m pip install huggingface_hub
python pre-train/data-sets/export_100mb.py --output /path/to/private/aleph-archive
```

The catalog is committed; materialized 100 MB archives are pending authenticated execution. Never push private data to this public repository.
