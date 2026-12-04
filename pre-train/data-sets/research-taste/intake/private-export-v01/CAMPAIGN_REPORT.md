# GPTExport Pruning Campaign Report (`private-export-v01`)

**Date:** 2026-12-01  
**Source Dataset:** `AlephFunk/GPTExport` @ `50977c4f21aa34051a9fad979c2dfe5dd5be03c1`  
**Tokenizer:** `HuggingFaceTB/SmolLM2-135M` (`tokenizer_sha256 = 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`, `vocab_size = 49152`)  
**Private Output Dataset:** `AlephFunk/aleph-gptexport-pruned-v1` @ `d4cd97c5f3f955d32486f5f20f257e42a0c39601` (`private = true`)  
**Tokens Ready for Neon Queue:** **`7,487,084`** (`870` approved conversations)

---

## 1. Source Inventory & Token Accounting

- **ZIP archive:** `057f0bd4a93bda44fef0d979a65ce5ac09daa6f72e60ac28f8c983ad42fb7103-2026-11-28-14-31-35-eae64306ce19412fa8176d02b4954c6c.zip` (`3,654,651,486` bytes, SHA-256 `ea8a14731775feed8f4e1c8c345c9287196934c0fc05ec2aa07e9ff5426b5ee6`)
- **Plan entries:** `5,612` total (`20` `conversations-000.json`..`conversations-019.json` included; `5,592` `.dat` blobs, metadata, and settings excluded)
- **Raw active-branch conversations:** `1,966` (`16,722,155` tokens)
- **Intake candidates (`planned_intake.py` v0.6, `--codec zlib`):** `907` (`8,018,374` tokens)
- **Intake rejections:** `1,059` (`530` privacy-quarantined, `430` `low_research_signal`, `99` `incomplete`)
- **Post-intake rejections:** `37` (`21` lexical overlap, `15` cross-corpus semantic match, `2` `filler_heavy`, `1` eval holdout blocked)
- **Approved for training (`planned_release.py admit`):** **`870`** conversations (**`7,487,084`** tokens)

---

## 2. Approved Per-Domain Token Distribution

| Domain | Approved Docs | Approved Tokens |
|---|---:|---:|
| `mathematical_reasoning` | 193 | 1,873,422 |
| `model_architecture` | 217 | 1,584,342 |
| `game_design_and_gym` | 120 | 1,133,714 |
| `experimental_design_research_taste` | 113 | 1,108,111 |
| `mechanistic_interpretability` | 84 | 718,300 |
| `formal_verification` | 65 | 651,291 |
| `cryptography` | 33 | 205,693 |
| `decision_theory` | 23 | 159,950 |
| `general_technical` | 22 | 52,261 |
| **Total** | **870** | **7,487,084** |

---

## 3. Cross-Corpus Deduplication & Holdout Guard

- **References:** `aleph-next-450m-v1` (`research_taste` + `native_research`: `1,649` docs) + `aleph-10b-stage-400m-gold-v1/dev_panel_gold` (`258` eval holdout docs) = `1,907` total reference docs.
- **Lexical audit (`review_gate.py audit`):** `21` within-candidate passage overlaps (all `21` rejected), `0` cross-corpus lexical overlaps.
- **Semantic audit (`semantic_audit.py`, `TaylorAI/bge-micro-v2`, `512` ctx, `width=120, stride=90`):** `141,780` reference segments, `45,315` candidate segments, `8,478,209,925` pairs; `15` candidates with cross-corpus reference matches rejected; within-corpus semantic matches grouped into shared `group_id` clusters with `distinct_result`/`distinct_context` adjudications.
- **Eval holdout guard (`eval_guard.py audit`):** `258` holdout rows; `1` blocked candidate (`af228713...`) rejected.

---

## 4. Approved Training Shards & Implementation Fixes

- `research_taste/shard_0000.jsonl`: `56,700,577` bytes, SHA-256 `454a2cbdcebf470960bfeb6d32e1895ed4ada421775aca206ee05100f8ea01ac`
- `native_research/shard_0000.jsonl`: `13,782,761` bytes, SHA-256 `f2e7ab08919470e71c373fbd8c98145f8c5fcb9f05a6c2691a5ddfa4f3e08a81`
- `index.json`: `1,166` bytes, SHA-256 `4fc950487029eb8a368db84b8ca9cbfe5c122d923125d1f48630363a9fd4561f`
- **Implementation fixes included on this branch:**
  1. `semantic_audit.py`: Added `fit_segments()` to split dense math/URL/JSON segments that exceed `encoder.model.max_seq_length` (`512` tokens) instead of crashing (`ValueError: segment exceeds encoder context`), and close `np.memmap._mmap` before `unlink()` on Windows.
  2. `indexed_audit.py`: Close `np.memmap._mmap` in `VectorIndex.close()` on Windows.
