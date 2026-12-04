# GPTEXPORT-RECOVERY-02 Report

**Date:** 2026-12-01  
**Source Dataset:** `AlephFunk/GPTExport` @ `50977c4f21aa34051a9fad979c2dfe5dd5be03c1`  
**Preserved v1 Release (Unchanged):** `AlephFunk/aleph-gptexport-pruned-v1` @ `d4cd97c5f3f955d32486f5f20f257e42a0c39601` (`870` docs, `7,487,084` tokens)  
**Incremental v2 Private Release:** `AlephFunk/aleph-gptexport-recovery-v2` @ `559e863966d3a0475b221aad4be42280d0496f5a` (`private = true`)  
**Newly Admitted Tokens Ready for Neon:** **`7,367,755`** (`890` docs; cumulative v1 + v2 = **`14,854,839`** tokens)

---

## 1. v1 Receipt Reconciliation

- **v1 intake (`1,966` conversations):** `907` candidates + `530` privacy-quarantined + `430` `low_research_signal` + `99` `incomplete` = `1,966`.
- **v1 decisions (`907`):** `870` approved (`7,487,084` tokens) + `37` rejected (`21` lexical overlap, `15` cross-corpus semantic match, `2` `filler_heavy`, `1` eval holdout blocked).
- **v1 semantic audit:** `907` candidates (`45,315` segments) vs `141,780` reference segments (`8,478,209,925` pairs), `matched_candidates = 207`, `matched_documents = 501` (`27` reference edges + `474` candidate edges), `numeric_difference_pairs = 485`.

---

## 2. Recovery Extraction & Newly Admitted Yield

| Source Bucket | Input Pool | Candidates Extracted | Newly Admitted Docs | Newly Admitted Tokens |
|---|---:|---:|---:|---:|
| `privacy_quarantined` | 530 convs | 417 | 323 | 4,084,084 |
| `asset_unmapped_text` | `.dat` UTF-8 text | 440 | 354 | 1,876,409 |
| `asset_mapped_text` | `.md`/`.tex`/`.txt` (239) | 106 | 93 | 1,118,453 |
| `low_research_signal` | 430 convs | 95 | 90 | 238,714 |
| `incomplete` | 99 convs | 36 | 30 | 50,095 |
| **Total** | — | **1,094** (`10,996,838` tok) | **890** | **7,367,755** |

Excluded `5,592` archive entries inspected: `5,542` `.dat` (`2,812` ASCII text, `772` ZIP/Office, `713` PDF, `1,109` images, `2` audio/video), `47` `.json` (metadata/settings/Canvas/group chats), `1` `.txt`, `1` `.html`, `1` `.gitattributes`. Personal settings, group chats, binary media, and third-party/license texts were excluded.

---

## 3. Deduplication, Holdout Guard, & Shards

- **References:** `v1_release_870.jsonl` (`870` docs) + `aleph-next-450m-v1` (`1,649` docs) + `dev_panel_gold` (`258` docs) = `2,777` docs.
- **Lexical (`review_gate.py audit`):** `85` passage overlaps (all rejected).
- **Eval holdout (`eval_guard.py audit`):** `5` blocked rows (all rejected).
- **Semantic (`semantic_audit.py`, `TaylorAI/bge-micro-v2`, `512` ctx):** `184,208` reference segments, `61,759` candidate segments, `15,190,675,953` pairs (`344` matched candidates, `1,309` matched docs, `1,246` numeric difference pairs); `145` candidates with cross-corpus/v1 semantic matches rejected.
- **Shards (SHA-256):**
  - `research_taste/shard_0000.jsonl`: `51,227,718` bytes, `fb1b9110469d56f2d5365e8cc3808d0bd16c1f661ef83a2c8fb525967dfe14fd`
  - `native_research/shard_0000.jsonl`: `17,753,121` bytes, `03da15bd7e7a678b804d8d30cca154ce9e1d45dcc13f44835493906fa81b2473`
  - `index.json`: `1,273` bytes, `94fd18a1d5cd8070ee03c17463b6dd252881b15daeaaf7a8bbe869302bbb310e`
