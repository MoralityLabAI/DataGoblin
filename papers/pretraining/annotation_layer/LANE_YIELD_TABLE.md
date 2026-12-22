# Lane-Yield Table (Five-Stage Token Accounting)

- **Schema:** `datagoblin.annotation_layer.lane_yield.v1` (`dg_annotator.v1.1`)
- **Distillfall pinned commit:** [`63164a0b6a`](https://github.com/patrickdugan/Distillfall/commit/63164a0b6a52b8b42aafccc9efae543eb3318b5b)
- **Baseline shard index commit:** [`156066e348`](https://github.com/MoralityLabAI/DataGoblin/blob/156066e34861d3498c70b85f87aa24d976885073/papers/pretraining/SHARD_GAIN_INDEX.md)
- **Rights/privacy gate:** Unchanged Distillfall `safety.py` + `DECONTAM_RX` (`diagnosis_fp_flag` reported strictly as diagnostic).

| Corpus | Lane | Rows | Served Tok | Unique Tok | Clean Tok | Retok (Aleph) | Loss-Bearing | Pos | Repair | Audit | Excl Saf | Excl Dup | Excl Leak | Trunc | Diag FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `distillfall_inky_r2` | `agonist_train` | 8,656 | 15,534,107 | 168,707 | 147,629 | 15,200,305 | **1,141** | 4 | 0 | 82 | 738 | 7,832 | 0 | 92 | 186 |
| `distillfall_inky_r2` | `cf_families` | 8,654 | 24,949,635 | 24,949,635 | 24,827,057 | 25,397,020 | **2,119,115** | 8,617 | 0 | 15 | 22 | 0 | 0 | 15 | 0 |
| `distillfall_inky_r2` | `constellation_train` | 8,654 | 27,801,941 | 27,801,941 | 19,512,855 | 25,983,561 | **137,119** | 5,715 | 0 | 2,930 | 9 | 0 | 0 | 1,573 | 0 |
| `distillfall_inky_r2` | `distill_bench_train` | 8,657 | 14,790,535 | 219,967 | 206,317 | 14,258,414 | **0** | 0 | 0 | 129 | 0 | 8,528 | 0 | 201 | 0 |
| `distillfall_inky_r2` | `mrmb_train` | 8,657 | 11,754,606 | 1,202,992 | 1,164,755 | 10,646,792 | **29,193** | 786 | 0 | 50 | 33 | 7,788 | 0 | 42 | 0 |
| `distillfall_inky_r2` | `wiki_compact_cited` | 8,656 | 5,171,604 | 5,171,604 | 5,171,604 | 5,370,883 | **1,183,088** | 8,645 | 0 | 11 | 0 | 0 | 0 | 0 | 0 |
| `distillfall_prime_r1` | `dg_gym` | 6,596 | 40,232,126 | 39,360,090 | 24,896,065 | 41,777,043 | **11,630,086** | 4,545 | 0 | 980 | 841 | 230 | 0 | 1,124 | 359 |
| `distillfall_prime_r1` | `dyads` | 5,753 | 12,937,641 | 7,944,659 | 7,089,541 | 14,523,385 | **4,875,045** | 0 | 3,151 | 3 | 613 | 1,986 | 0 | 3 | 581 |
| `distillfall_prime_r1` | `goose_fillout` | 6,570 | 12,869,809 | 12,869,809 | 4,983,940 | 6,183,888 | **1,735,888** | 5,565 | 0 | 935 | 70 | 0 | 0 | 902 | 14 |
| `distillfall_prime_r1` | `prime_rlm` | 6,589 | 33,961,925 | 25,316,173 | 24,764,462 | 4,758,207 | **530,493** | 270 | 1,166 | 2,906 | 99 | 2,148 | 0 | 0 | 0 |

**Totals:** `77,442` rows | served `200,003,929` | unique `145,005,577` | clean `112,764,225` | retokenized `164,099,498` | loss-bearing **`22,241,168`** | `diagnosis` FP flags `1,140`.

> Note: `distillfall_prime_r1` `dg_gym`, `dyads`, and `goose_fillout` carry no row-level outcome verifier receipt; `task_outcome` and `evidence_citation_validity` are marked `unknown`. Whole-shard eval gains are NEVER assigned to rows.
