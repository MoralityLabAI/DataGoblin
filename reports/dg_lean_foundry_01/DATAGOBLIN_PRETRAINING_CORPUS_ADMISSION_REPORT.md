# DG-LEAN-01 — DataGoblin Pretraining Corpus Admission Report

**Custody:** Independently authorized Lean mathematics only (`teacher_data_included: false`, `fable_outputs_included: false`)  
**Pack Manifest SHA-256:** `b346988a618236dac38958fbc0bc606cc76e330dc71cc1df5707297f3c2684e0`  
**Aleph Tokenizer (`llama24`, vocab 49,152) SHA-256:** `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`  
**Durable Dataset Storage (HF private):** `https://huggingface.co/datasets/AlephFunk/dg-lean01-verified-corpus`

## 1. Refreshed Cross-Repository Lean Source Inventory

Relative to the November 19, 2026 224-repository baseline (`21` repos with Lean, `1,219` files, `84,889,171` bytes, including `7` giant Semaev numerical certificate files totaling `74,515,825` bytes), local scanning across **82** owned MoralityLabAI/patrickdugan checkouts (`16` with tracked `.lean` files at `HEAD` / default branch, `6` historical catalog repos absent locally and explicitly flagged) yields:

| Lane | Unique Blobs | Unique Bytes | Unique Aleph Tokens | Pretraining Eligibility |
| --- | ---: | ---: | ---: | --- |
| `reference_candidate` (ordinary `.lean` proofs, `<= 1 MB`) | 482 | 5,624,690 | **2,714,488** | Reference / raw source lane (separate from kernel-checked tactic supervision) |
| `reserved_candidate` (tests, eval, val, fixtures) | 11 | 5,589,130 | 3,556,488 | **Excluded from training** (holdout protection) |
| `research_only_quarantine` (GoblinWorld / Fable / COTP / SRS Lean) | 19 | 305,052 | 189,861 | **Strictly quarantined** (`training_eligible: false`) |
| `large_certificate` (historical 7 Semaev certificates `> 1 MB`) | 0 local / 7 baseline | 0 local / 74,515,825 baseline | Tracked separately | **Separated from ordinary mathematical proofs** |

Notable growth since 2026-11-19:
- `patrickdugan/MathCan`: `122` -> **`202`** tracked `.lean` files (`1,055,946` bytes).
- `MoralityLabAI/LoopedTransformers`: `93` -> **`133`** tracked `.lean` files (`8,473,143` bytes).
- `MoralityLabAI/DataGoblin`: `0` -> **`17`** tracked `.lean` files (`22,311` bytes; all GoblinWorld Fable-authored Lean files isolated in `research_only_quarantine`).

## 2. Consolidated Kernel-Verified Proof Corpus (`training/data/lean_foundry/consolidated_corpus_manifest.json`)

Four independently authorized, kernel-verified Lean datasets were collated with two-pass streaming SHA-256 verification, cross-split lineage/statement quarantine, alpha-structural collision auditing, and strict preservation of all 11 original splits:

| Source ID | Adapter | Kernel Verification Basis | Collated Examples | Aleph Tokens | Train Eligible? |
| --- | --- | --- | ---: | ---: | --- |
| `lcgrt_v1` | `lcgrt_shards` | Lean 4.19.0 standalone cert + REPL kernel (`26,800` theorems; `24,000` train / `163,124` states) | 256,271 | 99,231,791 | `train` only; `val` & 4 `test_*` splits preserved |
| `lcgrt_mirror` | `lcgrt_shards` | Lean 4.19.0 shortcut-free mirror shards (`13,000` theorems; `12,000` train) | 109,571 | 58,063,157 | `train` only; `val` & 2 `test_mirror_*` splits preserved |
| `mathlib_full_v419` | `lcgrt_mathlib_trace_v2` | Mathlib4 v4.19.0 (Apache-2.0) kernel-traced candidate trials (`398,556` trials, failed + closing tactics) | 30,670 | 12,254,442 | `train` only; `val`, `test_file`, `test_family`, `test_long` preserved |
| `bpd_lg02_v1` | `bpd_lg02_v1` | Pinned `BPD-LG-02` regenerated & independently Lean 4.19.0 kernel-verified (`6/6` files passed, `192` positive proofs + `192` negative finite-model refutations) | 384 | 508,304 | `train` only; `dev` & `test` preserved |
| **Total** | — | **70,857 verified proof roots; 70,854 unique normalized statements** | **396,896** | **170,057,694** (20,370,198 unique stmt tok) | **Train split: 336,848 rows / 134,523,425 Aleph tokens** |

## 3. Deduplication, Holdout Integrity & Custody Gates

- **Exact cross-split lineage/statement collisions:** `0` (`alpha_structural_cross_split_train_roots: 0`).
- **Duplicate examples dropped:** `3`.
- **Preserved evaluation holdouts (never admitted to training):**
  - `development`: `7,099` rows (`2,981,917` Aleph tokens)
  - `test_id`: `5,497` rows (`1,991,459` Aleph tokens)
  - `test_depth` (depth 7–12 OOD): `11,781` rows (`8,425,399` Aleph tokens)
  - `test_family` (`alt-cycle`, `tree-deep`): `8,167` rows (`3,504,317` Aleph tokens)
  - `test_dep` (3-premise arity OOD): `7,422` rows (`3,124,188` Aleph tokens)
  - `test_mirror_id` (misleading decoys): `2,420` rows (`1,125,315` Aleph tokens)
  - `test_mirror_deep` (deep misleading decoys): `6,445` rows (`8,272,312` Aleph tokens)
  - `test_file` (Mathlib held-out files): `857` rows (`342,388` Aleph tokens)
  - `test_long` (Mathlib long proofs): `10,296` rows (`5,676,888` Aleph tokens)
  - `test` (`BPD-LG-02` holdout): `64` rows (`90,086` Aleph tokens)
  - Historical `c4` archive remains strictly `evaluation_only`.
- **Fable / Teacher Contamination Check:** `teacher_data_included: false`; `0` Fable tokens admitted.

## 4. Admission Verdict for Aleph / Pocket Goblin Pretraining

| Split / Lane | Admission Decision | Recommended Weight / Role |
| --- | --- | --- |
| `train.jsonl.gz` (`lcgrt_v1` + `lcgrt_mirror` + `mathlib_full_v419` + `bpd_lg02_v1`: `134.52M` Aleph tokens) | **ADMIT (Train Split Only)** | Primary structured proof-state, failed-tactic, and refutation curriculum (upweight `mathlib_full_v419` and `bpd_lg02_v1` relative to raw token count to avoid Horn-clause dominance) |
| Owned `reference_candidate` `.lean` source (`2.71M` unique Aleph tokens across 16 repos) | **ADMIT (Raw Lean Source Lane)** | Supplemental formal-language pretraining lane; never assigned synthetic kernel-closure labels |
| Giant numerical certificates (`7` Semaev files, `74.5 MB`) | **EXCLUDE from standard LM mix** | Retain in certificate archive only; prevents low-entropy numerical bloat |
| All 10 evaluation/dev splits + historical `c4` + `reserved_candidate` | **QUARANTINE (Eval-Only)** | Strictly excluded from pretraining and adapter selection |
| All Fable outputs (`DG-COTP-02`, `DG-RPG-01/02`, `DG-LEAN-01` Phase 2/5) | **PROHIBITED (Research-Only Custody)** | Never enters Aleph or student pretraining |
