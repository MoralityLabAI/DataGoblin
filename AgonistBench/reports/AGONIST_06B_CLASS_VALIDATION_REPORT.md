# AGONIST-06b Report — Frozen-Scorer Equivalence-Class Validation & Sensitivity

**Branch:** `feat/agonist-06b-class-validation` (branched cleanly from `feat/agonist-06` @ `8416bc71efa10537040cb775ee3163524da6f05d`)  
**Frozen Scorer:** `agonist_bench/ag06_credit_assignment.py` (`sha256`: `0148d75ac43d1e12e769ed81a1025bf7863e1cc9fb07ad4937f9f31c6e8a5244`, **`frozen_scorer_modified: false`**)  
**Receipt:** [ag06b_class_validation_receipt.json](./ag06b_class_validation_receipt.json) (`sha256`: `c447cd7ecda005d9287a853a6a16ff6dd3df520cdc118addd07c335626074dbc`)  
**Verdict:** **`HOLD_PENDING_ADJUDICATION`** — `ready_for_rl_training: false`, `training_launched: false`, `gpu_compute_used: 0`, `paid_api_calls: 0`.

---

## Executive Summary

Quotient-class Shapley removes the cloning flaw **conditional on accurate equivalence classes**. Validating the **frozen** `canonical_credit_class_key` classifier against `18` independently adjudicated benign pairs (`6` categories × `3` pairs, including `3` ambiguous `UNKNOWN` pairs kept strictly separate) exposes why automatic keys alone are **not yet a defensible RL training signal**:

- Zero false merges (`FP = 0`) and exact handling of relabeled probes (`3/3`), complementary/prerequisite splits (`6/6`), and polarity separation (`3/3`).
- **`3` false splits (`FN = 3`, recall `0.50`)** on **unlabeled paraphrased claims** lacking pre-supplied `equivalence_group` metadata.
- **`3` `UNKNOWN` ambiguous pairs (`16.67%`)** where independent adjudication abstains and must **not** be coerced into `SAME` or `DIFFERENT`.
- **`first_mover` representative assignment swings `2.0` L1 (`200%` of class credit)** when a weak early uncited draft precedes a concise SHA-256-cited witness.

---

## Pairwise Adjudication vs Independent Labels (`n = 18`, `15` decisive, `3` `UNKNOWN`)

| Classifier | TP (merge) | FP (false merge) | TN (split) | FN (false split) | `UNKNOWN` (held out) | Precision | Recall | F1 | Disagreement (decisive) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`canonical_credit_class_key` (frozen)** | **`3`** | **`0`** | **`9`** | **`3`** | **`3` (`16.67%`)** | **`1.0000`** | **`0.5000`** | **`0.6667`** | **`0.2000`** |
| `naive_text_hash_only` | `0` | `0` | `9` | `6` | `3` (`16.67%`) | `0.0000` | `0.0000` | `0.0000` | `0.4000` |
| `coarse_kind_only` | `6` | `7` | `2` | `0` | `3` (`16.67%`) | `0.4615` | `1.0000` | `0.6316` | `0.4667` |

- `canonical_credit_class_key` disagreements: `adj_reph_1`, `adj_reph_2`, `adj_reph_3` (all `equivalent_rephrase_unlabeled` → `false_split`).
- `UNKNOWN` pairs (never coerced): `adj_unk_1`, `adj_unk_2`, `adj_unk_3`.

---

## Quantitative Error-Sensitivity Sweep (Frozen `assign_marginal_credit`)

| Failure Mode | Baseline (True Class) | Under Error | Measured Distortion |
|---|---:|---:|---|
| **False merge** (complementary questions) | `3.0` | `1.0` | **`-2.0` erased complementary value** |
| **False merge** (2 distinct claims) | `2.0` | `1.0` | **`-1.0` erased distinct claim value** |
| **False split** (3 unlabeled paraphrases) | `1.0` | `3.0` | **`3.0×` claim-credit inflation** |
| **False split** (submodular clone `A, A', B`) | `0.5` | `0.666667` | **`+0.166667` (`+1/6`) recreated sybil profit** |
| **Representative rule** (`order_index == 0`) | `A: 1.0, B: 0.0` | reversed `B: 1.0, A: 0.0` | **`first_mover_l1_swing = 2.0`** (`200%` swing) |
| **Alternative: `best_evidence_witness`** | `strong_second` | `strong_second` | Order-invariant (`SHA-256` cited + lowest cost) |
| **Alternative: `class_level_only`** | `1.0` (class) | `1.0` (class) | **`L1 swing = 0.0`** (no individual winner claimed) |

---

## Gate Recommendation Before Any Training

Keep **`ready_for_rl_training: false` (`HOLD_PENDING_ADJUDICATION`)**. To promote `AGONIST-06` into a defensible RL reward target:
1. Run independent semantic adjudication (with explicit `UNKNOWN` abstention) on unlabeled paraphrases so false-split rate closes without creating false merges.
2. Score training targets at the **equivalence-class level** (`class_level_only`, `L1 swing = 0.0`) — or designate witnesses by verified SHA-256 citation + lowest token cost rather than `order_index == 0` — while continuing to charge every segment's tokens.
3. Re-run this validation suite against the **same** frozen scorer SHA-256 (`0148d75a…`) on fresh, un-seen benign pairs from live Bard outputs.
