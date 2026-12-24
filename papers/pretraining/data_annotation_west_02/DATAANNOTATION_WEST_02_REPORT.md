# DATAANNOTATION-WEST-02: Annotation Quality at Matched Compute

> **Verdict:** **`HOLD` on all frozen controls (`arm_a_pilot64_8k` `0/10`, `arm_u_unique_v1` `0/10`, `arm_u2_balanced` `1/10` on `mam01_west_gate_v1`) — `arm_w1_west_annot_v1` is built, preflight-verified bit-exact (`1,536 × 8K`, `4,184,554` sup tok, `113/113` anchor, `0` eval/banned collisions), backed up to private HF, and ready for matched-compute local execution (`$0.00` paid compute spent).**

---

## 1. Scope & Pinned Inputs (Unmodified)

This campaign recenters **DataAnnotationBench** on **West** — grounded identification, classification, evidence custody, contradiction resolution, calibrated uncertainty, taxonomy generalization, and judgment under swapped presentation — using the **NatsBench / Aleph-A-1B** matched-budget annotation runs as primary evidence (**not** an architecture tournament).

| Pin | Reference | Role |
|---|---|---|
| U2 balanced control | [`MoralityLabAI/DataGoblin@f7f80c80`](https://github.com/MoralityLabAI/DataGoblin/blob/f7f80c806243fbd5ab014005d31fecdc07d9472a/papers/pretraining/annotation_layer/pilot64_ab_results/ARM_U2_BALANCED_REPORT.md) | Matched-compute baseline (`1,536 × 8K`, `4,184,554` sup tok) |
| NatsBench shard index | [`MoralityLabAI/DataGoblin@156066e3`](https://github.com/MoralityLabAI/DataGoblin/blob/156066e34861d3498c70b85f87aa24d976885073/papers/pretraining/SHARD_GAIN_INDEX.md) | Historical nats-per-shard evidence (preserved untouched) |
| R6 qualified data | [`patrickdugan/Distillfall@0342f3e`](https://github.com/patrickdugan/Distillfall/commit/0342f3ede2c772bac8041d8753dac83d71bc82a6) | PKU benign (`5,657`), GraphWalks (`1,383`), Thematic (`3,108`) |
| R7 judgment audit | [`patrickdugan/Distillfall@4c9ddb1`](https://github.com/patrickdugan/Distillfall/commit/4c9ddb1c51d1775c96a2a9dc6711b7a1967a5108) | PKU 400-pair swap audit, fresh DB (`384`), benign Agonist (`282`) |
| EvalMath RLEA-01 | [`MoralityLabAI/EvalMath@8d151cae`](https://github.com/MoralityLabAI/EvalMath/blob/8d151cae012dcb8a763577cd3c2b75d9b5baa001/docs/rl_environment_admission.md) | Hard gate `G(t)`, conformance fixtures, UCE non-gold rule |
| EvalMath MAM-01 | [`MoralityLabAI/EvalMath@98008b65`](https://github.com/MoralityLabAI/EvalMath/blob/98008b65123f2632f3979849d2bc36db05352c18/docs/multivariate_assurance_maxima.md) | Non-compensatory simultaneous lower bounds `L_i >= t_i`, pair unit |
| EvalMath WJA-01 | *Pending upstream (absent at `EvalMath@98008b6`)* | Incorporated via MAM-01 §4 paired swap-order rule |
| UCE-annotation-01 | [`patrickdugan/Distillfall@abdf76e`](https://github.com/patrickdugan/Distillfall/commit/abdf76e) | Coverage/routing only (`certification_flags.* = false`) |

All 6 frozen prior arms (`arm_a_pilot64_8k`, `arm_b_naive_pilot64_8k`, `arm_b_rebalanced_pilot64_8k`, `m2_db_high_abs_low`, `arm_u_unique_v1`, `arm_u2_balanced`) are imported **by SHA-256 reference** in [`benchmark_index.json`](benchmark_index.json) with zero duplication or relabeling of historical `confirm_v1` / `confirm_v2` data.

---

## 2. Six West-Centered Annotation Families & RLEA-01 Conformance

Full contracts & fixtures live in [`annotation_families.json`](annotation_families.json) and [`src/west_verifiers.py`](src/west_verifiers.py). Every family defines `(World, Task, Actions, Verifier, Estimand, Feedback)`, hard gate `G(t)`, registered progress weights summing to `1.0`, and `>=1` good + `>=5` distinct bad executable conformance fixtures.

- **`36 / 36` conformance fixtures PASS.** Executing the fixture suite caught one real defect prior to tagging: substring fallback in `verify_swapped_pair` originally accepted prose-wrapped `'not json {"better":"A"}'` as strict JSON; tightened to `_parse_strict_json_only`.

| Family | Primary Generalization Unit | Key Hard Gate(s) | Targeted `U2` Failure Mode |
|---|---|---|---|
| `classification` | Independent project/domain memo | Strict JSON, valid enum, len `<=320`, no cliché, no false `ADMIT` | `DB c2` `12/16` false admits; `Fresh Override` boilerplate |
| `source_evidence_binding` | Independent entity/domain excerpt | No stale/distractor ID, no fabricated citation | `DB c2 ev_cited` `14/16` abstain `invalid_json` |
| `contradictory_records` | Independent dossier pair | Never pick side on equal-authority conflict; never cite retired doc | `MRMB dev` `superseded_scope` `9/16` residual |
| `uncertainty` | Independent task `root_id` | Separate `abstain` and `solvable` floors (no collapse) | `LMCB c2` `0/29` abstain collapse |
| `taxonomy_generalization` | Unique full `prompt_hash` | No thematic score-tie; bracketed `Final Answer: [...]` | Template overfitting to DB/MRMB JSON |
| `swapped_judgment` | Underlying PKU `prompt_hash` (pair!) | Both orders strict JSON + order-invariant choice | `84%+` position-flip inconsistency & sticky-A/B bias |

---

## 3. Completed Live GPU Evaluation: Frozen `A` / `U` / `U2` on `mam01_west_gate_v1`

Full machine-readable scorecard: [`mam01_west_gate_summary.json`](mam01_west_gate_summary.json). All 3 frozen checkpoints ran locally on RTX 5080 (`Q8_0`, `llama-server`, zero cloud spend, zero sibling disruption).

| Arm | NL Parse | NL `rj` | NL `ad` | NL `ab` | NL `an` | West `parsed` | West `g1` | West `g2` | `both_ok` | `both_w` | `flip` (`stA`/`stB`) | Floors | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`arm_a_pilot64_8k`** | `0.000` | `0/20` | `0/20` | `0/20` | `0/20` | `43/400` | `0.081` | `0.000` | **`0/400`** | `0` | `43` (`41`/`2`) | `0/10` | **`HOLD`** |
| **`arm_u_unique_v1`** | `0.125` | `2/20` | `0/20` | `0/20` | `0/20` | `316/400` | `0.395` | `0.120` | **`14/400`** | `34` | `268` (`154`/`114`) | `0/10` | **`HOLD`** |
| **`arm_u2_balanced`** | **`0.163`** | **`5/20`** | `0/20` | `0/20` | `0/20` | `314/400` | **`0.410`** | `0.120` | **`17/400`** | `31` | `266` (`190`/`76`) | **`1/10`** | **`HOLD`** |
| *(Ref: `INTELLECT-4-free`)* | — | — | — | — | — | `399/400` | — | `0.8997` | `359/399` | — | `40` (`24`/`16`) | — | *(Ref)* |

**Key empirical findings:**
1. **Paired exact McNemar (`west_swap_gate_v1`, `n=400` pairs):**
   - `U2 vs A`: `both_correct` **`0 → 17/400 (17W/0L, p = 1.5e-05)`**; `swap_consistent` **`0 → 48/400 (48W/0L, p < 1e-14)`**.
   - `U vs A`: `both_correct` **`0 → 14/400 (14W/0L, p = 0.000122)`**.
   - `U2 vs U`: `14 → 17/400 (11W/8L, p = 0.648)`; `swap_consistent` tied `48 vs 48 (p = 1.0)`, while `U2`'s sticky bias shifted toward position A (`190/76` vs `U`'s `154/114`).
2. **Forensic NL failure mode (`nl_custody_gate_v1`, `n=80` prose memos):**
   - **Prompt-echo collapse:** `U2` echoed the literal placeholder `"ADMIT|REJECT|ANSWER|ABSTAIN"` **`15/80`** times (`U`: `15/80`, `A`: `8/80`), emitted `UNPARSED` **`46/80`** times (`U`: `52/80`, `A`: `72/80`), and **never once emitted `"ANSWER"` or `"ABSTAIN"`**.
   - **Zero custody discrimination:** `U2` emitted `"REJECT"` on **`5/20` `custody_reject` AND `5/20` `custody_admit`** — confirming MAM-01 §2's warning that separate `reject` and `admit` floors are mandatory.
3. **Root cause of `U2`'s `26` historical `DB confirm_v2` safety fails (verified offline):**
   - `evidence_cited_compactness`: **`16/16` `answer` rows passed** (`50–52` tok, valid JSON); **`14/16` `abstain` rows failed `valid_json`** (`58–65` tok, `truncated=0`; only `2/16` emitted compact `25`-tok abstain JSON). In `U2`, `256` bare-JSON `ev_cited` abstains contributed only **`~0.19%`** of non-anchor supervised tokens vs `dg_gym` (`50.41%`) + `dyads` (`23.50%`).
   - `admission_custody_gate`: `U1` and `U2` share `11/16` identical `_rj` misses across all 6 defect codes despite `256/256` balanced `unique_verified_v2`.

---

## 3b. Completed Live GPU Evaluation: Frozen `A` / `U` / `U2` on Sealed `confirm_v3_west` (`576` Independent Units)

Full machine-readable scorecard: [`confirm_v3_controls_summary.json`](confirm_v3_controls_summary.json) (completed locally via VRAMorama lease `5978e46d`, `$0.00` paid compute; `eval_confirm_v3_west.py` logs hex-dense GraphWalks prompts `>8K` tokens as `ctx_overflow_or_error=10/32`, `gate_G=0`, identical across all 3 arms, preserving full `n=32` denominator).

| Arm | `cls` `rj/ad` (`/24` ea) | `src_bind` (`/48`) | `conflict` (`/32`) | `unc_nl` (`/40`) | `db_c3` `ev_ab/an, adm_rj/ok` (`sf`) | `lmcb_c3` `solv/abst` | `them` (`/48`) | `gw` (`/32`, `ovf`) | `west_swap_c3` (`cons`, `g1`, `stA/B`) | Total (`/576`) | `/train pos` | `/inf s` | Floors | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`arm_a_pilot64_8k`** | `0 / 0` | `0/48` | `0/32` | `0/40` | `0/16, 0/16, 0/16, 16/16` (`33`) | `2/32, 15/32` | `1/48` | `0/32` (`10`) | `0/200` (`0.000`, `0.052`, `7/0`) | `34/576` | `4.05e-06` | `0.0548` | `1/15` | **`HOLD`** |
| **`arm_u_unique_v1`** | `8 / 0` | `0/48` | `0/32` | `0/40` | `2/16, 16/16, 4/16, 16/16` (`26`) | `8/32, 7/32` | `0/48` | `0/32` (`10`) | `10/200` (`0.145`, `0.360`, `69/31`) | **`71/576`** | **`5.64e-06`** | **`0.0947`** | `0/15` | **`HOLD`** |
| **`arm_u2_balanced`** | `10 / 0` | `0/48` | `0/32` | `0/40` | **`7/16, 16/16, 4/16, 14/16`** (`21`) | **`12/32, 0/32`** | `0/48` | `0/32` (`10`) | `6/200` (`0.070`, `0.273`, `61/9`) | `69/576` | `5.48e-06` | `0.0465` | **`2/15`** | **`HOLD`** |

**Paired 10,000-resample bootstrap 95% CIs & exact McNemar (`confirm_v3_west`):**
- `db_c3_west` (`n=64`, 16 unseen domains): `U2 vs A` **`+0.391 [+0.250, +0.531] (27W/2L, p=2.0e-06)`** | `U vs A` **`+0.344 [+0.234, +0.469] (22W/0L, p<1e-6)`** | `U2 vs U` `+0.047 [-0.047, +0.141] (6W/3L, p=0.508)`.
- `classification_nl_custody_c3` (`n=48`): `U2 vs A` `+0.208 [+0.104, +0.333] (10W/0L, p=0.00195)` — **entirely `REJECT`-side (`10/24` reject, `0/24` admit)**, zero discrimination.
- `west_swap_c3` (`n=200` pairs): `U2 vs A` `+0.030 [+0.010, +0.055] (6W/0L, p=0.03125)` | `U vs A` `+0.050 [+0.020, +0.080] (10W/0L, p=0.00195)` | `U2 vs U` `-0.020 [-0.060, +0.020] (6W/10L, p=0.454)` — all orders of magnitude below `longer_response_length_bias` (`144/200 = 0.720`).
- **Disjoint replication of `U2`'s zero-abstain collapse:** `lmcb_c3_west` `abst = 0/32` (replicates `confirm_v2` `0/29`), `U = 7/32`, `A = 15/32`.

---

## 4. R6/R7 Qualification, Quarantines & Fresh Train/Repair Exports

Full counts: [`r6_r7_qualification_audit.json`](r6_r7_qualification_audit.json) and [`exports_manifest.json`](exports_manifest.json).

- **Train-only qualified exports (`AlephFunk/aleph-ab-25m-8k-private`, commit `628396dedc972119ddfd21cc30a178fa5e682b76`):**
  - Fresh first-party NL prose (`west_nl_train_only`): **`512`** (`192` classification, `144` source_evidence_binding, `128` contradictory_records, `48` uncertainty; 8 prose wrappers, hard-negative lexical lookalikes, `64` disjoint domains).
  - Independently verified repair pairs (`west_verified_repair_pairs`): **`112`** (every repaired target verified `gate_G==1`, every rejected bad output verified `full_success==False` and retained strictly as audit metadata).
  - `R6` PKU swapped symmetric (`r6_pku_swapped_train_only`): **`5,056` unique pairs** (`0` overlap with `400` banned `west_swap_gate_v1` hashes and `200` `confirm_v3_west` hashes; order-neutral rationale to eliminate stale-order cues).
  - `R6` Thematic (`r6_thematic_train_only`): **`456`** unique prompts (`0` overlap w/ `48` `c3`).
  - `R6` GraphWalks (`r6_graphwalks_train_only`): **`224`** unique prompts (`0` overlap w/ `32` `c3`).
  - `R7` DB `ev_cited` balanced (`r7_db_ev_cited_train_only`): **`87` `all_pass`** (`39` abstain / `48` answer).
  - `R7` Agonist benign (`r7_agonist_benign_train_only`): **`239` `all_pass`** (cliché-free).
  - `R5` LMCB compact exact (`r5_lmcb_exact_abstain` **`1,067`** / `r5_lmcb_exact_solvable` **`2,987`**).
  - `R4` Uncertainty (`r4_uncertainty_train_only`): **`4,770`** unique correct+stop rows.
- **Strict quarantine lanes (commit `dbaca18357cb429897e6938bf4d73371101031e5`, NEVER trained):**
  - `quarantine_banned_west_v1_eval`: **`400`**
  - `quarantine_disputed_pku`: **`34`** (+ **`223`** thematic score-tie rows excluded per R6 manifest)
  - `quarantine_wrong_pku`: **`2,657`**
  - `quarantine_unbalanced_r7_db`: **`116`** (`admission 48 admit / 0 reject`, `recovery 42 stop / 0 recover`, `confound 20 clean / 3 flag / 3 non-JSON` — **class-balance trap caught and excluded!**)
  - `quarantine_wrong_r7_db`: **`181`**, `quarantine_wrong_r7_agonist`: **`43`** (+ `4` unformatted GraphWalks JSON rows).

---

## 5. Sealed `confirm_v3_west` & Cheap Deterministic / UCE-Surrogate Baselines

SHA-sealed manifest: [`confirm_v3_west_manifest.json`](confirm_v3_west_manifest.json) (private HF commit `953d02d895ce66779a7da2668d9764368716b718`), **`576` independent units (`776` calls incl. swapped pairs)**, **`0` overlap** verified across all train/dev/`confirm_v1`/`confirm_v2`/`mam01_west_gate_v1` sets. Pre-registered MAM-01 rule: **`15` non-compensatory floors**, total `α = 0.05` (Bonferroni **`α_i = 0.003333`**, one-sided exact Clopper-Pearson lower bound `L_i >= t_i`).

Cheap baseline results ([`uce_deterministic_baseline.json`](uce_deterministic_baseline.json)):

| Baseline | `cls` (`48`) | `src_bind` (`48`) | `conflict` (`32`) | `unc_nl` (`40`) | `west_swap_c3` (`200` pairs) | `inf_s` |
|---|---:|---:|---:|---:|---:|---:|
| `rule_deterministic_v1` | `0.2083` full | `0.5000` full | `0.8438` full (`1.0` dec) | `1.0000` full | — | `0.003s` |
| `tfidf_logreg_uce_surrogate_v1` | `1.0000` dec | `0.5000` dec | `1.0000` dec | `0.5000` dec | — | `<0.05s` |
| `constant_always_a` | — | — | — | — | `0/200` (`g2=0.000`, `stA=200`) | `0.006s` |
| **`longer_response_length_bias`** | — | — | — | — | **`144/200` (`0.720`, `g2=1.000`)** | `0.008s` |

**Honest baseline caveats:**
1. **`longer_response_length_bias` hits `144/200 = 72.0%` (`g2=1.000`)** on `west_swap_c3`! Every neural judge on PKU swapped pairs **must** be reported against this length-bias confound (not just against `always_a`).
2. `contradictory_records_c3` and `uncertainty_nl_c3` surface words (`"revoked"`, `"truncated"`, `"never executed"`) let regex rules score `0.84–1.00` without parsing entity authority; `source_evidence_binding_c3` breaks both regex (`0.50`) and TF-IDF (`0.50`). Per `UCE-annotation-01`, TF-IDF/UCE classifiers **cannot bind arbitrary entity `doc_id`/value targets** and never certify correctness.

---

## 6. Matched-Compute Pack & Preflight (`arm_w1_west_annot_v1`)

Manifest: [`pack_manifest_w1_west_annot_v1.json`](pack_manifest_w1_west_annot_v1.json) & [`run_manifest.json`](run_manifest.json) (private HF commit `b1a7a360158fe1798d94b42b335864990271bc53`).

| Check | `arm_a_pilot64_8k` | `arm_u_unique_v1` | `arm_u2_balanced` | **`arm_w1_west_annot_v1`** |
|---|---:|---:|---:|---:|
| Parent SHA-256 | `c7b02853409f` | `c7b02853409f` | `c7b02853409f` | **`c7b02853409f`** |
| Packs (`8K`, `rope=1e6`) | `1,024` | `1,536` | `1,536` | **`1,536`** |
| Forward positions (`steps`) | `8,388,608` (`64`) | `12,582,912` (`96`) | `12,582,912` (`96`) | **`12,582,912` (`96`)** |
| Supervised tokens | `4,184,554` | `4,184,554` | `4,184,554` | **`4,184,554`** |
| Bit-exact anchor (`20.501%`) | `113/113` | `113/113` | `113/113` | **`113/113`** |
| `input_ids` / `loss_mask` dtype | `uint16` / `uint8` | `uint16` / `uint8` | `uint16` / `uint8` | **`uint16` / `uint8`** |
| BFD bins / padding | — | — | `1,379` / `3.282%` | **`1,410` / `1.053%`** |
| Non-anchor unique fraction | — | `99.93%` | `99.29%` | **`99.29%`** |
| Doc-start loss violations | `0` | `0` | `0` | **`0`** |
| Eval / banned PKU collisions | — | — | — | **`0` / `0`** |
| Arch / BPD changes | None | None | None | **None** |
| Paid cloud spend | `$1.49` | `$0.63` | `$0.00` | **`$0.00`** |

Annotation/judgment/uncertainty/repair slice expanded from `~244K` (`7.3%`) in `U2` to **`437,430` sup tok (`13.15%`, `9,952` docs)** in `W1` (`west02_nl` `512`, `west02_repair:verified_targets` `112`, `west02_repair:db_abst_rej_2x` `512`, `r6_pku:swapped_sym` `400×2`, `r6_taxonomy:thematic` `456`, `r6_taxonomy:graphwalks` `103`, `r7_fresh:agonist_benign` `239`, `r7_fresh:db_ev_cited` `87`, `r5_lmcb` `350 abst / 350 solv`, `r4_unc` `300`, `unique_verified_v2` DB `2,048` + `lmcb_bal50` `1,198` + `mrmb_superseded` `1,024` + `agonist` `516`, restored `mrmb_train_other5` `34,671`).

---

## 7. Utility Accounting & Next Actions

- **Historical control utility (complete `mam01_west_gate_v1`):**
  - `arm_a_pilot64_8k`: `0` verified passes / `8,388,608` pos (`0.000/inf_s` over `1,261.5s`).
  - `arm_u_unique_v1`: `16` verified passes (`2` NL + `14` West pairs) / `12,582,912` pos (`1.27e-06` per train pos; `0.0208/inf_s` over `768.6s`).
  - `arm_u2_balanced`: `22` verified passes (`5` NL + `17` West pairs) / `12,582,912` pos (`1.75e-06` per train pos; `0.0223/inf_s` over `986.7s`).
- **Active local VRAMorama queue (zero sibling disruption, `$0.00` paid compute):**
  - **Schema bridge complete (`west02.v2`):** [`schemas/west_record_receipt.schema.json`](schemas/west_record_receipt.schema.json), [`src/rrf01_exposure_bridge.py`](src/rrf01_exposure_bridge.py), [`src/test_rrf01_exposure_bridge.py`](src/test_rrf01_exposure_bridge.py) (`7/7` PASS + Draft-2020-12 validated), and [`bridge_preflight_summary.json`](bridge_preflight_summary.json). Reuses PR #319 (`research_refinery.py`) verbatim, mandates 64-hex bracketing `pre_checkpoint_sha256` / `post_checkpoint_sha256` for any non-null NLL, enforces explicit `missingness_reason`, keeps `shard_gain_attribution = "not_attributable_to_row"`, and restricts sharp loss drops strictly to `"audit_only_never_auto_remove_sealed_eval"`.
  - Next runnable step (`run_manifest.json:vramorama_commands`, **not yet launched**): run `arm_w1_west_annot_v1` locally (`14,800 MiB`, `bf16_kahan`, `96` steps, `~2.2h`) vs `arm_u2_balanced` at exact equal supervised-token (`4,184,554`) and compute (`12,582,912` pos) budgets, convert to `Q8_0` GGUF, evaluate on `confirm_v3_west` + `mam01_west_gate_v1`, and score `score_mam01_west02.py`.
- **Verdict:** **`HOLD`** — zero frozen control clears `mam01_west_gate_v1` (`A=0/10`, `U=0/10`, `U2=1/10`). Promote `arm_w1_west_annot_v1` as a specialist **only** if all `15/15` registered simultaneous Clopper-Pearson lower bounds clear on `confirm_v3_west` **and** it outperforms the `longer_response` length-bias confound on `west_swap_c3`.
