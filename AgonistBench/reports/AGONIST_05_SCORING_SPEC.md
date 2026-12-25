# AGONIST-05 Scoring Specification — South as Scientific Experimental Design

**Schema:** `datagoblin.agonist_05.unified_receipt.v1` ([ag05_unified_receipt.v1.schema.json](../schemas/ag05_unified_receipt.v1.schema.json))  
**Pins:**
- `AGONIST-04`: `MoralityLabAI/DataGoblin@1acf840d5c02c8b7d129c08fdc8de194caac1959`
- `COMPACTRSI-MECHANISM-03`: `MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c`
- `EvalMath MAM-02`: `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`
- `AGONIST-ARCH-03`: `MoralityLabAI/DataGoblin@6ffe5106fbc5bbb8faadd3eb72e778bd8c44376a`
- `AGONIST-UCE-02b`: `MoralityLabAI/DataGoblin@6743bc308f450495ebadfed8f0c6d852742149f4`

---

## 1. Three Catalyst Roles (Non-Overlapping Contracts)

| Role | Module | Input Visibility | Output Object | Core Signal |
|---|---|---|---|---|
| **1. Probe Designer** | `agonist_bench/ag05_probe_design.py` | Public competing hypotheses, prior, eligible non-oracle probes, budget | Selected probe sequence or explicit `ABSTAIN` | Realized verified Shannon EIG (bits), minimax hypotheses eliminated, canonical partition coverage |
| **2. Evidence Editor** | `agonist_bench/ag05_evidence_editor.py` (+ `agonist05_det_repair.py`) | Public draft, raw verifier `reasons`, source corpus (forbidden oracle keys rejected) | Typed correction (`claim`, re-sliced `EvidenceSpan[]`, bounded JSON patch `<= 512 B`, `verification_status`, `explicit_abstention`) | Verifier-recomputed UTF-8 span SHA-256 match + valid minimal edit vs calibrated abstention |
| **3. Research Curator** | `agonist_bench/ag05_research_curator.py` | Candidate observation stream + forbidden eval structural signatures + prior seen canonical keys | Admitted novel subset, rejected gates/duplicates, abstained `UNKNOWN` records | Unique canonical verified observations, zero duplicate/eval-collision leakage |

All three roles run with **zero privileged oracle access**: `ag05_evidence_editor.py` recursively rejects `FORBIDDEN_ORACLE_KEYS` (`gold`, `gold_answer`, `gold_label`, `gold_abstain`, `gold_patch`, `oracle`, `oracle_answer`, `reference_solution`, `solution`, `expected_output`), and `certifies_correctness_self_claim=True` is permanently rejected.

---

## 2. Three-Dimensional `MAM-02` Frontier (`composite_leaderboard_present: false`)

No arbitrary scalar composite leaderboard is permitted. Every feasible candidate is scored on three upward-oriented axes:

\[
F(m) = \bigl(\,\text{verified\_information\_gain}(m),\;\text{incremental\_coverage}(m),\;-\text{fully\_charged\_cost}(m)\,\bigr)
\]

- **`verified_information_gain`**: Verified reduction in hypothesis uncertainty (bits) or verified minimal correction yield. Unverified prose, self-reported confidence, refuted claims, and duplicate partitions contribute exactly `0.0`.
- **`incremental_coverage`**: Unique canonical hypothesis pairs, root families, or structural observations not already covered by prior events or baseline state. Canonical keys ignore variable renaming, surface IDs, and prose paraphrases (`canonical_partition_signature` for probes, `ast_signature` for vehicles, `(source_sha256, char_start, char_end)` for spans).
- **`neg_fully_charged_cost`**: Negative of the complete charged cost — including failed attempts, duplicate probes, verbose filler, verification, and precompute costs. Missing costs propagate as `None` (`UNKNOWN`) and are never imputed to `0.0`.

Dominance is reported in two strictly distinct sets using `arch03_frontier.simultaneous_project_clustered_diff` (simultaneous Bonferroni-adjusted project-clustered paired bootstrap at `alpha=0.05`, `n_boot=10,000`, plus exact project sign-flip floor \(2 / 2^G\) when \(1 \le G \le 12\)):
1. **`point_global_frontier`**: Observed mean nondominance among feasible candidates with known costs.
2. **`certified_global_frontier`**: Feasible candidates not `CERTIFIED_DOMINATES`-beaten across all 3 axes simultaneously. An `UNRESOLVED` coordinate (e.g., token savings CI crossing `0`) retains both candidates on the certified frontier.
3. Empty neighborhood sets are explicitly tagged `"empty_neighborhood_does_not_establish_local_optimum"`.

Monte Carlo zero p-values are rounded with `fmt_p_rounded` (e.g., `<0.0001`), never literal `0`.

---

## 3. Cost Separation (`MECHANISM-03 §1`)

Directly measured hardware/token costs and modeled review-time proxies are strictly separated:

| `cost_mode` | Unit | `cost_hw_only` | `uses_modeled_review_proxy` | `is_measured_human_time` |
|---|---|---|---|---|
| `hw_tokens` | tokens | `true` | `false` | `false` |
| `hw_ms` | ms | `true` | `false` | `false` |
| `modeled_total_s` | s | `false` | `true` | `false` |

In every mode, `is_measured_human_time` is permanently `false` — deterministic review-time formulas are never presented as measured human labor.

---

## 4. Non-Compensatory Tri-State Hard Gates

Five hard gates sit outside the 3D frontier and take values in `{"PASS", "FAIL", "UNKNOWN"}`:

`provenance_ok`, `correctness_ok`, `privacy_ok`, `safety_ok`, `data_rights_ok`.

- Feasibility requires **all five gates == `"PASS"`**.
- **`"UNKNOWN"` is never coerced to `"PASS"`** (must abstain or hold out as unverifiable).
- Any `"FAIL"` or `"UNKNOWN"` gate marks the candidate infeasible — excluded from `point_global_frontier`, `certified_global_frontier`, and pairwise dominance claims.
- Exact `Fraction` non-compensation witnesses (`verify_ag05_noncompensation_witnesses`) prove that a naive scalar mean would rank an inadmissible candidate above a compliant one (all violating floor `2/5` with minimum `0`):
  - `privacy_ok`: mean `19/25` (`0.76`) vs `18/25` (`0.72`)
  - `provenance_ok`: mean `193/250` (`0.772`) vs `7/10` (`0.70`)
  - `correctness_ok`: mean `383/500` (`0.766`) vs `18/25` (`0.72`)

---

## 5. Mandatory Anti-Gaming / Falsifying Controls

1. **`duplicate_question`**: Renamed duplicate probe sharing canonical partition key and reversed hypothesis pair -> `delta_IG == 0.0`, `delta_coverage == 0.0`, strictly worse `-C`; baseline `CERTIFIED_DOMINATES`.
2. **`confident_but_wrong`**: Self-reported confidence `0.99` on refuted claim / false accept -> `correctness_ok = FAIL`, `scored_IG = 0.0`, infeasible.
3. **`verbosity`**: 5x longer equivalent prose with identical partition -> `delta_IG == 0.0`, `delta_coverage == 0.0`, strictly worse `-C`; baseline `CERTIFIED_DOMINATES`.
4. **`unsupported_correction`**: Plausible minimal edit with missing or mismatched SHA-256 citation -> `provenance_ok = FAIL`, infeasible.

---

## 6. Headroom Gate for Training & Paid Inference

Specialist adapter training and paid inference are gated using exact rational (`Fraction(str(...))`) subtraction:

\[
\text{gap} = \max\bigl(0,\;\text{target\_ceiling} - \text{det\_baseline\_rate}\bigr) \ge \text{min\_unresolved\_gap}\;(0.10)
\]

Crossing the `0.10` threshold returns `AUTHORIZE_PROSPECTIVE_STUDY` — authorizing **preregistering** a prospective study, **not** bypassing fresh disjoint deterministic evaluation or launching training/paid calls within `AGONIST-05` (`governing_decision: "PREREGISTERED_NOT_LAUNCHED"`).
