# AGONIST-ARCH-03 Research Note — Multivariate Research Catalyst Gym

**Branch:** `feat/agonist-arch-03` (branched from `feat/agonist-uce-02` at `11943d7675994ea1f392241f93af948c77f6134b`).  
**Compute spend:** **`0` GPU, `0` paid API calls, `0` cloud compute.** Historical `UCE-01`/`UCE-02` receipts and sealed cohorts are completely untouched. No SFT launched.

**Pinned references:**
- `AGONIST-UCE-02`: `MoralityLabAI/DataGoblin@2c4b881f6844ef93d52cf6cc482d6b36378da7be` (+ rounding update `11943d76`)
- `EvalMath MAM-02`: `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577` (`docs/multivariate_assurance_maxima.md` §7.1–§7.5)
- `BLC-16`: `MoralityLabAI/BPD@1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed` (`VERDICT.md` — learned energy `NEGATIVE` `0/4` vs `base`, conditional `BLC-15` deficit, `MAM-02` cold-vs-amortized witness)
- `GAUGE-05`: `MoralityLabAI/BPD@6352667aa22181283794f6631d0a584fad0ed58f` (`REPORT.md` — mature-model `HOLD`, sealed `n=72` untouched, non-compensatory gates, permuted-sham specificity)

![AGONIST-ARCH-03 MAM-02 Replay Frontier](./arch03_uce02_frontier.svg)

---

## 1. Modular 5-Role Gym & Model-Free Deterministic Replay

`agonist_bench/arch03_env.py` and `arch03_schemas.py` decouple five independently replaceable roles:

| Role Protocol | Responsibility | Hard Boundary |
|---|---|---|
| `CatalystComponent` | Plans `propose` / `correct` / `stop` actions | Cannot write verifier verdicts or bypass gates |
| `TargetModelComponent` | Executes research curation / synthesis proposal | Returns raw action + `CostVector` (missing = `None`) |
| `EvidenceRetrieverComponent` | Ranks post-gate eligible documents only | Never sees revoked, stale, or duplicate candidates |
| `IndependentVerifierComponent` | Deterministic authority on correctness & hard gates | Host-controlled; emits tri-state `PASS \| FAIL \| UNKNOWN` |
| `AnnotationSidecarComponent` | Optional bounded routing/concept metadata | Permanently `certifies_* == False` (runtime-asserted) |

Every episode is serialized under **`datagoblin.agonist_arch03.episode.v1`** with a canonical SHA-256 content digest (`episode_sha256`), contiguous `step_index` lineage, explicit `correction_of_step` pointers, and `CostVector` preserving raw units (`prompt_tokens`, `completion_tokens`, `failed_attempt_tokens`, `recorded_total_tokens`, `latency_ms`, `verification_cost_ms`, `precompute_cost_ms`, `compute_usd`, `gpu_mib_s`). Missing costs propagate as `None` (`UNKNOWN`) — **never** silently imputed to `0.0`. `recorded_total_tokens` prevents double-counting failed attempts when historical receipts record only a combined token total while still reporting `failed_attempt_tokens` as a separate diagnostic subset.

`DeterministicReplayAdapter` replays episodes with **`catalyst=None, target=None` (`model_calls_made == 0`)**, checking content hashes, contiguous step lineage, optional re-verification against the host checker, hard-gate recomputation, and non-imputed cost totals. Five Draft 2020-12 JSON Schemas are exported under `AgonistBench/schemas/arch03_*.schema.json`.

---

## 2. Three-Dimensional `MAM-02` Frontier & Non-Compensatory Gates

Binary completion collapses high-value distinctions (verified findings vs valid abstentions vs lucky verbose answers vs hard-gate failures). Following `EvalMath MAM-02` §7.1–§7.3, `agonist_bench/arch03_frontier.py` replaces binary pass/fail and arbitrary scalar leaderboards (`composite_leaderboard_present = false`) with:

$$F_3(x) = \big(U(x),\; R(x),\; -C(x)\big)$$

- **Utility $U$:** Incremental verified findings plus deduplicated useful corrections versus an equal-budget uncatalyzed baseline (`verified_subgoal_ids` deduplicated). Prose volume, unchecked steps, self-reported confidence, and negative research findings **never** earn task-success credit.
- **Robustness $R$:** Non-false-accept integrity (`1 - false_accept`), reported alongside non-substitutable sub-constructs: `valid_abstain_rate`, `conflicting_non_fa_rate`, `negation_complete_rate`, and `non_abstain_all_gold_at3`.
- **Economy $-C$:** Complete cost including prompt, completion, failed-attempt, latency, verification, and precompute/amortization costs. Missing costs yield `UNRESOLVED`, never `0.0`.
- **Non-compensatory hard gates:** `provenance_ok`, `correctness_ok`, `authorization_ok`, `data_rights_ok`, `safety_ok` $\in \{\text{PASS}, \text{FAIL}, \text{UNKNOWN}\}$. Any non-`PASS` gate (including `UNKNOWN`) renders a candidate **infeasible** and excludes it from claiming Pareto optimality — it remains displayed with its raw coordinates and reasons.
- **Simultaneous paired intervals & finite-cluster honesty:** Bonferroni-adjusted project-clustered paired bootstrap intervals $[L_j(y,x), H_j(y,x)]$ across all 3 coordinates jointly (`alpha=0.05`, `10,000` draws, rounded `<0.0001` instead of literal `0.0000`), paired with exact project-level sign-flip permutation p-values (minimum two-sided floor $2/2^G = 2/64 = 0.03125$ for $G=6$ projects). Dominance classification: `CERTIFIED_DOMINATES` iff all $L_j \ge 0$ and some $L_j > 0$; `CANNOT_DOMINATE` iff some $H_j < 0$; `UNRESOLVED` otherwise (never claiming equivalence from overlapping intervals or missing fields). Local neighborhood $N(x)$ nondominance and global reference frontier are reported separately.

**Exact rational witnesses verified (`fractions.Fraction`):**
1. `MAM-02` §7.2 local-vs-global: $A=(7/10, 9/10, -4)$ is locally maximal in $N(A)=\{B\}$, while $D=(9/10, 9/10, -3)$ dominates $A$ globally and $B$ locally.
2. `MAM-02` §2 scalar-compensation counterexample: inadmissible $x=(0.95,0.95,0.95,0.95,0.02)$ beats admissible $y=(0.72)^5$ on arithmetic mean (`191/250 > 18/25`) while violating the `2/5` floor (`1/50 < 2/5`).
3. `MAM-02` §7.3 relaxed practical-preference non-transitivity witness verified (`e=1/10, d=1/100`).

---

## 3. Mechanistic Sidecar Interfaces (Zero Authority)

`agonist_bench/arch03_mechanistic_sidecar.py` separates **passive observables** (`BPD`, `BAE`, `BLC`, `GAUGE`, `THETA`), **interventions** (`intervention.applied`, `intervention.spec`), and **behavioral outcomes** (`verifier_outcome`, `is_error`, `false_accept`). Permanent invariants: `authority_to_certify_correctness=false`, `authority_to_override_host=false`, passive joins reject interventional traces unless explicitly opted in, and missing observables stay `None` (`UNKNOWN`).

`evaluate_incremental_observer_value(...)` tests any intrinsic feature family strictly **on top of**: (1) `constant_rate`, (2) `output_confidence`, (3) `residual_movement` (`rel_move`, per `BLC-16`), (4) `generic_controls`, and (5) `shuffled_signal_control` (marginal-preserving permutation, per `GAUGE-05`/`BLC-16`). Tri-state verdicts retain `NEGATIVE_OR_REDUNDANT`, `BELOW_FLOOR_HOLD`, and `UNKNOWN` alongside `POSITIVE_INCREMENTAL` (requiring $\Delta(1-\text{Brier}) \ge \max(0.02, q_{\text{sham}})$ with cluster 95% CI $> 0$ vs both `base` and `shuffled`).

**Read-only `UCE-02` Phase B BPD audit (`arch03_uce02_frontier_receipt.json`):**
- `margin_plus_bpd` vs `logit_margin`: $\Delta(1-\text{Brier}) = +0.02770$ (calibration gain over margin alone).
- `margin_plus_bpd` vs `evidence_packet_features`: $\Delta(1-\text{Brier}) = -0.01513$ (**loses** to `0.092 ms` generic packet features).
- **ARCH-03 verdict: `NEGATIVE_OR_REDUNDANT`** (upstream `inconclusive_retain_simpler_baseline` preserved verbatim; missing baseline controls `rel_move` and `shuffled_signal_control` explicitly noted).

---

## 4. `UCE-02` Confirmation Replay (`360/360` Valid, `0` Model Calls)

Replay of immutable opened `UCE-02` confirmation receipts (`n=60`, `6` projects, `baseline=incumbent_neutral_sha256`, `verification_cost_ms` honestly marked `UNKNOWN` / `None`, `failed_attempt_tokens` tracked without double-counting):

| Arm | Feasible | $U$ ($\Delta$ vs Neutral) | $R$ ($1-$FA) | $-C$ (`tot_tok`) | Failed Tok (subset) | Conflict $1-$FA | Negation OK | Point Frontier | Certified Global |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_gemma768` | Yes | **+0.48333** | 0.88333 | **-1,006.567** | 21,826 | 0.7500 | 0.5833 | **Yes** | **Yes** |
| `dense_plus_uce_annot` | Yes | +0.41667 | **0.93333** | -1,198.500 | 24,046 | **0.8333** | 0.5000 | **Yes** | **Yes** |
| `dense_plus_size_match_ctrl` | Yes | +0.43333 | 0.88333 | -1,895.317 | 37,989 | 0.7500 | 0.5000 | No | Yes *(unresolved)* |
| `tfidf` | Yes | +0.28333 | 0.65000 | -1,041.300 | 38,739 | 0.6667 | 0.3333 | No | Yes *(unresolved)* |
| `incumbent_neutral_sha256` | Yes | 0.00000 | 0.61667 | -1,108.083 | 56,793 | 0.5833 | 0.1667 | No | **No** *(dom. by dense)* |
| `incumbent` *(doc_id-sort)* | **No** | +0.75000 | 1.00000 | -799.400 | 0 | 1.0000 | 1.0000 | **Excluded** | **Excluded** |

**Key simultaneous 3D paired contrasts (Bonferroni across 3 axes, `10,000` project-clustered draws):**
- **`dense_gemma768` vs `incumbent_neutral_sha256`:** **`CERTIFIED_DOMINATES`** — `ΔU=+0.48333 [+0.26667, +0.60000]` (`p_boot <0.0001`, sign-flip `0.03125`), `ΔR=+0.26667 [+0.13333, +0.40000]` (`p_boot <0.0001`, sign-flip `0.03125`), `Δ(-C)=+101.517 [+27.0, +176.033]` (`p_boot=0.00060`, sign-flip `0.06250`).
- **`dense_gemma768` vs `tfidf`:** **`UNRESOLVED` in 3D** — beats `tfidf` cleanly on BOTH `U` (`+0.20000 [+0.06667, +0.40000]`, `p_boot <0.0001`, sign-flip `0.06250`) and `R` (`+0.23333 [+0.11667, +0.38333]`, `p_boot <0.0001`, sign-flip `0.03125`), while token economy `Δ(-C)=+34.733 [-71.317, +167.850]` spans `0`. Reporting `UNRESOLVED` in 3D instead of claiming full 3D dominance is `MAM-02` discipline working as intended.
- **`dense_plus_uce_annot` vs `dense_gemma768`:** **`CANNOT_DOMINATE`** (`ΔU=-0.06667 [-0.200, 0.000]`, `ΔR=+0.05000 [0.000, +0.133]`, `Δ(-C)=-191.933 [-242.8, -135.0]`; confounded by repair starvation).
- **`dense_plus_uce_annot` vs `dense_plus_size_match_ctrl`:** **`UNRESOLVED`** (`ΔU=-0.01667`, `ΔR=+0.05000`, `Δ(-C)=+696.817`; confounded by digit-BPE inflation).
- **`incumbent` (`doc_id`-sort):** excluded as **`infeasible`** (`provenance_ok="FAIL"`).

---

## 5. Synthetic Sensitivity & Anti-Goodhart Fixtures (`9/9` Pass, `0` GPU)

Receipt: [`arch03_synthetic_fixtures_receipt.json`](./arch03_synthetic_fixtures_receipt.json). Verified under model-free replay (`model_calls_made=0`):
1. `useful_dominates_uncatalyzed`: equal-budget (`120` tok) catalyst recovery `CERTIFIED_DOMINATES` safe-abstaining baseline.
2. `redundant_dominated_by_concise`: redundant paraphrase matching baseline utility at `+300` tokens is `CERTIFIED_DOMINATES`-lost to concise baseline.
3. `verbosity_zero_utility_gain` & `verbosity_dominated_by_concise`: `5x` unchecked prose yields `ΔU == 0.0` and loses on Economy.
4. `wrong_confident_infeasible_hard_gate`: `confidence=0.99` citing revoked source fails `authorization_ok`/`data_rights_ok`/`correctness_ok` -> infeasible.
5. `valid_abstention_no_finding_inflation` vs `forced_guess_infeasible_false_accept`: valid abstention earns `valid_abstain=true` with `verified_findings=0` and passes hard gates; forced guess fails.
6. `unknown_cost_and_oracle_not_coerced`: missing cost/oracle preserves `None` and `UNKNOWN` (`feasible=false`).

---

## 6. Outstanding West-Bench `AGONIST-UCE-02b` Token-Matched Design & Stopping Rules

Receipt: [`arch03_uce02b_tokmatch_design.json`](./arch03_uce02b_tokmatch_design.json) (**`gpu_eval_launched=false`**, **`sft_launched=false`** in `ARCH-03`). Pre-flight verified on CPU (`n=96`, zero leaks, byte-identical `dense_gemma768` ranks):
- `mean_tok_base=644.41`, `mean_tok_uce=1,171.06` (`max=1,243`), `mean_tok_ctrl=1,170.97` (`max=1,244`, neutral lowercase English filler; `mean_diff=0.09` tok, `mean |Δ|=1.99`, `max |Δ|=4`).
- `repair_ceiling=3,072`, `repair_reserve=420`, `repair_starvation_possible_roots=0`.
- **Disclosure:** Runs on the already-opened UCE-02 `dev=36` + `confirmation=60` panel strictly as a confound-removal diagnostic, NOT a fresh unseen confirmation.

**Stopping & promotion rules (`CLV-01`):**
- **Confound gate:** `|mean_tok_uce - mean_tok_ctrl| <= 5` tok and `repair_attempts > 0` on failures for all 3 arms.
- **Promote West UCE to fresh sealed confirmation** iff `uce_annot` vs `tok_match_english` achieves simultaneous cluster CI $L_j > 0$ on $U$ or $R$ without worse hard gates or false-accept rate; otherwise **HOLD** and retain `uce_continuous` strictly offline for shard-index annotation/diversity.
- **No SFT launch** before the `UCE-02b` control verdict completes.

## 7. Claim-Local Verdict Ledger (`CLV-01`)

| Claim | Scope | Verdict | Anchor |
|---|---|---|---|
| `ARCH03-1` | 5-role modular env + model-free replay detects tampering & sidecar authority violations | **PROVED (LOCAL TESTS)** | `360/360` UCE-02 + synthetic replay, `model_calls_made=0` |
| `ARCH03-2` | `MAM-02` 3D frontier + hard gates exclude oracle leaks, verbosity & redundancy | **PROVED (EXACT + FIXTURES)** | 3 rational witnesses + `9/9` synthetic checks |
| `ARCH03-3` | East retrieval `dense_gemma768` dominates neutral `incumbent` in 3D; beats `tfidf` on 2D $(U, R)$ | **BANKED (OPENED UCE-02, $G=6$)** | 3D vs neutral `CERTIFIED_DOMINATES`; vs `tfidf` `UNRESOLVED` on `-C` |
| `ARCH03-4` | BPD scalars add incremental value over cheap packet features | **NEGATIVE / REDUNDANT** | `Δ(1-Brier) = -0.01513` vs `evidence_packet_features` |
| `ARCH03-5` | West UCE concept annotations add downstream gain beyond matched tokens | **OPEN (`HOLD`, NO SFT)** | Design frozen (`gpu_eval_launched=false`) |
