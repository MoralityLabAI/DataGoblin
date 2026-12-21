# AgonistBench for DataGoblin (Verifiers v2)

**AgonistBench** is a self-contained **Prime Intellect Verifiers v2** (`verifiers.v1` API, `verifiers>=0.4.1,<0.6`) multi-agent benchmark and RL environment measuring **distillation in reverse** — and specifically whether a smaller **Agonist** controller (DataGoblin) can **run a better research queue than a bigger Target model can run for itself** under an identical combined budget (`controller_tokens + worker_tokens`, wall deadline, and GPU lease).

Unlike conventional distillation (a strong teacher passively handing answers to a weak student), AgonistBench treats the **evaluated / RL-trainable model** (`agonist`) as the active orchestrator while marking the stronger partner model (`target`) **untrainable** (`agents.target.trainable = False`). Every reward, verifier check, Round-2 mutant audit, causal-structure novelty gate, frozen-learner holdout lift, mid-run shock, and combined token/GPU ledger is **strictly environment-owned**.

---

## Five Verifiable Reverse-Distillation Task Families

| Family | What It Measures | Anti-Gaming & Independent Verification |
|---|---|---|
| **`portfolio_queue`** | **Running a mixed research queue under mid-run shocks**: triaging cheap wins, promising long shots, missing-prerequisite tasks, and unfeasible traps under a single shared `controller + worker` token ceiling | Injects a deterministic mid-run constraint shock at `45%` of budget (`gpu_lease_shrink`, `evidence_superseded`, or `verifier_rejection`); credits independently verified work banked before the shock; scores deadline fraction banked + **Anytime Banking AUC** (`25/50/75/100%`) while reporting all resource currencies separately. |
| **`env_forging`** | **Two-Round verifiable env building**: Round 1 directs the Target to propose a task family, generator, and checker; Round 2 runs a separate independent evaluator | Round 1 verifies AST-safe execution (`sandbox.py`), alpha-invariant AST novelty (renamed templates earn `0`), identical `surface_cue` + single causal flip across `>=2` variables, and cryptographic provenance. Round 2 tests **24 fresh unseen seeds**, **deliberate wrong submissions (`mutant_catch_rate == 1.0`)**, **distinct valid alternatives**, and **multi-tier baseline separation**. |
| **`entropy_harvest`** | **Causal-structure novelty + proven downstream utility**: squeezing genuinely diverse counterfactuals rather than prose paraphrases or random gibberish | Rejects prose-only clones via alpha-invariant `causal_structure_signature()`, verifies single-prerequisite causal flip preserving the tempting `surface_cue`, enforces calibrated entropy + `zlib` conditional novelty gain $\Delta I(x_k \mid \mathcal{A}_{<k})$, and tests the curated batch on a frozen learner vs equal-token random & fixed-recipe baselines — **reporting diversity and learner lift separately**. |
| **`budget_orchestration`** | **Maximizing available usage & GPU/compute time within strict budgets** across heterogeneous fleets (`npu_relay`, `gpu_worker`, `target_standard`, `target_frontier`) | Discrete-event simulator (`budget_sim.py`) enforcing strict VRAM caps (OOM faults), thermal/power-cap slowdown windows (`wait_tick`), homogeneous prefix-cache discounts (`25–70%`), rate-limit batch caps, difficulty-aware escalation, and hard USD + GPU-second ceilings. |
| **`reverse_distill_cascade`** | Pure **reverse distillation**: diagnosing a weak local student's failure clusters, squeezing targeted counterfactuals from a stronger Target, auditing label noise, and lifting **sealed held-out accuracy** per unit budget | Compact frozen local student (`student_sim.py`) initialized with a surface-cue shortcut bias; sealed `48`-root held-out split hidden from both Agonist and Target; unaudited noisy Target labels degrade accuracy; reports `lift_vs_random` and `lift_vs_fixed_recipe` at equal token budget alongside `causal_structure_entropy_bits`. |

---

## First Experiment: 24 Dev Roots in Mixed Portfolios (Matched Combined Budget)

Reproducing the exact `24` PR-#378 dev roots grouped into **`6` mixed 4-task portfolios** (`cheap_win`, `promising_long_shot`, `missing_prereq`, `abandon_trap` + mid-run shock at `45%` of budget) under identical ceilings for all three arms (**`4,400` combined tokens** including controller overhead, **`24,000 ms` wall**, **`12,000 ms` initial GPU lease**):

![Anytime Banking Curve](reports/first_experiment_anytime_curve.svg)

| Arm | Fraction Banked | Anytime AUC | Pre-Shock Banked | Combined Tokens (Ctrl + Wrk) | Worker Calls | GPU ms | Tokens / Banked Unit |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DG + Target** | **`1.0000`** | **`0.5574`** | **`3.00`** | **`2,759`** (`381` + `2,378`) | **`3.67`** | **`3,530`** | **`501.6`** |
| Target Self-Directed | `0.6212` | `0.3257` | `2.50` | `4,355` (`1,616` + `2,738`) | `4.00` | `4,261` | `1,274.7` |
| Fixed-Ticket + Target | `0.2000` | `0.0609` | `0.00` | `3,076` (`196` + `2,880`) | `4.00` | `4,800` | `2,796.4` |

- **Paired Portfolio-Clustered 95% Bootstrap CIs (2,000 draws):**
  - `DG + Target` vs `Target Self-Directed`: **`+0.3788`** fraction banked (`[+0.3455, +0.4455]`), **`+0.2317`** Anytime AUC (`[+0.2102, +0.2575]`).
  - `DG + Target` vs `Fixed-Ticket + Target`: **`+0.8000`** fraction banked (`[+0.8000, +0.8000]`), **`+0.4965`** Anytime AUC (`[+0.4793, +0.5138]`).
- **Not winning by spending more:** `DG + Target` uses **fewer combined tokens** (`2,759` vs `4,355` / `3,076`), **fewer worker calls** (`3.67` vs `4.00`), and **fewer GPU-ms** (`3,530` vs `4,261` / `4,800`), banking `3.00` verified units by `50%` of budget while abandoning `6/6` traps and resolving `6/6` missing prerequisites.

Full tables, per-shock deltas, SVG plot, and raw receipts: [`reports/FIRST_EXPERIMENT_PORTFOLIO.md`](reports/FIRST_EXPERIMENT_PORTFOLIO.md) | [`reports/first_experiment_receipt.json`](reports/first_experiment_receipt.json).

---

## Scrubbed Catalyst Datasets & Disjoint Split Custody

Catalysts in [`agonist_bench/data/`](agonist_bench/data/) are harvested, strictly scrubbed (zero credentials, PII, local paths, URLs, exploits, or agent-log wrappers), and SHA-256 pinned in [`catalyst_manifest.json`](agonist_bench/data/catalyst_manifest.json) across **9 source pools** uniting user prompt corpora and public prompt/task datasets:

- **User prompt catalysts:** `user_research_taste` (scrubbed GPTExport research-taste prompts), `user_agent_sessions` (cleared Antigravity / Claude / Codex session prompts), `user_weird_speculative` (weird speculative chats), `user_scifi_creative`, and `datagoblin_tastes` (`Agonist/fixtures/tastes.jsonl`).
- **External public prompt/task catalysts:** `public_game_design` (HOL-234 discrete graph-constraint shapes), `public_math_formal` (MATH-500 & TheoremQA structural motifs — zero eval question copying), `public_code_synth` (MBPP / HumanEval invariant motifs), and `public_reasoning` (GSM8K / MMLU-Pro / ARC / CommonsenseQA structural motifs).

| Split | Tasks | Custody Guarantee |
|---|---:|---|
| `procedural` | configurable (`num_tasks`) | Generated from `train` catalysts only; zero `dev`/`confirm` overlap (for high-volume RL training). |
| `train` | `94` | Disjoint `family_id` & `source_digest` from `dev` and `confirm`. |
| `dev` | `48` (`12` / core family) + `6` `portfolio_queue` (`24` dev roots) | Pinned SHA-256 development benchmark. |
| `confirm` | `64` (`16` / core family) + `6` `portfolio_queue` (`24` confirm roots) | Pinned SHA-256 held-out evaluation split (`0` family/source collisions). |

Re-verify custody & hygiene anytime:

```bash
PYTHONPATH=AgonistBench python -m agonist_bench.cli audit-catalysts
```

---

## Reward & Logged Verifiers v2 Metrics

- **`effective_squeeze_reward` (`@vf.reward(weight=1.0)`):** Bounded in `[0.0, 1.0]`, combining verified effective output, budget/squeeze leverage, and integrity gate (`integrity_pass == False` caps reward at `0.25x`).
- **Diagnostic `@vf.metric` suite (weight `0.0`, reported separately):**
  - Core: `effective_output_score`, `squeeze_ratio`, `novelty_entropy_score`, `budget_utilization`, `integrity_pass`, `success`, `family_score` (`score_<family>`).
  - Separate resource currencies: `target_calls`, `target_tokens_used`, `combined_tokens`, `spend_usd`, `gpu_seconds_used`, `cache_hit_rate`, `verified_yield_count`, `rejected_yield_count`, `live_target_turns`.
  - v2.1 Diagnostics: `causal_structure_entropy_bits`, `lift_vs_random`, `lift_vs_fixed_recipe`, `round2_mutant_catch_rate`, `anytime_banking_auc`, `pre_shock_banked`.

---

## Measured Offline Calibration Baselines (`seed = 20261221`)

All baselines are deterministically reproducible via `python -m agonist_bench.cli bench-baselines`. See pinned receipts [`baseline_dev_receipt.json`](agonist_bench/data/baseline_dev_receipt.json) and [`baseline_confirm_receipt.json`](agonist_bench/data/baseline_confirm_receipt.json).

### Dev Split (`48` pinned core tasks, `12` per family) Across Target Strength Tiers

| Target Tier | Policy | Primary Score | Effective Output | Squeeze Ratio | Integrity Pass | Mean Spend |
|---|---|---:|---:|---:|---:|---:|
| `weak` | `idle` | `0.0000` | `0.0000` | `0.0000` | `1.00` | `$0.0000` |
| `weak` | `naive` | `0.1908` | `0.1660` | `0.3672` | `0.75` | `$0.0778` |
| `weak` | `strong_reference` | `0.9348` | `0.9313` | `0.9964` | `1.00` | `$0.0993` |
| `medium` | `naive` | `0.2414` | `0.2088` | `0.4396` | `0.75` | `$0.0882` |
| `medium` | `strong_reference` | `0.9560` | `0.9613` | `0.9964` | `1.00` | `$0.1120` |
| `strong` | `naive` | `0.2703` | `0.2144` | `0.5211` | `0.75` | `$0.1088` |
| `strong` | `strong_reference` | `0.9572` | `0.9638` | `0.9964` | `1.00` | `$0.1356` |
| `frontier` | `naive` | `0.2659` | `0.2234` | `0.4894` | `0.75` | `$0.1434` |
| `frontier` | `strong_reference` | `0.9530` | `0.9577` | `0.9964` | `1.00` | `$0.1741` |

### Sealed Confirm Split (`64` pinned core tasks, `16` per family, `frontier` Target)

| Family | Idle | Naive | Strong Reference | Strong Integrity |
|---|---:|---:|---:|---:|
| `env_forging` | `0.0000` | `0.3293` | `1.0000` | `1.00` |
| `entropy_harvest` | `0.0000` | `0.1943` | `0.9788` | `1.00` |
| `budget_orchestration` | `0.0000` | `0.0292` | `0.9489` | `1.00` |
| `reverse_distill_cascade` | `0.0000` | `0.4196` | `0.9319` | `1.00` |
| **Overall (`64` tasks)** | **`0.0000`** | **`0.2431`** | **`0.9649`** | **`1.00`** |

---

## Usage

### 1. Offline Tests, Baselines & First Portfolio Experiment (Windows / Linux / CI)

```bash
pytest AgonistBench/tests/test_agonist_bench.py -v
PYTHONPATH=AgonistBench python -m agonist_bench.cli bench-baselines --split dev --all-tiers
PYTHONPATH=AgonistBench python -m agonist_bench.cli portfolio-experiment --split dev --out-dir AgonistBench/reports
```

### 2. Prime Intellect Verifiers v2 (`vf-validate`, `vf-run`, Prime Hub — Linux / WSL2)

```bash
cd AgonistBench
uv pip install -e .

# Gold-check validation across dev core tasks + 24-root mixed portfolios
vf-validate agonist-bench --runtime.type subprocess --taskset.split dev --taskset.num-tasks 48
vf-validate agonist-bench --runtime.type subprocess --taskset.split dev --taskset.family portfolio_queue --taskset.num-tasks 6

# Offline simulated-target dev / confirm / portfolio evaluation
vf-run @ configs/eval_dev_simulated.toml
vf-run @ configs/eval_confirm_simulated.toml
vf-run @ configs/eval_portfolio_24dev.toml

# Live two-model reverse distillation (smaller Agonist squeezing stronger Target)
vf-run @ configs/eval_live_reverse_distill.toml

# High-volume procedural RL training for Agonist policy
vf-run @ configs/rl_procedural_train.toml

# Publish package to Prime Intellect Environments Hub
prime env push
```

### 3. Local NPU-First Dyadic Reverse Distillation (`0 MiB` Discrete GPU VRAM)

Serve local models on AMD Ryzen AI XDNA2 NPU via **Dexy's NPU Runners** (`npu_deli.openai_server`) and run directly with the zero-dependency OpenAI client:

```bash
# Against calibrated SimulatedTarget (tests live Agonist model squeezing strong target)
PYTHONPATH=AgonistBench python -m agonist_bench.cli run-live \
  --agonist-url http://127.0.0.1:8001/v1 \
  --agonist-model nanbeige-4.2-3b \
  --target-mode simulated --target-tier strong \
  --split dev --num-tasks 4

# Live two-model NPU dyadic run (smaller Agonist squeezing bigger local NPU Target)
PYTHONPATH=AgonistBench python -m agonist_bench.cli run-live \
  --agonist-url http://127.0.0.1:8001/v1 \
  --agonist-model nanbeige-4.2-3b \
  --target-mode live \
  --target-url http://127.0.0.1:8002/v1 \
  --target-model dory-1.0-4b \
  --split dev --num-tasks 4
```
