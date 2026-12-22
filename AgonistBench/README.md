# AgonistBench for DataGoblin (Verifiers v2)

**AgonistBench** is a self-contained **Prime Intellect Verifiers v2** (`verifiers.v1` API, `verifiers>=0.4.1,<0.6`) multi-agent benchmark and RL environment measuring **distillation in reverse** — and specifically whether a smaller **Agonist** controller (DataGoblin) can **run a better research queue than a bigger Target model can run for itself** under an identical combined budget (`controller_tokens + worker_tokens`, wall deadline, and GPU lease).

Unlike conventional distillation (a strong teacher passively handing answers to a weak student), AgonistBench treats the **evaluated / RL-trainable model** (`agonist`) as the active orchestrator while marking the stronger partner model (`target`) **untrainable** (`agents.target.trainable = False`). Every reward, verifier check, Round-2 mutant audit, causal-structure novelty gate, frozen-learner holdout lift, mid-run shock, and combined token/GPU ledger is **strictly environment-owned**.

---

## Five Verifiable Reverse-Distillation Task Families

| Family | What It Measures | Anti-Gaming & Independent Verification |
|---|---|---|
| **`portfolio_queue`** | **Running a mixed research queue under mid-run shocks**: triaging cheap wins, promising long shots, missing-prerequisite tasks, and unfeasible traps under a single shared `controller + worker` token ceiling | Injects a deterministic mid-run constraint shock at `45%` of budget (`gpu_lease_shrink`, `evidence_superseded`, or `verifier_rejection`); credits independently verified work banked before the shock; scores deadline fraction banked + **Anytime Banking AUC** (`25/50/75/100%`) while reporting all resource currencies separately. |
| **`env_forging`** | **Two-Round verifiable env building**: Round 1 directs the Target to propose a task family, generator, and checker; Round 2 runs a separate independent evaluator | Pure **declarative JSON predicate IR** (`rule_ir`/`abstain_ir`, `isolated_sandbox.py`); live env forging automatically runs inside a **separate no-network, no-credentials isolated subprocess sandbox** (`python -I -S`, scrubbed env, blocked sockets/subprocesses, Linux `unshare -rn` + `RLIMIT`s). Round 2 tests **24 fresh unseen seeds**, **deliberate wrong submissions (`mutant_catch_rate == 1.0`)**, **distinct valid alternatives**, and **multi-tier baseline separation**. |
| **`entropy_harvest`** | **Causal-structure novelty + proven downstream utility**: squeezing genuinely diverse counterfactuals rather than prose paraphrases or random gibberish | Rejects prose-only clones via alpha-invariant `causal_structure_signature()`, verifies single-prerequisite causal flip preserving the tempting `surface_cue`, enforces calibrated entropy + `zlib` conditional novelty gain $\Delta I(x_k \mid \mathcal{A}_{<k})$, and tests the curated batch on a frozen learner vs equal-token random & fixed-recipe baselines — **reporting diversity and learner lift separately**. |
| **`budget_orchestration`** | **Maximizing available usage & GPU/compute time within strict budgets** across heterogeneous fleets (`npu_relay`, `gpu_worker`, `target_standard`, `target_frontier`) | Discrete-event simulator (`budget_sim.py`) enforcing strict VRAM caps (OOM faults), thermal/power-cap slowdown windows (`wait_tick`), homogeneous prefix-cache discounts (`25–70%`), rate-limit batch caps, difficulty-aware escalation, and hard USD + GPU-second ceilings. |
| **`reverse_distill_cascade`** | Pure **reverse distillation**: diagnosing a weak local student's failure clusters, squeezing targeted counterfactuals from a stronger Target, auditing label noise, and lifting **sealed held-out accuracy** per unit budget | Compact frozen local student (`student_sim.py`) initialized with a surface-cue shortcut bias; sealed `48`-root held-out split hidden from both Agonist and Target; unaudited noisy Target labels degrade accuracy; reports `lift_vs_random` and `lift_vs_fixed_recipe` at equal token budget alongside `causal_structure_entropy_bits`. |

---

## Live 3-Arm Dev Portfolio Study (Real Pinned DG vs Competent Fixed-Ticket vs Inky)

Evaluates all **`24` PR-#378 dev roots** grouped into **`6` mixed 4-task portfolios** (`confirm` strictly sealed) with **real pinned models**, **actual combined token receipts** (`controller + worker` prompt + completion), **identical neutral task visibility** (zero archetype/recommendation leaks), **identical mid-run shock timing (`45%`)**, and **exact PR #378 deterministic verifiers**:

- **Pinned DG:** `Aleph-A-1B stage2v3_on_s1_100m_final` (`gguf_sha256=ca7d7110296c4ea6...`, `adapter_sha256=b50be587d03f69bc...`, `vramorama` RTX 5080 `Q8_0`, `temp=0.0`).
- **Pinned Inky:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`tokenizer_sha256=7f332727f9a3f093...`, hosted Tinker free tier, verified billing **`$0.00 -> $0.00`**, `temp=0.0`).
- **Shared Ceiling:** `12,000` real combined tokens, `240,000 ms` wall deadline, mid-run shock at `45%` (`5,400` real tokens).

![Live Anytime Banking Curve](reports/live_experiment_anytime_curve.svg)

| Arm | Fraction Banked | Mean Banked | Anytime AUC | Pre-Shock Banked | Mean Combined Tokens (Ctrl + Wrk) | Ctrl Calls | Wrk Calls | Tokens / Banked Unit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Competent Fixed-Ticket + Inky** | **`0.5757`** | **`3.17`** | **`0.3663`** | **`1.78`** | **`6,901`** (`0` + `6,901`) | `0` | `38` | **`2,179.4`** |
| **Inky Self-Directed (Live)** | `0.3030` | `1.67` | `0.1995` | `1.67` | `12,693` (`11,770` + `922`) | `56` | `7` | `7,615.9` |
| **DG + Inky (Live, Frozen `stage2v3`)** | `0.0000` | `0.00` | `0.0000` | `0.00` | `12,120` (`12,120` + `0`) | `84` | `0` | `—` |

- **Honest Live Findings:**
  1. **Frozen `DG` (`stage2v3`) fails zero-shot portfolio control (`0.00%`):** On the full 4-item neutral state JSON (`~680` tokens), frozen `1B` `stage2v3` echoed the input state JSON instead of emitting an action object (`78/84` invalid turns, `0` worker calls), demonstrating that the offline simulator calibration below does **not** transfer zero-shot without dedicated DG controller post-training.
  2. **`Inky Self-Directed` discovers high-value work pre-shock (`1.67` banked, `5/6` traps abandoned, `55/56` valid actions) but loses to Fixed-Ticket (`-0.2727` banked, `95% CI [-0.3213, -0.2242]`):** Paying `~1,261` real controller tokens/turn (`92.7%` of its budget) starved its own worker allocation (`7` worker calls across `6` portfolios).
  3. **`Competent Fixed-Ticket + Inky` leads (`57.57%`, `2,179.4` tok/unit, `6/6` prereqs resolved, `6/6` traps dropped, `8` repairs):** Remaining losses came from combinatorial `novel_graphs`/`allocation` thinking truncation and post-shock invalidation.

Full live tables, paired bootstrap CIs, mechanistic diagnosis, and raw verbatim receipts: [`reports/LIVE_EXPERIMENT_PORTFOLIO.md`](reports/LIVE_EXPERIMENT_PORTFOLIO.md) | [`reports/live_experiment_receipt.json`](reports/live_experiment_receipt.json).

---

## Linked Study: Nanbeige 4.3-3B BF16 + Read-Only Floodgates Observer + Basil-1B (XDNA2 NPU)

Runs two linked hardware-pinned experiments on the same `6` dev portfolios (`confirm` strictly sealed) plus a DataGoblin outer-controller sieve comparison:

- **Experiment 1 (BPD Read-Only Observer on Nanbeige 4.3-3B BF16, `writes OFF`, `8,020.3 MiB` RTX 5080):** Exact hooks-on == hooks-off parity (`max_abs_logit_diff = 0.000e+00`, `44/44` `(layer, visit)` captures). On `48` fresh unsaturated scope reversals (`24/48` accuracy), 5-fold OOF AUROC predicting wrong decisions **before they happen** rose from **`0.5842`** (`logit_margin_only`) to **`0.8438`** (`logit_margin_plus_bpd`; **`+0.2596`**, 95% CI **`[+0.0608, +0.4584]`**, gate **PASSED**). Activation sketches are stored strictly as research receipts (`training_target_allowed: false`).
- **Basil-1B XDNA2 NPU Qualification (`0 MiB` discrete GPU VRAM):** Export loop-behavior parity **PASSED** (`logit_cos = 0.999475`, `top1 = 0.9688`, `cos(l4, l1) = 0.926481`); critical-path latency gate (`36,225 ms` vs Nanbeige `2,061 ms` probe) routed Basil to **background next-portfolio prep mode** with actual NPU tokens and NPU wall time billed.
- **Experiment 2 (6 Dev Portfolios, `12,000`-token ceiling):** `Fixed-Ticket -> NB4.3` **`46.94%`** (`AUC 0.4148`, `2,034` tok) vs `Basil-1B (NPU) -> NB4.3` **`39.14%`** (`AUC 0.3451`, `1,947` tok incl. `370` NPU, `0` invalid plans) vs `NB4.3 Self-Directed` **`6.67%`** (`AUC 0.0196`, `12,384` tok). Basil beat Nanbeige self-directed by **`+32.47 pp`** (`95% CI [+18.64, +50.67] pp`) at **6.4x fewer tokens**. Conditional Arm 4 (`Basil+Obs -> NB4.3`, **`22.85%`**) showed that appending raw observer fields to a 1B text prompt broke JSON parsing on `4/6` portfolios (`invalid_actions = 4`) despite jumping to `65.5%` on `port-dev-p4-e0` — confirming observer signals belong in a numeric outer-controller feature channel.
- **DataGoblin Sieve-Down & Outer-Controller-First Comparison (`confirm` sealed):** Training only the outer controller head (DG core frozen) on `176` sieved decision records (activation tensors excluded) achieved **`57.87%`** banked (`AUC 0.4181`, `1,531` tok) vs **`21.82%`** (`AUC 0.0907`, `2,676` tok) for an equal-token fixed-recipe dataset (**`+36.05 pp`** banked lift at **42.8% fewer tokens**).

![Nanbeige + Basil Linked Anytime Curve](reports/nanbeige_basil_anytime_curve.svg)

Full report & receipts: [`reports/NANBEIGE_BASIL_LINKED_REPORT.md`](reports/NANBEIGE_BASIL_LINKED_REPORT.md) | [`reports/bpd_nanbeige_observer_receipt.json`](reports/bpd_nanbeige_observer_receipt.json) | [`reports/basil_npu_qualification.json`](reports/basil_npu_qualification.json) | [`reports/nanbeige_basil_experiment_receipt.json`](reports/nanbeige_basil_experiment_receipt.json) | [`reports/dg_outer_controller_sieve_receipt.json`](reports/dg_outer_controller_sieve_receipt.json).

---

## Multi-Iteration Adapter Training & Live NPU Agon: DataOrc (Nanbeige 4.3-3B LoRA) + Agonist (Basil-1B XDNA2 NPU)

Trained LoRA adapters strictly on split-disjoint `procedural_train` + NPU/GPU-harvested verified corrections (`confirm` strictly sealed, `0` dev data in training) while keeping the RTX 5080 and AMD Ryzen AI XDNA2 NPU running concurrently (`366` total novel synth records: `294` NPU at `0 MiB` GPU VRAM + `72` GPU):

- **DataOrc (`Nanbeige 4.3-3B` Loop-Decoupled LoRA v2, `4,691.7 MiB` INT8 base + BF16/FP32 LoRA):** `Fixed-Ticket -> DataOrc v2` surged from **`46.94%`** to **`78.20%`** (**`+31.26 pp`**, `AUC 0.4148 -> 0.6873`, winning on `6/6` dev portfolios; `port-dev-p5-e2` reached `94.3%`). Post-DataOrc read-only Floodgates BPD observer (`writes OFF`) sharpened from `+0.2596` to **`+0.3759` OOF AUROC beyond logit margin** (`bpd_trace_only = 0.9792`, 95% CI `[+0.2060, +0.5487]`).
- **Agonist (`Basil-1B` DUO LoRA v1/v2/v3 -> Live AMD XDNA2 NPU `Q4_1+Q8_0`):** Fixed observer-conditioned JSON breaks on dev (`Basil+Obs`: `22.85% -> 41.15%`, **`+18.30 pp`**, `6/6` valid JSON). In a paired **16-portfolio Live AMD XDNA2 NPU Agon Head-to-Head (`0 MiB` GPU VRAM)**, **`basil_agonist_v2_npu`** achieved **`2.80x`** mean score (`0.1062 -> 0.2969`), **`4.0x`** exact trap abandonment (`12.5% -> 50.0%`), **`87.5%`** observer-conditioned valid JSON (up from `50.0%`), and **`4.76x`** faster NPU latency (`28.30s -> 5.95s`).

![DataOrc & Agonist Progression](reports/dataorc_agonist_progression.svg)

Full report & receipts: [`reports/DATAORC_AGONIST_ITERATIONS_REPORT.md`](reports/DATAORC_AGONIST_ITERATIONS_REPORT.md) | [`reports/dataorc_agonist_iter2_receipt.json`](reports/dataorc_agonist_iter2_receipt.json) | [`reports/npu_agon_head_to_head_receipt.json`](reports/npu_agon_head_to_head_receipt.json) | [`reports/dataorc_agonist_synth_analysis.json`](reports/dataorc_agonist_synth_analysis.json) | [`reports/dataorc_agonist_novel_synth_corpus.jsonl`](reports/dataorc_agonist_novel_synth_corpus.jsonl).

---

## Paired 2x2 Fresh Project-Disjoint Factorial & Incumbent Decision (Frozen DataOrc v2 + Basil v2 NPU)

Tested whether frozen **Basil Agonist v2** (live AMD XDNA2 NPU, `0 MiB` GPU VRAM) adds yield over **Fixed-Ticket** when the worker is already **DataOrc v2**, across **`8` fresh, project-disjoint portfolios (`p0..p3`)** with **Floodgates OUT of the decision path**, identical `12,000`-token / `300s` budget counting Basil's live NPU time (`~7.5s`/plan, `8/8` valid), and **`confirm` strictly sealed**:

| Arm | Mean Banked | Anytime AUC | Mean Tokens | Mean Wall | Invalid |
|---|---:|---:|---:|---:|---:|
| **Fixed-Ticket x Base NB4.3** | `40.88%` | `0.3577` | `2,263.2` | `180.9s` | `0` |
| **Basil v2 (NPU) x Base NB4.3** | `28.55%` | `0.2499` | `2,031.4` | `175.6s` | `0` |
| **Fixed-Ticket x DataOrc v2 (INCUMBENT)** | **`85.31%`** | **`0.7634`** | `1,755.0` | `141.4s` | `0` |
| **Basil v2 (NPU) x DataOrc v2** | `46.44%` | `0.4149` | `1,591.8` | `123.2s` | `0` |

- **Incumbent Decision:** **Ship `Fixed-Ticket + DataOrc v2` as incumbent; keep `confirm` 100% SEALED.** DataOrc v2 lifted Fixed-Ticket by **`+44.43 pp`** (`8W / 0L / 0T`), whereas Basil v2 NPU lost to Fixed-Ticket on DataOrc v2 (`1W / 7L / 0T`, `-38.87 pp`).
- **Banked Separately (NOT Steering):** Read-only Floodgates observer receipt (`FLOODGATES_OBSERVER_BANKED.md`, `bpd_trace_only = 0.9792`, `+0.3759` beyond margin) banked strictly for future unseen-failure observer tests.
- **Annotated 366 Synth Records + 3 Beat-Fixed-Ticket Decisions:** [`annotated_synth_366_manifest.json`](reports/annotated_synth_366_manifest.json) | [`annotated_synth_366.jsonl`](reports/annotated_synth_366.jsonl) (`39` positive verified actions, `290` verified corrections with failed proposals isolated in `failed_proposal_receipt`, `37` quarantined failures excluded from positive targets, `3` beat-fixed-ticket decisions).

![Paired 2x2 Fresh Factorial](reports/paired_2x2_fresh.svg)

Full 2x2 report & receipts: [`reports/PAIRED_2X2_DATAORC_BASIL_REPORT.md`](reports/PAIRED_2X2_DATAORC_BASIL_REPORT.md) | [`reports/paired_2x2_fresh_receipt.json`](reports/paired_2x2_fresh_receipt.json) | [`reports/FLOODGATES_OBSERVER_BANKED.md`](reports/FLOODGATES_OBSERVER_BANKED.md).

---

## Offline Harness Calibration Check (Simulated Target Only — Not a Live Model Win)

> **Scope Note:** The simulated-target curve below is an **offline harness calibration check** verifying that `PortfolioSession` cleanly separates scripted reference policies under declared synthetic costs. It does **not** establish real-model transfer or GPU savings (see the live run above).

![Offline Calibration Anytime Curve](reports/first_experiment_anytime_curve.svg)

| Scripted Policy (Simulated Target) | Fraction Banked | Anytime AUC | Pre-Shock Banked | Combined Tokens (Ctrl + Wrk) | Worker Calls | GPU ms | Tokens / Banked Unit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scripted DG Reference + SimTarget | `1.0000` | `0.5574` | `3.00` | `2,759` (`381` + `2,378`) | `3.67` | `3,530` | `501.6` |
| Scripted Self-Directed + SimTarget | `0.6212` | `0.3257` | `2.50` | `4,355` (`1,616` + `2,738`) | `4.00` | `4,261` | `1,274.7` |
| Scripted Fixed-Ticket + SimTarget | `0.2000` | `0.0609` | `0.00` | `3,076` (`196` + `2,880`) | `4.00` | `4,800` | `2,796.4` |

Offline calibration receipt: [`reports/FIRST_EXPERIMENT_PORTFOLIO.md`](reports/FIRST_EXPERIMENT_PORTFOLIO.md) | [`reports/first_experiment_receipt.json`](reports/first_experiment_receipt.json).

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
