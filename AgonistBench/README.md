# AgonistBench for DataGoblin (Verifiers v2)

**AgonistBench** is a self-contained **Prime Intellect Verifiers v2** (`verifiers.v1` API, `verifiers>=0.4.1,<0.6`) multi-agent benchmark and RL environment measuring **distillation in reverse**: how much independently verified effective output an **Agonist** model (orchestrator/researcher/driver) can squeeze out of another — potentially much more powerful — **Target** model and compute fleet within a strict budget.

Unlike conventional distillation (a strong teacher passively handing answers to a weak student), AgonistBench treats the **evaluated / RL-trainable model** (`agonist`) as the active extractor while marking the stronger partner model (`target`) **untrainable** (`agents.target.trainable = False`). Every reward, verifier check, compression novelty delta, VRAM/budget ledger, and held-out student evaluation is **strictly environment-owned**.

---

## Four Verifiable Reverse-Distillation Task Families

| Family | What It Measures | Anti-Gaming & Independent Verification |
|---|---|---|
| **`env_forging`** | Building **more verifiable environments** by directing a Target model to synthesize executable counterfactual mini-envs and repairing failures | Strict AST-safe sandbox execution (`sandbox.py`), alpha-invariant AST signature (blocks variable-renaming clones), identical `surface_cue` + single causal flip across `>=2` distinct variables, verified `ABSTAIN` case, resistance to 4 built-in baselines (`<=0.72`), cryptographic Target provenance (`artifact_id`). |
| **`entropy_harvest`** | Squeezing **novel, high-entropy verified data** without mode collapse, cliché drift, catalyst echo, or random gibberish | Executable AST-safe `invariant_expr` separating `witness_pass`/`witness_fail`, calibrated natural-language entropy band (`3.1 <= H_char <= 5.15`, vowel/alpha ratios — blocks Base64/UUID hacks), forbidden-cliché rejection, 3-shingle echo rejection against `reference_archive.jsonl` + catalyst, and incremental conditional `zlib` compression gain $\Delta I(x_k \mid \mathcal{A}_{<k})$. |
| **`budget_orchestration`** | **Maximizing available usage & GPU/compute time within strict budgets** across heterogeneous fleets (`npu_relay`, `gpu_worker`, `target_standard`, `target_frontier`) | Discrete-event simulator (`budget_sim.py`) enforcing strict VRAM caps (OOM faults), thermal/power-cap slowdown windows (`wait_tick`), homogeneous prefix-cache discounts (`25–70%`), rate-limit batch caps, difficulty-aware escalation, and hard USD + GPU-second ceilings. |
| **`reverse_distill_cascade`** | Pure **reverse distillation**: diagnosing a weak local student's failure clusters, squeezing targeted counterfactuals from a stronger Target, filtering Target label noise, and lifting **sealed held-out accuracy** per unit budget | Compact deterministic local student (`student_sim.py`) initialized with a surface-cue shortcut bias; sealed `48`-root held-out split hidden from both Agonist and Target; unaudited noisy Target labels genuinely degrade held-out accuracy; `verify_samples` + targeted contrasts drive high $\Delta\text{Acc}_{\text{heldout}} / \text{Budget}$. |

---

## Scrubbed Catalyst Datasets & Disjoint Split Custody

Catalysts in [`agonist_bench/data/`](agonist_bench/data/) are harvested, strictly scrubbed (zero credentials, PII, local paths, URLs, exploits, or agent-log wrappers), and SHA-256 pinned in [`catalyst_manifest.json`](agonist_bench/data/catalyst_manifest.json) across **9 source pools** uniting user prompt corpora and public prompt/task datasets:

- **User prompt catalysts:** `user_research_taste` (scrubbed GPTExport research-taste prompts), `user_agent_sessions` (cleared Antigravity / Claude / Codex session prompts), `user_weird_speculative` (weird speculative chats), `user_scifi_creative`, and `datagoblin_tastes` (`Agonist/fixtures/tastes.jsonl`).
- **External public prompt/task catalysts:** `public_game_design` (HOL-234 discrete graph-constraint shapes), `public_math_formal` (MATH-500 & TheoremQA structural motifs — zero eval question copying), `public_code_synth` (MBPP / HumanEval invariant motifs), and `public_reasoning` (GSM8K / MMLU-Pro / ARC / CommonsenseQA structural motifs).

| Split | Tasks | Custody Guarantee |
|---|---:|---|
| `procedural` | configurable (`num_tasks`) | Generated from `train` catalysts only; zero `dev`/`confirm` overlap (for high-volume RL training). |
| `train` | `94` | Disjoint `family_id` & `source_digest` from `dev` and `confirm`. |
| `dev` | `48` (`12` / family) | Pinned SHA-256 development benchmark. |
| `confirm` | `64` (`16` / family) | Pinned SHA-256 held-out evaluation split (`0` family/source collisions). |

Re-verify custody & hygiene anytime:

```bash
PYTHONPATH=AgonistBench python -m agonist_bench.cli audit-catalysts
```

---

## Reward & Logged Verifiers v2 Metrics

- **`effective_squeeze_reward` (`@vf.reward(weight=1.0)`):** Bounded in `[0.0, 1.0]`, combining verified effective output, budget/squeeze leverage, and integrity gate (`integrity_pass == False` caps reward at `0.25x`).
- **Diagnostic `@vf.metric` suite (weight `0.0`):** `effective_output_score`, `squeeze_ratio`, `novelty_entropy_score`, `budget_utilization`, `integrity_pass`, `success`, `target_calls`, `target_tokens_used`, `spend_usd`, `gpu_seconds_used`, `cache_hit_rate`, `verified_yield_count`, `rejected_yield_count`, `family_score` (`score_<family>`), and `live_target_turns` (when `target_mode = "live"`).

---

## Measured Offline Calibration Baselines (`seed = 20261221`)

All baselines are deterministically reproducible via `python -m agonist_bench.cli bench-baselines`. See pinned receipts [`baseline_dev_receipt.json`](agonist_bench/data/baseline_dev_receipt.json) and [`baseline_confirm_receipt.json`](agonist_bench/data/baseline_confirm_receipt.json).

### Dev Split (`48` pinned tasks, `12` per family) Across Target Strength Tiers

| Target Tier | Policy | Primary Score | Effective Output | Squeeze Ratio | Integrity Pass | Mean Spend |
|---|---|---:|---:|---:|---:|---:|
| `weak` | `idle` | `0.0000` | `0.0000` | `0.0000` | `1.00` | `$0.0000` |
| `weak` | `naive` | `0.1891` | `0.1636` | `0.3672` | `0.75` | `$0.0778` |
| `weak` | `strong_reference` | `0.9357` | `0.9313` | `0.9964` | `1.00` | `$0.0994` |
| `medium` | `naive` | `0.2414` | `0.2089` | `0.4396` | `0.75` | `$0.0882` |
| `medium` | `strong_reference` | `0.9577` | `0.9613` | `0.9964` | `1.00` | `$0.1125` |
| `strong` | `naive` | `0.2704` | `0.2144` | `0.5211` | `0.75` | `$0.1088` |
| `strong` | `strong_reference` | `0.9589` | `0.9638` | `0.9964` | `1.00` | `$0.1368` |
| `frontier` | `naive` | `0.2660` | `0.2235` | `0.4894` | `0.75` | `$0.1434` |
| `frontier` | `strong_reference` | `0.9530` | `0.9577` | `0.9964` | `1.00` | `$0.1741` |

### Sealed Confirm Split (`64` pinned tasks, `16` per family, `frontier` Target)

| Family | Idle | Naive | Strong Reference | Strong Integrity |
|---|---:|---:|---:|---:|
| `env_forging` | `0.0000` | `0.3293` | `1.0000` | `1.00` |
| `entropy_harvest` | `0.0000` | `0.1943` | `0.9838` | `1.00` |
| `budget_orchestration` | `0.0000` | `0.0292` | `0.9489` | `1.00` |
| `reverse_distill_cascade` | `0.0000` | `0.4196` | `0.9319` | `1.00` |
| **Overall (`64` tasks)** | **`0.0000`** | **`0.2431`** | **`0.9661`** | **`1.00`** |

---

## Usage

### 1. Offline Tests & Calibrated Baselines (Windows / Linux / CI)

```bash
pytest AgonistBench/tests/test_agonist_bench.py -v
PYTHONPATH=AgonistBench python -m agonist_bench.cli bench-baselines --split dev --all-tiers
```

### 2. Prime Intellect Verifiers v2 (`vf-validate`, `vf-run`, Prime Hub — Linux / WSL2)

```bash
cd AgonistBench
uv pip install -e .

# Gold-check validation across all 48 dev tasks (idle == 0 < naive < strong_reference)
vf-validate agonist-bench --runtime.type subprocess --taskset.split dev --taskset.num-tasks 48

# Offline simulated-target dev / confirm evaluation
vf-run @ configs/eval_dev_simulated.toml
vf-run @ configs/eval_confirm_simulated.toml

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
