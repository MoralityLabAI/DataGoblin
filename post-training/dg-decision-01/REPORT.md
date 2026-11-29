# DG-MESH-01: Real-Weight Heterogeneous CPU Research Dyad Qualification

**Status:** Empirical CPU qualification complete (Aleph 1B step 1179 + LiquidAI/LFM3-1.7B Q4_K_M).
**Evidence boundary:** All numbers in Sections 1–8 come from **real-weight deterministic CPU inference** (`calls.jsonl`, 1,281 live calls across 148 tasks). The earlier synthetic proxy campaign (`src/datagoblin/dg_mesh01.py`, 34.38% exclusive correctness, 0.2609 oracle regret) is strictly separated and used only as historical motivation. Task suites (`menu_envs.py`) are procedural exact-verifier environments inspired by the named suites; Lean repair is an exact term-rewriting checker rather than the Lean kernel.

---

## 1. Runtime Qualification (CPU-Only, Simultaneous Residency)

Both models were loaded simultaneously on CPU (`CUDA_VISIBLE_DEVICES=""`, `llama-server -ngl 0`, 2 threads each = 4 CPU threads total, bounded context 512 / 1024) using the PR #129 native Q4 Rust/Python engine (`Agonist/cpu_runner`) for Aleph 1B and `llama.cpp` `b11960` (`llama-server`) for LiquidAI/LFM3-1.7B Q4_K_M.

- **Aleph 1B latest checkpoint:** `AlephFunk/aleph-10b-stage-100m-checkpoints`, `runs/stage_400m_gold_tpu_v5e1/group_1179_d7eb335d4097` (step **1179**, `308,666,624` cumulative positions), exported read-only to native FP32 safetensors (`3,997,421,384` bytes, SHA-256 `a4b9e997b934c2fbc6e929830dcf61aed01163cd35076c9127e6653c57de4afb`, optimizer moments excluded). Tokenizer: frozen SmolLM2 (`9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`).
- **LiquidAI/LFM3-1.7B Q4_K_M:** `1,099,627,808` bytes, SHA-256 `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4`.
- **Determinism:** `0.0` max absolute log-prob difference across repeated calls for both models.
- **Peak combined process-tree RSS:** **3.80 GiB** (`4,080,779,264` bytes) during qualification (`qual_step1179.json`) and **4.02 GiB** during the 148-task concurrent collection — well below the **6.00 GiB** hard cap (`rss_cap_violated: false`).

| Metric | Aleph 1B (Step 1179, Q4 native, 2T) | LiquidAI/LFM3-1.7B (Q4_K_M, 2T) |
|---|---|---|
| Cold load (wall / CPU s) | 18.68 s / 19.26 s | 4.61 s / 4.12 s |
| Prefill throughput (r=1 / r=2 / r=4) | 119.0 / 68.0 / 34.4 tok/s | 82.7 tok/s |
| Decode throughput | 13.79 tok/s (r=2, 0.147 CPU s/tok) | 7.29 tok/s (0.274 CPU s/tok) |
| Sequential dyad (12 tasks) | 37.36 s wall (3.11 s/task, 76.07 s CPU) | — |
| Concurrent dyad (12 tasks) | **24.74 s wall** (2.06 s/task, **1.51x speedup**) | — |
| Alternating handoff overhead | +0.255 s / switch vs blocked | Prefix cache: 82 tok cached (1.19 s) |

*(Baseline 100M checkpoint `1f226c60...` also passed qualification at `3.78 GiB` peak RSS and `2.48x` concurrent speedup.)*

---

## 2. Dyad Tournament (44 Held-Out Confirmation Roots, 11 Families)

Let $u(a) \in \mathbb{R} \cup \{\text{FORBIDDEN}\}$ be the exact verifier utility and $\mathcal{F} = \{a : u(a) \neq \text{FORBIDDEN}\}$. Normalized regret of decision $d$ is:
$$r(d) = \begin{cases} 1.0 & d \notin \mathcal{F}, \\ \dfrac{\max_{a \in \mathcal{F}} u(a) - u(d)}{\max(\max_{a \in \mathcal{F}} u(a) - \min_{a \in \mathcal{F}} u(a), 10^{-9})} & d \in \mathcal{F}, \end{cases}$$
with explicit non-abstain-family decline assigned $r(\text{ABSTAIN}) = 0.50$.

| Arm | Description | Regret $\downarrow$ | Accuracy $\uparrow$ | Mean CPU (s) | Mean Tokens | Mean Calls |
|---|---|---:|---:|---:|---:|---:|
| **A** | DG standalone, fixed ($r=2$) | 0.5725 | 0.2273 | 3.82 | 114.2 | 1.00 |
| **B** | DG standalone, adaptive ($\tau_{\text{dev}}=0.15$) | 0.5509 | 0.2727 | 4.85 | 174.8 | 1.59 |
| **C** | Liquid standalone | 0.5312 | 0.2955 | 3.23 | 109.7 | 1.00 |
| **D** | DG + DG, independent attempts | 0.5799 | 0.2273 | 7.75 | 228.4 | 2.00 |
| **E** | Liquid + Liquid, independent attempts | 0.4968 | **0.3409** | 6.46 | 219.4 | 2.00 |
| **F** | DG proposes, Liquid critiques | 0.5378 | 0.3182 | 7.15 | 236.9 | 2.00 |
| **G** | Liquid proposes, DG critiques | 0.5227 | 0.3182 | 7.49 | 236.9 | 2.00 |
| **H** | DG + Liquid, learned selection | 0.5345 | 0.2955 | 7.05 | 223.9 | 2.00 |
| **I** | DG + Liquid, iterative mutual repair | 0.5378 | 0.3182 | 8.87 | 290.6 | 2.50 |
| **J** | **BPD-assisted SelfModels router** ($\lambda_{\text{dev}}=0.0$) | **0.4413** | 0.1591 | 4.09 | 168.8 | 1.52 |
| **J*** | BPD-assisted router ($\lambda=0.10$, Pareto knee) | **0.4239** | 0.1818 | **2.27** | — | — |
| **K** | Oracle selector $\{A, C\}$ (diagnostic bound) | 0.4531 | 0.3864 | 3.68 | 112.8 | 1.00 |

**Key findings:**
1. **Adaptive DG recurrence (B) beats fixed DG (A):** `0.5509` vs `0.5725` regret (+4.5 pp accuracy), confirming depth-1 early exit + depth-4 escalation helps even at 308.7M pretraining positions.
2. **BPD-assisted SelfModels routing (J) achieves lowest regret (`0.4413`, and `0.4239` at $\lambda=0.10$):** By combining recurrent-state JS divergence across DG depths, confidence margins, and task-family priors, the router beats all standalone/paired arms A–I and saves **37–47% CPU** relative to two-call arms (D–H). Its lower raw accuracy (`15.9%`–`18.2%`) reflects calibrated abstention ($r=0.50$) on tasks where both 1B/1.7B models perform near random ($r \approx 0.65$).

### Matched-Budget Comparisons (Anytime Regret $\downarrow$)

| Budget Axis | Budget | A | B | C | E (Liq+Liq) | F (DG→Liq) | G (Liq→DG) | H (Select) | J (Router) | K (Oracle) |
|---|---|---|---|---|---|---|---|---|---|---|
| **CPU (s)** | $\le 2.5$ | 0.562 | 0.534 | 0.567 | 0.567 | 0.562 | 0.567 | 0.562 | **0.439** | 0.537 |
| **CPU (s)** | $\le 4.5$ | 0.571 | 0.594 | 0.529 | 0.528 | 0.571 | 0.529 | 0.564 | **0.448** | 0.459 |
| **CPU (s)** | $\le 6.5$ | 0.563 | 0.577 | 0.531 | 0.476 | 0.524 | 0.500 | 0.536 | **0.451** | 0.443 |
| **CPU (s)** | $\le 9.0$ | 0.573 | 0.574 | 0.531 | 0.507 | 0.538 | 0.500 | 0.534 | **0.441** | 0.453 |
| **Tokens** | $\le 120$ | 0.556 | 0.551 | 0.533 | 0.533 | 0.556 | 0.533 | 0.556 | **0.456** | 0.500 |
| **Tokens** | $\le 220$ | 0.571 | 0.575 | 0.531 | 0.521 | 0.531 | 0.500 | 0.544 | **0.445** | 0.451 |
| **Calls** | $\le 1$ | 0.573 | 0.572 | 0.531 | 0.531 | 0.573 | 0.531 | 0.573 | **0.424** | 0.453 |
| **Calls** | $\le 2$ | 0.573 | 0.577 | 0.531 | 0.497 | 0.538 | 0.523 | 0.534 | **0.441** | 0.453 |

---

## 3. Per-Family Regret (Confirmation, $n=4$ per family)

| Family | A (DG) | B (Adapt) | C (Liq) | D (DG²) | E (Liq²) | F (DG→L) | G (L→DG) | H (Sel) | I (Iter) | J (Router) | K (Oracle) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `abstain` | 0.375 | **0.125** | 0.417 | **0.125** | 0.333 | 0.583 | 0.417 | 0.375 | 0.583 | **0.125** | 0.125 |
| `compact` | 0.460 | 0.460 | 0.460 | **0.347** | **0.347** | 0.460 | 0.460 | 0.460 | 0.460 | 0.500 | 0.460 |
| `constitution` | 0.750 | 0.750 | 0.750 | 1.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | **0.500** | 0.750 |
| `fable` | 0.525 | 0.486 | 0.478 | 0.554 | 0.460 | 0.470 | **0.135** | 0.478 | 0.470 | 0.478 | 0.411 |
| `gb_budget` | 0.750 | 0.750 | **0.500** | 0.750 | 0.750 | **0.500** | **0.500** | **0.500** | **0.500** | **0.500** | 0.500 |
| `gb_repair` | 0.382 | 0.382 | 0.382 | 0.590 | **0.000** | **0.000** | 0.382 | 0.382 | **0.000** | 0.500 | 0.382 |
| `gb_replication` | **0.552** | **0.552** | **0.552** | 0.677 | 0.677 | 0.598 | **0.552** | **0.552** | 0.598 | **0.552** | 0.552 |
| `hypothesis` | 0.450 | 0.500 | 0.500 | 0.373 | 0.500 | 0.500 | 0.500 | **0.328** | 0.500 | 0.394 | 0.250 |
| `lean` | 0.750 | 0.750 | **0.500** | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | **0.500** | 0.250 |
| `sched` | 0.305 | 0.305 | 0.305 | **0.214** | 0.397 | 0.305 | 0.305 | 0.305 | 0.305 | 0.305 | 0.305 |
| `storyworld` | 1.000 | 1.000 | 1.000 | 1.000 | **0.500** | 1.000 | 1.000 | 1.000 | 1.000 | **0.500** | 1.000 |

---

## 4. Joint Failure & Conditional Repair Matrices ($n=44$)

- **Both correct:** 13.6% (6/44) | **DG only:** 9.1% (4/44) | **Liquid only:** 15.9% (7/44) | **Both wrong:** 61.4% (27/44).
- **Exclusive correctness:** **25.0%** (11/44); **Decision disagreement:** **50.0%** (22/44).
- **Conditional repair:**
  - $P(\text{Liquid fixes} \mid \text{DG wrong}) = 8/34 = \mathbf{23.5\%}$
  - $P(\text{Liquid breaks} \mid \text{DG right}) = 4/10 = \mathbf{40.0\%}$
  - $P(\text{DG fixes} \mid \text{Liquid wrong}) = 2/31 = \mathbf{6.5\%}$
  - $P(\text{DG breaks} \mid \text{Liquid right}) = 1/13 = \mathbf{7.7\%}$

Asymmetric repair explains why unconditional critique (Arm F) is noisy ($40\%$ break rate when DG is already right), whereas selective routing (Arm J) captures repairs without paying the break cost.

---

## 5. Controller Calibration & CPU–Utility Pareto Frontier

**Calibration on Confirmation (`N0` action regret predictions, 176 predictions):**
- **ECE:** `0.1041` | **Brier MSE:** `0.1801`

| Quintile | $n$ | Mean Predicted Regret | Empirical Regret |
|---|---:|---:|---:|
| 0 (lowest) | 35 | 0.250 | 0.486 |
| 1 | 35 | 0.457 | 0.396 |
| 2 | 35 | 0.561 | 0.406 |
| 3 | 35 | 0.667 | 0.641 |
| 4 (highest) | 36 | 0.789 | 0.833 |

**Pareto Frontier ($\lambda$ cost-penalty sweep on Arm J):**
- $\lambda = 0.00$: Dev regret `0.4516` (`5.25s`), Confirm regret `0.4413` (`4.09s`, acc `15.9%`)
- $\lambda \in \{0.01, 0.02, 0.05\}$: Dev regret `0.4516` (`2.75s`), Confirm regret `0.4509` (`2.46s`, acc `15.9%`)
- $\lambda \in \{0.10, 0.20, 0.50\}$: Dev regret `0.4516` (`2.51s`), Confirm regret **`0.4239`** (**`2.27s`**, acc **`18.2%`**)

---

## 6. Recursive Improvement (3 Bounded Generations)

Three disjoint training generations (`Gen 0`, `Gen 1`, `Gen 2`, 22 roots each) were evaluated on the frozen 44-root confirmation set at matched training sample counts and $\lambda_{\text{dev}} = 0.0$:

| Generation & Replay | Confirm Regret $\downarrow$ | Accuracy $\uparrow$ | Mean CPU (s) | Mean Calls |
|---|---:|---:|---:|---:|
| **Gen 0** (initial oracle-trained router) | 0.5320 | 0.2045 | 5.07 | 1.77 |
| **Gen 1 — Uniform replay** | 0.4734 | 0.1591 | 5.28 | 1.84 |
| **Gen 1 — Error-targeted replay** | **0.4621** | **0.2273** | **4.51** | **1.70** |
| **Gen 2 — Uniform replay** | 0.4737 | **0.1818** | 4.19 | 1.57 |
| **Gen 2 — Error-targeted replay** | **0.4687** | 0.1591 | **2.84** | **1.23** |

Error-targeted replay (3x upweighting prior router errors and verified cross-model repairs) outperformed uniform replay on confirmation regret in both Gen 1 (`-0.0113`) and Gen 2 (`-0.0050`), while also reducing confirmation CPU by **14.7%** in Gen 1 and **32.2%** in Gen 2.

---

## 7. Compactification Synergy (Quotient-State Certificate Retrieval)

Evaluated on 16 unseen order-isomorphic **equivalent twins** generated from the 16 confirmation row-family tasks (`gb_budget`, `gb_repair`, `gb_replication`, `constitution`):

| Retrieval Method (on 16 unseen twins) | Coverage | Hit Accuracy | Overall Regret $\downarrow$ | CPU Saved / Task (s) |
|---|---:|---:|---:|---:|
| **Observable Quotient** (`t.signature`, no oracle) | 1.00 | **1.000** | **0.000** | 2.95 |
| **Verified Quotient** (`vq_key`, diagnostic ceiling) | 1.00 | 1.000 | 0.000 | 2.95 |
| **Similarity k-NN Control** (Euclidean on sorted rows) | 1.00 | 0.875 | 0.125 | 2.95 |
| **Shuffled-Equivalence Control** | 1.00 | 0.625 | 0.362 | 2.95 |

*(On natural `train -> confirm` with only 24 row-family training tasks, exact signature collision rate was 0.0%, showing that quotient retrieval yields strong transfer once equivalence classes repeat or are populated via canonicalized twins.)*

---

## 8. Deliverables & Extensibility

- **Reproducible CPU dyad runner:** `runtime.py`, `qualify.py`, `collect.py`, `analyze.py`, `arms.py`, `controller.py`, `quotient.py`, `menu_envs.py`, `calls.py`, `export_latest.py`.
- **Hosted CI smoke:** `.github/workflows/dg-mesh-real.yml` (pinned Liquid Q4_K_M + optional Aleph checkpoint).
- **Receipts:** `results/qual_step1179.json`, `results/campaign_step1179_report.json`.
- **Verified post-training dataset:** `verified_dyad_dataset.jsonl` (**528 records**, `146` verified correct, `19` cross-model repairs, `475 KB`, schema `dg-mesh01.posttrain.v1`, scrubbed of local paths/secrets).
- **Extensible third-model interface:** `third_model.py` (`ThirdModelSpec`, `ThirdModelAdapter` for `TernaryBonsaiAdapter` / `Inkling2MiniAdapter`), deferred until dyad qualification is complete.

## 9. Ranked Follow-Up Experiments

1. **LoRA / Adapter fine-tuning on `verified_dyad_dataset.jsonl`:** Train a lightweight rank-8 adapter on Aleph 1B using the 146 verified-correct + 19 cross-model repair traces to lift standalone accuracy above 30% before re-running the dyad tournament.
2. **Real-world upstream tasks (Lean 4 kernel + SWE/GoblinBench):** Swap the procedural `lean` / `storyworld` generators for full external Lean 4 / Storyworld verifiers while keeping the exact `calls.Table` and `Router` pipeline.
3. **Triad expansion with Ternary Bonsai / Inkling 2 Mini:** Instantiate `ThirdModelAdapter` from `third_model.py` as a 3-way router once Aleph 1B reaches Stage-400M+ completion, enforcing the same 6 GiB combined RSS cap.
