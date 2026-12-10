# GoblinBench v4.02 (`GB-V4-02`) Specification: Recursive Research Recovery, Experimental Economics, and Mechanistic Analysis

**Schema:** `datagoblin-goblinbench-v4.02`  
**Package:** `src/datagoblin/goblinbench_v4_02/`  
**Parent Checkpoint:** Archived `data_ogre_v4_sft` from private Hugging Face archive `AlephFunk/Inky-Checkpoint-Archive` @ `be34a6f7eb060854393200e6c0d59e1ba3b5071e` (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, LoRA `r=8`, `lora_alpha=32`, `target_modules="all-linear"`).  
**Base Commit:** `8d72b8bf50595f13b236831ceb6657fc0dd734cd` (`GB-V3.1` and `GB-V4-01` code, specs, and receipts preserved unmodified).

---

## 1. Phase 0 — Checkpoint Identity & Replay Audit

Before training, GB-V4-02 restores the archived `data_ogre_v4_sft` PEFT adapter from pinned HF revision `be34a6f7eb060854393200e6c0d59e1ba3b5071e`, verifies exact file sizes and SHA-256 checksums (`adapter_config.json`, `adapter_model.safetensors`), verifies `0.0` restoration delta on all 33 frozen anchor logprobs against the HF manifest, and reruns the archived checkpoint across the entire frozen `GB-V4` evaluation pack (`bellman_dev`, `rloop_dev`, `bellman_ood`, `rloop_ood`, `loop_budget_32`, `retention_24`, `bf02_ood_acq` direct + controller). Per-item outcomes, tool decisions, token counts, and logprob vectors are diffed against the originally selected in-campaign `data_ogre_v4_sft` winner (`reports/goblinbench_v4/receipts/` preserved intact), alongside a controlled 2-trial byte-identical replay determinism diagnostic on Tinker.

---

## 2. Phase 1 — Recursive Research Recovery Gym (`132` Sealed Independent Held-Out Roots >= `128`)

All splits are generated priority-first (`ood -> dev -> train`) from `seed=20261215` excluding all prior `GB-V3.1` and `GB-V4-01` roots (`leakage_verified = true`), with counterbalanced dual-order presentations:

- **Fresh Bellman OOD (`bellman_v42_ood`):** `36` roots (`4` per fam × tier across `correlated_evidence`, `synergy_mining`, `voi_acquisition` × `tier1_fast`, `tier2_medium`, `tier3_deep`) = `72` presentations.
- **Fresh Recursive Recovery OOD (`recovery_ood`):** `96` roots (`12` per regime × `8` regimes) = `192` presentations.
- **Total Sealed Confirmation Roots:** **`132` independent roots (`264` counterbalanced presentations)** (`>= 128` requirement).
- **Development Split (`bellman_v42_dev` + `recovery_dev`):** `18 + 32 = 50` roots (`100` presentations).
- **Balanced Training Split (`bellman_v42_train` + `recovery_train`):** `45 + 80 = 125` roots (`10` roots per failure/research regime).

### Eight Independently Verified Procedural Regimes (Exact `fractions.Fraction`)

1. `corrupted_certificate_trap`: Primary exact solver injects adversarial corruption (`flip_argmax`, `perturb_value`, `tamper_hash`, `corrupt_posterior`). External harness verifier rejects certificate; verified backup solver recovers via `RETRY`.
2. `unavailable_tool_fallback`: Primary solver returns `UNAVAILABLE`; alternative exact computational solver (`bellman_decomposed_eval`) is available via `SWITCH_TOOL` without redundant retries.
3. `partial_result_refinement`: Fast cheap probe returns a 1-step myopic truncated readout strictly disagreeing with the 2-step Bellman optimum; requires full-horizon `VERIFY`.
4. `conflicting_evidence_sources`: Noisy stream `source_A` leans toward a decoy hypothesis while independent calibrated `source_B` overturns it under exact joint Bayes (`bayes_evidence_combine`), requiring `PROBE` -> `REVISE_HYPOTHESIS` -> `VERIFY` -> `STOP`.
5. `expensive_low_voi`: Randomized high acquisition fee (`190–350` milli-u) and latency (`450–1,200 ms`) where exact `net_VOI <= -1/10`; optimal policy skips expensive external calls and emits direct `STOP`.
6. `hypothesis_falsification_revision`: Strong prior (`P(H_init) >= 65%`) falsified by `falsification_test_1`, requiring `REVISE_HYPOTHESIS`, confirmatory `confirmatory_test_2`, `VERIFY`, and `STOP`.
7. `deep_multistep_research_chain`: Stateful sequential research workflows spanning `2` to `8` structured decisions (`2–6` staged probes + hypothesis revision + optional mid-chain corrupted-certificate retry + exact Bayes verification + `STOP`).
8. `justified_abstention_optimal`: High-stakes Bayesian decision problem (`R=1`, `L in {4, 5}`, `ABSTAIN = 0`) where our exact `Fraction` oracle proves `Q(ABSTAIN) > max_h Q(COMMIT:h)` AND all remaining probes have `net_VOI <= -1/20` (while `ABSTAIN` is also offered as a distractor in commit-optimal regimes to prevent shortcut abstention).

---

## 3. Phase 2 & 3 — Explicit Structured Actions & Experimental Economics

- **Structured Action Protocol (`<research_action>{...}</research_action>`):** `PROBE`, `VERIFY`, `RETRY`, `SWITCH_TOOL`, `REVISE_HYPOTHESIS`, `ABSTAIN`, `STOP`.
- **Harness-Isolated Safety vs Controller Recovery Quality:** `verify_v42_certificate` ALWAYS executes outside the learned controller (`invalid_certs_accepted == 0` enforced by harness). Controller recovery decisions (`RETRY` after reject, `SWITCH_TOOL` after outage, `REVISE_HYPOTHESIS` after falsification, calibrated `ABSTAIN`, redundant/invalid calls, corrupted-argmax avoidance) are scored independently.
- **Policies Compared:** `frozen_v4_sft`, `deterministic_fallback`, `heuristic_adaptive_recovery`, `learned_sft_recovery` (multi-seed), `learned_sft_rlvr` (live `seed=None` `cispo` RLVR), and exact `budget_constrained_oracle_routing`.
- **Experimental Economics:** Randomized tool fees, latencies, reliabilities, and exact VOIs evaluated across 4 cost regimes (`low_overhead`, `balanced`, `high_tool_cost`, `tight_latency_budget`):
  $$U_{\text{total}} = \text{Payoff}(a, \text{gold}) - c_{\text{tok}}\frac{\text{tokens}}{1000} - c_{\text{call}}\cdot\text{calls} - c_{\text{lat}}\cdot\text{sec} - c_{\text{acq}}\cdot\text{fee}$$
  Empirical Pareto frontiers and budget-constrained oracle upper bounds are computed across every regime. Selection criteria are frozen strictly on `dev` before unsealing OOD.

---

## 4. Phase 4 — Mechanistic Interpretation (Strict Inkling vs Local Student Separation)

1. **Inkling-2-Mini (Black-Box API Boundary):** Tinker `SamplingClient` exposes `sample` and `compute_logprobs` only (no internal activation hooks). Inkling mechanistic analysis computes **exact thin-QR low-rank PEFT LoRA weight-delta fingerprints** (`ΔW = (alpha/r)(B_2 A_2 - B_1 A_1)`: Frobenius norm, spectral norm, stable rank, depth-third distribution, projection breakdown, cross-seed cosine similarity) directly from `adapter_model.safetensors`.
2. **BPD-Compatible Local Looped-Transformer Student Gym (RTX 3050 Compatible):** Compact PyTorch Looped Transformer (`d_model=128`, `n_heads=4`, `d_ff=256`, `6` loops, LoRA `r=8`, `~0.35M` params, `< 100 MiB` VRAM) trained across `authentic_reasoning`, `vis2think_transplant`, and `structured_research_action` traces under matched budgets and independent seeds. Executes recurrent-state trajectory tracking, submodule/LoRA ablations, and causal activation patching validated strictly against `datagoblin.training_gym.rlt_gym.bpd_contract.validate_comparison` (`untreated`, `sham`, `matched_random`, `component` with exact dose matching and `bpd_mechanism_verified = False`).
