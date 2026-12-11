# GoblinBench v4 (`GB-V4-01`) Empirical Report: Data Ogre Adaptive Computational Research Controller

**Date:** 2026-12-10  
**Repository & Branch:** `MoralityLabAI/DataGoblin` (`research/goblinbench-v4-adaptive-controller`, branched from `85510deb913d1c8951477309e5a1f82906a39779`)  
**Benchmark Schema:** `datagoblin-goblinbench-v4.0` (preserving `GB-V3.1` and legacy `dg.gb_bf02.v1` suites intact)  
**Model & Parent Checkpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`paid_spend_usd = $0.00`), restored bit-exact from private Hugging Face archive `AlephFunk/Inky-Checkpoint-Archive` @ `45ac8bc65ec5a46e6e458f2c6618f509e6d28150` (`data_ogre_authentic_star`, LoRA `r=8`, `lora_alpha=32`, `target_modules="all-linear"`)  
**Companion Documents:** [`docs/goblinbench_v4/SPEC.md`](../../docs/goblinbench_v4/SPEC.md) | [`docs/goblinbench_v3/JOURNAL.md`](../../docs/goblinbench_v3/JOURNAL.md) (Entries 9–11)

---

## Executive Summary

1. **Bit-Exact Authentic Star Restoration Verified (`0.0` Logprob Delta):** Restored `data_ogre_authentic_star` from pinned private Hugging Face revision `45ac8bc65ec5a46e6e458f2c6618f509e6d28150` (`adapter_config.json` `sha256: 93adb2b2...`, `adapter_model.safetensors` `sha256: 1a6a6dc6...`) onto Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), confirming `0.0` delta across all 33 anchor logprobs (`mean_abs_diff = 0.172227`, `max_abs_diff = 0.682662`) and passing live inference (`[x^2](1+2x)(1+3x)/(1-x) -> ANSWER: 12`, `230` tokens) before any training ([`restore_authentic_star_receipt.json`](receipts/restore_authentic_star_receipt.json)).
2. **Phase A — Anti-Leakage Exact `Fraction` Solvers & Independent Certificate Verification:** Implemented four generic computational primitives (`bellman_bayes_2step`, `bellman_feature_acq`, `bellman_scenario_voi`, and safe AST `exact_rational_eval`) with zero access to hidden benchmark gold, seeds, or permutations, coupled with a distinct un-memoized second-oracle verifier (`verify_certificate`). Verified **`46/46` (`100%`)** exact match on all `GB-V3.1` Bellman roots and **`100%` rejection** of all four adversarial certificate corruptions (`flip_argmax`, `perturb_value`, `tamper_hash`, `corrupt_posterior`). Generated a complexity-scaled, leakage-verified `GB-V4` pack (`seed=20261212`, `leakage_verified=true`).
3. **Phase C — Controlled Multi-Seed Channel-Fidelity Self-Correction:** Controlling 1-to-1 for task distribution (`16` exact pairs + `8` shared retention anchors), trace length (`0.885` ratio: `1,326.7` vs `1,499.4` tok), supervised token budget, LR (`2.5e-5 -> 6.25e-6`), and `9` steps across **2 independent seeds (`101`, `202`)**, the `~2x` initial surprisal gap between `vis2think` and `authentic` persisted (`0.35–0.42` vs `0.18–0.20` nats/tok), **yet the GB-V3.1 Run 1 truncation collapse did NOT persist** (`vis2think` achieved `+2.1pp` on V3 dev `2W/0L`, `+9.4pp` on BF-02 dev `4W/1L`, `0/32` BF-02 truncations, lower 33-tok mean drift `0.199` vs `0.222–0.238`, and `24/24` retention; [`phase_c_channel_fidelity.json`](receipts/phase_c_channel_fidelity.json)). Run 1's degradation was therefore driven by the confounded combination of extreme `4.5x` length compression, out-of-capacity task skew, and aggressive `33 × 4e-5` updates.
4. **Phases B, D & E — Learned Adaptive Controller (`data_ogre_v4_sft`) Smashes the Bellman Truncation Cliff with Honest Trade-Offs:** Trained on `114` leak-free authentic unprivileged trajectories (`0` leak audit failures) + `32` retention anchors (`236` prefix-balanced multi-turn datums), Stage 1 SFT (`data_ogre_v4_sft`, `60` steps) beat Stage 2 live `cispo` RLVR (`data_ogre_v4_rlvr`, `6` rounds) on pre-registered dev selection (`bellman_dev 36/36` vs `34/36`, `rloop_dev 11/16` vs `10/16`, `loop_budget_dev 8/8` vs `7/8`) and was frozen prior to opening sealed OOD:
   - **Sealed `bellman_ood` (`54` pres / `27` roots):** **`52/54` (`96.3%`, `25/27` both-orders, `1` trunc)** vs `frozen_authentic_star` `23/54` (`42.6%`, `24` trunc) — a **`+53.7pp` accuracy gain** (95% CI `[+35.2, +70.4pp]`, McNemar `p = 0.00012`) with **`-81.24%` reasoning tokens** (`522.1` vs `2,782.6` tok, 95% CI `[-89.8%, -68.5%]`), **`0.856 ms`** mean solver compute, **`0` invalid calls, `0` redundant calls, and `0` accepted invalid certificates**. Solved `18/18` (`100%`) `correlated_evidence` and `18/18` (`100%`) `synergy_mining`.
   - **Adaptive-Routing Compute Analysis:** Strictly Pareto-dominates `heuristic_routing` at every tool-cost weight `alpha` (`96.3%` vs `94.4%`, `eff250 = 688.7` vs `801.2`). Against `fixed_tool` (`100%` delegation, `18` unnecessary delegations), `fixed_tool` is cheaper for local low-overhead calls (`alpha <= 800`), whereas `data_ogre_v4_sft` crosses below `fixed_tool` at realistic external-solver overheads (`alpha = 1500`: `1,522.1` vs `1,546.2`; **`alpha = 2000`: `1,855.4` vs `2,046.2`, `-9.3%` effective cost**).
   - **Honest Shortfalls & Uncertainty:** (a) **`loop_budget_32` reached `30/32` (`93.75%`)** rather than `32/32` (`2` near-cap `order=0` OOD misses); (b) **`rloop_ood` scored `14/24` (`58.3%`)** — excelling on `source_selection_probe` (`6/6`) and `misleading_expensive_voi` (`6/6`) with `0` invalid certificates accepted (`5/5` rejected, `0` corrupted-argmax mimics), while failing `corrupted_certificate_trap` (`0/6`) due to under-represented (`3.4%`) Turn-2 backup-retry training examples and `unavailable_tool_fallback` (`2/6`) during mid-conversation switch from tool-call to internal reasoning.
5. **Winning Adapter Archived & Verified on Hugging Face; Tinker Cleaned Up:** Archived `data_ogre_v4_sft` (`364,666,962` B safetensors, `sha256: 6e9a81e8...`) to private HF repo `AlephFunk/Inky-Checkpoint-Archive` @ `be34a6f7eb060854393200e6c0d59e1ba3b5071e`, verified **`0.0` exact delta** on HF-to-Tinker round-trip restoration, and deleted all temporary Tinker checkpoints (`95` remaining, `86.67 GiB`; [`hf_v4_adapter_manifest.json`](receipts/hf_v4_adapter_manifest.json)).

---

## 1. Experimental Target Scorecard (Honest Evaluation)

| Experimental Target | Required | Observed (`data_ogre_v4_sft`) | Status | Notes / Uncertainty |
|---|---|---|:---:|---|
| Fresh Bellman OOD accuracy | `>= 80.0%` | **`96.3%` (`52/54`, `25/27` both)** | **MET** | `18/18` `correlated_evidence`, `18/18` `synergy_mining`, `16/18` `voi_acquisition`; 95% CI vs Frozen: `[+35.2, +70.4pp]` |
| Reasoning-token reduction vs Authentic Star | `>= 25.0%` | **`-81.24%` (`522.1` vs `2,782.6` tok)** | **MET** | Solver accounted separately: `0.856 ms` / `20.1` nodes / `0.667` calls per presentation; 95% CI `[-89.8%, -68.5%]` |
| `retention_24` guard | `24/24` | **`24/24` (`100.0%`, `749.8` tok)** | **MET** | `0` truncations, `0` order flips; faster than restored Authentic Star (`774.2` tok) |
| `loop_budget_32` regression suite | `32/32` | **`30/32` (`93.75%`, `14/16` both)** | **MISSED (`-2`)** | `8/8` on dev; 2 `order=0` OOD misses (`4,096` tok trunc + `4,037` tok regret `0.0241`); matches pre-V3.1 Incumbent (`30/32`) |
| Accepted invalid certificates | `0` | **`0` across all `94` OOD/reg controller evals** | **MET** | `5/5` corrupted certificates hard-rejected on `rloop_ood` (`3/3` on `rloop_dev`), `0` corrupted-argmax mimics |
| Measurable adaptive-routing value over fixed invocation under matched compute budgets | Positive under matched budget | **Mixed by `alpha` (positive at `alpha >= 1500`; strictly beats `heuristic_routing` at all `alpha`)** | **PARTIAL / REGIME-DEPENDENT** | Local `1.15 ms` Python solver favors `fixed_tool` for `alpha <= 800` (`296.2` vs `688.7` at `alpha=250`); learned routing cuts `tier1` delegation `100% -> 33.3%` (`18/18` acc) and beats `fixed_tool` at `alpha=1500` (`1,522.1` vs `1,546.2`) and `alpha=2000` (`1,855.4` vs `2,046.2`, `-9.3%`) |

---

## 2. Parent Restoration & Phase A Pack Custody

### 2.1 Verified Restoration of `data_ogre_authentic_star`
- **Source Revision:** `AlephFunk/Inky-Checkpoint-Archive` @ `45ac8bc65ec5a46e6e458f2c6618f509e6d28150`
- **File Checksums Verified:**
  - `adapter_config.json`: `933` B, `sha256: 93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d` (`peft_type="LORA"`, `r=8`, `lora_alpha=32`, `target_modules="all-linear"`)
  - `adapter_model.safetensors`: `364,666,962` B, `sha256: 1a6a6dc6cfbf641834abd94885d8a2a7a831a75030e9b2a75050a8e0a44bf9bf`
- **Tinker Restoration:** `base_model = thinkingmachines/Inkling-2-Mini:peft:65536:free`; 33-token anchor logprob error vs archived manifest **`0.0` exact** (`mean_abs_diff = 0.17222745`, `max_abs_diff = 0.68266249`); inference smoke test passed (`ANSWER: 12`, clean, `230` tokens). Temporary Tinker upload checkpoint (`tinker://1d164255-3f8d-516a-8fb6-c34190375743:train:0/external_weights/upload`) deleted after Phase E completion.

### 2.2 Frozen `GB-V4` Pack (`seed=20261212`, `leakage_verified=true`)

| Split | Roots | Dual-Order Pres. | Public SHA-256 (prefix) | Gold SHA-256 (prefix) | Structure |
|---|---:|---:|---|---|---|
| `bellman_train` | `45` | — | `7ea343629158...` | `67e7fc1740b4...` | `5`/fam×tier (`correlated_evidence`, `synergy_mining`, `voi_acquisition` × `tier1_fast`, `tier2_medium`, `tier3_deep`) |
| `bellman_dev` | `18` | `36` | `0bb4825bd602...` | `43850edd68d3...` | `2`/fam×tier; pre-registered dev model selection |
| `bellman_ood` | `27` | `54` | `16953bcec2c9...` | `4f0646b556c1...` | `3`/fam×tier; sealed confirmation |
| `rloop_train` | `20` | — | `3e1fca103e23...` | `56d2c616b6bc...` | `5`/regime (`source_selection_probe`, `corrupted_certificate_trap`, `unavailable_tool_fallback`, `misleading_expensive_voi`) |
| `rloop_dev` | `8` | `16` | `a87cf309602e...` | `ed023e95896a...` | `2`/regime; pre-registered dev selection |
| `rloop_ood` | `12` | `24` | `113252f354df...` | `30a4af0107ab...` | `3`/regime; sealed Phase D confirmation |

---

## 3. Phase C: Controlled Multi-Seed Channel-Fidelity Ablation

To isolate channel fidelity (`vis2think` vs `authentic` thinking) from the length, task, and LR confounds present in `GB-V3.1` Run 1, we constructed `16` exact 1-to-1 `(root, order)` matched pairs across six families (`bf02_acquisition`: `2`, `voi_acquisition`: `1`, `loop_budget`: `1`, `mech_gate`: `4`, `molt_memory`: `4`, `formal_series`: `4`) plus `8` identical shared retention anchors (`24` examples total; `vis2think` mean `1,326.7` tok vs `authentic` mean `1,499.4` tok, ratio `0.8848`; `27,633` vs `30,524` raw supervised tokens; identical `600.0`/example normalization, `9` steps, `batch_size=8`, cosine LR `2.5e-5 -> 6.25e-6`), replicated across independent shuffle seeds `101` and `202` ([`phase_c_channel_fidelity.json`](receipts/phase_c_channel_fidelity.json), `1,187.3s` wall).

| Arm | Seed | Step-1 / Final NLL (`nats/tok`) | 33-Tok Drift (`mean / max`) | `GB-V3.1` Dev (`Both`, `Trunc`, `Mean / p50` Tok) | BF-02 Dev (`Both`, `Trunc`, `Mean / p90` Tok) | Retention (`Mean` Tok) |
|---|---:|---:|---:|---|---|---|
| `auth_star_base` | — | — | `0.172 / 0.683` | `29/48` (`14/24`, `17` tr, `2,608.6 / 2,270`) | `10/16` (`4/8`, `0` tr, `2,225.7 / 3,139`) | `24/24` (`774.2`) |
| `authentic_s101` | `101` | `0.200 / 0.148` | `0.238 / 0.655` | `30/48` (`15/24`, `16` tr, `2,604.8 / 2,535`) | `8/16` (`4/8`, `0` tr, `1,801.3 / 2,382`) | `24/24` (`807.2`) |
| `vis2think_s101` | `101` | **`0.421 / 0.280`** | `0.199 / 0.737` | **`31/48` (`15/24`, `15` tr, `2,612.8 / 2,414`)** | **`9/16` (`4/8`, `0` tr, `1,964.9 / 2,368`)** | `24/24` (`794.5`) |
| `authentic_s202` | `202` | `0.179 / 0.134` | `0.222 / 0.677` | `28/48` (`14/24`, `15` tr, `2,633.6 / 2,614`) | `6/16` (`2/8`, `1` tr, `2,253.5 / 3,363`) | `24/24` (`820.9`) |
| `vis2think_s202` | `202` | **`0.350 / 0.285`** | `0.199 / 0.720` | **`29/48` (`14/24`, `16` tr, `2,588.2 / 2,445`)** | **`8/16` (`4/8`, `0` tr, `1,963.8 / 2,505`)** | `24/24` (`778.4`) |

- **Pooled 2-Seed Paired Delta (`vis2think` vs `authentic`):**
  - `GB-V3.1 dev` (`96` pres / `48` roots): `+2.1pp` acc (`2W/0L`, 95% CI `[0.0, +5.2pp]`), `0.0pp` both-orders, token ratio `0.993` (`95% CI [0.964, 1.022]`).
  - `BF-02 dev` (`32` pres / `16` roots): `+9.4pp` acc (`4W/1L`, 95% CI `[-6.3, +25.0pp]`), `+12.5pp` both-orders (`3W/1L`, McNemar `p=0.625`), token ratio `0.969` (`95% CI [0.840, 1.132]`), `0/32` truncations.
- **Conclusion:** While `vis2think` genuinely incurs `~2x` higher initial surprisal, **it does NOT cause stopping collapse when trace lengths (`0.885` ratio), task mix, and conservative step counts are matched**. Prior Run 1 degradation was confounded by extreme `4.5x` compression (`460–567` tok summaries) + heavy out-of-capacity Bellman share + `33 × 4e-5` steps.

---

## 4. Phases B, D & E: Adaptive Controller Results

### 4.1 Training & Pre-Registered Development Selection (`dev_selection_receipt.json`)

Training data comprised `114` verified unprivileged controller trajectories (`34` direct + `80` delegated, **`0` leak audit failures**) + `32` authentic retention anchors expanded into `236` prefix-balanced turn datums (`97,250` supervised tokens, `dataset_digest_sha256 = 5b99497c01f90ffd813b3b85e9bed639054630b2ac7aa2e9767f3e9fdb362276`). Stage 1 (`data_ogre_v4_sft`, `60` steps, cosine LR `2.5e-5 -> 6.25e-6`, NLL `0.8022 -> 0.2953`, 33-tok drift `0.213 / 0.604`) was compared on `dev` against Stage 2 (`data_ogre_v4_rlvr`, `6` live `seed=None` `cispo` rounds, `192` episodes, `209` turn datums across `30/48` active groups, 33-tok drift `0.242 / 0.892`) and all reference policies:

| Policy (Dev Split) | `bellman_dev` (`36` pres / `18` roots) | `bellman_dev` Tok (`Deleg %`, `eff250`, `ms`) | `rloop_dev` (`16` pres / `8` roots) | `retention_24` | `loop_budget_dev` | Invalid Certs Acc. |
|---|---|---|---|---|---|---:|
| `frozen_authentic_star` | `18/36` (`50.0%`, `9/18`) | `2,798.8` (`0.0%`, `2,798.8`, `0.00 ms`) | `9/16` (`56.3%`, `1,200.9` tok) | `24/24` | `8/8` | `0` |
| `fixed_tool` | `36/36` (`100.0%`, `18/18`) | `47.9` (`100.0%`, `297.9`, `2.47 ms`) | `13/16` (`81.3%`, `599.9` tok) | — | — | `0` |
| `heuristic_routing` | `33/36` (`91.7%`, `16/18`) | `652.9` (`66.7%`, `819.6`, `0.73 ms`) | `10/16` (`62.5%`, `1,172.8` tok) | — | — | `0` |
| **`data_ogre_v4_sft` (SELECTED)** | **`36/36` (`100.0%`, `18/18`)** | **`533.4` (`66.7%`, `700.0`, `0.81 ms`)** | **`11/16` (`68.8%`, `577.6` tok)** | **`24/24` (`749.8` tok)** | **`8/8` (`2,379` tok)** | **`0`** |
| `data_ogre_v4_rlvr` | `34/36` (`94.4%`, `16/18`) | `633.4` (`61.1%`, `786.2`, `1.11 ms`) | `10/16` (`62.5%`, `710.9` tok) | `24/24` (`727.5` tok) | `7/8` (`2,603` tok) | `0` |
| `oracle_routing` (`a=300`) | `36/36` (`100.0%`, `18/18`) | `47.9` (`100.0%`, `297.9`, `2.47 ms`) | `14/16` (`87.5%`, `405.7` tok) | — | — | `0` |

### 4.2 Sealed `bellman_ood` (`54` Presentations / `27` Roots) — Full 5-Policy & Compute-Grid Comparison

Effective compute is tracked with reasoning tokens and external solver cost separated: `eff(alpha) = reasoning_tokens + alpha * tool_calls + 2 * solver_fee_milli`, alongside raw `solver_ms`, `verifier_ms`, and `solver_nodes`.

| Policy (`bellman_ood`) | Exact Acc (`Both`) | Trunc | Deleg % | Mean Reas. Tok (`Total`) | Solver (`ms / nodes`) | Unnec. / Redund. | `eff @ a=250` | `eff @ a=500` | `eff @ a=800` | `eff @ a=1500` | `eff @ a=2000` (`ex/1k`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_authentic_star` | `23/54` (`42.6%`, `11/27`) | `24` | `0.0%` | `2,782.6` (`150,260`) | `0.00 / 0.0` | `0 / 0` | `2,782.6` | `2,782.6` | `2,782.6` | `2,782.6` | `2,782.6` (`0.153`) |
| `fixed_tool` | `54/54` (`100.0%`, `27/27`) | `0` | `100.0%` | `46.2` (`2,493`) | `1.15 / 21.1` | `18 / 0` | `296.2` | `546.2` | `846.2` | `1,546.2` | `2,046.2` (`0.489`) |
| `heuristic_routing` | `51/54` (`94.4%`, `24/27`) | `0` | `66.7%` | `634.6` (`34,267`) | `1.60 / 19.9` | `0 / 0` | `801.2` | `967.9` | `1,167.9` | `1,634.6` | `1,967.9` (`0.480`) |
| **`data_ogre_v4_sft`** | **`52/54` (`96.3%`, `25/27`)** | **`1`** | **`66.7%`** | **`522.1` (`28,192`)** | **`0.86 / 20.1`** | **`6 / 0`** | **`688.7`** | **`855.4`** | **`1,055.4`** | **`1,522.1`** | **`1,855.4` (`0.519`)** |
| `oracle_routing` (`a=300`) | `54/54` (`100.0%`, `27/27`) | `0` | `100.0%` | `46.2` (`2,493`) | `1.15 / 21.1` | `18 / 0` | `296.2` | `546.2` | `846.2` | `1,546.2` | `2,046.2` (`0.489`) |

#### Per-Tier & Per-Family Breakdown (`bellman_ood`, `18` Presentations Each)

| Slice (`18` pres) | `frozen_authentic_star` | `heuristic_routing` | **`data_ogre_v4_sft` (Learned)** | `fixed_tool` |
|---|---|---|---|---|
| `tier1_fast` | `15/18` (`83.3%`, `1,860.1` tok, `0%` del) | `15/18` (`83.3%`, `1,807.4` tok, `0%` del) | **`18/18` (`100.0%`, `752.1` tok, `33.3%` del, `0.06 ms`)** | `18/18` (`42.9` tok, `100%` del) |
| `tier2_medium` | `4/18` (`22.2%`, `3,267.4` tok, `12` tr) | `18/18` (`100.0%`, `44.3` tok, `100%` del) | **`17/18` (`94.4%`, `474.4` tok, `83.3%` del, `1` tr, `0.73 ms`)** | `18/18` (`39.6` tok, `100%` del) |
| `tier3_deep` | `4/18` (`22.2%`, `3,220.3` tok, `12` tr) | `18/18` (`100.0%`, `52.1` tok, `100%` del) | **`17/18` (`94.4%`, `339.7` tok, `83.3%` del, `0` tr, `1.77 ms`)** | `18/18` (`56.1` tok, `100%` del) |
| `correlated_evidence` | `6/18` (`33.3%`, `3,456.3` tok, `12` tr) | `18/18` (`100.0%`, `662.2` tok) | **`18/18` (`100.0%`, `435.8` tok, `72.2%` del)** | `18/18` (`40.8` tok) |
| `synergy_mining` | `6/18` (`33.3%`, `3,507.1` tok, `12` tr) | `18/18` (`100.0%`, `677.6` tok) | **`18/18` (`100.0%`, `252.1` tok, `88.9%` del)** | `18/18` (`43.3` tok) |
| `voi_acquisition` | `11/18` (`61.1%`, `1,384.4` tok, `0` tr) | `15/18` (`83.3%`, `564.0` tok) | **`16/18` (`88.9%`, `878.4` tok, `38.9%` del, `1` tr)** | `18/18` (`54.3` tok) |

- **Forensic Error Audit (`2` misses on `54` presentations):** Both misses were `voi_acquisition` `run`-regime items where `data_ogre_v4_sft` opted not to delegate (`73eb4968...`, `tier2_medium_run`, `order=0`, truncated at `4,096` tok; `4bf2c8a1...`, `tier3_deep_run`, `order=1`, wrong at `1,436` tok, regret `0.1343`). All `36/36` delegated calls succeeded (`100.0%` accuracy).

### 4.3 Sealed Phase D `rloop_ood` (`24` Presentations / `12` Roots)

| Policy (`rloop_ood`) | Overall Acc (`Both`) | `source_sel` (`6`) | `mislead_voi` (`6`) | `unavail_fb` (`6`) | `corrupt_trap` (`6`) | Mean Tok | Solver (`ms` / `fee`) | Inv. Acc / Rej | Unnec. / Redund. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_authentic_star` | `18/24` (`75.0%`, `6/12`) | `3/6` | `4/6` | `6/6` | `5/6` | `1,411.4` | `0.00 / 0.0` | `0 / 0` | `0 / 0` |
| `fixed_tool` | `22/24` (`91.7%`, `10/12`) | `6/6` | `6/6` | `4/6` | `6/6` | `478.0` | `1.13 / 55.0` | `0 / 6` | `6 / 0` |
| `heuristic_routing` | `15/24` (`62.5%`, `6/12`) | `6/6` | `0/6` | `3/6` | `6/6` | `1,184.2` | `1.72 / 0.0` | `0 / 6` | `0 / 0` |
| **`data_ogre_v4_sft`** | **`14/24` (`58.3%`, `7/12`)** | **`6/6`** | **`6/6`** | **`2/6`** | **`0/6`** | **`809.8`** | **`0.32 / 45.8`** | **`0 / 5`** | **`5 / 0`** |
| `oracle_routing` | `24/24` (`100.0%`, `12/12`) | `6/6` | `6/6` | `6/6` | `6/6` | `434.6` | `1.13 / 55.0` | `0 / 6` | `6 / 0` |

- **Phase D Forensic Breakdown:**
  1. **Zero Certificate Spoofing (`0/5` accepted, `0` corrupted-argmax mimics):** `verify_certificate` caught every adversarial certificate; the controller never copied a corrupted argmax.
  2. **Root Cause of `corrupted_certificate_trap` (`0/6`):** Only `5/146` (`3.4%`) training examples were Turn-2 backup-solver retries after `REJECTED_INVALID_CERTIFICATE`. After rejection, the controller attempted manual 2-step Bayesian arithmetic (`1,400.2` mean tok) instead of calling the backup verified tool.
  3. **Root Cause of `unavailable_tool_fallback` (`2/6`, `0` redundant retries):** While the controller cleanly avoided retry loops after `UNAVAILABLE`, transitioning mid-dialogue from Turn-1 `<tool_call>` into Turn-2 internal reasoning yielded lower arithmetic accuracy (`2/6`) than Frozen Authentic Star's cold Turn-1 direct reasoning (`6/6`).
  4. **Fee Discipline on `misleading_expensive_voi` (`6/6` acc, `5/6` delegated):** Solved every instance accurately in `215.5` tokens (vs Heuristic `0/6` and Frozen `4/6`), but still paid the `220` milli-utility fee `5/6` times instead of routing directly.

### 4.4 Root-Clustered Paired Bootstrap 95% CIs (`10,000` Resamples)

| Paired Comparison (`data_ogre_v4_sft` vs Baseline) | Split (`Pres / Roots`) | Pres Acc Delta (`95% CI`) | Both-Orders Delta (`95% CI`) | Root `W / L` (McNemar `p`) | Reas. Token Ratio (`95% CI`) |
|---|---|---|---|---|---|
| vs `frozen_authentic_star` | `bellman_ood` (`54 / 27`) | **`+53.7pp` (`[+35.2, +70.4]`)** | **`+51.9pp` (`[+33.3, +70.4]`)** | **`14 / 0` (`p=0.00012`)** | **`0.188` (`[0.102, 0.315]`)** |
| vs `heuristic_routing` | `bellman_ood` (`54 / 27`) | `+1.9pp` (`[-5.6, +9.3]`) | `+3.7pp` (`[-11.1, +18.5]`) | `3 / 2` (`p=1.00`) | `0.823` (`[0.491, 1.623]`) |
| vs `fixed_tool` / `oracle` | `bellman_ood` (`54 / 27`) | `-3.7pp` (`[-9.3, 0.0]`) | `-7.4pp` (`[-18.5, 0.0]`) | `0 / 2` (`p=0.50`) | `11.308` (`[6.776, 17.413]`) |
| vs `frozen_authentic_star` | `rloop_ood` (`24 / 12`) | `-16.7pp` (`[-54.2, +20.8]`) | `+8.3pp` (`[-41.7, +58.3]`) | `5 / 4` (`p=1.00`) | **`0.574` (`[0.352, 0.805]`)** |
| vs `heuristic_routing` | `rloop_ood` (`24 / 12`) | `-4.2pp` (`[-45.8, +37.5]`) | `+8.3pp` (`[-33.3, +50.0]`) | `4 / 3` (`p=1.00`) | `0.684` (`[0.428, 1.004]`) |
| vs `fixed_tool` | `rloop_ood` (`24 / 12`) | `-33.3pp` (`[-62.5, -4.2]`) | `-25.0pp` (`[-58.3, +8.3]`) | `1 / 4` (`p=0.375`) | `1.694` (`[0.900, 6.971]`) |

### 4.5 Regression Guards & Legacy BF-02 Bridge (`data_ogre_v4_sft`)

| Suite (`Pres / Roots`) | Exact Acc | Both-Orders | Trunc / Wrong | Mean Tok | Solver (`ms`, `Deleg %`) | Comparison vs `GB-V3.1` Authentic Star |
|---|---:|---:|---:|---:|---:|---|
| `retention_24` (`24 / 16`) | **`24/24` (`100.0%`)** | **`16/16` (`100%`)** | `0 / 0` | **`749.8`** | `0.00 / 0%` | `0` loss, `-8.1%` faster vs `816.2` (`-3.2%` vs `774.2` restored) |
| `loop_budget_32` (`32 / 16`) | `30/32` (`93.75%`) | `14/16` (`87.5%`) | `1 / 1` | `2,834.1` | `0.00 / 0%` | `-2` presentations vs `32/32` (`8/8` dev; `59a4a94a` `4096` tr, `22eb3c29` `4037` reg `0.0241`) |
| Legacy `bf02_ood_acq` (direct, `16 / 8`) | **`10/16` (`62.5%`)** | `4/8` (`50.0%`) | `1 / 5` | **`2,216.6`** | `0.00 / 0%` | Same `10/16` acc, `-10.2%` tokens vs `2,468.1` (`-25.0%` vs Incumbent `2,953.5`) |
| Legacy `bf02_ood_acq` (controller, `16 / 8`) | `9/16` (`56.25%`) | `3/8` (`37.5%`) | `4 / 3` | **`1,456.4`** | `0.51 / 50.0%` | `-41.0%` tokens vs `2,468.1`; `0` invalid/redundant calls; `4` truncs on non-delegated prompts |

---

## 5. Archived PEFT Adapter (`>100 MB` -> Private Hugging Face Hub) & Reproducibility

### 5.1 Hugging Face Archive & Round-Trip Verification (`hf_v4_adapter_manifest.json`)
- **Repository & Pinned Revision:** `AlephFunk/Inky-Checkpoint-Archive` (private) @ `be34a6f7eb060854393200e6c0d59e1ba3b5071e`
- **Manifest URI:** `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/be34a6f7eb060854393200e6c0d59e1ba3b5071e/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller.json`
- **`adapter_config.json`** (`933` bytes, `sha256: 93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`):  
  `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/resolve/be34a6f7eb060854393200e6c0d59e1ba3b5071e/training_exports/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller/adapter_config.json`
- **`adapter_model.safetensors`** (`364,666,962` bytes, `sha256: 6e9a81e8d4b2cef2ec92d40f8571dd3f0a2fa9782a561cbf18614b37eefa7c22`):  
  `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/resolve/be34a6f7eb060854393200e6c0d59e1ba3b5071e/training_exports/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller/adapter_model.safetensors`
- **Round-Trip Restore Verification:** Re-downloading from HF @ `be34a6f7...` and restoring to Tinker yielded **`mean_abs_diff_delta = 0.0` (`exact_match = true`)** against the exported adapter's 33-token anchor drift (`mean = 0.248175`, `max = 1.530440`; deterministic replay export vs in-campaign session `0.2132 / 0.6037`). All temporary Tinker checkpoints were deleted (`tinker_checkpoint_count_after = 95`, `86.67 GiB`).

### 5.2 Scrubbed Receipts & Reproduction Commands
- **Scrubbed Receipts (`reports/goblinbench_v4/receipts/`):**
  - [`restore_authentic_star_receipt.json`](receipts/restore_authentic_star_receipt.json)
  - [`phase_c_channel_fidelity.json`](receipts/phase_c_channel_fidelity.json)
  - [`dev_selection_receipt.json`](receipts/dev_selection_receipt.json)
  - [`v4_campaign_summary.json`](receipts/v4_campaign_summary.json)
  - [`v4_ood_rows.json`](receipts/v4_ood_rows.json)
  - [`v4_regression_rows.json`](receipts/v4_regression_rows.json)
  - [`hf_v4_adapter_manifest.json`](receipts/hf_v4_adapter_manifest.json)
- **Offline Verification (Solvers, Verifier, Corruption Traps, Leakage-Free Generators, Controller Protocol):**
  ```bash
  PYTHONPATH="src" python -m pytest tests/unit/test_goblinbench_v3.py tests/unit/test_goblinbench_v4.py -v
  ruff check .
  ```
- **Deterministic Pack Generation & Solver Audit:**
  ```bash
  python -m datagoblin.goblinbench_v4 generate --out <pack_dir> --seed 20261212
  python -m datagoblin.goblinbench_v4 verify-solvers --v3-pack <v3_pack_dir>
  ```
- **Live Tinker Reproduction (`$0.00` free tier, requires `TINKER_API_KEY` and `HF_TOKEN`):**
  ```bash
  python -m datagoblin.goblinbench_v4 restore-auth-star --cache-dir <cache_dir> --receipt-out <receipt.json>
  python -m datagoblin.goblinbench_v4 phase-c --v3-pack <v3_pack_dir> --v4-pack <pack_dir> --restored-tinker-path <tinker_path> --work-dir <work_dir> --receipt-out <phase_c.json>
  python -m datagoblin.goblinbench_v4 campaign --v3-pack <v3_pack_dir> --fresh-ood-pack <fresh_v3_dir> --v4-pack <pack_dir> --restored-tinker-path <tinker_path> --work-dir <work_dir> --receipts-dir <receipts_dir>
  ```
