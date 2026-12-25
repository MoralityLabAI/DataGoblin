# AGONIST-04 Report — Isolating the South Capability (Compact Catalyst vs Fixed Prompt vs Generic Critique)

**Branch:** `feat/agonist-04` (branched from `feat/agonist-arch-03` at `6743bc308f450495ebadfed8f0c6d852742149f4`).  
**Compute & Billing:** **`$0.00` Tinker (`delta_usd=0.0`), `$0.00` `PrimeIntellect/INTELLECT-4-free`, `0 MiB` discrete GPU VRAM.**  
**Integrity:** **`144/144`** confirmation episodes replayed validly via `ARCH-03` `DeterministicReplayAdapter` (`model_calls_made=0`). Zero overlap with `eval_v2`, `agonize_100m`, `UCE-01`, or `UCE-02`. Historical receipts untouched; no SFT launched.

![AGONIST-04 MAM-02 Frontier](./agonist_04_frontier.svg)

## Executive Verdict

**RIGOROUS NEGATIVE for free-form prose catalysis from compact executor adapters.** On fresh project-disjoint declarative-IR vehicle forging (`n=36`, `6` disjoint projects × `6` mechanisms × `3` suites, identical stronger target `PrimeIntellect/INTELLECT-4-free`, identical verifier feedback, every catalyst + target + failed attempt charged):

1. **`fixed_prompt` + raw independent verifier `reasons` won decisively across BOTH pass-1 and total post-repair yield** (**`32/36 = 88.9%`**, `186,355` tok, **`1.717` verified/10K tok**, **`0/36` truncations**, sole `MAM-02` point-global frontier winner).
2. **`generic_critique` tied `fixed_prompt`** under shared exact pass-1 pairing (`31/36 = 86.1%`, `-2.8 pp`, `3W/4L/29T`, 95% cluster CI `[-11.1, +5.6] pp`, `p_boot=0.7576`, exact sign-flip `1.0`) — a rule-independent checklist added zero repair value beyond raw deterministic verifier `reasons`.
3. **Both compact executor catalysts (`data-ogre-04-west-r32-final` and `agonist-v2-raw-inky-r16-s20261223`) severely degraded `INTELLECT-4-free` — on first pass, on repair, AND even strictly excluding `stop=length` truncations:**
   - **`agonist_v2_catalyst` vs `fixed_prompt`:** **`-27.8 pp` pass-1** (`p_boot=0.0236`) and **`-52.8 pp` after repair** (`13/36` vs `32/36`, `1W/20L/15T`, CI `[-69.4, -36.1] pp`, **`p_holm <0.0001`**, **6/6 projects negative**, exact sign-flip **`0.03125`** on ALL 3 `MAM-02` axes). `fixed_prompt` **`CERTIFIED_DOMINATES`** `agonist_v2_catalyst` (`+3,514.5` tok/root cheaper).
   - **`dataogre_v4_catalyst` vs `fixed_prompt`:** `-16.7 pp` pass-1 (`p_boot=0.1886`) and **`-27.8 pp` after repair** (`22/36` vs `32/36`, `2W/12L/22T`, CI `[-52.8, -2.8] pp`, `p_raw=0.0322`, `p_holm=0.0564`, exact sign-flip `0.1875`). **`generic_critique` `CERTIFIED_DOMINATES`** `dataogre_v4_catalyst` (`+2,655.6` tok/root cheaper, exact sign-flip `0.03125` on `-C`).

## Protocol, Pins & Dev-Pilot Calibration Amendments

- **Target (frozen, identical across all 4 arms):** `PrimeIntellect/INTELLECT-4-free` (`reasoning_effort="low"`, `temperature=0.0`).
- **Compact catalysts (identical visibility: task spec + draft + verifier `reasons`; zero gold or verifier internals):**
  - `dataogre_v4_catalyst`: `tinker://76e07f36-507e-528d-8ec3-82eb2cbea3b0:train:0/sampler_weights/data-ogre-04-west-r32-final`
  - `agonist_v2_catalyst`: `tinker://79a132a1-d8f9-5a15-beef-47b45ce4e132:train:0/sampler_weights/agonist-v2-raw-inky-r16-s20261223`
  - *Tier disclosure:* `Inkling-2-Mini` parameter count is undisclosed by Tinker; "compact" denotes specialist LoRA tier relative to frontier reasoning target `INTELLECT-4-free`.
- **Independent verifier:** `verify_vehicle_sandboxed(..., use_subprocess_sandbox=False)` (pure-JSON declarative IR AST interpreter, zero `exec`/`eval`, per-arm anti-clone AST dedup).
- **Dev pilot (`n=12`, preserved verbatim in [`agonist_04_dev_pilot_receipt.json`](./agonist_04_dev_pilot_receipt.json)):** Caught two calibration issues *before* confirmation:
  1. `stop=length` truncation at `3,072` tokens hit `3/12` (`dataogre_v4_catalyst`) and `6/12` (`agonist_v2_catalyst`) vs `0/24` on `fixed`/`generic`. Raised `target_max_tokens` `3,072 -> 4,096`, `combined_budget` `10,240 -> 12,288`, and `repair_reserve` `2,800 -> 4,300` uniformly across all 4 arms.
  2. Identical pass-1 prompts shifted `7/12 -> 10/12` between `fixed_prompt` and `generic_critique` (`INTELLECT-4-free` server-side non-determinism at `temp=0.0`). Confirmation therefore shared the exact pass-1 call between `fixed_prompt` and `generic_critique` (still charging full pass-1 tokens to both) to isolate pure pass-2 critique effect.

## Confirmation Results (`n=36`, `6` Disjoint Projects, Separated Pass-1 vs Repair vs Total)

| Arm | Pass-1 Verified (`tok`, `v/10K`) | Repair Recovery (`rep_tok`) | Total After Repair (`ast`, `eff_val`) | Combined Tok (`cat / tgt`, `mean`) | `v/10K` Tok | `stop=length` | `over_budget` | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fixed_prompt`** | **20/36 (55.6%)** (`120,958`, `1.653`) | **12/16 (75.0%)** (`65,397`) | **32/36 (88.9%)** (`32`, `0.8462`) | **186,355** (`0 / 186,355`, `5,176.5`) | **1.717** | **0/36** | 0 | **497.5** |
| `generic_critique` *(shared pass-1)* | **20/36 (55.6%)** (`120,958`, `1.653`) | 11/16 (68.8%) (`66,254`) | 31/36 (86.1%) (`31`, `0.8362`) | 187,212 (`0 / 187,212`, `5,200.3`) | 1.656 | **0/36** | 0 | 498.0 |
| `dataogre_v4_catalyst` | 14/36 (38.9%) (`169,905`, `0.824`) | 8/22 (36.4%) (`112,910`) | 22/36 (61.1%) (`22`, `0.5888`) | 282,815 (`31,487 / 251,328`, `7,856.0`) | 0.778 | 7/36 | 2 | 1,011.3 |
| `agonist_v2_catalyst` | 10/36 (27.8%) (`180,496`, `0.554`) | 3/26 (11.5%) (`132,382`) | 13/36 (36.1%) (`13`, `0.4411`) | 312,878 (`33,621 / 279,257`, `8,691.1`) | 0.415 | 11/36 | 1 | 1,094.2 |

*Disclosures:* `over_budget` occurred on `2` (`dataogre_v4_catalyst`) and `1` (`agonist_v2_catalyst`) roots where pass-2 ran under `repair_reserve=4,300` and total prompt+catalyst+4,096 output slightly exceeded `12,288`; `cat_empty=5/36` on `dataogre_v4_catalyst` and `1/36` on `agonist_v2_catalyst`.

### Per-Suite Final Verified & Per-Project Deltas vs `fixed_prompt`

| Arm | `general_systems` | `ludojinn_gamedev` | `gptstoryworld_narrative` | Per-Project Δ vs `fixed_prompt` (6 projects) |
|---|---:|---:|---:|---|
| **`fixed_prompt`** | **11/12** | **12/12** | **9/12** | baseline |
| `generic_critique` | **11/12** | 11/12 | **9/12** | `[0.0, 0.0, 0.0, -0.167, -0.167, +0.167]` |
| `dataogre_v4_catalyst` | 8/12 | 9/12 | 5/12 | `[0.0, -0.667, -0.333, -0.667, -0.167, +0.167]` |
| `agonist_v2_catalyst` | 5/12 | 3/12 | 5/12 | `[-0.500, -0.833, -0.500, -0.500, -0.667, -0.167]` |

## Root-Cause Analysis: Not Merely Truncation

Even restricting strictly to roots where `attempt1_stop_reason == "stop"` (zero length truncation):
- **`fixed_prompt` (`36/36`):** `a1=20/36 (55.6%)`, **`fin=32/36 (88.9%)`**
- **`dataogre_v4_catalyst` (`29/36`):** `a1=14/29 (48.3%)`, **`fin=18/29 (62.1%)`** (`-26.8 pp` without truncation!)
- **`agonist_v2_catalyst` (`25/36`):** `a1=10/25 (40.0%)`, **`fin=11/25 (44.0%)`** (`-44.9 pp` without truncation!)

Why? Both `data-ogre-04-west-r32-final` and `agonist-v2-raw-inky-r16-s20261223` were trained to **emit structured JSON/task outputs**, not concise prose critiques for a stronger reasoning model. Appending their out-of-distribution notes both (a) distracted `INTELLECT-4-free` into `19%–31%` reasoning-loop truncations and (b) degraded compliance even when generation stopped cleanly (`too_easy_for_shallow_baseline=10`, `insufficient_verified_pairs=12`, `catalyst_id_mismatch=11` on `agonist_v2_catalyst`).

## `MAM-02` 3D Frontier (`U, R, -C`, `10K` Cluster Bootstrap + Exact 6-Project Sign-Flip)

- **Point-global frontier:** `['fixed_prompt']` (**sole winner**).
- **Certified-global frontier:** `['fixed_prompt', 'generic_critique']` (`fixed_prompt` vs `generic_critique` `UNRESOLVED`: `ΔU=+0.028 [-0.083, +0.139]`, `Δ(-C)=+23.8 [-95.6, +114.9]`).
- **`fixed_prompt` vs `agonist_v2_catalyst`:** **`CERTIFIED_DOMINATES`** — `ΔU=+0.528 [+0.333, +0.722]`, `ΔR=+0.528 [+0.333, +0.722]`, `Δ(-C)=+3,514.5 [+2,254.4, +4,707.5]` (`p_boot <0.0001`, sign-flip `0.03125` on all 3 axes).
- **`generic_critique` vs `dataogre_v4_catalyst`:** **`CERTIFIED_DOMINATES`** — `ΔU=+0.250 [0.000, +0.528]`, `ΔR=+0.250 [0.000, +0.528]`, `Δ(-C)=+2,655.6 [+1,112.3, +3,926.0]` (`p_boot=0.0278 / 0.0278 / <0.0001`, sign-flip `0.250 / 0.250 / 0.03125`).
- **`dataogre_v4_catalyst` vs `fixed_prompt`:** **`CANNOT_DOMINATE`** (`Δ(-C)=-2,679.4 [-4,002.1, -1,030.8]`, `p_boot <0.0001`).

*Rounding note:* `<0.0001` denotes `0/10,000` bootstrap draws (rounded, not literal zero); exact 6-project sign-flip floor is `2/64 = 0.03125`.

## Synthesis Across `UCE-02b` + `AGONIST-04` & Next Step

Together, `UCE-02b` and `AGONIST-04` establish a sharp architectural rule for AgonistBench:
- **Works:** structured non-prose roles — `dense_gemma768` retrieval (`+48.3 pp` vs neutral, `+20.0 pp` vs `tfidf`), deterministic rights/active/dedup gating, and **exact independent verifier `reasons`** (`88.9%`, `1.717` v/10K tok).
- **Does NOT work (negative results banked):** inline UCE concept text (`UCE-02b`: dead tie with meaningless filler, `+60%` tokens) and free-form prose advice from compact *executor* LoRAs (`AGONIST-04`: `-28` to `-53 pp`, `2.2x–4.1x` worse verified/10K tok).
- **To validly test a compact South catalyst next:** either (a) keep the catalyst strictly in a **structured anti-clone seed/AST-challenge role** (as in the 100M harvest) rather than prose advice, or (b) train a compact specialist explicitly on **`(verifier_reasons, draft) -> minimal_diff_fix`** critique pairs and re-run this exact `AGONIST-04` harness against `fixed_prompt` (raw verifier `reasons`).

**Receipts & code:** [`agonist_04_preregistration_confirm.json`](./agonist_04_preregistration_confirm.json) · [`agonist_04_dev_pilot_receipt.json`](./agonist_04_dev_pilot_receipt.json) · [`agonist_04_eval_receipt.json`](./agonist_04_eval_receipt.json) · [`agonist_04_frontier.svg`](./agonist_04_frontier.svg)
