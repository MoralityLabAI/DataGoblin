# LSA-WR-01 Scientific Research Report & Experimental Receipts

> **Campaign:** `LSA-WR-01` (PR #137, branch `research/lsa-work-recipe-01`)  
> **Actor:** `claude-fable-5-2` (`effort=medium`, `16,384` initial / `24,576` completion for 2 truncated Round-2 families)  
> **Native LSA Pin:** `MoralityLabAI/LoopedTransformers @ f86175f6a31c4d64f86f773df8e5cd78b70e5684`  
> **Custody:** `research_only` (`training_eligible: false`; all 128 trained CPU models supervised exclusively by independent exact oracles, `teacher_data_included: false`)  
> **Reconciled Spend:** `LSA-WR-01` batches `$6.7642` (`43` requests) | Shared ledger total `$32.0180` / `$129.00` usable (`$96.9820` remaining, `$8.00` reserve intact)  
> **Campaign Receipt SHA-256:** `c2a282663d6ce0ca899ffd28f210cb0578387b6507c4ea916ac1c612bb68ad7e`

---

## Executive Summary

- **Work-Problem Oracle Accuracy:** Fable achieved **80/80** exact answers in Round 1 and **80/80** in Round 2 (**160/160** total across all 16 frozen investigations!).
- **Exact Parameter & Visit Accounting:** `8/8` exact in Round 1 and `8/8` exact in Round 2 (`0` parameter and `0` visit forecast error).
- **Independent CPU 4-Cell Factorial Tournaments:** Completed **128** real PyTorch CPU models (`8` families × `2` rounds × `4` cells `AA/AB/BA/BB` × `2` paired seeds `137`/`163`, zero VRAM, live Aleph untouched).
- **Raw Archive & Incomplete-Response Preservation:** Every provider batch (including earlier input-refused batches and the two `16,384`-token `max_tokens` Round-2 truncations for `dag_peak` and `revocation`) was archived as raw gzipped JSONL bytes BEFORE parsing and reconciled transparently in the shared budget ledger.

---

## Round 1 — 8-Family CPU 4-Cell Factorial Results (`seeds 137, 163`, `steps=100`)

| Family | Schedule `w` | `d` | `K` | `P` (err) | `tw` | Curriculum | Probes | Dev `AA`/`BB` | OOD `AA`/`BB` | Target OOD | OOD ΔArch | OOD ΔRec | OOD Joint |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `pointer` | `(L^2.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.293/0.250` | `0.223/0.160` | `0.156` | `+0.031` | `+0.039` | `+0.062` |
| `modular` | `(L.H)^4` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.191/0.219` | `0.195/0.176` | `0.094` | `+0.016` | `+0.008` | `+0.020` |
| `xor` | `(L.H)^2` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.230/0.219` | `0.223/0.203` | `0.062` | `-0.004` | `+0.043` | `+0.020` |
| `horn` | `(L.H)^3` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.242/0.184` | `0.230/0.133` | `0.938` | `+0.020` | `+0.094` | `+0.098` |
| `dag_peak` | `(L^2.H)^2` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.262/0.254` | `0.254/0.281` | `0.000` | `-0.020` | `-0.031` | `-0.027` |
| `retention` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.262/0.273` | `0.246/0.254` | `0.312` | `+0.016` | `-0.039` | `-0.008` |
| `belief` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.227/0.250` | `0.262/0.301` | `0.844` | `-0.004` | `-0.020` | `-0.039` |
| `revocation` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.234/0.242` | `0.242/0.195` | `0.062` | `+0.004` | `+0.055` | `+0.047` |

---

## Round 2 — Dependent Scientific Revisions & Fresh-Seed Validation Tournaments (`seeds 137, 163`, `steps=100`)

| Family | Schedule `w` | `d` | `K` | `P` (err) | `tw` | Curriculum | Probes | Dev `AA`/`BB` | OOD `AA`/`BB` | Target OOD | OOD ΔArch | OOD ΔRec | OOD Joint |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `pointer` | `(L^2.H)^3` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.238/0.262` | `0.195/0.195` | `0.094` | `+0.047` | `-0.012` | `+0.000` |
| `modular` | `(L.H)^4` | `32` | `2` | `27,552` (`0`) | `0` | `mixed` | `10/10` | `0.230/0.246` | `0.184/0.234` | `0.000` | `-0.016` | `-0.004` | `-0.051` |
| `xor` | `(L.H)^2` | `32` | `2` | `27,552` (`0`) | `1/4` | `mixed` | `10/10` | `0.238/0.277` | `0.289/0.285` | `0.062` | `-0.020` | `-0.023` | `+0.004` |
| `horn` | `(L.H)^3` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.207/0.207` | `0.215/0.242` | `0.469` | `-0.039` | `-0.039` | `-0.027` |
| `dag_peak` | `(L.H)^3` | `64` | `2` | `87,840` (`0`) | `1/4` | `mixed` | `10/10` | `0.270/0.289` | `0.219/0.223` | `0.031` | `+0.035` | `+0.039` | `-0.004` |
| `retention` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `0` | `mixed` | `10/10` | `0.230/0.199` | `0.195/0.180` | `0.188` | `+0.012` | `-0.008` | `+0.016` |
| `belief` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `0` | `mixed` | `10/10` | `0.297/0.266` | `0.238/0.195` | `0.688` | `+0.035` | `+0.027` | `+0.043` |
| `revocation` | `(L.H)^3` | `32` | `2` | `27,552` (`0`) | `1/2` | `mixed` | `10/10` | `0.199/0.238` | `0.188/0.223` | `0.062` | `-0.023` | `-0.027` | `-0.035` |

---

## Complete Reconciled Batch & Raw Archive Ledger (All Preserved Attempts)

| Wave | Batch ID | Records | Stop Reasons | In Tok | Out Tok | Spend USD | Raw Archive SHA-256 |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `wave1_batch` | `msgbatch_01DWf6h3FVLJXTWR293bQX8c` | `8` | `{'refusal': 8}` | `107,898` | `0` | `$0.4316` | `7f1182295f6f6c33...` |
| `horn_r1_v2_batch` | `msgbatch_01YAXRJdcyiwaE82EEN3xnge` | `1` | `{'refusal': 1}` | `16,496` | `0` | `$0.0660` | `ed18457ceaa36293...` |
| `wave1_q_batch` | `msgbatch_01W9RM4iiie74n8jzofieEJy` | `8` | `{'refusal': 8}` | `121,386` | `482` | `$0.4952` | `f4feb335180dc379...` |
| `wave1_v3_batch` | `msgbatch_01B5b5aiJukkM5EaMYCGT7qR` | `8` | `{'refusal': 8}` | `107,530` | `0` | `$0.4301` | `df35be7789b2da8e...` |
| `horn_r1_v4_batch` | `msgbatch_015vCzZfnvEu8g9TAq2VJmgJ` | `1` | `{'end_turn': 1}` | `13,883` | `11,493` | `$0.2854` | `78f8c6aa6f49ca14...` |
| `wave1_v4_remaining7_batch` | `msgbatch_014TcZB5ahqdvVSLUWo6gDFe` | `7` | `{'end_turn': 7}` | `91,130` | `73,611` | `$1.8367` | `183589b2816bad01...` |
| `wave2_r2_batch` | `msgbatch_01VSM3WAWPsei9QCzgWbmSyg` | `8` | `{'end_turn': 6, 'max_tokens': 2}` | `165,154` | `96,489` | `$2.5904` | `ae92191132893026...` |
| `wave2b_r2_24k_batch` | `msgbatch_01U98N1tnPp2jxEnZaVGW6E2` | `2` | `{'end_turn': 2}` | `40,881` | `23,263` | `$0.6288` | `92d9da05ac0fc262...` |

---

## Full Scientific Prints (Round 1 & Round 2, All 8 Families)

## Family: `pointer`

### Round 1 (`w=(L^2.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=30ea805460cd`)

> **Decision Proxy:** Adopt the two-register 9-visit candidate only if both seeds show positive AA-minus-BB macro development deltas exceeding one evaluation quantum and pointer OOD does not regress; otherwise record a null, consistent with prior LSA and LSAD nulls, and keep the baseline.

# LSA-WR-01: a two-register 9-visit looped design, with a near-null forecast

I predict the candidate will be statistically indistinguishable from the baseline at this budget (macro dev 0.25 vs 0.24, OOD 0.20 vs 0.20). The design is chosen so that the comparison is clean and the structural predictions are exact (27,552 parameters, 9 visits). No model has been trained; every accuracy number below is a forecast.

## 1. Three kinds of claims

- **Exact probe solutions** (section 2) are computed by hand from the contracts.
- **Structural guarantees** (section 4) are the parameter count and visit count, which follow from the grammar.
- **Empirical forecasts** (section 6) are uncertain and dominated by class base rates.

## 2. Probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| 20a9… | pointer, depth 3 | 11 → 5 → 1 → 1 | 1 |
| 9389… | modular, depth 5 | x ← 17x+12 mod 19: 3 → 6 → 0 → 12 → 7 → 17 | 17 |
| a292… | xor | 6⊕14⊕6⊕15 = 14⊕15 | 1 |
| 53f3… | horn, depth 3 | {2} → +1 (1←2) → +4 (4←1) → +5 (5←4); goal 5 derived in round 3 | 1 |
| f1df… | dag_peak | see below | 4 |
| e1ba… | retention | all four intervals fit: slot loads 2,2,1,1,2,1 on slots 2–7 against capacities 2,3,1,3,2,1 | 4 |
| fb85… | belief | source 1 says 1 (repeat counted once), source 0 says 0; odds = (5/3)(7)(1/7) = 5/3 > 1 | 1 |
| 6e9a… | revocation | kept values 0, 11, 3: 0⊕11⊕3 | 8 |
| 7fef… | pointer, depth 4 | 6 → 3 → 2 → 8 → 2 | 2 |
| 8b2a… | pointer, depth 5 | 3 → 4 → 4 → 4 → 4 → 4 (4 is a fixed point) | 4 |

**DAG probe.** Edges are 1→0, 1→2, 0→3, 2→3 with weights [2,1,1,1]. Only two topological orders exist.

- Order 1,0,2,3: live weight after each allocation is 1, 3, 4, 4.
- Order 1,2,0,3: live weight after each allocation is 1, 2, 4, 4.

Both peak at 4, because allocation happens before freeing. In either order, node 3 is allocated while nodes 0 and 2 (total weight 3) are still live.

**Interpretation assumptions.** In the belief probe I read each signal as a (source, bit) pair. The answer is the same under the reverse reading because both pairs are symmetric. In the DAG probe I assume a node stays live until its last consumer has been allocated.

## 3. Architecture

In A = (S, Φ, w, ρ, g, σ, π):

- **S** = {x, h, z}, with x immutable.
- **Φ** = {m0, m1}, width d = 32.
- **w** = (L².H)³, i.e. the visit sequence L L H L L H L L H.
- **L** uses m0, reads {x, h, z}, writes h.
- **H** uses m1, reads {x, h, z}, writes z.
- **ρ**: every residual sublayer computes s ← 1·s + ½·U(reads), for both modules.
- **g**: last_k = 9, which is the full gradient.
- **σ** = [2, 5, 8], which are exactly the three H visits. Site 8 is the final readout of z.
- **π**: nothing detached, nothing persistent, no cross-example carry.

In the typed calculus, the network is ⟦w⟧θ = U_{b9} ∘ … ∘ U_{b1}, where each U preserves registers outside its write set (calculus §2).

**Why both symbols read x.** The calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge." A pointer hop v ← next[v] needs the table, which lives in x, at every visit. If H could not read x, only the six L visits could hop, which is fewer than the OOD depth of 8. With x readable everywhere, 9 visits give at least 8 potential hops. This is a necessary capacity condition, not evidence that the hops will be learned.

**Why two modules.** The sharing lattice warns that "Higher in this order means fewer independent blocks, not greater reasoning power" (calculus §3). I take K = 2 as a midpoint. Tying across the three periods gives a depth-homogeneous step, which is the only inductive bias here that plausibly extrapolates from train depths 3–4 to 7–8. Two roles allow a working register h and an answer register z.

**Why β = ½.** Proposition P5 gives convergence only for a c-Lipschitz map with c < 1, and notes that "Standard residual attention blocks with arbitrary weights need not satisfy contraction." Damping does not certify contraction. It is a cheap variance control for nine untrained compositions. LSA v0 "did not observe the predicted residual-scaling boundary transfer", so I assign this choice about zero expected effect.

**Why full gradient and three loss sites.** With only 100 steps, truncating the gradient would discard signal. Loss sites on the z-writes at visit fractions 1/3, 2/3 and 1 let the algorithm-prefix traces be aligned with a period boundary.

### Competing designs considered

- **K = 4, 8-visit non-periodic words.** Rejected. LSAD v1 closed with "zero qualifying architectures" for these, with |mean delta| ≤ 0.005209 against the periodic control.
- **Single-module (L)⁹.** Maximally tied and a strong alternative. It was not chosen only because the readout and work registers would then share one role. I would not be surprised if it tied the candidate.
- **Width 64 (87,840 parameters).** Rejected. 800 training examples cannot use the extra capacity.
- **12 visits.** More hop headroom, but harder optimisation at this step budget.

## 4. Exact accounting

- **Parameters.** P = 326·d + 32 + K·(8d² + 11d). With d = 32 and K = 2: 10,432 + 32 + 2·(8,192 + 352) = **27,552**.
- **Visits.** |(L².H)³| = 3·3 = **9**. This is within the 2–12 limit, and the final visit is H writing the readout z.
- **Baseline.** It has the same K, d and 9 visits, so the comparison is parameter- and application-matched. LSAD credits this matching discipline for its close candidate/control results.

## 5. Training recipe

**Family weights (permille, sum 1000):**

| pointer | modular | horn | revocation | dag_peak | retention | xor | belief |
|---|---|---|---|---|---|---|---|
| 220 | 130 | 130 | 110 | 105 | 105 | 100 | 100 |

- The pointer target gets a moderate upweight. Modular and horn share its iterate-a-map structure, so they are next.
- No family drops below 100, because the headline metric is a macro average over all families.
- **Curriculum: mixed.** Train depths span only {3, 4}, so an easy-then-hard schedule has almost nothing to order in 100 steps.
- **Trace weight: 1/4**, on sites 2 and 5, for the six trace-capable families. DAG and retention are final-only.
- LBF-11's disposition was "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED", so I do not presume auxiliary-loss shaping helps. The weight is kept small so it cannot swamp the final loss.

## 6. Forecasts

The budget is 100 steps at batch 8, about 800 examples across eight families. I expect accuracy to be governed mostly by class priors:

- Binary families (horn, belief): about 0.5–0.6.
- Small-integer families (dag_peak, retention): about 0.3 at dev depth, lower OOD as answers shift upward with instance size.
- 12–19-way families (pointer, modular, xor, revocation): about 0.06–0.12.

This gives macro ≈ 0.24 on dev and ≈ 0.20 OOD.

- **Candidate vs baseline.** I forecast +0.01 on dev and 0.00 OOD, which is inside the noise. With eval_count 16, one item is a large quantum. The HRM-versus-flat study found "no reliable difference; seed variance dominates", with a seed standard deviation of about 18 points, and here there are only two seeds.
- **Pointer OOD: 0.11.** This is slightly above 1/12. Deep iterates concentrate on high-in-degree and cyclic nodes, so a frequency heuristic over the next-table can beat uniform guessing without any real hopping.

## 7. 20M-token plan

This is a planning target only. It is not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | 2 |
| procedural_worlds | 5.0M | intermediate | 2 |
| evalmath_exact | 3.0M | verified_response | 1 |
| owned_lean_checked | 1.5M | intermediate | 2 |
| native_repair | 1.0M | preference | 1 |
| permitted_general_text | 1.5M | next_token | 1 |

- **Work problems** get the largest share because they match the evaluation contract directly. Each answer needs two agreeing independent solvers.
- **Procedural worlds** supply replay-verified prefix traces. These are the supervision most likely to teach a depth-homogeneous step.
- **EvalMath** uses the discovery split only. Its hash-based assignment guarantees "0 overlap across splits". Its retention and scheduling evidence fields (occupancy, peak) support exact verification, and the proposed `online_revocation` generator targets "Recurrent memory width".
- **Lean-checked** material adds kernel-verified structure.
- **Native repair** uses first-invalid-step labels, as in trace_core's repair evidence.
- **General text** is small, so that token embeddings are not purely synthetic.
- **Holdouts** are by depth (5–8), isomorphism class, lineage and document. No protected gold or Fable-derived material is used.

## 8. Failure analysis

- **Underfitting (most likely).** All four cells sit at base rates and the result is a null.
- **Damping slows learning.** β = ½ halves the effective update magnitude, so the candidate could be slightly worse. The first falsifier covers this.
- **Trace loss competes with the final loss.** The partial-prefix targets at sites 2 and 5 differ from the final answer and could pull z toward the wrong class early. The 1/4 weight mitigates this.
- **Pointer upweighting costs macro accuracy.** The other families see fewer samples.
- **Depth extrapolation.** Even with more training, a fixed 9 visits does not guarantee halting at the right hop count for depths 3–8. The depth token must gate the hops, and nothing in 100 steps ensures that.

A null here would be the third clean negative on a loop-design axis at toy scale and should be reported as such.

### Round 2 Dependent Revision (`w=(L^2.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=30ea805460cd`)

> **Decision Proxy:** Keep the frozen two-register 9-visit architecture and change only the recipe. Adopt the candidate only if AA-minus-BB macro development delta is positive by more than one quantum (1/128) on both seeds and pointer OOD does not regress; otherwise record a null and keep the baseline.

# LSA-WR-01: frozen two-register 9-visit design, flatter recipe, near-null forecast

I keep the prior architecture unchanged and alter only the training recipe. I forecast a small, noise-level candidate edge: macro dev 0.28 vs 0.25, OOD 0.21 vs 0.17. No model has been trained for this proposal, so every accuracy figure is a forecast.

## 1. Three kinds of claims

- **Exact probe solutions** (section 2) are computed by hand from the contracts.
- **Structural guarantees** (section 4) are the parameter and visit counts, which follow from the grammar.
- **Empirical forecasts** (section 6) are uncertain and anchored on the two prior seeds.

## 2. Probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| 8710… | pointer, depth 5 | 7 → 9 → 7 → 9 → 7 → 9 (2-cycle) | 9 |
| 32ac… | modular, depth 5 | 6·2+4 = 16 ≡ 2 (mod 7), so 2 is a fixed point | 2 |
| bf37… | xor | 14⊕10⊕14 | 10 |
| 3ad1… | horn, depth 5 | facts {5}; rule 3←5 fires in round 1 | 1 |
| 2c21… | dag_peak | only order is 1, 2, 0; live weight 3, then 3+1 = 4, then 1+1 = 2 | 4 |
| b0bd… | retention | slot 4 has capacity 0, which kills [4,4] and [4,7]; [0,1] fits | 1 |
| 3f03… | belief | odds = (3/5)·3·(1/3) = 3/5 < 1 | 0 |
| b444… | revocation | kept 12, 2, 14: 12⊕2 = 14, 14⊕14 = 0 | 0 |
| 5161… | pointer, depth 4 | 0 → 10 → 4 → 4 → 4 | 4 |
| 4ee8… | pointer, depth 3 | 5 → 8 → 2 → 11 | 11 |

**Interpretation assumptions.**

- **Horn.** I read each rule as [head, body], which matches the token layout (head, then bracketed body). Under the reverse reading no rule fires from fact 5 and the answer would be 0.
- **Belief.** Each signal is read as (source, bit), with repeats counted once. The reverse reading gives the same answer: one source says 1 and one says 0 either way.
- **DAG.** A node stays live until its last consumer is allocated, and allocation precedes freeing.

## 3. Architecture

In A = (S, Φ, w, ρ, g, σ, π):

- **S** = {x, h, z}, with x immutable.
- **Φ** = {m0, m1}, width d = 32.
- **w** = (L².H)³, i.e. the visit sequence L L H L L H L L H.
- **L** uses m0, reads {x, h, z}, writes h.
- **H** uses m1, reads {x, h, z}, writes z, which is the readout.
- **ρ**: every residual sublayer computes s ← 1·s + ½·U(reads), for both modules.
- **g**: last_k = 9, the full gradient.
- **σ** = [2, 5, 8], the three H visits; site 8 is the final readout.
- **π**: nothing detached or persistent, no cross-example carry.

The network is ⟦w⟧θ = U_{b9} ∘ … ∘ U_{b1}, where each U preserves registers outside its write set (calculus §2).

**Why the architecture is unchanged.** The two prior seeds do not separate it from the baseline. The architecture effect at uniform recipe was +0.023 and 0.000 on dev, and −0.008 and +0.070 on OOD. Its structural accounting was confirmed exactly. Changing architecture and recipe together would confound the one axis I can still vary cleanly.

**Why both symbols read x.** The calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge." A hop v ← next[v] needs the table in x at every visit. With x readable everywhere, 9 visits allow at least 8 potential hops, matching OOD depth 8. This is a capacity condition, not evidence that hops are learned.

**Why two modules.** "Higher in this order means fewer independent blocks, not greater reasoning power" (calculus §3). K = 2 tied across three periods gives a depth-homogeneous step. That is the only inductive bias here that could plausibly extrapolate from depths 3–4 to 7–8.

**Why β = ½.** P5 needs a c-Lipschitz map with c < 1, and "Standard residual attention blocks with arbitrary weights need not satisfy contraction." Damping is variance control, not a certificate. LSA v0 "did not observe the predicted residual-scaling boundary transfer", so I assign it about zero expected effect.

**Competing designs considered.**

- **(L².H)⁴, 12 visits.** More hop headroom, but harder to optimise in 100 steps, and it would break comparability with the prior cells.
- **Non-periodic K = 4 words.** Rejected: LSAD v1 closed with "zero qualifying architectures", with |mean delta| ≤ 0.005209.
- **Single-module L⁹.** A plausible tie with the candidate, but it loses the separation between work and answer registers.
- **Width 64.** About 800 training examples cannot use the extra capacity.

## 4. Exact accounting

- **Parameters.** P = 326·d + 32 + K·(8d² + 11d). With d = 32 and K = 2: 10,432 + 32 + 2·8,544 = **27,552**.
- **Visits.** |(L².H)³| = 3·3 = **9**. The final visit is H writing z.
- **Baseline.** Same K, d and visit count, so the comparison is parameter- and application-matched.

## 5. Training recipe

**Family weights (permille, sum 1000):**

| pointer | modular | horn | revocation | xor | belief | dag_peak | retention |
|---|---|---|---|---|---|---|---|
| 170 | 130 | 130 | 120 | 120 | 110 | 110 | 110 |

- **Pointer drops from 220 to 170.** The prior recipe effect flipped sign across seeds: at the candidate, −0.031 and +0.094 on dev. The headline metric is a macro over eight families, so starving seven of them for an unproven target gain is poor value.
- **Modular and horn stay at 130.** They share pointer's iterate-a-map structure.
- **Xor and revocation rise to 120.** They share a running-accumulator structure and are trace-capable.
- **Curriculum: mixed.** Train depths are only {3, 4}, so there is nothing useful to order.
- **Trace weight: 1/4**, at sites 2 and 5, for the six trace-capable families. DAG and retention are final-only.
- LBF-11's disposition was "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED", so I do not presume the auxiliary loss helps. The weight is small so that it cannot swamp the final loss.

## 6. Forecasts

Forecasts are anchored on the prior two-seed actuals and shrunk toward base rates.

| Quantity | Seed 137 | Seed 163 | Forecast |
|---|---|---|---|
| Baseline dev | 0.3125 | 0.1875 | 0.25 |
| Baseline OOD | 0.219 | 0.102 | 0.17 |
| Candidate dev | 0.305 | 0.281 | 0.28 |
| Candidate OOD | 0.203 | 0.242 | 0.21 |
| Candidate pointer OOD | 0.125 | 0.1875 | 0.14 |

- **Noise scale.** The macro quantum is 1/128 and the pointer quantum is 1/16. The baseline alone swung 0.125 between seeds on dev, so the forecast candidate edge of +0.03 to +0.04 is not a claimed effect.
- The HRM-versus-flat study found "no reliable difference; seed variance dominates", and I expect the same here.
- **Pointer OOD** sits between 2/16 and 3/16. That is consistent with a frequency heuristic over high-in-degree nodes rather than real hopping.
- If runs are seed-deterministic, the uniform-recipe cells will reproduce the prior values. New information then comes only from the changed recipe.

## 7. 20M-token plan

This is a planning target only, not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | 2 |
| procedural_worlds | 5.0M | intermediate | 2 |
| evalmath_exact | 3.0M | verified_response | 1 |
| owned_lean_checked | 1.5M | intermediate | 2 |
| native_repair | 1.0M | preference | 1 |
| permitted_general_text | 1.5M | next_token | 1 |

- **Work problems** get the largest share because they match the evaluation contract. Each answer needs two agreeing independent solvers.
- **Procedural worlds** supply replay-verified prefix traces, the supervision most likely to teach a depth-homogeneous step.
- **EvalMath** uses the discovery split only; hash assignment guarantees "0 overlap" across splits.
- **Lean-checked** material adds kernel-verified structure.
- **Native repair** uses first-invalid-step labels, as in trace_core's repair evidence fields.
- **General text** is kept small, so that token embeddings are not purely synthetic.
- **Holdouts** are by depth (5–8), isomorphism class, lineage and document. No protected gold or Fable-derived material is used.

## 8. Failure analysis

- **Underfitting (most likely).** All cells sit at base rates and the result is a null.
- **Damping slows learning.** β = ½ halves the update magnitude; the first accuracy falsifier covers this.
- **Trace loss competes with the final loss.** Prefix targets at sites 2 and 5 differ from the final answer and could pull z toward the wrong class.
- **Flatter weights lower pointer OOD.** Pointer sees about 23% fewer samples than under the prior recipe.
- **Depth extrapolation.** Nine fixed visits do not guarantee halting at the right hop count. The depth token must gate the hops, and 100 steps cannot ensure that.

A null here would be the third clean negative on a loop-design axis at toy scale and should be reported as such.

## Family: `modular`

### Round 1 (`w=(L.H)^4`, `d=32`, `P=27,552`, `probes=10/10`, `alg=050d74919afa`)

> **Decision Proxy:** Before training, I expect all four cells (AA, AB, BA, BB) to land within one evaluation quantum of each other, near class-prior accuracy. The typed two-register design is adopted for interpretability and matched cost, not for a predicted win. Promote only if both seeds show the same positive sign.

# LSA-WR-01: typed two-register loop, (L.H)^4, width 32

## 1. Three kinds of claim

This proposal makes three kinds of claim that should not be confused.

- **Exact probe solutions** (section 2) are computed by hand from the work-problem contracts. One of them rests on a stated reading of the rule format.
- **Structural guarantees** (section 4) are the parameter count and visit count. They follow from the registered formula and the schedule word and do not depend on training.
- **Empirical forecasts** (section 6) are uncertain. My central forecast is no measurable difference between candidate and baseline, in line with the prior null results.

## 2. Exact probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| 10afe4… | pointer | 9 → 7 → 7 → 7 (node 7 is a fixed point) | 7 |
| 9ce88a… | modular | x = 0, b = 0, so x stays 0 | 0 |
| ca9398… | xor | 5 ⊕ 13 = 8; 8 ⊕ 6 = 14 | 14 |
| 2a83e6… | horn | facts {3}; no rule body is contained in {3}, so nothing is ever derived | 0 |
| 5065a3… | dag_peak | node 3 needs 0 and 2 live (1 + 1) plus its own 3; sink 1 run alone costs 3 | 5 |
| 36dcea… | retention | slot 7 has capacity 0, killing [7,7] and [2,7]; [5,6] and [4,6] fit together | 2 |
| 2cadc2… | belief | source 0 counts once; odds = (3/5)·(5/3)² = 5/3 > 1 | 1 |
| c8bcb3… | revocation | kept values 6 ⊕ 15 | 9 |
| 922c55… | modular | 13 → 48 mod 19 = 10 → 39 mod 19 = 1 → 12 | 12 |
| 191333… | modular | 8 → 49 mod 19 = 11 → 64 mod 19 = 7 → 44 mod 19 = 6 | 6 |

**Horn assumption.** I read each rule `[a, [b…]]` as head `a` with body `[b…]`, because a Horn clause has one head and a conjunctive body. Under that reading the only rule mentioning atom 3 in a body is `1 ← 1 ∧ 3`, which needs 1 first, so the answer is 0. If the format were instead body-first, goal 5 would be derived by round 4 and the answer would be 1.

**DAG check.** Any schedule must at some point hold nodes 0 and 2 live while allocating node 3, giving 1 + 1 + 3 = 5. Running sink 1 first (peak 3, released immediately) avoids adding to that, so 5 is both a lower bound and achieved.

## 3. Architecture

State registers are S = {x, h, z}: x is the immutable input, h a workspace, z the answer stream. Following the typed calculus (`docs/lsa_typed_architecture_calculus_v0.md`, §2), each block declares its read and write sets and preserves all other registers. Input re-injection is "an explicit read of the fixed input register".

Two physical modules are used:

- **L (m0)** reads {x, h, z} and writes h. It re-reads the problem and the current answer state to prepare one step of work.
- **H (m1)** reads {h, z} and writes z. It commits the workspace into the answer stream.

The schedule word is w = (L.H)^4, so the composite map is

⟦w⟧ = (U_H ∘ U_L)^4, with each update s ← 1·s + 1·f(reads).

Design choices and their reasons:

- **Eight visits.** Four L/H pairs give one macro-step per unit of training depth 4. OOD depths 7–8 would need two algorithm steps per macro-step, which the model is not guaranteed to learn.
- **Unit residuals.** The closeout report (`reports/checkpoint_lsad_architecture_discovery_v1_closeout.md`) records that LSA v0 "did not observe the predicted residual-scaling boundary transfer". I therefore do not spend a degree of freedom on damping. Proposition P5 also warns that standard residual attention blocks "need not satisfy contraction", so no convergence claim is made.
- **Plain periodic word.** The same report found no replicated dispatch-order benefit for two K4/L8 schedules (|mean delta| ≤ 0.005209). I use the simplest periodic word rather than an exotic one.
- **Full gradient (last_k = 8).** With only 100 steps, truncating gradients would remove signal from m0's early visits. No registers are detached or persistent, and there is no cross-example carry.
- **Loss sites σ = [1, 3, 5, 7].** These are exactly the H visits, where z has just been written. With last_k = 8 the suffix is the whole word, so suffix indices and visit indices coincide. Site 7 is the final readout.

**Competing designs considered.**

1. *Baseline form* (both modules write z, all registers read). This is the control and I expect it to perform about equally.
2. *The illustrative (L^2.H)^2 with β = 1/2 on H.* It has the same parameter count but six visits, and its residual damping is not supported by the LSA v0 null.
3. *Width 48 or 64, or K = 4.* More capacity cannot be used in 800 training examples and slows the CPU run.
4. *Single tied module (K = 1).* Not allowed to differ meaningfully here, and §3 of the calculus notes that higher in the sharing lattice "means fewer independent blocks, not greater reasoning power".

## 4. Parameter and visit accounting (structural)

P = (128 + 160 + 4 + 2 + 32)·d + 32 + K·(8d² + 11d)

With d = 32 and K = 2:

- Embedding and head terms: 326 · 32 = 10,432, plus 32 gives 10,464.
- Per module: 8 · 1024 + 11 · 32 = 8,192 + 352 = 8,544.
- Two modules: 17,088.
- **Total: 27,552 unique parameters.**

The word (L.H)^4 expands to L,H,L,H,L,H,L,H, which is **8 visits**. The final visit is H, which writes the declared readout z. The baseline has the same K, width and visit count, so it also has 27,552 parameters.

## 5. Training recipe

**Family weights (permille):** modular 200, pointer 150, horn 125, retention 125, and 100 each for belief, dag_peak, revocation and xor (sum 1000).

- Modular is the target family and has the largest answer space, so it gets the most exposure.
- Pointer shares the "iterate a map depth times" structure and may share circuitry.
- The shift from uniform is deliberately mild, because the headline metric is a macro average over all eight families.

**Trace weight 1/4.** Intermediate targets are the independently computed algorithm prefixes at visit fractions 1/4, 1/2, 3/4 and 1. For depth-4 training items these are exactly the states after steps 1 to 4. DAG and retention remain final-only, as the rules require. The weight is kept small because the one loss-shaping study in the source context (LBF-11) ended with "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED". I treat the trace loss as cheap and possibly useful, not as a proven lever.

**Curriculum: mixed.** Training depths are only 3 and 4, so an easy-then-hard ordering has almost nothing to order within 100 steps.

## 6. Forecasts (uncertain)

The protocol gives 100 steps at batch size 8, which is 800 examples. I expect every cell to learn little beyond class priors:

- Binary families (horn, belief) should sit near 0.5 to 0.6.
- Small-integer families (dag_peak, retention) around 0.2 to 0.3.
- xor, revocation and pointer near 1/16 to 1/12.
- Modular near 1/p, slightly helped by small-modulus cases.

That gives a macro forecast of about **0.21 dev and 0.19 OOD for both candidate and baseline**, and **0.07 for modular OOD**.

I predict no architecture effect and no recipe effect. The reasons are:

- Two clean nulls on loop-design axes at toy scale (residual scaling and dispatch order) in the closeout report.
- The HRM-versus-flat comparison (`research/lean_cgrt_hrm400/LOCAL_SCALING_RESULTS.md`), where "seed variance dominates" with a seed standard deviation near 18 points and a sign that flips with model size.
- An evaluation count of 16 with only two seeds, which makes the measurement quantum coarse. The closeout report's own lesson was that a single-seed advantage "was selection at the measurement floor".

Differences smaller than about 0.05 should be treated as noise.

## 7. 20M-token curriculum plan

This is a planning target, not evidence that the quota exists. The allocation sums exactly to 20,000,000 unique tokens.

| Lane | Tokens | Objective | Repeat cap |
|---|---:|---|---:|
| independent_work_problems | 8,000,000 | verified_response | 2 |
| procedural_worlds | 5,000,000 | intermediate | 2 |
| evalmath_exact | 3,000,000 | verified_response | 1 |
| owned_lean_checked | 1,500,000 | intermediate | 2 |
| native_repair | 1,500,000 | verified_response | 2 |
| permitted_general_text | 1,000,000 | next_token | 1 |

- **Work problems (40%)** are the in-distribution lane. Each answer is checked by two independently written exact solvers.
- **Procedural worlds (25%)** supply step-level state traces, which is what the trace loss needs at scale.
- **EvalMath exact (15%)** uses only the discovery split. The spec (`gyms/SyntheticFoundry/SYNTHETIC_CURRICULUM_SPEC.md`) defines the split by task-ID hash and guarantees "0 overlap", with exact rational or integer gold.
- **Lean-checked traces and native repair (7.5% each)** add verified multi-step structure and error localisation. The repair lane mirrors the "first violated dependency" evidence fields in `gyms/ProofCompactBench/trace_core.mjs`.
- **General text (5%)** is a small regulariser only.

Holdouts are structural (depths, moduli, lineages, error types), not random. The HRM results show that the original holdouts saturated at about 100% while the mirror holdout did not. No protected gold or Fable-derived material is used.

## 8. Failure analysis

- **H cannot read x.** If h fails to carry the problem forward in early training, z is starved and the candidate could trail the baseline. This is the main risk and is covered by a falsifier.
- **Depth extrapolation.** Eight fixed visits do not adapt to depth, so OOD depths 7–8 are likely to fail on iterative families whatever the cell.
- **Trace misalignment.** For depth-3 items the visit fractions do not fall on whole steps, so prefix targets are approximate there.
- **Modular overweighting.** Extra modular exposure may cost a little accuracy on other families without buying any on modular.
- **Measurement floor.** With 16 evaluation items and two seeds, a real but small effect would be invisible. A null here would not show the axis is flat at larger scale.

### Round 2 Dependent Revision (`w=(L.H)^4`, `d=32`, `P=27,552`, `probes=10/10`, `alg=6984b2f3c36f`)

> **Decision Proxy:** Before training, I expect all four cells to sit within about 0.05 macro accuracy of each other, near class-prior level, as in the prior run. The one architectural change (H now reads x) should close the earlier small dev gap, not create a win. Promote only if both seeds show the same positive sign exceeding 0.05.

# LSA-WR-01 (round 2): typed two-register loop with input-reading H, (L.H)^4, width 32

## 1. Three kinds of claim

- **Exact probe solutions** (section 2) are computed by hand from the work-problem contracts.
- **Structural guarantees** (section 4) are the parameter count and visit count. They follow from the registered formula and the schedule word, not from training.
- **Empirical forecasts** (section 6) are uncertain. The central forecast is again no measurable difference between candidate and baseline.

## 2. Exact probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| 6bd508… | pointer | 3 → 8 → 8 → 8 → 8 (node 8 is a fixed point) | 8 |
| d1d30f… | modular | 0 → 2 → 4 → 6 → 8 mod 7 = 1 | 1 |
| b9dcd6… | xor | 11 ⊕ 8 = 3; 3 ⊕ 8 = 11; 11 ⊕ 2 = 9 | 9 |
| a11524… | horn | {1} → adds 5 → adds 3 → adds 2 in round 3 | 1 |
| 71e094… | dag_peak | node 0 must be allocated while node 1 is live: 3 + 3 | 6 |
| 97b88c… | retention | [0,3] hits capacity 0; [2,5] and [4,7] share slot 5 (capacity 1); [6,6] fits | 2 |
| aca1ac… | belief | odds = (3/5)·(3/5)·(5/3) = 3/5 < 1 | 0 |
| 2e8391… | revocation | kept values 1 ⊕ 0 ⊕ 0 | 1 |
| da83b3… | modular | 25 → 9 → 0 → 24 → 22 → 17 (mod 31) | 17 |
| 439a8e… | modular | 3 → 9 → 10 → 13 → 5 → 15 (mod 17) | 15 |

Notes on the less mechanical ones:

- **Horn.** I read `[a, [b…]]` as head `a` with conjunctive body `[b…]`. The chain 1 ⇒ 5 ⇒ 3 ⇒ 2 then completes in exactly 3 rounds, matching the stated depth. Under the opposite (body-first) reading, rule `[1,[2]]` derives 2 in round 1. The answer is 1 either way.
- **DAG.** Node 2 is an isolated sink (peak 2, released immediately). Any schedule must hold node 1 while allocating node 0, so 6 is both a lower bound and achieved.
- **Belief.** Each source repeats the same bit and counts once. Source 0 says 0 (likelihood ratio 3/5), source 1 says 1 (ratio 5/3), and prior odds are 3/5.
- **Modular (p = 31).** 18·25+24 = 474 ≡ 9; 18·9+24 = 186 ≡ 0; then 24; 18·24+24 = 456 ≡ 22; 18·22+24 = 420 ≡ 17.
- **Modular (p = 17).** The answer is 3⁶ = 729 = 17·42 + 15.

## 3. Architecture

Registers are S = {x, h, z}: x is the immutable input, h a workspace, z the answer stream. Following the typed calculus (`docs/lsa_typed_architecture_calculus_v0.md`, §2), each block declares its read and write sets and "preserves registers outside W_b".

- **L (m0)** reads {x, h, z} and writes h.
- **H (m1)** reads {x, h, z} and writes z.

The word is w = (L.H)^4, so ⟦w⟧ = (U_H ∘ U_L)^4, with every update s ← 1·s + 1·f(reads).

**The one change from the prior frozen proposal is that H now reads x.** The same source says input re-injection is "an explicit read of the fixed input register rather than an invisible extra edge", so this is a declared edge. The reason is the prior result:

- Candidate dev was 0.1875 and 0.1953, against baseline 0.2266 and 0.2109.
- The architecture effect at the uniform recipe was −0.039 on seed 137 and +0.047 on seed 163, so the sign flipped.
- That is not a replicated deficit. Still, the prior failure analysis named "H cannot read x" as the main risk, and removing that bottleneck costs no parameters.

The candidate now differs from the baseline only in that m0 writes a separate workspace h instead of z.

Other choices are unchanged, for the same reasons as before:

- **Unit residuals.** The closeout report says LSA v0 "did not observe the predicted residual-scaling boundary transfer". Proposition P5 notes that standard residual attention blocks "need not satisfy contraction", so I make no convergence claim.
- **Plain periodic word.** LSAD v1 "did not observe a replicated dispatch-order benefit" (|mean delta| ≤ 0.005209 for two K4/L8 schedules).
- **Full gradient (last_k = 8)**, with nothing detached or persistent.
- **Loss sites σ = [1, 3, 5, 7].** These are the H visits, where z has just been written, and site 7 is the final readout. Keeping K, width, visits and sites fixed means the baseline matches the prior run's configuration. I assume its uniform-recipe cell is an approximate replication of the prior baseline.

**Competing designs considered.**

1. *Prior candidate (H reads only h, z).* Rejected because of the starvation risk above.
2. *Illustrative (L^2.H)^2 with β = 1/2.* Its damping is unsupported by the LSA v0 null, and six visits would change the baseline.
3. *Width 48/64 or K = 3–4.* Extra capacity cannot be used in 800 training examples. The calculus (§3) notes that position in the sharing lattice does not mean "greater reasoning power".
4. *Baseline form.* This is the control, and I expect it to perform about equally.

## 4. Parameter and visit accounting (structural)

P = (128 + 160 + 4 + 2 + 32)·d + 32 + K·(8d² + 11d), with d = 32 and K = 2:

- Embedding and head terms: 326 · 32 + 32 = 10,464.
- Per module: 8 · 1024 + 11 · 32 = 8,544, so two modules give 17,088.
- **Total: 27,552 unique parameters.** Read sets do not enter the formula, so adding x to H changes nothing.

(L.H)^4 expands to L,H,L,H,L,H,L,H, which is **8 visits**. The final visit is H, which writes z.

## 5. Training recipe

**Trace weight 0.** The prior recipe used trace weight 1/4 and modular weight 200. Its measured dev effects were:

| Architecture | Seed 137 | Seed 163 |
|---|---:|---:|
| Candidate | 0.000 | −0.0625 |
| Baseline | +0.023 | −0.008 |

- Nothing was positive on both seeds, and the dev interaction was negative on both (−0.023, −0.055).
- This is weak evidence, but it points the same way as LBF-11, the one loss-shaping study in the source context, which ended "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED".
- I therefore drop the intermediate loss instead of repeating an unsupported lever. The nonfinal sites remain registered and are shared with the baseline.

**Family weights (permille, sum 1000):** modular 150, pointer 150, belief 125, dag_peak 125, horn 125, retention 125, revocation 100, xor 100.

- Modular (the target) and pointer share the "iterate a map depth times" structure, so they get a mild tilt.
- The tilt is smaller than last time, because the headline metric is a macro average and modular 200 bought nothing measurable.

**Curriculum: mixed.** Training depths are only 3 and 4, so there is almost nothing to order in 100 steps.

## 6. Forecasts (uncertain)

The measurement is coarse. The prior per-seed values are all multiples of 1/128 (macro) and 1/16 (modular), which fits 16 evaluation items per family across 8 families, with two seeds.

| Quantity | Forecast | Prior actuals (seeds 137, 163) |
|---|---:|---|
| baseline_dev | 0.22 | 0.2266, 0.2109 |
| baseline_ood | 0.18 | 0.1719, 0.1797 |
| candidate_dev | 0.21 | 0.1875, 0.1953 (old candidate) |
| candidate_ood | 0.19 | 0.1953, 0.1953 |
| modular OOD | 0.09 | 0.125, 0.0625 |

- Baseline forecasts are anchored on the prior actuals, since I expect the baseline to be reproduced.
- Candidate dev is placed between the old candidate and the baseline, because the new candidate is structurally closer to the baseline.
- Modular OOD at 0.09 is about 1.5 items of 16, consistent with near-chance guessing helped by small moduli.

I predict no architecture effect and no recipe effect beyond about 0.05. The reasons are:

- The prior run's sign-flipping deltas.
- The two toy-scale nulls in the closeout report, whose lesson was that a single-seed advantage "was selection at the measurement floor".
- The HRM-versus-flat comparison (`research/lean_cgrt_hrm400/LOCAL_SCALING_RESULTS.md`), where "seed variance dominates".

## 7. 20M-token curriculum plan

This is a planning target, not evidence that the quota exists. The allocation sums exactly to 20,000,000 unique tokens.

| Lane | Tokens | Objective | Repeat cap |
|---|---:|---|---:|
| independent_work_problems | 8,000,000 | verified_response | 2 |
| procedural_worlds | 5,000,000 | intermediate | 2 |
| evalmath_exact | 3,000,000 | verified_response | 1 |
| owned_lean_checked | 1,500,000 | intermediate | 2 |
| native_repair | 1,500,000 | verified_response | 2 |
| permitted_general_text | 1,000,000 | next_token | 1 |

- **Work problems (40%)** are the in-distribution lane, with two independent exact solvers per family.
- **Procedural worlds (25%)** carry step-level state traces. I keep intermediate supervision here although I drop it in the 100-step run. The null was measured at 800 examples, and the closeout report says such nulls do "not show that either axis is universally flat".
- **EvalMath exact (15%)** uses only the discovery split. The spec (`gyms/SyntheticFoundry/SYNTHETIC_CURRICULUM_SPEC.md`) defines the split by task-ID hash "guaranteeing 0 overlap", with exact gold.
- **Lean-checked traces and native repair (7.5% each)** add verified multi-step structure and error localisation. The repair lane mirrors the `first_invalid_step` evidence field in `gyms/ProofCompactBench/trace_core.mjs`.
- **General text (5%)** is a small regulariser only.

Holdouts are structural (depths, moduli, lineages, error types), because the HRM results show the original holdouts saturating near 100% while the mirror holdout did not. No protected gold or Fable-derived material is used.

## 8. Failure analysis

- **Workspace unused.** With H reading x directly, the model may ignore h. The candidate would then act like a baseline with half its writes wasted, which could cost a little accuracy.
- **Depth extrapolation.** Eight fixed visits do not adapt to depth, so OOD depths 7–8 are likely to fail on iterative families in every cell.
- **Recipe nearly uniform.** With trace weight 0 and mild reweighting, the recipe contrast is weak by design. A null here says little about trace supervision at scale.
- **Baseline drift.** If the baseline cells do not reproduce the prior values, my anchored forecasts lose their basis. This is covered by a falsifier.
- **Measurement floor.** At 1/128 resolution with two seeds, a real effect under about 0.05 is invisible.

## Family: `xor`

### Round 1 (`w=(L.H)^2`, `d=32`, `P=27,552`, `probes=10/10`, `alg=02dc9495d96c`)

> **Decision Proxy:** Treat the candidate as promoted only if both seeds show a positive candidate-minus-baseline macro dev delta under the same recipe (AA vs BA and AB vs BB) and xor OOD exceeds 1/16 chance in both seeds. Otherwise record a valid null. I expect a null.

# LSA-WR-01: a two-module, four-visit candidate with a forecast of no measurable architecture effect

## 1. Three kinds of claim

- **Exact probe solutions** (section 2) are deterministic computations from the stated contracts.
- **Structural guarantees** (section 4) are the parameter count, visit count and grammar validity. They follow from the rules by arithmetic.
- **Empirical forecasts** (section 6) are uncertain. Nothing has been trained, and the prior evidence points to a null.

## 2. Exact probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| 059485b3… | pointer | 10→9→8→10→9→8 (five applications) | 8 |
| 15f1abed… | modular | x ← x+16 mod 17, i.e. x−1: 11→10→9→8 | 8 |
| 797f0965… | xor | 10⊕8=2, 2⊕12=14 | 14 |
| 3b23b010… | horn | no rule has head 6 and 6 is not a fact | 0 |
| f76e2266… | dag_peak | node 0 (w=1) must be allocated while node 4 (w=3) is live | 4 |
| e040f9f8… | retention | keep [0,0] and one of [5,5]/[5,6] | 2 |
| 146a5d19… | belief | two distinct sources both report 0, prior 1/2 | 0 |
| 81dbe250… | revocation | kept values 2⊕1⊕11 | 8 |
| a13fa964… | xor | 0⊕2⊕13 | 15 |
| edb4c3e9… | xor | 5⊕9=12, ⊕10=6, ⊕13=11, ⊕8=3 | 3 |

Notes on the less mechanical ones:

- **Horn.** I read each rule as `[head, [body]]`, which matches the token layout (head, 91, body…, 92). The derivable set is {5} → {2,4,5} → {0,2,4,5} → {0,1,2,4,5}, and 6 is never reached. Under the reverse reading (premise → conclusions) the answer would be 1; I consider that reading unlikely because a Horn rule has one head.
- **DAG peak.** Nodes 1, 2, 3 are isolated sinks released immediately, with weights at most 3. The lower bound is 3+1=4 because allocation precedes freeing, and the order 1, 2, 3, 4, 0 achieves it.
- **Retention.** Slots 2 and 3 have capacity 0, which kills [2,7] and [2,4]. Slot 5 has capacity 1, so only one of [5,6] and [5,5] survives.
- **Belief.** Signals are (source, bit) pairs. Source 0 repeats bit 0 and counts once. The posterior odds for trait 1 are (1/8)² : (7/8)², so MAP is 0.

## 3. Architecture

In the algebra A=(S,Φ,w,ρ,g,σ,π):

- S = {x, h, z}, Φ = {m0, m1}, width d = 32.
- w = (L.H)², which expands to L, H, L, H.
- L uses m0, reads {x, h, z}, writes h.
- H uses m1, reads {h, z}, writes z, which is the readout.

The update equations for t = 1, 2 are:

- h_t = h_{t−1} + F_{m0}(x, h_{t−1}, z_{t−1})
- z_t = z_{t−1} + ½ · F_{m1}(h_t, z_{t−1})

So ρ is (α, β) = (1, 1) for m0 and (1, ½) for m1. Gradient is full (last_k = 4 covers every visit). Loss sites are σ = [1, 3], the two visits that write z. Nothing is detached or persistent, and there is no cross-example carry.

**Why this shape.**

- **Explicit input read.** The typed calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge" (typed architecture calculus §2). Only L reads x, so z can only reach the input through h. This is the one real structural difference from the baseline, which reads all three registers at every visit.
- **Tying is not a power claim.** With K=2 and L=4 the sharing partition is {0,2},{1,3}. The lattice text warns that "Higher in this order means fewer independent blocks, not greater reasoning power" (§3). I use tying only to keep parameters at 27,552.
- **Damping is not a convergence claim.** β = ½ on the z stream is a mild damping of the readout. Proposition P5 notes "Standard residual attention blocks with arbitrary weights need not satisfy contraction" (§6), so I claim no convergence. LSA v0 "did not observe the predicted residual-scaling boundary transfer" (LSAD v1 closeout), so I expect this knob to be inert.
- **Four visits, full gradient.** Training is 100 steps at batch 8, about 800 examples. Truncating gradients or using long schedules cannot pay off at that budget. Shallow unrolling gives the cleanest gradient path, and the suffix covers the first z-writing site.

**Competing designs considered.**

1. **(L².H)² at six visits, as in the illustration.** Rejected because the extra visits add optimisation depth with no exposure to exploit it.
2. **K=4 non-periodic dispatch words.** Rejected on direct evidence. LSAD v1 closed with "zero qualifying architectures", with |mean delta| ≤ 0.005209 for the two tested K4/L8 schedules.
3. **Width 64.** That costs 20,896 + 2·33,472 = 87,840 parameters for the same 800 examples, with more variance and no expected gain.
4. **Hierarchical multi-clock (HRM-like).** The HRM-versus-flat comparison found "no reliable difference; seed variance dominates" with a seed sd of about 18 points.

## 4. Structural accounting

Parameters:

- P = (128+160+4+2+32)·d + 32 + K·(8d² + 11d)
- Shared part: 326·32 + 32 = 10,464
- Per module: 8·1024 + 11·32 = 8,544, so two modules give 17,088
- **P = 27,552**

Visits: (L.H)² expands to **4** visits.

Grammar checks:

- 4 visits is within 2..12, with 2 symbols and 2 modules.
- Every symbol and module appears.
- Each read set includes its write register.
- The final visit H writes z, the readout.
- σ = [1, 3] lies inside the 4-visit suffix and includes the final site 3.
- Site 1 is non-final, which the nonzero trace weight requires.

The baseline (same K, width, visits, cyclic dispatch, all reads, unit residuals) has the identical parameter count.

## 5. Recipe and 20M-token plan

**Executable recipe.**

- Permille weights: xor 200, revocation 150, pointer 125, modular 125, and 100 each for horn, belief, dag_peak, retention (sum 1000).
- Revocation is upweighted because it is masked XOR and shares the target family's subroutine.
- Curriculum is mixed. An easy-then-hard split would leave about 50 steps per depth.
- Trace weight is 1/4 at site 1, which sits at visit fraction 2/4. For xor the target there is the XOR of the first half of the values. DAG and retention stay final-only as required.
- LBF-11 reports "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED", so I do not presume the auxiliary loss helps. The weight is kept low so it cannot dominate the final-answer signal.

**Scale plan.** This is a planning target, not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---:|---|---:|
| independent_work_problems | 7M | verified_response | 2 |
| procedural_worlds | 5M | intermediate | 2 |
| evalmath_exact | 3M | verified_response | 2 |
| owned_lean_checked | 2M | verified_response | 3 |
| native_repair | 1M | preference | 2 |
| permitted_general_text | 2M | next_token | 1 |

The total is 20,000,000.

- **Ordering.** Depth-graded work problems with exact answers come first. Intermediate supervision is added once final-answer accuracy at train depth leaves the floor. General text stays a small regulariser.
- **Splits.** I follow the EvalMath convention of canonical-hash assignment "guaranteeing **0 overlap** across splits".
- **Holdouts.** Depths 5–8 and structurally disjoint families are held out in every lane.
- **Material.** No protected gold or Fable-derived material is used.

## 6. Forecasts and failure analysis

At about 800 training examples I expect every cell to learn little beyond class marginals. My rough per-family guesses are:

- horn and belief about 0.5 (binary answers)
- dag_peak and retention about 0.2–0.3 (small-integer answers)
- pointer, modular, xor and revocation near chance, 0.06–0.09

That gives a macro dev accuracy of about 0.22. I put OOD at about 0.19 because answer marginals shift with depth, for example retention counts grow with more intervals.

I forecast candidate equal to baseline (0.22 / 0.19) and xor OOD at 0.07 against chance 0.0625. Two priors support this. Both loop-design axes are prior clean negatives at toy scale. The LSAD closeout's lesson is that a single-seed advantage "was selection at the measurement floor". With only two seeds and coarse evaluation quanta, I expect cell differences of a few points to be noise.

**Failure modes.**

- H cannot read x, so any family needing late re-reading of the input depends on h being a sufficient summary. This could make the candidate slightly worse than the baseline.
- The half-depth trace target differs from the final target and may blur the xor marginal.
- Upweighting xor reduces exposure for the binary families, which carry most of the macro score.

The registered falsifiers bound these: a replicated two-seed delta above 0.05 in either direction, or xor OOD at or above 0.20, would overturn this account.

### Round 2 Dependent Revision (`w=(L.H)^2`, `d=32`, `P=27,552`, `probes=10/10`, `alg=7398ebbdd07e`)

> **Decision Proxy:** Promote only if both seeds show a positive candidate-minus-baseline macro dev delta at matched recipe (AA vs BA and AB vs BB) and xor OOD exceeds 1/16 in both seeds. Otherwise record a valid null. I expect a null on architecture and a small, unconfirmed positive recipe effect.

# LSA-WR-01, round 2: a single-factor revision with a forecast of no architecture effect

## 1. Three kinds of claim

- **Exact probe solutions** (section 2) are deterministic computations from the stated contracts. Two of them depend on a reading of the contract, which I flag.
- **Structural guarantees** (section 4) are the parameter count, visit count and grammar validity. They follow from the rules by arithmetic.
- **Empirical forecasts** (section 6) are uncertain. Nothing new has been trained, and the prior round is consistent with a null.

## 2. Exact probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| d7a37e1d… | pointer | 10→6→0→8 (three applications) | 8 |
| 97be71e8… | modular | x ← 4x+1 mod 7: 5→0→1→5→0→1 | 1 |
| a5ad7ef7… | xor | 9⊕9=0, ⊕10=10, ⊕6=12, ⊕9=5 | 5 |
| 83418c8f… | horn | {4} → {4,5} → {2,3,4,5}; goal 2 derived in round 2 | 1 |
| 30c773af… | dag_peak | four isolated nodes of weight 3, each released immediately | 3 |
| d949655b… | retention | keep [1,1], [2,3], [4,6] | 3 |
| cbe67608… | belief | likelihoods tie, prior 2/8 decides | 0 |
| 8365374f… | revocation | all kept: 7⊕6=1, ⊕3=2 | 2 |
| 75feea36… | xor | 9⊕14=7, ⊕4=3 | 3 |
| c9f8b870… | xor | 9⊕6=15, ⊕1=14, ⊕11=5 | 5 |

Notes on the less mechanical ones:

- **Horn.** I read each rule as `[head, [body]]`, matching the token layout (head, 91, body…, 92).
  - Round 1 fires 5←4. Round 2 fires 2←5 and 3←5. Depth 3 is enough.
  - Under the reverse reading (premise → conclusions), nothing fires from fact 4 and the answer would be 0. I consider that unlikely because a Horn rule has one head.
- **DAG peak.** With no edges, every node is a sink and is released on allocation. Live weight never exceeds one node, so the peak is 3.
- **Retention.** The optimum is 3, by elimination:
  - Slot 7 has capacity 0, which kills [3,7].
  - Slot 2 and slot 4 each have capacity 1, so [0,4] conflicts with both [2,3] and [4,6].
  - Dropping [0,4] leaves three feasible intervals. Keeping it allows at most two.
- **Belief.** I take p/8 as the prior for trait 1.
  - The distinct sources are 0 (bit 0) and 1 (bit 1).
  - The likelihood is (3/8)(5/8) under trait 1 and (5/8)(3/8) under trait 0, which are equal.
  - The posterior odds therefore equal the prior odds, 2:6, so MAP is 0.
  - If p/8 were instead the prior for trait 0, the answer would be 1.

## 3. Architecture

In the algebra A=(S,Φ,w,ρ,g,σ,π):

- S = {x, h, z}, Φ = {m0, m1}, width d = 32.
- w = (L.H)², which expands to L, H, L, H.
- L uses m0, reads {x, h, z}, writes h.
- H uses m1, reads {x, h, z}, writes z, which is the readout.

The update equations for t = 1, 2 are:

- h_t = h_{t−1} + F_{m0}(x, h_{t−1}, z_{t−1})
- z_t = z_{t−1} + ½ · F_{m1}(x, h_t, z_{t−1})

Gradient is full (last_k = 4). Loss sites are σ = [1, 3], the two visits that write z. Nothing is detached or persistent.

**What changed from the frozen proposal, and why.** Exactly one thing: H now reads x.

- The prior candidate let only L read x, and I flagged that as a failure mode.
- In the prior round the architecture-at-uniform dev delta was −0.0156 and −0.0078, and OOD was 0 and −0.0078.
- Those are one or two items out of 128, so they are not evidence of harm. They are also the only direction the architecture effect moved.
- The typed calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge" (§2). Adding that read to H is a declared, legal edge.
- It removes the one mechanism by which the candidate could plausibly be worse than the baseline.

Everything else is frozen so the prior cells serve as a single-factor comparison on the same seeds.

**What still differs from the baseline.**

- The candidate writes two streams (h and z) rather than dispatching cyclically to the readout stream.
- The z stream uses β = ½.

I make no power claim for either difference:

- **Tying.** The lattice text warns that "Higher in this order means fewer independent blocks, not greater reasoning power" (§3).
- **Damping.** Proposition P5 notes "Standard residual attention blocks with arbitrary weights need not satisfy contraction" (§6), so β = ½ is not a convergence claim.
- **Prior null.** LSA v0 "did not observe the predicted residual-scaling boundary transfer" (LSAD v1 closeout).

**Competing designs considered.**

1. **Unit residuals everywhere.** This would move the candidate still closer to the baseline. I rejected it because changing two factors at once would spoil the comparison with the prior round.
2. **(L².H)² at six visits.** Rejected. At 100 steps of batch 8 (about 800 examples) extra unrolled depth adds optimisation difficulty with no exposure to exploit it.
3. **K=4 dispatch words.** Rejected on direct evidence. LSAD v1 closed with "zero qualifying architectures", with `|mean delta| <= 0.005209` for the two tested K4/L8 schedules.
4. **Width 64.** That costs 87,840 parameters for the same 800 examples, with more variance and no expected gain.
5. **Hierarchical multi-clock.** The HRM-versus-flat comparison found "no reliable difference; seed variance dominates".

## 4. Structural accounting

Parameters:

- P = (128+160+4+2+32)·d + 32 + K·(8d² + 11d)
- Shared part: 326·32 + 32 = 10,464
- Per module: 8·1024 + 11·32 = 8,544, so two modules give 17,088
- **P = 27,552**

Visits: (L.H)² expands to **4** visits.

Grammar checks:

- 4 visits is within 2..12, with 2 symbols and 2 modules, all used.
- Each read set includes its write register, and only h and z are written.
- The final visit H writes z, the readout.
- σ = [1, 3] lies inside the 4-visit suffix and includes the final site.
- Site 1 is non-final, which the nonzero trace weight requires.

The baseline has the same K, width and visits, so it has the identical parameter count.

## 5. Recipe and 20M-token plan

**Executable recipe.** It is unchanged from the frozen proposal.

- Permille weights: xor 200, revocation 150, pointer 125, modular 125, and 100 each for horn, belief, dag_peak, retention (sum 1000).
- Revocation is upweighted because it is masked XOR and shares the target family's subroutine.
- Curriculum is mixed. An easy-then-hard split would leave about 50 steps per depth.
- Trace weight is 1/4 at site 1, which sits at visit fraction 2/4. DAG and retention stay final-only as required.

**Why keep it.** The prior recipe effect was positive in all eight comparisons:

| Split | At baseline (seed 137, 163) | At candidate (seed 137, 163) |
|---|---|---|
| dev | +0.023, +0.016 | +0.016, +0.031 |
| OOD | +0.031, +0.055 | +0.008, +0.039 |

- This is the only consistent sign in the prior data.
- The eight comparisons share two seeds and the same evaluation items, so they are not independent.
- Each delta is one to seven items out of 128.
- LBF-11 reports "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED" for a different loss manipulation, so the prior for auxiliary-loss effects is weak.

I treat the recipe effect as a hypothesis to replicate, not a finding.

**Scale plan.** This is a planning target, not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---:|---|---:|
| independent_work_problems | 7M | verified_response | 2 |
| procedural_worlds | 5M | intermediate | 2 |
| evalmath_exact | 3M | verified_response | 2 |
| owned_lean_checked | 2M | verified_response | 3 |
| native_repair | 1M | preference | 2 |
| permitted_general_text | 2M | next_token | 1 |

The total is 20,000,000.

- **Ordering.** Depth-graded work problems with exact answers come first. Intermediate supervision is added once train-depth accuracy leaves the floor. General text stays a small regulariser.
- **Splits.** I follow the EvalMath convention of canonical-hash assignment "guaranteeing **0 overlap** across splits".
- **Holdouts.** Depths 5–8 and structurally disjoint families are held out in every lane.
- **Material.** No protected gold or Fable-derived material is used.

## 6. Forecasts and failure analysis

**Calibration from the prior round** (means over the two seeds):

| Quantity | Seed 137 | Seed 163 | Mean |
|---|---:|---:|---:|
| Baseline dev | 0.195 | 0.242 | 0.219 |
| Baseline OOD | 0.172 | 0.234 | 0.203 |
| Candidate dev | 0.195 | 0.266 | 0.230 |
| Candidate OOD | 0.180 | 0.266 | 0.223 |
| Candidate xor OOD | 0.125 | 0.000 | 0.0625 |

The xor OOD mean is exactly chance (1/16).

**Forecasts.**

- **Baseline: 0.22 dev, 0.20 OOD.** The baseline cell is specified identically to last round on the same seeds, so I expect it to roughly repeat.
- **Candidate: 0.23 dev, 0.22 OOD.** The small margin over baseline comes from the recipe, not the architecture.
- **Architecture effect at matched recipe: zero**, within ±0.03.
- **xor OOD: 0.06.** With 16 items per seed this will land on 0, 1 or 2 correct.

**Noise scale.** At accuracy near 0.22 on 128 items, the binomial standard deviation of one cell is about 0.037. Every prior delta sits within about 1.5 of that. The LSAD closeout's lesson applies: a single-seed advantage "was selection at the measurement floor".

**Failure modes.**

- **Uninformative site-1 trace.** H now reads x directly, so the trace loss at site 1 could be satisfied without h carrying anything useful. That would make the intermediate site less informative than intended.
- **Blurred xor marginal.** The half-depth trace target differs from the final target and may blur the xor marginal.
- **Macro dilution.** Upweighting xor reduces exposure for the binary families, which carry most of the macro score.
- **Uninterpretable architecture delta.** If the baseline cell does not reproduce its prior values, run-to-run nondeterminism is larger than I assume, and the architecture delta is uninterpretable at this sample size.

The registered falsifiers bound these outcomes.

## Family: `horn`

### Round 1 (`w=(L.H)^3`, `d=64`, `P=87,840`, `probes=10/10`, `alg=d1104e919de3`)

> **Decision Proxy:** Before training: expect candidate minus baseline macro accuracy within about ±0.03 on dev and OOD, indistinguishable from seed noise at 100 steps and two seeds. Proceed to scale only if both seeds show a positive AA−BB delta and the Horn OOD delta is positive in both.

# LSA-WR-01: two-register alternating loop for Horn closure

## 1. Three kinds of claim

- **Exact probe solutions** (section 2) are computed by hand from the work-problem contracts. One of them (dag_peak) depends on a reading of the contract, flagged there.
- **Structural guarantees** (section 4) are the parameter count and visit count, which follow from the grammar by arithmetic.
- **Empirical forecasts** (section 6) are uncertain. The prior evidence points to a null, and I forecast one.

## 2. Exact probe solutions

| Family (depth) | Derivation | Answer |
|---|---|---|
| pointer (5) | 11 → 2 → 0 → 2 → 0 → 2 | 2 |
| modular (3) | x ← 15x+6 mod 23: 0 → 6 → 96 mod 23 = 4 → 66 mod 23 = 20 | 20 |
| xor (5) | 2⊕6 = 4, ⊕7 = 3, ⊕13 = 14, ⊕11 = 5 | 5 |
| horn (4), goal 5 | Facts {4}. No rule body is contained in {4}: every body with 4 also needs 2, 6 or 3. Closure stays {4}. | 0 |
| horn (3), goal 2 | {4} → +0 (0←4) → +1 (1←0) → +2 (2←1). Goal appears exactly at round 3. | 1 |
| horn (5), goal 4 | {1} → +6 → +3 → +0 → +2 → nothing new. Atom 4 needs 5 or 7, which head no rule. | 0 |
| dag_peak (3) | Node 1 needs nodes 0 (weight 2) and 2 (weight 1). Both are live when node 1 (weight 1) is allocated: 2+1+1. | 4 |
| retention (5) | Slot 6 (capacity 1) is shared by [0,6], [5,6], [4,7], so at most one of them is kept. Add [7,7] and [2,2]. The set {[5,6],[7,7],[2,2]} is feasible. | 3 |
| belief (5) | Two distinct sources, both bit 0. Trait 1: 3·2·2 = 12. Trait 0: 5·6·6 = 180 (common factor 1/512). | 0 |
| revocation (5) | Kept values 5 and 15: 5⊕15 | 10 |

The dag_peak answer assumes "allocate before freeing" means the sink's own weight counts while its inputs are still live. If the sink were not counted, the answer would be 3.

## 3. Architecture

State is X = X_x × X_h × X_z. Register x is the immutable input; h and z have two slots each. Two physical modules share one attention+MLP schema:

- **L = (m0; reads {x,h,z}; writes h)** is a workspace update that re-reads the input.
- **H = (m1; reads {h,z}; writes z)** is the answer-state update.

The schedule word is w = (L.H)^3, so

⟦w⟧ = (U_H ∘ U_L)^3, with each visit computing s ← 1·s + 1·F(reads).

**Why this shape.**

- The typed calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge." Only L reads x, so the rule list stays available at every round while z stays a compact derived-set state.
- Synchronous Horn closure is an iterated map T(S) = S ∪ {head : body ⊆ S}. One L.H pair is the natural unit for one round: L matches bodies against z, and H commits heads.
- Tying over rounds matches the algorithm's stationarity. In the sharing lattice this is a two-class partition of six visits. The calculus warns that "Higher in this order means fewer independent blocks, not greater reasoning power," so I claim no power gain from tying, only parameter economy.
- Three tied rounds cannot literally execute depth 7–8 closure. OOD success would require m0/m1 to compress several rounds per visit, which 100 steps will not teach.

**Conservative choices, driven by prior nulls.**

- **Residuals are unit (α=β=1) for both modules.** The closeout reports that "LSA v0 did not observe the predicted residual-scaling boundary transfer." Scaling β would add a degree of freedom with no supporting evidence.
- **The word is plain alternation.** LSAD v1 found "zero qualifying architectures", with |mean delta| ≤ 0.005209 against the periodic control. I spend no novelty on dispatch order.
- **Gradient is full (last_k = 6).** Proposition P5 gives convergence only for a c<1 contraction, and "Standard residual attention blocks with arbitrary weights need not satisfy contraction." There is no fixed point to justify truncation, and six visits are cheap.
- **Nothing is persistent or detached.** There is no cross-example carry.

The candidate therefore differs from the baseline only in typed routing: separate h and z writes, and H's restricted read set. The baseline has the same K, d and L, writes everything to z, and reads all registers.

**Competing designs considered.**

1. (L^2.H)^2, the HRM-style two-clock word. The Lean scaling report finds "HRM vs flat: no reliable difference; seed variance dominates", with a seed sd of about 18 points and sign flips with size. I rejected it as unsupported.
2. K=4 untied modules at width 32. This has more parameters per round but breaks the stationarity prior, and LSAD's K4/L8 words were null.
3. 12 visits to cover depth 8 literally. This doubles the cost and lengthens the gradient path under a 100-step budget, so I rejected it for optimisation risk.

## 4. Structural guarantees

- **Visits:** (L.H)^3 expands to L,H,L,H,L,H, which is **6** visits. The final visit is H, which writes z, the declared readout.
- **Parameters,** with d = 64 and K = 2:
  - Embedding and head term: (128+160+4+2+32)·64 + 32 = 326·64 + 32 = 20,896.
  - Per module: 8·64² + 11·64 = 32,768 + 704 = 33,472.
  - Total: 20,896 + 2·33,472 = **87,840**.
- **Loss sites:** σ = [1,3,5] are the three z-writing visits. Sites 1 and 3 are non-final, so the non-zero trace weight is legal.

## 5. Training recipe

**Weights (permille):** horn 220, pointer 130, modular 110, xor 110, revocation 110, belief 110, dag_peak 105, retention 105. They sum to 1000.

- Horn is up-weighted as the target family. The tilt is modest because the macro metric weights all eight families equally, and 800 total examples leave little to reallocate.
- Pointer gets a small bonus because it shares Horn's iterate-a-public-map structure.

**Trace weight 1/4 at sites 1 and 3.** Trace-capable families receive the algorithm prefix at visit fractions 1/3 and 2/3, for example the Horn derived set after ⌈depth/3⌉ and ⌈2·depth/3⌉ rounds. DAG and retention stay final-only, as the rules require. The ProofCompactBench evidence fields for these two families (allocation order and peak, occupancy arrays) describe optimisation certificates, not a prefix-iterable state.

I chose 1/4 over 1/2 or 1 because LBF-11 closed as "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED". Auxiliary-loss reshaping at this scale has a null track record, so it should not dominate the final loss.

**Curriculum: mixed.** With 100 steps, an easy-then-hard split would leave about 50 steps per phase. Train depths are only 3–4, so there is little to stage.

## 6. Forecasts

100 steps × batch 8 is 800 examples. I expect every cell to learn mostly family-conditioned answer priors, not algorithms. Rough per-family guesses:

| Family | Guess |
|---|---|
| horn | ≈0.5 |
| belief | ≈0.6 |
| retention | ≈0.3 |
| dag_peak | ≈0.2 |
| pointer | ≈0.1 |
| xor, revocation, modular | ≈0.06 each |

These average to about 0.24. I discount this for incomplete convergence.

| Cell | Dev | OOD |
|---|---|---|
| Baseline | 0.21 | 0.19 |
| Candidate | 0.22 | 0.20 |

- **Candidate Horn OOD: 0.52.** This is near the majority rate. The label base rate may also shift at depths 7–8, which could push accuracy below 0.5.
- **The +0.01 candidate edge is not a confident claim.** With a small eval set and two seeds, the measurement quantum exceeds it. The LSAD closeout warns that a "single-seed advantage was selection at the measurement floor."
- **Effects I expect to be within noise:** the architecture main effect (AA/AB vs BA/BB), the recipe main effect, and their interaction.

## 7. 20M-token plan

This is a planning target only. It is not evidence that the quota exists.

| Lane | Tokens | Objective | Purpose |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | Core exact families |
| procedural_worlds | 5.0M | intermediate | Step-state traces where closure/iteration prefixes exist |
| evalmath_exact | 3.0M | verified_response | Discovery split only |
| owned_lean_checked | 1.5M | intermediate | Kernel-checked proof traces |
| native_repair | 1.5M | verified_response | Schedule repair |
| permitted_general_text | 1.0M | next_token | Token-statistics regulariser |

- The EvalMath lane relies on that corpus's sha256 assignment "guaranteeing **0 overlap** across splits" and on its dual-gold design.
- Holdouts follow the spec's pattern of "hold out horizon n+1 and unseen rules", applied here as depths 5–8 and isomorphism classes.
- Repeat caps are at most 2, to limit memorisation.
- No protected gold or Fable-derived material is used.

The 20M order is easy to hard within lanes, but mixed across families. I do not presume a curriculum win; this ordering is a hypothesis to test at scale, where the closeout suggests the "next discriminating study" belongs.

## 8. Failure analysis

- **Under-training (most likely).** All four cells sit at prior-matching and show no separable effects.
- **Depth mismatch.** Three rounds are fewer than depths 5–8. Horn instances whose goal appears late will be missed. Probe 2 (goal at exactly round 3) illustrates this sensitivity.
- **Trace interference.** Intermediate targets at fixed visit fractions may conflict with the final target when depth is not divisible by 3.
- **Restricted H read set.** z sees x only through h, which could slow early learning relative to the baseline's all-register reads. This is a plausible way for the candidate to lose.
- **Horn base-rate shift at OOD depths.** Accuracy could move for reasons unrelated to reasoning.

### Round 2 Dependent Revision (`w=(L.H)^3`, `d=64`, `P=87,840`, `probes=10/10`, `alg=d1104e919de3`)

> **Decision Proxy:** Before training: expect AA minus BB macro accuracy of about +0.05 on dev and +0.08 on OOD, carried by the recipe, with the architecture contrast at uniform recipe within ±0.06 and sign-unstable. Proceed to scale only if the recipe contrast is positive on OOD at both architectures in both seeds; treat Horn OOD near 0.9 as a base-rate effect until a label-balanced check says otherwise.

# LSA-WR-01: replication of the two-register alternating loop with a re-calibrated forecast

## 1. Three kinds of claim

- **Exact probe solutions** (section 2) are computed by hand from the work-problem contracts. One (dag_peak) depends on a reading of the contract, flagged there.
- **Structural guarantees** (section 4) are the parameter and visit counts, which follow from the grammar by arithmetic. The prior run instantiated the same design with zero error on both.
- **Empirical forecasts** (section 6) are uncertain. They are now anchored on two prior seeds rather than on first principles, and no model was trained for this proposal.

## 2. Exact probe solutions

| Family (depth) | Derivation | Answer |
|---|---|---|
| pointer (3) | next[9] = 9, so 9 → 9 → 9 → 9 | 9 |
| modular (4) | x ← 15x+14 mod 29: 21 → 329 mod 29 = 10 → 164 mod 29 = 19 → 299 mod 29 = 9 → 149 mod 29 = 4 | 4 |
| xor (3) | 13⊕14 = 3, 3⊕5 = 6 | 6 |
| horn (3), goal 3 | {4} → +0 (0←4) → +5 (5←0) → +3 (3←5). Goal appears exactly at round 3. | 1 |
| dag_peak (5) | Node 0 needs nodes 1, 2, 4 (weights 1, 1, 3) all live when it is allocated (weight 2): 5+2 = 7. The order 3, 2, 4, 1, 0 never exceeds 7. | 7 |
| retention (4) | Slot 4 has capacity 1 and is shared by [4,6] and [4,5], so at most 3 are kept. {[4,5],[6,7],[6,6]} loads slots 4–7 with 1,1,2,1 against capacities 1,2,2,3. | 3 |
| belief (4) | Two distinct sources, one saying 1 and one saying 0. Trait 1: 2·6·2 = 24. Trait 0: 6·2·6 = 72. | 0 |
| revocation (4) | Kept values 6 and 8: 6⊕8 | 14 |
| horn (3), goal 4 | {5} → +0 → +2, +3 → +4 (4←3). Goal appears at round 3. | 1 |
| horn (5), goal 4 | Rule 4←7 fires in round 1 from fact 7. | 1 |

Two reading notes:

- **dag_peak.** I read "allocate before freeing" as counting a node's own weight while its inputs are still live. If the final node were not counted, the answer would be 5.
- **belief.** The answer is the same whether each signal pair is read as (source, bit) or (bit, source): either way there are two sources that disagree, and the prior 2/8 decides.

## 3. Architecture

State is X = X_x × X_h × X_z. Register x is the immutable input; h and z have two slots each. Two physical modules share one attention+MLP schema:

- **L = (m0; reads {x,h,z}; writes h)** is a workspace update that re-reads the input.
- **H = (m1; reads {h,z}; writes z)** is the answer-state update.

The schedule word is w = (L.H)^3, so

⟦w⟧ = (U_H ∘ U_L)^3, with each visit computing s ← 1·s + 1·F(reads).

This is the previously frozen design, unchanged. I keep it for three reasons.

**The architecture contrast was not resolved by the prior run.** At uniform recipe the candidate-minus-baseline delta was −0.031 and +0.0625 on dev, and +0.008 and +0.031 on OOD. The dev sign flips between seeds. With 128 evaluation items per split the quantum is 1/128 ≈ 0.0078, so these are differences of one to eight items. This matches the LSAD closeout: "A1's single-seed advantage was selection at the measurement floor." I have no evidence that would justify a different word, width or residual.

**Changing the architecture now would confound the one effect that did replicate.** The recipe contrast was positive in all eight seed × split × architecture cells (section 5). Holding the architecture fixed lets this run test that effect again.

**The original structural reasons still hold.**

- The calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge." Only L reads x, so the rule list stays available every round while z holds a compact derived-set state.
- Synchronous Horn closure iterates T(S) = S ∪ {head : body ⊆ S}. One L.H pair is the natural unit for one round.
- Tying over rounds matches the algorithm's stationarity. I claim no power gain from it: "Higher in this order means fewer independent blocks, not greater reasoning power."

**Conservative settings, driven by prior nulls.**

- **Unit residuals (α=β=1).** "LSA v0 did not observe the predicted residual-scaling boundary transfer."
- **Plain alternation.** LSAD v1 closed "with zero qualifying architectures", with |mean delta| ≤ 0.005209 against the periodic control.
- **Full gradient (last_k = 6).** Proposition P5 needs a c<1 contraction, and "Standard residual attention blocks with arbitrary weights need not satisfy contraction." Nothing justifies truncation.
- **No persistent or detached registers.** There is no cross-example carry.

**Competing designs considered.**

1. **(L^2.H)^2, the two-clock word.** The Lean scaling report finds "HRM vs flat: no reliable difference; seed variance dominates", with a seed sd of about 18 points. Rejected as unsupported.
2. **Twelve visits, to cover depth 8 literally.** This doubles cost and lengthens the gradient path inside a 100-step budget. The prior Horn OOD result (section 6) also suggests OOD accuracy at this budget is not limited by round count.
3. **Width 32 or 48.** This would change both arms' capacity and discard the prior baseline calibration for no evidenced gain.

## 4. Structural guarantees

- **Visits:** (L.H)^3 expands to L,H,L,H,L,H, which is **6** visits. The final visit is H, which writes z, the declared readout.
- **Parameters,** with d = 64 and K = 2:
  - Embedding and head term: (128+160+4+2+32)·64 + 32 = 326·64 + 32 = 20,896.
  - Per module: 8·64² + 11·64 = 32,768 + 704 = 33,472.
  - Total: 20,896 + 2·33,472 = **87,840**.
- **Loss sites:** σ = [1,3,5] are the three z-writing visits. Sites 1 and 3 are non-final, so the non-zero trace weight is legal.

## 5. Training recipe

**Weights (permille):** horn 220, pointer 130, modular 110, xor 110, revocation 110, belief 110, dag_peak 105, retention 105. They sum to 1000. **Trace weight 1/4** at sites 1 and 3, **mixed** curriculum.

This is also unchanged. The prior recipe contrasts were:

| Contrast | Seed 137 dev | Seed 163 dev | Seed 137 OOD | Seed 163 OOD |
|---|---|---|---|---|
| Recipe at baseline architecture | +0.055 | +0.023 | +0.078 | +0.109 |
| Recipe at candidate architecture | +0.070 | +0.016 | +0.086 | +0.070 |

All eight are positive, and the OOD effects are 9 to 14 items. That is more than I forecast, and it is the only replicated signal available.

Three limits on what it shows:

- **Tilt and trace are confounded.** The recipe changes both the Horn up-weighting and the intermediate loss, and I cannot attribute the gain to either. LBF-11 closed as "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED", so the trace term is the less likely source, but that is a prior, not a measurement.
- **Part of the gain may come from Horn alone.** A family moving from near chance to 15/16 contributes about 0.05 to the macro score by itself.
- **Two seeds are few.** A third and fourth seed would be worth more than a new recipe.

Trace-capable families receive the algorithm prefix at visit fractions 1/3 and 2/3. DAG and retention stay final-only as required. Their ProofCompactBench evidence fields ("allocation_weights (array in submitted execution order), peak" and "occupancy (array in time order), retained_count, reloads") describe optimisation certificates, not a prefix-iterable state.

I keep the mixed curriculum because 100 steps over train depths 3–4 leave nothing to stage.

## 6. Forecasts

The prior forecast missed in one place: Horn OOD was predicted at 0.52 and measured at 0.9375 in both seeds. The other errors were at most 0.065.

**My reading of the Horn miss is an inference, not an observation.** The interaction terms were only +0.008 and −0.039, so 100 steps probably did not teach three tied rounds to execute depth 7–8 closure. More likely the label base rate shifts with depth: after seven or eight synchronous rounds the derived set is near saturation, so most goals are derived and "answer 1" is nearly always right. All three Horn probes here have answer 1, which is weak supporting evidence. If so, 0.9375 measures a learned prior, not reasoning.

| Quantity | Prior seed 137 | Prior seed 163 | Forecast |
|---|---|---|---|
| Baseline dev | 0.195 | 0.172 | 0.19 |
| Baseline OOD | 0.141 | 0.125 | 0.14 |
| Candidate dev | 0.234 | 0.250 | 0.24 |
| Candidate OOD | 0.234 | 0.227 | 0.22 |
| Candidate Horn OOD | 0.9375 | 0.9375 | 0.90 |

- Forecasts sit at or slightly inside the prior means, allowing for regression if evaluation instances are redrawn.
- Horn OOD is shaded down from 15/16 for the same reason. With 16 items, one item is 0.0625.
- The candidate-minus-baseline gap is a forecast about the recipe. I expect the architecture contrast at uniform recipe to stay within about ±0.06 with unstable sign.

## 7. 20M-token plan

This is a planning target only, not evidence that the quota exists.

| Lane | Tokens | Objective | Purpose |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | Core exact families |
| procedural_worlds | 5.0M | intermediate | Step-state traces where iteration prefixes exist |
| evalmath_exact | 3.0M | verified_response | Discovery split only |
| owned_lean_checked | 1.5M | intermediate | Kernel-checked proof traces |
| native_repair | 1.5M | verified_response | Schedule repair |
| permitted_general_text | 1.0M | next_token | Token-statistics regulariser |

- The lanes sum to exactly 20,000,000 unique tokens, with repeat caps of at most 2.
- The EvalMath lane relies on that corpus's sha256 assignment "guaranteeing **0 overlap** across splits".
- Holdouts follow the spec's pattern, "hold out horizon n+1 and unseen rules", applied as depths 5–8 and isomorphism classes.
- The one change from the prior plan is a per-depth label base-rate report for binary families in the first lane. It follows from the Horn finding: without it, a scaled model's Horn accuracy cannot be separated from a constant predictor.
- No protected gold or Fable-derived material is used.
- Ordering is easy to hard within lanes and mixed across families. I do not presume a curriculum win; the closeout places the "next discriminating study" at "scale transfer", and this ordering is a hypothesis for that study.

## 8. Failure analysis

- **Recipe effect fails to replicate.** If instances are redrawn, the +0.02 to +0.11 contrasts could shrink toward zero. This is the most informative way to be wrong, and the first falsifier covers it.
- **Horn base-rate inference is wrong.** If OOD Horn labels are balanced, 0.9375 reflects something else and my 0.90 forecast has no sound basis.
- **Depth mismatch.** Three rounds are fewer than depths 5–8. Two Horn probes here have the goal appearing exactly at the final round, the case a truncated closure misses.
- **Trace interference.** Intermediate targets at fixed visit fractions may conflict with the final target when depth is not divisible by 3.
- **Restricted H read set.** z sees x only through h, which could slow early learning. The seed-137 dev architecture delta of −0.031 is consistent with this, and equally with noise.
- **Under-training.** All cells remain near family-conditioned priors, so any macro difference reflects prior-matching, not algorithm learning.

## Family: `dag_peak`

### Round 1 (`w=(L^2.H)^2`, `d=64`, `P=87,840`, `probes=10/10`, `alg=1245681cf79d`)

> **Decision Proxy:** Promote only if the candidate architecture with the candidate recipe (cell AA) beats the baseline architecture with the uniform recipe (cell BB) on macro dev accuracy in both seeds by more than one evaluation quantum, with dag_peak OOD not below the baseline. Otherwise record a valid null, consistent with the LSAD v1 and LSA v0 negatives.

# LSA-WR-01: a two-stream 6-visit loop, a DAG-weighted recipe, and a forecast of a near-null effect

## 1. Epistemic status

This answer has three kinds of claims, and they should not be confused.

- **Exact probe solutions.** Computed by hand from the work-problem contracts (Section 2). One reading of the `dag_peak` contract is assumed and stated.
- **Structural guarantees.** Parameter count, visit count and grammar validity follow from the stated formula and schedule word (Section 4).
- **Empirical forecasts.** The accuracy numbers are uncertain guesses made before any training. I expect the candidate and baseline to be nearly indistinguishable.

## 2. Exact probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| 113b… | pointer | 2 → 6 → 3 → 2 | 2 |
| dcf8… | modular | x ← 6x+3 mod 7 from 6: 4, 6, 4, 6, 4 | 4 |
| 99ed… | xor | 14⊕5=11, ⊕13=6, ⊕5=3, ⊕14=13 | 13 |
| 440e… | horn | {5} → +2 (2←5) → +3 (3←2) → +1 (1←3); goal 1 derived in round 3 | 1 |
| b57c… | dag_peak | edge 1→2: node 1 (weight 3) is live while node 2 (weight 2) is allocated, 3+2=5; isolated sinks peak at 3 | 5 |
| 0a78… | retention | [5,6] and [6,7] share slot 6 (capacity 1), keep one; [2,4] and [7,7] fit | 3 |
| 4a44… | belief | prior 1/2; source 1 is repeated and counts once; two distinct sources say 1 at reliability 7/8 | 1 |
| 9498… | revocation | kept values 1 and 0 (8 is revoked): 1⊕0 | 1 |
| ca9e… | dag_peak | three isolated sinks; peak is the largest weight | 3 |
| a23f… | dag_peak | edge 0→1: 2+2=4; other nodes ≤2 | 4 |

**Assumed `dag_peak` semantics.** A node's allocation stays live until its last consumer has been allocated ("allocate before freeing"). A node with no consumers is released immediately after allocation. If the contract means something else, the three `dag_peak` answers could change.

The belief probe is read as (source id, bit) pairs. The other order would give source 1 the bits 1, 1, 0, which contradicts "repeat exactly the same bit".

## 3. Architecture

The state is X = X_x × X_h × X_z, with x immutable and h, z writable. This follows the typed-block semantics in `lsa_typed_architecture_calculus_v0.md` §2. There are two physical modules and two symbols:

- **L** = m0, reads {x, h, z}, writes h.
- **H** = m1, reads {x, h, z}, writes z.

The schedule word is w = (L².H)², which expands to L L H L L H. Each visit applies

  s ← α·s + β·U_θ(reads),

with (α, β) = (1, 1) for m0 and (1, 1/2) for m1.

**Sharing pattern.** In the partition lattice of §3, visits {0, 1, 3, 4} share m0 and visits {2, 5} share m1. The source notes that a coarser partition "means fewer independent blocks, not greater reasoning power", so I claim no capacity advantage from tying.

**Read sets.** Both symbols read x. The calculus treats input re-injection as "an explicit read of the fixed input register". With only 100 optimizer steps, a short gradient path from each loss site to the embeddings matters more than forcing abstraction through h.

**Residuals.** The half-strength update on z is a mild damping of the answer register. It is not a convergence claim. Proposition P5 requires a global Lipschitz constant below 1, and the source says standard residual attention blocks "need not satisfy contraction". LSA v0 also "did not observe the predicted residual-scaling boundary transfer", so I expect this choice to be roughly neutral.

**Gradient and loss sites.** last_k = 6 gives full backpropagation through all visits. Truncation would only remove signal in a 100-step run. Loss sites are σ = [2, 5]:

- Site 5 is the final readout.
- Site 2 is the first H visit. It is the only earlier point where z has been written, and it sits at visit fraction 1/2. Trace-capable families are supervised there with the half-way algorithm prefix.

No register is detached or persistent, and nothing is carried across examples.

**Competing designs considered.**

- **(L.H)³.** Same cost, but it gives z three writes and h only three refinements. I preferred two L visits per H so that each trace site follows two computation steps.
- **K=4, 8 visits with a non-periodic word.** This is the design LSAD v1 tested. Neither schedule met its two-positive-seed bar, with |mean delta| ≤ 0.0052. I see no reason to repeat it at a smaller scale.
- **12 visits, to match OOD depth 8.** A 100-step run cannot learn a per-step iterated algorithm, so extra visits would add optimisation difficulty without benefit.
- **Width 32.** Cheaper, but width 64 is still under 90k parameters and trivial on CPU within the 1200-second budget.

## 4. Structural accounting

Parameters, with d = 64 and K = 2:

- Shared part: (128+160+4+2+32)·d + 32 = 326·64 + 32 = 20,896.
- Per module: 8d² + 11d = 32,768 + 704 = 33,472.
- Two modules: 66,944.
- **Total P = 87,840.**

Visits: (L².H)² expands to 3 × 2 = **6**.

Grammar checks: two modules and two symbols are all used, each read set includes its write register, and the final visit H writes the declared readout z. Loss sites 2 and 5 lie in the 6-visit suffix. The nonzero trace weight has a nonfinal site (2).

## 5. Training recipe

| Family | Permille |
|---|---|
| dag_peak | 220 |
| retention | 120 |
| belief, horn, modular, pointer, revocation, xor | 110 each |

The weights sum to 1000.

- **Target upweighting.** `dag_peak` is the target family and gets no trace supervision, so it receives extra final-answer examples. `retention` is also final-only and gets a small bump.
- **Curriculum: mixed.** Train depths are only 3 and 4, and 100 steps is too short for a staged schedule to complete.
- **Trace weight 1/4.** The six trace families get a small auxiliary loss at site 2. I kept it low because LBF-11 reported "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED" for loss-shaping variants. I do not presume the trace loss helps.

## 6. The 20M-token plan

This is a planning target, not evidence that the data exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | 2 |
| procedural_worlds | 5.0M | intermediate | 2 |
| evalmath_exact | 3.0M | verified_response | 2 |
| owned_lean_checked | 1.5M | intermediate | 1 |
| native_repair | 1.5M | verified_response | 2 |
| permitted_general_text | 1.0M | next_token | 1 |

The lanes sum to exactly 20,000,000 unique tokens.

- **Verified answers dominate.** The task is exact-answer classification, so 12.5M tokens are verified responses. Each is checked by two independent solvers, following the "dual independent gold" practice in the SyntheticFoundry spec.
- **Intermediate lanes.** 6.5M tokens carry replay-checked step traces, which feed the trace site.
- **Repair lane.** It reuses the scheduling/repair evidence fields from `trace_core.mjs` (allocation weights, peak, first invalid step). These are the closest existing material to `dag_peak`.
- **Holdouts.** Depths 5–8 and isomorphism classes of evaluation graphs are held out everywhere. EvalMath uses only its hash-assigned discovery split.
- **Exclusions.** No protected gold or Fable-derived material is used.

## 7. Forecasts and their basis

Training sees 100 steps × batch 8 = 800 examples across eight families. I expect models to learn little beyond answer priors.

| Family type | Expected accuracy |
|---|---|
| Binary (horn, belief) | about 0.5 |
| Small-range counts (retention, dag_peak) | 0.2–0.3 |
| Nibble and residue families (xor, revocation, modular, pointer) | 0.06–0.15 |

These average to roughly 0.23–0.24 macro on dev.

| Quantity | Forecast |
|---|---|
| Baseline dev | 0.23 |
| Baseline OOD | 0.19 |
| Candidate dev | 0.24 |
| Candidate OOD | 0.20 |
| Candidate dag_peak OOD | 0.15 |

- **OOD drop.** Answer distributions shift with depth, so OOD is forecast about 0.04 lower.
- **Target family.** `dag_peak` OOD is forecast below its dev level because peaks grow with node count at depths 7–8. A prior learned at depths 3–4 will often be too low.
- **Candidate vs baseline.** The +0.01 edge is within noise. Both prior loop-design studies were null. The HRM-vs-flat comparison found "no reliable difference; seed variance dominates", with seed standard deviation near 18 points. With two seeds and 16 evaluation items, a sign flip between seeds is quite possible.

## 8. Failure analysis

- **Most likely outcome: no separable difference among the four cells.** This would be a valid null, not a failure of the instrument.
- **Trace loss hurts.** If the half-way prefix target conflicts with the final target on z, trace families could score lower than with final-only loss.
- **Upweighting costs macro accuracy.** Giving `dag_peak` 220 permille takes examples from six other families, which could lower macro accuracy slightly while helping the target.
- **Damped H slows learning.** β = 1/2 halves the update to the readout register, which could slow early learning in a 100-step run.
- **Depth extrapolation is not expected.** Six visits with tied modules do not implement eight algorithm steps, and nothing here should be read as a claim that recurrence generalises in depth.

### Round 2 Dependent Revision (`w=(L.H)^3`, `d=64`, `P=87,840`, `probes=10/10`, `alg=7ec685972c13`)

> **Decision Proxy:** Promote only if cell AA beats cell BB on macro dev accuracy in both seeds (137, 163) by more than one evaluation quantum (1/128) and macro OOD is not lower in either seed. Otherwise record a valid null, the expected outcome given the prior eight cells, LSAD v1 and LSA v0.

# LSA-WR-01, round 2: a three-site two-stream loop, a near-uniform recipe, and a forecast of another null

## 1. Three kinds of claim

- **Exact probe solutions** (Section 2) are computed by hand from the contracts. The `dag_peak` answers rest on one stated reading of the contract.
- **Structural guarantees** (Section 4) are the parameter count, visit count and grammar validity, which follow from the formula and the schedule word.
- **Empirical forecasts** (Section 6) are uncertain. They are anchored on the prior eight cells, and I expect no separable candidate effect.

## 2. Exact probe solutions

| Probe | Family | Working | Answer |
|---|---|---|---|
| a52d… | pointer | 8 → 3 → 8 → 3 → 8 (four applications) | 8 |
| 8b52… | modular | x ← 9x+9 mod 11 from 0: 9, 90 mod 11 = 2, 27 mod 11 = 5 | 5 |
| 631d… | xor | 0⊕10 = 10, ⊕2 = 8, ⊕15 = 7 | 7 |
| d7e5… | horn | {5} → {5, 0} via 0←5; 3 needs {0,6} or {4}, and 4 needs {1,3} or {2}; closure stops at {0,5} | 0 |
| dcf9… | dag_peak | isolated node 1 costs 3; node 0 (2) live while node 2 (1) is allocated = 3 | 3 |
| 6fa3… | retention | every interval covers a zero-capacity slot (slots 2, 4, 5, 6 or 7) | 0 |
| cb77… | belief | prior 4/8; source 1 says 1, source 0 says 0 (repeat counts once); equal reliability 5/8 cancels; tie → 0 | 0 |
| fcfe… | revocation | kept values 10 and 12: 10⊕12 | 6 |
| 84f2… | dag_peak | order 3, 2, 0, 1: 3 → 3+1 = 4 → 3+1 = 4 → 1+2 = 3 | 4 |
| 6833… | dag_peak | node 3 needs 0, 1, 2, 4 all live: 1+3+3+1+3 | 11 |

**`dag_peak` reading.** I assume a node stays live until its last consumer has been allocated ("allocate before freeing"), and a node with no consumers is released right after allocation.

- For 84f2…, any consumer of node 3 costs at least 3+1 = 4, so 4 is optimal.
- For 6833…, 11 is both the lower bound and the total weight.

**Other readings.** The horn answer is 0 whether rule pairs are read as (head, body) or (body, heads). The belief answer is 0 under either ordering of the signal pairs.

## 3. What the prior eight cells say

The frozen proposal was (L².H)², with a half-strength z update and `dag_peak` at 220 permille. Its results:

| Contrast | Seed 137 | Seed 163 |
|---|---|---|
| Architecture at uniform recipe, dev | 0.000 | −0.023 |
| Architecture at uniform recipe, OOD | +0.008 | −0.047 |
| Joint delta (AA−BB), dev | 0.000 | +0.016 |
| Joint delta (AA−BB), OOD | −0.008 | −0.047 |
| Candidate `dag_peak` OOD | 0.000 | 0.000 |

- **No replicated effect.** No architecture contrast was positive in both seeds. The recipe effect was non-negative on dev and non-positive on OOD in all four contrasts.
- **Consistent with earlier nulls.** LSAD v1 found "|mean delta| <= 0.005209" for dispatch order. Its closeout notes that LSA v0 "did not observe the predicted residual-scaling boundary transfer".
- **Target family at zero.** `dag_peak` OOD was 0/16 in both seeds, against my forecast of 0.15. My explanation is label-support shift, not a learning failure. Probe 6833… at depth 5 already has peak 11, while depth 3–4 instances give peaks around 3–5. A classifier trained for 800 examples puts almost no mass on classes it never saw. Upweighting cannot fix that.

## 4. Architecture and accounting

The state is X = X_x × X_h × X_z with x immutable, following the typed-block semantics of `lsa_typed_architecture_calculus_v0.md` §2.

- **L** = m0, reads {x, h, z}, writes h.
- **H** = m1, reads {x, h, z}, writes z.
- **Schedule word:** w = (L.H)³, which expands to L H L H L H.
- **Update rule:** s ← α·s + β·U_θ(reads), with (α, β) = (1, 1) for both modules.
- **Gradient:** last_k = 6, full backpropagation.
- **Loss sites:** σ = [1, 3, 5], which are exactly the three writes to z.

**Changes from the frozen proposal, each tied to evidence.**

- **Unit residuals.** The damped H update was a residual-scaling bet. LSA v0 was null on that axis and the prior run showed no gain. Proposition P5 needs a global Lipschitz constant below 1, and the source says standard residual attention blocks "need not satisfy contraction", so β = 1/2 certified nothing. Dropping it removes one confound against the baseline.
- **(L.H)³ instead of (L².H)².** This gives three z writes, so trace prefixes align at visit fractions 1/3, 2/3 and 1 instead of one site at 1/2. It tests denser supervision, not dispatch order. LSAD v1 advises moving to "a new algebraic axis rather than additional same-scale words".
- **Both symbols still read x.** The calculus treats re-injection as "an explicit read of the fixed input register". Short gradient paths matter in 100 steps.

**Sharing.** Visits {0, 2, 4} use m0 and visits {1, 3, 5} use m1. The source says a coarser partition means "fewer independent blocks, not greater reasoning power", so I claim no capacity gain from tying.

**Competing designs.**

- **Keep (L².H)² unchanged.** This would only re-measure a null.
- **Width 48 (53,600 parameters).** Rejected because K = 2, d = 64 and 6 visits keep the baseline cell the same shape as the prior one, which is what lets me anchor on it.
- **K = 4 or 12 visits.** Neither K = 4 schedule replicated in LSAD v1. A 100-step run cannot learn a per-step algorithm that extra visits would exploit.

**Parameters (d = 64, K = 2).**

- Shared: 326·64 + 32 = 20,896.
- Per module: 8·64² + 11·64 = 33,472.
- **Total: 20,896 + 2·33,472 = 87,840.**

**Visits:** (L.H)³ expands to 2 × 3 = **6**.

**Grammar checks.** Both modules and both symbols appear. Each read set contains its write register. The final visit H writes the readout z. Sites 1 and 3 are nonfinal, as the nonzero trace weight requires.

## 5. Training recipe

| Family | Permille |
|---|---|
| dag_peak | 130 |
| retention | 120 |
| belief, horn, modular, pointer, revocation, xor | 125 each |

The weights sum to 1000. Curriculum is mixed and trace weight is 1/4.

- **Near-uniform weights.** The 220-permille upweight bought nothing on the target, and the recipe's OOD effect was never positive. With weights close to uniform, the recipe contrast (AA vs AB) is now essentially "trace loss on or off".
- **Mixed curriculum.** Training depths are only 3 and 4, and 100 steps is too short for a staged schedule.
- **Trace weight stays at 1/4.** LBF-11 reported "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED" for loss-shaping variants. I do not presume the trace loss helps.

## 6. Forecasts

Training sees 800 examples. I expect models to learn answer priors and little else.

| Quantity | Forecast | Basis |
|---|---|---|
| Baseline dev | 0.254 | mean of prior baseline cells (0.273, 0.234) |
| Baseline OOD | 0.281 | mean of prior baseline cells (0.273, 0.289) |
| Candidate dev | 0.258 | baseline plus a within-noise edge |
| Candidate OOD | 0.262 | prior candidates trailed baseline on OOD in both seeds |
| Candidate `dag_peak` OOD | 0.02 | prior 0/16 twice; label-support shift |

- **Baseline anchor.** The baseline has the same K, width, visit count and seeds as before, so I forecast the prior means. This assumes the instance stream and baseline behaviour are effectively unchanged, which I cannot verify.
- **Candidate versus baseline.** The dev edge of +0.004 is below one evaluation quantum (1/128 ≈ 0.0078). I am forecasting a null.
- **Seed noise.** The HRM-versus-flat study found "no reliable difference; seed variance dominates". With two seeds and 16 items per family, sign flips are likely.

## 7. The 20M-token plan

This is a planning target, not evidence that the data exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---|---|---|
| independent_work_problems | 8.5M | verified_response | 2 |
| procedural_worlds | 4.5M | intermediate | 2 |
| evalmath_exact | 3.0M | verified_response | 2 |
| native_repair | 2.0M | verified_response | 2 |
| owned_lean_checked | 1.0M | intermediate | 1 |
| permitted_general_text | 1.0M | next_token | 1 |

The lanes sum to exactly 20,000,000 unique tokens.

- **Verified answers dominate (13.5M).** The task is exact-answer classification. Each item is checked by two independent solvers, following the "Dual Independent Gold" column of the SyntheticFoundry spec.
- **Label-range coverage.** This is the one change driven by the 0/16 result. The work-problem lane should vary weights at training depths so that answer classes span 0..31 without touching the held-out depths 5–8.
- **Repair lane raised to 2.0M.** Its `trace_core.mjs` evidence fields (allocation weights, peak, first invalid step) are the closest existing material to `dag_peak`.
- **Intermediate lanes (5.5M).** These carry replay-checked traces.
- **Holdouts and exclusions.** EvalMath uses only its hash-assigned discovery split. No protected gold or Fable-derived material is used.

## 8. Failure analysis

- **Most likely outcome: a third null.** AA−BB within ±1/128 or sign-flipping across seeds. That would be a valid result.
- **Three trace sites could hurt.** A z register trained to emit prefixes at visits 1 and 3 may be pulled away from the final answer. Trace families would then score lower in AA than in AB.
- **OOD deficit may persist.** The candidate trailed the baseline on OOD in both prior seeds, and I have no mechanism that should reverse this.
- **Target family stays near zero.** Nothing in the CPU-scale recipe can supply unseen answer classes. A score of 2/16 or more would falsify my explanation.
- **Depth extrapolation is not claimed.** Six tied visits do not implement eight algorithm steps.

## Family: `retention`

### Round 1 (`w=(L.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=ea362b059973`)

> **Decision Proxy:** Promote the candidate only if both seeds (137, 163) show AA above BA on OOD macro accuracy by more than one evaluation quantum and retention OOD does not regress; otherwise record a valid null, the expected outcome given the prior dispatch-order and residual-scaling nulls.

# LSA-WR-01: architecture, recipe and forecasts

No model has been trained. This document separates three kinds of claim: exact probe solutions, structural guarantees, and uncertain empirical forecasts.

## 1. Exact probe solutions

These are computed by hand from the work-problem contracts.

| Probe | Family | Derivation | Answer |
|---|---|---|---|
| 6a38… | pointer | 8→11→0→4→2→4 (five applications) | **4** |
| dfca… | modular | x ← 15x+7 mod 19: 12→16→0→7→17 | **17** |
| f7f4… | xor | 4⊕5=1, ⊕8=9, ⊕5=12, ⊕2=14 | **14** |
| 920d… | horn | Round 1 from {3}: derive 1 (1←3) and 4 (4←3). Round 2: derive 0 (0←1). Goal reached within 3 rounds. | **1** |
| 38c2… | dag_peak | Node 3 needs 2 and 4 live plus itself: 1+3+2=6 is a lower bound. Order 2,0,4,1,3 has live peaks 1,4,4,6,6. | **6** |
| ac4b… | retention | Slots 2 and 4 have capacity 0, which kills [2,2], [0,5] and [4,6]. Only [7,7] survives. | **1** |
| 118c… | belief | Sources deduplicate to one 0-signal and one 1-signal, which cancel (5/8·3/8 on both sides). Prior 6/8 decides. | **1** |
| 30e0… | revocation | Only the value 10 has keep=1. | **10** |
| f7b5… | retention | [2,7] crosses capacity-0 slot 2. The two [6,7] intervals share capacity 1, so keep one. [3,3] and [3,5] fit (slot 3 capacity 2). | **3** |
| 971b… | retention | Slot 6 has capacity 0, which kills [1,6], [6,7] and [6,6]. Keep [7,7] and [0,2]. | **2** |

Two interpretation assumptions apply:

- **Horn:** I read each rule as `[head, body]`. The token layout (head, 91, body…, 92) and the multi-atom list in `[4,[3,4]]` support this.
- **Belief:** I take p/8 as P(trait=1).

## 2. Architecture

The registers are S = {x, h, z}, with x immutable. There are two physical modules, K = 2, at width d = 32. The schedule word is

w = (L·H)³, with ⟦w⟧ = (U_H ∘ U_L)³, giving 6 expanded visits.

- **L** uses m0, reads {x,h,z} and writes h.
- **H** uses m1, reads {x,h,z} and writes z.
- The final visit is H, which writes the readout z.
- Each write is s ← α·s + β·F(reads), with α = 1 and β = 1/2 for both modules.

**Why both symbols read x.** The typed calculus says "An input re-injection is an explicit read of the fixed input register rather than an invisible extra edge" (typed calculus §2). Retention and dag_peak are constraint problems, not iterated maps. Every refinement step must re-consult capacities and intervals, so the readout stream should not see the input only through h.

**Why (L·H)³ and not a more exotic word.** LSAD v1 closed with "zero qualifying architectures", and its dispatch-order deltas were bounded by |mean delta| ≤ 0.005209. The close-out explicitly calls this "a second clean negative on a proposed loop-design degree of freedom at toy scale". I therefore do not bet on word shape. I use the simplest balanced two-clock alternation. Its three z-writes fall at visits 1, 3 and 5, which are exactly the loss sites σ = [1,3,5]. Every supervised site is therefore a real readout state, and trace prefixes align to visit fractions 1/3, 2/3 and 1.

**Why β = 1/2.** Standard residual attention blocks "need not satisfy contraction" (P5). Damping does not certify convergence. It is a cheap variance control on six tied applications during a 100-step run. LSA v0 "did not observe the predicted residual-scaling boundary transfer", so I expect roughly zero effect from this choice.

**Why full gradient (last_k = 6, nothing detached or persistent).** With only 800 training examples, truncating the gradient discards scarce signal. The HRM-vs-flat results say recurrent depth is "needed in training".

**Competing designs considered.**

- **Single tied module, K = 1, m0¹²:** highest on the sharing lattice, but "higher in this order means fewer independent blocks, not greater reasoning power", and 12 visits doubles CPU cost.
- **K = 4, L = 8 words:** these are exactly the class that returned nulls.
- **Width 64 (87,840 parameters):** unlikely to matter in 100 steps, and slower.
- **Hierarchical L²·H:** HRM vs flat showed "no reliable difference; seed variance dominates" (seed sd about 18 points).

## 3. Parameter and visit accounting (structural guarantees)

P = 326·d + 32 + K·(8d² + 11d)

- Embedding and head terms: 326·32 + 32 = 10,464.
- Per-module term: 8·1024 + 352 = 8,544, times 2 modules = 17,088.
- **Total: P = 27,552.**

Visits: |(L·H)³| = **6**.

The parameter count matches the illustrative contract because P depends only on (d, K). The word, read sets, residuals and loss sites differ from the illustration. The baseline has the same K, d, visits and loss sites, with cyclic dispatch into z, unit residuals and full gradient.

## 4. Training recipe

**Weights.** Retention gets 195‰ and the other seven families get 115‰ each (7·115 + 195 = 1000).

- Retention is the target family and gets no trace supervision, so extra exposure is the only lever available for it.
- I keep the other families at 115 or above so the macro score is not sacrificed.

**Curriculum: mixed.** Train depths are only {3,4}. An easy-then-hard split over 100 steps would give each phase about 50 steps, which is too few to matter.

**Trace weight: 1/4.** Trace loss is applied at sites 1 and 3 for the six trace-capable families, using independently computed algorithm prefixes. Final-only loss applies to dag_peak and retention.

- The weight is kept low because LBF-11 reports "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED": auxiliary loss shaping has a prior null here.
- I include it because iterated-map families (pointer, modular, xor) have a natural state per step, and the cost is small.

## 5. Accuracy forecasts (uncertain)

The budget is 100 steps at batch 8, about 800 examples for a 27.5k-parameter model. The model will not learn the algorithms. It should mostly learn family-conditional answer priors from the family token. My per-family guesses are:

| Family | Guessed accuracy |
|---|---|
| horn | ≈ 0.5 |
| belief | ≈ 0.5 |
| retention | ≈ 0.3 dev |
| dag_peak | ≈ 0.2 |
| pointer | ≈ 0.1 |
| revocation | ≈ 0.1 |
| modular | ≈ 0.07 |
| xor | ≈ 0.07 |

This gives a macro score of about 0.22 on dev. OOD is lower, about 0.19, because answer distributions shift with depth. Retention is the clearest case: with 7 or 8 intervals the optimum is often 3 to 5, while training at depths 3 and 4 concentrates mass on 0 to 3. I therefore forecast retention OOD at only 0.16, even with upweighting.

| Forecast | Value |
|---|---|
| Baseline dev | 0.22 |
| Baseline OOD | 0.19 |
| Candidate dev | 0.225 |
| Candidate OOD | 0.195 |
| Candidate retention OOD | 0.16 |

The candidate-minus-baseline difference is +0.005, which is inside seed noise. With 16 evaluation items per cell and two seeds, per-cell standard error is several points. My honest expectation is a null on the architecture axis and a small, uncertain recipe effect on retention. Uncertainty on each forecast is roughly ±0.06.

## 6. 20M-token curriculum plan (prospective only)

This is a planning target, not evidence that the quota exists. No protected gold or Fable-derived material is used.

| Lane | Tokens | Objective | Repeat cap |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | 2 |
| procedural_worlds | 4.0M | intermediate | 2 |
| evalmath_exact | 3.0M | verified_response | 2 |
| owned_lean_checked | 2.0M | verified_response | 1 |
| native_repair | 1.5M | intermediate | 2 |
| permitted_general_text | 1.5M | next_token | 1 |

The lanes sum to exactly 20,000,000 tokens. The justification for each lane is:

- **Independent work problems (40%):** the bulk goes to exactly verified problems with depth holdouts, since depth extrapolation is the measured quantity.
- **Procedural worlds:** these supply replay-verified intermediate states, which is the scaled analogue of the trace loss.
- **EvalMath:** uses only the hash-assigned discovery split ("`int(task_id[:8], 16) % 5 == 0`" marks development, which is never trained on). All its answers are exact, with "zero floating-point tolerances".
- **Native repair:** targets scheduling and retention evidence fields ("occupancy… retained_count", "first_invalid_step"), which are the families that lack traces here.
- **Lean-checked data:** capped at one repeat because the original holdouts saturate at 100 while the mirror holdout does not. Memorisation is the main risk.
- **General text:** a small regulariser.

## 7. Failure analysis

- **Under-training dominates.** All four cells may be indistinguishable. That would be a valid null consistent with LSAD v1 and LSA v0, not evidence against scale transfer.
- **Retention prior shift.** Upweighting teaches the depth-3/4 answer prior more sharply, which could hurt OOD. This is covered by the second falsifier in the metadata.
- **Trace interference.** Intermediate targets at z may conflict with the final label at sites 1 and 3 for final-only families.
- **Damping.** β = 1/2 halves the effective update magnitude and may slow learning in 100 steps.
- **Measurement floor.** LSAD's lesson was that a single-seed advantage "was selection at the measurement floor". Any claim therefore requires both seeds to agree.

### Round 2 Dependent Revision (`w=(L.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=9633d77dd473`)

> **Decision Proxy:** Promote only if AA exceeds BA on OOD macro accuracy by more than one evaluation quantum (1/128) in both seeds 137 and 163, and retention OOD in AA is not below BB. Otherwise record a valid null, which is the expected outcome given the prior dispatch-order, residual-scaling and first-round nulls.

# LSA-WR-01, round 2: architecture, recipe and forecasts

No model has been trained for this proposal. Claims fall into three kinds: exact probe solutions (§1), structural guarantees (§3), and uncertain empirical forecasts (§5).

## 1. Exact probe solutions

These are computed by hand from the work-problem contracts.

| Probe | Family | Derivation | Answer |
|---|---|---|---|
| 7b9c… | pointer | 11→10→2→0 (three applications) | **0** |
| 6184… | modular | x ← 3x+4 mod 7: 1→0→4→2 | **2** |
| f24d… | xor | 7⊕14=9, ⊕11=2, ⊕3=1, ⊕13=12 | **12** |
| d847… | horn | From {6}: round 1 adds 5, round 2 adds 4, round 3 adds 0, round 4 adds 1, round 5 adds 2 and 7. Goal 2 arrives exactly at round 5. | **1** |
| d2a3… | dag_peak | Node 2 needs node 1 live while it allocates: 3+3=6 is a lower bound. Order 0,1,2 has live peaks 3,3,6 (node 0 is a sink and is released at once). | **6** |
| dee6… | retention | Slots 0, 5 and 7 have capacity 0, which kills [0,6], [5,7] and [0,5]. Only [2,3] survives. | **1** |
| 0cec… | belief | Sources deduplicate to source 0 and source 1, both reporting 1. Prior is 4/8, so two 7/8-reliable 1-signals decide. | **1** |
| 3eee… | revocation | Kept values are 14, 2, 4: 14⊕2=12, ⊕4=8. | **8** |
| 75b5… | retention | [7,7] sits on capacity-0 slot 7. [1,3] and [3,6] both need slot 3, which has capacity 1, so keep one. | **1** |
| c735… | retention | All five would put 3 intervals on slots 5 and 6 (capacity 2). Dropping [1,7] makes the other four feasible. | **4** |

Two interpretation assumptions apply:

- **Horn:** each rule is `[head, body]`. The token layout (head, 91, body…, 92) supports this.
- **Belief:** each signal is `[source_id, bit]`. The other reading would have source 1 reporting both 0 and 1, which the contract forbids. I take p/8 as P(trait=1); here the prior is 4/8, so that choice does not affect the answer.

## 2. Architecture

The registers are S = {x, h, z}, with x immutable. There are K = 2 physical modules at width d = 32. The schedule word is

w = (L·H)³, with ⟦w⟧ = (U_H ∘ U_L)³, giving 6 expanded visits.

- **L** uses m0, reads {x,h,z} and writes h.
- **H** uses m1, reads {x,h,z} and writes z.
- Each write is s ← α·s + β·F(reads), with α = β = 1 for both modules.
- Gradient is full (last_k = 6), with nothing detached or persistent.
- Loss sites are σ = [1,3,5], which are exactly the three z-writes. The final visit is H, writing the readout z.

**What changed from round 1, and why.** Round 1 used the same word with β = 1/2 and found no architecture effect. Architecture-at-uniform was +0.031 and 0.000 on OOD, and 0.000 and −0.016 on dev, all within about four evaluation quanta. This round removes the damping, so the candidate differs from the baseline in exactly one factor: half the visits write a scratch register h instead of the readout stream.

- **Damping is dropped** because P5 says standard residual attention blocks "need not satisfy contraction", so β = 1/2 certified nothing. LSA v0 also "did not observe the predicted residual-scaling boundary transfer". In a 100-step run, halving the update size is more likely to slow learning than to help.
- **Both symbols still read x.** The calculus treats re-injection as "an explicit read of the fixed input register rather than an invisible extra edge". Retention and dag_peak are constraint problems that must re-consult capacities at every step.
- **Loss sites are unchanged**, so the baseline is the same object as in round 1 and its measured accuracy carries over as calibration.

**Competing designs considered.**

- **Other schedule words (L²·H, K = 4 words):** LSAD v1 closed with "zero qualifying architectures" and |mean delta| ≤ 0.005209 on dispatch order. HRM vs flat showed "no reliable difference; seed variance dominates".
- **Single tied module (K = 1):** it sits at the top of the sharing lattice, but "higher in this order means fewer independent blocks, not greater reasoning power". The baseline would also be K = 1, so the contrast would not test sharing.
- **Width 64 (87,840 parameters):** the baseline matches width, so it cannot separate the cells, and it would discard the round-1 calibration.
- **Truncated gradient:** with about 800 training examples, discarding gradient signal is unattractive. Recurrent depth is reported as "needed in training".

## 3. Parameter and visit accounting (structural guarantees)

P = 326·d + 32 + K·(8d² + 11d)

- Embedding and head terms: 326·32 + 32 = 10,464.
- Per-module term: 8·1024 + 352 = 8,544, times 2 modules = 17,088.
- **Total: P = 27,552.**

Visits: |(L·H)³| = **6**. Round 1 instantiated the same (d, K, word) and matched both numbers with zero error.

## 4. Training recipe

**Weights.** Retention gets 160‰ and the other seven families get 120‰ each (7·120 + 160 = 1000).

**Trace weight: 0.** Round 1 used trace weight 1/4 together with a 195‰ retention weight. The recipe effect was non-positive in six of eight contrasts, with a worst case of −0.086 on OOD at baseline for seed 163. That is weak evidence, but it points the same way as LBF-11's "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED". I therefore remove the trace loss.

**Milder retention upweight.** Retention has no trace supervision, so exposure is the only lever for the target family. Round 1 could not separate the upweight from the trace loss. This round tests the upweight alone, at a smaller size so the other seven families lose little.

**Curriculum: mixed.** Train depths are only {3,4}. An easy-then-hard split would give each phase about 50 steps, which is too few to matter.

## 5. Accuracy forecasts (uncertain)

Round 1 showed my forecasts were too low by 0.02 to 0.08 on macro scores and by 0.15 on retention OOD. I now anchor on the measured values instead of on per-family guesses.

| Quantity | Round-1 actual (seed 137, seed 163) | Forecast |
|---|---|---|
| Baseline dev | 0.266, 0.281 | 0.27 |
| Baseline OOD | 0.234, 0.273 | 0.25 |
| Candidate dev | 0.250, 0.273 | 0.268 |
| Candidate OOD | 0.227, 0.266 | 0.25 |
| Candidate retention OOD | 0.3125, 0.3125 | 0.31 |

- The budget is 100 steps at batch 8. I expect the model to learn mostly family-conditional answer priors, not the algorithms.
- I forecast no architecture effect and no recipe effect. Round-1 deltas are multiples of 1/128, so I take that as the evaluation quantum. Seed-to-seed spread in round 1 was about 0.02 to 0.04.
- Retention OOD has a quantum of 1/16 if it is scored on 16 items. A plausible range is 3/16 to 7/16.
- Uncertainty on each macro forecast is roughly ±0.04.

## 6. 20M-token curriculum plan (prospective only)

This is a planning target, not evidence that the quota exists. No protected gold or Fable-derived material is used.

| Lane | Tokens | Objective | Repeat cap |
|---|---|---|---|
| independent_work_problems | 8.0M | verified_response | 2 |
| procedural_worlds | 3.5M | intermediate | 2 |
| evalmath_exact | 3.0M | verified_response | 2 |
| native_repair | 2.0M | intermediate | 2 |
| owned_lean_checked | 2.0M | verified_response | 1 |
| permitted_general_text | 1.5M | next_token | 1 |

The lanes sum to exactly 20,000,000 tokens.

- **Independent work problems (40%):** exactly verified problems with depth holdouts, since depth extrapolation is the measured quantity.
- **Procedural worlds:** replay-verified intermediate states. I trimmed this by 0.5M from round 1 because intermediate supervision has not shown a benefit here; the toy evidence is too weak to justify a larger cut.
- **EvalMath:** discovery split only ("`int(task_id[:8], 16) % 5 == 0`" marks development, which is never trained on). All answers are exact, with "zero floating-point tolerances".
- **Native repair (raised to 2.0M):** its evidence fields ("occupancy… retained_count", "first_invalid_step") supply structured supervision for the retention and scheduling families, which have no traces in the toy protocol.
- **Lean-checked data:** capped at one repeat because the original holdouts saturate at 100 while the mirror holdout does not. Memorisation is the main risk.
- **General text:** a small regulariser.

## 7. Failure analysis

- **Under-training dominates.** All four cells may be indistinguishable. That would be a third null alongside LSAD v1 and LSA v0, and it says nothing about scale transfer.
- **Unit residuals may be less stable.** Six undamped tied applications could raise variance across seeds. If so, AA and AB would be noisier than BA and BB without a mean shift.
- **Retention prior shift.** Upweighting sharpens the depth-3/4 answer prior, while OOD optima at depths 7 and 8 are often larger. The upweight could therefore hurt retention OOD.
- **Non-final loss sites under zero trace weight.** I assume sites 1 and 3 behave as in round 1's uniform cells. If the harness treats them differently, the baseline calibration weakens.
- **Measurement floor.** LSAD's lesson was that a single-seed advantage "was selection at the measurement floor". Any claim requires both seeds to agree.

## Family: `belief`

### Round 1 (`w=(L.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=fd705fda84c0`)

> **Decision Proxy:** Adopt the candidate only if cell AA beats BB on macro dev accuracy with the same sign on both seeds (137 and 163) and by more than one evaluation item per family. Otherwise record a null, consistent with the earlier dispatch-order and residual-scaling nulls, and keep the baseline.

# LSA-WR-01: a two-register alternating loop with prefix supervision

The claims below have three different statuses, kept apart throughout:

- **Exact:** the ten probe answers, derived by hand from the contracts.
- **Structural:** parameter count and visit count, which follow from the grammar.
- **Uncertain:** every accuracy forecast. These are low-confidence guesses near majority-class rates.

## 1. Exact probe solutions

Tokens encode value+1, which fixes the field order in the two ambiguous families (horn rules and belief signals).

| Probe | Family | Derivation | Answer |
|---|---|---|---|
| 604853a4… | pointer | start 7, next[7]=7, a fixed point for all 5 steps | 7 |
| b1258375… | modular | x ← x+5 mod 13: 4 → 9 → 1 → 6 | 6 |
| 5899e715… | xor | 4⊕1=5, ⊕14=11, ⊕9=2, ⊕10=8 | 8 |
| 40638db8… | horn | rules are head ← body; {5} → +0 (0←5) → +1 (1←0) → +2 (2←1); goal 2 derived in round 3 | 1 |
| 061efb23… | dag_peak | only edge is 1→3; node 3 must allocate 3 while node 1's 3 is live, so peak ≥ 6; running the isolated sinks separately achieves 6 | 6 |
| c5063fb4… | retention | [1,6] crosses slot 6 (capacity 0) and is infeasible; the other four are pairwise disjoint and within capacity | 4 |
| 4157b8d7… | belief | sources {0:0, 1:1} after de-duplication; likelihoods cancel; prior 5/8 > 3/8 | 1 |
| ad961ff6… | revocation | kept values 2⊕15⊕8⊕14 = 11 | 11 |
| 6e025dd4… | belief | sources {1:0, 0:0}; trait 1: 3·1·1=3 vs trait 0: 5·7·7=245 | 0 |
| d21ad6c3… | belief | sources {1:1, 0:1}; trait 1: 2·6·6=72 vs trait 0: 6·2·2=24 | 1 |

For belief, the pair order is [source, bit]. Reading it as [bit, source] would make probe 6e02… violate the "repeated source IDs repeat the same bit" clause.

## 2. Architecture

In the notation of the typed calculus, a block has a declared read set R_b and write set W_b, and its lifted map U_b preserves registers outside W_b (calculus §2). The design is:

- **Registers:** S = {x, h, z}; x is immutable, h is a workspace, z is the readout.
- **Modules:** Φ = {m0, m1}, width d = 32.
- **Symbols:** L = (m0, reads {x,h,z}, writes h); H = (m1, reads {x,h,z}, writes z).
- **Schedule:** w = (L.H)³, giving visits L,H,L,H,L,H.
- **Residuals:** h ← h + m0(x,h,z); z ← z + ½·m1(x,h,z).
- **Gradient:** last_k = 6, i.e. the full six-visit graph.
- **Loss sites:** σ = [1,3,5], which are exactly the three H visits.
- **Persistence:** none, no detached registers, no cross-example carry.

The composed map is ⟦w⟧ = (U_H ∘ U_L)³, one tied macro-step applied three times. The sharing partition is {0,2,4 | 1,3,5}, a coarse element of the lattice in calculus §3. That section notes that higher in the order "means fewer independent blocks, not greater reasoning power", so tying is a parameter-economy choice, not a capability claim.

**Why these choices**

- **Both symbols read x.** The calculus treats input re-injection as "an explicit read of the fixed input register". With only 100 optimizer steps, forcing all input through h before it reaches z lengthens the credit path for no reason.
- **Loss sites on H visits.** Every supervised site is a visit that has just written z. The illustrative σ on the word (L².H)² would supervise z at visits that did not update it.
- **Clean trace alignment.** Sites 1, 3, 5 sit at visit fractions 1/3, 2/3, 1. The prefix targets are therefore the algorithm state after ⌈D/3⌉ and ⌈2D/3⌉ steps, then the answer.
- **β = ½ on z only.** This damps the readout stream that receives three supervised writes, while h ingests input at full rate. It is a low-conviction choice: LSA v0 "did not observe the predicted residual-scaling boundary transfer".
- **No convergence claim.** Proposition P5 needs a c<1 Lipschitz macro-step, and "standard residual attention blocks with arbitrary weights need not satisfy contraction". Three macro-steps cannot unroll 5–8 algorithm steps one-per-loop either, so depth extrapolation is not structurally guaranteed.

## 3. Structural accounting

**Parameters.** P = (128+160+4+2+32)·d + 32 + K·(8d² + 11d), with d = 32 and K = 2:

- 326·32 = 10,432, plus 32 gives 10,464.
- 8·1024 + 11·32 = 8,544 per module, so 17,088 for two.
- **P = 27,552.**

**Visits.** (L.H)³ expands to 2·3 = **6**, inside the 2..12 bound. Both modules and both symbols appear, and the final visit H writes the readout z.

The baseline shares K=2, d=32, six visits and σ. It uses cyclic dispatch m0,m1,… all writing z, all reads, unit residuals and full gradient, so it also has 27,552 parameters.

## 4. Competing designs considered

| Design | Reason for rejection |
|---|---|
| K=4, 8 visits, non-periodic word | LSAD v1 closed with "zero qualifying architectures"; both K4/L8 schedules had \|mean delta\| ≤ 0.005209 against the periodic control. Dispatch order is not where to spend budget. |
| Hierarchical (L².H)² or deeper nesting | The HRM-vs-flat scaling report found "no reliable difference; seed variance dominates" (seed sd about 18 points, sign flipping with size). |
| Width 48/64 (53,600+ parameters) | Only 800 training examples are seen; more capacity cannot be fit and costs CPU time inside the 1,200 s wall. |
| 12 visits to match OOD depth 8 | A longer unrolled graph at initialization, with no evidence at this scale that it helps; the HRM report found extra loops mattered in training, not as a free test-time gain. |
| Truncated gradient (last_k < 6) | Six visits are cheap. Truncation would starve m0's early visits of signal in a 100-step run. |

The candidate differs from the baseline on three axes: a typed h workspace, a damped z write, and (in the recipe cells) prefix supervision. I expect the architectural axis alone (BA vs BB) to be indistinguishable from zero.

## 5. Training recipe

- **Weights (permille):** belief 200, pointer 125, modular 125, horn 125, retention 115, dag_peak 110, xor 100, revocation 100; these sum to 1000.
- **Curriculum:** mixed. Train depths are only {3,4} and there are 100 steps, so an easy_then_hard phase would waste a third of the steps on a negligible depth gap.
- **Trace weight:** 1/4, at sites 1 and 3. It applies to belief, horn, modular, pointer, revocation and xor; dag_peak and retention are final-only per the rules.

Belief is tilted up because it is the named target. The tilt is moderate because the headline metric is macro across families and starving any family costs 1/8 of it. xor and revocation are slightly down-weighted because they share a subroutine and should transfer to each other.

The trace prefixes are natural running states:

- **belief:** running log-odds sign after each de-duplicated signal.
- **horn:** goal-derived bit after each prefix of rounds.
- **modular and pointer:** the intermediate residue or node.
- **xor and revocation:** the running nibble.

The trace weight is held to 1/4 because LBF-11's disposition was "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED": auxiliary-loss reshaping at about 57k parameters and 720 steps showed no effect. That prior says to expect little, and a larger weight risks crowding out the final-answer loss.

## 6. 20M-token prospective curriculum

This is a planning target, not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap | Rationale |
|---|---:|---|---:|---|
| independent_work_problems | 8.0M | verified_response | 2 | Core distribution; dual-solver gold |
| procedural_worlds | 4.0M | intermediate | 2 | State-tracking traces for pointer, horn and revocation-style recurrences |
| evalmath_exact | 3.0M | verified_response | 1 | Exact-rational families; the spec guarantees "0 overlap" hash splits, discovery split only |
| owned_lean_checked | 2.0M | intermediate | 2 | Kernel-checked step supervision |
| native_repair | 1.5M | verified_response | 3 | Locate first invalid step and repair, mirroring the ProofCompactBench `repair` evidence fields |
| permitted_general_text | 1.5M | next_token | 1 | Light regularizer against degenerate token statistics |

The lanes sum to exactly 20,000,000 tokens. Holdouts are structural: depths 5–8, unseen horizons, theorem lineages, and the EvalMath development split. The emphasis is 80% verified or intermediate objectives because exact oracles are cheap for these families. The online_revocation specification in the EvalMath curriculum (hold out horizon n+1 and unseen rules) motivates the horizon holdout. No protected gold or Fable-derived material is used.

## 7. Forecasts (uncertain)

With 100 steps at batch 8, I expect all four cells to sit near majority-class behaviour. Rough per-family floors:

- **Binary families (horn, belief):** about 0.55.
- **Small-range counts (dag_peak, retention):** 0.25–0.30 on dev, lower on OOD as larger answers become unseen classes.
- **12–16-way families (pointer, modular, xor, revocation):** 0.07–0.12.

The macro forecasts follow from these floors:

| Quantity | Forecast |
|---|---:|
| Baseline dev | 0.25 |
| Baseline OOD | 0.21 |
| Candidate dev | 0.26 |
| Candidate OOD | 0.22 |
| Candidate belief OOD | 0.56 |

The +0.01 candidate edge is smaller than one evaluation item per family at eval_count 16, and smaller than plausible seed variance. It is a directional guess, not a claim. Belief can exceed chance cheaply by learning "p > 4 ⇒ 1" from a single token, hence 0.56; de-duplicating sources is unlikely to be learned in this budget.

## 8. Failure analysis

- **Most likely outcome: null.** All four cells within noise, which would be a third clean negative alongside LSA v0 and LSAD v1.
- **Trace loss hurts.** Prefix targets at depth 3–4 are near-identical to the final answer for early sites, which may bias z toward stale states.
- **β = ½ slows readout learning.** In a 100-step regime this could put the candidate below the baseline.
- **Two seeds cannot certify a win.** LSAD's lesson was that a single-seed advantage was "selection at the measurement floor". A sign agreement across 137 and 163 is necessary but not sufficient.
- **OOD depth.** Nothing in six tied visits guarantees iteration-count generalization. Any OOD gain would be empirical, not structural.

### Round 2 Dependent Revision (`w=(L.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=9633d77dd473`)

> **Decision Proxy:** Adopt the candidate only if AA exceeds BB on macro dev accuracy by at least 2/128 on both seeds (137 and 163) without an OOD loss on either. Otherwise record a null, the expected outcome given the LSA v0, LSAD v1, LBF-11 and prior-round results, and keep the baseline.

# LSA-WR-01, round 2: typed two-register loop with the damping and trace loss removed

The claims below have three different statuses:

- **Exact:** the ten probe answers, derived by hand from the contracts.
- **Structural:** the parameter count (27,552) and visit count (6), which follow from the grammar.
- **Uncertain:** every accuracy forecast. I expect a null between candidate and baseline.

## 1. What the prior round showed

The previous candidate combined a typed h workspace, a ½-damped z write, a belief-tilted mixture and trace weight 1/4. On seeds 137 and 163:

| Quantity | Seed 137 | Seed 163 |
|---|---:|---:|
| Baseline dev (BB) | 0.2422 | 0.2578 |
| Candidate dev (AA) | 0.2344 | 0.2188 |
| Baseline OOD | 0.2813 | 0.3203 |
| Candidate OOD | 0.2031 | 0.3203 |
| Architecture effect at uniform recipe, dev | +0.0078 | −0.0313 |
| Recipe effect at baseline, dev / OOD | −0.0156 / −0.0391 | 0 / 0 |
| Recipe effect at candidate, OOD | −0.0781 | +0.0078 |
| Candidate belief OOD | 0.9375 | 0.75 |

Three things follow:

- **The joint candidate did not win.** It was below baseline on dev on both seeds, by 1 and 5 items out of 128.
- **The recipe was never clearly helpful.** Its effect was zero or negative in three of four dev contrasts and cost up to 10 OOD items on seed 137. This matches LBF-11, whose disposition was "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED".
- **My belief forecast (0.56) was far too low.** Belief OOD is easy for this model, presumably through a prior-plus-majority shortcut.

The architecture effect is within noise: its sign flipped between seeds, as in the HRM report ("no reliable difference; seed variance dominates").

## 2. Exact probe solutions

Tokens encode value+1. Belief pairs are [source, bit]; the other order would make probe ec61… repeat source 1 with two different bits.

| Probe | Family | Derivation | Answer |
|---|---|---|---|
| a3c0… | pointer | 1 → 5 → 0 → 5 | 5 |
| 7aaf… | modular | x ← 13x+5 mod 23: 7 → 4 → 11 → 10 → 20 → 12 | 12 |
| 8a52… | xor | 2⊕2=0, ⊕10=10, ⊕3=9 | 9 |
| eade… | horn | {0} → +4,7 → +1 → +3,6; goal 6 derived in round 3 of 5 | 1 |
| 4263… | dag_peak | no edges; three sinks released immediately, so peak = max weight | 3 |
| f735… | retention | [1,7] and [0,4] cross slot 1 (capacity 0); [7,7] and [6,7] share slot 7 (capacity 1) | 1 |
| 768c… | belief | one source, bit 1; trait 1: 5·7=35 vs trait 0: 3·1=3 | 1 |
| 96c5… | revocation | only the first value is kept | 4 |
| fce8… | belief | sources {0:0, 1:1}; likelihoods cancel; prior 6/8 | 1 |
| ec61… | belief | sources {0:1, 1:1}; trait 1: 2·5·5=50 vs trait 0: 6·3·3=54 | 0 |

**Horn caveat.** I read each rule as [head, [body]]. This fits the varying-length second field and the sorting by first field. Under the opposite reading, node 0 implies nothing and the answer would be 0. I have no oracle confirmation of the rule orientation.

## 3. Architecture

In the typed calculus, a block has a declared read set R_b and write set W_b, and its lifted map "preserves registers outside W_b" (calculus §2).

- **Registers:** S = {x, h, z}; x immutable, h workspace, z readout.
- **Modules:** Φ = {m0, m1}, width d = 32.
- **Symbols:** L = (m0, reads {x,h,z}, writes h); H = (m1, reads {x,h,z}, writes z).
- **Schedule:** w = (L.H)³, so ⟦w⟧ = (U_H ∘ U_L)³.
- **Residuals:** h ← h + m0(x,h,z); z ← z + m1(x,h,z). All coefficients are 1.
- **Gradient:** last_k = 6, the full graph.
- **Loss sites:** σ = [1,3,5], the three H visits.
- **Persistence:** none.

**Changes from the prior candidate**

- **β on z goes from ½ to 1.** The damping was a low-conviction choice. LSA v0 "did not observe the predicted residual-scaling boundary transfer", and the damped architecture was null to slightly negative last round. With unit residuals the candidate differs from the baseline on exactly one axis: m0 writes a separate workspace h instead of z.
- **Trace loss is removed** (section 5).

**What stays, and why**

- **K=2, d=32, six visits, σ=[1,3,5].** The baseline is defined by these four quantities, so cell BB should be the same configuration as last round. That gives two observed seeds for the baseline forecast and keeps the rounds comparable.
- **Both symbols read x.** The calculus treats re-injection as "an explicit read of the fixed input register". With 100 steps, a short credit path from input to readout matters.
- **σ on H visits.** Each site follows a z write. With trace weight 0, I assume the nonfinal sites contribute no trace loss; the harness defines their exact role.

**No structural capability claims**

- Tying is parameter economy only: higher in the sharing lattice "means fewer independent blocks, not greater reasoning power" (calculus §3).
- Proposition P5 needs a c<1 Lipschitz macro-step, and "standard residual attention blocks with arbitrary weights need not satisfy contraction".
- Three macro-steps cannot unroll 5–8 algorithm steps one per loop, so depth extrapolation is not guaranteed.

## 4. Structural accounting

**Parameters.** P = (128+160+4+2+32)·d + 32 + K·(8d² + 11d), with d = 32 and K = 2:

- 326·32 + 32 = 10,464.
- 8·1024 + 11·32 = 8,544 per module, so 17,088 for two.
- **P = 27,552.**

**Visits.** (L.H)³ expands to 2·3 = **6**, inside the 2..12 bound. Both modules and both symbols appear, and the final visit H writes z.

## 5. Training recipe

- **Weights (permille):** belief 160, all seven others 120; these sum to 1000.
- **Curriculum:** mixed. Train depths are only {3,4}, so a phased schedule has almost no gap to exploit in 100 steps.
- **Trace weight:** 0.

**Why trace weight 0.** Prefix supervision at 1/4 was my main hypothesis last round, and the data did not support it. Combined with the belief tilt, it was never clearly positive and was clearly negative on seed-137 OOD. I cannot separate the trace loss from the mixture tilt, since both changed together. I therefore remove the component with an independent prior null (LBF-11) and shrink the other.

**Why a small belief tilt.** Belief is the named target, but it already reached 0.75–0.94 OOD, so extra mass there has little headroom. It also costs the other seven families, which carry 7/8 of the macro metric. A tilt from 125 to 160 keeps the recipe distinguishable from uniform without starving anything.

## 6. Competing designs considered

| Design | Reason for rejection |
|---|---|
| Keep β=½ and trace 1/4 unchanged | Below baseline on dev on both seeds; repeating it would test nothing new. |
| K=4, 8 visits, non-periodic word | LSAD v1 closed with "zero qualifying architectures", `\|mean delta\| <= 0.005209` against the periodic control. |
| Nested word such as (L².H)² | HRM vs flat: "no reliable difference; seed variance dominates", with the sign flipping across sizes. |
| Width 48 or 64 | Only 800 training examples are seen. It would also change the baseline and discard the two observed baseline seeds. |
| Fewer or more visits | No evidence either way at this scale; same loss of baseline comparability. |
| Truncated gradient | Starves early m0 visits in a 100-step run for no compute benefit at six visits. |
| Candidate identical to baseline | Guarantees a zero contrast and tests nothing. |

## 7. 20M-token prospective curriculum

This is a planning target, not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap | Rationale |
|---|---:|---|---:|---|
| independent_work_problems | 9.0M | verified_response | 2 | Core distribution with dual-solver gold |
| procedural_worlds | 3.0M | intermediate | 2 | State-tracking traces |
| evalmath_exact | 3.0M | verified_response | 1 | Exact-rational families; hash splits guarantee "0 overlap"; discovery split only |
| owned_lean_checked | 2.0M | intermediate | 2 | Kernel-checked step supervision |
| native_repair | 1.5M | verified_response | 3 | First-invalid-step repair, mirroring the ProofCompactBench `repair` fields |
| permitted_general_text | 1.5M | next_token | 1 | Light regularizer |

The lanes sum to exactly 20,000,000 tokens.

- **Shift from last round.** I moved 1M tokens from intermediate supervision to verified responses. The toy-scale trace null is weak evidence about 20M tokens, so intermediate lanes keep 25%.
- **Holdouts.** They are structural: depths 5–8, unseen horizons (following the `online_revocation` spec's "hold out horizon n+1 and unseen rules"), theorem lineages, and the EvalMath development split.
- **Custody.** No protected gold or Fable-derived material is used.

## 8. Forecasts (uncertain)

| Quantity | Forecast | Basis |
|---|---:|---|
| Baseline dev | 0.25 | Mean of the two observed BB seeds (0.2422, 0.2578) |
| Baseline OOD | 0.30 | Mean of observed BB (0.2813, 0.3203) |
| Candidate dev | 0.245 | Prior architecture effect averaged −0.012; undamped z may recover part of it |
| Candidate OOD | 0.29 | Prior architecture effect at uniform averaged −0.004 |
| Candidate belief OOD | 0.81 | Observed 0.94 and 0.75, shaded down for the smaller tilt |

The baseline forecasts assume BB reproduces under the same seeds. If the harness resamples data, expect deviations of two to four items out of 128. The candidate-minus-baseline gap I forecast (−0.005 dev) is below the 1/128 measurement quantum, so it is a prediction of a null, not of harm.

## 9. Failure analysis

- **Most likely outcome: null.** All four cells within about four items of each other. This would be a further clean negative alongside LSA v0, LSAD v1 and the previous round.
- **Typed workspace may slow learning.** m0's updates reach the readout only through m1's attention to h. In 100 steps this indirection may cost a few items, as the −0.031 on seed 163 hinted.
- **Belief tilt may be mildly negative.** If belief is saturated by a shortcut, the extra 35 permille is wasted and the other families lose mass.
- **Two seeds cannot certify a win.** LSAD's lesson was that a single-seed advantage was "selection at the measurement floor". Same-sign agreement across 137 and 163 is necessary but not sufficient.
- **OOD depth.** Six tied visits give no iteration-count guarantee. OOD scores above dev are likely due to class-distribution effects in the binary families, not algorithmic extrapolation.

## Family: `revocation`

### Round 1 (`w=(L.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=fd705fda84c0`)

> **Decision Proxy:** Promote only if cell AA beats BB on dev macro accuracy in both seeds by more than one evaluation quantum and revocation OOD exceeds 1/16 chance in both seeds. Otherwise record a valid null. The prior expectation is a null, given 100 training steps and two earlier negative results.

# LSA-WR-01: a conservative two-clock looped design, with an honest near-null forecast

The three kinds of claim are kept separate here: exact probe solutions (deterministic), structural guarantees (arithmetic on the grammar), and empirical accuracy forecasts (uncertain, expected near chance).

## 1. Exact probe solutions

These are hand-computed from the work-problem contracts and involve no model.

| Probe | Family | Derivation | Answer |
|---|---|---|---|
| 300970b3… | pointer | 10 → 2 → 4 → 6 → 6 | 6 |
| c8d56aa4… | modular | x ← 18x+19 mod 23: 3 → 73 mod 23 = 4 → 91 mod 23 = 22 → 415 mod 23 = 1 | 1 |
| 7e96a1bd… | xor | 13⊕11 = 6, ⊕9 = 15, ⊕15 = 0, ⊕4 = 4 | 4 |
| 6551deb3… | horn | {4} → +1 (1←4) → +3 (3←1) → +5 (5←3) → +6 (6←5); goal 6 derived in round 4 of 4 | 1 |
| 8f371078… | dag_peak | Forced prefix 0, 2 (peak 1+2 = 3, then node 0 freed, live 2). Sinks 1 and 3 in either order; running sink 1 costs 2+3 = 5 | 5 |
| 2a9db385… | retention | [0,4] crosses slot 1 (capacity 0); [2,7] crosses slot 2 (capacity 0); only [7,7] fits (capacity 2) | 1 |
| 21dc6ed5… | belief | Prior 4/8; source 1 repeats and counts once; two distinct sources say 0 at reliability 5/8, so the posterior odds for 1 are (3/5)² < 1 | 0 |
| 2883f852… | revocation | 14⊕12⊕5 (10 is revoked) | 7 |
| 163e321c… | revocation | 11⊕9 | 2 |
| 2b68f501… | revocation | 7⊕1 | 6 |

Two reading assumptions matter:

- **Horn rule format.** I read each rule as [head, body]. The token stream supports this: each rule is encoded as head, 91, body…, 92.
- **dag_peak semantics.** I assume a node's output stays live until its last consumer has run, with allocation happening before any free and sinks released immediately after allocation. Under this reading the optimum is 5.

## 2. Architecture

**State and symbols.** S = {x, h, z}; x is immutable, and h and z have two slots each. There are two physical modules:

- L = (m0; reads x, h, z; writes h)
- H = (m1; reads x, h, z; writes z)

**Schedule.** The word is w = (L.H)^3, so

⟦w⟧ = (U_H ∘ U_L)³,

and each visit updates its write register as s ← α·s + β·F_m(reads).

**Why both symbols read x.** The typed calculus says that "an input re-injection is an explicit read of the fixed input register rather than an invisible extra edge" (typed architecture calculus §2). All eight families need repeated lookups into the input (the pointer table, the rule list, the keep bits). With only two slots per register, the state cannot cache the input, so both symbols read x at every visit.

**Why (L.H)^3.** This word gives three z-writes at visits 1, 3 and 5. The loss sites σ = [1, 3, 5] therefore land exactly on readout-register writes, at visit fractions 1/3, 2/3 and 1. Trace prefixes for the six trace-capable families are aligned to those fractions. For a depth-3 revocation item, site k supervises the XOR of kept values over the first k thirds of the sequence. The alternative (L^2.H)^2 has only two z-writes, which gives coarser trace alignment for the same six visits.

**Residuals.** m0 uses (α, β) = (1, 1) and m1 uses (1, 1/2).

- The h stream is a fast scratch register and gets the full update.
- The z stream is the answer accumulator and is supervised three times. A half-step update reduces overshoot between supervised sites.
- This is a stability heuristic, not a convergence claim. Proposition P5 requires a global c < 1 Lipschitz map, and "standard residual attention blocks with arbitrary weights need not satisfy contraction."
- LSA v0 "did not observe the predicted residual-scaling boundary transfer", so I assign this choice an expected effect of roughly zero.

**Gradient.** last_k = 6 gives full backpropagation and nothing is detached. With only 100 steps, truncation would remove signal and save negligible CPU time.

**Structural guarantees (exact).**

- Parameters: with d = 32 and K = 2, P = 326·32 + 32 + 2·(8·32² + 11·32) = 10432 + 32 + 2·8544 = **27552**.
- Visits: (L.H)^3 expands to **6**, within the 2–12 limit.
- Both modules and both symbols appear, and the final visit H writes the readout z.
- Each read set includes its write register.

## 3. Competing designs considered

1. **Four modules with a non-periodic word.** Rejected. LSAD v1 tested paired-block and interleaved-return K4/L8 schedules against a periodic control and found mean deltas of −0.0052 and −0.0030, with 1/3 and 0/3 positive seeds. Its conclusion was that the "single-seed advantage was selection at the measurement floor." Spending parameters on dispatch novelty is not supported.
2. **Width 64 (87,840 parameters).** Rejected. With 800 training examples in total, capacity is not the bottleneck. The local scaling results show "no size trend" and seed standard deviations of about 18 points.
3. **Hierarchical L²H or L³H cadence.** The HRM-versus-flat comparison found "no reliable difference; seed variance dominates." I keep the 1:1 cadence, which is also closest to the cyclic baseline.
4. **Truncated gradient or a detached h.** This would only reduce signal in a 100-step regime.

The candidate therefore differs from the baseline only in the damped z residual. The claim is deliberately minimal.

## 4. Training recipe

Permille weights are revocation 220, xor 160, pointer 110, modular 110, horn 110, belief 100, dag_peak 95 and retention 95, which sum to 1000.

- **Revocation and xor are up-weighted together.** Revocation is a gated XOR, so xor items train the same parity operation without the keep-bit gate. Together they take 38% of the mixture.
- **No family falls below 95.** The headline metric is macro accuracy across all families, so the other six are not starved.
- **dag_peak and retention get the lowest weights.** They are final-only families and receive no trace signal.
- **trace_weight = 1/4.** Intermediate loss is applied at sites 1 and 3. The weight is kept small because the LBF-11 loss factorial closed as "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED". Auxiliary-loss changes have a null record here, and a heavier trace term could compete with the final-answer loss.
- **Curriculum: mixed.** Training depths are only 3 and 4. An easy-then-hard split of 100 steps would give each phase about 50 steps, which is too few for a schedule effect.

## 5. 20M-token prospective plan

This is a planning target, not evidence that the quota exists.

| Lane | Tokens | Objective | Repeat cap |
|---|---:|---|---:|
| independent_work_problems | 7.0M | verified_response | 2 |
| procedural_worlds | 4.0M | intermediate | 2 |
| evalmath_exact | 3.5M | verified_response | 2 |
| owned_lean_checked | 2.0M | verified_response | 3 |
| native_repair | 1.5M | intermediate | 2 |
| permitted_general_text | 2.0M | next_token | 1 |

The lanes sum to exactly 20,000,000.

- **Verification bias.** 80% of tokens come from sources with an exact oracle.
- **evalmath_exact.** The corpus already supplies a deterministic hash split (`int(task_id[:8],16) % 5 == 0` marks development) and "zero floating-point tolerances". Only the discovery split is used.
- **native_repair.** The ProofCompactBench repair evidence fields (first_invalid_step, missing_predecessors, peak) provide machine-checkable intermediate targets that match dag_peak and retention.
- **Lean lane.** Holdout is by lineage and by mirror transform, because the mirror holdout was the only split that did not saturate in the scaling study.
- **General text.** Limited to 10% and one pass, to stabilise the token distribution without diluting the algorithmic signal.
- **Exclusions.** No protected gold or Fable-derived material enters any lane.

## 6. Forecasts (uncertain)

After 100 steps at batch 8 I expect each model to learn little beyond family-conditional answer priors.

| Family group | Expected accuracy |
|---|---|
| horn, belief (binary) | about 0.5 |
| retention, dag_peak (small integers) | 0.2–0.3 |
| pointer, modular, xor, revocation | 0.05–0.09, near chance |

- **Dev macro:** about 0.21 for the baseline and 0.22 for the candidate.
- **OOD macro:** about 0.18 for both. Depth 7–8 shifts the answer distributions for dag_peak and retention and lengthens the inputs.
- **Revocation OOD:** about 0.07, against a chance level of 0.0625.
- **Candidate versus baseline:** the +0.01 dev difference is below the resolution of 16 evaluation items per cell and two seeds. My real prediction is that AA, AB, BA and BB are indistinguishable.

## 7. Failure analysis

- **Under-training dominates.** Parity over 7–8 gated nibbles will not be learned from about 300 revocation and xor examples. The trace loss can teach partial parities at depths 3–4 but does not guarantee length extrapolation.
- **Residual damping could slow learning.** β = 1/2 on z halves the early update magnitude. If cell AA trails BA, this is the first suspect.
- **Target up-weighting could cost macro accuracy.** This would show as AA below AB on the non-target families.
- **Seed noise.** With two seeds, any single-seed advantage is uninterpretable. The decision rule requires the same sign in both seeds.
- **Position extrapolation.** OOD horn inputs approach the 160-token context limit, and learned position embeddings at rarely seen indices will be nearly untrained.

Recurrence and curriculum are not presumed to win. A valid null is the most likely outcome and would be reported as such.

### Round 2 Dependent Revision (`w=(L.H)^3`, `d=32`, `P=27,552`, `probes=10/10`, `alg=acdbbf9e15d0`)

> **Decision Proxy:** Promote the read-topology candidate only if AA minus BA dev macro accuracy is positive by more than one evaluation quantum (1/128) in both seeds and revocation OOD exceeds 1/16 in both seeds. Otherwise record a valid null. Prior expectation: null on architecture; modest positive OOD recipe effect may or may not replicate.

# LSA-WR-01, round 2: a single read-topology change, with an expected null

Three kinds of claim are kept separate: exact probe solutions (deterministic), structural guarantees (arithmetic on the grammar), and accuracy forecasts (uncertain, expected near the answer-prior floor).

## 1. Exact probe solutions

These are hand-computed from the work-problem contracts; no model is involved.

| Probe | Family | Derivation | Answer |
|---|---|---|---|
| 3735f51e… | pointer | 0 → 11 → 5 → 2 | 2 |
| df65f7f7… | modular | 3·2+1 = 7 ≡ 2 (mod 5); 2 is a fixed point, so it stays 2 for all 5 steps | 2 |
| 8a316652… | xor | 3⊕7 = 4, ⊕9 = 13, ⊕6 = 11, ⊕8 = 3 | 3 |
| 812631ba… | horn | {2} → round 1 adds 1 and 3 (1←2, 3←2) → round 2 adds 0 (0←3) and 5 (5←1,2); goal 0 is derived in round 2 of 3 | 1 |
| 10d21f2b… | dag_peak | Node 3 (weight 3) needs node 0 (weight 3) live, so peak ≥ 6; the order 1, 0, 2, 3 achieves 6 | 6 |
| 4c8a1751… | retention | All three intervals cover slot 6, which has capacity 1 | 1 |
| 1dc61147… | belief | Source 1 says 1; source 0 says 1 twice and counts once; odds for 1 are (5/3)·7² > 1 | 1 |
| f4df9830… | revocation | 7⊕6⊕2 (keep = 1,0,1,1,0) | 3 |
| 6049f951… | revocation | Only 9 is kept | 9 |
| 328ad23a… | revocation | 15⊕2⊕15 | 2 |

Three reading assumptions matter:

- **Horn rules** are [head, body]. The token stream encodes each rule as head, 91, body…, 92, which supports this.
- **Belief signals** are [source, bit]. The other order would have source 1 reporting both 1 and 0, which contradicts "repeated source IDs repeat exactly the same bit".
- **dag_peak** keeps a node's output live until its last consumer has run, allocates before freeing, and releases sinks right after allocation. The bound of 6 holds in any order, because node 3 must be allocated while node 0 is live.

## 2. What the prior round showed

The previous candidate differed from the baseline only by a damped z residual (β = 1/2). Its results were:

| Effect | Seed 137 | Seed 163 |
|---|---:|---:|
| Architecture at uniform recipe, dev | −0.0156 | 0.0000 |
| Architecture at uniform recipe, OOD | +0.0156 | −0.0078 |
| Recipe at baseline, OOD | +0.078 | +0.031 |
| Recipe at candidate, OOD | +0.055 | +0.031 |
| Recipe at baseline, dev | +0.0078 | 0.0000 |
| Recipe at candidate, dev | +0.0078 | −0.0078 |
| Revocation OOD (candidate) | 0.0625 | 0.0625 |

- **Architecture: null.** Every effect is at most two evaluation quanta (1/128 = 0.0078), with mixed sign. This is consistent with LSA v0, which "did not observe the predicted residual-scaling boundary transfer". I drop the damping.
- **Recipe: a small positive OOD effect in both seeds.** It is 4–10 items out of 128. I cannot tell from two seeds whether the weights or the trace loss drove it, or whether it is noise.
- **Target family: exactly chance.** Up-weighting revocation to 220‰ did not move it.

## 3. Architecture

**State and symbols.** S = {x, h, z}, with two modules and unit residuals:

- L = (m0; reads x, h; writes h)
- H = (m1; reads x, h, z; writes z)

**Schedule.** w = (L.H)^3, so ⟦w⟧ = (U_H ∘ U_L)³ and each visit applies s ← s + F_m(reads).

**The one change from the baseline.** L no longer reads z. Schedule, width, residuals, gradient policy and loss sites all match the baseline, so any architecture effect is attributable to this single edge.

**Why this axis.** The LSAD v1 closeout says two negatives shift "the next discriminating study toward scale transfer or a new algebraic axis rather than additional same-scale words". Read topology is such an axis in the typed calculus, where each block has "a declared read set R_b" and "an input re-injection is an explicit read of the fixed input register rather than an invisible extra edge".

**The hypothesis.** Removing the z → h edge makes h evolve as a function of x and h only, and z a pure accumulator:

- h_{t+1} = h_t + F_0(x, h_t)
- z_{t+1} = z_t + F_1(x, h_{t+1}, z_t)

For revocation, the keep-gated value is a function of x alone, so the feature stream does not need the running parity. For pointer and modular, H reads both x and z, so it can still do one state-dependent lookup per z-write. The z-writes at visits 1, 3 and 5 then carry prefix targets without the accumulator feeding back into the features that produce it.

**My honest expectation is an effect of about zero.** At 100 steps this change removes two slots from one module's attention context, and both prior loop-design axes were flat at toy scale.

**Other choices.**

- **Both symbols read x.** With two slots per register the state cannot cache the pointer table, rule list or keep bits.
- **σ = [1, 3, 5].** These are exactly the three z-writes, at visit fractions 1/3, 2/3 and 1.
- **last_k = 6, nothing detached.** Truncation would only remove signal in a 100-step run.
- **No contraction claim.** P5 needs a global c < 1 Lipschitz map, and "standard residual attention blocks with arbitrary weights need not satisfy contraction".

**Structural guarantees (exact).**

- Parameters: P = 326·32 + 32 + 2·(8·32² + 11·32) = 10432 + 32 + 17088 = **27552**. Read sets do not enter the formula.
- Visits: (L.H)^3 expands to **6**.
- Both modules and both symbols appear, the final visit H writes z, and each read set includes its write register.

## 4. Competing designs considered

1. **Keep the β = 1/2 damping.** Rejected: it was null to slightly negative on dev last round.
2. **Four modules or a non-periodic word.** Rejected: LSAD v1 found mean deltas of −0.0052 and −0.0030 with 1/3 and 0/3 positive seeds, and concluded the "single-seed advantage was selection at the measurement floor".
3. **A hierarchical L²·H cadence.** Rejected: the HRM-versus-flat study found "no reliable difference; seed variance dominates", and this word has fewer z-writes for trace alignment.
4. **Width 64 or more visits.** Rejected: 800 training examples do not make capacity the bottleneck, and the scaling study shows "no size trend".
5. **A candidate identical to the baseline.** This is honest but uninformative, so I prefer one cleanly attributable change.

## 5. Training recipe

**Family weights are unchanged** from the prior round: revocation 220, xor 160, pointer 110, modular 110, horn 110, belief 100, dag_peak 95, retention 95 (sum 1000).

**trace_weight rises from 1/4 to 1/2.** This is the only recipe change.

- The baseline architecture is the same as last round. Comparing the new BA cell with the prior BA cell at the same seeds therefore gives a one-factor read on trace dose.
- This cross-round comparison assumes the harness is deterministic, which I have not verified.
- Revocation and xor share the parity operation and together take 38% of the mixture. Prefix-parity supervision at sites 1 and 3 is the only extra signal available for the target family.
- The risk is real. LBF-11 closed as "ALL_REGISTERED_LOSS_EFFECT_SCREENS_MISSED", so auxiliary-loss changes have a null record here. A heavier trace term may compete with the final-answer loss, and a falsifier covers this.

**Curriculum stays mixed.** Training depths are only 3 and 4, and 100 steps cannot support two phases.

## 6. 20M-token prospective plan

This is a planning target, not evidence that the quota exists. It is unchanged from the prior proposal because nothing in the small-scale results bears on it.

| Lane | Tokens | Objective | Repeat cap |
|---|---:|---|---:|
| independent_work_problems | 7.0M | verified_response | 2 |
| procedural_worlds | 4.0M | intermediate | 2 |
| evalmath_exact | 3.5M | verified_response | 2 |
| owned_lean_checked | 2.0M | verified_response | 3 |
| native_repair | 1.5M | intermediate | 2 |
| permitted_general_text | 2.0M | next_token | 1 |

The lanes sum to exactly 20,000,000.

- **Verification.** 90% of tokens come from sources with an exact oracle.
- **evalmath_exact.** The corpus supplies a deterministic hash split (`int(task_id[:8], 16) % 5 == 0` marks development) and "zero floating-point tolerances". Only the discovery split is used.
- **native_repair.** The repair evidence fields ("peak, first_invalid_step … missing_predecessors") are machine-checkable intermediate targets close to dag_peak and retention.
- **Lean lane.** Holdout is by lineage and mirror transform, because the mirror holdout was the only split that did not saturate.
- **Exclusions.** No protected gold or Fable-derived material enters any lane.

## 7. Forecasts (uncertain)

I assume "baseline" means baseline architecture with the uniform recipe, and "candidate" means cell AA.

| Quantity | Forecast | Basis |
|---|---:|---|
| Baseline dev | 0.24 | Observed 0.242 last round; this cell is unchanged |
| Baseline OOD | 0.20 | Observed 0.195 last round |
| Candidate dev | 0.235 | Prior candidate 0.234; architecture effect expected to be zero |
| Candidate OOD | 0.23 | Prior candidate 0.266 and 0.219, regressed toward baseline |
| Candidate revocation OOD | 0.07 | Chance is 0.0625, about 1 of 16 items |

Each macro figure carries roughly ±0.04 of seed and item noise. The one cross-round expectation I hold with moderate confidence is a small positive OOD recipe effect.

## 8. Failure analysis

- **Under-training dominates.** About 300 revocation and xor examples will not teach gated parity over 7–8 nibbles. Models mostly learn family-conditional answer priors.
- **The removed read may hurt.** If L benefits from seeing the running state (for example, pointer lookups prepared in h), AA will trail BA.
- **The trace dose may hurt.** A weight of 1/2 could lower final-answer accuracy on dev.
- **The recipe effect may not replicate.** Two seeds and 128 items cannot separate +0.03 from noise.
- **Position extrapolation.** OOD horn inputs approach the 160-token limit, where position embeddings are barely trained.

A valid null on architecture is the most likely outcome and would be reported as such.

