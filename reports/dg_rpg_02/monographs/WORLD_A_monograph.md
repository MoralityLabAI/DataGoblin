# GoblinWorld II Monograph — GW2-A: DEVELOPMENTAL ALIASING

> **Campaign:** `DG-RPG-02` | **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` (`effort=high`, `max_tokens=64000`)  
> **Roles:** `Alchemist -> Rat` | **Linked DG-RPG-01 Worlds:** `GW-01, GW-02, GW-07`  
> **R1 Action:** `probe_2d_root_alias_basins_and_coprime_trap` (`e25643b46974`) | **R2 Action:** `probe_coprime_homotopy_warmstart_escape` (`01bb00733ab7`) | **Trajectory SHA-256:** `2843a9db563788756f123491c89a82f11bf369bea6fd0b1f6bd620d82d72f1cd`

# GoblinWorld II Monograph — GW2-A, Developmental Aliasing (Round 2)

Campaign DG-RPG-02, World A. Role this round: Rat (attack, counterexample, sham detection). Round 1 was written under the Alchemist label; I inherit its frozen predictions and audit them here.

---

## 1. Executive Summary & Scientific Crisis State

The Round-1 probe returned an authoritative CPU receipt. A complementary dataset added 8D tied/untied results, gradient-coherence numbers and an SO(3) gauge witness. A crisis shock then asserted two obstructions: a rank-deficient basin trap for cold coprime training, and a continuous gauge that coprime powers of a product cannot see.

**What held.**

- The alias error law held exactly. Every nonzero single-depth OOD error equals one constant times 8·sin²(πjK/T).
- The alias index selected by near-identity initialisation matched my nearest-root rule in all nine single-depth cells.
- Cold coprime {2,3} training failed loudly at wide angles (12 of 12 runs), as predicted in kind.
- The depth-1 anchor succeeded in 18 of 18 runs, and in the 8D aggregate.

**What broke.**

- The failure endpoint is not the slice trap I computed (modulus 0.577, loss 49/27). The observed endpoint sits at the error level of predicting zero, and it depends on θ in a way the slice forbids.
- My κ prediction was not confirmed. The gym's κ exceeds 1, so it is a different quantity.
- My guess for the free-norm anchor threshold (2 to 6) was far too high.

**What I repaired this turn (hand derivations, not kernel-checked).**

- The transverse curvature at the slice trap as a function of θ. It is +26/9 at θ = 0 but negative at both gym wide angles (−0.144 at 1.9 rad, −1/9 at 2π/3). The slice trap is a saddle there, and descent leaves the slice.
- A closed-form anchor threshold in the slice: the truth is the only critical point when the anchor weight exceeds 0.2237.

**Where I attack the shock.**

- The gauge "obstruction" is the identity (AG)(G⁻¹B) = AB. It says nothing about coprimality.
- The proposed repair "BA" is insufficient: any G commuting with BA preserves both AB and BA.
- The shock's claim that homotopy warm start escapes has no data behind it.
- The det → 0 minimum is asserted, not shown in the receipt numbers.

**Round-2 action:** `probe_coprime_homotopy_warmstart_escape`.

No theorem in this document is Lean-verified. The Round-1 receipt has `lean4_kernel_receipt: null`.

---

## 2. Pinned Grounding & Evidence Taxonomy

| Tag | Meaning | Used for |
|---|---|---|
| [S] | Pinned source carried in the Round-1 frozen summary | Aleph direct-A structure, GW-01 toy results, parameter count |
| [G] | Authoritative gym receipt, label `constructed_mechanistic_control_cpu` | All measured numbers in Section 5 |
| [K] | Shock text | Assertions; treated as claims to test unless backed by [G] |
| [D] | My hand derivation, unverified by kernel | Sections 3 and 4 |
| [C] | Conjecture | Marked inline |
| [P] | Proposed experiment | Section 10 |

Receipts:

- Round-1 observation: `e25643b469742e8326af6f7b351398585c5d445398da290256456a2744208e88`.
- Source gym and complementary receipt: `1030d559a6e63ff9b808d191791d94c8c7602afa33b4ac41b52ac06c978f81ee`.

**Echo check.** The complementary Part A is identical, number for number, to the Round-1 observation and carries the same gym hash. It is the same run reported twice. I count it once. Parts B and C are new.

**Scope of the gym evidence.** All of it is toy linear controls. None of it is evidence about the real Aleph model. Six paired seeds (11, 23, 37, 53, 71, 97) per cell. The initialisation is near-identity (per the shock text); no uniform angular initialisation was run.

**Carried source facts [S].**

- Aleph direct-A trains at two core passes over 10 tied blocks with full gradient.
- GW-01's toy found terminal-only and exact stepwise labels extrapolated, and "final label at every visit" failed.
- The unique parameter count 999,352,320 is carried from the Round-1 summary. I did not re-derive it this round.

---

## 3. General Mathematical Theory & Proofs

### 3.1 Setup

Teacher A ∈ GL(d, ℝ). Student W applied T times. Loss at depth T:

L_T(W) = ½‖W^T − A^T‖_F², and L_S = Σ_{T∈S} λ_T L_T.

Gradient:

∇L_T = Σ_{k=0}^{T−1} (W^{T−1−k})ᵀ (W^T − A^T) (W^k)ᵀ.

In 2D, write Wz = wz + e z̄ with w, e ∈ ℂ. The slice e = 0 is the rotation-scaling algebra. With A = R(θ), a = e^{iθ}, and normalised coordinate ω = w/a, the slice loss is L_T = |ω^T − 1|².

### 3.2 Root aliasing (Round 1, retained) [D]

**Theorem 1.** If A^T ≠ ±I, the real roots of W^T = A^T are W_j = R(θ + 2πj/T). The depth-K error is

‖W_j^K − A^K‖_F² = 8 sin²(πjK/T),

which is zero iff T | jK.

**Theorem 1′.** In the slice, single-depth gradient-flow basins are sectors of width 2π/T. From identity (δ₀ = −θ) the flow reaches the root nearest in angle. The true root is reached iff |θ| < π/T.

### 3.3 Bézout identifiability (Round 1, retained) [D]

**Theorem 2.** In any group, w^T = a^T for all T ∈ S implies w^g = a^g with g = gcd(S). Coprime depths give w = a.

**Theorem 2′.** Without invertibility, F^T = G^T on S implies F^K = G^K for all K in the numerical semigroup ⟨S⟩. For S = {2,3} this is all K ≥ 2.

The nilpotent pair (A = 0, N² = 0, N ≠ 0) shows depth 1 can still differ.

### 3.4 Full-space structure near the slice (new) [D]

Round 1 analysed the slice and checked transverse stability only at θ = 0. That was the gap. Here is the general computation.

Composition with an antilinear part:

- W² has linear part w² + |e|² and antilinear part (w + w̄)e.
- W³ has linear part w³ + (2w + w̄)|e|² and antilinear part (w² + |w|² + w̄²)e.

Since ‖M‖_F² = 2(|lin|² + |anti|²), the {2,3} loss to second order in e is

L = |w² − a²|² + |w³ − a³|² + C·|e|² + O(|e|⁴),

C = 2Re(w² − a²) + 4(Re w)² + 2Re[(w³ − a³)(2w̄ + w)] + (2Re(w²) + |w|²)².

Two consequences follow.

- The loss depends on e only through |e|² at this order, so the Hessian at any slice critical point is block diagonal: slice block ⊕ 2C·I₂.
- C depends on θ. The slice is rotation-equivariant; the full space is not.

Substituting w = aω with |ω|² = 1/3 and collecting harmonics:

C(θ) = 1 + Re(a²X) + Re(a⁴Y), X = (20/3)ω² − 2 − 4ω̄, Y = 4ω⁴ − 2ω.

For the trap ω₋ = −½ − i/(2√3), which is the one the identity start flows toward for θ ∈ (π/2, π):

**C₋(θ) = 1 + (10/9)cos 2θ − (4/(3√3)) sin 2θ + (7/9)cos 4θ − (5/(3√3)) sin 4θ.**

The other trap has C₊(θ) = C₋(−θ).

| θ (rad) | C₋(θ) | Full-space character of the slice trap |
|---|---|---|
| 0 | 26/9 = 2.889 | strict minimum (matches Round 1) |
| 1.7 | +0.32 | strict minimum |
| 1.8 | +0.05 | marginal |
| 1.9 | −0.144 | saddle, 2 unstable directions |
| 2.0 | −0.21 | saddle |
| 2π/3 | −1/9 exactly | saddle |
| 2.2 | +0.20 | strict minimum |
| 2.5 | +1.92 | strict minimum |

The negative window is roughly (1.82, 2.15) rad. The endpoints are by hand arithmetic and carry about ±0.03. Both gym wide angles sit inside it.

**Reading.** Rival H5 said slice traps are only saddles in the full space, so plain coprime training suffices. The first half is true at these angles. The second half is false: escaping the slice does not lead to the truth. The gym shows it leads to collapse.

### 3.5 Anchor theory in the slice (new) [D]

Take weights (μ, 1, 1) on depths (1, 2, 3). The stationarity condition ∂L/∂ω̄ = 0 factors:

(ω − 1)·[ μ + 2ω̄(ω + 1) + 3ω̄²(ω² + ω + 1) ] = 0.

Write ω = x + iy, s = |ω|². The bracket's imaginary part is −y(2 + 3s + 6x).

- **On the axis (y = 0):** the bracket is 3x⁴ + 3x³ + 5x² + 2x + μ. Its minimum over x is μ − 0.2237 (at x ≈ −0.234). No root when μ > 0.2237.
- **Off the axis (x = −(2 + 3s)/6):** the real part collapses to μ − s + 3s². No real root when μ > 1/12.

**Theorem 3 (slice anchor threshold).** For μ > 0.2237 the truth ω = 1 is the only critical point of the anchored slice loss. The off-axis trap pair disappears already at μ > 1/12.

Consistency checks at μ = 0: the off-axis solution gives s = 1/3, x = −½, which is the Round-1 trap. The on-axis cubic gives x = −0.4703, the Round-1 saddle. The trap loss is 7/9 + 28/27 = 49/27.

The same factorisation gives S = {1,2}: the bracket μ + 2s + 2ω̄ has no root for μ = 1. This re-proves the Round-1 claim, in the slice only.

**Limits.** Theorem 3 is a slice statement. Off-slice critical points of the anchored loss are not excluded. The Round-1 circle-constrained threshold (μ > 10/3) is a different problem: on the circle the modulus cannot shrink, which makes traps harder to remove.

### 3.6 Noncommuting words and gauge [D]

Let the per-pass operator be a product P = AB.

**Proposition 4 (product gauge).** For any invertible G, (AG)(G⁻¹B) = AB. Every power of P is unchanged. Supervision on {P^k} identifies at most P.

This is not a failure of Theorem 2. Theorem 2 applied to P still gives P from coprime depths. The factorisation of P is a separate, unobserved degree of freedom.

**Proposition 5 (BA is not enough).** If G commutes with BA, then (G⁻¹B)(AG) = G⁻¹(BA)G = BA. So the words {(AB)^k, (BA)^k} leave the gauge group Z(BA).

- In SO(3) with BA a generic rotation, Z(BA) is the circle of rotations about its axis: one continuous dimension survives.
- In GL(3, ℝ) with BA having one real and one complex-pair eigenvalue, the centraliser has dimension 3.

**Proposition 6 (ABA suffices).** (AG)(G⁻¹B)(AG) = ABA·G. Equality with ABA forces G = I. Equivalently, AB and ABA determine A = (AB)⁻¹(ABA) and then B.

**When the gauge matters.** If deployment only ever executes whole powers of P, the gauge is a reparametrisation with no functional effect. It becomes an alias only when a different word is executed.

### 3.7 Gradient coherence [D], status downgraded

For visit gradients g_v at depth K, define

κ_n = ‖Σ_v g_v‖² / (K Σ_v ‖g_v‖²) ∈ [0, 1], and κ_raw = K·κ_n ∈ [0, K].

My Round-1 claim was κ_n = 1 when W is normal and commutes with the error. That derivation stands as algebra. It is not confirmed by the gym (Section 5.4).

---

## 4. Counterexamples, Obstructions & Sharp Thresholds

| # | Object | Statement | Status |
|---|---|---|---|
| X1 | Parity alias | S = {2,4}: W = −A has zero loss, fails at odd depths | [D]; consistent with [G] T=2 rows |
| X2 | Nilpotent | A = 0, N² = 0: agrees at depths 2, 3, differs at 1 | [D] |
| X3 | Slice trap | ω = −½ ± i/(2√3), loss 49/27, strict in slice | [D]; not the observed endpoint |
| X4 | Transverse saddle | C₋(2π/3) = −1/9 | [D], new |
| X5 | Centraliser gauge | G ∈ Z(BA) preserves AB and BA | [D], new; counters the shock's "BA" fix |
| X6 | Sham alias index | Collapsed runs report alias index 0 for 6/6 | [G]; index alone is misleading |
| X7 | Coherent collapse | Highest gym κ occurs in the failed coprime runs | [G], descriptive |

**Thresholds.**

| Quantity | Value | Basis |
|---|---|---|
| Identity-init band, single depth T | \|θ\| < π/T | [D]; bracketed by [G] |
| Slice anchor, unique critical point | μ > 0.2237 | [D] |
| Slice anchor, off-axis traps gone | μ > 1/12 | [D] |
| Circle-constrained anchor | μ > 10/3 | Round-1 [D], untested |
| Transverse instability window | θ ∈ ≈(1.82, 2.15) | [D] |
| Shock's cold-trap onset | θ > π/2 | [K]; data bracket is (0.65, 1.9) only |

**An obstruction I cannot close.** The collapse endpoint. W = 0 is a critical point of every loss with min(S) ≥ 2, since each gradient term contains a factor of W. Its Hessian from L₂ is −⟨W², A²⟩, which is indefinite. So W = 0 is a degenerate saddle with slow escape. A run that falls toward the det = 0 variety could sit near it for a long time. Whether the gym endpoint is a strict rank-deficient minimum or a plateau is undetermined by the receipt.

---

## 5. Authoritative External CPU Gym Analysis

All numbers are from observation `e25643b4…8e88` and gym receipt `1030d559…81ee`.

### 5.1 Single-depth alias law

The gym's MSE unit is not raw Frobenius. I infer one constant, c = 3.860962/8 = 0.482620, and test everything else against it. The constant is stable to six digits across θ (3.860962 vs 3.860963), which suggests a fixed evaluation sample. Its exact origin is not stated in the receipt.

| θ | T | Predicted j (nearest root to identity) | Observed j | K | 8 sin²(πjK/T) | × c | Observed MSE |
|---|---|---|---|---|---|---|---|
| 1.9 | 2 | 1 | 1 (6/6) | 3, 5, 7 | 8 | 3.860962 | 3.860962 |
| 1.9 | 3 | 2 | 2 (6/6) | 4, 5, 7 | 6 | 2.895722 | 2.895722 |
| 1.9 | 4 | 3 | 3 (6/6) | 3, 5, 7 | 4 | 1.930481 | 1.930481 |
| 1.9 | 4 | 3 | 3 | 6 | 8 | 3.860962 | 3.860963 |
| 2π/3 | 2 | 1 | 1 (6/6) | 3, 5, 7 | 8 | 3.860962 | 3.860963 |
| 2π/3 | 3 | 2 | 2 (6/6) | 4, 5, 7 | 6 | 2.895722 | 2.895722 |
| 2π/3 | 4 | 3 | 3 (6/6) | 3, 5, 7 | 4 | 1.930481 | 1.930481 |

Zero cells also match: every (j, K, T) with T | jK reports 0.0, including T = 3 at K = 6 and T = 4 at K = 4.

At θ = 0.65 all three single-depth regimes select j = 0 and extrapolate perfectly. This is the in-band case: 0.65 < π/4.

**Verdict on H1.** The error law and the nearest-root rule are supported. The 1/T basin fraction is untested. The π/T threshold is bracketed, not located.

**A detail at resonance.** At θ = 2π/3 with T = 3, A³ = I. The identity initialisation is itself a zero-loss root, and it is the alias j = 2. The gym confirms it: index 2, error 6c at K = 4. This is the cleanest silent-alias case in the receipt: training loss is zero at step 0 and the operator is wrong.

### 5.2 Cold coprime {2,3}

| θ | id_acc | OOD MSE K=3 | K=4 | K=5 | K=6 | K=7 |
|---|---|---|---|---|---|---|
| 0.65 | 1.0 | 0 | 0 | 0 | 0 | 0 |
| 1.9 | 0.0117 | 0.941173 | 0.982210 | 0.958218 | 0.976718 | 0.961741 |
| 2π/3 | 0.0078 | 1.044113 | 0.918600 | 0.989863 | 0.963210 | 0.966120 |
| Slice-trap prediction (× 2c) | — | 1.0010 | 1.0844 | 0.8620 | 1.0381 | 0.9299 |
| Zero-predictor level 2c | — | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 |

Three observations.

- The failure is loud. Training accuracy itself is near zero. This matches the Round-1 statement that coprime depths make aliases loud.
- The slice-trap profile is wrong. It misses by up to 0.10 at θ = 1.9 and 0.17 at 2π/3, with the wrong sign pattern at K = 4 and K = 5.
- The two wide angles disagree with each other (0.941 vs 1.044 at K = 3). In the slice, the problem is identical after rotating by a. So the endpoint is off-slice.

The row means are 0.9640 and 0.9764, against 2c = 0.9652. The deviations shrink with K. This is what a contracting W with small W³ produces. It supports the shock's "collapse" reading. It does not establish det → 0 exactly, nor that the endpoint is a minimum.

The derivation in Section 3.4 explains why the slice trap is not the endpoint at exactly these angles.

### 5.3 Anchored {1,2,3} and 8D aggregate

Mixed {1,2,3}: alias index 0, accuracy 1.0, OOD MSE 0 at all K, for all three angles (18 of 18 runs).

| 8D regime | K=2 | 3 | 4 | 5 | 6 | Reading |
|---|---|---|---|---|---|---|
| tied T2 terminal | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | parity alias |
| tied coprime {2,3} | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | trap; fails in-distribution |
| tied mixed {1,2,3} | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | anchor works |
| tied T2 stepwise exact | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | stepwise works |
| untied T2 terminal, cyclic | 1.0 | 0.0 | 1.0 | 0.0 | 1.0 | same as tied alias |
| untied T2 terminal, repeat-last | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | no recurrence |
| untied T2 stepwise, cyclic | 0.151 | 0.0013 | 0.0208 | 0.0 | 0.0078 | anomaly |
| untied T2 stepwise, repeat-last | 0.151 | 0.0 | 0.0 | 0.0 | 0.0 | anomaly |

- **H7 (untied null) is supported.** Under terminal-only supervision, tied and untied-cyclic are indistinguishable on this table. Tying alone buys nothing; the anchor or stepwise labels do.
- **The untied stepwise rows are unexplained.** With exact step labels, each untied layer faces a linear regression onto A, so it should reach accuracy 1.0 at depth 2. It reports 0.151. I do not have loss curves. The most likely cause is under-convergence or a label-routing detail in the gym. I draw no conclusion about tying from these rows.
- The aggregate has no per-seed counts or angles, so I treat it as coarse.

### 5.4 Gradient coherence

| Regime | Gym κ | Outcome |
|---|---|---|
| 2D T2, θ = 0.65 | 1.4448 | true root |
| 2D T2, θ = 1.9 | 0.7007 | alias |
| 2D T3, θ = 0.65 | 1.0015 | true root |
| 2D T3, θ = 1.9 | 1.5677 | alias |
| 2D T4, θ = 0.65 | 0.5360 | true root |
| 2D T4, θ = 1.9 | 1.3914 | alias |
| 2D {2,3}, θ = 1.9 | 2.4837 | collapse |
| 2D {2,3}, θ = 2π/3 | 2.4726 | collapse |
| 2D {1,2,3}, θ = 2π/3 | 2.2024 | success |
| 8D tied T2 | 1.4064 | parity alias |
| 8D tied {2,3} | 2.3654 | collapse |
| 8D tied {1,2,3} | 2.0076 | success |
| 8D tied stepwise | 1.8844 | success |

- The gym's κ is not on [0, 1]. All values fit under the visit count, which is compatible with κ_raw. That is my guess, not a confirmed definition.
- My prediction "κ = 1.000 for commuting normal tied controls" is not confirmed. Under the κ_raw reading the T = 2 wide value (0.70 of a maximum 2) would contradict it. But the gym's early-training iterate is not guaranteed to be normal or to commute with the error. The honest status is: unconfirmed, possibly refuted.
- κ does not separate alias from truth. Aliased runs sit below the true-root value at T = 2 and above it at T = 3 and T = 4.
- The largest κ values belong to the collapsed runs. Coherent gradients can push coherently toward a bad endpoint. One successful run (2.2024) is nearly as high, so κ is not a failure detector either.

### 5.5 Noncommuting SO(3) witness

| Word | Alias error | Algebraic prediction |
|---|---|---|
| (AB)², (AB)³ | 0.0, 0.0 | 0 by Proposition 4 |
| BA | 1.252042 | ‖G⁻¹BAG − BA‖, nonzero unless G ∈ Z(BA) |
| A alone | 0.969861 | ‖G − I‖ |
| ABA | 0.969861 | ‖ABA(G − I)‖ = ‖G − I‖ |

The equality of the last two rows is predicted by orthogonal invariance and is observed to six digits. Commutator norm is 1.697512. If the norm is Frobenius and G is a rotation, ‖G − I‖ = 2√2·sin(γ/2) gives γ ≈ 0.70 rad; this is an inference.

The witness uses a single G. It does not probe G ∈ Z(BA), where the BA error would be exactly zero.

---

## 6. Dynamic Crisis Shock Diagnosis & Belief Revision

### 6.1 Shock clause by clause

| Shock clause | Evidence | My position |
|---|---|---|
| Cold {2,3} from near-identity fails at wide θ | [G] 12/12, 8D aggregate | Accepted |
| Endpoint is rank-deficient, det → 0 | [K] only; MSE profile compatible | Plausible; strict-minimum status open |
| Onset is θ > π/2 | Data at 0.65, 1.9, 2.094 only | Unlocated |
| T = 1 anchor repairs it | [G] 18/18 | Accepted for the toy |
| Homotopy warm start repairs it | none | Unmeasured; my Round-1 prediction for naive warm start is the opposite |
| (AB)^k leaves an infinite gauge | [G] + Proposition 4 | True, and trivial; unrelated to coprimality |
| Word-order breaking via BA or ABA is required | [G] one G | ABA yes; BA alone no (Proposition 5); "required" only if other words are deployed |

### 6.2 Hypothesis ledger

| ID | Round-1 statement (short) | Verdict |
|---|---|---|
| H1 | Root alias, Nyquist band, 1/T basins | Error law and band supported; basin fraction untested |
| H2 | Bézout identifiability | Not contradicted; no exact oracle run |
| H3 | Coprime trap at 49/27 in slice | Trap in kind supported; location refuted as the observed endpoint |
| H4 | Depth-1 anchor removes obstruction; warm start fails | Anchor supported; warm start and anneal untested |
| H5 | Slice traps are saddles, so coprime suffices | Premise supported at these θ by new derivation; conclusion refuted |
| H6 | κ blind to aliasing; mixed word removes aliases | κ = 1 unconfirmed; blindness supported descriptively; my word family untested |
| H7 | Untied null | Supported |

### 6.3 Discrepancy diagnosis

**D1. Endpoint geometry.** I extended a slice analysis to the full space on the strength of one stability computation at θ = 0. I flagged the risk in H5 ("possibly hold at some other theta") but still froze slice numbers as the headline prediction. The repair is Section 3.4. It turns a miss into a sharper test: outside θ ∈ (1.82, 2.15) the slice trap should be the endpoint, with det ≈ 1/3.

**D2. κ.** I predicted a number for a metric whose definition I did not have. The uncertainty note said so; the prediction should have been stated as conditional.

**D3. Anchor threshold.** I guessed by analogy with the circle. The actual slice computation takes a few lines and gives 0.2237.

**D4. What the shock gets wrong.** It bundles a real optimisation obstruction with an algebraic tautology and proposes a fix (BA) that has an explicit counterexample.

### 6.4 Revised picture

Three layers, each with its own remedy.

1. **Identifiability of the per-pass operator.** Single depth: T roots. Coprime depths: unique. This is settled algebra.
2. **Reachability.** Cold coprime training fails outside the principal band. A depth-1 term changes the landscape. In the slice it removes every spurious critical point at small weight.
3. **Factorisation gauge.** Unobservable from whole-pass words and harmless for whole-pass deployment. Observable only through words that break the period.

---

## 7. Concrete Design Deliverable — NACD-2 Aleph Recipe

Status: design only. Nothing here has been run on the real model. The toy evidence motivates the design; it does not validate it.

### 7.1 Architecture

No change. Ten shared core blocks, four shell/answer blocks. Unique parameters 999,352,320 (carried from Round 1). Added parameters 0. Only the number of core passes per sequence varies.

### 7.2 Depth mixture and compute match

Each sequence in a batch is assigned K ∈ {1, 2, 3} with shares (q, 1 − 2q, q).

Executed blocks per sequence are 4 + 10K: 14, 24, 34. The mean is

14q + 24(1 − 2q) + 34q = 24 for every q.

This equals the K = 2 baseline. Peak activation memory for the K = 3 sub-batch is about 34/24 of baseline per sequence.

### 7.3 Schedule

| Phase | q | Entry condition | Rationale |
|---|---|---|---|
| 1. Anchor from step 0 | 0.25 | none | Cold {2,3} failed 12/12 in the toy; never start without depth 1 |
| 2. Reduced anchor | → 0.10 floor | all gates in 7.5 pass for a preregistered window | Slice theory says small anchor weight suffices |
| 3. Anneal to zero | 0 | **disabled** until the Round-2 probe shows truth is retained | Untested |

Changes from Round 1: the anneal-to-zero option is now gated on evidence, and the collapse guard is new.

### 7.4 Objective and explicit gradients

L = Σ_K q_K · CE( shell_out( C^K( shell_in(x) ) ), y ),

with the pinned reduction (sum numerators, divide by global label count, then clip).

Let h_{K,v} be the core input at visit v of a depth-K sequence, and φ the shared core parameters. Then

g = ∂L/∂φ = Σ_K q_K Σ_{v=1}^{K} g_{K,v}, g_{K,v} = (∂C(h_{K,v}; φ)/∂φ)ᵀ · (∏_{u=v+1}^{K} J_{K,u})ᵀ · ∂CE/∂h_{K,K+1},

where J_{K,u} is the core's state Jacobian at visit u. In the linear toy this reduces to the formula in Section 3.1.

Excluded by default: applying the final label at every visit inside one unroll. It failed in GW-01 and remains an ablation arm.

### 7.5 Telemetry and gates

| Monitor | Definition | Role |
|---|---|---|
| Depth-alias spectrum | Held-out NLL at K = 1…5, read-only | **Primary.** A parity or period pattern in K flags aliasing |
| Collapse guard | Participation ratio of core-output covariance, and norm ratio ‖h_{v+1}‖/‖h_v‖ | **Primary, new.** Alarm when the rank proxy falls while depth-2 and depth-3 train losses stall |
| Cross-depth cosine κ_x | ⟨g_K, g_K′⟩ / (‖g_K‖‖g_K′‖) | Secondary; alarm only jointly with stalled losses |
| Within-depth κ | Report κ_n and κ_raw | Descriptive only; no gating |

The demotion of κ follows Section 5.4. The collapse guard follows Section 5.2: the toy's failure mode was contraction, not a silent alias.

### 7.6 Word-order audit

Write the core pass as C = B∘A with A = blocks 1–5 and B = blocks 6–10.

- **Default: off.** Any inter-block similarity gauge is absorbed by neighbouring blocks and the shells. It leaves C^K and the model's outputs unchanged at every whole-pass depth.
- **Ablation arm.** 5% of sequences exit after A in the final pass, so the executed word is A∘C^K, read by the same answer shell. This is the ABA-type word of Proposition 6.
- **Not a valid control.** Reversing the block order (BA) leaves the centraliser gauge.

The half-pass exit is not free. It asks the shell to decode two different intermediate representations. I expect a cost in terminal quality [C]; that cost is what the arm measures.

### 7.7 Controls

1. Baseline, K = 2 only.
2. Anchor-free {2,3} cold start.
3. Non-coprime sham {2,4}, dose-matched.
4. Untied 20-block matched-FLOP control with cyclic reuse.
5. Anchor anneal-to-zero arm, enabled only after the Round-2 probe.

---

## 8. Candidate Formal Theorems & Lean 4.35 Formalization Targets

No Lean code is given here; formalisation runs in a separate pass. None of these has a kernel receipt.

| ID | Statement | Notes on formalisation |
|---|---|---|
| F1 | In a group, w^m = a^m and w^n = a^n with gcd(m, n) = 1 imply w = a | Integer Bézout coefficients; powers of one element commute |
| F2 | For self-maps f, g: f² = g² and f³ = g³ imply f^k = g^k for all k ≥ 2 | Induction using k = 2i + 3j |
| F3 | There exist 2×2 real matrices A ≠ N with A² = N², A³ = N³ | Explicit witness A = 0, N = E₁₂ |
| F4 | ((ag)(g⁻¹b))^k = (ab)^k in any group | One-line rewrite |
| F5 | If g commutes with ba then (g⁻¹b)(ag) = ba | Shows BA does not fix the gauge |
| F6 | (ag)(g⁻¹b)(ag) = aba implies g = 1 | Cancellation |
| F7 | For real s and μ > 1/12, 3s² − s + μ > 0 | Discriminant |
| F8 | For real x and μ ≥ 1/4, 3x⁴ + 3x³ + 5x² + 2x + μ > 0 | Polynomial positivity; the sharp constant 0.2237 is numerical |
| F9 | The anchored stationarity expression factors as (ω − 1) times the stated bracket | Ring identity over ℂ with conjugation |
| F10 | With ω = −½ − i/(2√3): \|ω² − 1\|² + \|ω³ − 1\|² = 49/27 | Exact arithmetic in ℚ(√3) |
| F11 | C₋(0) = 26/9 and C₋(2π/3) = −1/9 | Exact evaluation |
| F12 | ‖R(α) − R(β)‖_F² = 8 sin²((α − β)/2) | Trigonometric identity |

F1–F6 are the most robust and should be attempted first. F8 with the rational bound 1/4 is the practical target; proving the sharp threshold needs a root-isolation argument.

---

## 9. Error & Repair Taxonomy & Limitations

### 9.1 Errors made

| Class | What happened | Repair |
|---|---|---|
| Slice-to-full-space overreach | Headline endpoint prediction was a slice object | θ-dependent transverse curvature; new falsifiable window |
| Metric definition mismatch | Predicted κ on a scale the gym does not use | Withdrawn as tested; both normalisations specified |
| Threshold guessed by analogy | Free-norm anchor threshold "2 to 6" | Derived: 0.2237 in the slice |
| Echo and sham readouts | Duplicate Part A; alias index 0 on collapsed runs | Count once; pair index with modulus |

### 9.2 Limitations of this monograph

- Every derivation is by hand. The curvature window endpoints come from manual trigonometry.
- Theorem 3 and the curvature formula are local to the slice or to slice critical points. I have no characterisation of the off-slice endpoint.
- I do not know the gym's loss weights, step count, learning rate, initial noise scale, or κ definition.
- The normalisation constant c is inferred from one cell and checked on the others. That check is strong for ratios and silent on absolute units.
- The 8D aggregate is binary-looking and lacks seeds and angles.
- The toy is linear with isotropic inputs. Transfer to Aleph relies on an analogy: the core pass as an operator, and agreement on a data distribution rather than as maps. Round 1 noted that Bézout on a distribution needs a closure assumption. That caveat stands.
- The recipe's central bet is that a depth-1 share helps a real model. The toy shows the anchor helps a linear operator escape a specific landscape. A one-pass Aleph may simply be a weaker model whose gradients conflict with the two-pass solution. The depth-alias spectrum and the baseline arm are there to detect that.

### 9.3 Things I checked that could have embarrassed the theory and did not

- Alias indices: nine cells, all match the nearest-root rule, including the non-obvious j = 3 at T = 4.
- The resonant T = 3 case, where identity is already a zero-loss alias.
- Equality of the "A alone" and "ABA" gauge errors.
- The μ = 0 limit of the anchor factorisation reproducing both Round-1 critical points.

---

## 10. Independent Experimental Protocol, Preregistered Falsifiers & Reproducibility

### 10.1 Round-2 action

`probe_coprime_homotopy_warmstart_escape`.

Reasons for choosing it over the alternatives:

- The 8D probe's main outputs are already in the complementary data.
- The SO(3) probe's main question is settled by Propositions 4–6 on paper; the gym could add the Z(BA) control, but that changes no decision in the recipe.
- The homotopy probe tests the one shock clause with no data, against a frozen prediction of mine that points the other way. Its result decides Phase 3 of the schedule.

### 10.2 Frozen predictions for the probe

| ID | Condition | Prediction | Falsifier |
|---|---|---|---|
| P1 | Warm start at the depth-2 alias (θ = 1.9), then add depth 3 | Truth reached in at most 1 of 6 seeds | Truth in ≥ 5 of 6 |
| P2 | Warm start at the depth-3 alias, then add depth 2 | Truth reached in at most 1 of 6 | Truth in ≥ 5 of 6 |
| P3 | Train {1,2,3} to convergence, then anneal anchor to 0 | Truth retained 6 of 6; OOD MSE 0 at K = 3…7 | Any seed leaves the truth after anneal |
| P4 | Anchor weight sweep (μ, 1, 1), near-identity init | Success for μ ≥ 0.25 | Failure at μ = 0.5 in ≥ 2 of 6 seeds |
| P5 | Target-angle continuation in small steps | Tracks the truth when steps are small; I keep the Round-1 figure (about 68.9° on the circle) as a loose guide only | Small-step continuation (≤ 20°) fails |

If P1 and P2 are falsified, the warm-start clause of H4 is wrong, the shock is right on that point, and a curriculum (depth 2, then add 3) becomes a legitimate anchor-free arm. If P3 is falsified, the anchor floor in the recipe becomes permanent.

### 10.3 Additional discriminating tests requested [P]

| ID | Test | Predicted outcome | What it separates |
|---|---|---|---|
| Q1 | Cold {2,3} at θ = 1.7 and θ = 2.5 | Endpoint det ≈ 1/3; OOD profile ≈ (1.001, 1.084, 0.862, 1.038, 0.930) in gym units | My curvature formula vs a universal rank-deficient trap |
| Q2 | At the collapse endpoint: gradient norm, smallest Hessian eigenvalue, 10× more steps | Unknown; I lean toward a slow plateau [C] | Strict minimum vs plateau near W = 0 |
| Q3 | Report det(W) and singular values at every endpoint | det near 0 at θ = 1.9, 2π/3 | Checks the shock's det → 0 directly |
| Q4 | Uniform angular initialisation, single depth T | True-root fraction 1/T ± 0.05 | H1 basin claim, still untested |
| Q5 | Gauge witness with G ∈ Z(BA) | AB error 0, BA error 0, ABA error > 0 | Proposition 5 vs the shock's BA fix |
| Q6 | Loss curves for untied stepwise rows | Not converged [C] | Artifact vs real effect |
| Q7 | κ definition disclosure, plus κ at an exactly normal commuting iterate | κ_n = 1 | Rescues or kills the Fejér claim |

### 10.4 Falsifiers for the recipe on the real model [P]

- **Anchor harms.** If NACD-2 at q = 0.25 has worse held-out NLL at K = 2 than the baseline by more than the preregistered noise band, with no gain at K = 3, the recipe is rejected.
- **No alias to fix.** If the baseline's depth-alias spectrum is already monotone and healthy at K = 3, 4, 5, the premise does not apply to Aleph and the recipe is unnecessary.
- **Sham equivalence.** If the {2,4} sham matches NACD-2 on K = 3 and K = 5 NLL, the coprime structure is not the active ingredient.
- **Untied equivalence.** If the untied matched-FLOP control matches NACD-2 at K = 3, tying is not what delivers extrapolation.

### 10.5 Reproducibility

- Receipts: observation `e25643b469742e8326af6f7b351398585c5d445398da290256456a2744208e88`; gym `1030d559a6e63ff9b808d191791d94c8c7602afa33b4ac41b52ac06c978f81ee`.
- Seeds: 11, 23, 37, 53, 71, 97.
- Inferred constants: c = 0.482620; zero-predictor level 2c = 0.965241.
- Closed forms to recompute: Sections 3.4 and 3.5. All inputs are stated; a symbolic check of C₋(θ) and the bracket factorisation takes minutes and should precede any reliance on them.
- Resources after Round 1: 10 compute units, 9 verifier calls, 39 wall minutes. The chosen probe is a 2D experiment and should fit comfortably.

### 10.6 Closing statement of confidence

- **High:** the alias error law; Bézout; the gauge algebra including the Z(BA) counterexample.
- **Moderate:** the curvature formula and its window; the slice anchor threshold.
- **Low:** the nature of the collapse endpoint; any transfer to Aleph.
- **Withdrawn:** the κ = 1 numeric claim as a tested result; the slice trap as the universal failure endpoint.

---

## Authoritative Isolated Lean 4.35 Kernel Verification Receipts

- **File:** `reports/dg_rpg_02/lean/WORLD_A_r2.lean` | **Verified:** `False` | **Evidence Label:** `lean4_kernel_check_failed` | **Theorems (12):** `GW2A.alias_count_eq_gcd, GW2A.gym_ood_pattern, GW2A.gaussian_aliases, GW2A.bezout_alias_killer, GW2A.coprime_2_3_no_alias, GW2A.coprime_unique_root, GW2A.trap_and_anchor, GW2A.gauge_invisible, GW2A.gauge_powers_invisible, GW2A.word_order_breaking, GW2A.concrete_gauge_all_depths, GW2A.nyquist_band`
- **File:** `reports/dg_rpg_02/lean/WORLD_A_r2_repaired.lean` | **Verified:** `True` | **Evidence Label:** `verified_lean_kernel` | **Theorems (12):** `GW2A.alias_count_eq_gcd, GW2A.gym_ood_pattern, GW2A.gaussian_aliases, GW2A.bezout_alias_killer, GW2A.coprime_2_3_no_alias, GW2A.coprime_unique_root, GW2A.trap_and_anchor, GW2A.gauge_invisible, GW2A.gauge_powers_invisible, GW2A.word_order_breaking, GW2A.concrete_gauge_all_depths, GW2A.nyquist_band`
