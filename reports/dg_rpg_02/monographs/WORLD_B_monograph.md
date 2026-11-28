# GoblinWorld II Monograph — GW2-B: THE LOSS FUNCTION CRISIS

> **Campaign:** `DG-RPG-02` | **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` (`effort=high`, `max_tokens=64000`)  
> **Roles:** `Alchemist -> Rat` | **Linked DG-RPG-01 Worlds:** `GW-06, GW-01, GW-02, GW-04`  
> **R1 Action:** `run_joint_ratio_grid_and_state_specific_readout` (`d3ec39fe54be`) | **R2 Action:** `probe_causal_retention_and_value_aware_linear` (`c892199d9ef0`) | **Trajectory SHA-256:** `271b3291460b9353211daf5e722eb11ab8f81971f319a8dbad5a4db57aea2225`

# GoblinWorld II Monograph — GW2-B, Round 2: The Loss Function Crisis

**Role: Rat.** My job this round is to attack my own Round-1 arguments with the authoritative gym numbers. No Lean code is written here, no Lean receipt was returned (`lean4_kernel_receipt: null`), and no claim below is Lean-verified.

## 1. Executive Summary & Scientific Crisis State

Two of my Round-1 predictions failed outright, one hypothesis I expected to reject survived its preregistered falsifier, and three closed forms matched the gym to within a few percent.

**What failed.**

- I predicted that free state-specific readouts would leave the operator visibly unidentified (operator error ≥ 0.1, transported OOD ≤ 0.5). On narrow angles the gym shows OOD accuracy 1.000 across the whole grid, with OOD MSE ≤ 5.7e-5.
- I predicted that gradient-norm matching would change the shuffle gap by less than 0.15. It erased the gap at low weight: 0.678 → 0.000 at w = 0.25.
- I mapped my dose parameter λ to the grid ratio lam_r/lam_s. That mapping is wrong for the convex grid.

**What survived or was sharpened.**

- The dose law λ/(4+λ) holds in shape in the additive weight sweep, within 1.5% at three weights.
- The convex grid obeys a different law that I derive below: OOD MSE = lam_r² × 0.142158, within 0.6% at five points.
- A shuffled auxiliary contracts the operator as |m|² = 1 − w/2. This matches four weights within 2.6% with no fitted parameter, under one normalization assumption.
- The gcd/principal-root hypothesis (H6) predicted the wide-angle collapse. Terminal-only training scores 0.0039 at θ = 2π/3.

**The crisis in one sentence.** A free visit readout removes the idempotence floor by making the auxiliary term vacuous, so the arm silently becomes terminal-only training and inherits its root alias {A, −A}. It succeeds on narrow angles only because the near-identity basin happens to contain A.

**Rat findings on the controls themselves.**

- The shuffle-gap gate accepts terminal-only (no auxiliary at all), accepts the alias-blind state-specific arm, and accepts the norm-matched *shuffled* sham at two of four weights.
- Norm matching makes repeated-terminal and shuffled labels indistinguishable (MSE within 3.2%), which I argue is an artifact of the matching rule.
- Accuracy is a ceiling-prone function of MSE and hides 100× differences.
- The follow-up "receipt" hash equals the gym source hash, and two of its three blocks duplicate Round 1.

**Round-2 action:** `probe_causal_retention_and_value_aware_linear`. It is the only candidate whose target (value sufficiency, H5, the shock's nuisance-hijack assertion) has no numeric receipt.

**Open anomaly:** exact stepwise supervision fails in 1 of 6 wide-angle seeds. My theory does not explain it.

## 2. Pinned Grounding & Evidence Taxonomy

| Tag | Meaning | Examples this round |
|---|---|---|
| **[S]** | Pinned source, not re-verified by me | GW-06 Lean receipts for RT unsatisfiability; seed-137 toy; Aleph spec, 999,352,320 unique parameters |
| **[G]** | Authoritative gym number | Everything quoted in §5 |
| **[D]** | Hand derivation, this turn or Round 1, not machine-checked | Propositions in §3 |
| **[F]** | Post hoc fit of a [D] law to [G] numbers | Dose-law tables in §5 |
| **[I]** | Inference about the gym's configuration | d = 2, T = 2, near-identity initialization |
| **[C]** | Conjecture | Norm-matching mechanism; transfer to Aleph |
| **[P]** | Preregistered prediction | §10 |

**Receipts.**

- Round-1 observation: `observation_sha256 = d3ec39fe54be4e4589f5baab163b422d2d6826a961c5f8bc544042becc3a440d`
- Gym source: `source_gym_sha256 = 3f09b5e26d96afb83ca0b369733ec1a479e00467a9b26711606483f69c5a471f`
- Follow-up `test_shuffled_negative_control_gate`: `receipt_sha256 = 3f09b5e2…471f`

The follow-up receipt hash is identical to the gym source hash, so it identifies the code, not the output. The follow-up's `joint_lam_s_lam_r_grid` and `wide_angle_alias_breaking_control` blocks are byte-identical to Round 1. I count only the weight sweep as new evidence.

**Configuration inferences [I].** These are reconstructions, not reported facts.

- *Dimension and angle.* The reported defect ‖G² − G‖_F = 1.711726 equals √2 · 2 sin(0.65) = 1.711725. This fits a 2×2 rotation with terminal angle 1.3 rad to six digits.
- *Depth.* The dose-law constant 4 and the shock's alias pair both indicate T = 2.
- *Test set size.* Accuracies are multiples of 1/256 (0.0039 = 1/256), so the test set has 256 points and accuracy is a tolerance hit rate.
- *Initialization.* Zero seed variance on narrow angles and 6/6 failure on wide angles indicate a near-identity or otherwise sign-biased initialization. A random-sign initialization would split seeds about evenly.

**What the gym did not report.** Loss values, operator error, learned phase or modulus, per-seed values, the loss definitions for lam_s and for the aux sweep, the norm-matching rule, the OOD readout rule for the state-specific arm, and the wide-angle auxiliary weight. Every statement that needs one of these is tagged [I] or [C].

**Role note.** The archivist memory records Round 1 under the role "Alchemist". This round's mandate is Rat, so I treat the Round-1 text as an opponent's draft.

## 3. General Mathematical Theory & Proofs

Setup: clock-free tied linear cell h_t = Mᵗx, target operator A, E[xxᵀ] = I unless stated. A supervision family is a set of triples (t, R_t, G_t) asking R_t Mᵗ = G_t. All results are [D].

### 3.1 Three separate criteria

- **Compatibility (C):** the zero-loss set Z = {M : R_t Mᵗ = G_t ∀t} is non-empty.
- **Identifiability (I):** Z = {A}.
- **Trainability (T):** the optimizer's trajectory from the actual initialization converges to A.

My Round-1 error was to argue from (I) to an observable prediction without (T). The gym separates them cleanly: free readouts satisfy (C), fail (I), and pass or fail (T) depending on the angle.

### 3.2 Compatibility of repeated-terminal labels

**Proposition 1 (quotient idempotence, from Round 1).** If RMᵗ = G for t = 1..T, T ≥ 2, with a shared R, then RM(M − I) = 0 and RMᵗ = RM for all t ≥ 1. With injective R this forces M² = M.

The Round-1 lower bound for T = 2, R = I, with δ = ‖G² − G‖_F and c = √(1 + 4‖G‖²_op), is

$$\mathcal L_{\rm RT}\ \ge\ \Big(\tfrac{\sqrt{c^2+4\delta}-c}{2}\Big)^2 .$$

For the gym's defect δ = 1.711726 and ‖G‖_op = 1 this gives 0.3635.

For the inferred configuration (g = e^{1.3i}, two conjugate eigenvalues) I solved the scalar stationarity equations by hand and obtained m ≈ 0.9585·e^{0.781i}. The corresponding floor is ≈ 0.3235 per eigenvalue, ≈ 0.647 in Frobenius units. This respects the bound. It is hand arithmetic, good to roughly ±0.01.

### 3.3 Vacuity of free readouts

**Proposition 2 (vacuity).** Let the terminal readout be pinned and injective, and let R_t be free for some t < T. For every invertible M, the choice R_t = G_t M⁻ᵗ zeroes the depth-t term. Hence Z (projected to M) is unchanged by adding or removing that term.

*Proof.* R_t Mᵗ = G_t M⁻ᵗ Mᵗ = G_t. ∎

**Corollary.** RT with a free visit readout is compatible for every invertible target, and identifies exactly what terminal-only identifies. Removing the floor and removing the information are the same act.

**Corollary (tied readouts).** The Round-1 cocycle tie R_t = R_T M^{T−t} turns an RT term into a copy of the terminal term. It is compatible and adds no identification either.

### 3.4 Identifiability: the gcd law

**Proposition 3.** Let A be invertible and readouts pinned and injective at depth set S, with g = gcd(S). Then Z = {M : M^g = A^g}.

*Proof.*

- (⊇) If M^g = A^g, then Mᵗ = (M^g)^{t/g} = Aᵗ for every t ∈ S.
- (⊆) Some Mˢ = Aˢ is invertible, so M is invertible. By Bézout, g = Σ uᵢsᵢ − Σ vⱼtⱼ with non-negative integers and sᵢ, tⱼ ∈ S. Then M^{Σuᵢsᵢ} = M^{Σvⱼtⱼ} M^g. The outer powers equal the corresponding powers of A, so M^g = A^{−Σvⱼtⱼ} A^{Σuᵢsᵢ} = A^g. ∎

When A^g has distinct eigenvalues, M is a polynomial in A^g, and each eigenvalue of M is an eigenvalue of A times a g-th root of unity, subject to realness. For a 2×2 rotation and g = 2, Z = {A, −A}.

**The shock's alias.** With M = −A: M² = A², and R₁ = A²M⁻¹ = −A gives R₁M = A². Both terms are zero. At depth 3, M³ = −A³, so every output is sign-flipped.

**Obstruction (no label-free cure).** The map M ↦ −M preserves every even-depth prediction. If only depth-2 data exist, no regularizer that is a function of the data and M alone can prefer A over −A except through a prior. A "closest to identity" prior selects the principal root, which is wrong whenever |θ| > π/2.

### 3.5 Trainability: the principal-root basin

**Proposition 4 (sector basins, normal family).** Restrict M to the rotation-scaling family, m ∈ ℂ, with a = e^{iθ} and loss f(m) = |m^T − a^T|². Under gradient flow, the rays arg m = θ + π/T + 2πj/T are invariant. Every trajectory starting in an open sector between adjacent rays converges to the unique root in that sector. From m₀ = 1 the limit is a iff |θ| < π/T.

*Proof sketch.* Write m = r·e^{i(θ+ψ)}. Then f = 1 − 2rᵀcos(Tψ) + r^{2T}.

- Angular flow: ψ̇ = −2T r^{T−2} sin(Tψ). This vanishes on the rays and drives ψ monotonically to 0 inside the sector.
- Radial flow: ṙ = 2T r^{T−1}(cos Tψ − rᵀ).
- The only critical points are 0 and the T roots. While cos Tψ < 0, r shrinks. Integrating dχ/d ln r with χ = Tψ shows r shrinks by at most the finite factor (sin χ₀)^{1/T} before χ crosses π/2, after which r grows. So no interior trajectory reaches 0. ∎

For T = 2 the origin is a linear saddle whose stable manifold is exactly the boundary line. The basin of A is the half-plane Re(m·ā) > 0.

At θ = 2π/3, cos θ = −1/2 and identity lies in the basin of −A = Rot(−60°). The full-matrix, discrete-time, adaptive-optimizer version is a conjecture [C].

### 3.6 Dose laws, each tied to its loss

Linearize near the identity: g = 1 + η, m = 1 + ε, T = 2.

| Loss | Minimizer deviation ε − η/2 | Prediction |
|---|---|---|
| Additive: \|m² − g\|² + w\|m − g\|² | wη / (2(4+w)) | OOD MSE ∝ (w/(4+w))² |
| Convex mixture: lam_s·L_step + lam_r·L_RT, lam_s + lam_r = 1 | 0.1·lam_r·η | OOD MSE ∝ lam_r² |
| Shuffled aux (exact, unit-modulus g): \|m² − g\|² + w\|m\|² | phase exact, \|m\|² = 1 − w/2 | depth-3 MSE = (1 − (1 − w/2)^{3/2})² per unit power |

*Convex mixture derivation.* The stationarity condition is

lam_s[(ε − η/2) + 2(2ε − η)] + lam_r[(ε − η) + 2(2ε − η)] = 0.

This reduces to 5ε = (2.5·lam_s + 3·lam_r)η, so ε = η/2 + 0.1·lam_r·η. The error is linear in lam_r because both terms share the same design and differ only in targets. Pure RT gives the over-rotation factor 1.2 = 3T/(2T+1).

*Shuffled derivation.* A shuffled label is uncorrelated with the input, so its term reduces to w|m|² plus a constant. Setting the derivative in |m|² to zero gives 2(|m|² − 1) + w = 0.

### 3.7 Norm matching is content-blind by construction [C]

Suppose the matched update is g_term + w·κ·ĝ_aux, with ĝ_aux a unit vector. A fixed point requires ‖g_term‖ = wκ whatever the auxiliary's content. For a complex scalar mode, both the terminal Hessian and the depth-3 error are isotropic in the displacement Δ. With ‖g_term‖ = 8|Δ| and depth-3 squared error 9|Δ|²:

$$\text{MSE}_{\rm OOD}=\tfrac{9}{64}\kappa^2w^2\quad\text{for every incompatible auxiliary.}$$

So the test "does the shuffle gap survive norm matching?" cannot separate content from norm for harmful auxiliaries. The update is also not the gradient of any loss, so its fixed points are not minimizers.

### 3.8 Anchors: identifiability is not enough

**Proposition 5 (weak-anchor trap).** For f(m) = |m² − a²|² + μ|m − a|² with |a| = 1, the stationarity condition factors as (m − a)[μ + 2m̄(m + a)] = 0. Non-global critical points exist iff μ ≤ 1/2. They lie at m = s·a with 2s² + 2s + μ = 0. The point s₋ = (−1 − √(1−2μ))/2 ∈ (−1, −½) is a strict local minimum within the normal family.

*Proof.*

- The imaginary part of 2|m|² + 2m̄a + μ = 0 forces m = s·a with s real. The discriminant of the quadratic in s is 4 − 8μ.
- Radially, f′(s) = 2(s − 1)[2s(s+1) + μ] changes sign from − to + at s₋.
- Tangentially, ∂²f/∂ψ² = 8s² − 2μ|s| > 0 because 4|s| > 2 > μ. ∎

At μ = 0.25: s₋ = −0.854 and f = 0.933, against a global minimum of 0. At μ = 1 (equal-weight stepwise) no spurious critical point exists in this family. Globally identifying losses can still trap the optimizer near −A when the anchor is weak.

### 3.9 Value sufficiency and causal retention

Let h ~ (0, Σ), with value read through horizons k as c_kᵀh, c_k = J_kᵀw. Stack O = [c_kᵀ] and set W_v = OᵀO.

**Proposition 6 (Eckart–Young).** Over rank-r linear memories ĥ = DEh, min E‖O(h − ĥ)‖² equals Σ_{i>r} σᵢ²(OΣ^{1/2}). This is zero iff r ≥ rank(OΣ^{1/2}).

**Proposition 7 (predictive failure).** The predictive optimum is the top-r eigenprojector P_r of Σ. Its value error is ‖OΣ^{1/2}(I − P_r)‖²_F. Predictive retention is value-sufficient iff OΣ^{1/2}(I − P_r) = 0. The rank condition r ≥ rank O is not sufficient.

*Counterexample.* Σ = diag(1, ε), w = e₂, r = 1. P_r keeps e₁, so value R² = 0. The value-aware memory keeps e₂ and has zero error.

*Nuisance threshold.* A nuisance mode of variance σ_n² displaces a value mode of variance σ_v² from a rank-limited predictive memory exactly when σ_n² > σ_v².

**Causal form.** For an orthogonal projector P with Q = I − P, the interchange h̃ = Ph + Qh′ (h′ independent) changes the value by variance 2cᵀQΣQc. This is zero iff Σ^{1/2}Qc = 0. For Σ ≻ 0 that means c ∈ range(P).

## 4. Counterexamples, Obstructions & Sharp Thresholds

| # | Target of attack | Counterexample or obstruction | Status |
|---|---|---|---|
| C1 | "Zero ID loss with free readouts shows recurrent computation" | M = −A, R₁ = −A at θ = 2π/3: zero loss, depth-3 sign flip | Algebra [D]; outcome [G] 0.0039 |
| C2 | "Narrow-angle OOD 1.000 means the operator is identified" | Same loss, same arm, θ past π/2: collapse. Success was basin selection | [G] + Prop. 4 |
| C3 | "Beating shuffled certifies the auxiliary" | Terminal-only (no aux) has the identical gap at every weight; norm-matched shuffled sham is accepted at w = 0.25 and 0.5 | [G] |
| C4 | "Norm matching isolates label content" | Matched RT and matched shuffled agree within 3.2% in MSE at all four weights | [G]; mechanism [C] |
| C5 | "Rank ≥ value-observability rank makes predictive loss sufficient" | Σ = diag(1, ε), w = e₂, r = 1 | [D]; unmeasured |
| C6 | "An identifying loss is a trainable loss" | Weak anchor μ < ½ leaves a local minimum at s₋·a | [D]; unmeasured |
| C7 | My own DG-RT gate | If the defect is measured on the model, RT pressure lowers the measured defect, which opens the gate further | [D] argument |
| C8 | My own dose normalization | Dividing by tr(QΣ) rewards discarding nothing and blows up on tiny-variance complements | [D] argument |
| C9 | "A label-free regularizer can break the alias" | M ↦ −M symmetry of even-depth data (§3.4) | [D] |

**Sharp thresholds claimed.**

| Quantity | Threshold | Regime of validity |
|---|---|---|
| Single-depth terminal training reaches A from identity | \|θ\| < π/T (π/2 at T = 2) | Normal family, gradient flow |
| RT compatible | G² = G on the readout quotient | Linear, clock-free, shared readout |
| Operator identified | gcd of pinned-readout depths = 1 | A invertible |
| Depth-1 anchor free of spurious minimum | μ > ½ per unit terminal weight | T = 2, normal family, \|a\| = 1 |
| Shuffled-aux contraction formula valid | w < 2 | T = 2, unit-modulus target |
| Predictive memory retains a value mode | its variance ranks in the top r | Diagonal, commuting case |

**Self-attack on C7.** At the gym's defect a gate exp(−βδ²) with β = 4 passes about 8e-6 of the weight. The gate then reduces RT to nothing when it would harm, and RT is content-free when it would not. DG-RT is therefore a safety interlock, not a new objective, and I demote it.

## 5. Authoritative External CPU Gym Analysis

All numbers are from observation `d3ec39fe…440d` and gym/receipt `3f09b5e2…471f`. The label is `constructed_mechanistic_control_cpu`. Each cell is a six-seed mean.

### 5.1 Additive weight sweep: the λ/(4+λ) law

Shared-readout RT, OOD MSE, normalized to the w = 1 value 0.142158.

| w | OOD MSE [G] | Normalized | (5w/(4+w))² [D] | Deviation |
|---|---|---|---|---|
| 0.25 | 0.012317 | 0.08664 | 0.08651 | +0.2% |
| 0.5 | 0.044104 | 0.31025 | 0.30864 | +0.5% |
| 1.0 | 0.142158 | 1 | 1 (anchor) | — |
| 1.5 | 0.260316 | 1.83117 | 1.85950 | −1.5% |

The functional form was preregistered. The identification of the sweep as "terminal + w·aux" is post hoc, and the normalization uses one data point. The fit tests the shape only. The gym reports neither phase nor modulus, so the over-rotation sign and the factor 1.2 are untested.

### 5.2 Convex grid: the lam_r² law

| lam_r | OOD MSE [G] | lam_r² × 0.142158 | Deviation | Round-1 mapping (λ = ratio) |
|---|---|---|---|---|
| 0.25 | 0.008835 | 0.008885 | −0.6% | fails |
| 0.33 | 0.015408 | 0.015481 | −0.5% | fails |
| 0.50 | 0.035434 | 0.035540 | −0.3% | fails |
| 0.67 | 0.063713 | 0.063815 | −0.2% | fails |
| 0.75 | 0.079878 | 0.079964 | −0.1% | fails |

The two blocks cannot be the same objective. At equal auxiliary weight 0.25 the sweep gives normalized MSE 0.0866 and the grid gives 0.0621. The terminal-weight reading of lam_s misses the grid by 39% at lam_r = 0.25. So lam_s most plausibly weights true stepwise labels [I].

H3's falsifier, read with my Round-1 mapping, fires. Read with the correct loss, it does not. I report both and do not claim a clean confirmation.

The Round-1 band "shared readout at λ = 1: OOD accuracy 0.10–0.40" holds on the grid at ratio 1 (0.2852). It fails in the sweep at w = 1 (0.0612).

### 5.3 Shuffled auxiliary: the contraction law

| w | \|m\|² = 1 − w/2 | Predicted depth-3 MSE [D] | Observed [G] | Ratio |
|---|---|---|---|---|
| 0.25 | 0.875 | 0.03295 | 0.032095 | 0.974 |
| 0.5 | 0.75 | 0.12284 | 0.119941 | 0.976 |
| 1.0 | 0.5 | 0.41789 | 0.410486 | 0.982 |
| 1.5 | 0.25 | 0.76563 | 0.766574 | 1.001 |

No parameter is fitted. The comparison assumes MSE is per unit signal power and that OOD means depth 3. The gym confirms neither. Under the same assumptions my hand-computed pure-RT value is ≈ 0.148 against the observed 0.142158, about 4% high.

These agreements bear on H7. Trained runs sit on closed-form minimizers, so the damage is a property of the minimizer and not a transient. No training-length sweep was run, so I mark H7 "disfavored", not rejected.

### 5.4 Norm-matched arms

| w | Matched RT | Matched shuffled | Matched exact | RT / w² | Shuffled / exact |
|---|---|---|---|---|---|
| 0.25 | 0.000411 | 0.000412 | 3e-6 | 0.006576 | 137 |
| 0.5 | 0.001647 | 0.001660 | 1.4e-5 | 0.006588 | 119 |
| 1.0 | 0.006623 | 0.006748 | 5.5e-5 | 0.006623 | 123 |
| 1.5 | 0.014977 | 0.015457 | 1.22e-4 | 0.006656 | 127 |

Three facts follow.

- Matched RT ≈ matched shuffled within 3.2%.
- Matched MSE ∝ w² within 1.2%.
- Matched exact labels sit about 125× lower in MSE, yet are not zero and also scale as w².

The first two are what §3.7 predicts. The third shows that label content does matter at matched norm, but that accuracy cannot see it at w ≤ 0.5, where every matched arm scores ≥ 0.996.

**Verdict on H4.** Its preregistered falsifier required a matched gap ≥ 0.5 in 5 of 6 seeds. Mean matched gaps (exact minus shuffled accuracy) are 0.000, 0.004, 0.190 and 0.490. The falsifier is not met, and H4 is not rejected by the test I wrote. My competing prediction (gap change < 0.15) is falsified. Content dependence shows in MSE, but I identified that metric only after seeing the data.

### 5.5 Other Round-1 predictions for this action

| Prediction | Result |
|---|---|
| Shuffled OOD accuracy ≤ 0.25 | Fails at w = 0.25 (0.3216); holds at 0.5, 1.0, 1.5 |
| RT OOD accuracy in [0.05, 0.40] | Fails at w = 0.25 (0.5781) and w = 1.5 (0.0377); holds at 0.5 and 1.0 |
| RT sits between exact and shuffled | Holds at all four weights |
| Per-seed shuffle gap ≥ 0.6 in ≥ 5/6 seeds | Unverifiable: per-seed values not reported. Mean gaps 0.678, 0.926, 0.975, 0.986 |
| True stepwise OOD ≥ 0.95 in 6/6 seeds | Holds on narrow angles; 5/6 on wide |

### 5.6 Gate audit

| Arm | Gate accepts (of 4 weights) | Should it? |
|---|---|---|
| terminal_only | 4 | No auxiliary present; acceptance is meaningless |
| stepwise_exact | 4 | Gap over terminal-only is 0.0 at every weight |
| terminal_repeated_state_specific | 4 | Alias-blind; 0.0039 on wide angle |
| norm_matched_stepwise_shuffled | 2 (w = 0.25, 0.5) | No. This is the sham |
| norm_matched_terminal_repeated | 2 (w = 0.25, 0.5) | No. Labels are incompatible |
| terminal_repeated_shared | 0 | Correct rejection |

The gate behaves as "beats unmatched shuffled and is not worse than terminal-only". It therefore measures how much harm the unmatched shuffled arm does. On narrow angles exact stepwise gives zero benefit over terminal-only, so this regime cannot demonstrate a benefit of any auxiliary.

### 5.7 Wide-angle control (θ = 2π/3, depth-3 accuracy)

| Arm | Mean | Std | Reading |
|---|---|---|---|
| terminal_only | 0.0039 | 0.0043 | Root alias −A, as H6 predicted |
| stepwise_exact | 0.8333 | 0.4082 | Exactly five seeds at 1.0 and one at 0.0 |
| stepwise_shuffled | 0.0039 | 0.0043 | No content |
| terminal_repeated_shared | 0.0039 | 0.0043 | Floor plus alias |
| terminal_repeated_state_specific | 0.0039 | 0.0043 | Vacuous aux; equals terminal-only |

The state-specific arm equals terminal-only in both regimes, as Proposition 2 requires.

**Anomaly A1.** The failed stepwise seed is unexplained. At equal weights the normal-family landscape has no spurious critical point (Prop. 5 with μ = 1). Candidate causes:

- Non-normal directions of the full 2×2 parametrization.
- A wide-angle auxiliary weight below ½, which is not reported.
- Insufficient training time.

I do not choose among them.

### 5.8 Accuracy is a function of MSE

Across all 18 non-saturated cells, in every arm, accuracy decreases monotonically in MSE to within seed noise. For example, 0.014977 → 0.5234, 0.015408 → 0.5273 and 0.015457 → 0.5104. Accuracy saturates at 1.0 below MSE ≈ 0.0017. It carries no information beyond MSE and conceals the 125× content effect.

## 6. Dynamic Crisis Shock Diagnosis & Belief Revision

**Shock:** `state_specific_readout_alias_blindspot`.

**Diagnosis.** The shock is the conjunction of Propositions 2, 3 and 4.

- A free visit readout makes the RT term vacuous.
- What remains is single-depth terminal training, whose zero-loss set is {A, −A}.
- The near-identity start selects whichever root has cos of its angle positive: A at narrow angles, −A at 2π/3.

The "elimination of the floor" and the "collapse" are one mechanism seen in two regimes.

**What I had right.** The alias exists. The loss does not identify the operator. Single-depth terminal success reflects principal-root selection.

**What I had wrong.** I assumed the alias would show up as measurable operator error in the default regime. I also assumed a continuum of aliases (all invertible M), whereas a pinned terminal readout leaves a finite root set.

**Belief table.**

| Hypothesis | Round-1 credence | Round-2 credence | Reason |
|---|---|---|---|
| H1 floor exists and is quadratic at small defect | ~0.90 | ~0.90 | ID accuracy 0.1523 at pure RT; value still unmeasured |
| H2 structural (loss does not identify) | ~0.85 | ~0.95 | Arm equals terminal-only in every cell |
| H2 behavioral (visible failure by default) | ~0.60 | falsified on narrow angles | OOD 1.000 |
| H3 dose shape | ~0.60 | ~0.90 additive; mapping wrong on grid | §5.1–5.2 |
| H4 norm-not-content | ~0.20 | ~0.35 for harm magnitude, ~0.05 for benefit | Falsifier not met; 125× MSE content effect |
| H5 predictive suffices | ~0.15 | ~0.10 | Counterexample is algebra; still no data |
| H6 gcd / basin | ~0.75 | ~0.90 | Wide-angle terminal-only 0.0039 |
| H7 transient | ~0.15 | ~0.07 | Minimizer laws fit within 1.5–2.6% |

The credences are judgment, not computed posteriors.

**The second half of the shock.** The statement that predictive losses are "hijacked by high-variance nuisance modes" came with no numbers. It agrees with Proposition 7, which is why I must not count it as confirmation: an assertion that matches my prior is the cheapest kind of evidence to over-weight. The Round-2 action exists to put a number on it.

## 7. Concrete Design Deliverable

### 7.1 Architecture and base recipe (unchanged)

Aleph direct-A: width 2048, 4 shell-and-answer blocks, 10 shared core blocks, 2 core passes, 1 answer pass, tied head.

- **unique_params = 999,352,320**, carried from the pinned design and not re-derived this turn.
- **added_params = 0.**
- Base objective: final-visit cross-entropy with the pinned AdamW recipe.

Nothing in the gym motivates adding an auxiliary loss to Aleph. The one regime where an auxiliary helped (wide angle, true stepwise labels) requires ground-truth intermediate targets that language-model training does not supply.

### 7.2 Objective catalogue with explicit gradients

Notation: e_t = RMᵗx − y_t.

**(O1) Shared-readout stepwise, SW.** Recommended whenever true intermediate labels exist.

$$\mathcal L_{\rm SW}=\sum_{t=1}^{T}w_t\|RM^tx-y_t\|^2,\qquad
\nabla_M\mathcal L_{\rm SW}=\sum_t 2w_t\sum_{j=0}^{t-1}(M^j)^\top R^\top e_t\,(M^{t-1-j}x)^\top .$$

- Compatible and identifying (depth 1 ∈ S).
- Constraint from Prop. 5: depth-1 weight ≥ ½ of the terminal weight.
- Evidence: 6/6 narrow, 5/6 wide.

**(O2) Alias-breaking depth-diverse terminal, AB-DDT.** Same gradient restricted to a depth set with gcd 1, such as {2, 3}.

- Identification is Prop. 3.
- The landscape is unstudied. At m = −a the gradient is non-zero (6a² in Wirtinger form), so −A is at least not stationary.

**(O3) Sparse depth-1 anchor.** New this round.

$$\mathcal L=\|M^2x-y_2\|^2+\mu\,\mathbb 1_{\rm anchor}\|Mx-y_1\|^2,\qquad
\nabla_M\mathcal L=2\big[M^\top e_2x^\top+e_2(Mx)^\top\big]+2\mu\,\mathbb 1_{\rm anchor}\,e_1x^\top .$$

- Requires μ·(anchor fraction) > ½ in effective weight.
- Falsifiable by a μ sweep (§10).

**(O4) Value-observability retention, VOR.** With r = h − DEh and W_v = Σ_k J_kᵀwwᵀJ_k, w stop-gradiented:

$$\mathcal L_{\rm VOR}=\mathbb E\,r^\top W_vr,\qquad \nabla_D=-2W_v\,r\,(Eh)^\top,\qquad \nabla_E=-2D^\top W_v\,r\,h^\top .$$

- Optimum given by Prop. 6.
- Known weakness: if w is learned jointly and is wrong early, W_v discards coordinates that matter later.
- Required sham: VOR with a shuffled w.

**(O5) Dose-normalized interchange retention with floor, DNIR-τ.** With Q = I − P and c = Jᵀw:

$$\mathcal L=\frac{2c^\top Q\Sigma Qc}{\operatorname{tr}(Q\Sigma)+\tau},\qquad
\nabla_P\,[2c^\top Q\Sigma Qc]=-2\big(cc^\top Q\Sigma+\Sigma Qcc^\top\big),\qquad \nabla_P\operatorname{tr}(Q\Sigma)=-\Sigma .$$

- The floor τ repairs C8.
- Required sham: a random subspace of equal rank and equal dose.

### 7.3 Retired or restricted

| Objective | Disposition | Reason |
|---|---|---|
| RT through shared readout | Forbidden | Incompatible; damage 0.142158·(5w/(4+w))² in the gym |
| Free visit readouts as evidence | Forbidden as evidence | Vacuous (Prop. 2) |
| DG-RT | Demoted to interlock | Self-fulfilling if model-measured (C7) |
| TTS visit weighting | Default off | Compatible, no identification |
| Predictive full-state retention | Not a value proxy | Prop. 7 |
| Norm matching as content control | Not accepted as a control | §3.7 |

### 7.4 Acceptance gate v2

An auxiliary is accepted only if all four hold:

1. Strictly lower OOD MSE than terminal-only in a regime where terminal-only fails, in ≥ 5 of 6 seeds.
2. It beats a shuffled arm trained under the identical weighting or matching rule.
3. Relative operator error < 1e-2.
4. Evaluation uses a transported readout, never a refit one.

Under gate v2, nothing in the narrow-angle sweep would be accepted. That is the correct outcome, because terminal-only already scores 1.0 there.

### 7.5 Transfer caveat

Every threshold above is for a linear, apparently d = 2, T = 2 control. For Aleph, the only transferable recommendations are negative ones, all conjecture [C]:

- Do not add tied-head cross-entropy at visit 1.
- Do not read per-visit probes as evidence of iterative computation.
- Do not use a predictive retention loss as a stand-in for value retention.

## 8. Candidate Formal Theorems & Lean 4.35 Formalization Targets

No Lean code is given and none of these is verified. The source reports two kernel receipts for RT unsatisfiability in GW-06 [S]. I did not re-check them and they do not cover anything below.

| ID | Statement (informal) | Expected difficulty | Main ingredients |
|---|---|---|---|
| L1 | Vacuity: for invertible M and any G there is R with RMᵗ = G | Trivial | Matrix inverse |
| L2 | Alias instance: for M = −A, M² = A² and (−A)M = A², while M³ = −A³ | Trivial | Ring identities over a commutative ring of matrices |
| L3 | gcd law: if Mˢ = Aˢ and Mᵗ = Aᵗ with A invertible, then M^{gcd(s,t)} = A^{gcd(s,t)} | Moderate | Bézout in ℕ with sign split, invertibility of M from Mˢ |
| L4 | Quotient idempotence: RM = RM² implies RMᵗ = RM for t ≥ 1 | Easy | Induction |
| L5 | Defect bound: ‖G² − G‖ ≤ c√L + L with c² = 1 + 4‖G‖² | Moderate | Submultiplicative norm, Cauchy–Schwarz on two terms |
| L6 | Anchor critical points: for real s, 2s² + 2s + μ = 0 has a real root iff μ ≤ ½ | Easy | Discriminant |
| L7 | Convex mixture minimizer: ε = η/2 + 0.1·lam_r·η minimizes the linearized loss | Easy | Real quadratic minimization |
| L8 | Shuffled contraction: (ρ − 1)² + wρ over ρ ≥ 0 is minimized at ρ = 1 − w/2 for w ≤ 2 | Easy | Real quadratic |
| L9 | Predictive counterexample: with Σ = diag(1, ε), 0 < ε < 1, the top eigenprojector annihilates e₂ | Easy | 2×2 computation |
| L10 | Sector invariance for the gradient flow of \|mᵀ − aᵀ\|² | Hard | ODE invariance; likely out of scope for a first pass |

Recommended order for the parallel pass: L2, L1, L4, L6, L8, L3, L5.

L3 has a subtlety. The natural-number Bézout form needs the subtraction split used in §3.4, and commutation is only between powers of the same matrix.

L10 and Proposition 6 (Eckart–Young) should not be attempted unless the library already provides the singular value machinery. I would state them as assumptions, not fake a proof.

## 9. Error & Repair Taxonomy & Limitations

| Error class | What happened | Repair |
|---|---|---|
| Identifiability/selection conflation | Predicted visible operator error under free readouts; gym showed 1.000 on narrow angles | Separate C, I and T criteria; test the π/T threshold directly |
| Non-discriminating control | Predicted the shuffle gap would survive norm matching; it vanished at low weight | Compare against a same-rule shuffled arm; use MSE; state that H4 survived its test |
| Parametrization mismatch | Applied λ/(4+λ) to a convex grid | Tie every law to an explicit loss; request loss definitions |
| Metric ceiling | Accuracy hides 100× MSE differences | MSE and operator error as primary endpoints |
| Evidence double counting | Follow-up duplicates Round-1 blocks; receipt hash is the source hash | Count only new blocks; ask for output hashes |

**Limitations.**

1. **Post hoc fits.** The convex-grid law, the contraction-law comparison, the norm-matching mechanism and the configuration inferences were all made after seeing the data. The fits are tight, which reduces but does not remove the risk of forking paths. Only the λ/(4+λ) form and the 1 − λ/2 radius were written down in advance.
2. **Normalization dependence.** The absolute shuffled-law match depends on a normalization I cannot verify.
3. **Hand arithmetic.** The RT floor 0.647 and the minimizer 0.9585·e^{0.781i} were solved by hand iteration. Treat them as ±1–2%.
4. **Normal-family proofs.** Propositions 4 and 5 are proved only for rotation-scalings. Anomaly A1 may live exactly in the directions I excluded.
5. **Unmeasured mechanisms.** No phase, modulus, operator error or loss value was reported. The over-rotation sign, the mechanistic core of H3, is still untested.
6. **Small scale.** Six seeds, d = 2, T = 2, linear. Nothing here licenses a quantitative claim about a 10⁹-parameter nonlinear model.
7. **Inferred initialization.** The basin story assumes a near-identity start that the receipt does not state.
8. **Role limits.** I have not seen sealed confirmation roots, and I do not certify my own derivations. Every [D] item needs an independent check.

## 10. Independent Experimental Protocol, Preregistered Falsifiers & Reproducibility

Budget: 10 compute units, 9 verifier calls, 39 wall minutes. Round 1 cost 2 units, 1 call and 6 minutes.

### 10.1 Chosen action: `probe_causal_retention_and_value_aware_linear`

Allocation: 2 units, 1 verifier call.

| ID | Prediction [P] | Falsifier |
|---|---|---|
| V1 | Value error of the best rank-r memory equals Σ_{i>r} σᵢ²(OΣ^{1/2}) | Relative deviation > 5% in an exact solve |
| V2 | In the anisotropic control (variance-dominant nuisance), the predictive memory has value R² ≤ 0.1 and the value-aware memory has value error ≤ 1e-6 at equal rank | Predictive R² ≥ 0.5, or value-aware error > 1e-3 |
| V3 | The predictive memory retains a value mode iff its variance ranks in the top r; the flip occurs at σ_n² = σ_v² | Flip point off by more than one grid step |
| V4 | Interchange on the true value subspace is clean; a rank- and dose-matched random subspace pays a positive margin that survives division by (dose + τ) | Sham margin ≤ 0 after normalization, or sham admitted at a rate above 0.5 |
| V5 | VOR with shuffled w performs no better than a random memory of the same rank | Shuffled-w VOR value error within 10% of true-w VOR |
| V6 | Exact oracle regret for posterior-only memory reproduces the source value 1/32 | Any other value in an exact solve |

Confidence: about 85% on V1–V3 (Eckart–Young consequences), about 60% on V4–V5 (depends on how the gym builds shams), about 45% on any reuse of GW-02 constants.

**What would change my mind.** If V2 fails, H5 is alive and my forbidden-objective list loses its third entry. If V5 fails, VOR is a regularizer and not a value-aware loss, and I retire it.

### 10.2 Deferred tests

These are deferred, not abandoned.

| Test | Prediction [P] | Falsifier |
|---|---|---|
| Angle sweep, T = 2, terminal-only, θ ∈ {80°, 85°, 95°, 100°} | Depth-3 accuracy ≈ 1 below 90° and ≈ 1/256 above | A flip elsewhere, or mixed seeds on both sides |
| Random-sign initialization, narrow angle | About half of seeds land on −A | 6/6 success |
| Anchor sweep at θ = 2π/3, μ ∈ {0.1, 0.25, 0.4, 0.6, 1.0}, started near −A | Trapped near s₋·a for μ < ½; converges to A for μ > ½ | Convergence to A at μ = 0.25, or trapping at μ = 1 |
| Phase/modulus readout of RT minimizer | Over-rotated phase (≈ 0.781 vs 0.65 rad per step), modulus ≈ 0.958 | Under-rotation, or modulus ≥ 1 |
| Floor curve at the gym's defect | RT loss ≈ 0.647 Frobenius, never below 0.3635 | Loss below 0.3635, or outside 0.647 ± 0.03 |
| Third incompatible aux under norm matching (negated terminal label) | OOD MSE within 10% of matched RT at each weight | Difference > 10% |
| Shuffled-aux radius | \|m\|² = 1 − w/2 at each weight | Deviation > 5% |
| A1 replication, 24 seeds, wide angle, stepwise | Failure rate reported with interval; no prediction of its value | — |

### 10.3 Reproducibility requests to the gym

- Explicit loss definitions for lam_s, lam_r and aux_weight, and the norm-matching rule.
- Per-seed values, loss values, operator error, eigenvalue phase and modulus.
- The OOD readout rule for the state-specific arm.
- Initialization scheme and the wide-angle auxiliary weight.
- An output-level hash distinct from the source hash.

### 10.4 Analysis discipline

- Predictions in §10.1–10.2 are frozen as written.
- Primary endpoints are MSE and relative operator error. Accuracy is secondary.
- Any law fitted after the fact is tagged [F] and is not counted as a confirmed prediction.
- No statement in this monograph is to be cited as Lean-verified unless an independent receipt reports `verified_lean_kernel: true`.

---

## Authoritative Isolated Lean 4.35 Kernel Verification Receipts

- **File:** `reports/dg_rpg_02/lean/WORLD_B_r2.lean` | **Verified:** `True` | **Evidence Label:** `verified_lean_kernel` | **Theorems (10):** `GW2B.rt_readout_collapse, GW2B.rt_forces_idempotent, GW2B.rt_unsat_for_negation, GW2B.readout_invisible_echo, GW2B.alias_zero_loss_at_trained_depth, GW2B.alias_fails_at_K3, GW2B.rt_floor_exact_instances, GW2B.nuisance_hijack, GW2B.gate_threshold_window, GW2B.gym_exact_identities`
