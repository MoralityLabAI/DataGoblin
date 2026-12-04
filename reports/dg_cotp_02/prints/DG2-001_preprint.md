# DG2-001: Evaluation-theoretic limit on identifying recurrent mechanisms from compressed activation readouts

- **Campaign**: `DG-COTP-02` | **Faculty**: `1. Looped transformers and recurrent mechanistic interpretability`
- **Difficulty**: `L6` | **Split**: `discovery`
- **Teacher**: `claude-fable-5-2` | **Custody**: `research_only` | **Training eligible**: `False`

## Abstract

Derive an exact evaluation-theoretic identifiability limit for distinguishing competing recurrent mechanisms in a looped transformer from compressed activation readouts under routed probes, then design the smallest discriminating intervention campaign with EvalMath power and matched-sham controls.

## Scientific question and motivation

Derive an exact evaluation-theoretic identifiability limit for distinguishing competing recurrent mechanisms in a looped transformer from compressed activation readouts under routed probes, then design the smallest discriminating intervention campaign with EvalMath power and matched-sham controls.

## Relationship to existing literature

Grounded in CoT-Proxy (https://arxiv.org/abs/2611.33148) and the following pinned repository sources:

- `BPD@267d89bcf6ba:AGENTS.md` (SHA-256 `d566050b57a03dda...`) — BPD research-agent instructions
- `EvalMath@7c9214f128f8:paper/bpd_interventional_separation.md` (SHA-256 `258b0aecab0b455f...`) — BPD-01: Interventional separation for behavioral parameter decomposition and looped Lean gyms
- `LoopedTransformers@8d078cf9158e:experiments/activation_funnel/README.md` (SHA-256 `877a9377d7b264d5...`) — AF-01: joint continuation preservation

## Definitions and assumptions

Scope and provenance. I was given three pinned anchors (BPD AGENTS.md, EvalMath BPD-01 interventional separation, LoopedTransformers AF-01 joint continuation preservation) by title, tag and hash only. I have not read their contents and I make no claims about what they state. Everything below is derived from the public fixture and standard statistics. No experiment or verifier has been run; all numbers are closed-form arithmetic on the fixture.

Setting. A looped transformer iterates h_{t+1} = F(h_t, x) for T loop steps. Two candidate recurrent mechanisms A and B both reproduce observational behaviour. We do not observe h_t; we observe a compressed readout y = C(h_t) with C: R^d -> R^k, k < d, quantised to resolution rho = 1/100. A routed probe a (site, loop iteration, route, patch source) is an intervention on the loop. A unit is an independent prompt/seed block on which we measure a paired effect (routed intervention minus its matched control) and matched-sham effects (same site, iteration and patch norm, but a mechanism-irrelevant route or direction).

Fixture facts used. alpha = 1/20; planned comparisons m = 2; planned confirmation units = 12; rho = 1/100; scientific minimum effect delta_min = 1/20; target effect = 1/4; sham quantile q = 19/20 and sham confidence = 19/20; units independent; held-out sealed; pilot from development data only. Pilot: 10 units with paired effects 18, 19, 20, 21, 22, 18, 19, 20, 21, 22 (in units of 1/100), each with two sham effects +1/50 and -1/50.

Assumptions (explicit, not proved).
(A1) Units are independent, as the fixture asserts. The pilot pattern repeats exactly (18..22 twice) and every sham has magnitude exactly 1/50, so I treat the pilot as stylised.
(A2) The confirmatory test is distribution-free (an exact sign/exceedance test). Ten units on a five-point grid cannot justify normality.
(A3) Familywise error is controlled by Bonferroni: alpha' = alpha/m = 1/40 per comparison, one-sided, because the mechanism claim is directional.
(A4) The pilot is development-only. It may set thresholds and plan power, but it carries no confirmatory weight and its effect size may be optimistic through selection or feedback leakage.
(A5) The verifier's exact conventions (one-sided or two-sided, Bonferroni or other, sign test or parametric) are unknown to me. This is the main source of uncertainty in the frozen prediction.

## Main mathematical arguments

Notation. P_j^a is the law of the quantised compressed readout under mechanism j in {A, B} and routed probe a in probe family Pi. h_j^a(t) is the hidden state at loop step t.

THEOREM 1 (exact identifiability limit; proved).
(i) A and B can be distinguished from readouts under Pi if and only if some a in Pi has P_A^a != P_B^a.
(ii) In the deterministic linear-readout case, this holds if and only if the interventional difference space D = span{ h_A^a(t) - h_B^a(t) : a in Pi, t observed } is not contained in ker C. If D is inside ker C, every test has alpha + beta = 1 at any sample size.
(iii) Since dim ker C = d - k, having dim D > d - k is sufficient but not necessary.
Proof. (i) If all laws agree, the joint law of any adaptively collected dataset is the same under A and B (induct on the probe sequence), so TV = 0 and alpha + beta >= 1 - TV = 1. If some law differs, repeating that probe separates the two by the law of large numbers on a distinguishing event. (ii) C(h_A) - C(h_B) = C(h_A - h_B), which is zero for all probes iff D is inside ker C. (iii) A subspace of dimension above d - k cannot sit inside ker C. QED.
Consequence: no compressed-readout campaign can separate mechanisms that differ only inside ker C on routed trajectories. The only remedy is to enlarge Pi (new routes or iterations) or change C.

THEOREM 2 (sample-complexity limit; proved, standard tools).
Let K = sup over a in Pi of KL(P_A^a || P_B^a). For any adaptive n-unit campaign, the KL chain rule gives KL(P_A^(n) || P_B^(n)) <= nK, and Bretagnolle-Huber gives alpha + beta >= (1/2) exp(-nK). Hence n >= ln(1/(2(alpha + beta))) / K. By data processing, K computed after compression and quantisation is at most K on full activations, so compression never helps.

PROPOSITION 3 (resolution and sham floor).
Proved: rounding to a grid of step rho is monotone, so readings that differ by at least rho land in different cells, and readings closer than rho may collide. A paired difference of two rounded readings has error at most rho.
Design convention (not a theorem): an effect is operationally attributable only if it exceeds s_q + rho, where s_q is the q-quantile of |sham|.
Fixture: s_q = 1/50 and rho = 1/100, so the floor is 3/100. This is below delta_min = 1/20 by 1/50, so the scientific minimum effect is resolvable. Per-unit threshold: tau = max(delta_min, s_q + rho) = 1/20.

PROPOSITION 4 (smallest confirmatory unit count; proved under A2-A3).
Let Z_i = 1{paired effect_i > tau}, with null pi = P(Z = 1) <= 1/2 (median effect at most tau). Any non-empty rejection region in {0,1}^n has probability at least 2^-n at pi = 1/2. A non-trivial level-alpha' test therefore needs 2^-n <= 1/40. Since 2^-5 = 1/32 > 1/40 and 2^-6 = 1/64 <= 1/40, n_min = 6, with the rule 'all 6 exceed tau'.
Sensitivity: two-sided needs 2^(1-n) <= 1/40, giving n = 7. Without Bonferroni (alpha = 1/20 one-sided), n = 5.

PROPOSITION 5 (rule for the planned n = 12; proved arithmetic).
P(Bin(12, 1/2) >= 10) = (66 + 12 + 1)/4096 = 79/4096 (about 0.0193), which is <= 1/40.
P(Bin(12, 1/2) >= 9) = 299/4096 (about 0.0730), which is > 1/40.
So the exact rule is: reject if at least 10 of 12 units exceed tau. It tolerates 2 failures.
Power(pi) = 66 pi^10 (1 - pi)^2 + 12 pi^11 (1 - pi) + pi^12:
- pi = 0.95: about 0.980
- pi = 0.90: about 0.889
- pi = 0.7411: about 0.364
The last value of pi is the Clopper-Pearson 95% lower bound from 10/10 pilot exceedances, (1/20)^(1/10). The planned 12 units are therefore well powered if pilot-like behaviour persists, but power is not guaranteed by the pilot alone at its distribution-free lower bound. That gap is exactly the development-optimism risk (H4).

PROPOSITION 6 (matched-sham certification; proved, Wilks one-sided tolerance bound).
The maximum of N iid |sham| values exceeds the q-quantile with probability 1 - q^N. Requiring 1 - (19/20)^N >= 19/20 gives N >= ln(1/20)/ln(19/20) = 58.4, so N_min = 59 ((19/20)^59 is about 0.0485; (19/20)^58 is about 0.0510).
- Pilot, 20 shams: confidence 1 - (19/20)^20, about 0.642. Insufficient.
- Copying the pilot layout into confirmation, 12 x 2 = 24 shams: about 0.708. Insufficient.
- Minimal balanced fix on the planned units: 5 shams per unit, 12 x 5 = 60 >= 59, confidence about 0.954.
- On the minimal 6 units: 10 shams per unit.

PILOT ARITHMETIC (exact).
- Mean paired effect = 200/1000 = 1/5. Min = 9/50, max = 11/50.
- Sum of squared deviations = 20/10000 = 1/500. Sample variance = 1/4500 (sd about 0.0149). Population variance = 1/5000.
- Sham mean = 0. Max |sham| = 1/50.
- Smallest per-unit margin over sham band plus resolution = 18/100 - 3/100 = 3/20, which is 3 times delta_min.
- Target shortfall: 1/4 - 1/5 = 1/20, and pilot mean / target = 4/5. All 10 units lie below 1/4. Power must not be planned at the target effect; it should be planned at delta_min or the pilot lower bound.

LEAKAGE AND ADAPTIVE DISCLOSURE (proved union bound).
If k pass/fail confirmatory queries are answered adaptively, familywise error can reach k * alpha'. Use k = 1 pre-registered query, or spend alpha' / k.

SMALLEST DISCRIMINATING CAMPAIGN.
- Minimal: 6 independent fresh units, 2 comparisons on the same units at 1/40 each, all 6 must exceed tau = 1/20, plus at least 59 matched shams.
- Recommended, using the planned budget: 12 units, 5 matched shams each, rule >= 10 of 12.

FROZEN SECONDARY QUANTITIES.
alpha' = 1/40; n_min = 6 (7 if two-sided); critical count 10 of 12 with exact size 79/4096; N_sham = 59; floor 3/100; tau = 1/20; pilot mean 1/5; target 1/4 not supported.

CONJECTURES (not proved).
(C1) The fresh-unit median effect lies in [3/20, 11/50].
(C2) A and B differ outside ker C for at least one routed probe in the family. This is empirical and is tested by comparison 2.

### Epistemic classification

- **Original results (candidate)**: 
- **Known results (cited from pinned sources)**: 
- **Speculative connections**: 
- **Conjectures**: 

## Experimental methods and controls

0. Freeze. Hash and timestamp this document (hypotheses, tau = 1/20, the 10-of-12 rule, alpha' = 1/40, sham specification, the two comparisons) before any verifier output or confirmatory data is seen. The pilot is used only for planning.

1. Arithmetic verification (the proposed action). Have the independent verifier recompute n_min, the n = 12 critical count and size, the Wilks sham count and the pilot statistics. If the verifier's convention differs (two-sided, or not Bonferroni), report the discrepancy and adopt the more conservative n. Do not retune thresholds after seeing its output.

2. Identifiability pre-check (development data only). For each candidate routed probe, estimate whether the predicted A-minus-B trajectory difference has a non-zero image under the readout C (Theorem 1). Drop probes whose predicted contrast is below the 3/100 floor. If no probe survives, stop and report that the mechanisms cannot be identified from this readout. Do not run the confirmation.

3. Confirmatory design.
- Units: 12 fresh independent units, disjoint from the 10 pilot units and from the sealed held-out set.
- Per unit: (a) the routed intervention and its paired control, giving the paired effect for comparison 1 (real versus sham band); (b) the A-versus-B discriminating routed contrast, for comparison 2; (c) 5 matched shams.
- Sham matching: same site, loop iteration, patch norm and token position, with a randomly drawn mechanism-irrelevant route or direction. Seeds are fixed in advance.
- Run order is randomised within each unit. Readout analysis is blind to condition labels until the effects are computed. All readouts are quantised at 1/100.

4. Analysis (pre-registered).
- Sham band: s = max |sham| over the 60 confirmatory shams. This is a 95%-confidence upper bound on the 0.95-quantile. Require s + 1/100 < 1/20; otherwise raise tau to s + 1/100 and report the change as a deviation.
- For each comparison: count units with effect > tau and reject if the count is at least 10 of 12 (exact size 79/4096 <= 1/40). Claim mechanism A over B only if both comparisons reject.
- Report the median effect with a distribution-free order-statistic interval and the ratio to the target 1/4. A claim of 'target attained' requires its own test and is not expected to pass.

5. Leakage and adaptive-disclosure controls. One confirmatory query only. The verifier returns aggregate pass/fail per comparison. There are no interim looks and no unit-level feedback. Any additional query requires alpha' / k spending declared in advance. The held-out set stays sealed and is reserved for a single later replication, only if step 4 passes.

6. Interpretation.
- Both comparisons reject and the sham band is certified: H1 is supported; H3 and H4 are refuted at familywise 1/20.
- Comparison 1 rejects but comparison 2 does not: the intervention has an effect, but the mechanisms are not discriminated (H2, or a ker-C limitation). Enlarge the probe family or change the readout.
- The sham band reaches the effect range: H3.
- Fewer than 10 of 12 exceed tau with a narrow sham band: H4 (pilot optimism).

7. Limits of this protocol. With n = 12, power falls to about 0.36 if the true exceedance rate is only 0.74. A failure to reject is therefore inconclusive, not evidence for B. No execution results are reported here.

## Findings

- `evalmath_mechinterp_power` -> status `verified_exact_finite`, observed `1/20`, prediction_match=`False` (receipt `c49762d5e78eebd8...`)

### Critique and revision

Round 2 returned raw markdown research print; preserved verbatim.

Integrated actual independent observation into revised preprint.

## Counterexamples and limitations



## Open questions



### Candidate Lean 4 statement

```lean
-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)
-- Root: DG2-001
```

### Minimal follow-up research tickets

- **T-DG2-001-1**: Run fresh development-root replication under EvalMath power preflight.

## Reproducibility instructions

Reproduce local verification offline (CPU-only) via:

```bash
python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id DG2-001
```
