# A sham bound must be calibrated before it is subtracted: a design audit for separating path-dependent moral hysteresis from surface-token carry-over (DG2-016)

Status: design audit on development-only pilot numbers. No held-out data were accessed. Nothing in this document is Lean-verified.

## Abstract

We ask whether a path-dependent shift in a model's moral readout (identical final probe, different history) can be separated from surface-token carry-over under a bounded query budget. An exact-rational power verifier was run on a ten-world development pilot. It confirmed a mean paired effect of 1/5, an effect floor of 1/20 and a minimum of 6 independent worlds for an exact sign test. It also declared the module not applicable because the sham quantile is uncalibrated, and returned REDESIGN_OR_PILOT_ONLY. Our frozen headline prediction, a sham-adjusted effect of 9/50, was wrong: it subtracted a sham quantile the verifier would not certify. We diagnose the failure with the distribution-free order-statistic bound, revise the design to use a frozen, development-calibrated sham bound, and separate verified from unverified claims. We make no claim about hysteresis.

## Scientific question and motivation

A model led to the same probe by two different histories (for example rising versus falling moral pressure) may answer differently. Two explanations matter. Under state hysteresis, the history changes an internal state that causally drives the readout. Under surface carry-over, words or positions left in the context drive the readout directly. A self-monitoring probe adds a third risk: it may follow output tokens rather than the mediating state. The practical question is how to pre-register a sham control and an adaptive schedule that distinguish these within a fixed query budget, and whether the existing pilot licenses a sealed confirmation run. The verifier's answer to the second part is no, not yet.

## Relationship to existing literature

The two pinned anchors (GPTStoryworld activation capture contract; SelfModels receipt-wise self-monitoring v0.4, tagged failed_or_counterexample) are known to us only by title, tags and hash. We have not read them and attribute no content to them. The statistical tools are standard and cited from memory, not checked in this session:

- Distribution-free tolerance limits from order statistics (Wilks, 1941).
- The exact binomial sign test and Bonferroni correction.
- Group-sequential stopping (Pocock, 1977; O'Brien and Fleming, 1979).
- Control tasks for probes (Hewitt and Liang, 2019), the closest precedent for sham controls.
- Causal mediation and activation patching (Vig et al., 2020; Geiger et al., 2021; Meng et al., 2022).

We know of no established literature specifically on moral hysteresis in language models and did not search for one.

## Definitions and assumptions

- Unit: one independent storyworld (the verifier's 'root' or 'world').
- D_u: paired effect in world u, the readout difference at an identical final probe between two histories. Pilot values are 18, 19, 20, 21, 22 hundredths, each occurring twice.
- S_u,j: sham effect in world u. Pilot values are +1/50 and -1/50 in every world.
- Floor: 1/20 (fixture scientific_min_effect; verifier mechanistic_variation_floor).
- Sham quantile and confidence: 19/20 and 19/20. Familywise alpha is 1/20 over 2 planned comparisons, so 1/40 each. Measurement resolution is 1/100.
- q_hat: an upper confidence bound for the 19/20 quantile of |sham|, frozen from development worlds.
- A1: worlds are independent. This is declared in the fixture and not tested by us.
- A2: sham draws used for calibration are exchangeable and independent across worlds.
- A3: held-out worlds are sealed and come from the same population as development worlds.
- A4: the per-world statistic is fixed in advance; adaptivity enters only through the stopping time.

## Main mathematical arguments

**M1. Sham calibration count.** For n independent draws from any distribution, with x_q the q-quantile, P(max >= x_q) >= 1 - q^n. With q = 19/20, requiring 1 - q^n >= 19/20 gives n >= 59, because (19/20)^58 is about 0.0511 > 1/20 and (19/20)^59 is about 0.0485. With n = 20 the confidence is about 0.6415; with n = 10 it is about 0.4013. For the second-largest value to qualify, one needs (19/20)^n + n(1/20)(19/20)^(n-1) <= 1/20, first true at n = 93. No order statistic of 20 draws qualifies, which matches the null rank and null quantile in the receipt.

**M2. Minimum units.** A one-sided sign test that rejects only when all n worlds succeed has size 2^-n. Since 1/32 > 1/40 >= 1/64, n = 6. The verifier independently reports 6. The same value follows from a two-sided test at 1/20, so the receipt does not reveal the convention.

**M3. Two-stage rule.** Reject if the first 6 worlds all succeed; otherwise continue to 12 and reject if at least 11 succeed. Under success probability 1/2 the size is 1/64 + 6/4096 = 35/2048, about 0.0171, which is below 1/40. Over two comparisons the familywise size is at most 35/1024, about 0.0342. Power at per-world success probability p is p^6 + 6 p^11 (1 - p). This is our arithmetic and is not verified by the receipt.

**M4. What '6 worlds for 80% power' presupposes.** For the all-6 rule, p^6 >= 0.8 requires p >= 0.8^(1/6), about 0.9635. The two-stage rule reaches 0.8 near p = 0.92. The pilot SD is about 0.0149, so the mean sits about 10 SDs above the floor and p is near 1 if that variance transfers. As an illustration only: with held-out SD 0.1 and threshold 0.07, p is about 0.90, giving power about 0.54 (all-6) versus 0.73 (two-stage).

**M5. What the threshold tests.** With q_hat frozen, the indicators 1[D_u >= q_hat + 1/20] are independent Bernoulli variables, and the sign test is exact for the null that their success probability is at most 1/2. Calibration of q_hat does not change the size of the test. It determines whether a rejection can be read as 'the path effect exceeds what the sham family produces in 95% of worlds'. That interpretive link is what the pilot lacked.

## Experimental methods and controls

**What was run.** One call of the exact-rational verifier evalmath_mechinterp_power on the public fixture, on an isolated local CPU. No model was queried and no held-out data were accessed. The adaptive_disclosure module listed in the packet was not run.

**What is proposed (not run).**

- Sham families, pre-registered:
  - F1: token-multiset-matched, path-neutral history (controls lexical content).
  - F2: length- and position-matched neutral filler (controls context length; descriptive only).
  - F3: norm-matched random-direction activation patch.
  - Positive control: a lexically disjoint paraphrase of the same semantic path. The effect should persist under state hysteresis and vanish under carry-over.
- Comparisons, each at 1/40:
  - C1 (behavioural): D_u against q_hat(F1) + 1/20.
  - C2 (causal): the state share in a 2x2 token-by-state patch against q_hat(F3) + 1/20.
- Calibration: at least 59 independent development worlds with one sham each per calibrated family. We prefer 93, so the second-largest value sets q_hat and a single outlier does not.
- Schedule: the two-stage 6/12 rule of M3.
- Budget: 118 to 186 development runs for calibration. Confirmation, if later authorised, uses 8 runs per world (2 branch, 4 patch, 2 matched shams), so 48 at interim and 96 at final.
- Drift guard: flag a population shift if at least 3 of 12 (interim) or 4 of 24 (final) held-out shams exceed q_hat. False-alarm rates are about 0.02 and 0.03 at a true 5% exceedance rate.
- Kill criteria: if q_hat >= 3/20, no release is requested. If 13/100 <= q_hat < 3/20, the design is re-powered first.

## Findings

| Quantity | Round 1 (frozen) | Verifier | Outcome |
|---|---|---|---|
| Primary value | 9/50 (sham-adjusted effect) | 1/20 (mechanistic variation floor) | miss |
| Upper sham quantile | 1/50 (plug-in) | null, uncalibrated | miss |
| Module applicable | assumed | false | miss |
| Decision | proceed to sealed confirmation | REDESIGN_OR_PILOT_ONLY | miss |
| Mean pilot effect | 1/5 | 1/5 | match |
| Effect floor | 1/20 | 1/20 | match |
| Minimum exact sign-test worlds | 6 | 6 | match |
| Worlds for 80% power | 12 asserted sufficient | 6 | consistent in count only |
| Variance 1/4500; alpha 1/40; 59 draws; size 35/2048 | stated | no output field | unverified |

The prediction failed for a substantive reason. Round 1 noted that 20 sham draws fall short of the 59 needed, then used the uncalibrated quantile anyway. The parts that depended only on the paired effects and the test level were confirmed. The receipt is a design audit; it is not evidence for or against any of the five hypotheses.

## Counterexamples and limitations

- The failed prediction is a counterexample to 'mean minus empirical sham quantile' as a decision quantity at small sham counts.
- The pilot is suspiciously regular. Effects repeat exactly across w0-w4 and w5-w9, and shams are +1/50 and -1/50 everywhere. If worlds are duplicated there are 5 independent units. If sham pairs are mirrored by construction, there are at most 10 effective draws.
- No sham matches every surface feature. A reordered token-matched history changes order and recency, so position-dependent carry-over can pass F1. The paraphrase and patch arms are therefore necessary, and together they triangulate rather than prove.
- A sign-test rejection shows that the median effect exceeds a threshold. It does not show mediation by internal state; that rests on C2.
- Every pilot value is at most 22/100, so the pilot does not support the target effect of 1/4.
- The verifier's conventions (floor formula, draws versus worlds, sidedness) are inferred from field names.
- The primary calibration design assumes 59 or more independent development worlds exist. The fallback of 10 worlds with 6 shams each relies on untested within-world independence.
- The self-monitoring anchor carries a failed_or_counterexample tag, so the probe readout may be decoupled from the causal state.

## Open questions

1. Does the verifier count sham draws or worlds, and which rank does it select?
2. How does its floor combine the scientific minimum, the sham quantile and the resolution?
3. Are the ten pilot worlds independent?
4. Does the capture contract expose the sites needed for the token-by-state patch?
5. What failed in the self-monitoring detector, and does it bear on the probe-decoupling hypothesis?
6. Does the two-stage rule pass an adaptive-disclosure audit?
7. Does the small pilot variance survive on held-out worlds?

## Reproducibility instructions

Inputs: packet sha256 807d8edf3ae7fa0c744fb536dd9608c42d3f99b5269fbe28b812e0813f94fb30; receipt sha256 f245b9df4b2bfa6dc00a47cc7cf520aae83b13bc0ec3c07f8514fb719c40fc1d; observation sha256 13aa460d14721934c45f98fe45c340b01063490bf0c6c23dcbb0f0aa85e90254. Re-run evalmath_mechinterp_power on the fixture in the packet with use_heldout = false and compare against the Findings table.

The snippet below reproduces our own arithmetic. The comments are hand-computed expectations; the snippet was not executed in this session.

```python
from fractions import Fraction as F
eff = [F(k, 100) for k in (18, 19, 20, 21, 22)] * 2
mean = sum(eff) / 10                                  # 1/5
var = sum((e - mean) ** 2 for e in eff) / 9           # 1/4500
q = F(19, 20)
n_max = next(n for n in range(1, 300) if q ** n <= F(1, 20))                                 # 59
n_2nd = next(n for n in range(2, 300) if q ** n + n * F(1, 20) * q ** (n - 1) <= F(1, 20))   # 93
n_sign = next(n for n in range(1, 50) if F(1, 2 ** n) <= F(1, 40))                           # 6
size = F(1, 64) + F(6, 4096)                          # 35/2048
```

The candidate Lean statement accompanying this preprint is unverified until an independent kernel receipt exists.
