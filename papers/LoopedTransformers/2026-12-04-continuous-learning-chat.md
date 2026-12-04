# Continuous learning for looped transformers
## Recovered conversation record
### 4 December 2026

**Scope of this record.** This document preserves the research carried out during the available conversation, alongside the recent messages that are available word for word. Earlier exchanges were unavailable as a full transcript when this record was prepared. Their research content has been recovered from the experiment log committed to LoopedTransformers and the matching DataGoblin lane documentation. The sections headed “Research record” are an edited account of those sources. Quoted messages appear only in the “Available conversation excerpts” section.

**Requested destination:** DataGoblin, `papers/`.
**Research branches:** LoopedTransformers PR #452 and DataGoblin PR #284.
**Research sources pinned for this record:** LoopedTransformers commit `972e4d4aea39b766b2f67ee2039c59d81e98b6f7`; DataGoblin commit `978f9c1e9a77f3c86be06c9a3b9e6e67349c352f`. [R1, R2]

## 1. Research record: the question being investigated

The work studies how evaluation tasks can guide the generation and selection of training data for recurrent models. A model repeatedly applies a shared block, which makes the number of loops a useful axis for measuring changes in behavior. The experimental program connects data mixture changes to observable learning responses, then asks whether those responses help improve exact task performance.

The first implementation enumerated small finite machines. Later studies trained small recurrent networks on synthetic parity and graph pointer-chasing tasks. Most of the neural work used a tied attention/GRU model with 1,342 parameters. The experiments ran on CPU with public development seeds. Their results concern these specific models and generated task distributions. The record contains no experiment on an actual Inkling checkpoint or a DataGoblin document corpus. [R1]

The work began with six linked questions: choosing a corpus mixture, predicting changes across loop depths, choosing research examples, compressing behavior into a transition quotient, distilling trajectories, and adapting under changing task regimes. LoopedTransformers holds the reference implementations. DataGoblin exposes them through its offline `research_loop` lane, which has no promotion metric. [R1, R2]

## 2. Research record: mathematical structure

### Response to a data mixture

In the finite reference, a model state has probability proportional to

`exp(-sum_j h_j L_j(w))`.

With the prior held fixed, differentiating an expected observable gives

`d E_h[phi] / d h_j = -Cov_h(phi, L_j)`.

This establishes an exact response identity for the finite Gibbs construction. The neural experiments separately study actual optimizer steps. If a single SGD update is

`T_w(theta) = theta - eta * sum_j w_j grad L_j(theta)`,

then the response of an evaluation objective after that update is

`d V(T_w(theta)) / d w_j = -eta * <grad V(T_w(theta)), grad L_j(theta)>`.

The location at which the evaluation gradient is computed matters. For a longer, fixed future training sequence, the response also includes the ordered product of the intervening SGD Jacobians. The recorded convex counterexample shows that the sign of an immediate response can reverse over a later horizon. A controller therefore needs a stated horizon and optimizer state. [R1, Mathematical contract; SLT-02; SLT-03]

### What an evaluation suite can identify

Let `E` contain the centered response vectors of available evaluations on the data-mixture simplex, and let `c` be the centered response of a future capability. The observed responses `E delta` determine `c dot delta` for every feasible tangent direction exactly when `c` lies in the row span of `E`.

At a local radius `rho`, the largest linear target change hidden from the current suite is

`rho * ||Proj_ker(E) c||`.

This gives a precise reason to add evaluations: a new row can reduce the part of a target response the existing suite misses. The empirical studies found that algebraic rank can coexist with weakly resolved response estimates. Conditioning and measurement error must enter the decision. [R1, SLT-03; SLT-04]

### Measurement cost and choice of action

For independent stratum means, the trace of response-estimation error is

`sum_s p_s^2 * tr(Sigma_s) / n_s`.

Under a continuous measurement budget, the optimum allocates counts in proportion to `p_s * sqrt(tr(Sigma_s) / cost_s)`. Fitting the variance shape consumes measurements of its own. The later studies charged those pilot measurements and tested whether a frozen allocation could transfer across training seeds. [R1, SLT-05; SLT-06]

Several studies then moved from response error to the quality of the action that the response selects. For a local linear target `c`, direction `u` of unit norm and dose `rho`, directional regret is

`rho * (||c|| - c dot u)`.

The experiments could reduce this local decision loss without improving final exact answers. Finite optimizer steps can depart from the linear approximation, and a continuous surrogate can improve while no task crosses its correctness boundary. [R1, SLT-09; SLT-10]

### Capability preservation along an update

For a correct original/edited graph pair, define its margin as the smaller correct-class logit advantage across the two members. A positive margin implies both answers are correct when the maxima are unique. If that margin changes with a verified Lipschitz constant `L_i` along a normalized update ray, it remains positive for radii satisfying `L_i * r < m_i`.

The latest studies measured finite changes along selected rays. Their sampled slopes and grid points do not certify a Lipschitz bound between samples. A radius at which every tested point survives is a censored observation of the tested path. Its interpretation depends on the path and the grid. [R1, SLT-11; SLT-15]

## 3. Research record: experiment ledger

Every row describes public development work. Accuracy differences are in percentage points (pp), unless the row names a different quantity. Training seeds form the experimental units; repeated roots, variants and checkpoints within a seed share dependencies. [R1]

| Study | Main question | Recorded result |
|---|---|---|
| Finite reference and first neural probe | Can the response identities and task interfaces be executed? | The finite covariance check, quotient checks and counterexamples ran. A 553-parameter parity probe reached an accuracy ceiling; its tiny loss change served as a wiring diagnostic. |
| SLT-02 | Can local response guide pointer-chasing continuation? | Early R8 accuracy ended at 22.66% for susceptibility control, against 22.14% static. A separate online response controller improved a smooth loss while exact accuracy fell relative to static. Every early neural sampler failed its diagnostic screen. |
| SLT-03 | Does a longer response horizon help? | The long run reached a ceiling. In a shorter run, horizon-pair control gained 0.9766 pp over static and 1.1719 pp over sham. The evaluation-span result supplied the local coverage criterion. |
| SLT-04 | Can new evaluation families improve response prediction? | The geometry arm gained 0.1953 pp over static. More roots improved some directional estimates, but response resolution remained weak. |
| SLT-05 | Does adaptive measurement allocation pay for its pilot? | The oracle reduced conditional risk. The fitted shrinkage allocation cost 42.4% more error than equal allocation when the total count included its pilot. The gated controller abstained at all 20 decisions. |
| SLT-06 | Can a frozen developmental allocation transfer? | Stage allocation reduced aggregate conditional error by 8.43%. Final accuracy gained 0.2604 pp over equal allocation, entirely from one seed. |
| SLT-07 | Can measured state and shallow control variates reduce cost? | State-dependent allocation increased aggregate risk by 14.01%. The joint integer oracle chose no shallow observations. This round measured response estimation, without testing downstream curriculum uplift. |
| SLT-08 | Can label symmetry reduce response variance at equal count? | Full cyclic-orbit averaging reduced the conditional risk by 4.7638%. Its final paired accuracy fell 1.1285 pp below fresh-root sampling. One seed dominated the absolute risk scale. |
| SLT-09 | Does a policy chosen for normalized directional regret transfer? | The frozen clipped-orbit policy reduced conditional regret by about 9.25%. Final accuracy was 0.34722 pp below fresh sampling. |
| SLT-10 | Do finite doses produce the gain predicted locally? | The linear mean prediction at dose .20 was 6.55 times the measured audit gain. A quadratic estimate lowered prediction error. The exact guard abstained at every decision. |
| SLT-11 | Do sustained mixture changes cross more exact-answer boundaries? | The primary persistent-versus-sustained-sham contrast was -0.69444 pp. A secondary exact guard gained 3.47222 pp over sham, with a different cumulative intervention exposure. |
| SLT-12 | Do verifier-generated repair examples beat matched examples? | The primary repair-versus-difficulty-matched contrast was -1.04167 pp. The guarded-versus-yoked comparison gained 0.08681 pp, entirely from one seed. |
| SLT-13 | Does the correct relationship between examples help at fixed batches? | True-pair auxiliary loss versus within-stratum shuffled-pair loss gave -0.08681 pp. Large seed effects canceled in the average. |
| SLT-14 | Does controlling step size prevent collapse? | Projection added zero final accuracy over a .20 norm cap on all eight seeds. The cap gained 7.46528 pp over ordinary SGD as a secondary comparison. The guard never shrank or rejected an update. |
| SLT-15 and SLT-15B | How do larger caps and a finite guard behave across update radii? | Adaptive control gained 9.95370 pp over cap .20, while fixed .40 and .60 caps scored higher than adaptive. A separate forced-radius stress found sparse failures and extensive censoring. |

The ledger preserves unsuccessful comparisons because they determine the next useful experiment. Measurement precision, local surrogate gain and final exact accuracy are separate outcomes. The progression also exposed large changes in behavior across initial training ages and seeds. [R1]

## 4. Research record: the recovered radius sweep

### Main sweep

SLT-15 used seeds 221 through 232, with smoke seed 220 excluded. Each seed began at one of four Adam training ages, followed by 24 continuation updates. Every arm shared its seed's starting parameters and training batches. Eight arms tested fixed displacement caps from .05 to .60, raw SGD, and an adaptive cap. [R1, SLT-15]

Two reused 48-root development anchors controlled the adaptive choice. The policy used cap .40 until both anchors had reached a running peak of .75. Afterward it chose the largest contiguous feasible prefix of the cap grid that retained each anchor's score within .05 of its own peak. If the current state had already broken the floor, it chose the candidate with the best minimum slack. Separate audit sets and final readouts were scored without feeding them into this rule. [R1, SLT-15]

| Arm | Final random-mapping paired accuracy | Final permutation paired accuracy | Mean maximum random-mapping drawdown |
|---|---:|---:|---:|
| Cap .05 | 24.24769% | 21.64352% | 1.67824 pp |
| Cap .10 | 34.60648% | 32.06019% | 2.02546 pp |
| Cap .20 | 59.25926% | 57.75463% | 2.83565 pp |
| Cap .30 | 69.03935% | 66.55093% | 2.31481 pp |
| Cap .40 | 70.02315% | 67.93981% | 2.48843 pp |
| Cap .60 | 70.31250% | 67.70833% | 2.89352 pp |
| Raw SGD | 67.82407% | 66.08796% | 10.30093 pp |
| Adaptive | 69.21296% | 67.24537% | 3.00926 pp |

The declared primary contrast, adaptive minus cap .20, was +9.95370 pp. Eight seed differences were positive, three tied and one was negative. The leave-one-seed-out means ranged from +5.42929 to +11.61616 pp. Fixed caps .40 and .60 exceeded adaptive by .81019 and 1.09954 pp. [R1, SLT-15]

The protective rule was active at 105 adaptive updates. It restricted the available .60 step once and selected zero steps on no occasion. The stronger results against .20 therefore provide little evidence about the incremental value of the protection rule. Larger allowed steps account for much of the observed gain. Raw SGD had one competence collapse, followed by recovery; the capped and adaptive arms had none under the study's thresholds. [R1, SLT-15]

Permutation transfer used a separately generated conditional evaluation distribution. Permutations had already appeared among the initial training graph kinds, and an edited permutation graph could cease to be a permutation. This comparison consequently tests a separate conditional distribution within the synthetic task. [R1, SLT-15]

### Forced-radius stress

SLT-15B followed the observation that raw SGD norms truncated many candidates in the main sweep. It used new public seeds 234 through 241 after excluding smoke seed 233. At seven checkpoints per seed, it probed fixed absolute radii from zero through 2 along the negative gradient and an isotropic random direction. The probes were never adopted. [R1, SLT-15]

Among competent random-mapping states, at least one tested descent radius produced a decline greater than 5 pp in 6 of 37 checkpoints. The corresponding random-direction count was 2 of 37. Permutation counts were 8 of 38 for descent and 2 of 38 for random directions. Most tested rays stayed within the five-point tolerance across the sampled grid. Their first unsafe radius remained censored. These observations describe the sampled directions and checkpoints, with substantial within-seed dependence. [R1, SLT-15]

### Recorded audit scope

The main receipt audit checked 14,688 evaluation graph variants, 30,720 initial and selected training graphs, 5,424,192 recorded predicted labels, 2,304 optimizer decisions and 18,432 candidate states. The stress audit checked 3,456 evaluation variants, 22,784 training graphs, 354,816 predictions and 1,232 probe states. Both audits recomputed oracle labels and replayed stored decisions. Independent neural training and gradient reproduction require an additional run. [R1, SLT-15]

| Artifact | Recorded identity |
|---|---|
| `radius.py` Git blob | `26a8a5f8f5848a43ed7c1aef13bd96c5f0b2ae9a` |
| `boundary_probe.py` Git blob | `72a140ef6a3bdbba72e972424b19c7dd57da08ac` |
| Main receipt SHA-256 | `e5a831bb1737fd916af90a8b251bebf66fe5ca2eec7d3cb1f2850857a18d60b6` |
| Stress receipt SHA-256 | `866ecd52eafecea4cd47a9a544a4312f5e6e10a1a8d819c7ca1f58d514b5c3c2` |

These identities are transcribed from the pinned repository record. File recovery or a fresh replay can be documented separately without changing the historical receipt identities.

## 5. Verification completed during this continuation

A fresh execution used the committed experiment sources unchanged, with Python 3.12.16, PyTorch 2.10.0+cpu and NumPy 2.3.5. The full twelve-seed main sweep and eight-seed forced-radius extension completed. Both study-provided receipt auditors passed. A separate checker using the Python standard library verified the complete seed schedules, required arms and graph sets, as well as oracle correctness and each recorded controller choice. It checked continuity from selected anchor predictions to the next zero-step state. [R3]

Every capped and adaptive final accuracy matched the historical report to its displayed precision. The adaptive-versus-.20 result remained +9.95370 pp, while the two larger fixed caps retained their higher final scores. Other results changed in the fresh execution:

| Measurement | Historical report | Fresh execution |
|---|---:|---:|
| Raw SGD, random-mapping paired accuracy | 67.82407% | 68.75000% |
| Raw SGD, permutation paired accuracy | 66.08796% | 66.89815% |
| Raw SGD, mean maximum drawdown | 10.30093 pp | 7.23380 pp |
| Stress: unsafe random-mapping descent checkpoints | 6 / 37 | 8 / 37 |
| Stress: unsafe random-direction random-mapping checkpoints | 2 / 37 | 1 / 37 |
| Stress: unsafe permutation descent checkpoints | 8 / 38 | 10 / 38 |
| Stress: unsafe random-direction permutation checkpoints | 2 / 38 | 2 / 38 |

The reason for these differences remains unresolved. The historical receipt bytes were unavailable during this continuation, so this comparison uses the pinned report. Repeated executions of main seeds 222 and 230, and stress seeds 234, 235, 238 and 239, reproduced their complete first-run objects exactly on the current runtime. The historical measurements remain preserved in Section 4. [R3]

The fresh main receipt has SHA-256 `bd653eeecf494cdf44f7e21427e11b6e29fbdefa69e0baee00546715c979e3c6`; the stress receipt has SHA-256 `508466853693ace8bcde6ebb8e1cdb6483144bd50764fce474f2ea2eab3b2502`. The new audit verified 5,424,192 main predicted labels and 354,816 stress predictions. Its receipt checks leave gradient authentication and replay of saved parameters outside their scope. [R3]

**Evidence scope.** The experiment units are twelve main training seeds and eight stress seeds. The final main readout contains 1,728 random-mapping pairs and 864 permutation pairs nested within those seeds. Repeated checkpoints share each trained model. The declared primary sits within an eight-arm developmental series, and the stress extension followed inspection of the main sweep. The provisional five-point effect floor lacks a matched-sham calibration for the adaptive comparison. Public readout reuse also limits inference. These results support development decisions; the full evidence contract is preserved in the reproduction report. [R3]

The DataGoblin branch was reconciled with current master while preserving both sets of recipes. Its complete test suite finished with 781 passing tests and 40 skipped. Lint passed, along with the focused SLT and hill-climb tests. These checks validate repository integration; the neural evidence comes from the separately executed studies and their receipts.

## 6. Research record: DataGoblin handoff

DataGoblin provides the latest experiments as `slt_radius`, `slt_radius_audit`, `slt_boundary_probe` and `slt_boundary_probe_audit`. They use a local LoopedTransformers checkout, CPU PyTorch and NumPy. The audit recipes accept the respective run receipt. The `research_loop` lane closes moves as explored and has no promotion metric. [R2]

The recorded next research step is to hold .40 and .60 caps fixed as development baselines while comparing data-selection and objective policies under more stable training. A useful extension would measure margin changes along actual optimizer directions at matched step sizes, with fresh development seeds. Stronger statistical claims require a declared population, calibrated sham variation and a future confirmation split whose results have not guided the design. [R1, SLT-15]

## 7. Available conversation excerpts

The following short messages are available exactly as written, in their visible order. Their individual timestamps were not supplied.

| Speaker | Message |
|---|---|
| User | Go |
| User | Go |
| User | Cont |
| User | go |
| User | go |
| User | go |
| User | go |
| User | Wtf |

The user subsequently supplied response-style instructions and metadata for 36 files from earlier messages. Those files included the receipt and audit pairs listed below. The latest instruction was:

> **User:** Cont also push this chat as a pdf to papers in DG repo

The assistant's first response to that instruction was:

> **Assistant:** I’ll finish the interrupted sweep, verify its results, and add a PDF of the available conversation to DataGoblin’s `papers` directory. I’m using the PDF skill to prepare the transcript and the Library skill to make the file available here.

Earlier assistant explanations are represented by the sourced research record in Sections 1 through 6. This excerpt set does not supply their original wording.

## Appendix A. Earlier files identified by the user

The names below come from attachment metadata supplied in the conversation. The metadata establishes the existence of referenced attachments; it does not itself verify their contents.

| Group | Files named in the conversation |
|---|---|
| Latest stability pair | `receipt(20261204-084629).json`; `audit(20261204-084634).json` |
| Relational pair | `receipt(20261204-071320).json`; `audit(20261204-071326).json` |
| Constructive pair and source | `receipt(20261204-070736).json`; `audit(20261204-070741).json`; `constructive.py` |
| Sustained pair and source | `receipt(20261204-062558).json`; `audit(20261204-062602).json`; `sustained.py` |
| Finite-dose pair | `audit(20261204-062550).json`; `receipt(20261204-062554).json` |
| Directional artifacts | `receipt(20261204-053635).json`; `policy.json`; `audit(20261204-053642).json`; `directional.py` |
| Multifidelity artifacts | `multifidelity_receipt.json`; `multifidelity_policy.json`; `multifidelity_fit_atlas.json`; `multifidelity_audit_receipt.json` |
| Amortized artifacts | `amortized_receipt.json`; `amortized_audit_receipt.json`; `amortized_policy.json` |
| Variance artifact | `variance_receipt(1).json` |
| Discovery artifacts | `discovery_receipt.json`; `discovery_resolution_receipt.json` |
| Horizon artifacts | `horizon_receipt.json`; `horizon_short_receipt.json`; `horizon_analysis_receipt.json` |
| Earlier reference and neural artifacts | `llc_reference_receipt.json`; `control_receipt.json`; `stages_receipt.json`; `pointer_early_receipt.json`; `pointer_receipt.json`; `neural_multiseed_receipt.json`; `neural_receipt.json` |

## Sources and repository references

**[R1] LoopedTransformers experiment log.** `experiments/slt_pattern_engineering/README.md`, read at commit `972e4d4aea39b766b2f67ee2039c59d81e98b6f7`. The source documents the finite reference and SLT-02 through SLT-15B, including protocols, results and limits.

[Read the pinned experiment log](https://github.com/MoralityLabAI/LoopedTransformers/blob/972e4d4aea39b766b2f67ee2039c59d81e98b6f7/experiments/slt_pattern_engineering/README.md)

**[R2] DataGoblin research-loop lane.** `gdk/skills/datagoblin-hillclimb/lanes/research_loop.md`, read at commit `978f9c1e9a77f3c86be06c9a3b9e6e67349c352f`.

[Read the pinned DataGoblin lane](https://github.com/MoralityLabAI/DataGoblin/blob/978f9c1e9a77f3c86be06c9a3b9e6e67349c352f/gdk/skills/datagoblin-hillclimb/lanes/research_loop.md)

**[R3] Fresh execution and evidence contract.** [SLT-15 reproduction record](https://github.com/MoralityLabAI/LoopedTransformers/blob/dc7ad81bc7588e54d58819f26dec70e13ee4ba86/experiments/slt_pattern_engineering/SLT15_REPRODUCTION.md), committed alongside the independent receipt checker. Sources retain their original blobs; the report records the rerun, changed measurements and audit limits.

**Research pull requests.**

[LoopedTransformers PR #452](https://github.com/MoralityLabAI/LoopedTransformers/pull/452) and [DataGoblin PR #284](https://github.com/MoralityLabAI/DataGoblin/pull/284).
