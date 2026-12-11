# BASIL-DG-01: CPU teacher and curation pilot

**The gym runs end to end. Teacher qualification remains the limiting step.**
The tested direct-answer Basil recipe supplied 14 verified training roots,
totaling 707 DataGoblin token positions. Every selector chose that same pool.
The small student learned constant answers. A follow-up increasing ancestral
denoising from four to 32 steps left development accuracy at 5/48.

These outcomes support retaining the verifier and collection machinery while
revising the teacher recipe before a larger curation tournament. The 2B Bet
corpus proportions remain unset in
[dg_2b_bet_corpus_policy.json](dg_2b_bet_corpus_policy.json).

## Executed scope

The run used the actual `Rhine-AI/basil-1b` checkpoint, containing
1,000,251,648 parameters, in CPU BF16. The
[source audit](SOURCE_AUDIT.md) pins the model, native implementation and
BC01 adapter. Fixed-RNG instrumented and native CPU forward results matched
bit for bit on the recorded parity case. Sampler checks passed.

The suite contains 2,048 fresh canonical procedural roots: 1,536 training,
256 development and 256 for larger numerical ranges or longer computations.
The original teacher screen selected 24 training and eight development roots
from each of six families before inference. All 192 roots received one-loop
and four-loop teacher calls. The later 32-step calibration reused all 48
development roots. Across both stages there are 432 teacher observations on
192 unique problems.

The student experiment fitted a new 43,939-parameter byte GRU using five
selection policies and three initialization seeds. Production DG checkpoints
were outside the run. All executed inference and fitting used CPU.

## Teacher yield under the registered short recipe

The initial setting used four ancestral denoising steps, direct no-think
formatting, a constant `The answer is ` prefill and one 32-token output block.
Four recurrent core visits are the checkpoint's native depth. One visit is
an intervention. Both retain the seven-block coda.

Acceptance required a complete integer answer, EOS termination and an exact
independent solution. The scorer decoded the sampled token IDs itself and
checked checkpoint/source hashes, stopping fields, paired noise and the
recorded denoising trajectory. Every failed output remains in the bundle.

| Family | Train, one loop | Train, four loops | Dev, one loop | Dev, four loops |
|---|---:|---:|---:|---:|
| Modular multiplication | 0/24 | 0/24 | 1/8 | 1/8 |
| Arithmetic updates | 4/24 | 5/24 | 0/8 | 1/8 |
| Pointer following | 4/24 | 5/24 | 0/8 | 1/8 |
| Bitwise updates | 1/24 | 0/24 | 0/8 | 0/8 |
| Graph distance | 4/24 | 2/24 | 3/8 | 1/8 |
| Modular recurrence | 3/24 | 2/24 | 0/8 | 1/8 |
| **Total** | **16/144** | **14/144** | **4/48** | **5/48** |

Across all 192 roots, four loops solved 19 and one loop solved 20. The paired
comparison contains 14 improvements, 15 regressions and 163 ties. This is a
descriptive result on one checkpoint with one paired noise seed per root.

Of the 192 native-depth attempts, 19 passed, 141 ended with an incorrect
integer, 15 failed the answer format and 17 reached the generation cap.
The low yield chiefly comes from wrong answers. Strict parsing is a smaller
contributor.

Examples include `43 + 6 + 8 - 8`, where the correct answer is 49 and the
teacher produced 41, and `(17 * 29) mod 19`, where the correct answer is 18
and the output was 593. A correct final answer verifies the scalar endpoint;
the gym makes no claim to verify free-form reasoning.

Source: [teacher summary](receipts/teacher_summary.json), with every prompt,
token, prediction and verdict in `teacher/` and `selection/` inside the
[receipt bundle](basil_dg01_cpu_receipts.tar.gz).

## Longer denoising did not change the aggregate count

The pinned upstream CLI sets 32 steps for its ancestral option. Its overall
default mode is `gated_of`, and its usual options allow thinking and 1,024
generated tokens. Both CPU stages here retain a restricted direct-answer
format. Their scores therefore describe that recipe and this workload.

The [calibration plan](CALIBRATION_PLAN.md) was written after the initial
yield was known. It changes only ancestral steps on the same 48 development
roots while preserving model, prompt, root seed, initial token noise and
output cap.

| Measure | Four steps | 32 steps |
|---|---:|---:|
| Complete verified answers | 5/48 | 5/48 |
| EOS-terminated outputs | 46/48 | 47/48 |
| Wrong terminated integers | 39 | 40 |
| Matched-root generation time | 86.85 s | 538.72 s |

One recurrence problem improved and one pointer problem regressed. The other
46 outcomes kept their acceptance status. The longer run took about 6.20
times the matched generation time and supplied the same number of correct
answers. The measured net gain is zero; this small exposed cohort does not
establish equivalence between decoding settings.

The full thinking-enabled reference recipe remains untested. Changing
denoising steps alone gave no aggregate benefit on these roots.

Source: [calibration summary](receipts/calibration_summary.json).

## The curation comparison exhausted its candidate pool

The selectors used the exact frozen SmolLM2 tokenizer and tokenizers 0.22.2,
including the existing Aleph Unicode fixture. Their common cap was 2,048
nonpadding positions per policy. Complete examples were preserved, with
family and length quotas held common across policies.

The five rankings were random order, first-answer-token confidence,
observed loop gain, shorter complete examples and task/depth rarity. Every
ranking selected the same 14 roots:

| Corpus measure | Value |
|---|---:|
| Total nonpadding DG-token positions | 707 |
| Prompt positions | 686 |
| Supervised answer positions | 21 |
| Unfilled positions relative to cap | 1,341 |
| Arithmetic roots | 5 |
| Pointer roots | 5 |
| Graph roots | 2 |
| Recurrence roots | 2 |
| Modular and bitwise roots | 0 |

The selected JSONL files are identical. This experiment supplies no ranking
of curation policies because the available pool never forced a choice.
Prompt length dominates this answer-only export, while the loss-bearing
content consists of 21 scalar-answer token positions.

The coda geometry is descriptive metadata. The current package fits no BPD
atlas. A later geometry-based selector has a defined place in the candidate
schema and must compete against the simple controls with measured features.

Source: [selection manifest](receipts/selection_manifest.json). Reverification
and selection replay reproduced all 27 output files byte for byte, recorded
in [the replay receipt](receipts/selection_replay.json).

## The CPU student learned answer priors

Each fit used exactly 204,800 nonpadding byte positions across 100 optimizer
updates. It sampled complete examples with replacement, starting from the
same initialization for each matched seed. The five policies produced
identical weights, presentation schedules and predictions within each seed.
The 15 fit records therefore contain three distinct trajectories.

| Seed | Prediction on every development root | Correct out of 256 | Supervised byte positions |
|---:|---|---:|---:|
| 17 | `4` | 20 | 3,743 |
| 29 | `4` | 20 | 3,671 |
| 43 | `12` | 5 | 3,623 |

All trained answers terminate with EOS. Mean exact accuracy is 5.859375%.
The training-majority control, which always emits 4, scores 7.8125%. The
untrained students score zero and never terminate correctly. The measured
gain from initialization therefore accompanies learning the answer format
and label prior. These greedy predictions provide no evidence of solving
the underlying procedures.

Mean target NLL falls from 5.528349 to 2.729996. The answer distributions
explain why that improvement can coexist with weak task accuracy. The
[student audit](STUDENT_RESULT_AUDIT.md) records the per-family outcomes and
the identity checks. Its [compact receipt](receipts/student_summary.json)
binds the full per-root record in the bundle to SHA-256.

## What this changes for DG Bet

The implemented gym can collect and reject candidates, preserve source
custody and measure costs under both teacher and student tokenizers. It also
exposes a prerequisite for the next run: obtain enough verified training
roots in the intended domains for policies to choose different examples.

The next teacher study should qualify the full reasoning-enabled reference
configuration with an adequate output budget, retaining the current failure
receipts and keeping development outputs outside training. For these
procedural domains, the existing exact solvers can provide an oracle control
and structured, independently checked intermediate states. Their provenance
must remain explicit when compared with Basil output.

Once the candidate pool exceeds the matched corpus budget, compare random,
confidence and loop-gain selection using an actual DG checkpoint. A useful
outcome needs complete-task transfer beyond a label prior, plus retention
on the general-language lane. The incumbent corpus, an autoregressive
teacher, Basil-TSD and a learned BPD selector remain unrun controls.

The 2B figure refers to the intended student parameter count. This run sets
neither its full training-token budget nor its corpus percentages.

## Cost, tests and evidence boundary

The main teacher process took 554.55 seconds with peak RSS of about 2.43 GiB.
The 32-step calibration took 544.61 seconds with peak RSS of about 2.38 GiB.
Student fitting and evaluation took 84.44 seconds with peak RSS of about
0.35 GiB. These are measured process times in this CPU environment.

The final local repository suite passes 932 tests with 22 skips. Focused
Basil tests also exercise CPU fitting and receipt mutation attacks. Ruff
passes across the repository. Exact counts and hosted status are recorded
in [TEST_STATUS.json](TEST_STATUS.json).

All empirical results remain development evidence. The independent unit
for the teacher comparison is the canonical problem; repeated depths and
denoising steps remain paired observations. Student seeds provide a separate
source of variation. Size-extrapolation roots were generated and kept out
of this student's evaluation. Generalization to unseen generator families,
production-scale DG and a compressed coda remains unmeasured.

The EvalMath strict preflight rejected the incomplete mechanistic planning
input because matched sham effects were absent. That post-run audit is
preserved in [its receipt](receipts/evalmath_preflight_receipt.json); it
provides no prospective power claim. The engineering checks and measured
negative outcomes retain their stated scope.

See [reproduction.md](reproduction.md) for every stage, and
[the bundle manifest](basil_dg01_cpu_receipts.tar.gz.manifest.json) for source
and receipt hashes. Model weights and full activation tensors are excluded.
