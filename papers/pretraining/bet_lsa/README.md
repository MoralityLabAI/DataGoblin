# What should Bet learn from Aleph and READOUT-05?

**Test whether the model changes its answer when the requested field changes.** A decoder can predict a repeated format perfectly while carrying the wrong decision across every row. The example below reproduces that failure with Aleph's tokenizer.

This note compares Astra's pretraining tournament design with the earlier DataGoblin experiments. The available Astra record covers the bracket and its amendments. Its completed arm logs and leaderboard remain unverified. All new results here come from CPU replay of fixed text. The 2B proposal remains a design.

## A counterexample with six rows

Ask for left/right on the rows A|B, C|D, E|F, G|H, I|J and K|L. Supply two possible responses to [the original proposer][algo]. One starts with `A/B` and continues correctly. The other starts with `B/A` and reverses every pair. At each step the proposer sees only the prompt, committed prefix and remaining budget. The replay checks each draft against the supplied continuation.

| Tokenizer | Exact rows in the two responses | Accepted template guesses in each | Calls in each | Scored positions in each |
|---|---:|---:|---:|---:|
| Aleph's SmolLM2 | 6/6 and 0/6 | 16/16 | 7 | 23 |
| Qwen3 | 6/6 and 0/6 | 11/15 | 6 | 21 |

All recorded counters coincide within each tokenizer. The first row fixes the choice of columns. A good draft then projects that choice faithfully. Any quality score based solely on those counters must assign the two answers the same score. This is an exact example about the statistic. It supplies no estimate of how often either model makes this error.

## Where the experiments agree

### Preserve the direct control and check each seed

The [November Aleph confirmation][confirm] held the schedule fixed at 24 visits. Its challenger scaled the first 23 block updates by 0.12069383. I paired both endpoints in the [original decision JSON][decision]. Positive values favor damping.

| Matched initialization | Relative decrease in nats per byte | Checked gain in percentage points |
|---|---:|---:|
| 137 | +0.114% | −1.302 |
| 163 | −1.109% | +0.781 |
| 191 | +2.118% | −0.130 |

The lower-loss arm lost on checked reasoning in every pair. The aggregate changed from 2.88249 to 2.87128 nats per byte and from 12.847% to 12.630% checked success. Both arms failed fresh competence. Resampling training seeds as well as examples gave intervals of [−1.09%, +2.08%] for text gain and [−2.08, +1.82] points for checked gain. Three seeds cannot establish a general tradeoff.

In a [separate 33-fit study][arch], fixed prelude rereading scored 56.51% against 60.68% for a local read at the same site under severe corruption. Direct recurrence reached 60.61% with two passes and 57.88% with three. Whole-pass RLT and matched whole-pass damping coincide at two passes. Global per-block damping is a separate intervention. Deduplicate equivalent controls before spending a scout slot.

### Score the decision before rewarding repeated structure

The [LSA work-recipe pilot][wr2] provides a warning for auxiliary losses. At 300 updates, a quarter-weight trace term gained 0.44 points on macro OOD and lost 1.07 points on the target family. The [two-round Horn comparison][wr1] also moved from +9.8 to −2.7 points on joint OOD. The joint contrast changes architecture and recipe together.

In [AFG-08][afg], early Aleph's held-out CE improved from 9.72 to 6.663 while adjacent repeats dropped from 1.00 to 0.20. Suffix drafting fell from 2.704 to 1.110 tokens per verification call as repetition abated. A rank-64 head reading coda state at visit 23 reached 1.107× serial throughput. The early model still missed language gates. Reusing the coda is worth testing on a mature model.

The [WikiSearch investigation][wiki] found that the overnight 0.5075-nat improvement was on SmolData labels. WikiSearch passes measured a different task. Later [evidence selection][evidence] increased supported passes from 6/60 to 57/60 on structured questions with a fixed reader and extra page scanning. Every training comparison should identify the bytes scored and the evidence the reader sees.

## Map the tournament into LSA

Keep [Loop Schedule Algebra][lsa] at $A=(S,\Phi,w,\rho,g,\sigma,\pi)$. Aleph's [stack notation][stack] gives

$$w(r,s)=P_1(A_5B_5)^rY_2^sD_1,\qquad V=2+10r+2s.$$

The [native code][native] uses one residual stream for direct execution. Its physical order at $(2,1)$ is block 0, blocks 1 through 10 twice, then 11 through 13. A distinct soft-answer register would need its own implemented read/write rule. The [proposed 1.996B geometry][bet] retains this stack. All four arms below can be described without changing the algebra.

| Tournament question | What changes | Control to retain |
|---|---|---|
| Can rereading recover a corrected field? | Read sets in $w$, residual mixing $\rho$ and any extra states in $S$ | Same-site local read with matched displacement. Test a changed field and a no-op. |
| Does geometry improve learning? | Optimizer and parameter ownership in the run record. Keep $g$ fixed. | [Production][aleph] uses Prime v0.12 on all 98 hidden matrices, once per physical matrix after summing visits. AdamW owns tied lexical weights and norms. Core-only Muon changes the control to 70 matrices. |
| Where should extra supervision land? | Loss sites $\sigma$, any added head in $\Phi$, and $g$ only if gradient visibility changes | Compare terminal loss with a coda prediction loss. Match auxiliary mass with a random-position control. |
| Do packing or data weights help? | Corpus order, target masks and loss weights. Change $\pi$ only when state persists or resets differently. | Production already isolates documents. Test a specific change in packing yield or span weight on identical source documents. |

The [matched Muon run][muon] measured 2.569000 dev nats for Prime versus 2.575836 for AdamW after four update groups. The FP32-normalized variant reached 2.568976. This short comparison supports keeping the incumbent as the reference. It supplies no common-threshold speed estimate.

[READOUT-05][report] belongs in the [inference controller][ctrl] $\mathcal K$. It observes committed output, infers field slots and literals, substitutes subsequent rows and retokenizes across the join. A changed committed token disqualifies that plan. The target examines up to seven guesses plus a correction or bonus and discards rejected cache entries. Aleph's [CPU-LOOP-04][cpu] already describes verification and rollback across 24 logical KV histories. Preserve that interface when changing the proposer. Charge target computation internally and account separately for any external task checker.

## Replay with Aleph's tokenizer

The original Qwen3-1.7B CPU study saved 18.35% of elapsed time against the fastest matched control on 12 selected tables, with a paired 95% interval of 5.10% to 30.07%. It took 13.20% longer on eight other prompts. Only two table responses were exact prefixes of the requested output. In [the supplementary complete-answer panel][complete], all six missed strict formatting. A relaxed check recovered all records on those six. The implementation generalizes field substitutions beyond contiguous copying. Of 31 template drafts accepting at least two tokens, 21 accepted sequences had never appeared as one contiguous history span.

I checked all 14 receipt digests and reran the upstream summary and audit. The new [replay](replay.py) uses the pinned external proposer unchanged. With the original Qwen chat framing it reproduces the token IDs and six counters for all 200 paired rows. The comparison below then uses the same unframed user text and identical response bytes for both tokenizers. It checks exact round trips, excludes EOS and charges the initial choice as one call. Dropping the Qwen framing changes one proposed position on the primary transfer arm, from 464 scored positions to 465.

For $C$ calls, $A$ accepted guesses and $P$ proposed guesses, emitted IDs equal $C+A$ and scored positions equal $C+P$. Here a scored position is one output decision, including discarded work. Prompt processing and latency require separate measurements. These conventions include the first output from prefill. [FG-X5.10][fg] counts decode rounds after prefill.

| Fixed Qwen output bytes on the 12 tables | Qwen calls / positions, 384 IDs | SmolLM2 calls / positions, 407 IDs |
|---|---:|---:|
| Serial | 384 / 384 | 407 / 407 |
| First-match lookup, up to 7 guesses | 189 / 1,054 | 200 / 1,148 |
| Published row transfer with short suffix fallback | 157 / 465 | 168 / 508 |
| Row transfer with first-match fallback capped at 1 | 152 / 456 | 159 / 484 |
| Row transfer with first-match fallback capped at 2 | 136 / 477 | 144 / 515 |
| Row transfer with first-match fallback capped at 7 | 117 / 666 | 126 / 715 |

**Give the template and the fallback different budgets.** On the SmolLM2 replay, a one-token fallback reduced both totals. A two-token fallback saved calls on all 12 tables relative to published transfer, with 24 fewer calls and seven more scored positions overall. On the SmolLM2 replay of the full canonical answers the two-token fallback used 231 calls and 1,314 positions against 250 and 1,322 for published transfer. These latter strings are supplied ideal answers of different lengths, useful only for sensitivity analysis.

The eight other prompts gave 145 calls / 221 positions for published transfer, 142 / 255 for the two-token fallback and 122 / 324 for lookup. Checking for a table before calling transfer gave 127 / 280. Table presence alone also admits two non-transformation requests. All seven fallback widths were explored on the same prompts. This is a screening result on fixed trajectories. No Aleph output was generated. Native latency and numerical equivalence across kernels require fresh measurements.

One practical tradeoff follows from these counts. Suppose a call costs a fixed $a$ plus $b$ per scored position, with equal planning cost. The two-token fallback saves $24a-7b$ against published transfer on the 12 tables. Against the one-token fallback it saves $15a-31b$. Under this approximation the two-token cap wins the latter comparison only if $a/b>31/15$. Measure costs by actual width before choosing a cap. The shared 24-visit stack makes the cost of reloading weights especially relevant.

## A discriminating Bet experiment

1. Keep Astra's pretraining bracket and use the actual production control above. The scaled baseline brings the semifinal to six runs. Count 300 scheduled GPU minutes plus 60 for overhead under the six-hour proposal. Record the actual charges. Keep the same scored UTF-8 spans across arms and divide total NLL by their byte count. At one common loss reached by both curves report baseline cost divided by challenger cost separately for seconds and effective FLOPs. Report absent overlap as unmeasured. The $r+2$ and $r+4$ extrapolation checks from $r=2,s=1$ cost 44 and 64 visits per token.
2. Cross direct versus matched reread with ordinary versus decision-weighted CE. A training-only oracle constructs paired tasks by changing a field order instruction or editing one upstream value. Mark the first differing target ID after the common prefix. Increase weight there, preserve total label mass and use a sham with the same weight at a matched unrelated position. Keep the templates and source families for confirmation separate. Score exact success on both variants and unchanged answers on no-ops. Report later correct fields conditional on the first decision as a diagnostic. Keep the primary unconditional. Test whether the extra gain from the weighting differs by read path.
3. Compare the original decoder and the one- and two-token fallback caps on frozen checkpoints. Include serial and native lookup. Replay all 24 cache visits after rejections and compare every committed greedy ID with the serial run. Measure time per exact completed record on fresh transformations and cost on ordinary requests. Retain format failures. Use independent model seeds and source families for uncertainty. Calibrate sham variance on development data before any mechanism claim.

Astra's scout alone cannot resolve a general mechanism. The two-by-two test and matched shams are follow-up proposals requiring their own budget. No training or serving change is active.

## Reproduce the evidence

See [REPLAY.md](REPLAY.md) for the exact input pins, digest and commands. The analysis code and tests are in this repository. Upstream text, vocabulary files and weights stay outside this bundle.

[confirm]: https://github.com/MoralityLabAI/DataGoblin/blob/6c7d16bfbdee53329197319ff4cf9ee7d6222665/training/aleph_next/CONFIRM14_RESULTS.md
[decision]: https://github.com/MoralityLabAI/DataGoblin/blob/6c7d16bfbdee53329197319ff4cf9ee7d6222665/training/aleph_next/CONFIRM14_DECISION.json
[arch]: https://github.com/MoralityLabAI/DataGoblin/blob/6c7d16bfbdee53329197319ff4cf9ee7d6222665/training/aleph_next/ARCH_RESULTS.md
[wr2]: https://github.com/MoralityLabAI/DataGoblin/blob/e7527cc68e5f6b22813fc7f0c5580387d8241e16/reports/lsa_wr02/PILOT_AND_CONFIRMATION.md
[wr1]: https://github.com/MoralityLabAI/DataGoblin/blob/716d281bb759e54328143f01906ab9a50b47cb39/reports/lsa_wr01/LSA_WR_01_RESEARCH_REPORT.md
[afg]: https://github.com/MoralityLabAI/DataGoblin/blob/d0878d554b01d17cdba8eb3886e6697a8365254b/research/archives/aleph-recovery/PR-120/source/training/aleph_native_floodgates/receipts/afg08_100m_5080_20261129/REPORT.md
[wiki]: https://github.com/MoralityLabAI/DataGoblin/blob/8b85c39d0f4883d975e03b04159e48bc93a8ffc6/training/posttraining/gyms/dg_eval01/RESULTS.md
[evidence]: https://github.com/MoralityLabAI/DataGoblin/blob/51bb95c86855854a00205d04ea76ad059b4b749a/training/posttraining/gyms/dg_eval03/RESULTS.md
[lsa]: https://github.com/MoralityLabAI/LoopedTransformers/blob/85eee03222ce7604819a5075031fe1f71a899a32/reports/looped_transformer_algebra_v0.md
[stack]: https://github.com/MoralityLabAI/LoopedTransformers/blob/bb04d3ee44e3d1c31d8bba490e613d1c7852e9a2/lsa/instances.py
[native]: https://github.com/MoralityLabAI/DataGoblin/blob/5dd19b76d00aacfa7fca1d556727a31df906e880/training/aleph_rlt_placement/gym.py
[bet]: https://github.com/MoralityLabAI/DataGoblin/blob/5dd19b76d00aacfa7fca1d556727a31df906e880/training/reports/2026-12-07_aleph_2b_muon_tpu_review.md
[aleph]: https://github.com/MoralityLabAI/DataGoblin/blob/d0878d554b01d17cdba8eb3886e6697a8365254b/papers/pretraining/ALEPH_1B_PRETRAINING.md
[muon]: https://github.com/MoralityLabAI/DataGoblin/blob/d0878d554b01d17cdba8eb3886e6697a8365254b/research/archives/engineering-stacks/optimizer-pilots/PR310/snapshot/training/reports/2026-12-08_dg_muon_tournament_01_report.md
[algo]: https://github.com/patrickdugan/TranscendgramReals/blob/c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab/research/certified_token_readout/readout05/ALGORITHM.md
[report]: https://github.com/patrickdugan/TranscendgramReals/blob/c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab/research/certified_token_readout/readout05/REPORT.md
[complete]: https://github.com/patrickdugan/TranscendgramReals/blob/c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab/research/certified_token_readout/readout05/COMPLETE.md
[ctrl]: https://github.com/MoralityLabAI/LoopedTransformers/blob/ad3da71f152fa6b2d7eed0c7d23db161bf2e8bc1/docs/lsa_inference_controller_v1.md
[cpu]: https://github.com/MoralityLabAI/DataGoblin/blob/d0878d554b01d17cdba8eb3886e6697a8365254b/research/archives/engineering-stacks/native-inference/PR153/snapshot/Agonist/cpu_runner/CPU_LOOP_04_SPEC.md
[fg]: https://github.com/MoralityLabAI/DataGoblin/blob/d0878d554b01d17cdba8eb3886e6697a8365254b/research/archives/resident-cpu-inference/PR-159/source/Agonist/cpu_runner/receipts/fg-x5-10-20261130/DECODE_ECONOMICS.md

Run the [10M cross-benchmark gym](GYM.md) with the [example bracket](tournament.json).
