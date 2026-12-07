# Dory and Nanbeige gym corpus closeout

**December 7, 2026 · Local development collection · Snapshot `d790-n893-682435af`**

The stopped production corpus contains **254,603 native completion tokens**, 2,510 native generation receipts, and 1,683 rollouts. It covers 43 gym labels, with production traces from both models in 42. The collection stopped at the operator's request with the 100M target still open. Dory finished its current rollout and Nanbeige released its GPU lease after ordinal 893. The two ledgers and the trainer-facing projections were frozen and verified again after shutdown.

The clearest native intervention result was Dory's greater sensitivity to a source-token KV donor write in the second recurrent occurrence. Across the untreated pointer prompts, a second loop yielded little average endpoint-margin gain. The most practical finding for data collection was that local checks matter. A correct endpoint can come from two wrong intermediate steps, a valid explanation can accompany a wrong action, and a successful individual turn can still be useful when the episode fails.

## Corpus and training handoff

| Model | Production setup | Rollouts | Native completion tokens | Whole-rollout verifier passes | Rollouts reaching their configured reply limit |
| --- | --- | ---: | ---: | ---: | ---: |
| Dory | 4B Q4_K_M GGUF, generally two loops, CPU and audited CUDA windows | 789 | 104,532 | 151 | 259 |
| Nanbeige | Pinned Nanbeige 4.2 3B, two loops, NF4 CUDA decoder with BF16 head and CPU embeddings | 894 | 150,071 | 151 | 444 |

The corpus has 638 distinct gym/root keys and 1,024 distinct top-level prompt strings. The 578 exact-prompt and occurrence-order model pairs cover 346 gym/root keys, including 129 paired episodes and 125 observed decision forks. Both models passed on 64 pairs, Dory alone on 55, Nanbeige alone on 38, and neither on 421. The matched rows share a completion budget and recorded loop depth. Multiple variants of one world are repeated observations. The pass counts combine schema, action, and episode checks with different meanings.

The token counter uses each model's native completion IDs. It includes repeated outputs and failed attempts. Exactly repeated sequences account for 944 Dory tokens and 13,430 Nanbeige tokens. Each trace preserves source and model identity, prompt, completion, token IDs, verifier evidence, and any native turn receipts. Public operator annotations record the intervention or follow-up chosen, the visible evidence, and the verifier's result.

| Frozen component | Records | Token accounting or purpose |
| --- | ---: | --- |
| Train-source rollouts | 1,431 | 218,566 native completion tokens across 2,223 receipts |
| Research-only rollouts | 252 | 36,037 native completion tokens across 287 receipts |
| Rollout annotations | 1,683 | Source-backed outcome and turn-level notes |
| Operator annotations | 93 | Trace-linked observations and decisions |
| Matched-model annotations | 578 | Frozen-ledger model pairs |
| Within-model control annotations | 296 | Matched variants with shared source and protocol |
| Mechanistic evidence records | 74 | Companion intervention receipts |
| Checked action candidates | 284 | 87,158 Aleph prompt tokens and 3,173 Aleph response tokens before framing or packing |
| Candidate provenance links | 360 | Native receipts behind the deduplicated targets |

The training review includes 40 verified structured-target contrasts, 13 episode-turn contrasts across 12 roots, and 21 checked-field contrasts across 16 roots. Of 93 pairs where only one model passed, the target-contrast review kept 40. It omitted 19 without a comparable rejected target, 17 outside train custody, 15 episode cases routed to separate review, one with the same target, and one without a checked target. Turn contrasts cover BLC-08, COG-04, MOLT-03, Hypergame research taste, and SGRT history. Field contrasts cover BLC-05, BPD-OUT05, and the LDT sorter.

The handoff checks training custody at the root and prompt level, replays actions against the source verifier, and deduplicates on gym, root, prompt, and structured response. The 284 exportable rows are candidates for the next intake decision. This collection credited **zero tokens to an Aleph training run**. DataGoblin's published BLC-07 and BLC-08 intakes are separate source campaigns. The BLC-08 intake reports 48 exact Inkling targets and 15 induced boundary-state repair pairs across 16 train graphs. [BLC-07 intake](https://github.com/MoralityLabAI/DataGoblin/pull/298) · [BLC-08 intake](../rlt_gym/blc08/README.md)

The separate native-stop Dory run completed 100,151 tokens in 349 rollouts and 447 native receipts. Its 4,096-token context and natural reply termination were tracked separately. Its receipt IDs are disjoint from the entire stopped paired corpus. The two runs therefore hold 354,754 raw native completion tokens across 2,957 receipts, with separate collection and intake accounting. Earlier Agonist, art, benchmark, and activation pilots have their own manifests and totals.

## What the model comparisons showed

- **RLT stopping and editing.** The early Agonist edit/no-op panel held prompt IDs fixed across one and two loops. All four two-loop follow-ups used the right edited or unchanged successor and went one valid hop beyond the requested stopping point. All four one-loop follow-ups made other path errors. The two-loop replays reproduced all six archived replies across the four follow-ups and two probes. On a different eight-root RLT witness roster, both one- and two-loop Dory each produced three one-extra-hop witnesses, so the error also occurs with one loop. In production, Dory passed 10 of 31 revision rows and Nanbeige passed 0 of 54. The route-certificate gym went the other way at 0 of 20 and 14 of 46. Those production samples have different mixtures of roots and prompts.
- **Matched benchmark prompts and reply budgets.** An early two-loop panel matched 25 cases on 13 roots. On four worked GSM8K questions each model solved three and reached the limit on one. Both missed all five answer-only cases. On eight RLT witness cases, Dory solved two and overshot three. Nanbeige reached the strict limit on all eight, with complete leading witnesses grading wrong in all eight. A subsequent native-stop Nanbeige run completed eight endpoints and seven witnesses without the pilot's fixed response budget. All eight endpoints were wrong, one witness was correct and six failed the format check. The native-stop panel has zero complete cross-model pairs.
- **Paused Sudoku.** Across seven matched board snapshots, explanations from both models could be collected and checked. Dory had no rule-valid moves in either format. Nanbeige had one rule-valid move in move-only and zero in explanation-first. Both models also stalled on the unassisted three-blank board. After supplying solver-verified candidate sets and normalizing unambiguous digit strings in the checker, the models saw the same prompt sequence, explained and certified the same three naked singles, and completed the board in three turns. Nanbeige's first reply matched the earlier rejected token sequence, isolating a checker-format issue on that turn. The result measures using supplied candidates.
- **Four Seats and explicit world state.** On six shared forecast roots, each model got the realized count right twice under baseline and twice under evidence-first prompting. Both recorded 6/6 baseline schema passes. Evidence-first triggered keyed probability objects and left strict schema passes at 1/6 for Dory and 0/6 for Nanbeige. Diagnostic scoring recovered all six forecasts per model. Correction names were present in all six diagnostic episodes per model, while agreement with the oracle's mode stayed at 4/6 for Dory and fell from 4/6 to 2/6 for Nanbeige. The evidence fields and the final probability forecast deserve separate checks.
- **Pointer decomposition.** On the small BLC-04 presentation pilot, Dory missed full two-hop traversal and the supplied-first-hop version at each loop count, but solved both isolated second-row lookups. The first three matched production Q8 CUDA endpoints reproduced their scalar CPU completion IDs, including both errors. In BLC-07, an explicit row count turned 0/3 correct-length traces into 3/3 while exact solutions stayed at zero. In one BLC-08 graph, two chunked arms returned the globally correct endpoint after wrong local transitions. A repeated chunk reproduced the errors, and the inverse cue stopped at the first wrong boundary. All nine native calls on that graph failed local exact scoring.
- **BLC-01 compactification.** The new adapter grades rank-one coordinate choice and the exact fraction of retained energy under forward-only, readout-only, and joint views. Dory's separate two-root pilot got four of six coordinates right. On the second root its joint choice retained `64/373` of the energy while its forward-only choice retained `196/373`. At shutdown Nanbeige had committed one production forward-only prompt. It selected the correct forward-energy coordinate 1 on the same public prompt where Dory selected 0. These choices retained `64/253` and `144/253` of joint output energy, respectively, because the forward-only objective uses the forward scales alone. The synthetic source's independent 64-root EvalMath preflight returned `REDESIGN_OR_PILOT_ONLY`.
- **Memory, verifier feedback, and proofs.** MOLT receipt handles and full IDs were tested against the same versioned public state. Local replay could credit a legitimate refresh even when a later submission failed. The paired bank variant evaluates a single bank response in both clean and revised worlds and logs it once. In COG-02, a rejection code alone elicited the same illegal rule. Naming its missing premise shifted to a different blocked rule, and displaying the applicable-rule list elicited a legal off-goal lemma. The exact proof checker separates those outcomes. In a COL-CERT episode, Dory's explanations computed two correct halving chains while the submitted odd successors were wrong. The final correct minimum was rejected by the required response format. All three rejected actions remain auditable.
- **Repair with supplied intermediate calculations.** The HAD-03 residual-vector and exact-energy tables made the sources of error testable without changing the legal plans. On one grid both tables yielded the zero-energy optimum. On a second, the residual form yielded energy 48 versus the claimed 32, while the energy form elicited the exact minimum 16. In the LDT sorter and uncertainty tasks, field-level replay salvaged independently checked fields from incomplete answers. The full-answer grades remain available.

## What the interventions showed

### Recurrent KV and causal controls

The first COMP14 and ARG-01-derived replay recorded 800 baseline forwards across Q4 and reference Q5 settings and 336 native causal forwards across 24 intervention roots. The source-KV continuation used 24 independent two- or three-hop roots, matched local copy and erased-source controls, and retained both counterfactual directions. It recorded 432 baseline, 672 intervention, and 120 dose-balanced follow-up forwards. Checkpoint and protocol hashes passed, as did 120 same-value full-head controls across the intervention panels.

In the 12-root dose-balanced panel, moving the same kind of donor write from the first to the second recurrent occurrence increased the donor-directed **local-neighbor** logit contrast by **+2.35**, with a root-bootstrap 95% interval of **[1.88, 2.84]**. The corresponding **endpoint** contrast increased by **+0.83 [0.40, 1.29]**. The broad panel's untreated second-minus-first endpoint margin averaged **+0.015 [−0.192, 0.205]**. Focused two-hop accuracy went from 5/24 to 3/24, and three-hop accuracy stayed at 1/24. Copy controls were 24/24 at both depths. The largest evidence is for where a supplied edit affects a local decision. End-to-end traversal and the origin of a general loop gain remain open.

Later production companion work used the same local NF4 model as Nanbeige's rollouts. A 55-root diagnostic audit covered 110 directed worlds. Clean answers went from 9 correct at one pass to 15 at two, with a mean root margin increase of 1.027. Donor versus matched-sham margin differences at the two recorded slots were close to zero at the aggregate level. Each root's two directions were grouped for reporting. These receipts preserve a second model and intervention context for follow-up.

The earlier Nanbeige 4Q pilot supplied the checkpoint, matched-control protocol, and a quantization warning. On two matched ARG-03 development cases, clean future-program grading was 0/2 at depths 1, 2, 4, and 8 for both NF4 and BF16. Cross-precision program-rank agreement was much lower at depths 4 and 8 than at 1 and 2, and donor and open-loop outcomes differed. Both backends had zero measured current-readout preservation error on the registered controls. The original NF4 pilot observed both device and Windows shared allocations. The 168-case confirmation set stayed sealed. The evidence supports retaining backend identity in every paired receipt. [Published Nanbeige pilot](https://github.com/MoralityLabAI/LoopedTransformers/blob/23248448c177f511cdc70327a96aad4406d137b8/papers/shared_weights_dark_fibers/pilot_nf4_bf16_20261117/README.md)

### SAE and BPD readouts

On the exposed Oakhaven story, an identical first-pass direct donor residual edit shifted the blind action margin by +6.29 at its own horizon and by +0.11 after the second pass. A native second-pass donor shifted it by +6.21. At that later horizon the prompt-trained SAE span shifted it by +0.32, the action-position span by +5.69, and the donor-orthogonal sham by +0.29. The challenge view followed the same pattern with different magnitudes. All 60 first-pass nontrivial write digests matched across budgets, and all 44 same-value repeats matched the full head. The action-position refit was selected after observing the original runs, and it produced 0/4 Oakhaven action flips. Across eight development roots the bounded contrast against sham was −0.01746 versus a 0.05 floor. EvalMath returned `REDESIGN_OR_PILOT_ONLY`. [Oakhaven report and audit](https://github.com/MoralityLabAI/BPD/tree/8f044dbceac2d3119d9a025101e606bd86cebd5f/mechinterp/dark_fiber_gyms/dory_story_sae) · [Merged BPD PR #190](https://github.com/MoralityLabAI/BPD/pull/190)

The benchmark SAE report covered INTELLECT-3 math and logic, GSM8K, MATH-500, and RLT revision. It verified 960 intervention receipts, 120 clean selector receipts, and 20 separate original-format responses linked to activation replays. Across 30 independent development problems the registered bounded action-SAE minus sham mean was +0.00325 versus the 0.05 floor. The repeat and same-value controls passed, the early generated states had high reconstruction error, and the sampled open INTELLECT-3 math and MATH-500 replies reached the budget limit. EvalMath returned `REDESIGN_OR_PILOT_ONLY`. [Benchmark report and audit](https://github.com/MoralityLabAI/BPD/tree/92ae6a143fc3f55f8844bafea12b500f00410878/mechinterp/dark_fiber_gyms/dory_benchmark_sae)

The related FG-LDT physical-dose pilot used two training seeds and 64 development roots per seed. Self writes matched baseline, and equal-dose parameter and residual shams often equaled or exceeded the selected interventions. The root-level planning contrasts were +0.031 and +0.051 against empirical sham floors of 1.00 and 0.75. Both seeds stayed at `REDESIGN_OR_PILOT_ONLY`. In the separate TRM Sudoku smoke, the step-32 clean solutions created a ceiling. On a stalled early view the Yagiz donor brought the board from 54 to 81 correct cells at step eight while sham reached 58. The fixed roster search found eight of 24 required stalled roots, and the full registered campaign remains unexecuted. These are separate from the language-model corpus.

## DataGoblin operator and art pilots

The two authored Agonist rounds yielded 44 public decision events, 26 native Dory replies, 2,141 Dory completion tokens, and 14 pending train-split candidates. The first RLT round fell from 2/3 verified opening replies to 1/3 after challenge. The three Collatz roots yielded zero verified proofs. In the second round, AGN-02 went from 2/2 verified openings to 0/2 follow-ups. MOLT-GOBLIN-01 stayed at 1/2 on both passes. These pilots record choices of cue, edit, sham, and challenge timing followed by exact verifier outcomes. [DataGoblin pilot and offline replay](https://github.com/MoralityLabAI/DataGoblin/blob/5521071d7957640d73c96c696aa5f152af283f42/Agonist/dory_gym_pilot.md)

The Goose-backed pointer run logged eight independent roots, 16 episodes, and 32 Dory attempts. The verifier accepted 18 completions and rejected 14, including 11 illegal-edge and three JSON failures. Six episodes were right on both turns. Four challenges repaired a wrong answer and two induced a regression. The Oakhaven builder's first draft failed the interface check, and a schema-guided native repair yielded one verified dev pair. All four blind/challenge player turns replayed correctly on the held-fixed scene. Its evaluation custody yielded zero live training candidates.

Dory authored the canvas scene and character geometry, palettes, and revisions. DataGoblin gave briefs, diagnosed rendered failures, and rasterized the returned data deterministically. The art workbench saved 43 attempts, 17,208 Dory completion tokens, and eight exported asset versions across the base art, sprite revision, and Warden redo bundles. The 20×22 rectangle figures passed rendering while reading as blocks. Full-body freeform contours often fragmented. A 32×40 named-parts portrait format gave clearer faces, with connected silhouettes, recognizable features, prop or costume cues, and native-size inspection. After a clipped Warden draft, DataGoblin requested a compact brush table. The selected constrained native reply rendered with 11 colors, nine visible pixels for each eye, and six for the mouth. The art-assets skill records these checks and calls for the model to supply every repair. These receipts belong to the render workbench.

## Runtime and collection boundaries

- The 4 GiB RTX 3050 ran Dory Q4 with two native loops and an **8,192-token** window. Q8_0 keys and values used 952 MiB. The full-offload Flash Attention recall probe used 8,185 input tokens plus seven correct output tokens, took 41.45 seconds, and peaked at 3,459 of 4,096 MiB of device memory. The 8K GPU collector completed a 53-rollout production window with 89 receipts and 2,824 tokens. The earlier 3,072-token number came from a runner default.
- CUDA graph permission reproduced the same tokens and first-head fingerprints on four matched probes, with slower aggregate short-gym time in that replay. Dory CPU prefix reuse could preserve greedy and seeded completions and continuation-head fingerprints at aligned 256-token boundaries. Verified DT01 and MOLT follow-up calls went from 63.5 to 19.1 seconds and from 73.3 to 32.0 seconds after their respective primers. A full 226-token MOLT collector replay matched exactly. Primer costs are archived separately.
- VRAMorama serialized GPU residency while the WSL Dory lane ran in parallel. Nanbeige used resident rollouts and source-KV exercises on one leased model. Scalar parity gates blocked six width-two compaction trials and the episode-batch probe that changed token IDs. Width three passed six historical comparisons and the replacement lease's fresh canary. That lease checked only width three and used scalar episodes, skipping checks whose recorded median times totaled about two minutes. The replacement lease took 305 seconds from GPU model-ready to its first committed row. The previous lease took 446 seconds to reach the end of its decoder checks and then failed the import. A bounded KV-buffer trial matched output and stop behavior but added 46–60 MiB without a useful time gain.
- The collector saved native turns before advancing verifiers and committed cohort receipts and recipe cursors together. An audit read once saw Dory's cursor one row ahead and succeeded on a fresh read. The audit retries that specific error while continuing to require exact cursor binding. A Windows import collision initially stopped BLC-01 after decoder startup. Binding the scorer to its source checkout allowed the replacement lease to commit the first BLC-01 row. The final lockstep snapshot rebuilds and checks matches from its own archived ordinal prefixes.

## Freeze and evidence index

`d790-n893-682435af/source_snapshot_manifest.json` has SHA-256 `e26b598745d717c9b4d2acf7c1680f1139312c72a6aff428c58aa01d2cf456f0`. The corresponding `corpus_handoff_manifest.json` binds that hash, the action-projection policy, evaluation custody, and Aleph token counts. The checked candidate archive SHA-256 is `469f58ae29eab184087b1072da224d4880ba7bf93fc7b295e0e8d3dacd2d4ec6`. The sibling `training_yield/d790-n893-682435af/` contains the three checked review reports. These artifacts are in the stopped host's configured corpus archive. This Git report carries aggregate measurements and the evidence locator names.

| Finding | Evidence locator |
| --- | --- |
| Final ledger cut, comparison, and stop | `final_stop_snapshot_20261207.json`, `operator_stop_20261207.json`, `latest_audit.json`, `paired_summary.json`, `coverage_inventory.json` |
| Independent 100k Dory run and overlap check | `dory_gym_100k/0ab7940c267b/result.json`, `cross_run_receipt_audit.json` for the earlier cross-run checkpoint |
| Agonist, RLT loop replay, Goose, world, and art | `datagoblin_gym_bouts.zip`, `dg_gym_round2_bouts.zip`, `dg_rlt_loop_replay.zip`, `dory_hops_kv_goose_bundle.zip`, `dory_storyworld_bundle.zip`, `oakhaven_art.zip`, `oakhaven_sprites_v2.zip`, `warden_redo_bundle.zip`, `dory_pretrain_yield_audit.json` |
| Native pointers and readout tests | `dory_q4_experiment_bundle.zip`, `hop_source_kv_audit.json`, `hops_kv_effects.json`, `hops_balanced_effects.json`, `nanbeige_mechinterp_audit.json` |
| Matched language rollouts, Sudoku, Four Seats, and FG-LDT | `bpd_campaign_20261206_receipts.zip`, `bpd_campaign_20261206_matched_rollouts.json`, `bpd_campaign_20261206_sudoku_pause_comparison.json`, `bpd_campaign_20261206_natural_stop/comparison.json` |
| BLC-01 paired pilot and Nanbeige recovery | `blc01_compactification_pilots/9d050cbdcb/matched_nanbeige.json` |
| 3050 runtime measurements | `dory_q8_context_8192/defa7a0734/result.json`, `nanbeige_width_admission_audit.json`, `dory_prefill_microbatch_probes/41186d781c/request_alignment_heldout.json` |

## Production coverage by gym

Each `pass` is the source verifier's whole-rollout requested-fields result. Rows include multiple presentations and episodes. The table describes collected data and uses each model's actual sample sizes.

| Gym | Dory rows | Dory tokens | Dory pass | Nanbeige rows | Nanbeige tokens | Nanbeige pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AGN-01 paired decisions | 8 | 345 | 8 | 8 | 413 | 6 |
| AGN-01 world authorship | 3 | 1,001 | 3 | 3 | 1,079 | 3 |
| AGN-02 | 15 | 995 | 15 | 27 | 1,442 | 27 |
| BLC-09B | 30 | 4,793 | 2 | 30 | 6,265 | 5 |
| BPD BLC-01 rank-one retention | 0 | 0 | 0 | 1 | 10 | 1 |
| BPD BLC-04 decision-relative pointer edits | 35 | 466 | 7 | 10 | 680 | 2 |
| BPD BLC-05 permutation edits | 10 | 1,755 | 0 | 11 | 1,953 | 0 |
| BPD BLC-07 isolated traversal | 56 | 1,230 | 3 | 16 | 198 | 0 |
| BPD BLC-08 boundary state | 28 | 618 | 5 | 8 | 126 | 1 |
| BPD COG-04 | 10 | 2,080 | 1 | 23 | 3,911 | 0 |
| BPD Four Seats | 3 | 145 | 3 | 2 | 84 | 1 |
| BPD HAD-03 repair | 28 | 2,246 | 7 | 8 | 498 | 2 |
| BPD MD-02 composition | 20 | 2,163 | 0 | 22 | 2,227 | 0 |
| BPD SAU-TRACE02 recurrent access | 7 | 708 | 0 | 2 | 384 | 0 |
| BPD Sudoku pause | 15 | 1,020 | 0 | 26 | 1,863 | 0 |
| BPD-COL-01 | 11 | 3,080 | 0 | 25 | 7,000 | 0 |
| BPD-DT01 | 53 | 10,312 | 0 | 87 | 24,212 | 0 |
| BPD-OUT01 output quotient | 14 | 3,125 | 0 | 4 | 896 | 0 |
| BPD-OUT03 gradient split | 14 | 2,688 | 0 | 4 | 719 | 0 |
| BPD-OUT04 label uncertainty | 12 | 2,568 | 0 | 22 | 4,924 | 0 |
| BPD-OUT05 sign and MAE | 22 | 5,558 | 0 | 22 | 5,561 | 0 |
| BPD-OUT06 Bayes abstention | 20 | 2,628 | 0 | 22 | 3,075 | 0 |
| BSAR-02 | 6 | 501 | 3 | 11 | 815 | 6 |
| BSAR-03 | 12 | 682 | 12 | 22 | 1,367 | 7 |
| BSAR-05 | 20 | 2,617 | 15 | 21 | 2,733 | 11 |
| BSAR-09 | 20 | 3,707 | 2 | 20 | 3,473 | 10 |
| DataGoblin COG-02 lemma ledger | 14 | 860 | 0 | 4 | 166 | 0 |
| DataGoblin COL-CERT | 7 | 1,727 | 1 | 3 | 413 | 0 |
| DataGoblin LDT array sorter | 20 | 2,096 | 4 | 22 | 1,418 | 5 |
| DataGoblin MOLT-03 memory panel | 20 | 2,898 | 0 | 22 | 225 | 0 |
| DataGoblin MOLT-04 paired retention | 7 | 496 | 1 | 2 | 240 | 0 |
| DataGoblin Tinker RLT curriculum | 28 | 3,116 | 16 | 8 | 2,588 | 0 |
| HAD-12 coloring | 17 | 3,986 | 0 | 17 | 2,851 | 7 |
| Hypergame research taste | 10 | 2,193 | 1 | 10 | 1,266 | 0 |
| MOLT episode | 54 | 10,085 | 1 | 56 | 15,009 | 0 |
| MOLT retention | 20 | 1,653 | 12 | 46 | 6,624 | 15 |
| MOLT-GOBLIN-01 | 15 | 3,128 | 4 | 26 | 5,805 | 6 |
| RLT route certificate | 20 | 2,646 | 0 | 46 | 5,306 | 14 |
| RLT rule revision | 31 | 5,276 | 10 | 54 | 10,389 | 0 |
| RLT world suite | 11 | 2,492 | 6 | 25 | 7,079 | 9 |
| SGRT history | 21 | 2,760 | 1 | 46 | 6,890 | 5 |
| SGRT-HoloARC | 11 | 1,639 | 1 | 25 | 5,600 | 0 |
| Tinker Gym | 11 | 450 | 7 | 25 | 2,294 | 8 |
| **Total** | **789** | **104,532** | **151** | **894** | **150,071** | **151** |
