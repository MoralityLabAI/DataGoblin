# DG-RLT-02 campaign qualification

The first Bonsai 2B panel is a new replication on the current seven-family RLT generator. The first capture segment closed at 2026-12-04 00:40 Asia/Taipei with 28 of 105 eligible training roots complete. Independent replay checked 201 actual endpoint replies, including the completed attempts of an interrupted root, against the frozen worlds and reconstructed requests. The verifier accepted 30 replies under both exact and split-name-normalized scoring. Among 23 paired demonstrated failures in this partial train prefix, feedback recovered nine, prior-only recovered six, fresh and generic retry recovered two each, verifier-code-only and public repetition recovered one each, and deterministic schema repair and stop recovered zero. The prefix covers graph and arithmetic roots only. Calibration, ordinary and OOD results require complete cohorts.

## Original evidence

The full nonshallow DataGoblin clone had no object matching `c35e30d`. GitHub's commit endpoint returned 422, and PR #282 contained no copy of the yellow paper, its lane card or its raw generations. The paper's reported results, attributed below, remain archival claims. [PR #282](https://github.com/MoralityLabAI/DataGoblin/pull/282)

| Claim | What was checked |
| --- | --- |
| 2B ordinary, 11/56 to 31/56 | The campaign brief provides these marginals. Without the original root pairing, the paired confidence interval and exact p-value cannot be recovered. |
| 9B OOD, independent resampling 10/44 vs. feedback 4/44 | The checked-in protocol gives discordance 7:1. Recomputing the doubled binomial tail yields 0.0703125. The stated counts imply three joint recoveries. The underlying generations remain unavailable. |
| 4B instruction search accounted for by three split-name fields | The current verifier fixture accepts an otherwise valid plan after these three public fields are copied and still rejects a plan with invalid replicates. Attribution on the original 4B outputs requires those outputs. |

## Live capture and custody

The panel reserves one train demonstration per family from a suite with 112 roots per split. The capture plan has 105 train, 112 calibration, 112 ordinary and 112 OOD roots. Sealed-poison roots stay outside the panel. Each demonstrated failure receives the same eight fork options with matched decoder temperature, seed and token limit for model-generated replies. The initial panel uses one decoder seed. The default server prompt cache approached the enforced address-space cap, so the first segment was interrupted and preserved. The replacement server limits the prompt cache to 256 MiB under the same 4 GiB hard cap. The resumed capture reused only the 28 complete, independently replayed training roots and restarted the interrupted root. Treat wall time and memory separately for the two server settings. The resumed runner SHA-256 is `e19d95b47eb36757fb83b28e5b31cd0dc0a7f1c1040a4cf0a907346125f0d599`.

Independent seed draws produced seven shared worlds across two suites, including ordinary-test worlds that entered train or calibration. The second candidate suite was quarantined. The replacement excludes all 560 pilot worlds during generation and was verified to share zero roots with the pilot. For replication, pass the original GDK suite output as `exclude_suite`. Select controller policies on calibration and keep the replacement suite outside optimization.

The initial capture used registry and runner revision `e0a5dd5233efff7ee52da2af85b537a5f48fa32b`. An overlapping suite-generation call received the same ledger run ID under the original allocator. The move directories and suite digests uniquely identify the artifacts. The allocator now reserves unique run IDs before execution. Use the exact move directories when resolving the original artifacts.

| Resource | Recorded configuration |
| --- | --- |
| Model | PrismML Ternary Bonsai 2 2B PTQ1_0, publisher revision `a6032a5089ac27e96be3a80c7b42d1ad0bd89887`, SHA-256 `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa` |
| Runtime | PrismML llama.cpp `prism-b12232-f702476`, Linux CPU binary, 2,048-token context, 1 slot, reasoning off, 4 generation and batch threads, 0 GPU layers |
| Server cap | vramorama `1dacbc553ee3e008f54b7e7957d2fa11d37f2441`, Linux `RLIMIT_AS=4294967296` soft and hard. A local seccomp launcher allows threads and blocks creation of child processes, verified before loading weights. |
| Resource snapshot | 82,336 input tokens, 5,190 output tokens, 834.12 endpoint wall-seconds and 201 logged verifier calls on model replies. vramorama reported 3,040 MiB peak RSS. The last observed address-space high-water mark before stopping was 4,090,384 KiB. These cover the first segment only. |

### Reproduce the panel

1. Start an operator-owned PrismML llama.cpp server under the 4 GiB process-tree guard. Use `--n-gpu-layers 0 --threads 4 --threads-batch 4 --ctx-size 2048 --parallel 1 --reasoning off` and bind to loopback. Match the publisher's model hash before collection.
2. In GDK, run `rlt_make_suite` with `per_family=16` and a private seed, then use that output as `suite` for `dg_rlt02_capture` in `research_loop`. Pass the local `/v1` URL, verified model alias and a preregistered decoder seed. Record the complete server invocation and resource receipt with the capture.
3. Independently replay requests and candidate receipts with `python -m datagoblin.training_gym.rlt_gym.adaptive_audit --suite "$suite" --capture "$capture" --out "$receipt"`. To inspect an in-flight development capture, add `--split train`.
4. After train capture completes, `dg_rlt02_corpus` reverifies candidates and runs the GDK curation gate. The response-only streams carry task lineage, retry intervention, token counts and verifier receipts. Multi-round rows stay empty until such rounds are collected. Manifests remain candidate-only until training admission.
5. On the completed panel, `dg_rlt02_compare` fits the smoothed table, global and family policies, a fixed random control, linear contextual bandit, regularized logistic predictor and small MLP. It freezes the calibration winner at each price before reading confirmation outcomes. Prices are zero, 1/8192, 1/4096 and 1/2048 per token. It reports accuracy-cost frontiers and paired uncertainty against unaided direct generation.

## Confirmation and student learning

The anchoring test needs paired OOD comparisons on failed demonstrations. Compare fresh with feedback, request with code and prior, and code with feedback. For a matched-length replication, count tokens after applying each model's chat template. Match request-only neutral padding to code, prior and feedback separately, and match a padded code-only prompt to full feedback. The `dg_rlt02_lengths` recipe checks the rendered counts before inference and checks reported usage again after inference. On one logged Bonsai 2B training root the tokenizer matched all five specified comparisons, including feedback against padded prior-only. This qualified token counting only. Use independent suite draws and cluster any repeated decoder seeds by root. The live snapshot cannot establish an anchoring effect, semantic transfer or a policy improvement.

The selected workstation exposed no GPU through the lease mechanism and contained no Aleph-400M weights. The relevant DG-RSI-04 branch identifies `aleph_400m_gold_v1` at step 999, with native SHA-256 `921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a`. Its `stage_cdehi_pipeline.py` requires native weights, the tokenizer and Stage B outputs. Its dossier reports that anchored RSI tied verified SFT on ordinary greedy confirmation. That result motivates retaining verified SFT as the principal control for any DG-RLT-02 student fit. No DG-RLT-02 student weights were updated in this qualification. [DG-RSI-04 dossier](https://github.com/MoralityLabAI/DataGoblin/blob/620c03eb/training/rlt_gym/rsi04/DG_RSI_04_RSI_RUNTIME_08_DOSSIER.md)

For productive recurrence, use the verified single-retry outcomes to label whether a restart or an error-conditioned update recovered a shared failure. Fit reset, state-retention and stopping controls on train roots and freeze them on calibration with matched damping, fixed-depth and compute-matched nonrecurrent baselines. Evaluate the student unaided on a new frozen suite. Hidden-state persistence and external-to-internal transfer need matched real-weight traces and remain unmeasured.
