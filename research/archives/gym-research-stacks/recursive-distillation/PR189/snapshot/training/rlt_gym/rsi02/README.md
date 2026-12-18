# DG-RSI-02: productive repair-kernel qualification

Follow-up to DG-RSI-01 (#186) and [TT-RSI](https://arxiv.org/abs/2611.30965). Evidence class: oracle-informed synthetic positive control, categorical distribution distillation. This is not a full token-level TT-RSI reproduction or an Aleph checkpoint fit.

## Reproduce

From the repository root with Torch and pytest:

```sh
python training/rlt_gym/rsi02/pilot.py --out /tmp/dg-rsi-02.json
python -m pytest training/rlt_gym/rsi02/test_rsi02.py training/rlt_gym/rsi02/test_requests.py -q
```

Local: Torch 2.10.0+cpu, four seeds (11/23/37/53), 1,865 parameters, one CPU thread; 4/4 focused tests passed. Timed arm fitting totaled 11.062 CPU seconds; complete pilot 15.05 wall seconds in this environment. Pilot source SHA-256 9e939a2b416ada8aedabe841cfadd9ab39d3bc1a3a1d4b2e3ab9177fff49384f. Local result SHA-256 4938659d4671fcffa5daeb26386524bbed573cda7477e34eede0fcbcba94abfe; timing fields vary on replay. Generated runs stay outside the repo per AGENTS.md. Full repo checkout, lint and CI were unavailable locally; one pilot source line is 121 characters against the repo's 120-character target.

## Frozen design

A nine-symbol permutation board and query symbol define the target index. A constructed oracle-informed teacher starts uniformly, then makes a 90% move toward the correct index, 6% stay, 2% move away, 2% uniform noise. At the target the directional move is zero. This intentionally supplies productive repair headroom. The teacher does not learn and has privileged knowledge of the target; a student sees board/query/prior only. Supervised SFT is an oracle-label positive control.

Let K be the 9-by-9 transition matrix and P include the uniform null-state row. K1, K2, K4 and K8 distill P K^(m-1). The moving-reference arm regenerates a sampled initial reference from the current student; it targets e_reference K^3 on null rows, with the same K4 targets elsewhere. Fixed-reference samples uniformly instead, executing an otherwise unused student forward pass to match the moving-reference arm's added forward-row budget. Each arm uses identical initialization per seed, 200 AdamW updates, 51,200 training rows; both reference arms use 51,200 extra forward rows. All teacher powers are computed in every arm. Equal optimizer/row budgets are not measured equal FLOPs or wall time across all seven arms. No provider calls.

Board permutations are unique across 640 train, 256 calibration, 384 ordinary and 384 OOD groups. OOD holds out the pattern b[0]>b[1]>b[2]; this is structural shift within the same rule, not family-held-out transfer or a sealed independent test. Before fitting, calibration teacher correctness must increase by at least 10 percentage points between attempt 1 and 4. Actual increase: 45.83 pp. Evaluate all arms without selecting hyperparameters on either test split.

## Results

Exact stochastic first-pass expected correctness (means across four seeds), with greedy accuracy recorded separately.

| Arm | Ordinary expected | OOD expected | Ordinary greedy |
|---|---:|---:|---:|
| SFT | 99.97% | 99.97% | 100.00% |
| K1 | 14.61% | 14.60% | 39.32% |
| K2 | 18.74% | 18.45% | 43.95% |
| K4 | 55.74% | 55.32% | 100.00% |
| K8 | 87.42% | 87.52% | 100.00% |
| Fixed reference | 49.56% | 50.12% | 96.42% |
| Moving reference | 89.74% | 89.64% | 100.00% |

Teacher ordinary expected correctness at attempts 1/2/4/8: 11.11/29.00/57.82/88.64%. K4 and K8 approach teacher depth-4 and depth-8 accuracy with one student forward; null-row TV errors against their respective exact targets are 22.93% and 8.19%. Accuracy compression does not establish uniform operator approximation. Moving-reference minus fixed-reference paired seed effects: +44.81, +42.75, +36.90, +36.26 pp. The moving-reference student exceeds the oracle-informed teacher's eight-attempt expected accuracy by 1.10 pp, but SFT remains superior and the student does not exceed the teacher's access to oracle labels. These are descriptive proxy results, with four initialization seeds sharing public task splits.

The positive control passes repair-headroom and accuracy-compression checks. No autonomous, unlabeled or frontier-model RSI claim. In particular, the supervised target is easy to recover with this weight-shared candidate scorer. K1's nonuniform null readout is approximation error, not teacher headroom.

## Train-only RLT / Aleph integration

```sh
python training/rlt_gym/rsi02/prepare_requests.py /path/to/existing_rlt_corpus_spec.json /tmp/rsi02_checked
```

The command calls the existing RLT corpus builder, reusing its replay or checked-import receipt validation and cross-suite lineage custody. It checks the repair stream digest and selects one verified repair per TRAIN lineage. The bank contains separate student context and privileged fixed reference; the driver must never concatenate the whole record into the student prompt. It fails closed for empty checked repairs. The isolated selection test passed; the full real-corpus invocation was not exercised here. Real checkpoint and source corpus paths must be supplied by the operator.

The response_kl helper implements forward and reverse token KL. It shifts causal logits, aligns the exact same response-token sequence despite different prompt lengths, masks prompt/padding positions, detaches teacher gradients and rejects mismatched response labels. Its unit test uses different context lengths and verifies gradient isolation. This helper is dense over response positions and vocabulary; chunk or microbatch on real 1B weights, and qualify numerical parity before optimizing.

### DG-RSI-03 real-weight gate (operator handoff)

Use the existing Aleph training entrypoint / GDK lane, not an independent production trainer. [PR #129](https://github.com/MoralityLabAI/DataGoblin/pull/129) is the native inference-only runner; [PR #159](https://github.com/MoralityLabAI/DataGoblin/pull/159) documents step-1179 host qualification and hosted checkpoint access blockers. This session lacks mounted Aleph weights and real checked rollout files; direct clone networking unavailable. No actual checkpoint fit or evaluation was executed.

- Supply a local immutable checkpoint, tokenizer and optimizer lineage digest, resource caps and verified corpus spec. Freeze distinct TRAIN/CAL/ordinary/OOD lineage sets; use family-level exclusion for OOD. Do not resume or modify the pretraining optimizer in place.
- Before fitting, qualify the frozen teacher using fixed-clock 1/2/4/8 attempts on CAL, independent environment verification and free-running final accuracy; require >=5 pp net improvement by attempt 4 and report repair and break counts. If it fails, test verifier-assisted or stronger local teacher separately. Separate best-of-N selection from free-running accuracy.
- Generate public response artifacts on TRAIN from the current student. Score the exact same completion under the plain student prompt and a frozen-weight teacher prompt enriched with an earlier reference. Use response-only KL; compare ordinary checked SFT, fixed student-generated references, moving student-generated references, shuffled references, verified references and verified moving references. The privileged verified reference is a separate access class, never a fair substitute for the matched unverified fixed control. Use the same tokenizer, context/response caps, sampled response IDs, train updates and actual token accounting; record verifier calls, rollout and teacher forward cost, and fit wall time separately. Freeze teacher weights within a generation round. Keep teacher/reference artifacts out of student context. Calibrate forward/reverse KL direction on CAL only.
- First run a bounded smoke: 32 TRAIN roots, one round of 16 optimizer updates on a checkpoint copy, then 64 disjoint CAL roots at fixed 1/2/4/8 attempts. Expand to 256 TRAIN roots, 128 CAL and 128+128 ordinary/family-held-out roots only after the smoke verifies hashes, gradients, response alignment and positive teacher headroom. Choose caps according to the operator's available hardware; no automatic checkpoint downloads or paid inference.
- Promotion requires prospective fresh-root gains over compute- and label-access-matched SFT and fixed-reference controls, paired uncertainty, reduced inference work at matched verifier-free accuracy, and no material regression on base capabilities. Archive negative results and never promote from the constructive proxy alone.
