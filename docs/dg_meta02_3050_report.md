# DG-META-02: RTX 3050 development campaign

**Result: no worthwhile adaptive research-manager effect was demonstrated.** Students were near
the 12.5% eight-class chance level, and the attainable hindsight ceiling was close to the strongest
nonadaptive policy. This is development evidence, not a promotion or independent confirmation.
The full aggregate data are in `docs/dg_meta02_3050_aggregate.json`; no per-root receipts are released.

## Panel and resources

The final, separately frozen paced campaign completed **672/672 fits**: 48 TRAIN roots and 64 DEV
roots, with 16 roots per family in each applicable split. Development comprises 48 in-family roots
(add, xor, affine) and 16 permutation-family roots. Each root has all six matched arms. Width was 64,
four loops, batch 32, 256 updates and 256 examples per scoring length. A 50 ms pause followed every
update in every arm. Sequence lengths were 7, 11 or 15; the long evaluation used length + 4.
Within each of add, xor and affine, all TRAIN and DEV roots use the same deterministic task table;
their root seeds vary initialization, batches and scoring draws. Permutation tables vary by root.
An independent receipt audit found 112 distinct roots, disjoint TRAIN and DEV root IDs, all six arms
for every root, and matching recorded updates, parameter counts and token visits within each root.
The runner resets the same weight and batch seeds across arms; the receipts do not retain initial
weights or training batches, so the audit cannot independently compare those tensors.

The paced job took 12,160 seconds (3 h 22 min 40 s), including cooling pauses and replay, and
completed at 02:27 Taipei time on December 10, before the 06:29 outer deadline. Completed fits sum
to 12,149 seconds, with 59,965,440 train tokens and 239,861,760 block-token visits; each arm had
37,192 parameters. These block visits do not equalize FLOPs: the KV arms do extra attention work.
Peak PyTorch reserved memory was 56 MiB; the independent monitor sampled up to 147 MiB device use
and 81°C. The 4 GiB process-tree RAM cap peaked at 2,379 MiB and was not hit. All recorded fit
diagnostics and short/long scores were finite. The PyTorch allocator limit was 55%; it is not a
whole-device cap. The vramorama lease reserved 3,400 MiB, and an independent monitor renewed it,
checked GPU processes, memory and temperature, and enforced the outer deadline.

The documented small CUDA pilot completed 84 fits at 0.645 seconds per fit on average, with 26 MiB
peak reserved VRAM and finite diagnostics. A full-size, length-15 TRAIN-only calibration measured
4.78–5.49 seconds per unpaced fit. The initial unpaced tournament was stopped after three 85°C
samples: 234 fits across 39 complete roots had been saved, with no nonfinite recorded metrics.
It is retained separately and is not pooled with the paced campaign. After cooldown, a separate
TRAIN-only calibration with the 50 ms pause measured 18.03–18.45 seconds per fit; the full paced
configuration was frozen before inspecting development scores. It reused the same default roots,
so the two attempts are not independent replications. An initial pilot launch also failed before
any fit because PyYAML was absent from its Python path; the corrected launch is the one reported.

## Policy replay

Each policy receives the residual diagnostic and a budget of **two further experiments**. The
selected arm is the best observed diagnostic; its score is the mean of independent short and long
terminal exact accuracies. Costs below are sums of the residual and two selected fit times, including
the cooling pause. The exhaustive tournament actually ran all six arms; replay costs are
counterfactual and do not establish realized savings. Random is one seeded draw per root.

An independent restricted-view replay reproduced all 384 recorded decisions (six policies on
64 DEV roots), using diagnostic-only TRAIN records and DEV baseline plus ultimately selected-arm
diagnostics. It checked that no unselected DEV arm was read and that private score fields were
unavailable to the policy. This is a post-hoc access check, not a proof of the order in which
diagnostics were released or of isolation for an external model. The sanitized counts are in
`docs/dg_meta02_3050_policy_audit.json`.

| Panel | Policy | Score | Short | Long | Regret | Replay seconds/root |
|---|---|---:|---:|---:|---:|---:|
| In-family | Random | 0.1218 | 0.1232 | 0.1204 | 0.0113 | 54.14 |
| In-family | Fixed | 0.1213 | 0.1214 | 0.1211 | 0.0118 | 54.47 |
| In-family | Heuristic | 0.1236 | 0.1248 | 0.1225 | 0.0095 | 53.98 |
| In-family | Length-static | 0.1217 | 0.1226 | 0.1209 | 0.0114 | 54.10 |
| In-family | Diagnostic-static | 0.1204 | 0.1205 | 0.1202 | 0.0127 | 54.24 |
| In-family | Adaptive | 0.1216 | 0.1235 | 0.1197 | 0.0115 | 54.24 |
| Held-out permutation | Random | 0.1227 | 0.1216 | 0.1238 | 0.0153 | 54.16 |
| Held-out permutation | Fixed | 0.1224 | 0.1218 | 0.1230 | 0.0155 | 54.46 |
| Held-out permutation | Heuristic | 0.1215 | 0.1177 | 0.1252 | 0.0165 | 54.02 |
| Held-out permutation | Length-static | 0.1250 | 0.1272 | 0.1228 | 0.0129 | 54.17 |
| Held-out permutation | Diagnostic-static | 0.1235 | 0.1265 | 0.1206 | 0.0144 | 54.30 |
| Held-out permutation | Adaptive | 0.1260 | 0.1262 | 0.1257 | 0.0120 | 54.21 |

The primary adaptive-minus-diagnostic-static paired difference was **+0.00126** in-family
(48 roots; root bootstrap 95% interval [0.00000, 0.00269]) and **+0.00244** on permutation
(16 roots; interval [-0.00024, 0.00635]). These are approximately +0.13 and +0.24 percentage
points, well below the provisional +5 point effect. The held-out interval includes zero. The
bootstrap resamples roots, not families, and does not establish transfer to a population of new
families. The corresponding adaptive and diagnostic-static costs are nearly equal.

An exploratory post-hoc breakdown gives adaptive-minus-diagnostic-static differences of +0.00098
on add, -0.00061 on xor and +0.00342 on affine (16 DEV roots each). Adaptive and diagnostic-static
chose the same final arm on 35 of 48 in-family roots and 12 of 16 permutation roots. These small
subgroups were examined after seeing the main results; they are not independent confirmations or
a basis for choosing a family-specific policy. Root resampling also cannot represent variation in
the fixed in-family task tables.

The exhaustive hindsight ceiling was 0.1331 in-family and 0.1379 on permutation. Headroom above
the strongest observed nonadaptive policy was only 0.00948 and 0.01294 respectively. The adaptive
policy scored below the strongest in-family nonadaptive policy, and captured about 7.5% of the
held-out panel's small headroom. These ceilings use noisy finite score batches and are not a
noise-free upper bound on what a different experiment could learn.

## Architecture controls and next hypotheses

In-family, prefix KV minus shuffled KV averaged +0.00077 (paired root bootstrap 95% interval
[-0.00138, 0.00305]); on permutation it was +0.00305 ([-0.00098, 0.00745]). Auxiliary minus
residual averaged -0.00102 ([-0.00460, 0.00248]) in-family and -0.00220 ([-0.01270, 0.00854]) on
permutation. Neither control supports a clear advantage. Shuffling is a cross-example sham, not
an isolated-example control. The long scores show no convincing extrapolation above chance.

Promising **proposals**, not observed mechanisms, are: (1) train on shorter compositions first and
increase length only after a held-out short-length accuracy threshold, to test whether the students
can learn the state transition before long-horizon composition; (2) compare explicit intermediate
state supervision and a separate terminal-only control at matched update and measured compute
budgets, to test whether credit assignment is the bottleneck; and (3) test gated historical-prefix
memory against both shuffled and history-disabled controls, with matched extra attention work, to
test whether useful historical state can be used without reset-induced interference. First verify
that students reliably exceed chance and that a meaningful selection ceiling exists; then freeze
new roots and policy comparisons before inspecting them. These hypotheses are not established by
the current near-chance results.

## SFT, checks and reproduction

Replay produced 288 chat SFT rows: six hindsight diagnostic-choice labels for each of 48 TRAIN
roots. A separate audit checked disjoint TRAIN/DEV root IDs, the six expected observation histories
per TRAIN root, chat fields and system text, and every chosen label against that TRAIN root's
diagnostic receipts. The export SHA-256 is
`885dc390407d1ab9a021d4242221da0d73d7e179f5b803a6024711b9cbd6ef68`; the export remains outside
Git. The sanitized audit counts are in `docs/dg_meta02_3050_sft_audit.json`. These are hindsight
labels, not independent verification. No listed local driver endpoint or
identified compatible DataGoblin checkpoint and resource-capped inference wrapper was available,
so no actual driver evaluation or adapter comparison was performed. With near-chance students and
insufficient headroom, adapter training was not warranted. Promotion remains disabled.

The registered `dg_meta02_smoke` GDK research-loop move completed all 42 CPU fits under a 2 GiB
RAM cap and closed as `explored`; five focused tests passed after the changes, and `ruff check .`
passed locally. The pinned commit's Linux GitHub CI passed its repository pytest step and failed
Ruff; its GDK workflow passed. On this Windows host, full pytest collection encountered the
Unix-only `fcntl` import. A retry excluding that module, with a workspace temporary directory and
loopback access, had 835 passes, 40 skips and four failures: a Windows file-lock cleanup error, a
hosted-teacher usage division by zero, a corpus hash/custody error-message mismatch, and a Unix-only
`resource` import. Do not equate the earlier Linux CI with a pass on this changed commit.

For reproduction, start from pinned commit `cde6135d19951104842f0d72dc70c57f449eb0df` plus the
cooling-pause and aggregation changes in this branch. Follow `docs/dg_meta_02.md` for preflight,
the approved exclusive GPU lease, 55% PyTorch allocator, independent monitoring and an external
eight-hour watchdog. Use a fresh private output directory and run inside the lease and a 4 GiB
process-tree RAM cap:

```text
python -m datagoblin.training_gym.meta_neural --device cuda --out PRIVATE_RUN_DIR \
  --roots 16 --steps 256 --width 64 --loops 4 --batch 32 --eval-size 256 \
  --step-sleep 0.05 --seconds 25200
python scripts/dg_meta02_aggregate.py PRIVATE_RUN_DIR --out AGGREGATE.json
python scripts/dg_meta02_audit_sft.py PRIVATE_RUN_DIR --out SFT_AUDIT.json
python scripts/dg_meta02_audit_policy.py PRIVATE_RUN_DIR --out POLICY_AUDIT.json
```

Set `DG_META_GPU_APPROVED=1` only **inside an actually admitted operator-approved lease**. The
flag itself grants no lease or whole-device cap. Set `PYTHONPATH=src` as appropriate. The operator
watchdog must enforce the outer deadline and stop only its own job on resource or monitoring
failure; retain the private receipts and do not commit them, the export, weights or hidden seeds.
