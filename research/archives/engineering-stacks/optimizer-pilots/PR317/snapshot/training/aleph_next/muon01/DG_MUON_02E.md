# DG-MUON-02E — equal-budget learning-rate calibration

## Decision

The training superiority gate fails: both schedules select the upper
boundary (4x), and the frozen confirmation loss advantage is only 0.169%.
The near-matched RMS control favors the incumbent. Keep the incumbent
production optimizer; the default FP16 schedule remains a numerical-fidelity
candidate under the separately gated DG-MUON-02D device experiment.
No accelerator allocation, checkpoint access or production mutation.

## Provenance and reproducibility

Parent: fa3495919c4a538154b80434eec827825460535e (DG-MUON-02D).
Tested blobs:
- lr_calibration_probe.py 75588d98a0e0d8165b1b458137cc33efbc288313
- test_lr_calibration_probe.py ab577b19e57aa0f4ac5f48dee2f442cad0caf7e0
- shared_core_probe.py 32185baeb25cafcbc7c4e967fa0ad67676045bb8
- schedule_probe.py fb7fc1853da52a2400474adc5b48d26b8586cf20
- precision_probe.py 056c57d07b6a19a53741734d6be6a780ec8fb88b

From root:
    python training/aleph_next/muon01/lr_calibration_probe.py
    python -m pytest -q training/aleph_next/muon01/test_lr_calibration_probe.py
    python -m pytest
    ruff check .

Keep generated receipts outside Git per AGENTS.md. CPU Torch 2.10.0+cpu,
one thread, deterministic algorithms enabled. One complete run, 104.76 s
inside the experiment. 300 s external timeout. All 116 fits completed.

## Design

Reuse the 47,712-parameter Aleph-inspired shared-core toy. Two fresh
second-order recurrences on 5-bit tokens: affine (a+3b+5 mod 32), XOR
rotate (a XOR rotl5(b,1) XOR 21). Both are invertible on consecutive
pairs at a fixed sequence position, audited on all 1024 roots at all
12 pair positions. Four disjoint root subsets per task:
development training 320, development validation 128, confirmation
training 320, confirmation evaluation 128; unused roots retained.
The split is fixed across initialization seeds, and train order varies
by seed. Cross-task token roots need not differ, and the same initial
seed appears in both tasks. Root disjointness at fixed position does
not establish independence of all windows across different positions.

40 steps per fit, batch 8, sequence input length 12, 11 scored labels
per sequence: 3840 input positions and 3520 scored labels per fit.
One update per physical hidden matrix. AdamW LR 0.003, decoupled decay,
momentum, clipping, starting weights and training data are held fixed
across arms. Only the Muon direction coefficient changes (not AdamW
or decay). Independent equal seven-point tuning grids
0.8,1.0,1.1,1.4,2.0,2.8,4.0. Four dev task/seed panels, 56 fits.
Choose one multiplier per arm by mean dev loss, ties favor smaller
multiplier. Freeze before confirmation. Six fresh initialization seeds,
two tasks, 12 paired panels; 60 fits including fixed controls. All
synthetic seeds are public reproducibility fixtures, not hidden
production evaluation roots. No independent third-party preregistration;
the selection, comparison and gate were fixed in executable code before
the run and the source committed before development selection completed.

Advancement requires interior optima, >=1% relative improvement,
>=9/12 paired wins, and positive mean gain on both tasks. The
sign-flip statistic is secondary and descriptive; task panels share
initialization seeds, and six seeds are the natural clusters.

## Development results

Mean validation cross-entropy (nats):

| Multiplier | Native | Default FP16 |
| ---: | ---: | ---: |
| 0.8 | 3.383993 | 3.379246 |
| 1.0 | 3.372923 | 3.368263 |
| 1.1 | 3.368823 | 3.364262 |
| 1.4 | 3.360185 | 3.356085 |
| 2.0 | 3.350758 | 3.347129 |
| 2.8 | 3.342487 | 3.339124 |
| 4.0 | 3.326445 | 3.317235 |

Both select 4.0, an unresolved upper-bound optimum. No grid expansion
after confirmation begins.

## Confirmation results

| Arm | Multiplier | Mean loss | Mean direction update RMS |
| --- | ---: | ---: | ---: |
| Native | 1.0 | 3.432851269 | 0.000538649 |
| Default FP16 | 1.0 | 3.430232391 | 0.000591994 |
| Native | 1.1 | 3.429475433 | 0.000592467 |
| Native | 4.0 | 3.378718853 | 0.002156307 |
| Default FP16 | 4.0 | 3.372997375 | 0.002368790 |

At the frozen settings mean native minus default loss = 0.005721478
nats (0.1693387% of native), 11/12 wins. Affine mean gain 0.004138092
(5/6 wins), XOR-rotate 0.007304865 (6/6). Both selected multipliers at
boundary, gain below 1%; gate FALSE. All six seed-cluster mean gains
positive. Naive task-panel sign flip p=2/4096; averaging differences
within each seed and enumerating all 64 sign assignments gives a
one-sided descriptive p=1/64. These require sign-exchangeability and
do not establish generalization over new task families. The default
still has about 9.85% higher update RMS at 4x. No causal superiority
claim from this comparison.

At 1.1x native vs 1.0x default, mean native minus default loss =
-0.000756958; default wins 3/12. Mean update RMS differs by about
0.08% of native. Seed-cluster sign flip in default-favorable direction
is 63/64. This is aggregate near-RMS matching, not exact per-gradient
matching. The same-base multiplier comparison favors default 11/12
but by only 0.002618878 nats. Uniform 32-class cross-entropy is
log(32)=3.465736; these short runs show limited task learning.
The numerical-fidelity claim from DG-MUON-02B/C remains distinct.
The previous task-specific exploratory RMS crossover does not
generalize into a demonstrated learning advantage here.

## Next action

Continue device qualification only if its independent resource and
numerical gates are met. For a training-efficiency claim, first
select a workload with substantial held-out learning at the
planned horizon; test whether a longer horizon/appropriate LR
improves the incumbent. Extend the LR grid on a fresh development
panel, use stable finite runs and freeze an interior optimum, then
confirm on new roots and initialization seeds. Add an exact
same-gradient RMS control as a secondary diagnostic, and benchmark
native and default at tuned rates with matched updates and data.
Do not reuse the current confirmation panel for selecting
hyperparameters. No production checkpoint migration authorized.

## Verification

Standalone self-test passed: split disjointness, exhaustive pair
reversibility, development selection, incomplete inventory rejection.
All 14 isolated pytest tests passed twice (8 previous + 6 new);
Python compilation passed. Exact remote source pins checked at
handoff. Full repository checkout blocked by GitHub DNS resolution;
full pytest UNRUN; Ruff module absent. No actual CUDA/TPU execution,
no exact upstream compiled-path parity, no second complete fit replay.
Hosted CI status must be checked at final head. No generated runs,
weights, protected data or credentials committed.
