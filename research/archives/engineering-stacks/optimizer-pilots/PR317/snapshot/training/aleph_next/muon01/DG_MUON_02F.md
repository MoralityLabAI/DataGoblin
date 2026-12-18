# DG-MUON-02F: incumbent learnability with whole-orbit holdout

## Decision

Lag-two modular shift qualifies as a learnable synthetic workload at 128
and 256 updates, with an interior optimum in the frozen multiplier grid.
Affine sum fails the accuracy gate at every horizon; retain it as a
diagnostic task rather than a primary optimizer comparison. No challenger
fits, accelerator allocation, production checkpoint access or production
optimizer change in this stage. The next comparison should use the
qualified workload, independent fresh fit seeds, equal tuning budgets,
frozen settings and the reserved orbit panel. Ceiling accuracy favors
loss or time-to-target as the primary metric.

## Provenance and reproduction

Parent: 0ef18bd4111b021f534b9d9cd822909c82683204 (DG-MUON-02E).
Tested source blobs:
- learnability_probe.py c5c77f8d55f8ddb9fb6f558a5c15753c43ccb459
- test_learnability_probe.py 3975d3597ecbac90290944a739e323e743e78944
- shared_core_probe.py 32185baeb25cafcbc7c4e967fa0ad67676045bb8
- schedule_probe.py fb7fc1853da52a2400474adc5b48d26b8586cf20
- precision_probe.py 056c57d07b6a19a53741734d6be6a780ec8fb88b

From repository root, using an external receipt directory:
    for t in lag2_shift affine_sum; do
      for s in 2801 2903; do
        timeout --signal=TERM --kill-after=5s 300s python training/aleph_next/muon01/learnability_probe.py --task "$t" --seed "$s" > "$RECEIPT_DIR/${t}_${s}.jsonl"
      done
    done

The four workers may run in parallel with adequate CPU/RAM limits. The
observed run used four one-thread workers, CPU Torch 2.10.0+cpu,
deterministic algorithms, and a 300-second timeout per worker. Maximum
reported worker elapsed time (after setup) was 41.44 s. All 28 fits
completed, no stderr. To aggregate the external JSONL receipts:

    PYTHONPATH=training/aleph_next/muon01 python -c 'import glob,json,os,learnability_probe as p; print(json.dumps(p.summarize([json.loads(l) for f in glob.glob(os.environ["RECEIPT_DIR"]+"/*.jsonl") for l in open(f)]),indent=2))'

Keep the directory restricted to this experiment's four JSONL files.
Run the full repository pytest and Ruff before merge. Do not commit
generated runs, protected data, credentials, or model weights.

## Design

Reuse the Aleph-inspired 47,712-parameter toy with tied embedding and
a physically shared recurrent block. Two fresh second-order recurrences
on 32 tokens: lag2_shift(a,b)=(a+3) mod 32, affine_sum(a,b)=(a+b+7)
mod 32. The full pair-state map (a,b)->(b,c) is a permutation. Decompose
all 1024 states into complete cycles and assign complete cycles to
training, development and reserved subsets. Each panel is closed
under transitions, and panels are pairwise disjoint, preventing
cross-split pair overlap even at different time positions. This is
stronger than the fixed-position root separation in DG-MUON-02E.
Single-token overlap remains possible and intended. The public
synthetic split seeds are reproducibility fixtures, not private
evaluation roots. No reserved-panel model evaluation was performed.

| Task | Training roots | Dev roots | Reserved roots |
| --- | ---: | ---: | ---: |
| lag2_shift | 768 | 128 | 128 |
| affine_sum | 736 | 144 | 144 |

Use two fresh initialization seeds, matched data order across grid
points, a deterministic stream of reshuffled training epochs, batch
8, length 12 inputs, 11 scored labels per sequence. Seven hidden
Muon direction multipliers (1,2,4,8,12,16,24) at base LR 0.003.
AdamW LR, weight decay, clipping and momentum remain fixed; the
multiplier affects only the Muon direction coefficient. Use one
256-update trajectory per configuration, evaluating the same
development panel at updates 0, 40, 128 and 256. Thus horizons are
prefix-matched rather than separately initialized. Development
metrics are token-weighted loss and top-1 accuracy. 28 trajectories,
7168 updates, 688128 input positions, 630784 scored training labels;
84 post-update evaluation points and 28 initial evaluations.

Choose the minimum mean development loss separately by task and
horizon, ties favor smaller multiplier. Gate requires selected
multiplier strictly interior to grid, and both seeds must attain
loss <=0.8*log(32) and accuracy >=0.20. This is an engineering
learnability gate, not statistical evidence of optimizer superiority.
Thresholds, grid and selection were fixed in code before launching
workers. Source committed during execution before the full inventory
was available. No independent external preregistration.

## Results

Mean development cross-entropy (nats), two seeds:

| Task | Multiplier | 40 updates | 128 updates | 256 updates |
| --- | ---: | ---: | ---: | ---: |
| lag2_shift | 1 | 2.798947 | 0.883111 | 0.140882 |
| lag2_shift | 2 | 2.653314 | 0.427630 | 0.086661 |
| lag2_shift | 4 | 2.386996 | 0.107621 | 0.021529 |
| lag2_shift | 8 | 1.913792 | 0.081519 | 0.046270 |
| lag2_shift | 12 | 1.504625 | 0.093819 | 0.028460 |
| lag2_shift | 16 | 1.234381 | 0.126569 | 0.100887 |
| lag2_shift | 24 | 0.985276 | 0.128744 | 0.068614 |
| affine_sum | 1 | 3.487733 | 3.028161 | 2.298134 |
| affine_sum | 2 | 3.452702 | 2.806793 | 2.077227 |
| affine_sum | 4 | 3.438169 | 2.552713 | 1.825745 |
| affine_sum | 8 | 3.414927 | 2.709644 | 2.185944 |
| affine_sum | 12 | 3.411360 | 2.501820 | 2.326094 |
| affine_sum | 16 | 3.374067 | 2.409314 | 1.944654 |
| affine_sum | 24 | 3.382862 | 2.543664 | 2.031781 |

| Task | Updates | Selected multiplier | Mean accuracy | Gate |
| --- | ---: | ---: | ---: | --- |
| lag2_shift | 40 | 24 | 0.936080 | FAIL (upper boundary) |
| lag2_shift | 128 | 8 | 0.991477 | PASS |
| lag2_shift | 256 | 4 | 0.997159 | PASS |
| affine_sum | 40 | 16 | 0.037879 | FAIL (loss and accuracy) |
| affine_sum | 128 | 16 | 0.159091 | FAIL (accuracy) |
| affine_sum | 256 | 4 | 0.180240 | FAIL (accuracy) |

At lag-two 128 updates/8x, the individual seed losses were
0.07389484 and 0.08914263, accuracies 0.992898 and 0.990057.
At 256 updates/4x, losses were 0.00888281 and 0.03417567,
accuracies 0.998580 and 0.995739. Affine at 256/4x reached
losses 1.82709075 and 1.82439977 with accuracies 0.178030
and 0.182449. The latter clears the loss threshold but not
the accuracy threshold. All reported fits finite.

The multiplier minimizing loss varies with horizon. A 40-update
comparison at fixed LR is not enough to identify an optimizer
advantage; high LR can speed early learning but harm later loss.
The lag-two task has a simple solution that can be learned by
attending to the token two positions earlier and shifting it.
It is a useful controlled learnability benchmark, not evidence
of broad compositional reasoning. Two development seeds and
one orbit partition per task constrain generalization; results
are selected on the dev panel, not independent confirmation.

## Next experiment

DG-MUON-02G: compare incumbent and default FP16 at a fixed 128-update
horizon with equal development tuning budgets, fresh initialization
seeds, and an interior optimum for each arm. Include a matched RMS
diagnostic and intermediate loss/time-to-target checkpoints; use the
reserved orbit panel only after selection is frozen. Avoid further
sweeps on the reserved panel. If a ceiling in accuracy masks meaningful
differences, evaluate cross-entropy and processed labels to a
prespecified loss threshold. Separately qualify affine with a larger
capacity or longer horizon before using it for optimizer superiority.
DG-MUON-02D device qualification remains independent and outstanding.

## Verification limitations

Standalone orbit audit, Python compilation and all 21 isolated pytest
tests (14 prior + 7 new) PASS. The full repository checkout remains
unavailable because direct Git cannot resolve github.com. Full-repo
pytest UNRUN; Ruff executable unavailable. One complete fit sweep,
no independent full replay. Exact remote source hashes and hosted CI
status checked in the handoff. No real GPU/TPU timing or upstream
compiled-path parity. No generated run receipts committed.
