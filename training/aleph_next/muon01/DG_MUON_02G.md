# DG-MUON-02G — equal-budget tuned schedule comparison on reserved orbits

## Decision

Training superiority gate FAILED. Keep the incumbent optimizer; stop
additional schedule-only CPU training sweeps on this workload. Default
FP16 remains a numerical-fidelity candidate, with device qualification
(DG-MUON-02D) outstanding. No checkpoint migration or accelerator
allocation took place.

## Provenance

Parent 640009bc2b4b1700f2e123337a2caa3792e09eb2 (DG-MUON-02F).
Local Git blob hashes checked before execution:
learnability_probe.py c5c77f8d55f8ddb9fb6f558a5c15753c43ccb459,
shared_core_probe.py 32185baeb25cafcbc7c4e967fa0ad67676045bb8,
schedule_probe.py fb7fc1853da52a2400474adc5b48d26b8586cf20,
precision_probe.py 056c57d07b6a19a53741734d6be6a780ec8fb88b.
New tested blobs:
orbit_comparison_probe.py 070b844f7bad8a58797b97615fb77220e41c5259,
test_orbit_comparison_probe.py 7aef84dd8eb8d772089f94e84d394dbfd3abe17a.
The comparison source was committed during development execution,
before selection and reserved-panel evaluation. No independent external
preregistration. CPU Torch 2.10.0+cpu, one thread per worker, deterministic
algorithms enabled; at most three workers in parallel with a 300-second
timeout per worker. All 60 fits completed with empty stderr. Aggregate
development receipt SHA256 (local raw JSONL, includes timing):
05f153e2187d271e178c93676f9f96fcbc161704c4f2a51c6e60e12056cbf12d.
Receipt made read-only before confirmation. No generated runs in Git.

## Design and reproduction

Use lag2_shift from DG-MUON-02F, the same orbit-closed split, 768
training roots, 128 development roots and 128 previously unevaluated
reserved roots. New public initialization seeds: three development
and six confirmation. Identical data order per seed across arms.
128 steps per fit, eight sequences per step, 12 input tokens and 11
scored labels per sequence. Only the hidden Muon direction multiplier
varies; base LR, AdamW, decay, clipping and momentum held fixed.
One update per physical hidden matrix. Tune both arms on the same
seven-point grid, select minimum mean 128-step development loss,
then freeze. The RMS control uses the incumbent's selected multiplier
and rescales the default direction to the incumbent's RMS on the
same current Nesterov vector (asserted to rtol 2e-6/atol 1e-10 at
every nonzero update). Trajectories still diverge. It isolates a
direction intervention conditional on the current input; it is not
a guarantee of identical aggregate update RMS across trajectories.
The primary gate requires interior optima, >=5% relative final loss
improvement, >=5/6 paired wins, and positive mean gain in the RMS
control. Target loss 0.2, observed first crossing at the fixed
evaluation checkpoints; nonhits restricted at 128 steps. All fits
continue to 128, so observed first-hit counts do not control training.
No hidden production roots or real model data are used.

From repository root, with an existing external RECEIPT_DIR:

    for s in 3407 3511 3613; do
      timeout --signal=TERM --kill-after=5s 300s python training/aleph_next/muon01/orbit_comparison_probe.py --phase dev --seed "$s" > "$RECEIPT_DIR/dev_$s.jsonl"
    done
    cat "$RECEIPT_DIR"/dev_3407.jsonl "$RECEIPT_DIR"/dev_3511.jsonl "$RECEIPT_DIR"/dev_3613.jsonl > "$RECEIPT_DIR/dev_all.jsonl"
    python training/aleph_next/muon01/orbit_comparison_probe.py --phase select --dev-rows "$RECEIPT_DIR/dev_all.jsonl"
    chmod a-w "$RECEIPT_DIR/dev_all.jsonl"
    for s in 3701 3803 3907 4001 4111 4201; do
      timeout --signal=TERM --kill-after=5s 300s python training/aleph_next/muon01/orbit_comparison_probe.py --phase confirm --seed "$s" --dev-rows "$RECEIPT_DIR/dev_all.jsonl" > "$RECEIPT_DIR/conf_$s.jsonl"
    done
    cat "$RECEIPT_DIR"/conf_[0-9]*.jsonl > "$RECEIPT_DIR/conf_all.jsonl"
    python training/aleph_next/muon01/orbit_comparison_probe.py --phase summarize --dev-rows "$RECEIPT_DIR/dev_all.jsonl" --confirm-rows "$RECEIPT_DIR/conf_all.jsonl"

Use a fresh external directory, keep receipts outside Git. Complete
development inventory required before confirmation, and complete
confirmation inventory required for summary.

## Results

42 development fits, 18 confirmation fits; 7,680 optimizer steps,
737,280 input positions, 675,840 scored training labels. Sum of
per-fit timed sections 165.70 s development, 79.09 s confirmation
(not elapsed parallel wall time; excludes initial evaluation).

Mean development loss:

| Multiplier | Incumbent | Default FP16 |
| ---: | ---: | ---: |
| 2 | .453255 | .458983 |
| 4 | .121810 | .125566 |
| 6 | .089965 | .069197 |
| 8 | .074085 | .073456 |
| 12 | .097919 | .084899 |
| 16 | .079862 | .093460 |
| 24 | .119453 | .135675 |

Freeze incumbent 8x, default 6x, both interior. Confirmation:

| Arm | Loss | Accuracy | Mean labels to target | Hits | Update RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Incumbent 8x | .072670575 | .993253 | 8682.667 | 6/6 | .004335389 |
| Default FP16 6x | .074810586 | .994673 | 8448 | 6/6 | .003585956 |
| RMS-matched default 8x | .078773966 | .992898 | 8682.667 | 6/6 | .004338603 |

Per-seed final loss and first observed target step:

| Seed | Native loss | Default loss | Matched loss | Native step | Default step | Matched step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3701 | .06796443 | .06209997 | .08697096 | 96 | 96 | 96 |
| 3803 | .07491618 | .09310229 | .09101260 | 96 | 80 | 96 |
| 3907 | .07039354 | .06909076 | .08080935 | 96 | 96 | 96 |
| 4001 | .07387326 | .06562743 | .06797043 | 96 | 96 | 96 |
| 4111 | .09213201 | .09718620 | .08174651 | 112 | 112 | 112 |
| 4201 | .05674402 | .06175687 | .06413394 | 96 | 96 | 96 |

Tuned default: mean paired native-minus-default loss -0.002140011,
relative gain -2.9448%, 3/6 wins, one-sided exact paired sign-flip
p=0.671875. RMS-matched: -0.006103391, -8.3987%, 2/6 wins,
p=0.890625. Aggregate RMS differs only ~0.074% between native and
matched. Default reaches the observed loss target with 2.7% fewer
labels, driven entirely by one seed crossing one checkpoint earlier;
this is a secondary coarse-grid measure, not evidence of wall-clock
speedup. Final accuracy is near ceiling. Neither comparison passes
the predeclared gate; no claim of optimizer superiority or equivalence.
The sign-flip statistics assume exchangeability and generalize at most
over these initialization seeds under the fixed task/orbit partition.
Numerical fidelity results from prior experiments remain separate.

## Next action

Retain incumbent for Aleph. Run DG-MUON-02D on the actual 5080 only if
its independent device/resource gates are satisfied, to establish the
cost of improved numerical fidelity. A future convergence claim should
use a more representative learnable workload, a new task/partition and
sufficient independent seeds rather than tuning on this consumed
reserved panel. No further sweep of the current reserved panel.

## Verification and limitations

24 isolated pytest tests pass (21 previous + 3 new); Python compilation
passes. Local dependency and new source blob hashes verified. Direct
Git checkout blocked by DNS (Could not resolve host: github.com), so
full repository pytest remains UNRUN. Ruff executable absent.
No second complete training replay, exact upstream compiled-path
parity, CUDA/TPU timing or production checkpoint convergence test.
This is an Aleph-inspired toy, one task and one orbit partition,
six confirmation fit seeds. Hosted CI must be checked at final head.
