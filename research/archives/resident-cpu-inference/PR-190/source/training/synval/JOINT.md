# SYNVAL-04: joint-corpus trace allocation

Public CPU development study, 29 November 2026. PyTorch 2.10.0+cpu. Two shared causal prefix-state models, three paired initialization seeds each, plus a fourfold-budget GRU extension on the same seeds. Nine pilot checkpoints, 54 continuation trials; separate 12-row smoke tests. All completed. This is symbolic masked state prediction, not standard autoregressive language-model generation or Baby Goblin training.

## Design

All 16 SYNVAL-03 task specifications share one model within each trial. Reuse the same four transition maps on seven states per family, including conjugate pairs. Encode each example using a 27-symbol vocabulary: family ID (16 symbols), start state (7), and operation tokens (4). Training input is the family ID, start state and four operations: six symbols. Each operation position has a seven-class state-prediction target after that operation. No ground-truth state is fed back into the input, so intermediate supervision does not create teacher-forcing leakage into the final state. This is a causal prefix readout with a masked classification objective; it is not a next-token LM objective.

Two architectures:
- GRU: 48-dimensional token embedding, 64-dimensional shared recurrent state, seven-class head; 23,639 trainable parameters.
- Causal convolution: 48-dimensional embedding and four residual dilated kernel-3 causal convolutions (dilations 1/2/4/8), ReLU, seven-class head; 29,479 trainable parameters. Its receptive field covers all measured positions, but compute and parameter count differ from the GRU. Compare policies within each architecture, not architecture efficiency.

For every family, the public length-four skeletons are partitioned by a shared hash order into 192 train / 32 screen / 32 final-evaluation roots. All seven start states per root. Length-eight screen and test each concatenate the corresponding 32 roots with the first eight roots of that same partition (256 compositions, 1,792 examples per family). The screen and test use disjoint constituent skeleton sets; equivalent composed functions can still occur across splits. Direct transition iteration and separately implemented table composition must agree at each prefix; both use the same rule definitions. These are public, related procedural tasks, not a private benchmark.

Each training batch contains eight examples sampled with replacement per family (128 examples). AdamW lr .003, deterministic CPU. Every branch starts from the same endpoint-trained pilot weights, with fresh optimizer and matched input sample streams. Separate RNG for mask selection. No pilot selection uses final evaluation accuracy.

Policies:
- endpoint: all endpoints, no intermediate labels.
- full: all four verified states.
- uniform: four of eight examples per family per batch receive all three intermediate labels.
- gap: choose eight families with largest screen L4−L8 endpoint-accuracy gap; dense prefix supervision for every example in these families.
- low_l8: choose eight families with lowest screen L8 accuracy.
- random: sample eight families uniformly once per seed, then dense prefix supervision for those families. Unlike SYNVAL-03 this is one realized random routing policy per seed, not an expectation over all allocations.

Each routed or uniform arm receives exactly 2.5 labels per example, with the same inputs and optimizer step count. Family selection is frozen for each continuation. Pilot is common across arms but is an additional real cost. Equal state-label budgets are not equal overall training FLOPs or text-token budgets.

| Budget | Pilot batches | Continuation batches | Pilot symbols / labels | Continuation symbols | Endpoint / mixed / full labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 480 | 320 | 368640 / 61440 | 245760 | 40960 / 102400 / 163840 |
| 4x GRU | 1920 | 1280 | 1474560 / 245760 | 983040 | 163840 / 409600 / 655360 |

The extended budget was chosen after inspecting the first experiment's low absolute accuracies. It is an exploratory sensitivity test, not independent confirmation. No change to policy definitions or evaluation sets. Both budget phases differ from SYNVAL-03's independent smaller models and batch exposure per family, so absolute accuracy is not a controlled estimate of the penalty of parameter sharing.

## Aggregate results

Percent correct final state, macro-averaged over 16 families and three paired seeds. Each cell is L4 / L8.

| Policy | GRU standard | Convolution standard | GRU 4x |
| --- | --- | --- | --- |
| Pilot | 32.87 / 26.87 | 29.41 / 17.01 | 45.91 / 33.06 |
| Endpoint | 36.38 / 29.70 | 31.57 / 17.73 | 52.66 / 32.94 |
| Uniform | 39.30 / 31.43 | 30.87 / 16.39 | 54.15 / 37.97 |
| Gap | 40.57 / 32.05 | 31.85 / 17.32 | 54.27 / 37.50 |
| Low L8 | 37.04 / 28.12 | 30.58 / 17.00 | 50.37 / 32.93 |
| Random | 39.96 / 29.83 | 30.89 / 16.56 | 54.59 / 34.95 |
| Full | 41.29 / 30.92 | 31.01 / 16.59 | 54.58 / 36.81 |

L8 per seed (%):

| Regime | Policy | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | ---: | ---: | ---: |
| GRU standard | endpoint | 28.882 | 29.272 | 30.954 |
| | uniform | 30.682 | 30.455 | 33.140 |
| | gap | 31.749 | 30.751 | 33.653 |
| | low_l8 | 27.389 | 27.148 | 29.824 |
| | random | 27.560 | 29.565 | 32.363 |
| | full | 30.099 | 30.008 | 32.642 |
| Conv standard | endpoint | 17.362 | 17.351 | 18.488 |
| | uniform | 16.720 | 15.531 | 16.919 |
| | gap | 17.058 | 16.720 | 18.185 |
| | low_l8 | 17.254 | 16.260 | 17.487 |
| | random | 16.427 | 16.305 | 16.961 |
| | full | 16.786 | 16.326 | 16.657 |
| GRU 4x | endpoint | 32.464 | 33.398 | 32.966 |
| | uniform | 37.266 | 36.865 | 39.778 |
| | gap | 37.050 | 37.329 | 38.135 |
| | low_l8 | 32.485 | 31.445 | 34.846 |
| | random | 33.611 | 35.041 | 36.189 |
| | full | 36.604 | 35.934 | 37.887 |

Gap minus uniform L8 paired differences in pp:
- Standard GRU: +1.0672, +0.2965, +0.5127; mean +0.6255.
- Standard conv: +0.3383, +1.1893, +1.2660; mean +0.9312.
- Extended GRU: −0.2162, +0.4639, −1.6427; mean −0.4650.

The gap rule beats uniform mixing in all six standard architecture/seed pairs, but not at 4x GRU budget. These pairs reuse the same public task suite and are not six independent task-family replications. The conv endpoint arm has best L8 and uses fewer labels. No significance claims.

## Per-family L8 diagnostic

Mean percentages, each cell endpoint / uniform / gap / full.

| Family | GRU standard | Conv standard | GRU 4x |
| --- | --- | --- | --- |
| additive | 14.08 / 14.34 / 14.08 / 13.73 | 14.27 / 13.75 / 14.12 / 14.14 | 10.01 / 13.41 / 15.57 / 14.79 |
| affine_original | 14.32 / 14.16 / 13.91 / 14.49 | 14.01 / 14.51 / 14.42 / 14.10 | 14.79 / 14.53 / 14.79 / 14.97 |
| multiplicative | 27.66 / 28.07 / 26.32 / 24.57 | 14.55 / 14.10 / 13.08 / 12.80 | 21.74 / 29.11 / 29.89 / 30.78 |
| affine_mixed | 17.56 / 19.40 / 20.03 / 20.87 | 14.06 / 14.88 / 14.03 / 14.71 | 20.76 / 23.68 / 27.19 / 22.92 |
| swap_cycle | 13.80 / 13.39 / 14.71 / 15.10 | 14.04 / 14.84 / 14.36 / 14.43 | 22.81 / 30.02 / 33.58 / 26.34 |
| random_perm_a | 14.73 / 14.30 / 14.19 / 14.56 | 14.16 / 14.21 / 13.88 / 14.06 | 13.97 / 14.29 / 14.73 / 14.49 |
| dihedral | 14.34 / 15.12 / 14.68 / 14.86 | 14.45 / 14.88 / 14.12 / 14.27 | 15.92 / 14.51 / 15.20 / 15.22 |
| random_perm_b | 14.55 / 14.42 / 14.01 / 14.43 | 14.34 / 14.45 / 14.19 / 14.23 | 13.67 / 13.84 / 14.53 / 15.01 |
| clamp | 59.21 / 65.72 / 72.69 / 61.37 | 21.52 / 23.90 / 26.60 / 22.27 | 60.64 / 75.17 / 68.08 / 71.76 |
| reset_mix | 82.63 / 87.76 / 89.55 / 85.90 | 40.59 / 27.88 / 39.06 / 34.11 | 82.57 / 91.05 / 86.89 / 90.72 |
| fold | 26.34 / 27.92 / 27.16 / 31.34 | 12.13 / 13.73 / 12.80 / 12.93 | 37.89 / 50.47 / 55.38 / 48.23 |
| random_maps | 45.74 / 48.20 / 44.31 / 46.71 | 25.74 / 19.12 / 20.26 / 18.84 | 60.73 / 73.62 / 67.11 / 68.21 |
| conjugate_affine | 14.62 / 14.32 / 14.51 / 13.82 | 13.99 / 14.04 / 14.71 / 14.43 | 14.42 / 14.43 / 14.64 / 14.45 |
| conditional | 44.16 / 47.94 / 51.90 / 46.78 | 19.64 / 18.36 / 18.02 / 16.76 | 61.61 / 66.35 / 61.31 / 59.90 |
| conjugate_add | 14.29 / 14.42 / 13.88 / 14.66 | 14.30 / 14.34 / 14.62 / 14.34 | 9.00 / 13.91 / 12.26 / 14.49 |
| mixed_maps | 57.22 / 63.34 / 66.89 / 61.46 | 21.95 / 15.23 / 18.88 / 19.01 | 66.56 / 69.12 / 68.94 / 66.65 |

In standard GRU trials, gap routing chooses clamp, reset_mix, conditional, mixed_maps and affine_mixed in all three seeds. Low-L8 selects poorly learned permutation and affine families near chance. Gap routing thus tends to allocate to families exhibiting some existing short-sequence competence, although the rule remains a proxy and does not establish a causal transfer mechanism. In the 4x regime many families remain near chance, indicating limited shared-model competence or training exposure at these settings. Lossy maps can also achieve above-chance accuracy without learning all transitions; macro-averaged accuracy is an imperfect measure of general computation.

## Ranking implications

1. Keep uniform mixed supervision as a strong baseline. Joint training shrinks the independent-family routing advantage and reverses it at the larger budget.
2. Do not adopt lowest-accuracy routing by default. It underperforms uniform at both GRU budgets and fails to beat endpoint continuation in the larger GRU and conv regimes.
3. Full trace exposure is not automatically preferable: in both GRU budgets uniform and gap use 37.5% fewer continuation labels than full and outperform it in mean L8 accuracy. Conv favors endpoint only. All models share the same context per continuation; this is not an end-to-end token/compute-efficiency claim.
4. A joint model's trace benefit depends on interference and transfer among task families. Need direct perturbation estimates (one-family extra-label batches, measured effects on all families), an equal-budget adaptive soft allocator with a uniform floor, and unseen procedural groups. Include an endpoint-only no-pilot curriculum and total training/generation costs.
5. Next: an actual causal next-token symbolic LM with trace text and endpoint-only serialization, held-out composition, common inference protocol and measured generation costs. Keep teacher-forced trace conditioning separate from free-running rollout accuracy. The present prefix readout avoids trace feedback but does not measure that LM task.

## Verification and reproduction

Run from repository root:

```sh
for kind in gru conv; do
  for seed in 0 1 2; do
    python training/synval/joint.py --kind "$kind" --seed "$seed" > "/tmp/joint-$kind-$seed.json"
  done
done
python training/synval/audit_joint.py /tmp/joint-gru-{0,1,2}.json /tmp/joint-conv-{0,1,2}.json
for seed in 0 1 2; do
  python training/synval/joint.py --seed "$seed" --warmup 1920 --repair 1280 > "/tmp/joint-long-$seed.json"
done
python training/synval/audit_joint.py /tmp/joint-long-{0,1,2}.json --warmup 1920 --repair 1280
```

Local source hash joint.py: 5ffad0441f2bfff1e1ff7f16b3febe4397bb58d7. Audit source: 19fa26e0fdaf3d1f2a39098de839e2607de868bf. Both match staged Git objects. Standard runs elapsed seconds GRU 11.09/10.77/10.96 and conv 16.89/16.81/16.77; 4x GRU 36.31/36.59/36.87. Each process uses one CPU thread; three concurrent workers. These are per-process elapsed times, not total CPU time. 36 standard +18 extension =54/54 audited rows; 12/12 smoke rows; py_compile passed. Audit checks policy coverage, exact quotas, pilot accounting, screen-based selection and metric ranges. No locally installed Ruff; hosted tests/lint pending. Prior general CI passed; prior dedicated smoke failed because NumPy was absent in the smoke environment. This commit installs NumPy there and adds both joint-model smoke tests. No generated raw outputs or weights committed.

Limitations: only three seeds, same public task families in all branches, second architecture not parameter/FLOP matched, no held-out family transfer, no independent replication, modest absolute accuracy, no per-family causal transfer estimate, no actual language generation. The larger-budget sensitivity was selected after observing standard results. No production training settings changed.
