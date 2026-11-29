# SYNVAL-10: competence-gated autoregressive token valuation

Public CPU development experiment, 29 November 2026. PyTorch 2.10.0+cpu. Capacity sweep with three paired seeds (600–602), exploratory extended budget on the same seeds, and fixed-setting confirmation on three additional initialization seeds (610–612). 60 competence measurement rows, including six repeated measurements at the first extended-budget mark; 60 continuation rows; 120 audited rows total. Separate 12-row smoke tests. No external models, production checkpoints, GPU or paid inference.

## Task, splits, and next-token objective

Single finite-state composition task: the two operations are the 3-cycle (1,2,0) and the transposition (1,0,2) on the states 0,1,2; they generate S3 and do not commute. For each word of operations, evaluate all three initial states. The generator checks direct scalar transitions against composition of independently specified permutation tables at every step. Both implementations share the intended operation semantics. No access to target labels during generation.

Training words of lengths 1 and 2 are exhaustive. For each length 3–6, hash-sort all operation skeletons with salt synval10-v1, reserve the last 25% as equal disjoint development and final-evaluation sets, and train on the first 75%. L6 development and final sets each contain eight skeletons and 24 examples. L8 is never a training length: 128 hash-selected skeletons for development and the other 128 for final evaluation, 384 examples each. L10 and L12 final sets each use 128 hash-selected skeletons, 384 examples. Disjoint whole skeletons may share shorter subwords and algebraically equivalent compositions. These are public development tasks, not private confirmation or independent task-family generalization.

Token vocabulary: three state symbols, two operation symbols, DIRECT/COMPACT/TRACE query markers, EOS and BOS (10 tokens). Serialize BOS, initial state, all operations, query marker, output state token(s), EOS. DIRECT outputs final state, COMPACT midpoint and final (one output on a length-one problem), TRACE every successive state. Model: embedding width 24, single causal GRU with width 32 or 64, full-vocabulary projection, respectively 6,138 or 18,170 parameters. Full shifted next-token CE on all positions, including unpredictable prompt tokens and query marker. No prompt loss masking or teacher-forced evaluation. The first BOS token is not a shifted target. Separate format groups avoid padding, and their gradients sum with the same per-batch processed-token denominator. Batch 64, AdamW lr .003, deterministic one-thread CPU. Cycle lengths 1–6 per update, sample examples with replacement. Identical initial weights and sampled-example stream prefixes within seed.

For evaluation, provide the prompt and requested query marker, greedily generate the expected number of states plus an EOS slot, feeding every emitted token back. The primary DIRECT metric is strict: correct state in its expected slot and EOS next. Also report format validity, semantic state-slot and final-slot accuracy separately for trace modes. The fixed-horizon diagnostic may continue beyond an early EOS; raw final/state-slot scores therefore do not guarantee valid completions. No explicit length token or forced EOS; use the requested evaluation horizon to separate semantic and format metrics. Extrapolating an output sequence length remains challenging.

Shortcut: train-only majority endpoint conditioned on initial state and the final up to two operations, tie-broken by smaller token ID. Counts are pooled over all training examples, not reweighted to match the cyclic length exposure. This is a simple empirical comparator, not a proof of algorithmic competence or strongest possible shortcut. Three-class uniform chance is 33.33%; shortcut predictions can perform worse on the small disjoint skeleton sets. Dev L6 29.1667%, L8 34.3750%; final L6 4.1667%, L8 31.5104%, L10 35.4167%, L12 31.5104%. Primary model gate requires strict DIRECT accuracy at least 80% at L6 and 65% at L8, as well as 15 percentage points above the corresponding dev shortcut. Thresholds were chosen before the initial sweep. Gate only uses dev, never final test outcomes.

## Stage A: capacity and budget gate

Two curricula: endpoint = all DIRECT; full = 50% DIRECT and 50% verified TRACE. Cap on all processed/shifted target tokens. The cap is filled with complete batches, so actual token counts can be slightly below cap. Compare same widths and caps across paired seeds. At each cap, evaluation does not modify model weights or optimizer. The full arm receives fewer direct-mode examples and fewer total examples because traces cost more tokens. This is a curriculum comparison, not isolated supervision of intermediate states holding direct exposure constant.

Mean strict DIRECT accuracies (%), and seeds passing both competence requirements. Each cell L6 / L8 / passes out of three.

| Width | Processed cap | Endpoint | Full mixture |
| --- | ---: | --- | --- |
| 32 | 65536 | 33.33 / 33.33 / 0 | 36.11 / 33.68 / 0 |
| 32 | 262144 | 29.17 / 34.11 / 0 | 31.94 / 33.33 / 0 |
| 32 | 786432 | 77.78 / 76.30 / 2 | 31.94 / 32.90 / 0 |
| 64 | 65536 | 33.33 / 33.16 / 0 | 36.11 / 29.17 / 0 |
| 64 | 262144 | 55.56 / 55.47 / 1 | 33.33 / 34.72 / 0 |
| 64 | 786432 | 100.00 / 91.58 / 3 | 40.28 / 33.77 / 0 |
| 64, extension | 1572864 | 100.00 / 96.61 / 3 | 94.44 / 49.91 / 0 |
| 64, extension | 3145728 | 100.00 / 98.78 / 3 | 94.44 / 63.54 / 1 |

Extension is an exploratory sensitivity test chosen after the first sweep failed the two-curriculum gate. Repeat the width-64 training from scratch, using the same three seeds, with larger caps; all six rows at 786432 reproduce exactly. At cap 786432, both arms actually process 786240 tokens (1638 endpoint / 1404 full batches); at 1572864, both process 1572800; at 3145728, endpoint processes 3145664 and full 3145696. The full-mixture model's L6 strict TRACE correctness grows from 65.28% at 786k to 94.44% at 1.57M and 100% at 3.15M, while L8 strict TRACE remains zero at all these caps. L8 TRACE format validity is zero and state-slot accuracy is 71.71% at 3.15M: accurate partial state predictions do not establish valid complete traces. Endpoint direct competence appears at lower budget here; the joint endpoint-and-full gate is not satisfied.

At 786432 width 64, individual dev L8 strict DIRECT results (%):
- seed 600: endpoint 75.52, full 31.51;
- seed 601: endpoint 99.22, full 35.42;
- seed 602: endpoint 100.00, full 34.38.

Fresh-seed confirmation of this fixed gate setting on 610–612: endpoint L6 100% mean and L8 94.79% (96.61/98.44/89.32), all three pass; full L6 30.56%, L8 31.77%, zero pass. All six width-64 endpoint checkpoints at this budget qualify; this result replicates across initialization seeds on the same public family. Full-mixture gate failure is not a universal proof of poor trace curricula: the serialization, exposure, architecture, optimization and task family are specific.

## Stage B: exploratory endpoint-qualified continuation

Because the joint gate fails, do not claim a fair comparison between independently competent endpoint-trained and trace-trained checkpoints. Instead run a separately labeled matched-checkpoint diagnostic: choose width 64, cap 786432 (smallest tested setting with all original endpoint seeds passing), freeze each seed's endpoint-trained weights, and branch from these same weights into all five curricula. Gate assertion executes before any final-evaluation scoring. Trace/compact mode embeddings have no training exposure in the endpoint checkpoint; switching modes incurs a representation-adaptation cost. Fresh AdamW per continuation; sample stream seed shifted by 10000 relative to warmup. No optimizer state carried. Both continuation caps and five policies are frozen across the two seed groups.

| Curriculum | Direct | Compact | Trace |
| --- | ---: | ---: | ---: |
| endpoint | 100% | 0% | 0% |
| compact | 50% | 50% | 0% |
| full | 50% | 0% | 50% |
| mixed | 50% | 25% | 25% |
| sham | 50% | 0% | 50% (rotate prefix labels across examples within format group; keep each endpoint correct) |

All prefixes are independently checked except the intentionally corrupted sham. Some sham prefixes match by chance. No corrupt records are exported to any training corpus. Full vs sham matches format and budget exactly. Other comparisons test whole curriculum choices, including different counts of direct examples and output targets. All branches optimize the same full next-token loss, including prompt tokens, even in the completion-budget comparison (this is not SFT).

Two independent additional-budget comparisons:
- processed cap = 262144 shifted input/target tokens;
- completion cap = 65536 output state/EOS tokens, with total processed work measured separately.

| Arm | Processed cap: steps / tokens / completion / state targets | Completion cap: steps / processed / completion / state targets |
| --- | --- | --- |
| endpoint | 546 / 262080 / 69888 / 34944 | 512 / 245504 / 65536 / 32768 |
| compact | 517 / 261760 / 79936 / 46848 | 423 / 214016 / 65408 / 38336 |
| full | 468 / 262080 / 97344 / 67392 | 315 / 175968 / 65376 / 45216 |
| mixed | 491 / 261664 / 88992 / 57568 | 361 / 192320 / 65408 / 42304 |
| sham | 468 / 262080 / 97344 / 67392 | 315 / 175968 / 65376 / 45216 |

Each step sees 64 examples. Matched caps differ in example counts, steps, and supervision density. These are symbolic next-token counts; no assertion of exact FLOP, wall-time or natural-language-token equivalence. The 786240-token pilot is additional and shared per seed.

### Initial seed group (600–602)

Mean strict DIRECT final-evaluation accuracy (%). Before continuation, L6/L8/L10/L12 = 100 / 91.1458 / 73.9583 / 66.6667.

| Arm | Processed L6 | L8 | L10 | L12 | Completion L6 | L8 | L10 | L12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| endpoint | 100.00 | 85.68 | 73.96 | 71.88 | 100.00 | 88.63 | 71.44 | 63.02 |
| compact | 100.00 | 96.27 | 82.12 | 73.78 | 100.00 | 97.57 | 85.76 | 77.69 |
| full | 100.00 | 94.36 | 78.39 | 69.70 | 100.00 | 97.22 | 86.81 | 77.60 |
| mixed | 98.61 | 99.05 | 94.10 | 89.84 | 100.00 | 99.57 | 96.53 | 91.58 |
| sham | 98.61 | 95.92 | 77.86 | 70.57 | 100.00 | 95.49 | 79.86 | 73.26 |

Mixed looks strong initially, but its L12 processed-budget advantage over endpoint depends heavily on seed 600 (+50.52 pp).

### Fixed-setting fresh-seed replication (610–612)

Run exactly the same gate, continuation, budgets and final-evaluation protocol. This stage was chosen after observing the initial mixed result; no settings were tuned on new seeds. All three new endpoint checkpoints pass. Before continuation, L6/L8/L10/L12 = 100 / 94.7049 / 80.8160 / 70.5729.

| Arm | Processed L6 | L8 | L10 | L12 | Completion L6 | L8 | L10 | L12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| endpoint | 98.61 | 98.18 | 87.85 | 77.52 | 98.61 | 98.18 | 86.20 | 76.22 |
| compact | 100.00 | 88.54 | 71.79 | 57.12 | 97.22 | 92.10 | 70.66 | 56.51 |
| full | 100.00 | 86.02 | 68.32 | 59.03 | 100.00 | 88.37 | 69.44 | 57.47 |
| mixed | 100.00 | 84.64 | 63.19 | 55.64 | 100.00 | 82.47 | 65.10 | 58.07 |
| sham | 100.00 | 92.10 | 68.06 | 52.78 | 100.00 | 97.92 | 69.88 | 50.87 |

The initial mixed-trace advantage reverses on every new seed at L12, for both budget definitions. All four nonendpoint arms lose to endpoint on every new seed at L12 under the processed cap.

### Six-seed descriptive aggregate

Pooling the initial and additional seeds is descriptive; keep replication groups separate when making claims. Neither group tests independent task families.

| Arm | Processed L8 | L10 | L12 | Completion L8 | L10 | L12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| endpoint | 91.93 | 80.90 | 74.70 | 93.40 | 78.82 | 69.62 |
| compact | 92.40 | 76.95 | 65.45 | 94.84 | 78.21 | 67.10 |
| full | 90.19 | 73.35 | 64.37 | 92.80 | 78.12 | 67.53 |
| mixed | 91.84 | 78.65 | 72.74 | 91.02 | 80.82 | 74.83 |
| sham | 94.01 | 72.96 | 61.68 | 96.70 | 74.87 | 62.07 |

L12 differences from paired endpoint continuation (pp); seed order 600,601,602 | 610,611,612:

| Arm | Processed cap | Completion cap |
| --- | --- | --- |
| compact | +25.000, -24.740, +5.469 \| -18.490, -26.823, -15.885 | +39.063, -26.042, +30.990 \| -13.802, -25.521, -19.792 |
| full | +11.979, -8.333, -10.156 \| -35.417, -1.562, -18.490 | +27.865, -5.729, +21.615 \| -26.823, -7.812, -21.615 |
| mixed | +50.521, -2.083, +5.469 \| -36.979, -6.771, -21.875 | +53.125, +2.604, +29.948 \| -26.302, -2.083, -26.042 |
| sham | +4.948, +9.375, -18.229 \| -41.927, -20.833, -11.458 | +5.990, +7.292, +17.448 \| -39.323, -37.500, +0.781 |

Pooled L12 mixed minus endpoint: -1.95 pp under processed budget, +5.21 pp under completion budget. These averages conceal a clear replication reversal and do not establish a robust curriculum ranking. Some sham branches improve common direct accuracy; this makes changes in exposure, optimization, and format-adaptation plausible alternatives to an exclusively semantic explanation. Full vs sham isolates correctness more directly, but is noisy across six seeds.

The original-seed processed-budget full arm's free-running L6 strict trace is 66.67%, while L8 strict trace is zero (format validity .43%, state accuracy 57.89%). Compact L8 strict two-state output is 30.38% (format validity 100%, state accuracy 63.19%). Mixed L8 compact strict 30.73%, full strict zero. These results concern completions generated in their respective modes, not direct answers. They reinforce the distinction between valid output structure and semantic correctness.

## Decision and next research gate

We now have a small actual next-token model that clears a compositional competence gate on direct generation, unlike SYNVAL-09. At this capacity and serialization, from-scratch endpoint training is more sample-efficient for the common direct query than the half-full-trace curriculum; even the 4x extension fails the joint gate on two of three seeds. The continuation experiment is a diagnostic of changing formats from a competent endpoint checkpoint, not an estimate of trace value from a format-neutral checkpoint. Mixed-trace gains on the initial seeds fail on fresh seeds. Do not derive a production recommendation for the next 100M Baby Goblin tokens from these results.

Next:
- Add a fixed interleaved operation/state or prefix-query protocol, with the same direct query and explicit length/termination control. Use format-neutral shared checkpoints and separate completion-only masking as an SFT control. Equalize direct exposure where possible and include same-length sham.
- Predeclare independent transition groups and new seeds; test larger/state-space task families before pooling. Require a competence gate for each training representation, with stronger train-only shortcuts and separate semantic/EOS diagnostics.
- Study why endpoint-qualified seeds differ using pre-continuation diagnostics, such as group-composition consistency, calibration, state-transition decodability and robustness to length/encoding shifts; fit any predictor on development seeds only. Compare it against uniform policies on held-out groups and measure actual processed and generated tokens.
- Move to a small approved Aleph continuation only after robust next-token results and general-language retention safeguards. No production checkpoint resets or changed training configuration.

## Reproduction and audit

Run from the repository root with CPU PyTorch. Checkpoints and JSONs below are disposable local files outside the repository.

```sh
for w in 32 64; do
  for s in 600 601 602; do
    python training/synval/competence.py gate --width "$w" --seed "$s" --save "/tmp/w$w-s$s" > "/tmp/gate-$w-$s.json"
  done
done
for s in 600 601 602; do
  python training/synval/competence.py gate --width 64 --seed "$s" --caps 786432 1572864 3145728 > "/tmp/extended-$s.json"
  python training/synval/competence.py branch --width 64 --seed "$s" --caps 262144 --completion-cap 65536 \
    --checkpoint "/tmp/w64-s$s/endpoint-786432.pt" > "/tmp/branch-$s.json"
done
for s in 610 611 612; do
  python training/synval/competence.py gate --width 64 --seed "$s" --caps 786432 --save "/tmp/rep-s$s" > "/tmp/rep-gate-$s.json"
  # Branch only if this seed passed the endpoint gate (enforced in runner).
  python training/synval/competence.py branch --width 64 --seed "$s" --caps 262144 --completion-cap 65536 \
    --checkpoint "/tmp/rep-s$s/endpoint-786432.pt" > "/tmp/rep-branch-$s.json"
done
```

Gate smoke: seed 90, width 16, cap 4096, two measurement rows. Branch smoke from qualified seed-600 checkpoint: processed cap 4096 and completion cap 1024, ten rows. Python compilation passed. No per-example generated runs or checkpoint files committed. Original capacity sweep 36 rows, extension 18 rows (six duplicates of earlier setting, verified exact), new gate 6 rows, original continuation 30 rows and new continuation 30 rows. All 120 rows passed budget/count/metric assertions; final script adds explicit arm/cap coverage and pre-continuation scores without changing original gate training. Local final competence.py Git blob b766c1acc620268d02812ec8f15c18bac9112d15, SHA256 1103a32d57cfda9e064b6d386fdbde53b77e008512da64d6f149a76ce3551c67. Worker elapsed times: original gate 8.18–10.53 s, extended gate 41.36–42.05 s, original branch 17.86–18.50 s, replication gate 10.00–10.19 s, replication branch 18.20–18.61 s. Up to four concurrent single-thread workers; timings exclude setup and aggregation and are not aggregate CPU time. Previous hosted dedicated smoke and pytest passed, but general Ruff failed on import ordering in length_control.py, fixed here. Full repo pytest/Ruff not rerun locally; new hosted checks must verify separately.

Limits: one public finite group task, six paired seeds at the chosen endpoint checkpoint setting, small evaluation sets, different format training exposures and optimizer step counts, exploratory extension/continuation decisions, no private benchmark, no independent task-family replication, no general-language measure, no mechanism proof, and no real Aleph tokens. Treat as a falsification and competence-building study.
