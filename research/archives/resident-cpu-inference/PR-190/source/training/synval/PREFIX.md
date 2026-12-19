# SYNVAL-11: format-neutral prefix supervision and inference-time composition

29 November 2026. Public CPU development study. Twelve qualified checkpoints: six reused S3 endpoint checkpoints (600–602 and 610–612), three newly trained D5 checkpoints (710–712), and three additional S3 checkpoints (720–722). Five continuation curricula per checkpoint, 60/60 audited continuation rows, 10/10 separate smoke rows. PyTorch 2.10.0+cpu, deterministic one-thread processes, no GPU, external teacher calls, production weights, or paid inference.

## Question

SYNVAL-10 showed that introducing unfamiliar trace formats into endpoint-trained models can produce unstable continuation rankings. This experiment expresses intermediate-state supervision as an ordinary direct-answer query on a shorter prefix. It changes the training distribution without introducing new query markers or requiring long generated reasoning completions. The linked-versus-independent contrast tests correlation of prefix and endpoint training examples while controlling their expected marginal distributions, format, exact length counts and budget. This does not compare a complete reasoning narrative against its compression; it isolates one proposed source of trajectory value.

## Task families and custody

S3: original three states, noncommuting operations (cycle x -> x+1 mod 3 and transposition of 0,1). Reuse the original synval10-v1 skeleton split and direct-query vocabulary so the six existing 18,170-parameter checkpoints are compatible. Verify original competence.py source blob b766c1acc620268d02812ec8f15c18bac9112d15. The checkpoint files remain local, outside the repository.

D5: new five-state dihedral action, cycle x -> x+1 mod 5 and reflection x -> -x mod 5. They generate the dihedral group of order ten. It uses the same model width, expanded vocabulary (12 instead of 10) and 18,348 parameters, a new salt synval11-d5-v1, and the same split proportions. The D5 models train independently from the S3 models; no claim of cross-family zero-shot transfer.

For each family, training lengths 1–2 are exhaustive. Lengths 3–6: deterministic hash split 75% train, 12.5% development, 12.5% test. Length 8: disjoint development and test sets of 128 skeletons each. Lengths 10 and 12: first 128 hash-ranked skeletons, never a training length. Evaluate every initial state for each skeleton. Thus L12 has 384 examples for S3 and 640 for D5. Direct scalar iteration and explicit permutation composition agree at every prefix. These are public finite task families; distinct skeletons can represent equivalent group elements. All shorter queries used for prefix continuation must themselves occur in the training skeleton pool. This explicit filter prevents inadvertently training on a shorter reserved dev/test word when taking prefixes of longer training words.

A stronger train-only empirical shortcut pools conditional endpoint counts keyed by starting state and suffix of up to four operation symbols, chooses the longest available suffix and takes the majority endpoint. It uses no development or test labels. It does not match the cyclic sampling distribution, and a symbolic table of learned or known primitive transitions could solve these finite tasks exactly; the frequency baseline is a screening comparator, not an exhaustive shortcut audit. Gate requires strict direct accuracy >= max(.80, shortcut+.15) at L6 and >= max(.65, shortcut+.15) at L8 on dev. No test accuracy is used in gate decisions.

| Checkpoint group | Seeds | Dev L6 strict | Dev L8 strict | Dev shortcut L6 / L8 | Passes |
| --- | --- | ---: | ---: | --- | ---: |
| S3 reused | 600–602,610–612 | 100.00 | 93.19 | 12.50 / 32.03 | 6/6 |
| D5 new | 710–712 | 99.17 | 82.97 | 10.00 / 24.53 | 3/3 |
| S3 new | 720–722 | 100.00 | 80.12 | 12.50 / 32.03 | 3/3 |

New S3 seeds are an additional exploratory seed-replication group added after the first nine cases started, without changing policy definitions or training settings. Existing S3 and new S3 pilot cost: 786,240 actual processed/shifted target tokens, 1,638 batches, 209,664 completion targets. D5 pilot cost: 1,572,800 actual processed tokens, 3,277 batches, 419,456 completion targets. D5 individual dev L8 accuracy 80.94/86.41/81.56%; new S3 99.22/75.00/66.15%. Both pilot budgets are additional to continuation. Model initialization seed and fixed training sample stream are paired within a checkpoint case.

## Serialization and curricula

All examples use the same causal next-token serialization: BOS, initial state, all operations, DIRECT marker, final state, EOS. Full-vocabulary shifted CE includes prompt, marker, state and EOS targets. No prompt masking, no verified state in the prompt except the original starting state, no new output format, no padding. 24-dimensional token embedding, width-64 GRU, full-vocabulary head, batch 64, AdamW .003, fresh optimizer for each branch, identical pilot weights within checkpoint. Cap 262,144 processed tokens; use the largest complete-batch prefix that fits. Endpoint is a single state + EOS per example, so processed and completion counts are recorded separately.

- uniform: sample 64 training queries, cycle lengths 1–6.
- long: cycle anchors L=4,5,6. For each batch choose a deterministic prefix length p cycling over 1..L-1; sample all 64 queries from the length-L eligible pool whose length-p prefix is itself an allowed training word.
- linked: same anchor schedule and eligible pool, 32 full queries plus 32 prefix queries of those exact anchors with their original starting states.
- independent: same first 32 anchor queries and length-p query distribution, but draw an independent sample of 32 eligible anchors and extract their prefixes. This matches the marginal distribution in expectation, not the realized multiset; it breaks within-batch parent linkage.
- sham: same input examples and prefix lengths as linked, rotate the 32 prefix-answer states across examples, retain the correct long answers. Some corrupt values are correct by chance. This is an intentional negative control; no corrupted examples enter any external corpus.

The linked/independent/sham arms have the same format, length schedule, direct-answer frequency and exact token budget, with the same loss normalization per batch. Long and uniform alter the length distribution and steps; their comparison is a whole-curriculum comparison, not an isolated test of linkage. Independent samples use a separate RNG; all arms share the anchor-sampling seed. Each arm starts from the same qualified weights.

| Curriculum | Updates | Processed tokens | Completion targets | Counts by L1,L2,L3,L4,L5,L6 |
| --- | ---: | ---: | ---: | --- |
| uniform | 546 | 262080 | 69888 | 5824,5824,5824,5824,5824,5824 |
| long | 455 | 262016 | 58240 | 0,0,0,9728,9728,9664 |
| linked/independent/sham | 528 | 261792 | 67584 | 4448,4416,4384,8160,6752,5632 |

Processed token counts differ by at most 288 between arms. The comparison does not claim identical FLOPs, completion counts or elapsed time. New pilot training uses the uniform scheduler. All weights remain trainable.

## Evaluation and inference

Strict DIRECT correctness requires a valid state token, correct final state and immediate EOS. Semantic-only and format validity are logged separately. No ground-truth answer is fed into inference.

In addition to one direct query:
- iterative: reset model hidden state for each of L one-operation queries, feed the model's previous predicted state as the next query's start, require each query to produce a valid state and EOS, check final correctness.
- two_chunk: split the known operation list in half, query the first half, feed the predicted midpoint as the start of the second query, require both formats valid, check final correctness.
- consistency: agreement of direct and iterative final predictions with valid formats on both paths; agreement alone does not imply correctness.

This is externally specified composition of generated answers, not learned autonomous planning or generation of the decomposition itself. For length L, direct consumes L+4 recurrent input positions, two_chunk L+8, iterative 5L (including each query's generated state fed in to predict EOS). At L12 the counts are 16,20,60 and the generated token counts are 2,4,24. The model is rerun on each chunk; these position counts are not measured latency or exact FLOPs. Evaluate all methods on the same test roots; the iterative primitive transitions were exhaustively represented in training at length 1. A strong iterative score establishes competence of the queried primitive transition table on this finite domain, not internal acquisition of a general group algorithm.

## Results: strict direct accuracy

Means in percent. Keep reused seeds, fresh seeds, and D5 separate. Initial rows are frozen checkpoints before continuation.

| Arm | S3 reused L6 | L8 | L10 | L12 | S3 fresh L6 | L8 | L10 | L12 | D5 L6 | L8 | L10 | L12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial | 100.00 | 92.93 | 77.39 | 68.62 | 100.00 | 80.38 | 60.42 | 52.95 | 99.17 | 82.66 | 64.53 | 53.49 |
| uniform | 99.31 | 91.93 | 80.90 | 74.70 | 100.00 | 75.69 | 60.42 | 56.25 | 100.00 | 83.59 | 69.11 | 59.38 |
| long | 100.00 | 92.40 | 85.33 | 81.03 | 100.00 | 93.75 | 80.90 | 69.88 | 100.00 | 83.59 | 65.63 | 51.98 |
| linked | 99.31 | 96.79 | 83.25 | 74.13 | 100.00 | 95.83 | 78.91 | 65.10 | 98.33 | 87.19 | 71.09 | 60.21 |
| independent | 100.00 | 96.83 | 86.72 | 80.12 | 100.00 | 89.24 | 69.79 | 60.07 | 98.33 | 88.96 | 74.69 | 61.93 |
| sham | 100.00 | 92.97 | 78.21 | 71.35 | 100.00 | 84.98 | 65.54 | 53.56 | 100.00 | 78.54 | 58.70 | 48.49 |

All L12 direct outputs have 100% format validity, including sham; differences at L12 are semantic rather than EOS-format failures. Train-only L12 suffix shortcut S3 33.07%, D5 21.41%; L8 S3 35.16%, D5 28.75%. All qualified models and continuations have substantially higher direct L12 accuracy than the corresponding shortcut.

Paired L12 difference vs uniform, percentage points (reused seeds 600,601,602,610,611,612; fresh 720,721,722; D5 710,711,712):

| Arm | Reused S3 | Fresh S3 | D5 |
| --- | --- | --- | --- |
| long | +0.260,+10.156,+2.604,+2.604,+9.896,+12.500 | 0,+1.042,+39.844 | +2.344,-6.719,-17.812 |
| linked | +2.604,+10.938,+4.948,-15.625,+3.385,-9.635 | 0,+10.417,+16.146 | +5.938,+1.250,-4.688 |
| independent | +3.125,+9.896,+6.250,-8.854,+0.781,+21.354 | -0.260,+1.562,+10.156 | +6.719,-8.594,+9.531 |
| sham | +0.781,+11.719,-17.969,-7.031,+10.677,-18.229 | -15.625,-0.781,+8.333 | -16.406,+9.062,-25.312 |

Linked minus independent L12:
- Reused S3: -.521,+1.042,-1.302,-6.771,+2.604,-30.990 pp (mean -5.99 pp).
- Fresh S3: +.260,+8.854,+5.990 pp (mean +5.03 pp).
- D5: -.781,+9.844,-14.219 pp (mean -1.72 pp).

The linked/independent ordering reverses on the fresh S3 seeds, despite the same serialized format and exact matched budgets. The small D5 sample favors independent on average. No stable positive or negative value of parent linkage is established. Long wins or ties vs uniform on all nine S3 seeds (eight strict wins), but one of three D5 seeds wins and the D5 mean is worse. Nine-seed pooled S3 descriptive L12: uniform 68.55%, long 77.32%, linked 71.12%, independent 73.44%, sham 65.42%. These groups share a public task and reuse earlier checkpoints; no significance claim.

## Inference-time decomposition and primitive retention

L12 mean strict accuracy (%) for iterative / two_chunk:

| Arm | Reused S3 | Fresh S3 | D5 |
| --- | --- | --- | --- |
| initial | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 99.84 |
| uniform | 100.00 / 99.48 | 100.00 / 100.00 | 100.00 / 100.00 |
| long | 83.33 / 99.87 | 67.10 / 100.00 | 100.00 / 99.38 |
| linked | 100.00 / 99.78 | 100.00 / 100.00 | 100.00 / 99.38 |
| independent | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 99.53 |
| sham | 33.12 / 100.00 | 33.07 / 100.00 | 19.95 / 100.00 |

Before continuation, all twelve models solve every L12 example using repeated one-operation queries, and two six-operation queries yield near-perfect accuracy. Single direct queries often fail. This is a distinction between primitive competence and composing the whole word within one direct inference. The decomposition protocol gets an externally specified split; it does not prove that the model has learned to choose useful intermediate states or derive a proof itself.

Uniform and both verified-prefix curricula preserve perfect iterative L12 accuracy in all twelve checkpoints. Long-only raises direct S3 accuracy but damages elementary-query composition: pooled S3 iterative L12 falls to 77.92% even as direct rises to 77.32%. Sham corrupts elementary-query behavior dramatically, to 33.10% pooled S3 and 19.95% D5, despite perfect or near-perfect two-chunk accuracy and far better direct performance. This negative control suggests that measuring only long-answer performance can conceal loss of a reusable primitive. The sham intervention changes targets, so this is not evidence about the natural effect of imperfect teacher reasoning prose.

A useful curriculum objective should explicitly distinguish single-call accuracy, correct primitive transitions, externally decomposed accuracy and inference work. Evaluating cost-matched alternative decomposition policies is a next experiment; the present three protocols do not match inference budget.

## Implications and next gate

1. A trace need not introduce a new answer format. Verified prefix queries offer a reusable primitive-learning curriculum with common completion syntax. Linking them to parents is not yet shown to add value beyond independently generated examples.
2. Maintain elementary-query retention tests when concentrating training on difficult or long questions. In this setting the long-only policy trades primitive composition for some direct long-query gains.
3. For constrained inference, compose a task into verified-sized subproblems when the model can reliably solve those. Two chunks achieve near-perfect L12 at 20 recurrent input positions versus 16 for direct, though exact time and FLOPs must be measured. This is an inference-side complement to data valuation; do not attribute the improvement to the training representation alone.
4. Next test explicit, learnable decomposition or halting policies under matched inference compute, fresh algebraic groups, and length-shift diagnostics. Test alternative semantic domains (finite games, verified math, proof steps) rather than continuing to generalize from small permutation groups. Before Baby Goblin deployment, use approved disposable LM checkpoints, actual subword token counts, shared-domain models and general-language retention gates.

## Reproduce and audit

Run from repository root; checkpoint files are produced by SYNVAL-10 or rebuilt locally. Do not commit them or raw reports.

```sh
# Existing S3 checkpoint cases:
for s in 600 601 602; do
  python training/synval/prefix.py --seed "$s" --checkpoint "/tmp/w64-s$s/endpoint-786432.pt" > "/tmp/prefix-s3-$s.json"
done
for s in 610 611 612; do
  python training/synval/prefix.py --seed "$s" --checkpoint "/tmp/rep-s$s/endpoint-786432.pt" > "/tmp/prefix-s3-$s.json"
done
# New family and new seed group:
for s in 710 711 712; do
  python training/synval/prefix.py --family d5 --seed "$s" > "/tmp/prefix-d5-$s.json"
done
for s in 720 721 722; do
  python training/synval/prefix.py --seed "$s" --pilot-cap 786432 > "/tmp/prefix-fresh-$s.json"
done
# Smoke bypasses competence gate only for accounting/shape checks:
python training/synval/prefix.py --seed 90 --pilot-cap 2048 --cap 2048 --smoke
python training/synval/prefix.py --family d5 --seed 90 --pilot-cap 2048 --cap 2048 --smoke
```

Local source Git blob 8f578e343965728ecb767eab9f8635c1c8657d80 matches the staged source. Python compilation and both five-row smoke tests passed. A separate local aggregation audit checked all 12 reports and 60 continuation rows for gate pass, exact arm coverage, summed planned token costs, maximal feasible cap, completion counts, and strict-score consistency. The run script verifies split/eligible-prefix custody, direct/composition agreement, per-batch token counts, budget and length accounting, score ranges and coverage. All 12 qualified; no failed gate omitted. Local worker times: reused S3 9.84–10.20 seconds, new D5 18.86–19.50 seconds, fresh S3 13.61–13.83 seconds (up to four concurrent single-thread processes, not aggregate CPU time). The prior SYNVAL-10 hosted general CI and dedicated CPU smoke passed; new hosted checks remain pending. Full repository pytest and Ruff were not rerun locally. No raw generated outputs or weights committed. Limits: only two small public permutation groups, related S3 seed cohorts, no natural-language subwords, differing exposure distributions, exploratory replication, no hidden-family assessment, and unmatched inference time. No production data or training configuration changes.
