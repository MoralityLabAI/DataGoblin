# PKM-16 through PKM-20: domain alignment, residual routing, evidence and native retrieval

Development campaign. No paid compute, accelerator, live checkpoint, or training corpus changes. Reproducibility: Python 3.13, NumPy 2.3.5, Torch 2.10.0+cpu (one thread), Debian GCC 14.2.0. Run from repository root:

```sh
python -m Agonist.pkm_frontier --out runs/pkm16-18/frontier.json
python -m Agonist.pkm_native --out runs/pkm19/native.json
python -m pytest -q tests/test_pkm01.py tests/test_pkm_campaign.py tests/test_pkm_overlay.py tests/test_pkm_frontier.py
```

36 targeted tests passed. The first 15 residual fits were repeated in the extended run: every alignment, halting and original residual endpoint reproduced exactly. Extended campaign: 9.674 CPU seconds, 24 residual endpoints (three seeds, eight arms; the shared arm trains only its base). 24 additional distinct endpoints, bringing the running total from 136 to 160; repeat fits are excluded. 240 alignment cells and 24 halting policy cells reuse the same eight independent development/test roots across conditions. Archive contains the original and extended raw receipts. No sealed confirmation claim.

## PKM-16: transport under hidden entity relabelling

Two 64-entity worlds have conjugate random permutation operators. The operator correspondence is supplied; the entity permutation is hidden except for zero, one, two, four or eight anchors. Propagate correspondences along observed operators, reject conflicts or noninjective assignments. Independently generated, hidden test relation operators verify edge transport; gold entity permutation used only for scoring. Eight seeds, three counts of observed relations, five anchor counts, correct vs deliberately wrong anchors = 240 cells.

| Anchors | One relation: correct entities | Two relations: correct entities | Three relations: correct entities |
|---:|---:|---:|---:|
| 0 | 0% | 0% | 0% |
| 1 | 61.91% | 100% | 100% |
| 2 | 86.52% | 100% | 100% |
| 4 | 93.55% | 100% | 100% |
| 8 | 94.53% | 100% | 100% |

With two relations, one correct anchor gives complete alignment and 1,024/1,024 independent edge checks across eight roots. One incorrect anchor is rejected on all eight roots with two or three relations; with only one relation, a wrong anchor can pass observed consistency (all eight did), but held-out edge agreement is at most 3.75%. The solver assumes exact known shared relation correspondence, and sufficient orbit connectivity. No generic noisy graph matching or language semantic discovery claim. Zero anchors intentionally return an empty alignment; no search over possible graph isomorphisms.

## PKM-17: residual bank and topology control

Two domains with five shared relations; all one-hop facts observable, composed pairs absent from fitting. Train 512 zero-initialized base rows for 160 updates, freeze; expose the second domain for 400 updates (batch 128). 192 additional rows, original-domain path exactly unchanged. All original arms allocate 186,756 parameter bytes and 8,704 buffer bytes, including inactive structures. Optimizer tensor bytes differ (262,148 shared, 360,456 hash/oracle, 373,544 learned/supervised). Oracle uses the observed conflict directory; learned and supervised arms use a gated product router, with arbitrary conflict-address supervision in the supervised arm. The original frozen base is always correct.

| Arm | New domain one-hop | New domain two-hop |
|---|---:|---:|
| Shared | 63.09% | 33.83% |
| Hash | 88.61% | 75.86% |
| Exact overlay | 100% | 100% |
| Learned PKM (16 x 12) | 71.68% | 45.72% |
| Supervised PKM (16 x 12) | 86.20% | 70.96% |
| Cold factorized (64 x 3) | 78.58% | 57.16% |
| Shuffled supervised (64 x 3) | 93.88% | 86.58% |
| Structured supervised (64 x 3) | 100% | 100% |

Three factorized arms have identical 189,252 parameter bytes, 8,704 buffer bytes and 378,536 optimizer tensor bytes. In the structured arm the entity and changed relation determine address, with gate supervised by observed conflicts. Shuffled control uses a random permutation of the same 192 addresses. All structured runs solve every fact and two-hop combination. Explicit shared-operator topology gives a strong inductive bias on this family. It is supplied by the experiment, not discovered by the learner. Equal allocated parameter storage is not equal FLOPs or active optimizer state. Shared arm does not update after freezing, and exact overlay uses labels to construct its directory. Neither claim general superiority over hashing or independently optimized neural models.

## PKM-18: evidence-conditioned stopping

Synthetic absorbing terminal state with length uniform 1..8; observed score drawn from Beta(6,2) after terminal and Beta(2,6) before. Controller can continue, stop, or buy a perfect terminal check for one unit. Success means terminal reached; cost is reads plus checks. Four disjoint calibration seeds, eight test seeds with 1,024 episodes each. Optimize accuracy minus penalty times cost using fixed threshold grid on calibration. At penalty .01 or .03 the selected thresholds are .6/.8. At penalty .1 both thresholds .6. No hidden length supplied.

| Policy | Accuracy | Mean cost |
|---|---:|---:|
| Fixed 6 | 75.20% | 6.00 |
| Fixed 8 | 100% | 8.00 |
| Evidence + check | 99.84% | 5.1821 |
| Shuffled evidence (same policy) | 67.99% | 5.6012 |
| Aggressive evidence-only | 93.40% | 4.4277 |

Calibrated policy uses 4.6299 reads + .5522 checks, 35.22% lower total cost than fixed eight. All episodes become terminal by 8. This is a simulator with a perfect paid verification channel, known maximum horizon and deliberately informative evidence. It does not establish an LLM stopping policy or out-of-distribution calibration.

## PKM-19: native C packed mmap gather

65,536 x 64 values, 256 queries x 16 row reads, 40 interleaved warm repetitions per seed/locality, three seeds. Matched C loop FP32 vs symmetric per-row INT8 with FP32 accumulation; memory map both value bank and scales. Python wrapper validates buffers including address range; timings include wrapper validation. Compare against independently formed NumPy oracle. No certified cold cache, CPU hardware counters, RSS or Windows benchmark.

| Locality | FP32 p50 / p95 (ms) | INT8 p50 / p95 (ms) | Argmax agreement |
|---|---:|---:|---:|
| Uniform | .075294 / .097623 | .083332 / .109864 | 98.83% |
| Clustered | .060393 / .079641 | .073848 / .091000 | 99.48% |

16,777,216 bytes FP32 vs 4,456,448 bytes INT8 including scales (73.44% reduction). Maximum packed oracle error 1.79e-7, max FP32 vs INT8 quantization error .006927, overall argmax agreement 99.15%. Native path still slower; this is a storage win, not a throughput win. Quantized rows are multiplied and accumulated in FP32.

## PKM-20: checkpoint intake blocked; read-only gate implemented

No actual Baby Goblin weights were mounted in the execution environment. No checkpoint was downloaded, loaded, modified or evaluated. `pkm_checkpoint_gate.py` verifies the operator's separately authorized checkpoint-copy manifest, pins config/tokenizer/weight shard filenames and SHA-256, enforces serialized weight cap, and checks safetensors header offsets without loading tensor data into the model. Fixture test validates rejection of modified files and insufficient byte budget. This is a minimal intake check, not full safetensors validation, runtime RAM certification or authorization of training.

On authorized local machine, construct manifest from trusted checkpoint export (not from an untrusted copy after receipt):

```json
{"checkpoint_revision":"<exact revision>","authorized_copy":true,"files":{"config.json":"<sha256>","tokenizer.json":"<sha256>","model.safetensors":"<sha256>"}}
```

Include all shards and tokenizer/index files needed by the actual loader. Run:

```sh
python -m Agonist.pkm_checkpoint_gate --checkpoint-copy /path/to/authorized/copy --manifest /path/to/trusted-manifest.json --max-weight-bytes <operator-cap> --out runs/pkm20/intake.json
```

Next: independently check loader/tokenizer parity, resident RAM and optimizer budgets, rights-cleared train/dev families and equal-budget frozen baseline/dense/LoRA/PKM comparisons. Do not mutate pretraining weights or displace live jobs. Native Windows kernel qualification and actual checkpoint adapters remain unexecuted. No promotion claim.
