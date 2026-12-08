# SAE-MUON-03F — residual-direction atom birth and causal retention

## Decision

Both unsupervised clustering gates fail immediately and after continuation.
Clustering gives useful reconstruction improvements but does not reliably
recover rare causal features. Stop residual-energy-ranked spherical clustering
as a stand-alone causal recovery method in this setting.

A stronger secondary finding is loss of planted rare-atom coverage during
ordinary reconstruction training. The implanted directions provide an
explicit initial causal handle; after 64 natural-distribution updates,
especially in the native Muon arm, the same dictionary no longer supports
a reliable rare intervention. This is an exploratory retention diagnostic,
not a general claim about Muon or real-model feature learning.

## Provenance and reproducibility

DataGoblin PR #318; parent 1024ba342cea54b038dbc38b1184df3acdb6227b.
Local dependency Git blobs verified:
- sae_muon03b.py cdbbb7cb95ef8bb111ac1047e253b2d6029c5b5c
- sae_muon03c.py d6e05ccd2f7f41b0d7797796a3d2afafecaf66b7
- sae_muon03d.py 93dd360e1eae6d89fabd629290467509b9c74073
- sae_muon03e.py 548c03a851321659e6c861827efe81dc2cd08744

New tested blobs:
- sae_muon03f.py b828376dbcedb3f92daaa4c97f041598b31a2fbb
- test_sae_muon03f.py 8ccc7787c9817ec86a01732c33b71cd585b639a2

PyTorch 2.10.0+cpu, SciPy 1.17.0, one thread per worker, deterministic
algorithms. Two development and four confirmation workers, 160-second
timeout per worker. All expected rows completed; stderr empty.
Raw JSONL SHA256:
- dev_all.jsonl 5290f2523610e2b2ebfd28f289b9ef0745dbe927d3c2b5e3a9fe82d40f4d5665
- conf_all.jsonl cefdfe3709837198f5f2543cfa03994834ce290c6ea12841299a28909c9de597

Keep raw receipts external per AGENTS.md. The source and gate were
specified locally before execution; no independent preregistration.
From this directory with an existing fresh external RECEIPT_DIR:

    for w in 8819 8824; do
      timeout 160s python sae_muon03f.py --phase dev --world "$w" > "$RECEIPT_DIR/dev_$w.jsonl" 2> "$RECEIPT_DIR/dev_$w.err"
    done
    cat "$RECEIPT_DIR"/dev_8819.jsonl "$RECEIPT_DIR"/dev_8824.jsonl > "$RECEIPT_DIR/dev_all.jsonl"
    chmod a-w "$RECEIPT_DIR/dev_all.jsonl"
    python sae_muon03f.py --phase select --dev-rows "$RECEIPT_DIR/dev_all.jsonl"
    for w in 8831 8840 8851 8860; do
      timeout 160s python sae_muon03f.py --phase confirm --world "$w" --dev-rows "$RECEIPT_DIR/dev_all.jsonl" > "$RECEIPT_DIR/conf_$w.jsonl" 2> "$RECEIPT_DIR/conf_$w.err"
    done
    cat "$RECEIPT_DIR"/conf_8831.jsonl "$RECEIPT_DIR"/conf_8840.jsonl "$RECEIPT_DIR"/conf_8851.jsonl "$RECEIPT_DIR"/conf_8860.jsonl > "$RECEIPT_DIR/conf_all.jsonl"
    python sae_muon03f.py --phase summary --dev-rows "$RECEIPT_DIR/dev_all.jsonl" --confirm-rows "$RECEIPT_DIR/conf_all.jsonl"
    python -m pytest -q test_sae_muon03b.py test_sae_muon03c.py test_sae_muon03d.py test_sae_muon03e.py test_sae_muon03f.py

## Design

Two fresh development and four fresh confirmation worlds, crossed with
rare-neighbor cosine .6 and .9. Rare sampling weight .032; D=24, 36
planted atoms, 72 learned atoms, positive TopK=3. AdamW matrix LR .02,
native BF16 Muon .03, shared AdamW bias LR .003, same initializations
and natural examples per world/correlation. No optimizer tuning.

Train a natural baseline for 128 updates of 128 examples, then identify
two lowest encoder-usage slots using a separate 2048-example calibration
panel. In all 16 confirmation base fits both slots have zero observed
calibration usage; this does not certify lifetime inactivity.
Each world/correlation has a separate natural 16384-example residual
candidate pool, 1024 natural test examples, 256 rare-conditioned examples,
and 8192 natural continuation examples. Use paired RNG streams across
correlations; four independent confirmation world clusters.

Decode the candidate pool using pure positive greedy pursuit, with
FP64 small-support subset refitting, at most three atoms, without any
encoder proposal. Rank residuals by absolute squared norm. Keep the
largest 25% or 50%, then run 20 iterations of spherical k-means with
16 or 32 clusters. Rank clusters by squared summed residual norm
divided by cluster size (coherent residual energy), requiring >=4
members, and select two distinct directions (pair cosine <=.8).
Normalize the raw residual sums for the new atom directions.
Labels never enter discovery, clustering or training; they are used
for privileged evaluation and planted control. Development selection
uses the labeled ablation metric subject to reconstruction/FPR vetoes,
so this is a tuned synthetic experiment rather than a wholly label-free
hyperparameter selection pipeline.

Freeze one configuration per optimizer from development before
confirmation. Compare unchanged dictionary, random unit vectors, two
sampled residual directions from the same filtered pool, cluster
directions and privileged exact planted rare directions. Every insertion
uses the same two slots, sets decoder columns and corresponding encoder
rows to the new unit vectors and resets those biases to zero. No other
parameter is changed at insertion. Evaluate immediately, then continue
all five branches for 64 updates on identical natural examples.
Reset all optimizer states (including the unchanged control) at the
start of continuation. This deliberate state-reset intervention avoids
stale moments but differs from an uninterrupted production trajectory.

Use the same pure positive greedy inference for evaluation across
branches and stages, rather than the trained encoder or the exhaustive
learned-dictionary inference in 03E. Exact positive-cone coverage of
individual true rare directions is independently measured by the 03E
enumerator with its existing conditioning guard. Primary causal metrics
use signed Hungarian matching to the planted decoder directions;
rematch after continuation. Fixed replacement-slot metrics are separate.
The same test panel is evaluated immediately and after continuation,
without retuning. Pair FPR and recall are any-positive-code metrics
on inactive and rare-conditioned examples, respectively.

Development inventory: 8 base fits, 40 evaluation rows (original plus
four clustering configurations per base fit). Confirmation: 16 base fits,
80 branches (five arms per fit), 160 immediate/continued metric panels.
Total 24 base fits and 80 continuations, 8192 optimizer updates and
1048576 training-example presentations; shared base fits counted once.
24 residual-pool passes, 393216 candidate examples scored, shared across
each cell's variants. A timing comparison between algorithms includes
the shared residual computation separately from selection. No GPU/TPU
or production activation access.

Gate at each evaluation stage: >=.15 mean ablation error reduction vs
unchanged AND random, no worse than sampled residual, >=3/4 world wins,
positive mean gain at both correlations, NMSE <=1.10 times unchanged,
pair FPR increase <=.05, and feasible development selection. Immediate
results are primary; continuation is a matched secondary diagnostic
with the same gate. No exact-inference result or comparison of optimizer
superiority follows from this greedy-only intervention.

## Development

| Optimizer | Retained residual fraction | Clusters | Mean ablation gain | NMSE ratio |
|---|---:|---:|---:|---:|
| AdamW | .50 | 16 | -.001319 | .929408 |
| Native | .25 | 16 | .000271 | .934560 |

All four candidate settings for each optimizer were feasible under
the reconstruction and FPR constraints; none produced a meaningful
development causal gain. Selected settings were frozen using a
read-only complete development receipt before confirmation.

## Confirmation results

Mean across eight cells per optimizer, four independent world clusters.
Each pair is immediate insertion / after 64 continuation updates.

| Optimizer | Arm | NMSE now | NMSE later | Rare ablation now | Rare ablation later |
|---|---|---:|---:|---:|---:|
| AdamW | unchanged | .037376 | .036815 | .949419 | .953066 |
| AdamW | random | .036701 | .036993 | .948193 | .928998 |
| AdamW | sampled residual | .036534 | .035886 | .948425 | .931610 |
| AdamW | clustered residual | .034082 | .031678 | .924492 | .867332 |
| AdamW | planted | .035504 | .036441 | .433996 | .632724 |
| Native | unchanged | .039449 | .036913 | .960599 | .950608 |
| Native | random | .038984 | .036339 | .959871 | .953906 |
| Native | sampled residual | .038796 | .034933 | .958753 | .939446 |
| Native | clustered residual | .035701 | .027762 | .959714 | .958954 |
| Native | planted | .038148 | .038857 | .401018 | .936135 |

| Optimizer/stage | Gain vs unchanged | Gain vs random | Gain vs sampled | World wins | NMSE ratio | Pair FPR change | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| AdamW immediate | .024927 | .023701 | .023933 | 4/4 | .911860 | -.003233 | FAIL |
| AdamW continued | .085734 | .061665 | .064278 | 4/4 | .860463 | .045406 | FAIL |
| Native immediate | .000885 | .000157 | -.000962 | 2/4 | .904990 | -.001993 | FAIL |
| Native continued | -.008346 | -.005048 | -.019509 | 1/4 | .752096 | -.027710 | FAIL |

AdamW correlation-specific gains are .048610/.001243 immediately
and .123765/.047703 after continuation (.6/.9). Native gains are
-.000100/.001869 immediately and -.000475/-.016218 after continuation.
Clustering therefore repairs aggregate reconstruction but misses the
causal advancement gate. AdamW has a modest, consistent secondary
causal signal after continuation; both gain thresholds remain unmet.

## Acquisition diagnosis

| Optimizer | Pool rare prevalence | Filtered rare prevalence | Mean picked-cluster rare fraction | Mean picked cluster size |
|---|---:|---:|---:|---:|
| AdamW | .019043 | .037552 | .042730 | 485.875 |
| Native | .019043 | .064606 | .010016 | 382.125 |

The selected-cluster rare fraction is an unweighted mean over picked
clusters. In native Muon, high residual energy enriches the filtered
candidate set, but the cluster ranking preferentially allocates the
two slots to directions with lower rare prevalence than the original
pool. This is consistent with selecting recurring nuisance residuals.
AdamW mean residual-scoring time .134993 s, cluster selection .017442 s;
native .143018 s and .009925 s under the observed four-worker CPU load.
Times exclude generation, training, and evaluation.

## Planted direction retention

| Optimizer | Stage | Planted cone3 error | Planted pair recall | Planted ablation error | Fixed-slot ablation error |
|---|---|---:|---:|---:|---:|
| AdamW | immediate | .000000 | .822266 | .433996 | .433996 |
| AdamW | continued | .245629 | .705078 | .632724 | .624004 |
| Native | immediate | .000000 | .839844 | .401018 | .401018 |
| Native | continued | .429452 | .253418 | .936135 | .998023 |

The pure greedy inference procedure leaves substantial error even with
the planted atoms present. The much lower 03E exhaustive result cannot
be compared directly as if inference were unchanged. Within 03F,
however, the inference procedure is fixed and exact cone coverage
independently shows drift after continuation. Both planted controls
lose rare-direction coverage; native Muon nearly loses the entire
fixed-slot causal contribution. The optimizer-specific behavior may
depend on encoder/decoder initialization, LR, orthogonalized momentum,
zeroed optimizer state, or the continuation distribution. No isolation
of those mechanisms or broad ranking claim is supported.

## Next compute: SAE-MUON-03G

Pause further discovery tuning until retention is understood. On new
worlds, start from identical planted insertions and cross decoder-only
freezing of the two new columns, full encoder/decoder/bias slot freezing,
and unrestricted continuation with a matched lower slot learning rate.
Keep the remaining parameters and all examples matched, and add an
unchanged baseline with an optimizer state reset. Track exact cone
coverage, per-slot direction cosine, support recall, FPR and actual
ablation under the same greedy inference at 0, 8, 16, 32 and 64 updates;
use a bounded exhaustive sparse decoder on final panels to audit the
inference gap. Include matched optimizer-independent retention controls
and account for reconstruction tradeoffs. The planted directions remain
a privileged diagnostic. Advance an unlabeled atom-birth method only
after the retention and acquisition mechanisms are independently tested.

## Verification and limitations

19 isolated pytest tests pass (15 inherited, four new), Python compilation
passes. Direct Git checkout fails with Could not resolve host: github.com;
full repository pytest unrun. Ruff unavailable (No module named ruff).
No second full replay or independent replication. No real layer-23
activations, original March code, production checkpoints, or accelerator
execution. The experiment is restricted to four confirmation worlds,
one fit initialization per world, two correlations, and one low-frequency
regime. No generated run files or model weights committed.
