# SAE-MUON-03C — rare-feature observability and matched sampling

## Decision

Both sampling advancement gates fail. The true-dictionary decoder nearly
perfectly recovers the rare supports, so the missing rare features in this
synthetic experiment are not explained by observation ambiguity under the
known-dictionary assumption. Label-informed enrichment greatly improves
learned rare-feature ablation, especially at correlation 0.6. AdamW exceeds
the false-positive budget; native Muon exceeds the reconstruction budget.
Do not promote either sampler or infer optimizer superiority. Next isolate
support specificity for highly correlated features and replace privileged
sampling labels with a deployable unlabeled acquisition rule.

## Pins and execution

Canonical DataGoblin PR #318, parent c7b905552c408d4fec869966d4b4e004329e1625.
Tested source Git blobs:
- sae_muon03b.py cdbbb7cb95ef8bb111ac1047e253b2d6029c5b5c
- sae_muon03c.py d6e05ccd2f7f41b0d7797796a3d2afafecaf66b7
- test_sae_muon03c.py cd37f28e828f3912addfbdbaccd5f3c29dff34b2

The local 03B dependency was recovered from the preceding experiment
workspace and its Git blob matched the remote pin. CPU PyTorch 2.10.0+cpu,
SciPy 1.17.0, deterministic algorithms, one thread per worker. Code and
gate frozen locally before the run; no independent preregistration.
Four parallel workers with 160-second timeout each; all four complete
24-row inventories, empty stderr. Aggregate raw receipt SHA256:
a6dcbf49a010317892325706e69b3aa9a935c2f05826dc87aa8ec75a3c839f74.
Raw JSONL stays outside Git. No real activation, GPU/TPU or checkpoint access.

From this directory with a fresh existing external RECEIPT_DIR:

    for w in 8501 8510 8521 8530; do
      timeout 160s python sae_muon03c.py --world "$w" > "$RECEIPT_DIR/$w.jsonl" 2> "$RECEIPT_DIR/$w.err"
    done
    cat "$RECEIPT_DIR"/8501.jsonl "$RECEIPT_DIR"/8510.jsonl "$RECEIPT_DIR"/8521.jsonl "$RECEIPT_DIR"/8530.jsonl > "$RECEIPT_DIR/all.jsonl"
    python sae_muon03c.py --summary "$RECEIPT_DIR/all.jsonl"
    python -m pytest -q test_sae_muon03b.py test_sae_muon03c.py

## Design

Four new worlds (two odd/two even), explicitly crossed with two rare-to-common
neighbor cosines (0.6,0.9) and two rare support sampling weights (0.032,0.16).
The same dictionary realization is reused across correlations except the two
target atoms 34 and 35, which are correlated with common atoms 0 and 1.
All 16 conditions use D=24, K=36 planted atoms, H=72 SAE latents, true and
SAE TopK=3, positive amplitudes in [0.4,2.0], Gaussian noise std .03.
Support weights of other atoms unchanged. One fresh initialization per world,
held fixed across conditions, sampling modes and optimizers. This is a
paired exploratory screen; four worlds are the independent clusters.

Reuse the interior matrix LRs from 03B (AdamW .02, native BF16 Muon .03),
bias AdamW .003, 128 updates of 128 examples, normalized decoder, no decay,
same clipping and Muon momentum. No new LR sweep or optimizer advancement.
Natural sampler draws 16,384 examples from the specified distribution.
Enriched sampler replaces one quarter of those examples with fresh draws
conditioned on at least one rare feature being active; both arms share the
remaining 75% of examples and the same permutation. The privileged labels
are used only for sample selection, never SAE loss. Rejection sampling has
unaccounted data-generation/selection cost; matched *training* budget does
not imply matched acquisition cost.

Each condition has a separate natural evaluation set of 1024 draws and
a separate rare-active conditional set of 512 draws. Both use independent
RNG streams and are shared across all arms. Natural set measures NMSE
and per-feature support recall, precision, FPR. Rare-conditioned set
measures individual target support recall, relative vector ablation
error, normalized downstream readout error, signed mean effect ratio
and relative amplitude absolute error on active target coordinates.
One-to-one signed decoder alignment to planted atoms uses no evaluation
labels but is privileged ground truth. Readout is unit on the target
pair; in the overcomplete setting nuisance directions need not be null.
The effect ratio can hide cancellation and does not replace ablation error.

Known-support oracle estimates amplitudes by LS on the true support,
clipping negative results. True-dictionary enumeration oracle exhausts
the zero vector and all supports of sizes 1,2,3 (7806 nonempty supports:
36+630+7140 = 7806), solving FP64 unconstrained LS per support and accepting
nonnegative solutions; boundary optima are covered by smaller supports.
It chooses the lowest residual, without the true support or support prior.
It is a powerful known-dictionary reference, not an unsupervised dictionary
learner, and finite arithmetic precludes a formal exactness certificate.
Noiseless oracle and residual-vs-known-support tests pass.

64 SAE fits (16 conditions x 2 optimizers x 2 sampling modes), 8192
optimizer updates, 1,048,576 training-example presentations; all measured
SAE natural-set L0 exactly 3.0. 32 oracle condition/arm rows, 96 rows total.

Frozen per-optimizer gate: improvement in mean conditional ablation
error >=0.15 absolute; conditional recall gain >=0.20 absolute; positive
mean ablation gain in >=3/4 worlds; natural NMSE <=1.10 times baseline;
natural FPR increase <=0.05 absolute. Equal-weight means over 16 cells,
world-cluster signs descriptive. No grid retuning after evaluation.

## Results

Mean exposure (fraction of training examples with at least one rare atom):

| Rare weight | Natural | Enriched |
|---|---:|---:|
| .032 | .020111 | .265198 |
| .16 | .094589 | .320541 |

Mean metrics over the 16 paired conditions:

| Arm | NMSE | Conditional recall | Ablation error | Readout error | Effect ratio | Natural FPR | Natural precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW natural | .059910 | .301094 | .842940 | .751670 | .280590 | .033391 | .218676 |
| AdamW enriched | .063313 | .749523 | .539688 | .396568 | .785263 | .087533 | .298118 |
| Native natural | .060577 | .330887 | .842909 | .733935 | .335521 | .041294 | .244577 |
| Native enriched | .067754 | .533122 | .665802 | .544847 | .570843 | .054276 | .282047 |
| Known support | .003840 | 1.000000 | .028633 | .023505 | 1.000484 | .000000 | 1.000000 |
| Enumerated | .003840 | .999880 | .028834 | .023547 | 1.000442 | .000000 | 1.000000 |

Mean amplitude error: .756782, .381069, .736616, .546784, .023606,
.023648 in the same order. Mean natural-set recall: .288576, .741394,
.317225, .547809, 1, 1. The decoder oracle almost exactly matches
known-support amplitude recovery. It identifies rare targets even at
0.9 correlation, with mean ablation error below .034 in every cell.
This establishes observability in these finite synthetic conditions
given the dictionary; unknown-dictionary identifiability remains open.

Mean conditional ablation error by cell, four worlds:

| Cosine | Rare weight | AdamW natural | AdamW enriched | Muon natural | Muon enriched | Enumerated |
|---:|---:|---:|---:|---:|---:|---:|
| .6 | .032 | .9769 | .2898 | .9656 | .4871 | .0253 |
| .6 | .16 | .5607 | .2830 | .5467 | .4156 | .0255 |
| .9 | .032 | .9618 | .8565 | .9906 | .9626 | .0315 |
| .9 | .16 | .8723 | .7294 | .8687 | .7979 | .0331 |

Enrichment particularly helps at .6 and low frequency (AdamW recall .0921
to .9011, native .0731 to .7042). At .9/low frequency, AdamW recall rises
.1424 to .4691 while FPR rises .0338 to .1246; Muon recall remains about
.115. High correlation exposes a feature separation/specificity problem
even after the exposure intervention. It is not attributable to inability
of the planted-dictionary sparse decoder to separate the signals.

| Gate component | AdamW | Native Muon |
|---|---:|---:|
| World wins | 4/4 | 3/4 |
| Ablation improvement | .303251 | .177107 |
| Conditional recall gain | .448429 | .202235 |
| NMSE ratio | 1.056817 | 1.118485 |
| FPR increase | .054142 | .012982 |
| Gate | FAIL (FPR) | FAIL (NMSE) |

Both fail a registered constraint. The AdamW FPR excess is 0.4142 pp beyond
budget; native reconstruction degrades 11.85%, 1.85 pp beyond budget.
These are descriptive results, not evidence of general optimizer ranking.

## SAE-MUON-03D next compute

Separate exposure and assignment. On fresh worlds, test an unlabeled
residual-novelty sampler against the privileged enrichment oracle and
ordinary sampling, with identical processed examples and logged candidate
acquisition budget. At correlation .9, use residual subtraction and
nonnegative sparse re-encoding on a frozen learned decoder to distinguish
rare atoms from common neighbors. Audit rare recall, precision, amplitude
and inactive false interventions; include matched random sampling and a
fixed-dictionary oracle. Calibrate enrichment fraction on development
worlds only; freeze before fresh confirmation. Do not optimize on the
consumed 03C worlds or claim real layer-23 causal recovery.

## Verification and limitations

Local python -m pytest -q in isolated directory: 8 passed (4 inherited
03B + 4 new). py_compile passed. Full repo checkout blocked by GitHub DNS
(Could not resolve host: github.com); full repository pytest unrun.
Ruff unavailable (No module named ruff). No second full run, no independent
replication, no real-model intervention. Equal training examples do not
account for privileged candidate rejection cost. Original March activation
arrays remain unavailable. One fit per world, two frequency and correlation
levels; findings do not generalize automatically to real model activations.
