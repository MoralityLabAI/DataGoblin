# SAE-MUON-03E — sparse dictionary coverage and paired atom insertion

## Decision

The privileged planted-atom insertion passes the fixed-budget diagnostic gate
for both AdamW and native Muon. On these synthetic worlds, missing decoder
directions are a major bottleneck in rare-feature recovery. Exhaustive
inference alone gives little causal gain, and ablating the union of the best
three-atom approximations is nonspecific. The next experiment is unlabeled
directional discovery and atom recycling. No optimizer promotion or real
layer-23 claim follows from this diagnostic.

## Provenance and reproduction

DataGoblin draft PR #318; parent f2c230fe2bc66dc37a15a46550fbd21da1514bf6.
Local dependency blobs checked against the remote:
- sae_muon03b.py cdbbb7cb95ef8bb111ac1047e253b2d6029c5b5c
- sae_muon03c.py d6e05ccd2f7f41b0d7797796a3d2afafecaf66b7
- sae_muon03d.py 93dd360e1eae6d89fabd629290467509b9c74073

New tested blobs:
- sae_muon03e.py 548c03a851321659e6c861827efe81dc2cd08744
- test_sae_muon03e.py 65492d3cebd8bf7b44166335fa8e319a6d69b608

PyTorch 2.10.0+cpu, SciPy 1.17.0; one thread per worker, deterministic
algorithms. Four parallel workers with 220-second timeout per worker.
All 64 expected rows completed, empty stderr. Combined raw JSONL receipt
SHA256 a904c836f3458f726755baf7d809a20e1e16f3f619313223e4963883dde98166.
Raw receipts stay outside Git per AGENTS.md. Code and gate fixed locally
before execution; no independent preregistration or full second replay.

From this directory with a fresh existing external RECEIPT_DIR:

    for w in 8713 8720 8731 8740; do
      timeout 220s python sae_muon03e.py --world "$w" > "$RECEIPT_DIR/$w.jsonl" 2> "$RECEIPT_DIR/$w.err"
    done
    cat "$RECEIPT_DIR"/8713.jsonl "$RECEIPT_DIR"/8720.jsonl "$RECEIPT_DIR"/8731.jsonl "$RECEIPT_DIR"/8740.jsonl > "$RECEIPT_DIR/all.jsonl"
    python sae_muon03e.py --summary "$RECEIPT_DIR/all.jsonl"
    python -m pytest -q test_sae_muon03b.py test_sae_muon03c.py test_sae_muon03d.py test_sae_muon03e.py

## Design

Four fresh independent synthetic dictionary worlds, crossed with both
rare-neighbor correlations .6 and .9 and the two previously tuned
optimizers (AdamW matrix LR .02, native BF16 Muon .03, common bias .003).
Rare sampling weight fixed .032. D=24, 36 planted atoms, 72 SAE atoms,
positive TopK=3, decoder renormalized after each update, 128 steps of
128 natural examples. One fit per optimizer/world/correlation, hence 16
fits, 2048 updates and 262144 training-example presentations. Same model
initialization, data stream and natural calibration/test observations
across optimizer arms in a cell. Separate 2048-example calibration,
256-example natural evaluation and 128-example rare-conditioned panels.
One initialization per world and two correlations, not sixteen
independent replicates. No tuning on the new panels.

After training, select the two lowest-usage learned atoms on the natural
calibration panel, ties by index. Both selected slots have zero encoder
usage in all 16 cells, though this is not lifetime deadness. Freeze the
other 70 columns. Compare unchanged decoder, two random unit-vector
replacements, two exact planted rare-atom replacements, and the true
dictionary oracle. Random and planted arms replace precisely the same
slots; neither retrains the model. The planted arm uses privileged
knowledge of the missing feature directions and is a causal diagnostic,
not a deployable algorithm. The insertion comparison uses sparse
inference on all variants rather than the unchanged trained encoder.

Enumerate positive least squares on all supports of sizes 1,2,3 and the
zero code. For H=72 there are 62268 nonempty supports (72+2556+59640);
for K=36 there are 7806. FP64 Gram inverses, reject supports with
lambda_min <= 1e-10 lambda_max and count them; smaller supports cover
boundary solutions. No supports skipped in any observed dictionary.
The enumeration is exhaustive over the candidate supports in this
finite benchmark, not a formal exact-arithmetic certificate. FP32
code conversion introduces a small rounding floor. Check per-example
residual no worse than greedy pursuit on original dictionaries with
2e-5 absolute squared-error tolerance. No violation observed.

For each rare unit direction, compute minimum relative vector error
over positive codes with <=1,2,3 active atoms, using the same enumerator.
A union-of-supports intervention ablates all coordinates appearing in
the two best three-atom approximations (size five or six here). The
ordinary intervention instead ablates the one-to-one signed cosine
Hungarian assignments to the two rare atoms, rematched for each decoder.
Also record ablation on the fixed two replacement slots; this directly
matches planted and random controls. These labels/assignments are
privileged synthetic evaluation instruments, not discovery methods.
For rare-active conditional samples, compare the decoded ablation to
the true rare contribution in relative Frobenius norm and a fixed
target-specific downstream linear readout. For rare-inactive natural
samples, measure pair FPR (any positive activation of selected atoms)
and mean squared false ablation relative to mean true rare energy.
Pair recall is detection of any selected atom on a rare-active sample,
not per-atom recall. This differs from 03C/D per-feature rates.
Report a privileged paired counterfactual reconstruction diagnostic:
decode both x and x minus the gold contribution, then measure the
error of their reconstruction difference relative to gold. It measures
counterfactual reconstruction, not a standalone identified feature.

Frozen diagnostic gate: planted improves mean rare vector ablation
error by >=.15 absolute vs unchanged AND matched random insertion,
positive improvement on >=3/4 world means and both correlations,
natural NMSE <=1.10 times unchanged and pair FPR increase <=.05.
This gate applies to privileged insertion, not optimizer superiority.

## Results

Equal means across eight cells per optimizer (four world clusters).
True-dictionary oracle repeated for each optimizer, so identical
oracle results are not independent samples.

| Optimizer | Inference/dictionary | NMSE | Rare vector ablation error | Pair recall | Pair FPR |
|---|---|---:|---:|---:|---:|
| AdamW | trained encoder | .053051 | .966700 | .105469 | .033865 |
| AdamW | greedy pursuit | .023766 | .941284 | .249023 | .036347 |
| AdamW | exhaustive | .021929 | .932616 | .283203 | .035845 |
| AdamW | random insertion | .021938 | .932866 | .285156 | .035845 |
| AdamW | planted insertion | .020303 | .106455 | .981445 | .003482 |
| Native | trained encoder | .064553 | .971916 | .138672 | .073705 |
| Native | greedy pursuit | .035934 | .947791 | .254883 | .075674 |
| Native | exhaustive | .034803 | .942199 | .290039 | .075670 |
| Native | random insertion | .034875 | .946949 | .269531 | .076168 |
| Native | planted insertion | .033172 | .139007 | .971680 | .002984 |
| True dictionary | exhaustive | .003705 | .028733 | 1.000000 | .000000 |

Mean L0 is 3.0 in the exhaustive arms. Relative approximation error
of the unchanged dictionary on individual rare directions:

| Optimizer | <=1 | <=2 | <=3 |
|---|---:|---:|---:|
| AdamW | .559564 | .485806 | .432124 |
| Native | .596335 | .514000 | .455216 |

Random insertion leaves three-atom approximation error .429254/.464493;
planted insertion has zero one-atom error up to FP64 roundoff. The
unchanged dictionary's union-of-supports ablation yields error
.867536/.870922, pair recall .911133/.890625 and pair FPR
.492024/.504651 for AdamW/native. Improved recall accompanies a
large specificity loss. This does not rule out other context-dependent
or signed distributed codes outside this positive <=3 model.
The fixed-slot diagnostic yields planted ablation .106455/.139007
and random .999580/.999772 respectively; planted aligned atoms are
exactly the inserted slots in the observed cells.

The paired reconstruction-difference diagnostic has error
.536928/.567704 on original dictionaries, .537298/.570326 after
random insertion and .130394/.163333 after planted insertion.
Again, the counterfactual input uses known true contribution removal,
so it is a privileged diagnostic.

| Gate component | AdamW | Native |
|---|---:|---:|
| Absolute gain vs original | .826161 | .803192 |
| Absolute gain vs random | .826411 | .807942 |
| World wins | 4/4 | 4/4 |
| Gain at rho .6 | .796352 | .835417 |
| Gain at rho .9 | .855969 | .770968 |
| NMSE ratio vs original | .925869 | .953133 |
| Pair FPR change | -.032363 | -.072686 |
| Gate | PASS | PASS |

Original dictionary inference can recover some additional reconstruction
quality, but that does little to repair rare-feature ablation. Specific
insertion largely repairs it at unchanged latent and support budgets.
This is evidence for a missing-coverage mechanism in these planted
synthetic dictionaries; it does not establish general identifiability
or which algorithm can discover the correct atoms without labels.

## Next compute action — SAE-MUON-03F

Use new development and confirmation worlds. Freeze each trained decoder,
obtain residuals from the fixed-budget sparse pursuit on a bounded
unlabeled candidate pool, then test directional residual clustering
against two matched random unit-vector replacements, two sampled residual
directions, and the planted insertion ceiling. Recycle the same two
lowest-usage slots across arms. Keep the candidate pool, latent budget,
inference support limit and continuation budget matched. Compare
positive-cone approximation, causal ablation and natural pair FPR
after insertion, with a separate no-continuation and bounded
continuation control. Calibrate residual thresholds and cluster
selection only on development worlds; require at least .15 rare
ablation improvement vs unchanged and random, both correlation means
positive, >=3/4 independent world wins, NMSE ratio <=1.10 and FPR
increase <=.05 on fresh confirmation. Record clustering/selection
cost and actual rare exposure. Labels are excluded from discovery and
training except for the explicitly privileged ceiling.

## Verification and limitations

15 isolated pytest tests passed, including four new tests (orthogonal
oracle, dependent supports, unchanged columns in insertion, complete
inventory and FPR veto). Python compilation passed. Full checkout
unavailable: direct Git access fails with Could not resolve host:
github.com. Full repository pytest unrun; Ruff unavailable (No
module named ruff). No real activation or March layer-23 replication,
no GPU/TPU execution, no full independent replay. The natural panel
of 256 draws gives limited resolution for rare natural prevalence;
rare-conditional evaluation is 128 samples per cell. All claims
are restricted to these synthetic conditions. No generated runs,
credentials, protected data or weights committed.
