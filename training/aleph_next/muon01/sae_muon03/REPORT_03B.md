# SAE-MUON-03B — correlated overcomplete dictionaries and rare causal features

## Decision

Keep production optimizer unchanged. The default FP16 polynomial is an exploratory
common-feature causal-recovery candidate; its rare-feature results fail to recover
the planted effect. AdamW has the best mean reconstruction at matched sparsity.
No general optimizer superiority or real-model layer-23 result follows. Prioritize
rare-feature observability, allocation and support recovery over additional
polynomial-only sweeps.

## Repository transfer

DataGoblin is the canonical home of the optimizer campaign. This branch is
stacked on DataGoblin PR #317 at f05efc0e7bf0eac68bd960c407430329fbdabe20.
The previous SAE-MUON-03 report and implementation were copied from
ConstitutionalAlignment PR #3, commit 897a5768c60e7f94778c0b9d9b7ad35b708df91d,
under experiments/sae_muon03. The original implementation and report are
byte-identical as sae_muon03_probe.py and REPORT_03.md; the legacy test
was renamed to test_sae_muon03_legacy.py and its import adjusted to match.
Historical report commands refer to the original filenames; use the new names
for reproduction in DataGoblin. This is an archival transfer, not a new
historical replay. The original March script and real activation arrays
remain unavailable in this runtime. See REPORT_03.md for operator recovery
instructions and the link to the March historical handoff.

## Design

Fresh synthetic dictionaries, D=24, K=36 true atoms, H=72 learned atoms,
three positive planted features per example. Four selected true atoms are
correlated with frequent neighbors; in particular rare atoms 34,35 have
cosine 0.75 with common atoms 0,1 respectively. The implementation can also
generate cosine 0.60 on even world seeds, but all seven selected seeds are
odd: this run covers only the 0.75 correlation regime. Nonuniform support
weights log-spaced from 1 to 10^-1.5; amplitudes uniform 0.4 to 2.0,
Gaussian noise std 0.03. Positive TopK=3 encoder, untied weights, decoder
columns normalized after each step. Same data, model initialization, and
128 updates with batch size 128 for all arms in a panel. AdamW bias LR
fixed at .003, common clipping, zero decay. Muon uses the December
incumbent and the independently implemented Prime-RL default polynomial.
The RMS control rescales the default direction to native RMS on the
current Nesterov input and uses native's LR. Trajectories differ.

Three fresh development dictionaries, one initialization each, seven matrix
LRs per optimizer (.003,.01,.02,.03,.06,.1,.18), four independently
tuned arms. Choose minimum mean final development normalized MSE; ties
favor smaller LR. Freeze selection before evaluation on four distinct
confirmation dictionaries with two fresh fit seeds each. Each fit uses
16,384 training draws and 4,096 distinct evaluation draws from separate
RNG streams. All final measured L0 = 3.0. Development receipt made read-only
before confirmation. The code and design are exploratory, without an
external preregistration or a prospective causal-recovery advancement gate.

Match planted atoms to distinct learned decoder atoms using signed cosine
Hungarian assignment. This privileged oracle is available only on synthetic
data. For each target pair (common 0,1; rare 34,35), compare learned SAE
ablation to the known removed contribution. A fixed target-specific readout
has unit response to both true target directions; because the planted
dictionary is overcomplete, it need not annihilate nuisance atoms.
Report relative vector ablation error on target-active samples, normalized
absolute downstream error, effect ratio, inactive-sample false ablation,
and matched-norm nuisance-direction sham. The mean signed sham effect can
cancel and is descriptive, not a complete null calibration.
Matched-atom cross-seed stability compares decoder vectors assigned to the
same planted atoms, excluding unmatched extra latents. Spectral diagnostics
sample actual Nesterov vectors at steps 1,64,128 for encoder and decoder.
Stable rank is squared Frobenius norm / squared spectral norm; numerical
rank fraction counts singular values > 1e-3 of the largest. RMS measures
pre-decoder-renormalization direction updates.

## Reproduction

CPU PyTorch 2.10.0+cpu, SciPy 1.17.0; deterministic algorithms and one
Torch thread per worker. No GPU/TPU, real activations, production checkpoints
or generated run files committed. Source blob cdbbb7cb95ef8bb111ac1047e253b2d6029c5b5c;
test blob ca00a02ad039f6a40e177e24f8070494f0214142.
Coefficient provenance: Prime-RL v0.12.0, commit
0c846e03b025a65b3c9a62a439f547a48ecc938a; December comparison in PR #317.

From the directory containing this report, with an existing fresh external
RECEIPT_DIR:

    for w in 7103 7207 7309; do
      timeout 90s python sae_muon03b.py --phase dev --world "$w" > "$RECEIPT_DIR/dev_$w.jsonl"
    done
    cat "$RECEIPT_DIR"/dev_7103.jsonl "$RECEIPT_DIR"/dev_7207.jsonl "$RECEIPT_DIR"/dev_7309.jsonl > "$RECEIPT_DIR/dev_all.jsonl"
    chmod a-w "$RECEIPT_DIR/dev_all.jsonl"
    python sae_muon03b.py --phase select --dev-rows "$RECEIPT_DIR/dev_all.jsonl"
    for w in 7411 7517 7603 7723; do
      timeout 90s python sae_muon03b.py --phase confirm --world "$w" --dev-rows "$RECEIPT_DIR/dev_all.jsonl" > "$RECEIPT_DIR/conf_$w.jsonl" 2> "$RECEIPT_DIR/conf_$w.stability"
    done
    cat "$RECEIPT_DIR"/conf_7411.jsonl "$RECEIPT_DIR"/conf_7517.jsonl "$RECEIPT_DIR"/conf_7603.jsonl "$RECEIPT_DIR"/conf_7723.jsonl > "$RECEIPT_DIR/conf_all.jsonl"
    python sae_muon03b.py --phase summarize --dev-rows "$RECEIPT_DIR/dev_all.jsonl" --confirm-rows "$RECEIPT_DIR/conf_all.jsonl"
    python -m pytest -q test_sae_muon03b.py

The observed run used parallel independent one-thread processes, 90-second
timeouts per worker. All inventories complete (84 dev, 40 confirm); 15,872
updates, 2,031,616 training-example presentations. Receipt SHA256:
dev_all 71e43814237626d2154cc01bd86a91725471c90c08fd1943c99cc7cb7750a1ca;
conf_all 83026634dd2f6b3b96b04b9517a42128a2e1af69a084977f683ff785afa7e612.
Raw receipts remain external as required by AGENTS.md. No independent full
replay.

## Results

Mean development NMSE:

| Matrix LR | AdamW | Native | Inc FP16 | Default FP16 |
|---:|---:|---:|---:|---:|
| .003 | .211052 | .366255 | .366372 | .348328 |
| .01 | .095125 | .157643 | .157806 | .147027 |
| .02 | .071724 | .086569 | .092279 | .086094 |
| .03 | .073926 | .075082 | .071711 | .070975 |
| .06 | .087837 | .085198 | .080589 | .086209 |
| .1 | .131704 | .118344 | .117767 | .120943 |
| .18 | .239116 | .194972 | .197762 | .220289 |

Frozen AdamW .02; all Muon arms .03. All optima interior.

Mean confirmation metrics (8 panels; 4 dictionary clusters):

| Arm | NMSE | Common ablation error | Rare ablation error | Common readout error | Rare readout error |
|---|---:|---:|---:|---:|---:|
| AdamW | .062136 | .275097 | .992635 | .182395 | .966701 |
| Native | .063731 | .328417 | .972314 | .223193 | .910563 |
| Inc FP16 | .066400 | .264733 | .994659 | .172716 | .952311 |
| Default FP16 | .066446 | .191412 | .997438 | .107610 | .996100 |
| RMS-matched default | .069717 | .201588 | .999685 | .117408 | .999619 |

| Arm | Common effect ratio | Rare effect ratio | Rare inactive false ablation | All matched stability | Rare matched stability |
|---|---:|---:|---:|---:|---:|
| AdamW | .906006 | .037917 | .468511 | .886607 | .360990 |
| Native | .848934 | .115608 | .876052 | .840298 | .363763 |
| Inc FP16 | .911977 | .070892 | .524532 | .843051 | .371512 |
| Default FP16 | .978128 | .003900 | .032950 | .828487 | .312314 |
| RMS-matched default | .964914 | .000381 | .036035 | .827673 | .270781 |

Mean target-active sample counts per 4096-example confirmation draw:
common 1935.5, rare 91. Common target span overlap ranges .9335-.9955;
rare .3357-.4384. Low rare false-ablation in default arms accompanies
near-zero recovered true effect, consistent with feature absence rather
than reliable selectivity. Mean dead fractions are .3715,.3924,.3889,
.3785,.3941 in the same order; dead count on this evaluation set does
not establish lifetime feature death.

Default FP16 reduces common vector ablation error by 41.7% vs native,
wins 5/8 panels and 3/4 dictionary cluster means. The same-input RMS
control reduces mean error by 38.6%, but wins only 4/8 panels and 2/4
world means. AdamW reconstruction wins 5/8 panels and 3/4 world means
against native. No arm has good rare-effect recovery. Report descriptive
means, not eight independent inferential replicates. A broad SAE
optimizer advantage is unsupported.

The 192 confirmation Nesterov spectral diagnostics show mean stable rank
3.170 native, 3.204 inc FP16, 3.276 default FP16, 3.426 RMS matched;
all sampled rank fractions above relative threshold 1e-3 are 1.0.
Gradients have concentrated spectra yet are full numerical rank under
this threshold. Do not equate low stable rank with exact rank deficiency.
Mean pre-normalization direction update RMS .005427, .005433, .005998,
.005446 respectively. Matched arm is near native aggregate RMS despite
different trajectories; each current-gradient match checked in FP32.

## Next action: SAE-MUON-03C

Measure rare-feature observability before training another full optimizer
grid. Use a new balanced set of odd/even dictionary seeds, sweep true
frequency and neighbor correlation independently, and add an oracle
support decoder or constrained sparse recovery baseline to bound attainable
recovery. At fixed TopK, compare ordinary sampling to inverse-frequency
or residual-prioritized sampling with equal processed examples, and audit
rare support recall, precision, amplitude and ablation specificity separately.
Separate data-availability failures from optimizer effects. Freeze
intervention metrics before new confirmation; retain a tuned AdamW and
native Muon control. This is synthetic work; real March activation recovery
and replay still gate the layer-23 claim.

## Verification and limitations

4 new isolated pytest tests PASS and Python compilation PASS. Direct Git
access failed with Could not resolve host: github.com, so full repository
pytest is unrun. Ruff unavailable (No module named ruff). The legacy
transferred source was not re-executed in this turn. No real-model steering,
accelerator throughput, exact upstream compiled parity, or generalization
beyond these four confirmation dictionaries and this correlation regime.
