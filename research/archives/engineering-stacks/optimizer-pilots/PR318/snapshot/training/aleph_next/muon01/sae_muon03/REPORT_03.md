# SAE-MUON-03 — optimizer precision and causal sparse-dictionary recovery

## Scope and decision

The synthetic pilot supports further SAE-specific research on Muon, especially
the incumbent polynomial with FP32 normalization and FP16 iterations. It does
not establish that Prime-RL's default polynomial improves causal fidelity,
or that the original March SAE experiment is reproduced. The tuned Muon arms
all hit the upper LR boundary. Keep the production optimizer unchanged.

## March artifact recovery

Source paper: Patrick Dugan, *Late-Layer Feature Reweighting by an Alignment
Adapter: Improving SAE Quality with Muon*, 2026-03-08, published as
https://moralitylab.xyz/papers/Late_Layer_Feature_Reweighting_by_a_Constitutional_Adapter_An_Industrial_Sparse_Autoencoder_Analysis.pdf.

The repository's dated March summary identifies the original script as
`scripts/ml_reasoning_trace_sae.py` in the AICOO/MoralityLab/AICOO Windows
checkout, and a representative activation/run root under
`Research_Engine/Storyworld_LLM_Plays/qwen35-08b-const-overnight-sae-20260307-002128`.
See the pinned historical handoff:
https://github.com/MoralityLabAI/ConstitutionalAlignment/blob/f7b6f78971bf5dbb54bde2a86433b95d28d4896d/papers/const_align_storyworlds_research_summary_2026-03-08.md

The available repository search and file-library search recovered the paper
and summary, but not the original SAE source, optimizer bakeoff receipts or
activation arrays. The paper states that the large industrial capture arrays
were omitted. Original model/adapter/capture identity, optimizer arithmetic,
SAE dimensions/sparsity, normalization, split custody, and timing protocol
must be verified on the original operator workspace before historical
reproduction. Do not treat the synthetic incumbent as the March implementation.

## Provenance and execution

Parent f7b6f78971bf5dbb54bde2a86433b95d28d4896d.
December incumbent and precision work:
https://github.com/MoralityLabAI/DataGoblin/tree/f05efc0e7bf0eac68bd960c407430329fbdabe20/training/aleph_next/muon01
Prime-RL coefficient reference:
https://github.com/PrimeIntellect-ai/prime-rl/blob/0c846e03b025a65b3c9a62a439f547a48ecc938a/src/prime_rl/trainer/optim/muon.py
The pilot uses a standalone local polynomial implementation, not an imported
distributed Prime-RL optimizer. The tested source Git blob is
80178d3b5b02f39ca9b2bf45cbac459976900039; test blob
fbab70cbeea4933fffd14a3fa44a3d3fe3c9b363.

CPU PyTorch 2.10.0+cpu, one thread, deterministic algorithms. From a checkout
with torch, scipy and pytest installed, in this experiment directory:

    timeout 120s python probe.py --phase dev > "$RECEIPT_DIR/dev.json"
    chmod a-w "$RECEIPT_DIR/dev.json"
    timeout 120s python probe.py --phase confirm --dev-json "$RECEIPT_DIR/dev.json" > "$RECEIPT_DIR/confirm.json"
    python -m pytest -q test_probe.py
    python -m py_compile probe.py test_probe.py

Use an existing fresh external receipt directory. Actual receipt SHA256:
development 73e5fb67f44bd766d009a94b09d980adcffbd937c047f199df281d3c63ac8793;
confirmation 281b78ec7748167c81f3e0f950e2e89417e27bfb798052968af0b71b551fa3c6.
32 development fits, 30 confirmation fits. Each fit 128 steps x128 samples.
Total 7,936 updates, 1,015,808 training-example presentations. Measurements
at steps 40 and 128. No GPU, TPU, model weights or real activations accessed.
No independent preregistration or second full replay.

## Design and limitations

32-dimensional observations, 24 planted mildly correlated unit dictionary
atoms, three positive active planted features per sample, nonuniform support
frequencies, Gaussian noise, 48 SAE latents with positive TopK=3 encoding.
Random normalized decoder, initially transposed encoder, subsequently untied,
learned encoder bias. Normalize decoder columns after every step. Bias AdamW
LR fixed at .003. Matrix LR selected separately for AdamW, native BF16 Muon,
incumbent FP16 Muon and default FP16 Muon over the same four-point grid.
Common clipping, no weight decay, momentum .95 and Nesterov convention for
Muon; Muon matrix update factor .2*sqrt(max(shape)). RMS diagnostic matches
native magnitude on the same current gradient after momentum, with native LR.

Two development dictionaries and one initialization seed per dictionary.
Three fresh confirmation dictionaries with two initialization seeds each
(six panels, only three dictionary clusters; one initialization seed reused
from development). Train and evaluation draws have distinct RNG streams;
all arms share the exact same samples and initialization per panel. Select by
mean final development normalized reconstruction error; read-only dev receipt
before confirmation. No retuning on confirmation. Confirmation inventory
verified externally after execution. No independently registered advancement
thresholds; this is an exploratory screening experiment.

Match planted atoms to learned decoder atoms using a one-to-one signed cosine
Hungarian assignment, independent of evaluation samples. This privileged
ground-truth alignment is available only in the synthetic setting. Target
features are the first two planted atoms, which are relatively frequent.
Gold ablation removes their true contribution. Learned ablation removes
the corresponding SAE-coded contribution. Report normalized Frobenius error
on target-active samples and normalized absolute error in the change of a
fixed linear downstream readout. The readout has coefficient one on target
atoms and zero on other planted atoms, obtained from a pseudoinverse. A
matched-norm sham is a fixed direction from two other assigned atoms.
This tests a known synthetic counterfactual, not real-model token likelihood.
Subspace overlap is mean squared canonical cosine between target two-spans.
All-dictionary stability is signed cosine Hungarian matching between fit
seeds, including unused atoms. Dead fraction is zero activations on the
2048-example evaluation panel, not lifetime dead fraction. Because 48
learned latents represent 24 true atoms, ~50% dead can indicate successful
recovery rather than failure. Full dictionary stability is influenced by
unused atoms. Actual March dictionary dimensions and sparsity unknown.

## Results

Development final normalized MSE:

| Matrix LR | AdamW | Native BF16 | Incumbent FP16 | Default FP16 |
| ---: | ---: | ---: | ---: | ---: |
| .001 | .416350 | .643667 | .643748 | .631331 |
| .003 | .124717 | .476719 | .476801 | .444273 |
| .01 | .007273 | .101937 | .101936 | .076067 |
| .03 | .037021 | .008732 | .012432 | .008993 |

Freeze AdamW .01, all Muon .03 including RMS control. Muon boundary
selection prevents a calibrated superiority conclusion.

Confirmation mean (six world/seed panels):

| Arm | NMSE 40 | NMSE 128 | Ablation relative error 128 | Readout relative error 128 | Dead fraction 128 | Matched atom cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AdamW | .199084 | .016180 | .119320 | .057208 | .458333 | .980514 |
| Native BF16 | .182314 | .010380 | .056821 | .033664 | .479167 | .993122 |
| Incumbent FP16 | .181499 | .009850 | .054175 | .032747 | .486111 | .993028 |
| Default FP16 | .155953 | .010860 | .082669 | .044321 | .489583 | .994274 |
| RMS-matched default | .173393 | .010184 | .058377 | .033366 | .468750 | .994288 |

Mean measured L0=3.0 in every final arm. Mean target-active count 1125 per
2048-example panel (1114,1120,1141 across worlds). Incumbent FP16 relative to
AdamW: 39.12% lower NMSE, 54.60% lower ablation error. Relative to native
BF16: 5.11% lower NMSE (5/6 wins), 4.66% lower ablation error (4/6 wins),
2.72% lower readout error (2/6 wins). Default FP16 has the best 40-step
reconstruction error but higher final ablation error than native (only 1/6
wins). Matching magnitude largely removes that difference; matched default
final ablation error is 2.74% higher than native, 3/6 wins. These are
descriptive comparisons, not independent inferential samples.

| Arm | Target span overlap | Learned/gold effect ratio | Sham/gold effect ratio | All-atom cross-seed stability |
| --- | ---: | ---: | ---: | ---: |
| AdamW | .999257 | .966911 | -.000076 | .697245 |
| Native BF16 | .998617 | .996757 | .000236 | .646840 |
| Incumbent FP16 | .998619 | .993623 | .000045 | .652577 |
| Default FP16 | .998216 | .980614 | .002765 | .652955 |
| RMS-matched default | .998359 | 1.003219 | .003024 | .658239 |

Near-ceiling target span overlap shows that geometric direction matching
alone misses differences in activation amplitudes. Full-dictionary stability
and dead-fraction results do not reproduce the historical dead-latent claim.
This planted undercomplete ground-truth dictionary is easier than a natural
model residual stream. Do not extrapolate to layer 23.

## Next compute action

SAE-MUON-03B: extend the development LR grid above .03 until each arm has
an interior optimum, use fresh dictionary worlds and initialization seeds,
then freeze before opening new confirmation worlds. Add genuinely
overcomplete and highly correlated ground-truth dictionaries, rare causal
features, multiple target/control pairs, and cross-seed stability restricted
to active or matched atoms. Include amplitude-sensitive readout metrics,
actual momentum singular spectra, and equal training-example counts.
Do not select on the consumed confirmation panel.

On the original Windows machine, recover the exact March script and artifact
manifest, hash them locally, reproduce the original AdamW/Muon comparison,
and run a separately approved layer-23 activation-based bakeoff. Preserve
prompt/world splits and the fixed-base dictionary for base-versus-adapter
drift. Align fresh dictionaries by activation correlation and decoder
geometry using only development data. Freeze causal target and controls,
intervention site, coefficient grid and metric before evaluating held-out
prompts/worlds. Test authored-target likelihood and downstream verifier
scores separately; measure feature selectivity and matched sparsity.
No production or paper claim promoted by the synthetic pilot.

## Verification

4/4 isolated pytest passed (zero/RMS contract, analytical counterfactual
readout, selection/inventory, finite fit and sparsity); py_compile passed.
Full checkout blocked by direct Git DNS failure; full repository tests
unrun, Ruff unavailable. No real-model causal steering, original March
reproduction, accelerator throughput or exact upstream compiled parity.
