# GOBLIN GENESIS 05 and 09

## GEN-05: fixed specialist population

Four independent rank-8 adapters start from the same Inky base and
initialization seed. The training tasks use the exact procedural generators
in GEN-06 with disjoint index ranges. At the default size each arm gets
16 training rows, balanced across short and medium lengths.

| Arm | Training mixture | Targets |
|---|---|---|
| affine | 16 modular affine compositions | Answer |
| pointer | 16 pointer walks | Answer |
| mixed | 8 affine, 8 pointer | Answer |
| mixed_certificate | Same 16 mixed roots | Answer and complete state certificate |

All arms match optimizer steps, rank, learning rate, and row count.
Certificate and direct-answer targets have different token counts. The
mixed pair shares identical prompts and roots. Specialization comparisons
use different training roots and domains as intended.

Evaluate all four adapters and the frozen base on two disjoint panels.
Calibration uses short/medium tasks; the transfer panel uses medium/long
tasks. Each contains 16 independent roots at default settings, eight per
family. Long roots never enter any training arm. All members run with
effort 0.1 and a 512-token completion cap.

Report paired accuracy by family and length, parse reliability, input and
generated token counts, immutable dataset digests and training lineage.
A descriptive Pareto front uses accuracy in each family/length cell
and negative mean output tokens. Non-dominance is a property of the
observed sample, not evidence of a statistically significant advantage.
No winner is promoted, merged, reproduced, or granted additional
capabilities. This is a fixed first-generation specialist comparison,
not an evolutionary optimization result.

Default budget: four fits, eight optimizer steps total, four short-lived
sampler snapshots, 160 sampling calls.

## GEN-09: paired recurrent activation analysis

The offline analysis accepts a narrow JSON capture schema. Actual
activation capture and adapter export/application must be implemented or
qualified on the operator's local model runtime; the hosted sampling API
is not assumed to expose activations. See the existing
[LOOPSCOPE-05 study](https://github.com/MoralityLabAI/LoopedTransformers/tree/f86175f6a31c4d64f86f773df8e5cd78b70e5684/mechinterp/loopscope05)
for relevant distinctions between native recurrent updates and causal
interventions. This module never loads model weights or executes an
upstream script.

One input file is a base capture, another is an adapted capture.
Use identical teacher-forced prompts, token positions, physical layer,
pass boundaries, tokenizer, numerical settings and capture code.
A capture must carry:

* schema: genesis09.trace.v1
* kind: fixture or operator_capture
* base_sha256, tokenizer_sha256, capture_code_sha256, execution_config_sha256:
  lowercase 64-character SHA-256 strings for exact input identities.
* adapter_sha256: null for the base; a hash of the actual applied
  adapter for the adapted model.
* layer: nonnegative physical layer number.
* probe: post_recurrent_block_residual.
* rows: 4..256 independent roots; each row has root, prompt_sha256
  (64-character SHA-256 strings), token_index (zero-based), and states
  (2..8 ordered lists of residual features, each of width 2..8192).

Use the same configuration digest for both captures, covering all
settings except the explicitly identified adapter. The capture code
must record the same physical recurrent-block boundary on every pass.
The analyzer rejects unequal root/prompt/position identities, metadata,
shape, duplicate roots, ragged/nonfinite features, and degenerate norms.
File size is limited to 64 MiB per trace. It matches rows by identity
rather than input order.

At each pass report relative adapter drift, linear CKA across roots
(centered Gram matrices), and, after pass one, mean relative update
norm for base and adapter. The paired change uses a deterministic
1,000-replicate percentile bootstrap across independent roots. The small
fixture is a known constructed example; its measurements are not model
evidence. The output includes source file hashes, capture identities,
capture kind, and causal_claim=false. Operator metadata and hashes
are not provider attestation; root independence and actual capture
provenance require human review.

Reduced step norm does not establish contraction, convergence to a
fixed point, latent reasoning migration, or a causal explanation of
behavioral improvement. Subsequent controlled work should compare
matched correct/error strata and use independently registered
activation interventions and equal-dose shams. Capture actual base
and adapter traces on the same local runtime before interpreting results.

## Commands

```powershell
python -m pytest tests/test_genesis05_09.py
python -m Agonist.genesis05 fixture
python -m Agonist.genesis09 fixture
```

After provider qualification and explicit storage-charge approval:

```powershell
python -m Agonist.genesis05 population --live --accept-storage-charges --out runs/genesis05-population
```

After locally obtaining matched operator captures:

```powershell
python -m Agonist.genesis09 analyze --base runs/local/base-trace.json --adapted runs/local/adapter-trace.json --out runs/local/genesis09-analysis.json
```

There is no live capture in this module and no synthetic substitution
for absent real traces.
