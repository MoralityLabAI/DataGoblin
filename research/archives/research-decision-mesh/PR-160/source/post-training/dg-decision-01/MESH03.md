# DG-MESH-03: certificate-guided inference economics and real-model follow-up

## Evidence ledger

The MESH-02 original receipts are preserved. The new MESH-03 results are
procedural exact-verifier experiments, not inference from trained weights.
The 16–256-action menus are not passed into the existing five-label LM runner.

| Artifact | Evidence |
|---|---|
| mesh03.mjs + results/mesh03_scaled.json | 1,800 held-out target menus; exact fallback and zero invalid accepted certificates |
| mesh03_economics.mjs + results/mesh03_economics.json | independent root sets; pre-compilation policy chosen using training/development only |
| mesh03_timing.mjs | measured paired JS timing harness; independent diagnostic, not a token/sec claim |
| mesh03_train_sample.jsonl | 48 exact procedural train-only examples, no dev/confirmation examples |
| mesh03_bpd.py | reference-engine exact-column-basis feature capture and offline ablation; real capture pending |
| mesh03_triad.py | third GGUF specialist and same-residency homogeneous controls; real qualification pending |
| mesh03_live.py | local hash-pinned real-model campaign driver; requires staged model files |

## CPU procedural reproduction

From post-training/dg-decision-01 (Node 18+; no npm dependencies):

    node mesh03.mjs scaled.json train_sample.jsonl
    node mesh03_economics.mjs economics.json
    node mesh03_timing.mjs timing.json

To export all 2,160 training target examples:

    node mesh03.mjs full_report.json train_full.jsonl --full

All files are created exclusively. Do not overwrite a frozen receipt. The
training examples are finite-menu exact-solver labels, not natural-language
chain-of-thought or native Lean/Storyworld traces.

## Certificate and accounting boundary

A verified source optimum can omit target challengers whose lower objective
gap over the public parameter box is nonnegative. Reuse requires the same
precompiled candidate set and compatible feasibility guard. Remaining
challengers are evaluated exactly; a failed certificate falls back to a full
solver and retains previously evaluated scores. Source roots with changed
guards and out-of-box parameters are retained. An independently solved target
checks every resulting decision.

Scheduling uses a restricted menu of seven-job permutations, exact weighted
completion cost up to its common diagonal term, and a conservative product
box. This is not a claim about beating an unrestricted Smith-rule scheduler.
The proof-repair family is finite Boolean expression equivalence with exact
16-valuation truth tables and edit cost. Storyworld is a procedural resource
and payoff environment with eight-action plans; it is not the upstream game.

The operation proxy charges feasibility probes, modeled objective work,
guard checks and bound compilation. It does not price real model calls, map
allocation, sorting, or every CPU instruction. Common menu preparation and
the previously solved source are excluded from both arms. The timing harness
uses identical precompiled menus, alternates execution order, and charges
measured certificate compilation. It is a separate diagnostic with a warmup
and three disjoint seed trials. It excludes the offline controller fit.

On the original 1,800 targets, unconditional reuse including compilation
increases total modeled work. The independently trained pre-compilation
gate is the relevant follow-up: it selects by public family, menu size, and
expected horizon before reading target outcomes or paying construction costs.
At twelve reuses: 1,749,392 direct work units vs 1,381,292 pre-gated, with
101,678 compilation units included. At 64 reuses, the gated schedule subset
still incurs a small regression; promotion requires a separate prospective
check and measured timing.

## Real checkpoint campaign

Create an untracked local manifest with actual absolute paths and SHA-256
digests. Example shape (replace every placeholder):

    {
      "server": {"path": "/local/llama-server", "sha256": "ACTUAL_SHA256"},
      "liquid": {"path": "/local/liquid.gguf", "sha256": "ACTUAL_SHA256"},
      "tokenizer": {"path": "/local/tokenizer.json", "sha256": "ACTUAL_SHA256"},
      "engine_root": "/local/pinned/DataGoblin-engine",
      "checkpoints": [
        {"id": "step1179", "path": "/local/native/model.safetensors",
         "sha256": "ACTUAL_SHA256"}
      ],
      "basis_checkpoint": "step1179",
      "triad_checkpoint": "step1179",
      "third": {"id": "EXPLICIT_MODEL_ID", "path": "/local/third.gguf",
                "sha256": "ACTUAL_SHA256"}
    }

Use the pinned native engine described in MESH02.md and the real-model CI
workflow. Stage the native FP32 exports for each desired checkpoint; no
weights are implicitly downloaded. Run in the qualified WSL environment:

    python mesh03_live.py --manifest /local/mesh03.json --out /local/mesh03-run --stage all

Or select dyad, basis, or triad. Each output directory must be new. Each
checkpoint gets the 88 train/development roots, a frozen policy manifest,
then 352 fresh confirmation roots and score receipts. Dyad qualification
checks determinism and sampled combined process-tree RSS. The reference
capture and Liquid collection run separately to limit residency. The
reference feature test uses separate disjoint roots and BF16 weights:
all control arms share the instrumented call cost, and the feature overhead
is reported separately. No native-Q4 speedup or learned-BPD-gate claim is
made. The export of bounded module vectors can feed BPD v3's source-only
basis scorer; genuine trained pass-tied causal gates and native-Q4 traces
remain separate follow-up work.

The third-model tournament uses an actual supplied GGUF with its own
llama.cpp server, simultaneous DG/liquid/third residency, two DG threads and
one thread per server, and stops on observed cap violations. The guard is
sampled RSS rather than an OS-enforced hard allocation limit. The third
candidate has to pass this test; no claim that the full-size Bonsai or Inkling
fits under six GiB. A single selected third model is compared against
homogeneous three-call controls, not a hyperparameter sweep over confirmation.
The third specialist's conditional joint-failure repair rate is diagnostic.

No live runs were executed from the GitHub-only editing session. Do not
publish mock results as empirical model outcomes. If the required local
weights, safetensors/torch/tokenizers, native kernel or model server are
unavailable, report blocked. Never upload the manifest, weights, or tokens.
