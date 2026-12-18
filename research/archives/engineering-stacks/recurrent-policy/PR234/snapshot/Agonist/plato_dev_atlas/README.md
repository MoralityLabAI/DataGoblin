# PLATO-DEV-01: Baby Goblin developmental geometry atlas

Status: executable offline cache analysis; synthetic fixture verified. No Baby Goblin checkpoint was loaded in this pilot. A probe result is not evidence of a causal patch.

## Reproduce fixture

    python Agonist/plato_dev_atlas/atlas.py --fixture-dir ./plato-fixture --out ./fixture-receipt.json

Dependencies: Python 3.9+ and NumPy. Set BLAS threads to one for a low-CPU run. Keep generated caches outside Git.

## Real checkpoint cache contract

Use an identical frozen, contamination-audited case set across all checkpoints. Generate cases with exact verifiers, stratifying by task family. Keep roots disjoint across calibration and test. For the first run, make a separate manifest per task family and capture site. Avoid case-label or completion leakage into the activation site.

The case NPZ has aligned 1D arrays case_id, root_id, split (cal or test), label (class ID). Each checkpoint NPZ contains case_id in exactly the same order and a finite 2D hidden array [case, feature]. No pickle. The manifest schema is plato-dev-atlas-v0, evidence_kind is checkpoint_cache, cases is an object with file and sha256, checkpoints is an ascending list with id, tokens (verified cumulative nonpadding tokens), file, sha256, weights_sha256, adapter_sha256, tokenizer_sha256, site. Every file path is relative to the manifest directory. The analysis checks cache SHA-256, row ordering, root separation, checkpoint ordering and finite activations. The adapter must separately verify weights/tokenizer hashes against the actual checkpoint files; the atlas validates those fields' format only.

    python Agonist/plato_dev_atlas/atlas.py --manifest /path/to/manifest.json --out /path/to/atlas.json

Begin with checkpoints that actually exist (e.g. 100M, 400M, subsequent training milestones; reconcile with receipts rather than assume that these weights were retained). Record architecture, recurrent pass, layer, token position, exact tokenizer, precision, source corpus receipt, device, and runtime. Capture the same semantically defined pre-answer position. Use a tokenizer-aware span alignment rule across tokenizers. A cache analysis loads all selected activations into float64 RAM; bound the initial run to 512 rows and a small number of sites/checkpoints.

## Phase A: observational atlas

- Fit ridge and PCA-Procrustes maps on calibration rows only; evaluate all directed checkpoint pairs and fixed ranks 1/2/4/8/16.
- Report target native-activation probe and transported-activation probe separately, normalized MSE, shuffled-ridge and mean controls.
- Keep an independent validation split for choosing capture site/rank before any confirmatory test. The current runner reports every prespecified rank, with unavailable ranks omitted. Do not select a winning rank on test.
- Add repeated shuffled controls and root-level uncertainty; evaluate class-centroid and within-class shuffled maps. A low-dimensional class code can explain apparently successful transfer.

## Phase B: causal atlas (requires native checkpoint adapter)

For each verified environment, choose two roots with different oracle answers but a compatible suffix and intervention site. Run donor and recipient natively, fit the map on independent roots, patch the recipient activation with the mapped donor activation, resume actual recipient inference, and verify its generated answer. Compare native donor patch, unpatched recipient, random/shuffled map, mean and same-class controls. Measure collateral changes on unrelated tasks. Record all attempts including native failures; report unconditional and native-competent subsets with denominators.

Use Boolean state, register histories, pointer chasing, bounded Dyck, verified repair, and proof-state transitions first. Compare earlier-to-later with later-to-earlier transport. Do not equate successful probes with ability to use a representation. Test task-specific emergence with root-disjoint held-out families; do not infer developmental dates from the fixture.

## Fixture receipt

The fixture creates three artificial checkpoints of widths 12/16/20, 64 calibration roots and 64 test roots, four labels per root. It uses synthetic label signal, shared nuisance variables, random projections, and private noise. It only verifies plumbing and metric direction, never Baby Goblin competence. The executed negative tests reject root overlap and corrupt cache bytes.

See fixture_summary.json for the observed counts.
