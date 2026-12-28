# NB43-OMEGA-01: Compositional Curation Post-Training (`normalized-Ω` vs. `primitive-only`)

Matched `100k`-token (`40k`-replay) compositional post-training pilot warm-starting directly from the pinned **PR #383** (`3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22`) Nanbeige4.3-3B inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`, `2,510,979` trainable parameters) with **zero architectural surgery**, **CE-only loss**, and **local RTX 5080 execution (`$0.00` cloud spend)**.

## Package Layout

- [REPORT.md](REPORT.md): Full 5-arm empirical report, Primitive vs. Compound breakdowns, 36-pair rewrite invariance, safety/false-admission audit (`false_admission` + strict `false_any_admission`), retention KL, TGR predicted vs. observed separation audit, and banked checkpoint URIs.
- [omega_corpus.py](omega_corpus.py): Pinned PR #383 `620`-item replay block (`\mathcal{M}_R`) + multiplicity-skewed compositional task pool (`\mathcal{M}_T`, `557` items across curation, etiquette, and constitution), gold-label-free `assign_observable_class`, primitive-vs-compound held-out evaluation suites, and 36-pair meaning-preserving rewrite suite.
- [omega_selector.py](omega_selector.py): Product-manifold `\mathcal{M}_R \times \mathcal{M}_T` RCO selector (`uniform`, `primitive_only_rco`, `raw_prefix_mass_rco`, `normalized_omega_rco`), finite-prefix recoding & clone-invariance certificate (`EMPIRICAL_PROXY`), 4x4 cross-score matrix, and TGR predicted separation summary.
- [train_eval_omega_5080.py](train_eval_omega_5080.py): Fail-closed SHA-256 checkpoint loader, matched `100k`-token CE-only Muon+AdamW+EMA warm-start trainer, 5-arm evaluation harness (`ref_base_frozen`, `ref_mlp_pr383`, `ref_ebr_pr383`, `ebr_post_primitive_only`, `ebr_post_normalized_omega`), `disable_gate` counterfactual check, and receipt writer.
- [test_nb43_omega_01.py](test_nb43_omega_01.py): Offline CPU unit tests verifying root-disjoint custody, zero leakage of the 4 strictly zero-shot OOD constitution rules, gold-label-free observable class assignment, exact 4-selector feasibility & clone invariance, 36-pair rewrite surface perturbations, and `SHA256SUMS.txt` integrity.
- [receipts/](receipts/): Committed scrubbed execution receipt (`receipt_nb43_omega_01_seed42.json`), TGR certificate (`omega_certificate.json`), 4x4 cross-score (`cross_score_4x4.json`), predicted separation (`tgr_predicted_separation.json`), all 4 immutable `100k`-token slate manifests, and private Hugging Face checkpoint bank manifest (`checkpoint_bank_manifest.json`).
- [SHA256SUMS.txt](SHA256SUMS.txt): SHA-256 manifest for all committed package files and receipts.

## Quick Verification (Offline CPU)

```bash
ruff check .
pytest -v Gimme/nb43_omega_01/test_nb43_omega_01.py Gimme/nb43_dg_curation_01/test_nb43_dg_curation.py
```

## Full 5-Arm Reproduction (Local RTX 5080 via VRAMorama)

Download the pinned PR #383 reference checkpoints (`arm1_ordinary_interpass_mlp_seed42.pt` and `arm2b_ebr_lm_only_seed42.pt`) from `AlephFunk/nb43-omega-01-checkpoints` (`seed42/pr383_references/`), then schedule through `vramorama`:

```bash
vramorama run --vram 11GiB --owner nb43-omega-01 -- \
  python -u -m Gimme.nb43_omega_01.train_eval_omega_5080 \
    --pr383-ckpt-dir <LOCAL_PR383_CKPT_DIR> \
    --out-dir <LOCAL_OUT_DIR> \
    --quant bf16 \
    --token-budget 100000 \
    --replay-budget 40000 \
    --epochs 3 \
    --grad-accum 4 \
    --seed 42
```

> **Note:** Checkpoints (`*.pt`) are excluded from Git by repository `.gitignore` and are banked with SHA-256 verification in the private Hugging Face dataset `AlephFunk/nb43-omega-01-checkpoints` (see [receipts/checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json)).
