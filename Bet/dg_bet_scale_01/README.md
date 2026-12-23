# DG-BET-SCALE-01 — Multidimensional Scaling Laws for Recurrent Pretraining

Self-contained reproducible bundle supporting [`Bet/DG_BET_SCALE_01.md`](../DG_BET_SCALE_01.md).

## Reproduction (CPU-Only, Zero Paid Compute)

Run from the repository root (`DataGoblin/`):

```bash
python Bet/dg_bet_scale_01/build_scaling_index.py
python Bet/dg_bet_scale_01/fit_scaling_surfaces.py
python Bet/dg_bet_scale_01/analyze_functional_observables.py
python Bet/dg_bet_scale_01/generate_plots.py
pytest -q Bet/dg_bet_scale_01/test_dg_bet_scale_01.py
```

## Artifact Inventory

| File | Purpose |
|---|---|
| `../DG_BET_SCALE_01.md` | Full research note: derivations, cross-program synthesis, negative results, SLT-as-hypothesis framing, and preregistered tournament |
| `SOURCE_PINS.json` | Exact URLs, git commit SHAs, corpus hashes, and SHA-256 digests |
| `TOURNAMENT_PREREG.json` | Machine-readable preregistration for the `10M -> 100M -> 1B` discrimination ladder |
| `data/raw/prime_intellect5_snapshot.json` | Verbatim extracted snapshot of Prime Intellect's `INTELLECT-5-mini` publication (2026-12-22) |
| `data/prime_intellect5_normalized.json` | Normalized Prime index (`bpb` + `nats/byte`, explicit unknowns, family clusters, 82 raw + 76 EMA checkpoints) |
| `data/datagoblin_receipts_index.json` | Normalized DataGoblin/Aleph/BabyGoblin/Muon/8K/Bet-LSA experimental ledger |
| `data/multidimensional_scaling_index.json` | Unified 36-row cross-program scaling index separating measured vs projected compute |
| `data/comparison_table.csv` | Tabular CSV export of the unified comparison index |
| `data/surface_fit_results.json` | Out-of-sample LOFO-CV, forward-chaining, LOBO-CV, and first-difference statistical results |
| `data/functional_observables_analysis.json` | Audit of 11 ordinary vs BPD/TGR functional observables and `H-SLT-RECURRENT-01` falsifier |
| `data/evalmath_preflight_{input,receipt}.json` | EvalMath v2 preflight audit verifying the single-seed 100M screen is blocked from premature confirmation |
| `figures/fig1..fig4_*.png` | Four reproducible 300 DPI comparative plots |
| `test_dg_bet_scale_01.py` | Unit tests covering unit conversion, unknown-field discipline, anti-pseudo-replication CV, and schema invariants |
