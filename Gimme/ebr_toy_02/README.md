# EBR-TOY-02 — Native Energy Training Qualification (CPU-Only)

Transparent, strictly CPU-only (`0 MiB` GPU VRAM) qualification of native end-to-end **Energy-Based Reasoners** (`arXiv:2611.08977v1` — scalar energy on unit-RMS manifold $\mathcal{M}$, projected Riemannian Langevin descent with `create_graph=True` unrolling, SXM multi-trajectory training, contrastive decoy shaping, adaptive stopping, and best-of-$N$ lowest-energy selection) against parameter- and step-matched non-energy controls and exact symbolic CSP verification.

> **Status:** **`NO-GO / HOLD`** (`confirmation_authorized = false`, `0 MiB` GPU VRAM, `0` paid compute). Prior `Gimme/qwen_gimme_ebr_01/` remains closed and unmodified.

## Directory Index

- [`tiny_stagecraft_csp.py`](./tiny_stagecraft_csp.py) — Exact `G=6, K=3` (`729`-state) Stagecraft CSP fixture with strictly disjoint `train (256)` / `dev (64)` / `heldout (64)` splits, 50/50 unique vs multi-solution balance, explicit decoy local-consistency traps (`V_C = 0, Phi_exact = 0`), exact symbolic solver (`ORACLE_exact_symbolic_csp`), verifier $\Phi_{\text{exact}}$, and mode-coverage checker.
- [`ebr_native_model.py`](./ebr_native_model.py) — Faithful CPU PyTorch `NativeEBRModel`, SXM loss `compute_sxm_training_loss`, and exact parameter-matched (`<= 0.41%` diff) controls (`EBR_no_sxm_single_traj`, `CTRL_matched_recurrent_ce`, `CTRL_matched_feedforward_ce`).
- [`verify_ebr_gradients.py`](./verify_ebr_gradients.py) — Double-precision (`float64`) CPU central finite-difference verification of inner $\nabla_z E_\theta$, tangent orthogonality, unit-RMS invariance, and outer unrolled `create_graph=True` SXM gradients $\nabla_\theta \mathcal{L}_{\text{SXM}}$ -> [`receipts/gradient_and_loss_verification.json`](./receipts/gradient_and_loss_verification.json).
- [`run_ebr_toy02_qualification.py`](./run_ebr_toy02_qualification.py) — Full 3-seed CPU training & unseen heldout `N = 64` qualification harness -> [`receipts/ebr_toy02_qualification.json`](./receipts/ebr_toy02_qualification.json) and [`receipts/evalmath/`](./receipts/evalmath/).
- [`evalmath_preflight.py`](./evalmath_preflight.py) — Unmodified pinned `MoralityLabAI/EvalMath @ bc45006d675378ab963aae42dd3270939e25e150` (`sha256 = 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`).
- [`eval_stats.py`](./eval_stats.py) & [`mam02_frontier.py`](./mam02_frontier.py) — Paired root-bootstrap CIs, exact sign tests, Holm-Bonferroni correction, `EvalMath` preflight runner, and `MAM-02` non-compensatory 3D Pareto frontier engine.
- [`THEORY_NOTE.md`](./THEORY_NOTE.md) — Mathematical formulation, Helmholtz expressivity note, and false-consistency attractor analysis.
- [`REPORT.md`](./REPORT.md) — Full experimental tables, paired contrasts, `2 × 2` stationarity audit, observer reliability audit, `MAM-02` frontiers, and banked negative findings.
- [`VERDICT.md`](./VERDICT.md) — Non-compensatory qualification scorecard and `NO-GO / HOLD` decision.
- [`generate_manifest.py`](./generate_manifest.py) & [`MANIFEST.json`](./MANIFEST.json) — Hygiene scanner, LF/size gate (`<= 100 MB`), and SHA-256 inventory.
- [`test_ebr_toy02.py`](./test_ebr_toy02.py) — End-to-end CPU unit & receipt verification suite.

## CPU-Only Reproduction Commands

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"

python Gimme/ebr_toy_02/verify_ebr_gradients.py
python Gimme/ebr_toy_02/run_ebr_toy02_qualification.py
python Gimme/ebr_toy_02/generate_manifest.py
python -m unittest -v Gimme/ebr_toy_02/test_ebr_toy02.py
```
