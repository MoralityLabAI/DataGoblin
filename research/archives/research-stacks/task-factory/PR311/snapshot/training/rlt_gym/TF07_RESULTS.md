# TF-07: hosted native audit result (2026-12-07)

Commit 9b290b131c14d64a746939d58510dcd04b5f31ea, draft PR #309. All five hosted workflows passed. The TF-07 workflow (47804532358) completed both native and full-repository jobs; 786 tests passed, 40 skipped and Ruff clean. Native fixture receipt SHA-256 81edd6f2c38e60e18461afc81f25c247cb3acf152e27d62f600e0a0bdc89e2b7 regenerated identically. Artifact: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47804532358/artifacts/16052209998.

| Fit seed | Uniform | Novelty | Uniform sham |
|---|---:|---:|---:|
| 7 | 26/84 | 27/84 | 24/84 |
| 19 | 39/84 | 40/84 | 38/84 |
| 91 | 24/84 | 26/84 | 24/84 |
| Totals | 89/252 | 93/252 | 86/252 |

168 native roots, 168 reference passes, all blank/generic rejected, 666 candidate checks with one positive each. Each fit uses 41 tasks, 163 candidate labels, 652 recurrent readout examples. Novelty requires 790 extra distance comparisons, +4/252 = +1.587 pp. Calibration blind first-candidate passes 16/84. The three fit seeds share the same corpus; aggregated episodes are not independent fit units. Pinned preflight strict exit 2: REDESIGN_OR_PILOT_ONLY; mean +1.587 pp, scientific floor 5 pp, worst observed sham 2.381 pp, 95/95 sham upper bound unavailable. Reasons: unsealed readout, independence unverified, sham quantile uncalibrated, too few pilot worlds, effect below variation floor. No pretrained LM, RL or checkpoint training. No protected split was opened. Source is the verified hosted logs and receipt, not a new run.
