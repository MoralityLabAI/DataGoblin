# BPD-INFER-06 local synthetic receipt (2026-11-29)

Implementation commit: `8f03e10473674ce1563a832a5ccf72688f3c0a3a`. Local source and test files were reconstructed byte-for-byte and verified against the Git blob IDs before executing:
- `Agonist/continuation_quotient.py`: `df11eb39aacf994f75e2585dda29028d778b4f5f`
- `tests/unit/test_bpd_infer_06.py`: `b07bea14e4d117289101872f04b48543785c0e0e`

Linux x86_64, Python 3.13.5, NumPy 2.3.5. CPU only; four new pytest tests passed. The full CLI produced 1,440 rows (3 seeds x 2 paired worlds x 4 horizons x 6 ranks x 5 arms x 2 splits). Each world has 256 training roots and 128 fresh roots per evaluation split. Worlds within a seed deliberately reuse the initial-state draws for paired comparison, with separate models fitted per world. Train and evaluation RNG streams are disjoint within a world.

Raw JSON SHA-256: `a8730b24029b37200bc83f2e2bf24d73197aa89b2a90ad162290fbd82b6b8989`. This receipt is an aggregate; the full JSON can be regenerated using the pinned implementation and CLI. BLAS and NumPy differences can change last-bit values and the digest.

## Nuisance-shift split: H=4, rank=5

Medians across six seed/world cells. Extension includes readouts at depths 0 through 8.

| Arm | Direct RMSE | Autonomous extension RMSE | Closure residual (Frobenius) |
|---|---:|---:|---:|
| Continuation-supervised | 1.0145e-14 | 1.0262e-14 | 1.9462e-15 |
| Ordinary PCA | 1.0554 | 0.8722 | 0.06919 |
| Shuffled targets | 1.3463 | 1.1135 | 1.2646 |
| Random | 1.1556 | 0.9984 | 1.0738 |
| Oracle observability (diagnostic) | 3.9548e-15 | 5.4250e-15 | 1.3315e-15 |

## Horizon separation: continuation-supervised, nuisance shift

| Fit horizon | Rank | Direct RMSE | Depth-8 extension RMSE |
|---:|---:|---:|---:|
| 0 | 1 | 1.1653e-14 | 0.8065 |
| 2 | 5 | 1.0759e-14 | 0.6516 |
| 4 | 4 | 0.4443 | 0.8166 |
| 4 | 5 | 1.0145e-14 | 1.0262e-14 |
| 4 | 24 | 7.7350e-15 | 1.0635e-14 |

Maximum absolute direct error for H=4/rank=5 across both evaluation splits: 1.7142e-13. Maximum absolute autonomous extension error: 1.7253e-13. The 24-to-5 coordinate reduction is 79.17% in this constructed system; no native memory or latency gain was measured. The H=2 result illustrates that finite-horizon prediction and invariant recurrence differ, even when the encoder is allowed the eventual sufficient rank. Closure alone is insufficient: PCA can capture a nearly closed nuisance subspace that discards the readout.

## Scope

This is a synthetic linear qualification of observability and a supervised continuation-SVD proxy, not evidence that BPD discovers the same support in Aleph. At ranks below the observable dimension, degenerate singular directions need not match across BLAS or seeds. Native transfer, fixed-depth calibration, Rust integration and deployment remain future stages. Hosted CI is tracked on PR #147; the four local tests do not certify the integrated suite.
