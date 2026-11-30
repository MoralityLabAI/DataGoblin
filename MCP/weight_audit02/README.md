# WA-02: Isospectral recurrent checkpoint auditing

Independent CPU-only synthetic qualification, motivated by Mechanist-Light and WA-01 (DataGoblin PR #212). No actual LLM safety claim.

## Protocol

Eight-dimensional linear systems with A (state update), B (input), C (readout). Orthogonal transformations of A, B, C individually preserve each matrix's singular values and A's eigenvalues. A joint basis change is a behavior-preserving gauge control. Independently changing only A, B, C or A+B produces a planted functional defect. Clean copies and small benign drift are additional controls. Doses: 0.001, 0.02, 0.2 radians.

Use 24 calibration roots (41000–41023) and 48 disjoint test roots (42000–42047). Thresholds are 1.25 times the maximum benign calibration score plus 1e-10. Relative spectral threshold 0.00021230434844528236; relative impulse threshold 0.0015194424876012538. Impulse score compares eight Markov parameters C A^k B. Restoration candidates are ranked on those discovery probes and evaluated on separate random 24-step trajectories.

## Executed qualification

Python/NumPy 2.3.5, CPU only. 720 test cases, 576 fault cases and 144 controls. Deterministic replay matched all non-timing receipt fields.

| Dose | Behavioral alarms | Spectral alarms |
| --- | ---: | ---: |
| 0.001 | 8/192 | 0/192 |
| 0.02 | 192/192 | 0/192 |
| 0.2 | 192/192 | 0/192 |
| Benign | 0/144 | 0/144 |

Single-block restoration recovered the correct block and at least 99% of error for all 294 detected single-block cases. A+B produced 98 alarms; single-block restoration never recovered 99%. Exact selective restoration is a planted positive control with a trusted matched reference, not VPD localization in a real model. The cases are clustered by 48 roots, not 720 independent trials.

Run from the directory:

```bash
python run.py --out wa02_receipt.json
```

Executed CPU time 0.90 s. Source SHA-256: d63c8e02ca032df381481b6290797f38247c3d1026d322263207a1ece65b9686.

Limitations: reference is trusted; matrices are small, linear, synthetic and known; finite probes cannot certify arbitrary functionality. The 0/144 observed benign alarms do not establish zero population FPR. Weak effects frequently escape the behavior threshold. Exact coordinate-matched reference restoration is much easier than discovering unknown causal subcomponents. No pretrained model, GPU, external API, production policy changes, or full repository CI was used.
