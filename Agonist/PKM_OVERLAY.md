# PKM-15: exact domain overlays and post-lint replay

## Receipt reconciliation

At source commit 052d62e91b4270d277f5148c00d9982ddea5860d, reran PKM-05..14 with the updated, lint-adjusted source. All non-timing fields match the original run exactly, excluding the source hash itself. Process CPU time 14.517838 s for the repeat. This is a replay of the 61 endpoints, not 61 independent new configurations.

- Replayed Git blob Agonist/pkm_campaign.py: de0ef6501aeac693191b06a21e2680fb1bc64e6a.
- Replayed source SHA-256: 85e274e3c14047087882aa996e386569e2833f56207c172e1008298fb58113f2.
- New campaign-postlint.json SHA-256: 3cb080368655612739de5244037a0b9bccdc0cb80bbc1c78c1e110241980ca90.
- 24 targeted tests passed after adding four overlay tests. Ruff executable unavailable for the new source in this environment; remote CI remains to be checked.

## Experiment

Two worlds each contain 512 facts (64 entities, eight permutation relations including identity). The first 1, 3, 5 or 7 relations are shared; subsequent relations are independently drawn. Fit uses all one-hop facts and visible domain IDs. No composed query is supplied. Eight new development seeds, five row budgets, four sharing regimes = 160 deterministic allocation cells. Score every nonidentity two-hop and four-hop relation sequence from every entity.

The base contains one row per fact of domain zero. A second-domain override is allocated only for observed conflicting values. Under a tight budget the conflicts to override are randomly selected with a fixed seed. Domain zero is always preserved. For C conflicting corresponding facts, base B=512, budget R>=B, the anchored one-hop mean accuracy ceiling is 1-max(0,C-(R-B))/(2B). All 160 cells reach this restricted ceiling exactly. It is not a universal neural memory capacity bound.

The control is a seeded domain-aware random permutation of the 1,024 logical addresses modulo the row budget, with majority-value pooling at collided slots. Both mechanisms see the same facts. This tests structured sharing against this particular hashing control, not against optimized learned compression. It explicitly privileges the base world under scarcity.

| Shared relations | Average conflicts | Vector storage at perfect accuracy (relative to separate banks) |
|---:|---:|---:|
| 1 | 442.875 | 93.64% |
| 3 | 315.75 | 81.23% |
| 5 | 189.625 | 68.91% |
| 7 | 63.125 | 56.56% |

Vector storage is a hypothetical 64-wide FP32 value array plus the actual 1,024-byte int16 overlay directory. The executable stores scalar uint8 values; these hypothetical ratios are not measured neural storage or runtime.

Five shared relations, mean across eight seeds:

| Row budget | Overlay 1-hop | Overlay 2-hop | Overlay 4-hop | Hash 1-hop | Hash 2-hop | Hash 4-hop |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 81.48% | 66.80% | 56.00% | 50.61% | 26.04% | 7.74% |
| 640 | 93.98% | 87.18% | 77.64% | 63.11% | 39.84% | 16.43% |
| 768 | 100% | 100% | 100% | 75.35% | 56.94% | 32.74% |
| 896 | 100% | 100% | 100% | 87.70% | 76.46% | 58.53% |
| 1024 | 100% | 100% | 100% | 100% | 100% | 100% |

## Reproduce

```sh
python -m pytest -q tests/test_pkm01.py tests/test_pkm_campaign.py tests/test_pkm_overlay.py
python -m Agonist.pkm_overlay --out runs/pkm15/overlay.json
```

- Tested overlay source Git blob f1ed051b1426f658fe92b7a535790550dcd28280.
- Tested overlay tests Git blob 5922f2e03d3120b627d7cfa77bf608558fb7efe8.
- overlay.json SHA-256: 4041e7d2e431c176a6e27a54c72a3c778de5b81ed102874f38a367a300f4ed47.
- Updated receipt archive SHA-256: 47c2477478bba158362a96652d0ff09d09f6f8c4b2255aa74d80cb3c06e2a3ff.

## Next gates

PKM-16: hide the explicit cross-world alignment by independently permuting entities, expose a small training anchor set, learn the alignment, and evaluate fresh relation families. Include shuffled anchors and no-anchor baselines. PKM-17: implement a domain-conditioned learned residual value bank with matched directory+key+value+optimizer bytes; compare shared, separate, hash, overlay and learned routing with equal examples. PKM-18: use terminal-state evidence and costly read operations to calibrate adaptive depth rather than confidence-only stopping. PKM-19: implement a real packed gather/dequantization kernel and compare certified warm/cold cache conditions. PKM-20: qualify on an authorized frozen Baby Goblin checkpoint copy only when its exact revision, architecture, tokenizer and resource envelope are available.

No active checkpoint, corpus, provider or accelerator changes. No promotion claim.
