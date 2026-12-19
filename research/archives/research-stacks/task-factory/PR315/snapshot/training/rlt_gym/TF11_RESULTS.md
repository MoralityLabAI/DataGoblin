# TF-11: verified public compact routing results

Tested implementation: `6bc060fb2ee4ee578fc155d497a1020b848936e1`, draft PR #315.
Hosted run: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47944548966
Manifest artifact: https://github.com/MoralityLabAI/DataGoblin/actions/runs/47944548966/artifacts/16115364975

The first hosted run (47944400719) failed Ruff F401 (unused json import). The correction changes no experiment logic. Corrected targeted tests, lint and two byte-identical complete fixture replays passed. Repository-wide checks at publication: in progress. A separate local stdlib graph calculation independently reproduced 192 topology classes, 1013 simple paths, the rejection tallies, the 417-byte fixed prompt and the compact response-length strata {6:50, 8:36, 10:7, 12:3} (including EOS). A full local checkout was blocked by DNS resolution of github.com; native integration ran in hosted CI.

| Metric | Original JSON | Compact matrix |
|---|---:|---:|
| Eligible train roots | 96 | 96 |
| Calibration roots | 96 | 96 |
| Distinct prompt lengths | 39 | 1 |
| Length strata | 63 | 4 |
| Singleton roots | 39 | 0 |
| Matched slots per arm per epoch | 27 | 47 |
| Shared roots | 22 | 29 |
| Different roots per arm | 5 | 18 |
| All training pool nonpadding byte-fixture positions | 111445 | 40726 |
| All training pool response positions | 7302 | 694 |
| Per-arm nonpadding positions (two epochs) | 62764 | 39870 |
| Per-arm response positions (two epochs) | 3870 | 672 |
| Selector comparisons | 853 | 27126 |

The prospectively specified engineering gate returned COMPACT_STAGING_GATE_PASSED. The compact format retains 47/48 = 97.92% of the half-pool ceiling, a 74.07% increase in matched slots, and reduces the same full training pool's byte-fixture nonpadding count by 63.46%. At the selected two-epoch schedule, nonpadding positions decrease by 36.48%, despite more roots. Response positions decrease by 82.64%. These are byte-fixture measurements, not Aleph-tokenizer counts. Equal token dose holds within each representation's two curriculum arms, not across representations. Any cross-format learning study must address changed supervised dose, output syntax, and prompt semantics. No artificial answer padding is used.

All 192 graphs and 1013 simple paths round-trip; 203 optimal paths verified. Zero topology reuse across the train/calibration pool; no context exclusions. Name maps remain evaluator-side.

Compact pool coverage:

| Metric | Uniform | Novelty |
|---|---:|---:|
| Mean nearest canonical unweighted Hamming | 245/48 | 233/48 |
| Worst nearest unweighted Hamming | 13 | 11 |
| Mean nearest separately canonicalized weighted L1 | 3521/48 | 437/6 |
| Worst nearest weighted L1 | 178 | 189 |

Novelty improves mean Hamming coverage by 4.90% and worst Hamming coverage from 13 to 11, but worst weighted coverage worsens from 178 to 189. The selection objective is unweighted Hamming, and these are descriptive proxy measurements. It also incurs 27126 distance comparisons rather than the original format's 853. No claim of compute-adjusted learning efficiency follows.

## Reproducibility

Run from a clean checkout of the tested source:

    python -m pip install -e '.[dev]'
    python -m pytest -q tests/unit/test_tf11_compact.py
    python -m datagoblin.training_gym.rlt_gym.tf11_compact --fixture --out runs/tf11/fixture

Suite SHA-256: `aba3867efcf1b2077f45cf31b10d140d56effa57b4c0261a092d0cb701f5cdca`.

Source SHA-256:

- `tasks.py`: `7f72f3d6c8ad5249197e47187db85b82dea07b91b87e5f9fcc6377127af1d443`
- `tf08_budget.py`: `b11445306151169268347ed7a39c3bb358de17b2d81eff0f3df13aad402d0d0f`
- `tf09_topology.py`: `421b23ec0a1501926d87a9923ccf2c99a4477e6969392e4262f5a66cef4484b2`
- `tf10_routing.py`: `8179ecaa4c637a5a2ebdabf2293ac930c3c153354814391606cd7e36233fee43`
- `tf11_compact.py`: `1ddfa730a5150bb60577638e90ace979f5ce18167a39510122d5376ffab36cd7`

Fixture artifact SHA-256:

- `calibration.public.jsonl`: `88656fd99ba2fa2f3ae54eec6c1145a0446f483ae38be5d598d26ca0bb708e0f`
- `calibration.verifier.jsonl`: `011d53f64ea402a915bdde388c668ed7117b9d02995755a62f348692e8851cc5`
- `novelty.candidates.jsonl`: `151bf5e08501dee2117a38b835cf652f4b11d6e08277ad503847ee8d0a6fbbd7`
- `roundtrip_audit.jsonl`: `25454b77298466a019b7fd84f33146ee68e7469e7fbba356c774952965f01f12`
- `schedule.json`: `49f49060b85ae56c33601200962869c5388bebf12f298ac7db9d85b169614204`
- `uniform.candidates.jsonl`: `3a9caf5459410ccc43c3b4855a77084cf1563f75904fab843391757f02b3322f`

## Next gate

TF-12 should establish tokenizer-realized coverage and trainer parity, not another selector search on these exposed worlds. Use operator-pinned tokenizer.json, EOS and topology/problem exclusions through tf11_compact_stage. First check tokenized numerical fields, decoded output, shifted response masks, batch-level budgets and actual eager trainer loss/gradient parity on an authorized measurement copy. If the compact representation survives actual tokenization, freeze a native learning comparison within that representation, with matched supervised and nonpadding tokens, fresh grouped development roots, independent fits and meaningful total compute accounting. A separate representation experiment would require a registered budget-matching strategy for unequal response lengths. Preserve the frozen original TF-10 and TF-11 receipts, retain all failures, and do not promote these candidate views or open protected data. No weights, model calls, live training or protected suites were accessed.
