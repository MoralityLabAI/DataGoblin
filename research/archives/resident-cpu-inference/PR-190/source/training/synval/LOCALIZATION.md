# SYNVAL-02d: count-matched intervention and task-family dependence

Public CPU development campaign, 2026-11-29. PyTorch 2.10.0+cpu. Four paired initialization seeds in each of two independently trained task families, 8 endpoint warmups, 88 repair trajectories, 184 audited measurement rows. Four one-thread processes took up to 27.57 s per process (109.61 s summed process elapsed time; includes data generation and evaluation, not measured CPU time). No GPU, paid API calls or production checkpoint changes.

## Frozen design

Identical 5,319-parameter GRU (7-state embeddings, four operation embeddings, GRUCell 16→32, seven-class head), batch 64, AdamW .003. Each family has 192 training and 64 public held-out length-four skeletons, with all seven starting states per skeleton. Affine: original mod-7 add 1/add 2/multiply 2/multiply 3 and original split. Permutation: +1 mod 7, swap 0 and 1, modular inverse with zero fixed, multiply by 3 mod 7. The latter family contains nonlinear operations; its generator is checked at every prefix against independently specified permutation tables composed as maps. The permutation split uses a different public hash salt. These are independently trained families, not zero-shot transfer to an unseen rule alphabet.

L6: every two-operation suffix appended to held-out skeletons; L8: held-out skeletons concatenated with 16 hash-selected held-out skeletons each. Both have 1,024 skeletons (7,168 examples). Period12: each of 64 held-out skeletons repeated three times (448 examples). The L12 set differs from 02c's all-skeleton periodic diagnostic; L4/L6/L8 affine sets are identical. These public splits and rule families are not an independent hidden benchmark.

For each family and seed (0–3), train 960 endpoint-only batches, branch from those weights, restore selected coordinates to the same seed's *original initialized* values, and run an identical full verified-label continuation with a fresh optimizer and paired sample stream. Endpoint control continues endpoint-only training. Measure at 320 and 640 batches along one trajectory per arm. At 640: 40,960 examples, 204,800 input symbols, 163,840 recurrent visits; all verified-trace arms have 163,840 labels, endpoint control 40,960. Warmup costs additional. Input symbols and classification labels are not language-model tokens. Exact FLOPs and total lifetime utility not matched.

| Arm | Restored coordinates | Count |
| --- | --- | ---: |
| Keep | None | 0 |
| Reset r | GRU reset-gate rows in both weight matrices and both biases | 1600 |
| Reset z | GRU update-gate rows | 1600 |
| Reset n | GRU candidate-state rows | 1600 |
| Random cell gate | Uniform subset within all GRU coordinates | 1600 |
| Random model gate | Uniform subset across all model coordinates | 1600 |
| Head | Output projection and bias | 231 |
| Random cell head | Uniform subset of GRU coordinates | 231 |
| Cell | Whole GRU | 4800 |
| Restart | All original parameters | 5319 |
| Endpoint | None; endpoint-only continuation | 0 |

Masks are generated once per seed using a separate deterministic generator. Every reset verifies equality to original initialization at selected coordinates and exact preservation of unselected coordinates. All coordinates remain trainable. Random mask selection is a count-matched active-reset control, not a no-op. One random mask per seed and control; no norm-matching, activation matching, or fresh random reinitialization. Random cell gate/head masks are nested under the same random permutation. The random model control can also select embedding/head coordinates. Gate ordering follows PyTorch GRUCell r,z,n.

## Final-state accuracy

Mean percentages over four paired seeds. Each cell: L4 / L6 / L8 / Period12.

| Arm | Affine, 320 | Affine, 640 | Permutation, 320 | Permutation, 640 |
| --- | --- | --- | --- | --- |
| Warmup (960 batches) | 90.68 / 4.66 / 16.57 / 14.45 | same | 99.83 / 99.82 / 98.14 / 89.06 | same |
| Keep | 56.14 / 12.97 / 15.11 / 14.73 | 86.61 / 29.77 / 20.13 / 16.80 | 100.00 / 99.96 / 99.46 / 94.92 | 100.00 / 99.97 / 99.65 / 96.82 |
| Reset r | 68.81 / 32.44 / 21.42 / 16.74 | 97.15 / 68.03 / 46.47 / 27.34 | 100.00 / 99.77 / 97.90 / 85.99 | 100.00 / 99.89 / 98.69 / 89.45 |
| Reset z | 80.52 / 42.81 / 26.14 / 18.08 | 98.60 / 77.09 / 54.70 / 33.09 | 100.00 / 99.75 / 98.02 / 88.95 | 100.00 / 99.92 / 99.12 / 93.36 |
| Reset n | 97.94 / 79.87 / 57.38 / 34.21 | 99.89 / 94.64 / 81.25 / 55.80 | 100.00 / 99.44 / 95.05 / 72.60 | 100.00 / 99.90 / 98.23 / 82.98 |
| Random cell gate | 65.35 / 29.50 / 19.46 / 17.80 | 98.16 / 75.17 / 52.26 / 31.42 | 100.00 / 99.68 / 96.63 / 82.20 | 100.00 / 99.84 / 98.24 / 86.94 |
| Random model gate | 68.64 / 29.89 / 19.88 / 16.29 | 96.99 / 66.74 / 44.60 / 26.67 | 100.00 / 99.66 / 96.63 / 81.92 | 100.00 / 99.91 / 98.39 / 86.72 |
| Head | 82.76 / 37.48 / 23.90 / 20.09 | 96.88 / 64.13 / 42.27 / 26.00 | 100.00 / 99.90 / 99.42 / 95.81 | 100.00 / 99.95 / 99.68 / 97.27 |
| Random cell head | 54.19 / 15.13 / 15.43 / 15.74 | 88.62 / 38.04 / 23.89 / 17.13 | 100.00 / 99.94 / 99.35 / 94.08 | 100.00 / 99.95 / 99.60 / 96.43 |
| Cell | 99.50 / 87.68 / 65.68 / 39.90 | 100.00 / 97.27 / 85.62 / 60.99 | 99.89 / 99.22 / 95.35 / 73.77 | 100.00 / 99.82 / 98.50 / 86.94 |
| Restart | 100.00 / 97.23 / 88.47 / 69.48 | 100.00 / 99.55 / 96.85 / 85.66 | 100.00 / 99.85 / 98.65 / 90.07 | 100.00 / 100.00 / 99.76 / 96.82 |
| Endpoint | 95.70 / 4.32 / 16.26 / 14.56 | 96.48 / 4.21 / 16.14 / 13.90 | 99.83 / 99.97 / 99.65 / 96.82 | 99.89 / 99.98 / 99.77 / 97.27 |

## Count-matched contrasts

L8 at 640 batches. Paired differences in percentage points: mean (sample SD; strictly positive wins / 4).

| Contrast | Affine | Permutation |
| --- | --- | --- |
| Reset r − random cell gate | −5.79 (4.94; 1/4) | +0.45 (0.82; 3/4) |
| Reset z − random cell gate | +2.44 (9.38; 3/4) | +0.89 (0.34; 4/4) |
| Reset n − random cell gate | +28.99 (8.67; 4/4) | −0.01 (0.76; 2/4) |
| Reset n − reset r | +34.78 (11.05; 4/4) | −0.46 (0.43; 0/4) |
| Reset n − reset z | +26.55 (7.29; 4/4) | −0.90 (0.48; 0/4) |
| Random model gate − random cell gate | −7.67 (8.67; 1/4) | +0.15 (0.77; 2/4) |
| Head − random cell head | +18.37 (6.62; 4/4) | +0.08 (0.06; 4/4) |
| Whole cell − keep | +65.49 (3.46; 4/4) | −1.15 (0.52; 0/4) |
| Restart − keep | +76.71 (4.00; 4/4) | +0.11 (0.26; 2/4) |

Affine candidate-state versus random-cell matched differences: +19.17, +24.93, +33.06, +38.80 pp. Head reset also beats the 231-coordinate random cell control in all affine seeds. The head and candidate-state intervention effects should not be compared as parameter-count matched against one another.

## State decoding, calibration and displacement

L8 at 640. Each cell: first-state accuracy %, all-state accuracy %, endpoint Brier, mean L2 norm of actual reset displacement. Lower Brier is better.

| Arm | Affine | Permutation |
| --- | --- | --- |
| Keep | 100.00 / 63.31 / 1.1257 / 0 | 100.00 / 99.94 / .0051 / 0 |
| Reset r | 100.00 / 81.28 / .7498 / 14.868 | 100.00 / 99.77 / .0201 / 11.285 |
| Reset z | 100.00 / 85.56 / .6428 / 14.278 | 100.00 / 99.84 / .0147 / 11.920 |
| Reset n | 100.00 / 95.46 / .2703 / 12.022 | 100.00 / 99.69 / .0358 / 9.628 |
| Random cell gate | 100.00 / 84.70 / .6608 / 13.852 | 100.00 / 99.69 / .0273 / 10.972 |
| Random model gate | 100.00 / 80.64 / .7809 / 14.052 | 100.00 / 99.72 / .0264 / 11.372 |
| Head | 100.00 / 79.29 / .8230 / 7.406 | 100.00 / 99.93 / .0062 / 6.117 |
| Random cell head | 100.00 / 67.00 / 1.0608 / 5.391 | 100.00 / 99.93 / .0062 / 4.045 |
| Cell | 100.00 / 96.83 / .2122 / 23.866 | 100.00 / 99.71 / .0309 / 19.033 |
| Restart | 100.00 / 99.36 / .0514 / 25.853 | 100.00 / 99.96 / .0065 / 20.823 |
| Endpoint | 38.39 / 22.69 / 1.3774 / 0 | 97.32 / 99.54 / .0036 / 0 |

All affine full-label arms recover 100% first-state accuracy; the endpoint and long-horizon metrics distinguish them. Candidate-state reset has *smaller* average displacement than either other gate or the equally sized random cell intervention. This rules out a simple larger-displacement explanation in these averages, not all magnitude-dependent or geometry-dependent explanations. Gate-level causal intervention is not a localization of individual harmful coordinates, and recurrent gate structure is specific to the GRU.

## Critical boundary: the second family does not exhibit the same debt

After equal endpoint-only warmup, permutation L8 is already 98.14%, versus affine 16.57%. Continued endpoints obtain 99.77% L8 and 97.27% Period12, while verified full labels without resets achieve 99.65% and 96.82%. Candidate reset reduces Period12 to 82.98%, and whole-cell reset to 86.94%. The affine debt phenomenon is therefore conditional on task family, representation, data split and optimization, not an inevitable effect of endpoint training. Both families have four deterministic bijections on seven states; differing algebra and data splits may affect how easily a recurrent transition can be learned from endpoints. No single cause identified. The new permutation family was selected before running this campaign; its near-ceiling baseline limits the observable benefit of repair and is itself a substantive result. It is not a replication in another already-entrenched student.

## Curriculum implication and next gate

Prioritize dense intermediate supervision where an inexpensive endpoint-only pilot shows poor extrapolation or poor compositional calibration. Treat already-competent endpoint-trained branches as candidates for economical endpoint continuation. A per-family diagnostic such as held-out L4 minus L8 final accuracy is a useful screening feature here (affine 74.11 pp; permutation 1.69 pp), not a validated predictor or sufficient statistic for recovery debt. Add general language retention and real downstream tasks before using any synthetic-token ranking in Aleph.

Next: predeclare a larger suite of operation families and alternate encodings; test whether shift gaps predict measured repair debt on held-out families. Add fixed-norm random resets, multiple masks per checkpoint, and candidate-gate input vs hidden-weight subdivisions with count-matched controls. For a looped language model, only test analogous block interventions on disposable copies after operator resource preflight, and preserve an untouched checkpoint.

## Reproduce and audit

```sh
python training/synval/localization.py --seeds 4 --warmup 960 --repair 640 > /tmp/synval-localization.json
```

Local run used four separate one-thread processes with --seeds 1 and --seed-start 0/1/2/3. Combined audit passed 184/184 rows. A two-family smoke run passed 46/46 rows. Python compilation passed. Staged localization.py and entrenchment.py hashes match the executed files; local proxy is a semantically equivalent minimal copy of the repository model and generators (no behavioral changes intended, but not byte-identical). Full hosted test/lint and dedicated smoke remain pending for this commit. Previous commit passed all hosted workflows. No raw generated runs, seeds for hidden evaluation, or model weights committed.

Limitations: public development tasks, four paired seeds, ceiling in the new family, no independent replication or inferential testing, unequal displacement and only one random mask per seed/control, different family split salts, no natural language or cross-family transfer measurement. This is evidence for a conditional data-value theory, not a recommendation to reset production weights.
