# RES-07: Passive temporal and spectral observability

Run in this directory:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
```
Requires sibling res05/mesh.py and res06/run.py, Python, CPU PyTorch 2.10.0, NumPy 2.3.5, scikit-learn 1.8.0. Generates full results.json. Compact receipt includes integer confusion counts, paired confidence intervals, and relaxation counts.

## Design
Three trajectory-supervised controllers, 400 training steps each; 1200 random six-node training graphs, 240 separate validation graphs. Observer training uses 600 random plus 600 ring graphs. Five test families contain 400 distinct graphs each. All 4640 graph hashes disjoint by role. 256 exact closure cross-checks passed. Observer target: eventual contradiction among nodes not contradictory at exact pass 4. Eligibility uses the exact oracle; this is an exploratory oracle-assisted prediction task, without any authority over decisions. Signed two-hop features and identical 16-dimensional topology summaries are used throughout. Logistic probes use train-only feature normalization and class balancing.

Each latent per-pass summary has 60 coordinates. Last-only adds 16 topology features (76 total). Time summary includes last, mean, signed net displacement, and RMS adjacent difference. Spectral summary includes last, mean, and the two non-DC real-FFT magnitudes of the centered 4-pass prefix. Full history includes all four raw summaries. These three arms each have 256 features. Exact-state history has 56 features. Verify that the 4-pass rollout matches the prefix of the full rollout; no late latent samples used in prediction.

## Results
Mean balanced accuracy (%):
| Family | Last | Time | Spectral | History | Exact history |
|---|---:|---:|---:|---:|---:|
| Random |95.74|96.26|96.90|96.58|97.43|
| Ring |58.89|57.49|57.88|58.74|59.07|
| Wide |92.55|92.75|92.40|92.69|92.88|
| Chain |83.90|83.08|83.37|83.81|83.73|
| Community |95.94|95.88|95.13|96.23|95.58|

Paired spectral-minus-time differences: +0.636, +0.396, -0.350, +0.290, -0.746 percentage points. All five exploratory graph-cluster bootstrap 95% intervals contain zero (2000 replicates, fixed training seeds; no multiplicity adjustment). Spectral features offer no demonstrated advantage. Four passes give only two non-DC bins, and amplitude alone discards phase. A unit test illustrates time-reversal ambiguity of the magnitude spectrum; the full complex spectrum is invertible. Last-state features can disambiguate some reversals; this is not an impossibility theorem for the full observer.

## Relaxation and symbolic delay
Extend autonomous fixed-input dynamics to 64 passes on all 2000 test graphs per seed. Measure final 16-pass RMS latent drift. Eight of 6000 repeated graph/seed trajectories exceed a max-step RMS threshold of 0.001; three show a tail output change. None meets the preregistered-in-code approximate period-2/3/4 criterion (all adjacent steps >0.001 RMS and mean lag-p RMS <10% of mean adjacent RMS). A stationary negative and period-2 positive detector control pass. This only tests autonomous relaxation under fixed synthetic inputs, with heuristic thresholds and a finite observation window. Longer periods, other forms of instability, and externally driven resonance remain untested.

Among eventual contradictory nodes still unresolved at exact pass 4, exact propagation to pass 6 certifies 95/107 random, 424/769 ring, 124/143 wide, 214/281 chain, and 95/104 community positives. These certificates are sound by monotone closure. Complete exact closure remains cheap and authoritative. The observed topology dependence motivates a causal-delay study. Neither these classifiers nor the relaxation test establish real LDT behavior, coupled-model resonance, or operational safety.

Next: characterize late evidence arrival and compare semantic state persistence with exact causal dependency depth, using passive observation, independent oracle and held-out synthetic graph families. Do not transfer findings to real LDTs without validated checkpoint and interface access.
