# CAD-06: update-count-matched curriculum controls

## Reproduce

`python research/categorical_adjoint/cad06.py > cad06-receipt.json`

New seeds 1409, 1613, 1973, crossed with CAD-05's three projected task families. Same width-8, two-visit attention model, smooth Adam, warmup, candidate mass, world split sizes, work accounting, and background batches. For each of six selectors, replay its per-round additional background update counts using uniform candidate weighting and three seeded random vertex schedules. Also run the full-budget uniform baseline. Controls use identical initial state, candidates and actual minibatch sequence as their paired selector. Adaptive schedules are conditioned on the realized selector trajectory, so this is a schedule-replay decomposition rather than a randomized mediation estimate. The random controls leave their unused selection budget idle deliberately. CPU time is recorded but not matched.

Local CPU PyTorch 2.10.0+cpu, float64, one thread. 279 unique training runs over nine panels, 22.2808374 seconds. The original receipt SHA256 is dccf9560b345a49538f7c93dfc96980006711aa87a6cca0e1e76fd03096fae45 (includes timing). Local network access to GitHub was unavailable; reconstructed the local CAD-05 helper functions from the preceding source. Replayed original arithmetic seed 613: manifest exactly equal, full baseline and all six selectors' final losses/accuracy within 2.23e-16 of original receipt. CAD-06 source blob should be 5a165f7d011b481db7218e46da5cee409a96eee3. Hosted run imports actual repository source. A larger local run timed out before receipt generation; only the completed fresh-seed run is reported.

## Results

Positive means lower loss. For each paired comparison, decompose gain over full uniform as:
J(full_uniform)-J(selector) = [J(full_uniform)-J(matched_uniform)] + [J(matched_uniform)-J(selector)].
This identity is arithmetic and does not assume causal independence.

|Policy|Mean updates|OOD schedule gain|OOD selection gain vs matched uniform|OOD gain vs matched random mean|Ordinary gain vs matched uniform|
|---|---:|---:|---:|---:|---:|
|alignment|84|.0147579|.0026213|-.0014340|-.0003069|
|hyper1|68|.0365405|.0003306|-.0033242|-.0018020|
|hyper3|44|.0711653|.0007906|-.0034112|-.0014653|
|adaptive|40.5556|.0797801|.0020968|-.0024450|.0000788|
|gate_mix|40|.0774242|.0002391|-.0037604|.0001087|
|oracle3|24|.0987728|.0010005|-.0017771|-.0010366|

For hyper3, 98.9% of the mean OOD gain over the full uniform baseline is reproduced by its schedule-matched uniform control. All six selectors have worse mean OOD loss than matched random. Full-budget uniform has substantially better mean ordinary loss than shorter schedules. OOD accuracies remain around chance; oracle accuracy 17.88%, matched random 16.26%. Treat these results as descriptive; nine panels from three generator families with reused finite structural supports, no statistical claim of population effect, no larger models or complete task answers. The evidence supports a shorter-training explanation for most loss gains in these fixtures. It does not establish that early stopping will generally outperform data selection or that the derivative computations are incorrect.

## Native split repair

Hosted run 47350674406 (job 145101955569) passed CAD-01 through CAD-05 local-style scripts, then failed CAD-05 native evidence_retrieval/train: 95 unique encodings in a 96-task pre-slice. Repair: train and candidate source from the full authorized train pool in order; dev and gate source from the full calibration pool. Shared encoded-input digest set excludes earlier picks. Never borrow from ordinary_test, OOD or sealed_poison. Fail closed if insufficient. Native projected-task verification and CAD-06 hosted replay remain pending.

## CAD-07 gate

Compare actual CPU-time matched early stopping, uniform, random, hardness, gradient alignment and hypergradients using training-only cost calibration. Freeze separate native manifests and independent seeds, add a larger recurrent model and full verified output scoring; measure multi-horizon learning curves rather than tune on confirmation. Include an inexpensive selector-dev stopping policy and an equal-compute reinvestment arm. Require prospective gains over matched random and uniform before using data-value estimates for corpus admission. No paid rollouts. 
