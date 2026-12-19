# SYNVAL-22: learned canonicalization and binary composition

30 November 2026. Public deterministic CPU development study, PyTorch 2.10.0+cpu. Two paired initialization seeds per algebra in a four-arm comparison, followed by an exploratory binary-merge curriculum on two new seeds per algebra. 20 training trajectories, 40 audited marks, five smoke marks. No paid calls, external corpus, production weights or Lean kernel.

## Algebra, representation and custody

A token 5*(a-1)+b denotes F(x)=a*x+b over F5 with a nonzero. Restricted group: a in {1,4}, b in {0,...,4}, ten maps. Full group: a in {1,2,3,4}, twenty maps. Inverse execution applies F_i^(-1) in supplied word order. Canonicalization returns the corresponding single forward map token. Compose forward coefficients in reverse word order and independently check inverse execution on all five input states. Labels are exact. A correct affine-map token uniquely specifies the input-output function on the field.

Fresh 21,726-parameter causal GRU in each trajectory, embedding 32, width 64, vocabulary 30 (20 map tokens, five state tokens, BOS, DIRECT, COMPILE, EOS and dummy). Direct query: BOS, initial state, word, DIRECT, target state, EOS. Compiler query: BOS, dummy, word, COMPILE, canonical map, EOS. Both have depth+4 shifted positions, two completion targets, full shifted CE, unrestricted greedy generation followed by EOS check. The compiler does not receive a starting state. All parameters trained. This is a new interface with fresh models; prior SYNVAL-20/21 weights are not loaded, so retention of those exact checkpoints is not tested.

Stage A: exhaustive single-operation table, training 75% of shuffled depth-two and depth-three complete words; held-out last quarter truncated at 256 words. Restricted train/test counts: d1 10/10, d2 75/25, d3 750/250. Full train/test: 20/20, 300/100, 6000/256. All initial states evaluated together per word. For d4/6/8/12, sample 256 unique words per depth and family, no long words in training. Depth-one checks are in-distribution exhaustive support. Shorter subwords and algebraically equivalent maps necessarily recur. Fixed public RNG partitions, shared across arms/seeds. No sealed task-family confirmation.

## Stage A: whole-word compiler

Seed 1800/1801 for both families. Cycle depths 1/2/3, batch 64, paired sampled words and initial states per update, AdamW .003. From same initialized weights per seed/family train four arms: direct only; joint (32 direct,32 compiler); sham (same as joint, rotate compiler labels within compiler half-batch); compiler only. Sham may contain coincidentally correct labels, is an experimental negative control, and never enters a corpus. Whole curricula differ in direct/compile exposure, with identical training positions, examples and output-target count. Marks: 1024 steps = 393152 shifted positions, 131072 completion targets; 4096 = 1572800 positions, 524288 completion targets. Compare fixed marks, no post-test checkpoint choice.

Mean strict canonical-map accuracy (%) across two paired seeds; requires correct map and immediate EOS:

| Family | Arm | Mark | D1 | D2 | D3 | D4 | D6 | D8 | D12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| restricted | joint | 1024 | 100 | 20 | 24.20 | 19.336 | 10.547 | 9.180 | 11.719 |
| restricted | sham | 1024 | 10 | 8 | 8.20 | 7.617 | 10.352 | 9.375 | 6.445 |
| restricted | compiler | 1024 | 100 | 72 | 61.80 | 47.070 | 25.391 | 18.750 | 17.578 |
| restricted | joint | 4096 | 100 | 96 | 86.60 | 70.898 | 35.938 | 23.633 | 18.555 |
| restricted | sham | 4096 | 0 | 16 | 10.40 | 8.594 | 11.133 | 11.914 | 7.031 |
| restricted | compiler | 4096 | 100 | 94 | 89.00 | 74.023 | 41.797 | 25.977 | 16.016 |
| full | joint | 1024 | 100 | 8.50 | 6.836 | 5.273 | 3.516 | 5.273 | 2.344 |
| full | sham | 1024 | 0 | 2.50 | 4.688 | 4.297 | 4.297 | 6.836 | 1.758 |
| full | compiler | 1024 | 100 | 10 | 9.180 | 7.031 | 5.469 | 5.469 | 5.664 |
| full | joint | 4096 | 100 | 13 | 16.406 | 9.570 | 4.492 | 7.812 | 7.812 |
| full | sham | 4096 | 5 | 2 | 5.469 | 7.031 | 4.688 | 5.469 | 2.930 |
| full | compiler | 4096 | 100 | 65.50 | 41.992 | 24.414 | 9.180 | 8.398 | 7.812 |

Direct-only models produce zero strict canonical maps at every evaluated depth/mark; they have no compiler-query training. Compiler-only models score zero strict state answers at every evaluated depth/mark; they have no direct-query training. These controls clarify the learned interface boundary; they are not competent dual-interface baselines.

Final mark state-answer results (%), direct D1/D3/D8/D12, iterative D12, unverified learned map then one-step application D12, exact map then one-step application D12:

| Family | Arm | D1 | D3 | D8 | D12 | Iter D12 | Learned D12 | Exact D12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| restricted | direct | 100 | 98.840 | 33.867 | 22.773 | 100 | 0 | 100 |
| restricted | joint | 100 | 95.400 | 31.289 | 22.539 | 100 | 23.828 | 100 |
| restricted | sham | 100 | 95.600 | 38.320 | 27.305 | 100 | 16.797 | 100 |
| restricted | compiler | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| full | direct | 100 | 96.367 | 21.680 | 20.195 | 100 | 0 | 100 |
| full | joint | 77.50 | 21.250 | 19.531 | 19.883 | 24.883 | 20.195 | 77.031 |
| full | sham | 84.50 | 23.438 | 20.078 | 20.078 | 59.961 | 11.367 | 83.945 |
| full | compiler | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The direct-only models acquire exhaustive primitive competence and perfect iterative long answers in both families. Whole-word joint compiler training hurts full-group direct competence at this cap; sham is not a reliable surrogate for a competent compiler. Unverified map application can get an individual answer right even if the map fails all-state equivalence. Verified fallback is exactly equal to exact compilation followed by the same model application, asserted for each example; verification does not fix application errors. No general advantage of whole-word compiler supervision at this budget.

## Stage B: binary composition

Exploratory design prompted by poor long-word canonicalization. Use the same model architecture and query syntax, new seeds 1810/1811 per family. Each step: 32 direct single-operation queries, 32 compiler queries for two operations. Both tables are exhaustive training support (100/400 ordered pair words in restricted/full). Sample with replacement, normalize summed losses by actual 352 processed positions per step, batch64, AdamW .003. At marks 1024/4096, actual tokens 360448/1441792, completion targets 131072/524288. This is a changed training distribution and slightly smaller total position budget than Stage A, not a same-seed factorial contrast. No words of length three or more in this training. At inference, start with the first operation token, then repeatedly query the model for the composition of its current canonical token and next input operation. No true intermediate map is given to the model. If invalid format occurs, fail strict outcome, clamp a dummy token only for fixed accounting. Check final proposed map on all five inputs against independently checked target; exact fallback replaces any invalid map. Measure exact-map correctness and state answers, not merely successful format.

Mean map / unverified answer / exact answer accuracy (%):

| Family | Mark | D2 (train table) | D3 | D4 | D6 | D8 | D12 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| restricted | 1024 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| restricted | 4096 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 100/100/100 |
| full | 1024 | 41.875/52.25/100 | 22.070/35.273/100 | 13.672/28.477/100 | 10.156/25.273/100 | 11.328/25.352/100 | 7.227/22.305/100 |
| full | 4096 | 99.875/99.900/100 | 99.805/99.844/100 | 99.609/99.688/100 | 98.438/98.750/100 | 99.023/99.219/100 | 98.242/98.594/100 |

Every model has 100% exact-map application accuracy (exhaustive direct primitive competence) at both marks. At full-group 4096, seed 1810 has 99.75% binary table accuracy (399/400), 96.4844% exact D12 maps (247/256), 97.1875% D12 raw answers; seed 1811 has 100% on all tested map and answer cells. Nine of 512 full-group D12 words need fallback across both seeds. Both restricted seeds are perfect on the binary table and all sampled depths at 1024 and 4096. No claim of exact reliability on all possible long words in full group; the exhaustive binary table does give perfect composition for arbitrary length if its map predictions and EOS are all correct. This demonstrates learned finite operation-table reuse with an externally specified fold, not autonomous proof compression or decomposition planning. Only two seeds per algebra and related groups; repeat with new independent algebraic structures and non-enumerable state spaces.

## Inference and cost

For length d and R initial-state queries sharing one word:
- direct whole-word answer: R*(d+4) model positions;
- iterative one-operation answer: 5*d*R;
- whole-word learned compiler then one-step application: d+4+5*R;
- binary learned merge then one-step application: 6*(d-1)+5*R;
- exact symbolic compiler then one-step application: 5*R plus d affine-map updates.

At R=5, d=12, model positions 80,300,41,91,25 respectively. Generated tokens 10,120,12,32,10. Repeated learned merges use about 3.30x fewer recurrent input positions than one-step state execution across all five starts, but add verification and routing work. The comparison is across separately trained curricula; both exact-compiled and binary-composed application are perfect on supported maps. Stage A whole-word learned compilation is inaccurate at this depth. The runner actually computes every comparison, shares deterministic exact targets, and reports logical per-policy counts rather than measured online latency. Final exact verification evaluates inverse execution on all five points (5*d scalar inverse transitions per word plus comparisons and candidate-map evaluation); exact fallback needs at most another d map updates if exact maps were not already computed. Two distinct points would mathematically suffice to establish affine-map equality and also recover the map itself; that cheaper verifier was not separately benchmarked. A deterministic exact solver needs no LM at all. The result does not demonstrate an end-to-end speedup over exact symbolic compilation or establish an economic justification for replacing it with a learned compiler in this finite system. Learned sufficient representations matter most where a trusted cheap compiler is unavailable, a learned proposal has a cheaper independent certificate, or amortization across contexts makes the overall work worthwhile. Test such a regime before claiming savings.

## Reproduction, ledger and audit

From repository root with CPU PyTorch:
```sh
for f in restricted full; do
  for s in 1800 1801; do
    python training/synval/canonical.py --family "$f" --seed "$s"
  done
  for s in 1810 1811; do
    python training/synval/merge.py --family "$f" --seed "$s"
  done
done
python training/synval/canonical.py --family restricted --seed 90 --marks 2
python training/synval/merge.py --family full --seed 90 --marks 2
```

Eight full worker jobs exit zero, empty stderr; 16 Stage A trajectories, 4 Stage B trajectories. Stage A 32 measured marks, Stage B eight. Full physical training 25,164,800 + 5,767,168 = 30,931,968 processed positions; smoke and all inference/verifier work extra. Full workers elapsed 72.94–103.85 s Stage A and 28.99–34.26 s Stage B, four concurrent one-thread CPU workers per stage; not aggregate CPU time or end-to-end latency. Independent local audit verifies all 40 rows, exact token and completion counts, map verification/fallback rates, inference cost formulas and row coverage. Two local smoke runs passed (four plus one marks), Python compilation passed. Exact executed source blobs canonical.py 25fa71b8fa5f456606a2997712a401e5e01c49aa, merge.py f568c44ee91ac0e8ebf04cb0c42629419b56a8f8; SHA256 290c69e2420f9c9d3a30290a3eaac68e9b400e6248ca6ff1ec5b3936208d75d1 and 05f183cda03f67f542dcc71c4f0e0137c4dfd7f47b84ffa57c2c1e365856777f. No raw reports or weights committed. Prior SYNVAL-21 hosted pytest/Ruff and CPU smoke passed; local full repository pytest/Ruff not available/run, new hosted CI pending.

Next evaluate a compositional canonicalization task where the finite operation table cannot be memorized and the independently checkable representation carries a real search or verification saving. Use fresh generator families, equal-budget matched initialization comparisons, retention controls on existing model interfaces and verified proof transitions before extrapolating to Lean. No production weighting change.
