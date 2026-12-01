# SPECTRAL-ALGEBRA-09

CPU-only selective integer cost shifting and explicit prime-field R1CS compilation. Run from repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_09 -v
(ulimit -v 1048576; ulimit -t 90; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; python -m research.spectral_algebra_09.benchmark --out /tmp/sa09-selective.json)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.spectral_algebra_09.r1cs --out /tmp/sa09-r1cs.json
```

## Selective dual evidence

The initial unary improvement signal is exact: for one variable x, min_x(sum_i m_i(x)) - sum_i min_x m_i(x) equals the gain in the independent-factor bound after the integer redistribution. It is a heuristic for the scope-seven mini-bucket bound. Rank variables by positive initial gain, select at most eight, and recompute their shifts sequentially. Compare against the first eight variables of the elimination order, a complete sweep, and direct compiled search. All shifts are replayed by the SA-08 ledger. The optional shift_policy hook preserves the inherited default behavior.

14 new public roots, four maximum branch expansions, alternating policy order. These are equal branch caps, not matched CPU budgets. Solver CPU includes the incremental verifier and excludes the separately timed final cold audit. All 56 returned intervals and 473 proof records pass replay.

| Policy | Certified optima / 14 | Total gap | Solver CPU s |
|---|---:|---:|---:|
| Direct | 7 | 27 | 1.626 |
| Full sweep | 8 | 19 | 2.514 |
| Prefix eight | 7 | 27 | 1.869 |
| Gain eight | 7 | 27 | 1.955 |

656 individual shifts evaluated from identical frozen root-state factors. All 20 positive-unary-gain actions tied the original mini-bucket bound. Among the 636 zero-unary-gain actions, 17 improved the mini-bucket bound, 618 tied, and one worsened it. The initial positive-gain selection misses every individually beneficial shift in this sample. Full sweeps remain useful; selective arms did not improve the direct gap. No policy promotion. The full run used 12.08 CPU seconds with peak RSS 103816 KiB, a 1 GiB address-space limit and a 90 s CPU limit. No per-root resource matching or blinded evaluation.

## Explicit R1CS

The BN254 scalar-field constraint generator uses sparse A, B, C row triples with A(w)*B(w)=C(w). Boolean external inputs are constrained by a(a-1)=0. Each AND and XOR has one row, respectively ab=c and ab=(a+b-c)/2. Claimed output bits are equated to computed wires by one row each. Each output is uniquely determined for fixed Boolean inputs because all gate equations define their output wires in topological order. Structural zeros may skip gates; identical local input forms are shared. No general inter-gate common subexpression elimination. The checker evaluates the emitted sparse linear combinations over the field, independently of the witness generator. This is an in-memory R1CS implementation, not a SNARK proving or serialization integration.

28 arithmetic instances per arm: all 12 quadratic/cubic quotient algebras in polynomial coordinates, plus 16 homogeneous quadratic graphs. Candidate search is exhaustive within the inherited quadratic decomposition index; cubic isolated selection is restricted to schoolbook and pairwise candidates. Graph arms optimize the inherited gauge-scheduled cost, using weight 16 for rank-oriented search and weight 1 for R1CS-oriented search. These costs need not be globally minimal emitted constraints.

| Arm | AND | XOR | Total R1CS rows |
|---|---:|---:|---:|
| Schoolbook | 384 | 226 | 842 |
| Rank-oriented | 276 | 278 | 786 |
| R1CS-oriented | 293 | 243 | 768 |

All 84 circuits accept their 4800 independently computed reference output witnesses and reject 4800 flipped-output claims. The isolated irreducible cubics use nine products with 27 or 28 total rows in schoolbook form, versus six products with 28 or 29 rows in rank-oriented form. The total R1CS-oriented row reduction is 8.8%. Witness generation and constraint checking CPU are included in the public receipt; no cryptographic proof was generated. Native binary-field systems require their own cost model. Five new tests and seven inherited SA-08 tests pass. Lean, external prover integration, interrupted-ledger qualification, GDK integration, hidden-root custody, Ruff and full repository CI remain pending. Generated receipts stay outside Git.
