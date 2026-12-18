# SPECTRAL-ALGEBRA-10

CPU-only split-local integer moment matching and Boolean R1CS synthesis. Run from repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_10 -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.spectral_algebra_10.benchmark --out /tmp/sa10.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.spectral_algebra_10.export --out /tmp/sa10-fixtures
```

Split-local moment matching aggregates the factors within each mini-bucket, then performs checked pointwise zero-sum integer min-marginal shifts across groups for the shared eliminated variable. The sum for any assignment is preserved; independently minimizing each shifted group remains a lower bound. Replay verifies scopes, variable order and shift sums, then recomputes the bound. Keep the maximum with existing valid bounds; no general monotonicity claim across different numerical elimination sequences. This is a root-bound acquisition comparison, not yet an integration with the branch-and-bound ledger or a matched-budget search comparison. Fourteen public graphs: aggregate ordinary bound 21864, root-shifted bound 21872, split-local bound 21878. Split-local improves six roots and ties eight. CPU sums 0.02654, 0.05755, 0.03274 seconds respectively (single-run measurements). Tests compare small exact enumeration and reject nonzero-sum or missing evidence.

The Boolean compiler reuses identical commutative gate expressions, cancels repeated XOR operands, recognizes idempotent AND, and greedily shares pairs across parity requests. Portfolio selection minimizes emitted row count across three existing factorization/scheduling arms and both compilers. No global optimality claim. Across 28 cases per arm/compiler: 168 circuits; 9600 good witnesses accepted and 9600 altered output claims rejected. Aggregate R1CS rows: ordinary schoolbook 842, ordinary rank 786, ordinary R1CS-oriented 768, shared schoolbook 836, shared rank 747, shared R1CS-oriented 733. 12.9% fewer constraints than ordinary schoolbook. The full local benchmark consumed 2.67 process CPU seconds and 99340 KiB peak RSS. Four new tests and five inherited SA-09 tests passed. Timings are single-run observations.

The exporter emits R1CS v1 and WTNS v2 using canonical BN254 scalar field encodings, public output claims first, then private inputs and internal wires. Six fixtures, maximum 52 constraints, verified by local binary readback and finite-field row checking; each includes a bad witness with one flipped public output bit. Sources: https://github.com/iden3/r1csfile/blob/master/doc/r1cs_bin_format.md and https://github.com/iden3/snarkjs . No external prover ran here. Follow COLAB_PROMPT.md for the CPU-only four-circuit smoke test (two rank arms optional). Generated fixtures and receipts stay outside Git. Lean, full CI, blinded evaluation, actual Groth16 timings, and native binary-field proving remain outstanding.
