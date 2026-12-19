# DG-SURGEON-08: verified residual-contract transport

CPU-only public development fixture. No external models, kernel patches or generated artifacts committed.

## Mechanism

For a nonempty complete binary cube S, order and orient its free coordinates using per-branch
histograms of action coverage. Map S bijectively to the full Boolean cube of that dimension.
In this local coordinate frame, compute each action's complete residual truth table. The exact
key is the dimension and sorted set of residual tables; add remaining query budget to index
the library. Duplicate actions can be collapsed because only existence of a certified local
action affects value. The key is conservative: ties in coordinate ordering can miss valid
isomorphisms.

Proof: equal keys supply a coordinate bijection (permutations and polarity flips), with
matching residual action predicates up to duplicates and action renaming. This preserves
uniform world mass, certification existence on every subcube, and every query partition
up to branch exchange. Induction on budget establishes equal lexicographic recovery count
and negative summed query cost. A stored maximizing canonical coordinate maps to a valid
local maximizing query. Local action identity is always determined by the local contract.
This gives a sufficient equivalence witness, not a minimal graph quotient. It assumes a
trusted offline optimal value/policy library. A matching key alone does not authenticate
a corrupted library value. Noncube supports fall back to exact planning; empty support
and invalid horizons are rejected.

Training builds the trusted library by exact dynamic programming over four prior public
TRAIN contracts. A simple supervised frequency table ranks candidate keys by shallow coverage
features. Test top-1, top-4 and direct exact-key lookup; every proposed key must equal the
independently computed complete key or use exact recursive fallback. The frequency model
is not a neural network. The exact-key arm is essential because verifying this particular
witness already computes the key.

## Executed results

Eight prior public TEST/CHALLENGE structures (624 roots) and four transformed TRAIN
structures (312 roots; coordinate permutations and sign flips). Each root consists of a
full cube or a cube with one field revealed and budget 1..6. Compare all 936 roots against
the original-coordinate exact solver for each of four modes, including local maximizing
query witnesses. All 3,744 comparisons passed; ties can choose a different optimal query.
The structural cohort is a reused public benchmark, not a sealed holdout. Renamed cohort
tests transport only.

| Cohort | Method | Expanded nodes | Edge backups | Hits | Rejected candidates | Online seconds |
|---|---|---:|---:|---:|---:|---:|
| Structural | No library | 12046 | 33938 | 0 | 0 | 0.0461 |
| Structural | Frequency top-1 | 6276 | 19494 | 4426 | 0 | 0.0859 |
| Structural | Frequency top-4 | 6276 | 19494 | 4426 | 0 | 0.0863 |
| Structural | Exact key | 4221 | 14534 | 6377 | 0 | 0.0790 |
| Renamed | No library | 4883 | 14214 | 0 | 0 | 0.0206 |
| Renamed | Frequency top-1 | 140 | 668 | 936 | 140 | 0.0087 |
| Renamed | Frequency top-4 | 140 | 668 | 936 | 140 | 0.0084 |
| Renamed | Exact key | 140 | 668 | 936 | 0 | 0.0082 |

The no-library baseline uses shared memoization across roots within each contract, as do
all other arms. Each arm begins with fresh residual/edge caches. Audit checks are outside
the timed section. Offline library: 324 budget-indexed entries, 378 feature buckets,
8,100 graph expansions, 21,222 edge backups, 0.133 s build time. Single-run wall time
on tiny problems is noisy; the structural exact-key arm reduces expansions 65.0% but
takes about 1.71x the online time. Renamed exact-key arm reduces expansions 97.1% and
takes about 0.40x the online time. Offline build cost is extra; no end-to-end speedup
claim for a single cohort. Combined online expansion reduction is 12,568, exceeding
the offline 8,100 expansions; this is a graph-work accounting result, not wall-time
amortization. Direct lookup dominates the frequency predictor here.

## Receipt and limits

Local execution in Python 3.13.5: 1.10 s process elapsed, peak RSS 107,280 KiB, CPU only.
Four focused tests passed in 0.76 s (local direct-module import). Committed module Git
blob 42af9176997607d5ca28adb86a0d80bfa41dd5a5 matches the executed source. Repository
CI for these changes is separate. Previous CI run 46329348242 passed 713 tests with
14 skips; two Ruff B023 findings in the graph tests were fixed on this branch.

Run:

```sh
python -m datagoblin.environments.surgeon_transport
python -m pytest tests/unit/test_surgeon_transport.py
```

Next: bit-parallel residual extraction; exploit irrelevant-coordinate elimination with a
separate value-preservation theorem; wider contracts and independently sealed families;
proof-carrying optimality library entries; compare end-to-end wall-time and memory after
charging all verifier and offline costs. Neural quotient prediction is justified only
if it avoids constructing the expensive complete key while still admitting a cheap
independently checkable witness. Real Baby Goblin, BPD, and Lean remain future work.
