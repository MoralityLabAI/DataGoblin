# DG-SURGEON-33/34: state-capped anytime factor planning

Public CPU-only abstract recovery experiment. No actual kernel operations, real model inference,
or external execution authority. Extends the integer utility interval search of SURGEON-32
and the weighted model-counting domain of SURGEON-21/24.

## Factor-domain bounds

A state consists of coordinate evidence E and remaining query horizon h. Let M be the
exact weighted model count of E, with nonnegative integer factors. The penalty is a/b.
Recovery is certified only if M>0 and at least one action has exactly zero weighted
violation count. Impossible evidence is rejected. For an unexpanded nonterminal state
the lower policy halts. The upper bound is

    U = max(0, b*R - a*M)

where R is the weighted mass of worlds in which at least one recovery predicate is true.
Compute R by subtracting the joint complement count from M. If joint elimination
exceeds the configured scope cap, substitute min(M, sum of individual recoverable masses).
This is a valid union upper bound, and is never used to authorize recovery. Other errors,
including cap failure on individual action certification or prior mass, propagate rather
than manufacture a certificate.

The legal query set retains all coordinates in prior-factor components touching an
action predicate. The component-pruning argument of SURGEON-21 ensures omitted
components are conditionally independent nuisance variables for this fixed graph.
The local Bellman alternatives sum child values and subtract a*M. This produces
an interval containing the unrestricted scalar optimal value under the stipulated
factor model. An independently invoked checker recomputes all local alternatives
and original bounds; policy replay checks every recovery leaf on the original graph.
The checker shares the same trusted arithmetic primitives with the planner.

## Record-cap mechanism

An expansion first enumerates every legal query alternative and counts distinct missing
child records. Admit the expansion only if the entire child set fits the remaining
state-record budget. Stage the new base records, then update the shared interval DAG
and propagate changes up the reverse dependency graph. If insufficient capacity,
stop with the existing interval and reason state_limit. No query alternatives are
silently removed. The returned certificate remains closed. Increase the capacity
or allow more expansions to resume the same DAG. With no cap binding, the finite
SURGEON-32 convergence argument applies. The implementation does not evict partial
proofs or choose a different frontier if the current preferred expansion will not fit.

The cap is retained record count, not total allocated bytes. The edge and reverse
dependency structures, prospective child set, staged records, exported certificate
and verification workspace consume additional memory. The factor count cache has
a separate configurable LRU capacity (4096 by default). Scheduled graphs retain
a separate 256-entry schedule cache by default. Failed expansion preflight can
still perform weighted counts. Expansion limits do not impose a hard wall-time or
count-call limit. No whole-process resource-cap claim.

## Executed benchmark

Five public models, each tested at record caps 32/128/512, with target normalized
utility gap 0.10 and at most 12 new expansions. Penalty 1/20. The sparse proxy
fixture has six connected relevant fields; other graphs are fully connected by
pair factors and have two end-pair conjunctions as action predicates. The full
scalar DP baseline uses the same factor counting and base bounds. Fresh planner
and domain per arm. Checker and replay run on a fresh graph/domain. Timed rows
include all planning/counting; check includes certificate extraction, verification,
and policy replay. Root audits compare against the matched exact DP.

| Graph | Width | h | Cap | Stop | Records | Expansions | Normalized gap | Actual regret | Plan ms | Check/replay ms |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Proxy | 8 | 3 | 32 | state | 32 | 3 | .162500 | .087500 | 8.35 | 7.69 |
| Proxy | 8 | 3 | 128 | work | 80 | 12 | .145000 | .087500 | 17.98 | 20.19 |
| Proxy | 8 | 3 | 512 | work | 80 | 12 | .145000 | .087500 | 18.20 | 17.42 |
| Chain | 8 | 2 | 32 | state | 31 | 2 | .106955 | 0 | 9.07 | 10.86 |
| Chain | 8 | 2 | 128 | tolerance | 101 | 9 | .082862 | 0 | 21.86 | 70.14 |
| Chain | 8 | 2 | 512 | tolerance | 101 | 9 | .082862 | 0 | 23.37 | 22.11 |
| Chain | 12 | 2 | 32 | state | 25 | 1 | .335944 | .191696 | 15.33 | 12.76 |
| Chain | 12 | 2 | 128 | state | 125 | 6 | .144248 | 0 | 51.07 | 47.83 |
| Chain | 12 | 2 | 512 | work | 212 | 12 | .144248 | 0 | 77.20 | 78.59 |
| Ladder | 16 | 2 | 32 | state | 1 | 0 | .228800 | .111013 | 12.96 | 1.39 |
| Ladder | 16 | 2 | 128 | tolerance | 63 | 2 | .067787 | 0 | 61.05 | 63.16 |
| Ladder | 16 | 2 | 512 | tolerance | 63 | 2 | .067787 | 0 | 60.57 | 61.66 |
| Chain | 64 | 1 | 32 | state | 1 | 0 | .450372 | 0 | 361.30 | 6.46 |
| Chain | 64 | 1 | 128 | state | 1 | 0 | .450372 | 0 | 322.63 | 6.28 |
| Chain | 64 | 1 | 512 | tolerance | 129 | 1 | 0 | 0 | 493.04 | 525.37 |

Full scalar DP reference: proxy8 282 backups/38.94 ms; chain8 120/27.05 ms;
chain12 276/101.54 ms; ladder16 496/394.49 ms; chain64 64/523.65 ms.
All 15 intervals and policy witnesses verified, no cap violations. Five arms
achieved the requested tolerance. The ladder16 cap128 arm has 47 edge updates
versus 496 exact backups, and 124.21 ms including checking and replay versus
394.49 ms full DP (3.18x in this run). The 64-field root requires 129 records for
a complete expansion, which the 128 cap rejects. At width64 the certificate check
makes exact completion slower than full DP. Single-run timings; an exact optimum
observed in an audit does not mean a loose returned certificate proves it.

## Verification receipt

Python 3.13.5, one BLAS thread; campaign 4.44 s process elapsed, peak RSS 98572 KiB.
Five focused pytest tests passed in 0.85 s. Eight random four-field factor models,
four horizons and two penalties yield 64 independent explicit-world oracle
comparisons; 128 grown-cap interval/check/replay audits, plus cap preflight/resume,
zero-weight impossible evidence, joint scope-cap fallback, unsafe policy rejection,
tampering and invalid proposer tests. Source blob fe935cb199b88ea0a150426e36b7db9ddec7399f,
test blob db791776c6a4349b6462f80f6351bd38884b44b3. Locally used exact dependency
blobs: anytime a6af8e11e143b7f1b025affe8a60a9c3bf7133af, factor
711ea67a86f545ebd4e12df8a77b30127d44eaff, connected
b42246cf683266db4a4c64822a576c60670d2cf4, approx
92b9ab85ee4d5684bd991d01211f7cd4ba0bd6bb, adaptive
5cb62ae8017b8e421301576c3ed169d12b1520cf.

Previous repository run 46349893829 passed 759 tests with 14 skipped and
failed Ruff on two findings in surgeon_anytime.py. Both corrected before the
new tests. Local checkout unavailable due to DNS, and Ruff/Lean executables
unavailable. Latest full CI is a separate gate.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_bounded
python -m pytest tests/unit/test_surgeon_bounded.py
```

Next: query-at-a-time certified alternative enumeration to avoid the 2*n+1
initial expansion barrier, bounded proof retention with explicit verifier
obligations, and train branch schedulers at matched work limits. Lean
refinement and actual Baby Goblin/BPD inference remain outstanding.
