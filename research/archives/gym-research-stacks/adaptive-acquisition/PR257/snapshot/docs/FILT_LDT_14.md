# FILT-LDT-14: certified screening of finite-machine acquisition

## Reproduction

    python -m datagoblin.hillclimb.filtration_certificate --roots 64 --train-roots 64 --out /tmp/filt14
    python -m pytest tests/test_filtration_certificate.py

GDK recipe filtration_certificate is offline, diagnostic only. The output directory must be fresh. Five dedicated tests passed locally. The preceding stage-13 head a64522940f7ef2e5ebdf12998b534b090ceba5b5 passed both GitHub workflows (729 passed, 14 skipped, Ruff clean). New head requires independent CI.

## Exact contract

Enumerate all 3^6 * 2^3 = 5832 binary-input, binary-output three-state Moore machines with initial state zero. Smaller machines embed via unreachable states. Refine the output partition by successor blocks and canonicalize the reachable quotient by breadth-first traversal. The universe contains 1054 distinct languages. The completeness audit checks every raw three-state machine against an independent reachable-product language equivalence implementation, and checks distinct signatures over all words of length <=4 for all representatives.

For a uniform version space of N distinct languages, a deterministic binary query with k positive answers eliminates 2k(N-k)/N hypotheses in expectation. The chosen objective divides by 1+word length; ignoring the positive factor 2/N preserves its argmax at a fixed state. If a of the evaluated hypotheses predict 1 and r hypotheses remain, k lies in [a,a+r]. The integer upper bound U=max_{a<=k<=a+r} k(N-k) is attained at the integer floor(N/2) clipped to that interval. Evaluate candidates in shortlex order, and maintain the first maximizer of the fully evaluated scores. Prune whenever U times incumbent denominator <= incumbent numerator times candidate denominator. This preserves the selected query, including ties; the zero-score convention abstains if no informative query exists. Inductively, deterministic oracle responses and version-space filtering then preserve the full query history. This proves parity for this objective and public hypothesis pool, not Bayes-optimal long-horizon exploration.

Static screening uses a=0,r=N, before any hypothesis reply. Interval screening additionally checks the bound every eight replies. The explicit oracle owns the teacher's response. A unique surviving candidate is only a proposal. An independent reachable-product BFS using the environment's teacher decides full language equivalence. This verifier has privileged access to the synthetic teacher and cannot be substituted for evidence-only conformance on a real unknown system.

## Results

Public reproducibility fixtures: 64 distinct test-class teachers sampled without replacement, 64 generated minimal four-state teachers outside the hypothesis class, three paired arms, 384 trials. Maximum 24 membership queries, 96 acquired symbols, candidate words length <=5. The hypothesis simulation counts include filtering the active set after oracle response; exclude teacher calls and verifier transitions. Policy CPU includes the episode loop and final verification, excludes universe generation. One CPU process; no network/model/GPU calls.

| In-class | Exhaustive | Static bound | Interval bound |
| --- | ---: | ---: | ---: |
| Verified | 64 | 64 | 64 |
| Queries | 670 | 670 | 670 |
| Acquired symbols | 1397 | 1397 | 1397 |
| Hypothesis replies | 8539711 | 352356 | 349756 |
| Hypothesis symbol steps | 34981912 | 315597 | 310054 |
| CPU seconds | 1.88849 | .07772 | .13149 |

Outside class: all 64 proposals per arm rejected by the environment-owned verifier; zero accepted. Each arm uses 645 queries and 1304 acquired symbols. Hypothesis replies 8506099 exhaustive, 348707 static, 346209 interval. All paired action/observation trajectories match exactly, with identical final verification outcomes. Interval screening saves 95.90% of in-class hypothesis simulations; static screening wins on measured CPU by ~24.3x over exhaustive. Incremental bounds add bookkeeping overhead, with modest savings over static. Keep the static arm as a runtime baseline. The complete run including train export took 5.35 user CPU seconds, .16 system seconds, 5.11 elapsed seconds, peak RSS 100876 KiB. Timing is descriptive and machine dependent.

## Training custody and transfer

Assign teacher languages by canonical SHA-256 modulo 5: 848 train, 206 test. The same public, complete version space is available in both splits; evaluation answers never enter exported rows. Sample 64 distinct train teachers without replacement and export one-step acquisition labels only from episodes accepted by the independent verifier. Each user context contains bounds, remaining budgets, and only earlier observed word/answer pairs. The assistant target is the next word under the exact specified objective. No target answer or future evidence is in the input. The export has 658 rows from 64 roots, training_ready=false, and string root identifiers compatible with hillclimb.curate. These are exact local-objective labels from a toy finite-language universe, not certified optimal research trajectories. Public deterministic splits are not independently sealed confirmation.

A second run matched all 384 trial records after excluding timing and all 658 training rows byte-for-byte. Keep generated outputs outside Git. The five tests include integer interval exhaustive checks, equivalence checks, query screening, train/test separation and full universe completeness. Lean is unavailable locally; no Lean proof is claimed.

PR #229 contains the stronger existing LDT service, acquisition audit and controller-option benchmark. It is an unmerged dependency, so this fixture remains self-contained. After integrating compatible branches, adapt exact screening to its evidence-only acquisition objective where a valid upper bound exists; retain its independent service verifier and receipt-replay custody. Benchmark against exhaustive and static bound with end-to-end cost. Where no valid bound exists use the reference path. Do not infer authorization from a score. Avoid redundant synthetic metafiltration tuning. Actual local Inkling rollouts, student fit, real verifier costs and sealed confirmation are the remaining transfer gate.
