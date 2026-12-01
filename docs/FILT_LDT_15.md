# FILT-LDT-15: exact prospective acquisition screening

Stacked on the existing LDT proof-acquisition service in PR #229 (edc8cddf35b482346b6f5537e80731236b707756). This branch is independent of PR #257. Only the cover-batch ranking loop changes; the mandatory signature phase, conformance acquisition, membership oracle, certificate verification, receipt replay and split custody remain unchanged.

## Mathematical contract

Each candidate word w has strictly positive integer gains g(w,c) on a finite set of unresolved transition cells c. With touched set T, its marginal gain is S(w,T)=sum_{c not in T} g(w,c). The greedy rule maximizes S, then prefers the shorter word, then lexicographically smaller word. As T increases, S cannot increase. A cached score is therefore an upper bound. Use heap keys (-cached score,length,word). When a feasible heap head is popped, recompute its exact score against T. If smaller, reinsert with the lower bound-key score, or discard if zero. If unchanged, all other feasible candidates' actual keys are at least their cached keys, which are at least the head key. The selected word therefore equals the exhaustive greedy choice. Query count and symbol budgets only decrease, so an infeasible candidate never becomes feasible within the batch. Induction proves identical ordered batches, assuming positive integer gains, the same initial scores and budgets, and no observations within the batch. This is a proof of greedy parity, not optimal global coverage or correctness of a proposed proof.

## Reproduce

    python -m datagoblin.ldt.acquisition_screen_bench --roots 32 --out /tmp/filt15
    python -m pytest tests/test_acquisition_screen.py tests/unit/test_ldt_acquisition_screen.py tests/unit/test_ldt_acquisition.py
    python -m pytest
    ruff check .

GDK research_loop: ldt_acquisition_screen_bench, offline, 1G declared RAM, no promotion metric. Public synthetic fixture seeds. Outputs must remain outside Git.

## Results

The 864 cover fixtures derive score maps from actual reachable, pairwise distinguishable finite-machine signatures, with 2/4/8 states and alphabet sizes 2/4/8, and partial evidence fractions 0,.25,.5. Thirty-two roots per cell; four arms. All 3456 batches match the legacy rank-then-afford selector. The 288 dense synthetic stress maps have 32/128/512 words and 2/8/32 effects per word, for 1152 additional trials. They are adversarial incidence fixtures, not necessarily realizable as cover proofs. All batches agree. Local focused tests passed (500 randomized maps and resource/tie/invalid-gain cases). Service-level tests are committed for the full repository CI; not run locally.

| Arm | Cover effect reads | Cover CPU ms (initial run) | Dense CPU ms |
| --- | ---: | ---: | ---: |
| Legacy | 1239173 | 994.784 | 11246.322 |
| Budget-filtered scan | 229175 | 105.759 | 447.126 |
| Lazy | 37881 | 32.065 | 306.179 |
| Indexed | 30564 | 39.016 | 1070.282 |

Initial cover-only run: 31.0x lazy/legacy speedup and 3.30x over budget-filtered scan. Second full run: identical cover effect counts and batches; cover CPU 1136.354 / 110.998 / 33.035 / 37.734 ms respectively. Dense suite 36.7x vs legacy, 1.46x vs filtered scan. Whole second run 16.33 user + .16 system seconds, 16.10 elapsed, maximum RSS 106512 KiB. CPU values descriptive, isolated selector only; exclude construction of scores, oracle calls, service and receipt audit. Counters count score-effect visits, not all memory reads; validation, heap and index bookkeeping have real cost. The legacy timing reproduces the rank-then-afford loop with incremental remaining-budget accounting, not the exact service's repeated affordable() implementation.

No model or GPU calls. No real-world/hidden confirmation claim. Full-service wall-clock speedup and byte-identical audited exports remain the qualification gate. The preceding stage-14 PR #257 commit 2f27e3a passed both GitHub workflows. PR #229's last prior CI had existing lint violations, including an acquisition-test import-order violation corrected here; unrelated agent_authority lint remains outside scope. Local Ruff and full LDT environment unavailable.

## Operator handoff

Read AGENTS.md and the existing LDT/GDK skill. Check the stacked base and merge compatibility before work. Reproduce the offline recipe and full test suite. Run the existing ldt_acquisition_bench and ldt_controller_bench on a frozen, bounded fixture set with both old and screened selectors, instrumenting complete service CPU, wall time, peak RSS, membership queries/symbols, proof outcomes and exact output bytes after dropping timing-only fields. Compare clean, repair and padded acquisition traces, including conflicting evidence, exhausted budgets and rejected proofs. Require identical public action histories, proof verdicts and replay/export candidates; reject the integration on any mismatch. If service overhead dominates, retain the simpler exact rule rather than claiming end-to-end acceleration.

For local Inkling transfer, use only the operator-approved endpoint and existing receipt replay, train-only custody and independent verifier. Preserve proposal-conditioned labels separately from certified outcomes. Use no additional model/GPU work without approved resources. Reuse the FILT-LDT-14 runner prompt on PR #257 for sealed confirmation and Baby Goblin training. No synthetic promotion or automatic merge.
