---
name: ldt-investigate
description: Recover, verify and reuse a finite semantic contract using budgeted output-only evidence and a trusted verifier.
metadata:
  version: 1
  evidence: conditional-exact-finite-domain
---

# LDT investigation

The operator chose one task with a valid reachable-state upper bound and a correct stationary deterministic membership oracle. The environment owns the task and evidence. Only its checked outcomes are authoritative. You are a proposer and investigator; never claim the contract describes an arbitrary neural model.

1. Call `ldt_status`. Read the alphabet, state bound, optional proposal and remaining budgets. Try `ldt_reuse` once if permitted. A verified replay can close the investigation; report its replay cost separately from fresh queries.
2. If a proposal exists, test its behavior. `ldt_plan(hyp, limit)` returns missing conformance words or an observed counterexample. Acquire replies using `ldt_query(words)` in batches of at most 32. Conformance expects a reachable minimal hypothesis; revise or minimize it if refused. Only `ldt_submit_conformance(hyp)` can accept it.
3. For cold discovery, call `ldt_learn_plan(limit=16)`. This bounded observation-table proposer only reads the current public ledger. When it returns `needs_evidence`, query the listed words, then call it again. When it returns `ready`, submit its proposed cover or conformance proof with the corresponding verifier tool. A returned hypothesis is never a certificate. On `budget_exhausted`, `word_limit`, `planner_limit` or `contract_conflict`, reassess the remaining budget and abstain if unresolved. You may also discover access words and distinguishing suffixes yourself using membership evidence. Maintain signatures, add a new representative when a prefix is distinguishable, and refine suffixes when observations disagree. Include empty access and empty suffix. When you have exactly the declared bound of distinct representatives, call `ldt_cover_plan(representatives, suffixes)`. It lists missing signatures or discriminating successor queries. Query those words and repeat. Distinct signatures exhaust the valid state bound, not an arbitrary hypothesis family.
4. `ldt_certify_partial` checks the cover and retains compatible successors. You may call `ldt_execute(words)` with a partial contract; a null result is unresolved, and must remain so. Never fill it with a guess labeled as verified. Gather additional distinguishing replies and submit a full cover with `ldt_submit_cover`. If the true minimal machine is smaller than the bound, use conformance rather than inventing representatives.
5. Every full accepted proof is independently audited and may be saved by the worker for replay under the exact task identity/version and semantic binding. A reuse failure is not permission to reuse old output labels. No shell, file, model-server control or training tools are available. Never repeat identical refused actions unchanged.
6. If evidence, turn or tool budget is insufficient, call `ldt_abstain` while budget permits. Report task identity, worker status, unique queries, queried symbols, measured worker times, rejected proofs, partial certified coverage and unresolved outputs. Say if the session is still open. No metric, proof, or promotion may be inferred from assistant prose.

Research design: compare cold and proposal-seeded observation tables, state-cover recovery, and exact memory replay. Match budgets and do not treat receipt traces as training data unless an operator has separately applied split custody. LDT31 neural evidence remains pilot-only. This tool does not perform noisy-oracle certification, approximate transfer, native intervention or training.
