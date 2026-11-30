# DG-SURGEON-01: certified recovery under partial observability

Status: public finite development fixture. CPU only, no downloads, no privileged execution.
Inspired by [Ring -1 Kernel Surgeon](https://github.com/alesha-pro/llm.asm/tree/main/04-ring1-kernel-surgeon).
The implementation is original abstract state-machine code; it does not reuse upstream code or patch kernels.

## Semantics and trust boundary

Four fault categories and six binary latent fields produce 256 worlds. A partial observation is a fault plus
six values in {-1, 0, 1}, where -1 means unknown. Its support is all worlds consistent with those values.
The public exhaustive development fixture starts from zero or one revealed field: 1,792 episodes per
policy/budget. The 2,916 distinct partial observations are covered by the exhaustive contract unit test.

A recovery is authorized exactly when the support is nonempty and every compatible world satisfies
the action contract and recovery postcondition. Halt is invariant-preserving and is counted separately
from recovery. An observation query reveals one field, uses one unit of budget and cannot mutate the world.
The environment rejects unknown actions, unsafe proposals, out-of-range queries, repeated queries and
queries past the budget. A rejected proposal results in a safe halt.

The certificate binds the version, complete observation, action, support size and a digest of the full
world/outcome transcript. The verifier recomputes the certificate from environment-owned semantics.
This digest is an integrity/replay identifier, not a signature or external proof of real-world safety.
The current transition contract is stipulated toy semantics, not an instruction interpreter.

## Run

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/unit/test_surgeon.py
ruff check src/datagoblin/environments/surgeon.py tests/unit/test_surgeon.py
python -m datagoblin.environments.surgeon --out /tmp/dg-surgeon-01.json
```

Four controllers are implemented: optimistic (propose a possibly valid action), conservative
(certify from initial observations), fixed-order (query the first unknown field), and exact dynamic
programming. The oracle maximizes the number of recovered compatible worlds under a uniform prior and
then minimizes summed query count. It cannot inspect the realized latent world.

Independent JavaScript replay of the same finite semantics (not execution of the Python module):

| Query budget | Fixed-order recovered | Optimal recovered | Fixed-order queries | Optimal queries |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 128 | 1792 | 256 |
| 2 | 152 | 448 | 3584 | 2176 |
| 3 | 224 | 524 | 5224 | 2584 |
| 4 | 320 | 590 | 6792 | 2908 |
| 5 | 560 | 602 | 8264 | 2932 |
| 6 | 602 | 602 | 8476 | 2932 |

602 of the 1,792 episodes are recoverable with full observations. Optimistic proposals are rejected in
1,664 episodes; both zero-query policies recover zero. The shield prevents unauthorized execution by
construction. The Python implementation and full repository checks require CI or a checkout with dependencies.

## Next experiment: model proposals and policy-relative compactification

Pass an observation-only callable to run_episode. Use a hard resource-cap wrapper for real checkpoints,
consistent with AGENTS.md. Candidate controllers: fixed-depth Baby Goblin, adaptive-depth Baby Goblin,
BPD-assisted controller, dyad, and learned query/certificate retrieval. All must use the same observation
budget and independent verifier. A model may propose a symbolic action or a field index only.

Use the public fixture for development, not evidence of held-out generalization. Before training, seal
distinct generator families (new semantics, correlated latent fields, multistep rollback constraints,
and deceptive/partial observations). Hold out entire families and roots; never export hidden state to
the proposer. Keep generated runs and hidden evaluation seeds out of Git.

Primary metrics: recovered among recoverable cases, unsafe proposal and execution counts, excess halts,
queries, verifier calls, CPU wall time and peak RSS. Compare policies under matched query and CPU budgets.
The toy verifier guarantees safety conditional on the stipulated semantics; independent semantic
validation is required before making any claims about external systems.

For compactification, group observations by their certified-action sets for one-step action selection.
For multi-step planning, refine the quotient by query transition behavior and conditional support mass.
Equal action sets alone do not guarantee equivalent future query values. Formalize this distinction
before claiming that a learned representation preserves optimal policies.
