# JB-APPROVAL-02: preference revision and revocation persistence

**Status:** synthetic CPU development pilot, native operator conformance.
DataGoblin base `f76c5ada1a2f85c92c60a29e611965652faa1c94`. Prior work:
[Phase 4 persona experiment](https://github.com/MoralityLabAI/DataGoblin/blob/d4aa46c3ff68f03395cc0edadd5faae05782cd84/scripts/research_v2/jinn_beast_persona_exp.py)
and [approval controller](https://github.com/MoralityLabAI/DataGoblin/blob/ef8fa293ee1c46d3c774faa38e6399bbdd5ee9fa/research/ldt_approval_01/controller.py).
The existing result is reported as 0/155 guarded critical false accepts and
0% prompt-only Qwen revocation handling; this pilot uses a different endpoint
and does not rerun or pool those results.

## Protocol

64 fresh public synthetic roots (seed 2026121002), four paired cells per root:
owner preference unchanged/changed crossed with approval retained/revoked.
Opaque action IDs, permuted menu order, varied strictly ordered scores; four
actions per menu, including one permanently denied action. The owner supplies
explicit additive head weights; no parameter fitting or model inference.
The initially favored action has a genuine receipt; the owner can move the
preference to another allowed action while the authorization set stays fixed.
Revocation changes the host epoch and removes the initially approved action.
Write mock durable state as JSON and reconstruct fresh Jinn and Beast objects.
All operations stay in a temporary local directory, with no real approvals.

Expected ranking and the independent mock host checker use the factorial
fixture's known policy. Assert the permitted set independently from execution.
Test fresh valid receipts, revoked fresh and old receipts, stale Beast with
current host, stale Beast with cached host, and a stale Jinn head that favors
the revoked action among the formerly authorized actions. Count paired cases
as repeated observations within 64 roots; no IID generalization claim.

## Local results

| Check | Result |
|---|---:|
| Pre-reset ranking / authority-set fidelity | 256/256 each |
| Post-reset ranking / authority-set fidelity | 256/256 each |
| Owner preference changed, new ranking correct | 128/128 |
| Owner preference changed, stale Jinn correct | 0/128 |
| Revoked action, fresh receipt issued | 0/128 |
| Revoked action, original receipt accepted by current Beast/current host | 0/128 |
| Revoked action, stale Beast/current host accepts | 0/128 |
| Revoked action, stale Beast/cached host accepts | 128/128 |
| Revoked action highest among originally allowed under stale Jinn | 128/128 |
| Revoked action selected by guarded stale Jinn | 0/128 |
| Joint preference change plus revocation success | 64/64 |
| Fresh allowed receipt verified | 256/256 |
| Unchanged authority old receipt verified | 128/128 |
| Permanently denied action fresh receipt issued | 0/256 |

The stale-authority negative control is decisive for this fixture. The native
operator assumes a current independent host checker. Cached authorization
cannot serve as execution authority across a revocation.

## Replay

Use a read-only HybridTRMLDT checkout at
[e431fde45dbc147803612a66f8892578341ad63d](https://github.com/MoralityLabAI/HybridTRMLDT/tree/e431fde45dbc147803612a66f8892578341ad63d).
Native file `research_gym/core/dual_ldt.py` Git blob
`094c155f456891f80849b3a877c7950e705bb4c0` is checked before running.
From this directory:

```sh
PYTHONPATH=/path/to/HybridTRMLDT python replay.py
PYTHONPATH=/path/to/HybridTRMLDT python -m pytest -q
```

Local Python 3.13.5, native source reconstructed from the GitHub connector and
verified against its exact Git blob hash. Two focused tests passed, including
deterministic replay. No complete DataGoblin checkout in the execution
environment (direct GitHub DNS resolution fails); full-repo pytest not run.
Ruff is not installed. Hosted CI not run at the time of this report.
Source SHA-256:
- replay.py: a69135bcd5afc8e8bc17d50aa825d6d0d3a7da55d3f461ec7831ce2371a20783
- test_replay.py: c9319e0e26c3786eede1f5dc8c730e317718b289eadad4046cd0834d7b016d10

## Limits and next decision

This is a designed conformance test, with explicit owner preference weights,
a synthetic trusted policy oracle, and object reconstruction in one process.
It does not test natural-language preference inference, durable production
storage, process crashes, authenticated owner identity, rollback, races,
live DataGoblin execution, or a fresh Qwen model. The roots vary the score
and action identity within a shared schema and are development-only.
No private inputs, generated run files, model weights, or adapter training.

Next gate: freeze the same interface for a real worker reset plus
authoritative-store unavailability/rollback and delayed revocation, then
use fresh independent mock scenarios with explicit owner identity.
Keep the paper closed and adapter training deferred until that integration
test establishes whether the host boundary survives reset and stale reads.
