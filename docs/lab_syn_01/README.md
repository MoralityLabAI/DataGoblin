# LAB-SYN-01: unified mathematics of recurrent computation

This lane reserves Fable credits for deeper mathematical research as results
from the cross-lab synthesis arrive. It follows FM03 (PR #146), EVALSA-04B,
Loop Schedule Algebra, BPD, native recurrent prefix reuse, and the proof
compactification and supervision work. No live paid calls are made by setup.

## 1. Activate the reserve on the existing reconciled ledger

Stop direct legacy paid runners and reconcile outstanding provider charges
first. Check the remaining **promotional** balance and provider-side cap.
Prepare an operator-reviewed JSON receipt:

    {
      "remaining_promo_micro_usd": VERIFIED_REMAINING_MICRO_USD,
      "billing_usage_reconciled": true,
      "provider_limit_confirmed": true,
      "legacy_runners_stopped": true,
      "reviewer": "ACTUAL_REVIEWER",
      "verified_at": "ACTUAL_VERIFICATION_TIMESTAMP"
    }

The receipt is an attestation, not a provider API balance check. Keep it
and the shared SQLite ledger private. Do not initialize a replacement ledger
or invent a verified balance. Run from this checkout:

    python -m datagoblin.fable_master protect-math --ledger runs/master.sqlite --verified-remaining-usd VERIFIED_USD --balance-evidence reviewed-balance.json --confirm-allocation
    python -m datagoblin.fable_master status --ledger runs/master.sqlite

Initial activation calculates the allocation from the smaller of the verified
remaining promotional balance and the original ledger's gross unspent cap.
Outstanding master reservations must be resolved before activation. Half
(round up to the next micro-dollar) is dedicated to LAB-SYN. A billing reserve
of at least 5% is retained, never below the existing ledger reserve. If the
existing reserve is larger, the remaining frontier and dependent allocations
shrink in their 5:4 ratio; the 50% math allocation remains protected. If half
plus the existing reserve does not fit, activation fails.

With an ordinary 5% billing reserve, the resulting allocation is:

| Lane | Percent |
|---|---:|
| LAB-SYN-01 mathematics, including its revisions | 50 |
| FM03 round-one discovery | 25 |
| FM03 dependent revisions and other explicitly approved master research | 20 |
| Billing reserve | 5 |

The transaction checks held and settled costs against each cap before every
new generation reservation. No borrowing and no automatic reallocation.
A cost overrun freezes new reservations. Exact balances are available in
status. FM03 and LAB-SYN paid submission require activation, even if the
legacy master ledger exists. This guard applies only to the upgraded master
transport on that shared ledger, not other direct provider clients. A local
reservation estimate is not a guarantee against external provider charges.

An operator can correct an unused allocation with an explicitly authorized
fresh envelope. Bind the new balance receipt to the current allocation by
adding its digest as `supersedes_policy_sha256`. Run the same activation
command with `--supersede-unused POLICY_SHA256` and the fresh amount. The
transaction archives the prior allocation and cap. It preserves all usage
and refuses to supersede a policy with any subsequent requests.

## 2. FM03: smaller first wave

    python -m datagoblin.fable_frontier prepare --limit 12 --out runs/fm03/wave1

This chooses two configurations from each of the six hybrid families in
the existing prospective ranking. Preserve the rest for later waves and
reconcile every wave. Regenerate older unsubmitted plans because the
catalog digest changes when LAB-SYN is registered.

## 3. LAB-SYN mathematical dockets

| Track | Exact work problem | Deeper research objective |
|---|---|---|
| decision_monitor | Adaptive monitor purchases for a finite depth menu | Multi-action dark fibers, costed observability and optimal recurrent stopping |
| predictive_quotient | F2 pullback row-space and costed sensors | Typed action-word observability, decision-specific quotient and causal intervention |
| rank_allocation | Shared low-rank variants on cyclic and grouped words | Nonseparable directional sensitivity and BPD-guided physical rank budgets |
| prefix_liveness | Exact retained-frontier scheduling under a memory cap | Recurrent fixed-history reuse, verifier closure, proof DAG liveness |
| supervision_alias | GF(3) operator equivalence under sparse depth supervision | Depth anchors, structural aliasing and identifiability beyond terminal accuracy |
| gated_stability | Exact quadratic gate Lipschitz and accumulated error bounds | Connect residual gating, perturbation geometry, contraction and stopping margins |

The checked source context lives at configs/lab_syn_01/source_context.json.
It contains twelve inspected source pins and operator-authored notes. These
are finite discovery tasks, not historical Fable answers, and the task
contracts distinguish model proxies from real neural or Lean execution.
All finite targets are independently recomputed by a second exact method
(e.g., posterior-history enumeration, direct F2 signatures, basis-vector
execution, exhaustive retention paths, GF(3) basis trajectories, or
quadratic secant identities).

Do not launch the full allocation just because the runner is available.
As the active cross-lab research threads produce new mathematics, add reviewed
source notes through --extra-context. The file uses schema
dg.lab_syn01.reviewed_context.v1, approved_for_actor=true, no_gold_or_sealed=true,
reviewer, and a sources list. Each source contains track (or all), repository,
40-hex commit, path, 40-hex blob, note, and rights_basis. The operator must
verify actual source bytes, permissions and exclusions before providing the
notes; the runner validates the shape and binds the note contents, not
remote source authenticity.

    python -m datagoblin.lab_syn prepare --out runs/lab_syn/wave1 --effort medium --max-tokens 24576

This produces six public theorem dockets and a master-compatible plan.
Prepare only selected tracks with --tracks. For later evidence choose a
fresh seed, add reviewed extra context and inspect the complete plan. Reserve
high effort and 36k/64k output caps for difficult mathematical followups
after calibrating completion and checking costs.

Use the existing master submit/collect workflow with exact reviewed plan
hash, public input attestation and explicit wave budget. No actor-proposed
code is executed.

    python -m datagoblin.lab_syn freeze --packet runs/lab_syn/wave1/public/decision_monitor.json --ledger runs/master.sqlite --submission PLAN_SHA --out runs/lab_syn/monitor/r1
    python -m datagoblin.lab_syn observe --frozen runs/lab_syn/monitor/r1/frozen.json --out runs/lab_syn/monitor/obs1.json
    python -m datagoblin.lab_syn revise --frozen runs/lab_syn/monitor/r1/frozen.json --observation runs/lab_syn/monitor/obs1.json --out runs/lab_syn/monitor/r2

Freeze checks the raw archive, recomputes normalized provider result,
and binds the settled master receipt. Exact finite answers are scored
after freeze. The dependent packet carries the prior decision and verified
finite evidence plus a new seeded fixture. Broad proof candidates,
Lean theorem targets and native experiment proposals remain pending
independent proof review or execution. Fable's 1,000–3,000-word scientific
prints are research-only. New permitted curriculum data must be generated
and verified independently.

## 4. Verification

    python -m pytest tests/test_lab_syn.py tests/test_fable_master.py
    python -m datagoblin.lab_syn qualify --count 12 --out runs/lab_syn/qualification.json

Hosted CI runs budget guards, exact finite solvers and the prepare/freeze/
observe/revise pipeline. Mock responses are marked offline fixtures.
No provider secrets, paid generation, new model training, or Aleph weights.
