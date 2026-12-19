# GOBLIN GENESIS 02 and 07

This extension uses the bounded free-model client and journal from
[GENESIS01.md](GENESIS01.md). It makes two independently verifiable
behavioral studies. Neither pilot accesses hidden activations, executes
model-written code, deploys adapters or changes the original Agonist runner.

## GEN-02: research taste

A hidden hypothesis H has prior weights w_i. A proposed experiment j returns
a deterministic binary observation based on membership in a declared subset
of hypotheses. The experiment costs c_j. STOP predicts the MAP hypothesis
for unit reward if correct. The maximum remaining test count is one or two.

For support S and unused tests J, define the unnormalized value

    V(S,J,0) = max_{i in S} w_i
    V(S,J,d) = max(
        max_{i in S} w_i,
        max_{j in J} [
            V(S intersection M_j,J minus j,d-1)
          + V(S minus M_j,J minus j,d-1)
          - c_j sum_{i in S} w_i
        ]
    )

The empty-support contribution is zero. Dividing by the total initial
prior mass yields exact expected utility. The implementation uses rational
arithmetic, and tests compare the recurrence against an independently
normalized probability recursion and hand-solvable examples.

The policy chooses the first experiment or STOP. Scoring assumes optimal
continuation after that action. Thus this is an exact first-action regret
test, not an observed multi-step agent episode. The adapter is trained on
independent oracle labels. The evaluation compares frozen and trained Inky
at efforts 0.1 and 0.9 to STOP, random, one-step information gain with a
fixed cost penalty, one-step utility optimization and the exact finite-horizon
oracle. Report regret, utility, optimal-action fraction, parsing and output
tokens by horizon, with paired root contrasts. Positive label transfer
on this synthetic environment does not establish real-world research taste.

## GEN-07: conditional compute

For each reasoning task, collect one low-effort and one high-effort base
model answer with an identical 512-token completion cap. The router sees the
public problem, low-effort answer, cleanliness and generated-token count.
The high-effort answer and both correctness labels are excluded from its input.

The escalation label is positive exactly when

    high_correct - low_correct - 0.2 * high_output_tokens / 512 > 0.

Fit a single adapter at low effort on train roots. If all labels belong to
one class, stop before fitting. The policy chooses KEEP or ESCALATE; the
latter replaces the original answer with the independent high-effort answer.

On development roots, compare the two routers with KEEP, always escalate,
invalid-answer-only escalation, random escalation at each router's realized
escalation count, and a hindsight oracle that observes both outcomes.
The random control uses the same fixed permutation independently of outcomes.
Invalid router responses fail closed to KEEP and retain validity metadata.

Replay utility charges low-effort generation, router generation when
applicable, and high-effort generation when selected. All input-token counts
are reported separately. The label omits the router's sunk decision cost.
This is a counterfactual evaluation of a cached pair of samples: every
high-effort sample is collected, even if a simulated policy would skip it.
Actual provider savings and prospective conditional sampling are untested.
Repeated inference may have different outcomes; the hindsight oracle is
an optimistic retrospective reference, not an implementable policy.

## Operator commands

From the repository root:

```powershell
python -m pytest tests/test_genesis01.py tests/test_genesis02.py
python -m Agonist.genesis02 fixture
```

After confirming the provider's free-model availability and separately
billable storage terms, configuring TINKER_API_KEY privately, and qualifying
GEN-01's SDK, renderer and sampler path:

```powershell
python -m Agonist.genesis02 research --live --accept-storage-charges --out runs/genesis02-taste --train 32 --dev 32
python -m Agonist.genesis02 compute --live --accept-storage-charges --out runs/genesis07-compute --train 32 --dev 32
```

Defaults: one adapter per study, rank 8, four optimizer steps (8-row
batches), one epoch, 24-hour sampler TTL. The research pilot uses 128
sampling calls; compute uses at most 192 sampling calls at default sizes.
The latter includes 64 train counterfactual samples, 64 development
counterfactual samples and 64 router decisions. No paid model fallback.
Store each run in its own directory. Inspect result.json and the existing
journal before any scaling. A pending receipt or STOP file blocks new calls.
These are pilot sizes; do not claim confirmation without new independent
roots, matched budgets, replicated runs and uncertainty estimates.

## Follow-up gates

* GEN-02: expand to noisy evidence, heterogeneous likelihoods, costly
  interventions, observed sequential outcomes and exact policy regret.
  Connect to existing AGN/RLT research games only with split and utility
  receipts. Distinguish information gain from decision value.
* GEN-07: repeat base samples to estimate expected action utility rather
  than noisy single-pair labels; reserve a prospective test that issues
  expensive samples only on escalation; sweep costs; report Pareto
  frontiers including wall time and input costs. Add abstention and
  verification as explicit actions in future studies.
* Preserve verified records for Aleph curriculum review, with source,
  model and root identities. No automatic admission or public export.
