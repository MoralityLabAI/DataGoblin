# FABLE-MASTER-03: compositional research frontier

FM03 combines mechanisms from the pinned research portfolio in six finite
synthetic worlds. It creates **new work problems**, rather than asking Fable
to repeat existing reports. These are bounded abstractions, not direct
native BPD, Lean, Floodgates, or Storyworld runs.

| Hybrid | Four varied factors | Exact objective |
|---|---|---|
| BPD × HG-EPD | channel geometry, dependence, query cap, prior skew | Bayes MAP inference minus probe cost |
| LSA × ProofCompactBench | DAG topology, weights, memory cap, switch cost | live allocation and schedule cost |
| EvalMath × Floodgates | draft quality, judge dependence, compute cap, false-acceptance cap | risk-constrained speculative utility |
| Compactification × GoblinBench | transition geometry, observation aliasing, horizon, refinement price | finite continuation-equivalent partition cost |
| HORN-GATE × RLT | proof-height prior, label channel, supervision cap, depth span | expected exact height identification minus supervision cost |
| SelfModels × TRM | latent dynamics, feedback reliability, compute cap, switch cost | dynamic regime inference with fixed action word |

## Design

Six families × 32 discovery configurations = 192. Another 32 development
and 32 reserved-interaction configurations give a total of 256. Each family
has four factors with four levels. Discovery covers all 95 eligible pairwise
factor interactions out of 96; the first-two-factors (3,3) combination
is excluded throughout discovery, including intervention packets. Development
and reserved interactions are host-only. Greedy coverage gain ranks discovery
before any exact outcomes are inspected. This is a design-coverage proxy,
not a measured expected information-gain score.

Every offered work problem has two independently implemented exact evaluation
methods, rational utilities, and a finite legal menu. One-factor interventions
cycle a registered factor to the next level, with the same generator seed.
Geometry changes can alter several derived quantities, so these are controlled
generator interventions, not necessarily isolated causal parameter changes.

## Prepare a wave (zero API calls)

From the DataGoblin repository root:

    PYTHONPATH=src python -m datagoblin.fable_frontier prepare --limit 12 --out runs/fm03/wave1

Choose another disjoint discovery slice using --offset. The full discovery
roster is 192, with no paid calls during preparation. The generated
plan.json is compatible with the FABLE-MASTER-01 submit/collect commands.
Keep roster.private.json and qualification/corpus files host-only.
Review the public prompts and the plan digest, reconcile the common ledger,
and authorize an explicit wave ceiling before submitting. See
docs/fable_master_01/README.md. Appending the new campaign changes the master
catalog digest; regenerate unsubmitted plans on this branch.

## Freeze, independently execute, and revise

Fable returns a bounded decision object and a 600–2500-word public scientific
print. The object includes exact choices and rational value predictions for
the base world and a selected intervention; a typed architecture; a concrete
family mixture and supervision objective; predicted costs and held-out
accuracies; a hypothesis and a falsifier.

    python -m datagoblin.fable_frontier freeze --packet runs/fm03/wave1/public/ROOT.json --ledger runs/master.sqlite --submission PLAN_SHA --out runs/fm03/ROOT/r1
    python -m datagoblin.fable_frontier observe --frozen runs/fm03/ROOT/r1/frozen.json --out runs/fm03/ROOT/obs1 --fit
    python -m datagoblin.fable_frontier revise --frozen runs/fm03/ROOT/r1/frozen.json --observation runs/fm03/ROOT/obs1/observation.json --out runs/fm03/ROOT/r2

The freeze path checks native request identity, raw archive digest and
settled master receipt. No provider-generated code is executed. The CPU
verifier scores the optimal-action choice, regret and exact forecast error.
The optional fit runs real PyTorch AdamW updates, four cells crossing
candidate/cyclic architecture and candidate/uniform recipe at common
allocated parameter and visit counts. It records actual attention key slots
and gradient visits (not exact FLOP matching). Architecture proposals use a
bounded LSA-style local attention implementation with two workspaces, up to
four shared modules and 1–12 visits. It is not a general native LSA compiler.
Gate parameters are allocated even for controls. Auxiliary targets are
normalized final action utilities rather than actual proof traces.
Training examples come only from independently solved discovery fixtures.
Per-root repeat caps bind both recipes and the common update count.
A family mixture and low-factor-first order are executable, while the large
token target is a prospective quota, not measured unique data.

The second packet excludes the previous intervention and includes the actual
independent discovery observation and optional development aggregate. Held-out
neural results stay in the evaluator report. Freeze and observe the second
response using the same command pattern. No automatic paid continuation.

## Independent corpus and offline qualification

    python -m datagoblin.fable_frontier qualify --all-interventions --out runs/fm03/qualification.json
    python -m datagoblin.fable_frontier export --out runs/fm03/corpus

Public/gold files are separate. Export and learner discard exact duplicates
under canonical action-order normalization, reserving evaluation examples
first. This is not a general semantic-isomorphism audit. No teacher text,
forecast, or answer enters independent labels. No corpus admission or
pretraining update occurs. Scaling to a measured token budget, native gym
transfer, and sealed structural confirmation require additional work.

The focused CI checks the roster, exact utilities, holdout firewall, native
master planning, mock freeze/observation/revision, and real CPU optimizer
steps. No secrets, provider generation, GPU use, or Aleph weight changes.
