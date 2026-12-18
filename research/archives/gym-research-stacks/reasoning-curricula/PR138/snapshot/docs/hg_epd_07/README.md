# HG-EPD-07: gated recurrent execution under dynamic epistemic uncertainty

**Parent:** HG-EPD-01 / PR #135, commit 5f1cc5ec43a56dd3461b6d4983fa27e593badfd8.
**Purpose:** distinguish learned selective belief updates, dynamic latent inference,
full-horizon evidence acquisition, and actual internal recurrent stopping.
**Status:** implementation and regression suite; independent exact reference
executed. Full Python/torch checkout tests and tournament pending.

## Architecture and data recipe

Connects to the existing Loop Schedule Algebra / LSA-WR-01 design language:
A=(S,Phi,w,rho,g,sigma,pi). This is an explicit dynamic extension, not a claim
that the finite-word LSA parser can compile adaptive schedules.

- S: current immutable public features x, mutable engine slot E and agent slots
  A,B. Each agent slot carries trait and source-reliability estimates.
- Phi: one physical tied attention/FFN proposal block U, shared gate G,
  encoder, belief/transition/Q readouts, and separate internal halt head.
- w: at each external observation, execute U with gate feedback between one
  and four times; the internal clock exits on a predicted net improvement
  threshold. The external policy chooses STOP or a legal query.
- rho: z'=z+sigmoid(G(z,U(z,x),x))*(U(z,x)-z), with scalar gates per slot.
  This is a bounded interpolation coefficient, not a contraction proof.
- g: full backpropagation during training.
- sigma: supervised posterior, transition and action-value targets at each
  internal visit; separate halt target at nonfinal visits.
- pi: carry the selected exit state into the next external observation.
  No state carry across independent roots.

Train with independently sampled carry lengths from {1,2,3,4}, including a
depth-one anchor. Per-visit labels are exact conditional means, not a proof
that any individual recurrent step implements Bayesian filtering. The halt
target at visit k is max over j>k of the detached prediction-loss decrease
minus 0.001*(j-k). This is a retrospective training target on a particular
latent prefix, not an exact Bellman oracle for internal computation. Train
with mixed carry depths, and test genuinely adaptive carry at inference.
External Q is supervised separately.

## Worlds and exact gold

Latent atoms (e,a,b,rA,rB) range over 32 sign tuples. The two source types
are hidden persistent Bernoulli variables. Their channel accuracies and
prior are public; these values vary across generated roots. In dynamic
families, agent traits flip independently with known hazard after each
query observation. The realized flips are hidden. Consultations emit a
noisy engine increment and a source report; audits reveal a trait before
the flip, then the hidden state transitions. STOP reports both current
traits, with no further transition. Consult costs 1/64; audit costs 1/8.
The allowed intervention set is public. The horizon is three queries.
The actor receives the announced future channel schedule.

Six ordinary families train and two compositional shift families are held
out. Cross-source reports are proxies for other-agent evidence; this version
does not implement the original nested private-belief hierarchy or native
SweepWeave. Distinct seed IDs are not proof of semantic disjointness.

Integer-mass HMM update:

1. Multiply by the joint observation numerator over 64.
2. Propagate through the independent trait-flip transition.
3. Normalize by gcd; compute the exact observation probability.

Bellman recursion respects the restricted action set at **every** future
node. STOP value is Bayes-optimal two-trait Hamming accuracy. The full
oracle is exact on this horizon. The myopic label uses a one-query horizon
but shares the same environment and sampled histories.

Independent Python Fraction observation-tree enumeration was executed
outside the implementation, and the pinned results are in
reports/hg_epd_07/independent_exact_reference.json. In one static direct
consult-only world, Q_stop=3/4, Q_consult^1=47/64, and
Q_consult^3=793/1024. Thus one-step planning stops but full-horizon planning
consults. A dynamic confounded witness and opaque invariance witness are
also included. The regression suite checks the implementation against
those exact values and a separate forward HMM enumerator.

The restricted continuation audit compares exact observation-and-report-
utility tree signatures with scalar Bellman Q-vector classes. A scalar
value collision does not certify an online state quotient. Report
utilities include every possible terminal report, so equivalent signatures
preserve decisions and payoff predictions under this finite interface.

## Registered tournament

Seven arms share width, physical block and readout schemas, seed, examples,
optimizer and number of training visits. Some gate weights are allocated
but inactive for controls; distinguish allocated parameters from active
training parameters in later scale studies.

| Arm | Gate | External value target | Internal supervision | Carry |
| --- | --- | --- | --- | --- |
| learned_full | learned | full horizon | every visit | mixed |
| learned_myopic | learned | one-step | every visit | mixed |
| constant_full | constant 1/2 | full | every visit | mixed |
| direct_full | unconditional | full | every visit | mixed |
| hard_freeze_full | opaque static freeze | full | every visit | mixed |
| learned_terminal | learned | full | final visit only (halt auxiliary remains) | mixed |
| learned_fixedcarry | learned | full | every visit | full depth |

Evaluate fixed 1/2/3/4, actual adaptive, and an offline random-depth control
with the same visit histogram at each time as the adaptive execution.
The latter is a cost-matched diagnostic, not a deployable policy. For learned
gates, permute genuinely recorded gates across other roots at the same
time and visit, then re-execute with identical learned weights. No target
or future-time donor gate is used. The gate permutation is a post-fit
intervention, not a separately trained arm.

At inference the active batch is compacted; the proposal block is invoked
only on unhalted examples. A forward hook test independently counts the
actual batch size of each block invocation. The selected exit is carried
forward rather than gathering an early readout from a full-depth trajectory.
Record both block invocations and per-example visits, wall time and
prediction quality. Skipped visits need not translate into proportional
wall-time savings. Report timing with appropriate hardware profiling.

Closed-loop evaluation runs all policies on the same fresh roots with
keyed common random numbers. Trait transitions are keyed by root/time,
observation randomness by root/time/action. Exact expected conditional
regret includes the terminal report gap; reward is realized per trajectory.
A correct exact policy has zero conditional regret on each path.
Compare full-horizon vs myopic supervision, actual adaptive vs fixed
depth, gating and carry controls, and exact/myopic/frozen analytic policies.

## Execution

From a checkout at the PR head, in the existing CPU neural environment:

    python -m pytest tests/test_hg_epd_07.py -q
    python scripts/run_hg_epd_07.py audit --out runs/hg_epd07/continuation_audit.json
    python scripts/run_hg_epd_07.py train --arms learned_full learned_myopic --seeds 137 --steps 2 --count 1 --eval-count 1 --policy-count 1 --width 16 --batch-size 2 --wall-seconds 300 --out runs/hg_epd07/smoke
    python scripts/run_hg_epd_07.py train --steps 200 --count 32 --eval-count 16 --policy-count 12 --seeds 137 163 --out runs/hg_epd07/pilot

Seven arms x two seeds = 14 registered fits. Default closed-loop panel is
96 fresh roots per policy. Full-horizon Fraction enumeration and policy
evaluation add CPU work; use the workstation process-tree RAM watchdog.
Wall deadline is soft between stages, not a hard interrupt inside exact
enumeration or a policy panel. If censored, preserve the incomplete receipt.
Run the 400-step exposure ladder only after checking the pilot.

Export independently generated train/dev/OOD packs separately:

    python scripts/run_hg_epd_07.py generate --split train --count 32 --seed 20261207 --out runs/hg_epd07/pack_train
    python scripts/run_hg_epd_07.py generate --split dev --count 16 --seed 20261207 --out runs/hg_epd07/pack_dev
    python scripts/run_hg_epd_07.py generate --split ood --count 16 --seed 20261207 --out runs/hg_epd07/pack_ood

Optional --tokenizer points to the frozen Aleph tokenizer JSON. The
manifest records its SHA-256 and actual serialized token counts; compare
the digest against the known Aleph pin. The gold file remains separate
from actor context. Never put dev/OOD into training. No Fable outputs,
forecasts or generated teacher explanations enter these datasets.

No API calls. CPU only. No live Aleph changes. The existing 10M-token
hold remains in force until full-horizon targets, structural deduplication,
independent oracle audits and actual adaptive execution have passed
a prospective comparison. Link the resulting empirical architectural
records to LSA-WR-01; no unsupported LSA dynamic-compiler claim.

## Promotion criteria (proposed; preregister before executing)

- Exact receipt matches; no illegal actions, nonfinite losses or future
  leakage; hook confirms physically skipped visits and selected carry.
- Learned gate reduces static opaque drift versus direct update without
  worsening dynamic trait tracking; compare actual-gate shuffle.
- Full-horizon supervision improves paired path regret versus myopic at
  matched fixed depth and report costs and failures.
- Adaptive execution reduces actual visits at comparable regret and Brier;
  compare with matched random-depth allocation and fixed-depth frontier.
- Repeat on fresh seeds and structurally separate mechanism compositions;
  do not treat this public pilot as a sealed confirmation or assert transfer
  to the 1B Aleph model.
