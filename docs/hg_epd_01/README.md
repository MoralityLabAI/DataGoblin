# HG-EPD-01: Hypergame Epistemic Dynamics

**Status:** Phases 1–5 completed on CPU (`0 GB` VRAM, peak RSS `308.9 MB`, `0` paid API calls, Aleph pretraining untouched). Full ranked research report, 24 trained checkpoints, exact verification receipts, `EPD-02..06` extensions, closed-loop policy receipts, and the verified `1.56M`-unique-token Aleph-tokenized corpus are published under `reports/hg_epd_01/`:
- [HG_EPD_01_RESEARCH_REPORT.md](../../reports/hg_epd_01/HG_EPD_01_RESEARCH_REPORT.md)
- [hg_epd_01_master_receipt.json](../../reports/hg_epd_01/receipts/hg_epd_01_master_receipt.json)
- [epd_extensions_receipt.json](../../reports/hg_epd_01/receipts/epd_extensions_receipt.json)
- [corpus_manifest.json](../../reports/hg_epd_01/corpus/corpus_manifest.json)
- Trained checkpoints: `reports/hg_epd_01/checkpoints/` (16 pilot checkpoints) and `reports/hg_epd_01/checkpoints_400/` (8 400-step scaling checkpoints).

## Motivation and historical boundary

DataGoblin PR #131, commit `bef2a805f4919ecd8342a5de3f48c4d5951e1fcf`,
contains the three Fable hypergame trajectories. Across their matched scored
coordinates, public state prediction improves substantially while first-seen
hidden trait estimates beat continual revisions. The three worlds share an
engine; the many coordinates are repeated measures, not independent games.
The original traces stay research-only. They are not training inputs or gold.

This new gym constructs independently specified finite worlds, not a
SweepWeave clone or a reproduction of the Fable experiment.

## World contract

An atom is (e,a,b,sA,sB) in {-1,+1}^5. e is an initially fair hidden
engine sign, a and b are initially independent fair NPC traits. NPC A knows
a and has one fixed noisy signal sA of b; NPC B knows b and has sB of a.
The private signals have known accuracy q. They are sampled once, so
repeated readings of a private signal are correlated conditional on a trait.
NPCs do not see the player's public cues or later observations.

The player receives noisy initial cues about a and b, the public channel
contract, and the known time of a possible engine-sign reversal. A query
produces a +/-1 protagonist increment and a +/-1 public reaction. Engine
increments are noisy with known accuracy conditional on e; action direction
and a declared reversal change their sign. NPC traits remain fixed in
this first implementation.

| Family | Public reaction |
| --- | --- |
| opaque | Independent fair sign, contains no trait information |
| direct | Noisy report of the selected trait |
| nested | Noisy reading of selected NPC's fixed private signal |
| confounded | Product of current engine direction and selected trait, plus noise |
| direct_shift | Direct report, engine reverses at a declared time |
| nested_shift | Nested report plus engine reversal (composition OOD) |
| confounded_shift | Confounded report plus engine reversal (composition OOD) |

Legal actions are STOP, consult A/B, and costly audit A/B (exact trait read,
limited budget). Consultation costs 1/64; audit costs 1/8. At STOP report both
traits; reward is mean binary accuracy minus accumulated query costs.
The behavior-policy dataset uses random legal queries, independent of truth.
Actual learned policies can stop and acquire evidence in a separate closed-loop
evaluation.

The first-order NPC posterior is q or 1-q depending on its private sign.
The expected second-order belief of A about B's belief in A is q^2+(1-q)^2
when a=+1, and its complement when a=-1. B is symmetric. These are explicit
latent epistemic targets, not a full recursive theory of other minds.

## Exact oracle

Maintain integer masses over the 32 atoms. Multiply by a likelihood
numerator over 64 and divide by the common gcd after each observed query.
The normalized posterior, public clock, budget and position form a
continuation-sufficient state for this specified interface. No claim that
the full posterior is minimal.

At depth h:
- STOP value = (max(pA,1-pA)+max(pB,1-pB))/2.
- Q(action) = -cost(action) + sum_o P(o | state, action) V(next, h-1).
- V = max over legal actions and STOP.

The full-horizon oracle is capped at three queries; default eight-turn
training uses one-step decision-value targets. This avoids mislabeling a
myopic decision as globally optimal.

The separate reference witness in
`reports/hg_epd_01/opaque_reference_receipt.json` uses an opaque
reaction law and misspecified IID update. For a hidden prior p=5/8, its
true posterior remains p. With Brier loss the excess risk of an estimate m
is exactly (m-p)^2. After eight fair but misinterpreted reactions, expected
hidden loss is 0.4165416465 vs the fixed Bayes loss 15/64. Independently
the engine prediction Brier falls from 1/4 to 7822371/39280132.
This result was computed with exact BigInt count enumeration and checked
with a separate Python Fraction path enumeration over all 511 binary
histories of lengths zero through eight. It is a constructive mechanism
witness, not an empirical Fable diagnosis.

## Training tournament

All training is CPU-only using actual PyTorch optimizer updates.

| Arm | Mechanism |
| --- | --- |
| stateless | Reinitialize slots at each observed turn, one transformer visit |
| gru | Persistent GRU controller |
| tied | Two persistent slots and weight-tied self-attention/FFN refinement |
| rlt | Remaining-time feedback schedule |
| damp | Constant matched nonfinal damping, final full update |
| selective | Tied recurrence with hard NPC-slot freeze on opaque consultations |
| terminal | Terminal-only belief supervision; transition and decision targets still per turn |
| no_value | Tied recurrence without value auxiliary |

An engine slot predicts engine state and next increment probabilities; the NPC
slot predicts hidden traits and nested beliefs. A value head predicts bounded
query/STOP values. The selective arm supplies the known opaque gate; it does
not claim to learn the gate. Other arms receive the same public channel
contract. Shared named initial weights and training root draw schedules
are matched within seed. Parameter and visit counts are reported; compute
is not automatically FLOP-matched. Compare inference depths 1,2,3,4,6
where applicable.

Four analytic baselines: exact posterior, frozen initial posterior,
last-observation-only, and misspecified IID direct-report filtering.
Scores distinguish posterior approximation, truth Brier and MAE, realized
increment Brier, nested beliefs, local decision regret and STOP rate.
Report root-level values, family strata and per-turn curves. Coverage is fixed.
The two OOD families are withheld mechanism compositions, not entirely new
primitives, and all generated panels are public development.

## Commands

From the DataGoblin checkout with the existing neural environment:

```bash
python -m pytest tests/test_hg_epd_01.py -q
python scripts/run_hg_epd_01.py witness
python scripts/run_hg_epd_01.py generate --split train --count 32 --out runs/hg_epd01/train
python scripts/run_hg_epd_01.py generate --split dev --count 24 --out runs/hg_epd01/dev
python scripts/run_hg_epd_01.py generate --split ood --count 24 --out runs/hg_epd01/ood
python scripts/run_hg_epd_01.py train --arms stateless gru tied rlt damp selective terminal no_value --seeds 137 163 --steps 100 --count 32 --eval-count 24 --out runs/hg_epd01/pilot
python scripts/run_hg_epd_01.py policy --count 8 --checkpoints runs/hg_epd01/pilot/tied-137.pt runs/hg_epd01/pilot/selective-137.pt --out runs/hg_epd01/policy
```

Use the installed package or PYTHONPATH=src. The CLI writes new directories
only. The training command has a soft wall deadline between updates and
evaluation depth cells; use the workstation's process-tree memory watchdog
for a hard limit. Start with --steps 2 --count 2 --eval-count 2 --horizon 3
--width 16 --seeds 137 to check integration. Do not substitute toy fixtures
for the actual data generation and training run.

Policy evaluation uses fresh seed-namespaced short worlds, identical latent
roots and keyed common random numbers at each action/time, never shares
hidden atom or posterior targets with the learned actor, and records realized
reward, audit cost, query count and exact conditional Bellman regret along
the realized path. The path regret includes the terminal classification
gap. Its expectation is the oracle-policy value gap; individual path regret
and realized reward are distinct quantities. The exact policy must have
zero path regret.

Historical audit (optional, independent of generation):

```bash
python scripts/run_hg_epd_01.py audit --traces reports/dg_rpg_01/hypergame_playthrough/fable_glass_concordat_trace.json reports/dg_rpg_01/hypergame_playthrough/fable_three_lanterns_curriculum_trace.json reports/dg_rpg_01/hypergame_playthrough/fable_vesper_exchange_quarantine_trace.json --out runs/hg_epd01/trilogy_baselines.json
```

The first-seen historical baseline uses each coordinate's first available
prediction and compares on the same scored cells. It is not an all-coordinate
initialization when first-turn coverage is missing.

## Corpus and claim boundaries

The independently authored generator emits public trajectory JSONL and
separate evaluator-only gold with exact rational conditional means, sampled
latent truths and decision values. The public file contains complete
histories for storage; actor features only read the prefix before action.
The data manifest has SHA-256 hashes and training admission remains pending
independent review. Never expose future observations or gold to an actor.
Root seeds and family holdouts are fixed; for stochastic tasks, identical
visible histories can legitimately have different hidden outcomes. Do not
mistake seed disjointness for semantic independence or sealed confirmation.

Next: independently verify tests, execute paired CPU pilots, report all
censored cells, and freeze a fresh family-disjoint panel before making a
mechanism or capability claim. Extend to latent trait drift, source
revocation, unknown channel reliabilities, adaptive interventions with
longer planning horizons, and learned internal halting only after the
baseline passes. Current STOP concerns external evidence acquisition.
No Fable material, API-derived label or generated teacher text enters
the student corpus.
