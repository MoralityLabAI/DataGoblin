# GODEL-RLT-09: quality-filtered acquisition and depth extrapolation

Date: 2026-12-05 Asia/Taipei. CPU synthetic monotone Horn deduction.
Five teacher and 35 student fits, with a byte-identical full replay.
No Lean replay, Goedel-V3 corpus acquisition, pretrained model fit or paid inference.

## Frozen design

Protocol written before training; PROTOCOL09.md SHA-256
3ca285326db29f24b35a9b87656e37dea1fae3a9db381ab8109748e67bdd48b1.
48 teacher, 64 student, 16 dev, 48 held roots; seeds start at
225000/235000/245000/255000/265000/275000. Held families consist of 16
each three_join, ancestor_tree and layered_ternary. Reused generator
families with fresh graphs. All 176 labeled core signatures are unique
within run and disjoint from RLT-06/07/08 signatures (not graph
isomorphism deduplication). All 176 root distances and 24 sampled
training intermediate distances agree with separate unpruned BFS.
673 teacher TRAIN states, 341 student single-demonstration states,
214 dev states, 1003 held bank states with 4356 productive successors.
64 original shortest proof demonstrations independently replayed.
Teachers have privileged exact oracle supervision on disjoint roots;
weak student objectives lack the full optimal-action sets. Shared
analytic productive-action mask.

Seeds 223,227,229,233,239, teacher seeds offset +10000. Same architecture,
teacher training, student update counts and temperature as RLT-08:
90 teacher updates, 120 student updates, 24 student examples/batch,
balanced 1/2/3 visits, AdamW .002; 5760 student example-visits per fit.
Student first-half baseline samples identical across arms. Second-half
uses baseline, soft teacher probabilities, shuffled within-state
probabilities, extra acquired state-actions, or privileged exact
optimal-set uniform probabilities. Extra arm samples with replacement.
Generation budget 1428 graph forwards per seed (equal to soft ranking
cost); greedy picks highest teacher successor probability, stochastic
samples at temperature one, filtered uses exactly the stochastic attempts
but admits only valid completed paths at most one action longer than
the original demonstration. Charge failed/truncated and quality-rejected
attempts. Independent set-based replay checks all completed proofs.
The filtered and stochastic attempt ledgers are asserted identical.
Their shared generation can be reused operationally; the experiment
accounts for each comparator separately and actually recomputes the
filtered ledger. All three acquisition arms use the same model,
root order, candidate enumeration, and cap of 12 actions per attempt.
Graph forwards are nominal example counts, not measured FLOPs,
elapsed time, or verification costs.

Frozen primary endpoint is direct greedy productive-mask policy
completion at V6 with shortest proof length +2 budget. Soft promotion
requires positive 95% paired root-bootstrap lower endpoints against
single, shuffled, greedy, stochastic and filtered. V3, exact length
and fixed-bank optimal choice are secondary. No held-depth selection.

## Results

Counts /240 (five repeated seeds over same 48 roots).
Exact means minimum action count; fw is graph examples evaluated.
| Arm | V3 complete | V3 exact | V3 fw | V6 complete | V6 exact | V6 fw |
|---|---:|---:|---:|---:|---:|---:|
| Value-search teacher | 202 | 88 | 10255 | 193 | 82 | 10279 |
| Single | 173 | 57 | 2138 | 109 | 34 | 2213 |
| Soft | 185 | 58 | 2122 | 116 | 32 | 2217 |
| Shuffled | 177 | 57 | 2136 | 137 | 39 | 2190 |
| Greedy proofs | 197 | 60 | 2115 | 123 | 41 | 2202 |
| Stochastic proofs | 170 | 39 | 2164 | 148 | 38 | 2186 |
| Filtered proofs | 172 | 45 | 2162 | 138 | 39 | 2196 |
| Full exact reference | 184 | 57 | 2123 | 134 | 34 | 2204 |

Per-seed V6 completion:
single 4/33/28/38/6; soft 15/15/21/34/31; shuffled 24/33/11/35/34;
greedy 7/38/35/7/36; stochastic 34/28/22/30/34;
filtered 17/29/26/35/31; full exact 17/34/29/29/25.
V6 family totals /80 each (three_join/ancestor_tree/layered_ternary):
single 34/29/46; soft 36/27/53; shuffled 44/40/53; greedy 38/32/53;
stochastic 43/45/60; filtered 46/35/57; exact 46/35/53.
Fixed-bank optimal action selections V3/V6, /5015:
single 4253/3461; soft 4351/3419; shuffled 4294/3897; greedy 4395/3385;
stochastic 4257/3976; filtered 4198/3880; exact 4366/3752.
Teacher V3 top1 1612/1705 on student states, 4649/5015 held bank.
Teacher training 26770 graph forwards and 53629 graph-example visits.
Soft labels cost 7140 extra successor forwards.

Primary comparisons: paired wins/losses, pp difference, descriptive
95% root bootstrap intervals (20000 resamples, NumPy seed 97; seed
effects held fixed):
| Soft V6 minus | Wins | Losses | pp | Interval pp |
|---|---:|---:|---:|---|
| Single | 48 | 41 | +2.92 | [-2.50,8.33] |
| Shuffled | 24 | 45 | -8.75 | [-14.58,-2.92] |
| Greedy | 45 | 52 | -2.92 | [-8.75,3.33] |
| Stochastic | 26 | 58 | -13.33 | [-20.83,-5.83] |
| Filtered | 26 | 48 | -9.17 | [-17.08,-1.25] |
| Full exact | 34 | 52 | -7.50 | [-13.75,-0.83] |

Promotion fails. The secondary V3 greedy advantage over single is
+10 pp [4.58,15.42] and over soft +5 pp [0,10.42].
Exploratory V6 stochastic vs greedy +10.42 pp [3.75,17.08];
vs single +16.25 pp [9.58,22.92]; vs filtered +4.17 pp [-2.50,11.25];
vs shuffled +4.58 pp [-0.42,10.00].
These intervals are descriptive, not simultaneous or independent-seed
population confidence guarantees. Greedy/stochastic comparisons mix
quality, novelty, and sampling distributions, not isolated factors.

## Generation ledger

| Arm | Spent | Attempts | Verified | Quality rejected | Admitted | Admitted steps | New states | Exact paths | Base duplicates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 7134 | 302 | 297 | 0 | 297 | 1673 | 403 | 227 | 113 |
| Stochastic | 7128 | 233 | 214 | 0 | 214 | 1779 | 1201 | 22 | 10 |
| Filtered | 7128 | 233 | 214 | 158 | 56 | 314 | 93 | 22 | 10 |

Five greedy and nineteen stochastic attempts failed, including five
budget-truncated attempts in each. Counts of novel states are summed
within seed. Filtered acceptance is a subset of stochastic validity,
so the raw receipt's all_attempts.accepted means goal reached, whereas
the aggregate accepted field means admitted to student training.
The common quality criterion uses the known demo length, not an extra
oracle query; since initial demonstrations are optimal, it effectively
bounds suboptimality by one step in this synthetic setup.
Greedy acquisition yields more shortest certificates but substantially
fewer novel states than stochastic. Filtering sacrifices novelty further
without clear V6 improvement. Depth-six student performance remains
poor relative to the search teacher. The plausible state-coverage
hypothesis needs a separate matched-novelty or controlled state
sampling experiment; the present comparisons do not establish causation.

## Next experiment

Freeze a direct test of coverage vs path quality: compare imitation
of verified optimal continuations from off-demonstration states against
imitation of the actual exploratory trajectory actions, while matching
the sampled state bank and charging relabeling costs. Cross this with
a matched-compute recurrent-depth schedule. Use development-only
configuration choice and fresh confirm families. Do not promote
a distillation strategy from the present evidence.

## Reproduction custody

Runner at research/goedel_rlt_09/quality.py.txt, exact Git blob
79c03db8d8e88915f9a4eae44366f63eefaedc75.
Archive contains exact dependency runners, prior receipts 06/07/08,
frozen protocol, raw receipt09.json, replay09.json and both logs.
Extract and run:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python quality.py > replay.json
A full second run completed with byte-identical JSON. The complete raw
receipt is retained in the chat archive rather than committed to GitHub.
SHA-256:
- quality.py: a15e0379c5f9aed7e68dbd617e9b23b1f0cf99793f19092d7694cf188d92e570
- receipt09.json/replay09.json: ef9eff4318353f1771d95daaace684eb1e41a80ee2d071ec4f9c122244fd294f
- GODEL-RLT-09-cpu-pilot.zip: feb14f3681adff8cbdb7c677e9b7419c83f14e425756c6cf96437031b24f8d83

Previous head 00893e4a00f1b10c38755a19598a574989ad844b passed hosted CI
(run 47451396170). New head needs its own verdict. V3 source custody
remains unresolved; no fresh source lookup was performed for this run.
