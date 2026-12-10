# SYNVAL-19: cross-domain synthetic-token economics

Public CPU development study, 29 November 2026. Four fresh paired initialization seeds (1600–1603), one shared symbolic autoregressive model per seed, four verified domains, nine policy outcomes per seed (36 rows). Eight additional dedicated-domain training trajectories with 16 measured checkpoints. All jobs completed, exact budget assertions passed. No production data admission, external model calls or paid credits.

## Tasks and independent labels

All records use a common 21-symbol vocabulary, with distinct domain marker and answer tokens. Serialize BOS, domain, seven payload symbols, QUERY, answer, EOS. Each record has eleven processed/shifted positions and two completion targets. No padding loss mask, no teacher reasoning. The full next-token objective includes prompt tokens.

| Domain | Task | Verification | Train/dev/test roots |
| --- | --- | --- | --- |
| math | Solve (((a*x+b)*c+d)*e+f)=g modulo 5; nonzero multipliers | Invert composition; independently enumerate all five possible roots | 750/125/125 coefficient tuples, all five RHS values grouped |
| register | Two binary registers, six operations: set, clear, XOR, swap | Explicit action tables checked at every prefix against structured register update | 768/128/128 operation words, all four starts grouped |
| game | Recharge-resource game, one to three offers | Reuse SYNVAL-14 Bellman and exhaustive action-sequence checks | L1 15/0/0; L2 165/30/30; L3 768/128/128 offer words, all six budgets grouped |
| repair | Given resource, cost, four prerequisite flags and a proposed action, choose the unique correct decision | Ordered priority rule checked against separate enumeration of all six allowed decision predicates | 360/60/60 state tuples, all six proposals grouped |

Game records with fewer than three offers use zero cost/reward sentinel pairs; actual costs and rewards are positive. Repair priority: reject when insufficient budget; otherwise repair the first unsatisfied prerequisite in control, source, split, evidence order; approve when all pass. The proposal is a supplied candidate, not an observed learner error. Its correct replacement is a deterministic function of the other fields. This is a small executable research-policy fixture; it does not test research taste, actual proof repairs or authentic research trajectories. Likewise math is finite-field computation, not Lean kernel checking. Game uses the earlier public recharge mechanics, not a new game family. All tasks are generated locally, and the exact oracle solves them without neural inference.

Deterministic public root partitions, disjoint within each task and length; all variants of a root grouped. 3,768 root groups, 19,560 distinct domain/context records across pools. Examples by split: math 3750/625/625, register 3072/512/512, repair 2160/360/360, game L1 90/0/0, L2 990/180/180, L3 4608/768/768. The full L3 game assessment can encounter shorter training suffixes during closed-loop execution. Some public resource-game roots may overlap previous campaigns; the split is disjoint within this campaign, not a cross-campaign hidden holdout. No independent external corpus or task-family generalization.

## Model and policy

Single shared causal GRU LM: embedding 32, hidden width 64, 20,853 parameters. Batch 64, deterministic CPU, full shifted-token CE, AdamW. Pilot 2048 updates at .003, 1,441,792 processed positions, 32768 sampled records per lane. Game lengths cycle 1/2/3 by update. Pilot weights and optimizer state copied to every continuation; lr .0003; paired independent lane RNG streams. No gate-based exclusions; report competence failures explicitly.

Each fixed arm has 512 updates, 360,448 processed positions, 32,768 records, 65,536 completion targets. Uniform quota = 16 per lane per batch. Lane enrichment quota = 40 for target lane and 8 for each remaining lane (62.5%/12.5%/12.5%/12.5%). All arms have identical training positions, optimizer steps and completion counts; different lane sampling quotas mean the exact sample sequence per lane is not matched. Relative to uniform, enrichment reallocates 135,168 positions to the named lane and removes 45,056 from each other lane. This is a finite reallocation contrast, not independent per-domain token marginal utility.

Two screened policies:
- Headroom selects lane with greatest 1 minus pilot development utility, charges one 5808-position screen, and retains 503 updates (354112 training positions; 359920 total). All four select math.
- Adaptive scores all four enriched arms after a 32-step probe, selects largest development mean satisfying >=0.2 pp mean improvement and <=2 pp degradation on every lane versus original, breaking ties in fixed domain order. If none qualify, retain original. Otherwise extend the selected branch to 366 total steps, and retain it only if another >=0.2 pp gain and original lane-retention guard pass; else roll back to its accepted 32-step probe. Every rejected branch and screen is charged. Each score uses the first 16 whole development roots per lane, including all root variants. This is an offline simulation sharing the precomputed fixed-branch trajectories; the chosen policy only consults the selected branch's later development score. The ledger counts the work a separate deployment would incur, not every research-control branch. Select and freeze all policies before final test evaluation. No-update is a zero-continuation-cost reference; uniform-at-adaptive-cost fills the adaptive charged budget with complete uniform training batches.

Screen size: math 80, register 64, repair 96 and game 96 episodes with three queries each, 528 model queries =5808 recurrent input positions. A query processes ten prompt symbols plus generated answer to check EOS, 11 positions total. Fixed final test has 625+512+360+3*768 =3801 queries, 41811 positions. Game uses model-emitted action and actual updated resource, no oracle actions inserted; invalid output terminates reward accumulation while scheduled query count is retained.

## Results

Primary utility = strict answer accuracy on math, register and repair; realized total reward divided by exact optimum on the three-offer game. Macro utility weights four domains equally. All values percent, averaged equally over four seeds.

| Policy | Math | Register | Game reward | Repair | Mean | Gain vs pilot (pp) | Charged positions | Gain pp / million positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No update | 19.2400 | 58.6914 | 92.4382 | 99.5833 | 67.4882 | 0 | 0 | — |
| Uniform | 19.3600 | 60.9375 | 95.0807 | 100.0000 | 68.8446 | 1.3563 | 360448 | 3.7629 |
| Math enriched | 19.1200 | 62.1582 | 94.9924 | 99.8611 | 69.0329 | 1.5447 | 360448 | 4.2855 |
| Register enriched | 19.2400 | 63.3301 | 95.2069 | 99.7222 | 69.3748 | 1.8866 | 360448 | 5.2339 |
| Game enriched | 19.4400 | 61.7188 | 95.7808 | 99.7917 | 69.1828 | 1.6946 | 360448 | 4.7013 |
| Repair enriched | 20.1200 | 61.0840 | 95.0303 | 100.0000 | 69.0586 | 1.5703 | 360448 | 4.3566 |
| Adaptive | 19.4000 | 60.5957 | 95.2699 | 99.7222 | 68.7470 | 1.2587 | 299860 mean | 4.1977 |
| Uniform at adaptive cost | 19.8800 | 60.7422 | 95.4087 | 100.0000 | 69.0077 | 1.5195 | 299552 mean | 5.0725 |
| Headroom | 19.7600 | 61.9629 | 95.1690 | 99.8611 | 69.1883 | 1.7000 | 359920 | 4.7233 |

Rate is aggregate paired gain over aggregate charged positions, multiplied by one million; zero-cost reference rate undefined. This is **percentage points of equal-weighted utility per million symbolic model positions**. It is not actual linguistic tokens, FLOPs, cash or cost-normalized teacher/verifier labor. Domain utility definitions, baseline difficulty and ceiling differ. Report components as well as composite. Position charges count training and inference equally despite different backward/forward costs.

Directional finite reallocation effects versus uniform, percentage points:

| Enriched lane | Math | Register | Game | Repair | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math | -0.2400 | +1.2207 | -0.0883 | -0.1389 | +0.1884 |
| Register | -0.1200 | +2.3926 | +0.1261 | -0.2778 | +0.5302 |
| Game | +0.0800 | +0.7812 | +0.7001 | -0.2083 | +0.3382 |
| Repair | +0.7600 | +0.1465 | -0.0505 | 0 | +0.2140 |

Register enrichment beats uniform mean in all four seeds (paired pp +.2021,+.8535,+.4143,+.6510); game enrichment also wins 4/4 (+.2109,+.4564,+.1541,+.5316). Math and repair each win 3/4. These contrasts include changes in all lane exposures and cannot isolate positive cross-domain transfer. Four shared-seed public development results support a hypothesis, not a statistical generalization.

Loss relative to pilot, defined as mean over seed/lane of max(0,pilot utility minus new utility) in pp: uniform .2729, math .1252, register .0831, game .0800, repair .0442, adaptive .0589, uniform-at-adaptive-cost .0200, headroom .1063. Retention is not guaranteed by average improvement. Exploratory sensitivity restricted to register/game (excluding failed math and saturated repair) gives mean pilot 75.5648, uniform 78.0091, register enriched 79.2685, game enriched 78.7498, adaptive 77.9328, cost-matched uniform 78.0754. The relative ordering is qualitatively similar. This restriction was motivated by observed competence, not a preregistered replacement primary endpoint.

Adaptive per-seed selections (seed 1600–1603): register, game, register, none; retained steps 32,366,366,0. Charged positions 360096,360096,360096,119152. Paired differences vs cost-matched uniform -0.3560,+0.7348,-0.3657,-1.0561 pp. On mean, adaptive loses by .2608 pp and wins only 1/4. The small screens are not reliable selection tools here. Headroom always targets the mathematically incompetent lane; any shared utility gain comes mainly from other lanes. High headroom is not evidence of learnability.

Repair pilot retains correct proposals 100% and corrects incorrect proposals 99.50%; uniform final 100%/100%. The proposed action is not required to compute the correct decision and may be ignored by the model. This nearly saturated rule-checking lane does not measure broader scientific competence. Game first-decision optimum / full episode optimum: pilot 89.616%/78.971%, uniform 90.267%/83.919%, game enrichment 91.178%/85.221%. Game-enriched realized reward 95.7808% exceeds greedy 86.5540%, below two-step planner 97.0484%; exact planner 100%. Planner has exact mechanics and is not compute-matched.

## Competence boundaries

Train-only frequency shortcuts chosen among unconditional, one-field and two-field tables by development accuracy, then score once on final test. Math 20%, register 40.625%, repair 78.333%. The math lane remains around chance; do not rank authentic math data from this result. To check whether shared capacity or insufficient lane exposure explains the failure, run separate math-only and register-only models at the same architecture and combined pilot+continuation total 1,802,240 positions. Same four seeds; lr .003 then .0003 with carried moments. This is an exploratory dedicated-lane control selected after inspecting the shared run.

| Domain | 1.442M train/test accuracy | 1.802M train/test accuracy |
| --- | --- | --- |
| Math only | 20.1267 / 19.8800 | 20.2733 / 19.0400 |
| Register only | 98.0387 / 97.6563 | 98.9176 / 98.5352 |

Even full-budget math-only training fails to learn the composed equation task at this model size and objective. This does not establish inherent mathematical difficulty or low value. Try competence-matched primitive modular operations, explicit intermediate supervision or a larger model before valuation. Dedicated register competence suggests strong sensitivity to available per-lane training exposure; the joint experiment does not establish that parameter sharing itself causes the gap.

## Cost ledger and next gate

Final main run physical training: 5,767,168 pilot + 7,208,960 fixed branches + 1,198,208 cost-matched uniform = 14,174,336 positions. Adaptive/headroom reuse fixed trajectory snapshots; they do not add physical training. Physical shared screens 23 x 5808 = 133,584 input positions, test scoring 36 x 41811 = 1,505,196. Dedicated controls: eight trajectories total 14,417,920 training positions, 16 measured marks. Total final main + dedicated physical training 28,592,256 positions; an earlier complete main run adds another 14,174,336 positions. Smoke training and separate inference/verification work are additional. Each dataset build independently verifies 19,560 records; number of oracle suboperations and verification wall times not separately metered. Zero paid calls. Raw generated data, private evaluation roots and model weights are not committed.

Next predeclare a competence-gated cross-domain study: qualify each domain against exact or strong shortcut controls before estimating utility; separate primitive competence, long-horizon reasoning and genuine retained skill. Use newly verified proof-state and research-repair interfaces rather than treating this toy math/repair fixture as representative. Add matched lane exposures or a dose series to identify actual transfer and estimate retention loss, test domain weights explicitly, and include generator/verifier cost in native units. Compare simple fixed quotas with a low-cost adaptive rule; do not deploy current ranking on Baby Goblin or change production token allocations.

## Reproduction

```sh
for s in 1600 1601 1602 1603; do
  python training/synval/cross_domain.py --seed "$s"
  python training/synval/cross_competence.py --seed "$s"
done
python training/synval/cross_domain.py --seed 90 --pilot 4 --steps 32 --probe 2 --roots 2 --smoke
python training/synval/cross_competence.py --seed 90 --pilot 4 --steps 2
```

Four complete final-source main runs and four dedicated-control runs exit zero; 36 policy rows and 16 dedicated marks; 9-row and 4-row final-source smoke tests pass, Python compilation passes. Earlier main run used a headroom control charged outside the cap; final source moves its training stop inside the cap, adds correct/incorrect-proposal diagnostics and freezes the shortcut table before test scoring. All non-headroom primary outcomes and adaptive selections reproduce exactly in the four final runs. Final source blobs cross_world.py 26ff09fee7870663f9c5705244b65876a0bb1c4f, cross_domain.py d6c507c6ccc63a50872be58500aae173c84e73f8, cross_competence.py 4189a66335ee07a4b195e87f959a0c09f369fb0a. Dedicated control executed against the earlier cross_domain module; its imported constants, LM and math/register classification behavior are unchanged in the final module. Main final workers elapsed 20.13–21.01 s and dedicated workers 19.51–19.89 s, up to four concurrent one-thread CPU workers; not end-to-end elapsed or CPU utilization. Previous hosted SYNVAL-18 CI and CPU smoke passed. Repository-wide pytest and Ruff unavailable locally/not run; updated hosted checks pending.
