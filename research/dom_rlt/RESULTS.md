# DOM-RLT-03 development results

**The promotion gate failed.** In the registered 72-fit GitHub CPU run, all three direct predictive candidates scored **0/256** on the depth-six primary endpoint. Exact node supervision led the direct comparison with **3/256**. The three predictive candidates tied, so the registered ordering advanced the path objective to the feedback cross for development only. The confirmation population stayed unopened and Aleph-100M and larger adapters remain gated. [CPU workflow run](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47367360441) [Audited receipt](development_ci.json)

## Native and curriculum endpoints

The primary requires both siblings' terminal nodes correct. The denominators pooled across four independent paired fit seeds are 256 sibling pairs and 512 branches per arm, on the same 64 development roots per seed. The table is descriptive.

| Direct objective or selector | Both correct / 256 | Single-branch accuracy |
| --- | ---: | ---: |
| Terminal | 0 | 13.87% |
| Exact intermediate | 3 | 17.38% |
| Explicit mode | 1 | 14.45% |
| Marginal | 1 | 15.23% |
| Shared correction | 0 | 13.67% |
| Path, uniform | 0 | 13.67% |
| BPD-selected correction | 0 | 12.70% |
| ECTL | 0 | 15.43% |
| Path, random | 0 | 15.63% |
| Path, highest loss | 0 | 16.80% |

Each arm executed 128 updates with 1,536 exposed pairs and 3,072 scored candidates per seed. The ECTL tie on paired accuracy persists at equal accounted work. Each rectified arm scored zero paired successes. Flat damping produced one success when applied to the transport clock for path correction and one when applied to the answer clock for exact supervision. Direct exact supervision had three. These floor-limited outcomes provide little resolution for clock and curriculum comparisons. BPD had the lowest direct native NLL at 2.040 nats, alongside zero paired successes.

## Mechanistic measurements

For depth six the exact query-signature quotient kept 796 of 797 reachable node-mode states after conditioning on the current node, and uniform-history conditional predictive information was 0.546 nats. At depth four it kept all 536 states with 0.464 nats of information. These counts describe exact oracle states on the registered development roots. The paired neural mode-probe lower bounds were below zero at the final checkpoint in every arm. A below-zero variational bound reflects the probe's cross-entropy and leaves the true information unresolved. We did not estimate the compression of the learned hidden state under an optimal decoder.

Under explicit mode supervision, the depth-six prefix probe went from 45.9% initially to 44.7%. Exact supervision reached 50.2% and path correction reached 46.3%. For the path arm the transport swap achieved 13.7% accuracy on the independently verified donor target, versus 13.1% under the equal-dose random edit. The BPD arm reached 12.7% versus 12.9%. Mode-direction ablations gave little change in native NLL relative to equal-dose controls. Physical head removal preserved native logits bit for bit across all checkpoints. These small differences leave causal mode transport unsupported at this budget.

At the last checkpoint, the BPD arm's local sensitivity agreed with the ordering of observed held-out virtual SGD gains on 52.7% of comparable candidate pairs, versus 59.8% for update gradient norm in a descriptive reanalysis. Concordance for the path arm was 59.8% versus 48.2% for gradient norm. The differing arm results and small four-seed comparison leave prospective predictive utility unresolved.

## Reproduction and resource receipts

The Linux CI rerun independently matched 36 historical fits and 72 checkpoint rows. Native accuracy matched exactly. The maximum discrepancy across auxiliary cross-entropies was 0.00000215 nats. Each historical negative is preserved in the archived report. The DOM-RLT-03 development process took 205.50 seconds wall time and peaked at 428,228 KiB resident memory with a 4 GiB virtual address limit. The verifier passed the paired-fit grid, score and decision recomputation, head-removal equality and norm-matching checks. No LLM calls or paid API calls were made. [Historical Linux receipt](history_ci_replay.json) [Development receipt](development_ci.json)

The 1,314 archived pairs remain in Git. Two transition implementations independently verified the 10,512 expanded train-only trajectories exported in CI. DataGoblin curation admitted all 10,512 candidates across 714 lineages, with zero split collisions or rejections. The curation receipt retains the pipeline's separate production-admission status. [CI artifacts](https://github.com/MoralityLabAI/DataGoblin/actions/runs/47367360441#artifacts)
