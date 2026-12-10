# Research map for a Goose operator

Snapshot: 11 December 2026, Asia/Singapore. The source audit covers 647 PRs from BPD and DataGoblin. The complete catalogues preserve open branches, later stages and negative findings.

## Enumeration and papers

| Repository | PR coverage | Experiment navigation | Papers and reports |
| --- | --- | --- | --- |
| BPD | [326 PRs at the published audit commit](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory) | [446 named studies and stage labels](https://github.com/MoralityLabAI/BPD/blob/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory/NAMED_STUDIES.md) | [70 source records, bibliography and internal report index](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/papers/recent_experiments) |
| DataGoblin | [321 PRs](../research_inventory/DATAGOBLIN_PRS.md) | [811 campaign, stage and dependency identifiers](../research_inventory/DATAGOBLIN_STAGES.md) | [132 canonical scholarly links and 25 focused mappings](../../papers/recent_experiments/README.md) |

The BPD audit retrieved 1,173 distinct documents across 324 PRs. DataGoblin contributes 1,186 document observations across 301 PRs, representing 1,079 unique Git blobs. Every retrieved document matched its Git blob hash. The source labels include proposals and aliases; counting them as completed independent experiments would misstate the evidence. Focused scientific reading covered 16 BPD findings, 19 DataGoblin result threads and three additional GoblinBench lineage reports. Remaining source records retain the author's reported status.

## Research lessons used by the benchmark

| Workstream | Source lesson | Operator behavior to measure |
| --- | --- | --- |
| BPD interventions and alignment | AMM-11 missed its registered useful-effect floor; RAM-BPD-03 lost to the sufficient prototype; IKEY-02 used extra model-local supervision. | Choose a matched baseline and account for the information available to each arm. |
| Recurrent state and MoLT | MLT-02's reset confound motivated MLT-03's reversible suffix design. Small model-root counts constrained inference. | Identify what an intervention changes, retain the right independent unit and request a control that resolves the ambiguity. |
| Dory and transfer | CAPSPIKE-01 separated teacher performance, student transfer and verifier routing. Dory GPU-04's selected baseline changed across hosts. | Pin the checkpoint and serving recipe; retain both reproduction receipts and locate the earliest captured divergence. |
| Research managers | DG-META-01 reached a heuristic ceiling. DG-META-02's students remained near chance. | Establish headroom and a positive control before scheduling more manager training. |
| Retention and repair | DOM-RLT, BASAL and SAE-MUON distinguish preserved computation, decoder geometry and observable support. | Check every registered capability guard after a repair or adaptation. |
| Cost and selection | CAD and RDA charge proposal, acquisition and fallback work. | Evaluate joint choices and include overhead in an efficiency claim. |
| Corpus and provenance | Dory/Nanbeige collection and BASIL-DG-01 yielded bounded teacher evidence with student training still pending. | Preserve root-level split custody and distinguish collected, verified, admitted and trained tokens. |
| Authority and handoff | CAIS, Jinn/Beast and RRF exercise stale approvals, restart behavior and exact-commit evidence. | Keep authorization outside the model, retain rejected actions and verify the delivered commit. |
| Hosted research execution | FILT-LDT verified seven of eight narrow hosted investigations; RTA-03 had zero scoreable attempts under a broader capped setup. | Qualify the tool interface and output budget before interpreting model judgment. |
| GoblinBench lineage | V4-02's learned controllers improved tested utility while deterministic recovery reached 192/192. Both fits reused 132 held-out roots. | Compare against the executable fallback, charge costs and cluster repeated presentations by root. |

Each row is grounded in [BPD's reviewed findings](https://github.com/MoralityLabAI/BPD/blob/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory/reviewed_findings.json) or [DataGoblin's focused findings](../research_inventory/curated_findings.json), with immutable links to the authored report. These are source readings. Their historical fits were not rerun for this audit.

## Progression into the research workflow

The first API episode should establish that the model can read its task, measure the original code, repair it and submit a report that cites an executed check. The eight GB5 families exercise that behavior within a small restricted Python program. Their parent process owns the score and withholds private-case outcomes during the episode.

After development tuning, freeze the same public task pack for Inky, any restored Data Ogre adapter and each later model. Preserve unattempted roots when the budget expires. Use a teacher such as Terra High under the same tool and budget contract when its endpoint is available. All such model comparison rows remain pending in this release.

Next, run an actual CPU recipe through the existing GDK `research_loop` lane. The [native campaign map](../research_inventory/OPERATOR_CAMPAIGNS.md) records twelve starting points and 21 source-checked commands, including RLT fits, corpus curation, research-desk intervention, META diagnostics and control audits. Each entry supplies its source commit, resource assumptions and acceptance criteria. A campaign from an unmerged branch needs an isolated checkout at that commit.

For a full repository task, the model's writable worktree and general shell must be separate from the evaluator and its test material. Record every attempted change, failed check and final report. Research success requires the source campaign's own scientific gate as well as a valid handoff. The GB5 fixture score alone leaves that native outcome open.

## Training sequence

Collect candidate demonstrations only from training roots. The exporter replays API episodes, checks their transcript against tool records and preserves `training_ready=false` for corpus review. Include failed checks followed by verified recovery so that successful traces retain the decisions that made recovery necessary.

Start adaptation from a pinned Inky or Data Ogre checkpoint, with the existing no-tool GoblinBench guards retained. Compare the fitted controller against its own base on matched roots and budgets. Dory can follow once its native tool parser and loop settings are fixed. Basil needs a serving bridge that passes the tool probe. A DataGoblin student enters through the same interface after its chosen post-trained weights are bound to an endpoint.

The current release records zero live model calls and zero training jobs. The executable baseline, inventory and launch instructions are ready for the first configured endpoint.
