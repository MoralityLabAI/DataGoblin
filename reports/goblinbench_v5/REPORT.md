# GoblinBench v5 release and research audit

Date: 11 December 2026, Asia/Singapore.

## Delivered work

The release adds an executable research-workflow benchmark to DataGoblin and publishes a source audit across 647 BPD and DataGoblin PRs. It includes the model API runner, a Goose MCP extension, four recipes in the existing GDK lane and a route into twelve existing research campaigns.

The DataGoblin base is `f76c5ada1a2f85c92c60a29e611965652faa1c94`. The companion BPD audit is published at [`2c43f053e69e463390e7868f48528c4a3ba0fb48`](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory), with verified tree `4070ff3b5785004aa523142aad3b371d4f192b5e`. [BPD draft PR #347](https://github.com/MoralityLabAI/BPD/pull/347) holds that audit for review.

## Audit coverage

| Measure | BPD | DataGoblin |
| --- | ---: | ---: |
| PRs | 326 | 321 |
| Merged | 173 | 126 |
| Open | 149 | 195 |
| Closed without merge | 4 | 0 |
| Changed-path observations | 11,489 | 9,496 |
| Retrieved document records | 1,173 distinct documents | 1,186 observations / 1,079 unique Git blobs |
| PRs with retrieved documents | 324 | 301 |
| Named study or stage labels | 446 | 811 |
| Focused result readings | 16 | 19, plus three GoblinBench lineage reports |
| Paper coverage | 70 source records | 132 canonical scholarly links / 25 focused mappings |

The source labels include aliases, dependencies and proposed stages. A count of independent completed experiments requires the execution state in each source report. The complete [DataGoblin enumeration](../../docs/research_inventory/README.md), [BPD enumeration](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory) and [cross-repository research map](../../docs/goblinbench_v5/RESEARCH_MAP.md) retain those distinctions.

Papers were collated as primary-source links, metadata and source associations. Explicit citations and inferred relationships have separate fields. BPD includes 43 primary metadata checks, while DataGoblin has 22 primary title checks among the 25 focused mappings. The unresolved iKey identity and challenged LoRAcles source remain marked in BPD's index. Internal authored reports and possible manuscript groupings have their own indexes. Historical model results were read from pinned reports; this release did not repeat those fits.

## GoblinBench v5 protocol

The eight families cover root-level statistics, the scaled LoRA update, synchronous recurrence, split custody, discrete budget allocation, certificate recovery, restored-checkpoint identity and retention guards. Every task supplies a small faulty program, four public examples and a written contract. Sixteen additional cases are scored by the parent process after submission. These assertions belong to one root.

The operator must read the task and program, run the baseline before editing, repair the source and execute the public checks. Its report cites the latest check and source digest. The score also requires private-case success. Failed checks stay in the trace and incomplete runs receive a terminal status. The worker accepts a bounded Python subset in an isolated subprocess with POSIX resource limits. Linux or WSL is required.

The procedural generator and reference repairs are public. Fresh inputs can assess workflow generalization within these families. Independent scientific confirmation needs a separate frozen task construction process. The [specification](../../docs/goblinbench_v5/SPEC.md) states the scoring and information contract.

## Executed validation

| Check | Observed result |
| --- | --- |
| Full DataGoblin pytest suite | **858 passed, 20 skipped**, no failures or errors; 74.43 seconds |
| New GB5 tests within that suite | **55 passed** |
| Full-repository Ruff | **All checks passed** |
| Scripted GB5 workflows | **32/32** passed across eight families |
| Independent workflow replay | **32/32** replayed; **256** tool actions matched |
| Private assertions during scripted runs | **512/512** passed, grouped under 32 roots |
| Preserved failing baselines | **32** failed check records retained |
| DataGoblin source audit | **1,186/1,186** retrieved documents matched their Git blob hashes |
| Native campaign source audit | **21/21** commands matched their pinned source; twelve campaign entries |
| BPD published bundle | **14/14** file hashes, both deterministic renderers and source/pin checks passed |
| Live inference and training | **Zero** calls or jobs |

Seven skip records came from collection-level skips, one from the absent vramorama client, nine from the absent optional `verifiers.v1` module, and three from the absent optional torch module. One warning concerns the installed AnyIO plugin's use of a pytest alias scheduled for removal. These skips remain visible in the receipt.

Validation used Python 3.12.16, pytest 9.2.0, Ruff 0.17.7, NumPy 2.3.5 and autograd 1.8.0. The local HTTP tests exercise a full native-tool workflow using scripted server responses; a subprocess test exercises MCP framing. They also check incomplete usage, credential echo rejection, malformed calls, shared suite budgets, provider/transcript tampering and train-only export. The GDK test executes its registered staging recipe.

Review found evaluator failures involving an oversized numeric return and malformed non-JSON tool arguments. Both now produce recorded failures with regression coverage. Additional checks cover empty episodes, altered scores, forbidden worker syntax and private-case memorization. An existing Ruff F402 in `creative_induction/teacher.py` was fixed by renaming a loop variable that shadowed an import; its behavior is unchanged.

The compact receipts are [validation.json](validation.json) and [replay_validation.json](replay_validation.json). Full generated task directories and raw conversation fixtures remain local. Reproduction regenerates their public inputs from the committed code.

## Model readiness

| Candidate | Available in this release | Remaining runtime dependency |
| --- | --- | --- |
| Inkling Mini / restored Data Ogre | Tinker profile, native tool probe, direct API loop, Goose custom-provider renderer | Valid account credential, current model availability and exact restored sampler identity |
| Dory | OpenAI-compatible profile and documented native-tool serving settings | Explicit running endpoint, checkpoint revision, quantization and loop/cache settings |
| Basil 1B | Explicit profile and inference-runtime notes | A working native-tool serving bridge and its readiness result |
| Post-trained DataGoblin | Common provider interface and replayed training-candidate export | Chosen student weights, serving endpoint and runtime qualification |
| Terra High comparison | Same task pack and tool contract can be used by a configured reference provider | A bound endpoint with matched execution settings |

This host has no configured Inky/Tinker key and no Goose executable. The new model score cells remain pending. The upstream Goose recipe was checked against source at `1e8021b9d08d997240476e260dbf1ffa71e63626`; installed-build recipe validation and tool inventory are still required. [Provider instructions](../../docs/goblinbench_v5/PROVIDERS.md) document the evidence and setup.

The example API budget allows 24 requests across an entire suite. Start with one episode, inspect truncation and tool behavior, then set a suitable explicit suite allowance in an operator-owned configuration. Missing provider usage stays unknown. The tool server and API loop use the same evaluator; a Goose transcript needs its own schema-checked ingestion before it can enter training. Current export accepts replayed successful native-API training roots and marks every candidate `training_ready=false`.

## Why the next trial uses actual execution

The audited [FILT-LDT source](https://github.com/MoralityLabAI/DataGoblin/blob/7e961ee4ada687eed5ffb9dd5c54b660eaa1993d/docs/FILT_LDT_19_RUN_PROMPT.md) reports seven verified investigations and one abstention from eight hosted tasks. Strict replay admitted five trajectories. The [research-desk report](https://github.com/MoralityLabAI/DataGoblin/blob/ebb0b6771bc151b5a4a4589f77a0e3b55488ef0a/docs/research_desk_results.md) records 29 capped generations and one timeout among 30 Inky probes. Its teacher setup used different prompt packaging and budgets. A matched execution contract is required to assess whether a smaller model can take over these prompts.

The [v4-02 report](https://github.com/MoralityLabAI/DataGoblin/blob/791eeb425ca4911f9eead2ee4f325b3166f2729f/reports/goblinbench_v4_02/REPORT.md) also sets useful boundaries. Deterministic recovery reached 192/192. Learned recovery reached 190/192 and 191/192 while improving utility under the tested cost regimes. Loop-budget guards were 26/32 in both fits, and direct BF-02 reached 8/16 and 5/16. Model selection must retain the direct-reasoning guards. The two fits reuse 132 held-out roots; their 528 presentations need root-clustered interpretation.

After the initial workflow qualification, the [native campaign manifest](../../docs/research_inventory/native_campaigns.json) provides the source-checked route into RLT fits, research-desk work, META diagnostics, corpus curation and authority audits. Those jobs have their own scientific acceptance conditions. Full repository episodes require an isolated model workspace and an evaluator outside that workspace.

## Reproduction

From the pinned DataGoblin checkout on Linux or WSL:

```bash
python -m pip install -e '.[dev,rlt-pilot]'
python -m pytest -o addopts='' -q
ruff check .
python docs/research_inventory/verify_inventory.py
python scripts/verify_goblinbench_v5_release.py
python -m datagoblin.goblinbench_v5 selfcheck --roots-per-family 4 --out runs/gb5-reproduction
python -m datagoblin.goblinbench_v5 replay --episode runs/gb5-reproduction/checkpoint_identity-0
```

The checked-in inventory verifier checks published metadata and hashes. Its optional raw-snapshot arguments reproduce the separate 1,186 source-blob and 21 command comparisons recorded in the inventory receipt. The BPD bundle has its own documented renderers and verifier. Re-running those source audits leaves historical numerical claims at their source-report evidence level.
