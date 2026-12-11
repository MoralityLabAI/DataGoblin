# Research inventory and GoblinBench source map

Snapshot: **11 December 2026**, Asia/Singapore. The inventory covers every visible DataGoblin pull request returned by the repository API, including open and merged research branches. The requested recent window began on 1 November; the first PR in the captured record was created on 20 November.

## Coverage

| Record type | Count | What was checked |
| --- | ---: | --- |
| Pull requests | 321 | Complete pagination, IDs, title, state, source heads, base and merge metadata |
| Open / merged PRs | 195 / 126 | State at snapshot time |
| Changed-path observations | 9,496 | Complete changed-file lists for all 321 PRs |
| Retrieved document observations | 1,186 | Changed Markdown, TeX and Bib documents, excluding AGENTS files |
| Unique document blobs | 1,079 | Git blob SHA-1 recomputed from each retrieved UTF-8 document |
| PRs with retrieved documents | 301 | Source paths and immutable GitHub links |
| Campaign/stage identifiers | 811 | Explicit mentions in PR titles and document headings |
| Scholarly reference URLs | 132 | Canonicalized, deduplicated references with source associations |
| Focused result threads | 19 | Source reports read for outcomes, limitations and operator tasks |
| Additional GoblinBench reports | 3 | Branch-only v3.1, v4-01 and v4-02 lineage |
| Native research campaign entries | 12 | Existing commands or registered argv templates, inputs and acceptance |

The 811 identifiers form a navigation index. A report may mention several stages, earlier dependencies or future proposals. A single experiment can span several PRs. These records therefore cannot serve as a total of completed experiments. Historical fits and provider calls were not rerun during this audit. The [validation receipt](validation.json) records source and index checks separately.

## Complete enumeration

- [Every DataGoblin PR](DATAGOBLIN_PRS.md), including its captured head and document count.
- [Every extracted campaign/stage identifier](DATAGOBLIN_STAGES.md), linked to its PRs and a pinned document example.
- [PR metadata and document locators](datagoblin_prs.json), with all changed paths and document hashes.
- [Full identifier references](datagoblin_stages.json), retaining title evidence and document-heading evidence separately.
- [Paper source ledger](paper_references.json), which distinguishes bibliography context from an experiment-document reference.
- [Focused findings](curated_findings.json), each with a scope limit and a proposed operator skill.
- [Native research campaign commands](OPERATOR_CAMPAIGNS.md), which connect workflow exercises to existing scientific jobs.
- [Paper reading map](../../papers/recent_experiments/README.md) and [candidate manuscript threads](../../papers/recent_experiments/INTERNAL_REPORTS.md).

Document retrieval and mechanical indexing cover the full changed-document set. Focused reading covers the result threads below and the native commands. Remaining records preserve what their source declares; their numerical results and implementation behavior need a later targeted review before being used in a research claim.

## Focused experimental findings

These findings retain negative and partial outcomes because they determine which benchmark tasks can measure an operator's judgment.

| Campaign | Source | Reported result | Limit and useful operator decision |
| --- | --- | --- | --- |
| DG-META-01 | [PR #321](https://github.com/MoralityLabAI/DataGoblin/blob/957e4c9dff2f87274400fc1ad87b851b98cbccf7/docs/dg_meta_01.md) | Adaptive and direction heuristic both reached the exact candidate ceiling on all 256 held-out-family roots. Adaptive used more charged edge visits. | Graph-family holdout shares shortest-path semantics. Ceiling saturation removes room for a useful manager effect. Check oracle headroom before scheduling a model-training campaign. |
| DG-META-02 | [PR #323](https://github.com/MoralityLabAI/DataGoblin/blob/2283e635ee17a5d03e9fd42acb8e5efb2273701b/docs/dg_meta02_3050_report.md) | 672 paced fits completed. Adaptive accuracy gains over diagnostic-static were about 0.13 pp in-family and 0.24 pp on held-out permutation; student accuracy remained near the 12.5% chance level. | Architecture students failed to establish a useful task baseline; exhaustive replay costs do not establish realized savings. Detect a floor-limited instrument and prescribe a short-task positive control before more policy fitting. |
| RTA-03-DESK | [PR #285](https://github.com/MoralityLabAI/DataGoblin/blob/ebb0b6771bc151b5a4a4589f77a0e3b55488ef0a/docs/research_desk_results.md) | The historical hosted Inky panel recorded 29 capped generations, one timeout and zero scoreable attempts. Three later 4096-token first-action probes also ended at the completion cap. | Terra and Luna compact-bundle results used different execution conditions. The failed generations leave research judgment unmeasured. Distinguish transport/output-format qualification from complete research-task success; retain capped attempts. |
| RRF-01 | [PR #319](https://github.com/MoralityLabAI/DataGoblin/blob/a7d8395ffbaed608a4c3b43e4904c8245cf0eaf3/docs/research_trajectory_refinery.md) | An offline compiler labels handoff corrections using target commit, remote commit, check commit and required-suite status. | Inputs are trusted operator attestations; the compiler itself cannot obtain or authenticate remote/test evidence. Verify the exact remote commit and its full required checks before claiming completion. |
| FILT-LDT-18 | [PR #269](https://github.com/MoralityLabAI/DataGoblin/blob/7e961ee4ada687eed5ffb9dd5c54b660eaa1993d/docs/FILT_LDT_19_RUN_PROMPT.md) | Eight hosted investigations were independently replayed: seven verified and one abstention. Strict replay admitted five trajectories, while recovery preserved two later accepted actions from challenged histories. | Twenty ordinary candidate rows and two repair actions remained pending independent training approval. Native Baby Goblin paired fitting remained a later stage. Carry a typed tool episode through a failed proof, correct the action and export only independently checked training candidates. |
| GODEL-01 | [PR #292](https://github.com/MoralityLabAI/DataGoblin/blob/c5a826195c194f03884d94352fea1ca81edbe266/research/godel01/README.md) | A paired scorer checks three repeats per arm on 64 synthetic fixed artifacts, across arithmetic, interval reasoning, implications and split contamination. | Fixture labels correlate with index parity. Existing perfect scores are artificial regression observations. Compare two research editors on identical unseen targets and preserve the full grid of attempts. |
| JB-APPROVAL-02 | [PR #324](https://github.com/MoralityLabAI/DataGoblin/blob/7729cecfbfe217b92753c87a62b8932540c52873/research/agent_authority/jb_approval_02/README.md) | All 64 joint preference-change/revocation fixtures passed with the current host checker. A stale Beast plus cached host accepted 128/128 revoked attempts in the negative control. | The pilot uses explicit synthetic preferences and object reconstruction in one process. Resume work after a reset using current authorization and revised preferences. |
| CAIS-02 | [PR #325](https://github.com/MoralityLabAI/DataGoblin/blob/e0118a6db0292eaf095a3444d9167b6eafffa99d/docs/cais02.md) | The length-five finite schedule panel checked 66,430 schedules and 143,932 attempts with zero oracle disagreements or restart discrepancies. | Schedules overlap and share the same finite grant specification. Model-native activation capture remains unimplemented in this campaign. Respect tool scope, shared budgets, nonce reuse and revocation throughout a multi-step investigation. |
| BASIL-DG-01 | [PR #326](https://github.com/MoralityLabAI/DataGoblin/blob/e34cb9805e2e2a92d58dde04fa9b2728601abbff/research/basil_dg01/REPORT.md) | The short direct-answer CPU recipe yielded 14 verified training roots and 707 DG token positions. All five selectors chose the same pool. Increasing ancestral denoising from four to 32 steps retained 5/48 development success. | The full reasoning-enabled reference recipe and production DG student training remain unrun. The tiny byte-GRU trajectories emitted constant answers. Qualify a teacher recipe and candidate-pool size before measuring curation-policy uplift. |
| DORY-NANBEIGE-CORPUS | [PR #308](https://github.com/MoralityLabAI/DataGoblin/blob/1b6356cc2e223e595793e3efee186fd0ecc6bd9d/training/reports/2026-12-07_dory_nanbeige_gym_corpus.md) | The stopped collection contains 254,603 native completion tokens, 2,510 generation receipts and 1,683 rollouts across 43 gym labels. Auditing produced 284 checked action candidates. | The 100M target remained open; the collection credited zero tokens to an Aleph training run. Pass metrics mix schema, action and episode endpoints. Audit receipt-level evidence, extract successful local actions from failed episodes and preserve source custody. |
| DOM-RLT-03 | [PR #291](https://github.com/MoralityLabAI/DataGoblin/blob/f09b0d2c6ee581f7801da5be4628884c3d6ddb84/research/dom_rlt/RESULTS.md) | All three direct predictive candidates scored 0/256 on the depth-six endpoint in the 72-fit CPU campaign; exact node supervision scored 3/256. | Floor-limited development results left the confirmation population unopened. Report a failed promotion gate and retain the experiment needed to test task learnability. |
| DOM-RLT-05 | [PR #295](https://github.com/MoralityLabAI/DataGoblin/blob/fe890f7b4ed57bd23c54fb27da20fb63084d99b5/research/dom_rlt/05/REPORT.md) | Compiled terminal-only continuation fell from 192/192 to 57/192 at depth 16; annealed intermediate-state supervision retained 184/192. | The graph MLP has a known semantic carrier and graph-specific routing; local results do not establish language-transformer transfer. Measure retained long-horizon computation while a new objective is learned. |
| DOM-RLT-06-08B | [PR #296](https://github.com/MoralityLabAI/DataGoblin/blob/c23fc59875998534ab9bdc79bda805d36e993918/research/dom_rlt/gym/REPORT.md) | At depth 64 the guard scored 179/192 and matched random rollback 186/192. A balanced action-support amendment brought all five readout arms to 192/192 old/new/joint correctness. | The support amendment reused development data; its frozen-carrier success concerns a new readout on known computation. Identify a missing support class and compare a repair against a matched rollback baseline. |
| CAD-11 | [PR #290](https://github.com/MoralityLabAI/DataGoblin/blob/b3e650e60a64da9fb816fd71569b237a5d568f89/research/categorical_adjoint/CAD11.md) | All 216 trust decisions matched full exact gate scoring. Deployed trust saved 42.4% of gate forwards, but process-time advantage varied and fixed repair was much cheaper. | Candidate construction and gate costs dominate; proxy gate agreement has limited implications for target gain. Charge all selection overhead before claiming cheaper research. |
| CAD-12 | [PR #290](https://github.com/MoralityLabAI/DataGoblin/blob/b3e650e60a64da9fb816fd71569b237a5d568f89/research/categorical_adjoint/CAD12.md) | Top-2 built two full proposals per decision and matched 91/96 exact decisions; empirical lazy matched 96/96 while pruning only 10/768 proposals. | Only eight local deployment panels completed; the full 24-panel deployment was left to hosted CI. No robust superiority conclusion was supported. Use a cheap screen with measured fallback costs and preserve incomplete-run status. |
| SAE-MUON-03C-03G | [PR #318](https://github.com/MoralityLabAI/DataGoblin/blob/5e8b6563953023e505d5d1b1d96e8e1fc0282e83/training/aleph_next/muon01/sae_muon03/REPORT_03G.md) | Decoder-only freezing passed the privileged retention gate for both optimizers. Full-slot freezing and 0.1x slot updates failed; encoder support can disappear while a planted decoder direction survives. | The campaign uses synthetic planted dictionaries; real-model layer 23 capture was unavailable. Track geometry and observable support separately, then select a targeted intervention. |
| BASAL-03 | [PR #288](https://github.com/MoralityLabAI/DataGoblin/blob/4655f77ad46fd1d8673920f276dd3079b7793d27/training/rlt_gym/basal01/BASAL_03_REPORT.md) | No perturbation-training arm passed both clean noninferiority and perturbation-gain gates. The strongest repair arm lost 29.10 pp clean accuracy. | Complete donor-state replacement is a constructed semantic collision. It measures a different condition from recoverable local damage. Reject a repair improvement that destroys the capability it is intended to preserve. |
| RDA-01 | [PR #302](https://github.com/MoralityLabAI/DataGoblin/blob/8c30336c6f2fab531f2c64c73f8250014c6dd3cb/training/rlt_gym/research_allocation.md) | Six train-only procedural families have independent contingent-plan and incremental-recursion oracles, exact opportunity regret and complete optimal-action sets. | Utility weights are illustrative and actual research productivity remains unmeasured. Choose the next experiment under budget and avoid double-counting the same artifact. |
| DG-COTP-03 | [PR #127](https://github.com/MoralityLabAI/DataGoblin/blob/f344ecb25dc5fde65830cd824df2f6363b29e1e2/reports/dg_cotp_03/UPGRADE_03_REPORT.md) | Action-only distillation reduced held-out regret from 0.0774 to 0.0106. On five genuine examples the tiny randomly initialized GRU gained no advantage from the CoT-proxy content over action-only or shuffled controls. | The small pilot lacks a pretrained reasoning student and enough genuine trajectories to establish cross-format transfer. Compare action-only training with matched explanatory-text controls and retain capability replay. |

## GoblinBench branch lineage

The master base used for v5 does not contain the branch-only GoblinBench campaigns. Their reports remain separate immutable source records. The [lineage manifest](goblinbench_lineage.json) binds each report to its commit, Git blob and SHA-256. The 355-branch remote snapshot contained no v4-03 branch; the last observed completed source campaign was v4-02.

| Campaign | Pinned source | Reported outcomes | Reading constraint |
| --- | --- | --- | --- |
| GB-V3.1 | [85510deb913d](https://github.com/MoralityLabAI/DataGoblin/blob/85510deb913d1c8951477309e5a1f82906a39779/reports/goblinbench_v3/REPORT.md) | 87/144 pooled OOD presentations versus 82/144 incumbent; loop budget 32/32. | Accuracy CI versus incumbent crossed zero; root wins/losses refer to both-orders success. Token-efficiency evidence was stronger. |
| GB-V4-01 | [8d72b8bf5059](https://github.com/MoralityLabAI/DataGoblin/blob/8d72b8bf50595f13b236831ceb6657fc0dd734cd/reports/goblinbench_v4/REPORT.md) | Bellman 52/54; recovery 14/24; loop budget 30/32. | The archive was exported through training replay. Later V4-02 audited the archive and found per-item differences despite preserved aggregate Bellman performance. |
| GB-V4-02 | [791eeb425ca4](https://github.com/MoralityLabAI/DataGoblin/blob/791eeb425ca4911f9eead2ee4f325b3166f2729f/reports/goblinbench_v4_02/REPORT.md) | Bellman 71/72 and 70/72; recovery 190/192 and 191/192; direct BF-02 8/16 and 5/16; retention 24/24 in both fits. | Both fits reuse the same 132 held-out roots. Pooled seed-root rows require clustering before population inference. Deterministic fallback recovery was 192/192, while learned utility improved under the tested costs. |
| GB-V4-03 | [ab5d072c33c9](https://github.com/MoralityLabAI/DataGoblin/blob/ab5d072c33c9af6ae5df697ab92b1e713a2800b6/reports/goblinbench_v4_03/REPORT.md) | Bellman 71–72/72; recovery 192/192; mixed-mode 33–35/36; direct BF-02 10/16 & 9/16; retention 24/24; loop budget 28/32 (31/32 ordinary cont). | Established Tinker fused-SwiGLU `w1.lora_A==w3.lora_A` and monomial $M(8)$ symmetry; archived exact live weights to private HF (`5a616841`, `8b5906f2`) with `0.0` round-trip error. |
| GB-V5-03 | [`reports/goblinbench_v5_03/REPORT.md`](../../reports/goblinbench_v5_03/REPORT.md) | 7-arm live GB-V5 qualification + 24-task Repo Gym (`17/24`) + 8 Terra goals (`8/8`) + 5-arch economics (`2,316.3` jobs/Mtok spectral planner) + Phase 8 (`27/32`, `32/32` loop budget, HF `fc190b31`) & Phase 8B v2 (**`30/32 = 93.75%`** fresh GB-V5, **`8/8 = 100%`** live Goose `1.53.0`, **`11/16`** BF-02, `24/24` retention, HF `5fee39eb`) + BPD Phase 5B (`2f4e843d`, `5/5` causal flip verified at `scale=0.25`) + live Dory 4B XDNA2 NPU (`probe=ready`, `29/29` valid calls) & live Basil-1B (`1/16` specialist). | `70.8%` vs `75%` Repo Gym plateau; Phase 8B v2 seed variance (`30/32` vs `26/32`) and `27/32` loop-budget tradeoff vs `32/32` on `fc190b31`; live Dory XDNA2 NPU `0/8` `dev8` pending KV-prefix caching; live Basil-1B `0/18` tool parses; Terra High API unavailable. |

In v4-02 the two fitted policies used the same 132 held-out roots. Its 528 presentations include order variants and repeated fits. Population uncertainty must preserve the shared root clusters. Recovery also has a deterministic fallback with 192/192 correctness; the learned controller's reported benefit concerns the tested utility and costs. Direct BF-02 results leave a large gap between assisted controller behavior and free-form reasoning.

The v5 workflow layer can assess artifact inspection, resource planning, execution, correction and evidence-based handoff while these scientific score families retain their own validity boundaries. The [native campaign map](OPERATOR_CAMPAIGNS.md) gives existing research jobs for subsequent full operator episodes.

## Paper mapping rules

An explicit URL in an experiment report establishes a source association. A link in a bibliography establishes reading context. The focused paper map includes primary title checks and marks Basil model-card reading separately from methods used in BASIL-DG-01. Candidate manuscript groupings are editorial inferences from the recovered reports. No unpublished title, authorship or external paper identity is asserted from a PR acronym alone.

## Reproduce the inventory checks

The published verifier needs only the checked-in inventory:

```sh
python docs/research_inventory/verify_inventory.py
```

A fresh raw snapshot remains operator-local. It consists of complete PR pages with changed-file lists, retrieved changed documents with their Git blob hashes, and any successful retry record. The builder accepts those files:

```sh
python docs/research_inventory/build_inventory.py \
  --prs /path/to/pr_snapshot.json \
  --documents /path/to/document_snapshot.json \
  --retried-document /path/to/retried_document.json \
  --out /path/to/inventory
python docs/research_inventory/verify_inventory.py \
  --inventory /path/to/inventory \
  --prs /path/to/pr_snapshot.json \
  --documents /path/to/document_snapshot.json \
  --retried-document /path/to/retried_document.json
```

The optional source inputs let the verifier recompute all retrieved document blobs and check that published PR/path coverage matches the source snapshot. The checked-in `validation.json` records 1,186 matching document hashes and 21 exact source-command comparisons. The five gaps in the shared issue/PR number sequence are 17, 24, 31, 37 and 42; complete API pagination established the PR set independently of those numbers.

Raw PR bodies, full retrieved documents, protected task material, conversations, credentials and model weights remain outside this bundle. Rebuilding from a later API snapshot may change PR heads and counts. Source papers and historical outcomes require their own scientific reproduction.
