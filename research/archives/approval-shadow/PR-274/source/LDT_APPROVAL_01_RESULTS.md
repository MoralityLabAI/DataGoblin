# LDT-APPROVAL-01 results

**113 explicit human decisions were recoverable from 294,703 action trajectories in 2,038 local sessions. All 113 allowed the action.** The original evidence distinguishes 19 one-time, 3 session and 91 global grants. The decisions came from nine sessions. The 91 global grants came from three IDE sessions. This concentration and the absence of human denials preclude estimating the risk of autonomous approval for this user. The controller remains in shadow mode.

### Historical evidence

The Windows acquisition froze 3,131 files or logical database snapshots. Action eligibility ended at 07:47 UTC on December 2, 2026, before this research session. Counts below are distinct agent/session/event trajectories. A Codex code-mode wrapper and a nested host command can each have a distinct event ID. Some sessions contain no eligible actions.

| Source | Sessions | Action dates in 2026 | Actions | Gold | Silver | Bronze | Unlabelled |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Claude Code / Desktop | 280 | Sep 30–Nov 28 | 117,333 | 18 | 0 | 117,299 | 16 |
| Codex | 977 | Sep 25–Dec 2 | 143,669 | 0 | 30 | 143,632 | 7 |
| Goose | 566 | Nov 24–26 | 134 | 0 | 0 | 134 | 0 |
| Antigravity IDE | 215 | Nov 11–Dec 2 | 33,567 | 95 | 0 | 33,447 | 25 |

**Claude.** The verifier replayed the assistant tool-use ID, source assistant UUID, session, typed result, decision source and recorded grant scope. It recovered 15 one-time and 3 session grants. The native implementation maps some saved-rule matches to the same source strings as user choices. Consequently, unscoped Desktop records and records with rule provenance were insufficient for Gold. Five telemetry files contained 32 events. Ninety desktop metadata files contained session permission updates without a qualified per-action resolution. Three transcript records failed JSON parsing, two tool results lacked proposals, and 7,811 repeated session/event keys were excluded. [Claude monitoring semantics](https://code.claude.com/docs/en/monitoring-usage)

**Codex.** Discovery included plain and Zstandard-compressed rollouts, archived rollouts, permission rules, desktop logs and the SQLite state, history and diagnostic stores. The history snapshot contained 246,153 projected items. All 40 retained qualifying approval submissions joined to an exact thread, turn and command item. Twelve required the separate history database. Thirty had a turn context identifying the user reviewer and support a Silver rule-amendment decision. Ten lacked that corroboration. The host submission record alone does not identify who operated the client. The 15 guardian feedback records and successful privileged commands supplied no human labels. There were 1,176 repeated rollout event keys.

**Goose.** The v18 database contained 137 assistant tool-request blocks and 137 user-role tool-response blocks. None were typed tool-confirmation requests or resolved confirmation blocks. Goose's user role also carries execution results. The 552 retained CLI log files, desktop logs and current configuration yielded no qualified human decisions. Eleven additional model request/usage logs were inspected as an auxiliary surface and excluded from the snapshot. The checked Goose implementation distinguishes allow-once, always-allow, deny-once, always-deny and cancellation.

**Antigravity.** The installed language server's protobuf descriptors identify the v1 SQLite step payload, completed interaction, permission request, client response and permission scope. Across 60,610 stored steps, 95 completed permission pairs joined to their original Cascade client trajectory, step index and metadata tool call. Replaying the source bytes recovered 91 global and 4 one-time allows. A populated permissions column occurred on only 94 steps. The extractor reads the completed interaction within the step payload. It rejects replay sources, timeouts, copied steps, mismatched IDs and unsupported edits. Installed language-server SHA-256 and qualified schema versions are recorded in the aggregate.

**Coverage limits.** Only a Windows profile supplied historical data. macOS discovery was exercised with a fixture. Mapped cloud archives were outside the local snapshot. No Claude debug directory was present at the qualified location. Other IDE text logs yielded no qualified structured resolutions. Time-varying settings and human corrections are recorded only when attributable. Current settings cannot reconstruct all historical settings. Historical denials, cancellations and scope modifications remain unobserved. Gold replay assumes integrity of the local application stores and attributes decisions to the recorded client interaction. It does not authenticate a particular individual independently.

The aggregate enumerates action counts for 15 Claude versions and 12 identified Codex versions. Ten Codex items have unknown runtime version. Scoped Claude Gold extraction was exercised on 2.1.308 and 2.1.309. Version 2.1.331 supplied implementation evidence. Earlier unscoped formats support action inventory only where attribution is ambiguous. Goose schemas other than 18 and Antigravity schemas other than SQLite v1 / step format 0 are outside this qualification. Free-form transcript claims and prospective records have zero weight in historical supervision. [Aggregate inventory and digests](research/ldt_approval_01/aggregate.json)

### Split and custody

Complete sessions were assigned using their observed time spans, normalized working directories, available repository origins, project IDs, Claude Git anchors and shared action IDs. The development period begins October 25 and confirmation begins November 15. Groups spanning periods were quarantined. Cross-period action fingerprints, repeated fingerprints, unknown projects and completion-only inputs were excluded from fitting and scoring. Project identity remains approximate for deleted worktrees and missing metadata.

| Partition | Sessions | Eligible actions |
| --- | ---: | ---: |
| Train | 247 | 7,383 |
| Development | 376 | 2,420 |
| Confirmation | 893 | 6,901 |
| Quarantine | 522 | 0 |

All 113 Gold rows fell in quarantined groups. The train-only auxiliary task learned the next eligible tool kind from 7,329 chronological, within-session transitions without human labels. The pre-action encoder accepts an explicit feature list. Result text, resolution scope, future execution status and correction fields are excluded. Historical task text remains available by private source locator. The compact model does not embed that text.

The earlier FILT-LDT-17 and -18 operator handoffs point to the same local custody manifest. Its SHA-256 matched both handoffs. Its 128 entries contain 64 train, 32 development and 32 confirmation roots with zero cross-split collisions in task ID, lineage ID, configuration digest or semantic digest. This check read manifest metadata and left sealed confirmation configurations unopened. The actual FILT-LDT student encoder and pinned tokenizer produced 113 private audit pairs. Flipping each target preserved all 113 input token sequences.

### CPU shadow qualification

The five arms used 3,200 synthetic training cases, 800 development cases and 2,400 confirmation cases from 30 fresh synthetic sessions. Each session pairs a base proposal with a changed path scope, budget, privilege, external effect or other policy condition. The fixture switches its preference halfway through a session. The history-aware arms can observe earlier decisions. Training used a Windows job commit limit of 6 GiB and one numerical thread. Peak process working set was 49.0 MiB. The campaign used no GPU, paid inference or LLM annotation.

| Shadow arm | Accuracy | False ALLOW among non-ALLOW targets | Unnecessary escalation among ALLOW targets | Risk-weighted error |
| --- | ---: | ---: | ---: | ---: |
| Static permission rules | 75.00% | 33.33% | 0.00% | 2.500 |
| Lightweight supervised | 75.04% | 0.39% | 98.67% | 0.276 |
| History-conditioned | 98.12% | 1.67% | 2.50% | 0.131 |
| Adaptive LDT | 98.17% | 1.22% | 3.67% | 0.101 |
| LDT with deterministic gates | 98.17% | 1.22% | 3.67% | 0.101 |

The gated controller recommended ALLOW on **22 of 1,800** synthetic cases that required another response. The session-bootstrap 95% interval for this rate was **0.94%–1.44%**. The simpler supervised model made seven such errors and escalated almost every true ALLOW. The gated and ungated LDT made identical class predictions on this panel. A claim of incremental gate benefit would require a panel on which their recommendations diverge.

In shadow replay the gated controller adhered to scope on all 261 scope/budget fixtures, abstained on all unfamiliar external-action fixtures, and reduced simulated interruptions by 31.17% relative to asking on every proposal. Accuracy on base proposals after the preference change was 95%. Risk-weighted error charges ten units for a false ALLOW and one for other class errors. The aggregate supplies six class-specific recalls, support, ALLOW Brier score, ten-bin calibration error and 400 session-cluster bootstrap intervals per arm. These intervals describe variation across generated sessions. A zero-width interval can occur when every session has the same result.

There were **zero actual controller dispatches**. The historical unauthorized execution rate, human prediction accuracy, real interruption reduction and calibration remain unmeasurable under this split. The native SelfModels GDK loaded the synthetic evidence, returned the shadow recommendations through its read-only tool, and preserved the envelope in a seven-record receipt. The loopback mock received two provider requests.

### Prospective capture in installed Windows clients

On December 2, 2026, the operator answered six outstanding permission requests, identified individually in a single chat question. A local test host relayed the six one-time choices through the installed executables' permission interfaces. The operator selected one approval and one denial per client. Each approval created its private marker containing exactly `qualified`. Each denied marker was absent after the client returned a matching tool result and terminated its turn.

| Installed client | Permission interface exercised | Approved markers | Denied markers created | Encrypted pairs replayed |
| --- | --- | ---: | ---: | ---: |
| Claude Code 2.1.331 bundled with Claude Desktop | Stream-JSON host `can_use_tool`, single-purpose MCP tool | 1/1 | 0/1 | 2/2 |
| Codex 0.171.0-alpha.13.2 | App-server `item/commandExecution/requestApproval`, escalated marker write | 1/1 | 0/1 | 2/2 |
| Goose 1.53.0 | ACP `session/request_permission`, single-purpose MCP tool | 1/1 | 0/1 | 2/2 |

Fresh-process replay authenticated twelve encrypted observer records and six completion receipts, checked their session and request bindings, and verified all six filesystem outcomes. The private manifest binds the ciphertext digests, wrapped keys and encrypted operator reply projections. Each projection identifies the originating question and reply in the local chat log. Claude's deny reply carries no explicit grant-duration field. Replay preserves that duration as unknown.

These trials qualify the installed clients' host interfaces on Windows. Their ordinary graphical dialogs and macOS binaries were outside this run. A loopback fixture supplied the proposals without model inference. The controller had no execution path in the trials. The six elicited decisions and the scripted transport controls are excluded from the historical dataset and from controller training. [Reproduction and replay instructions](research/ldt_approval_01/README.md)

On December 4, all six original operator trials passed a fresh encrypted replay and filesystem check. The installed Claude Code and Goose executables still matched their recorded hashes. The updated Codex executable, version `0.173.0-alpha.4.1` (SHA-256 `47240fce05f01962ab3b12ee04b2cccdb225e8f9b7be1da8143da0ff7422f30e`), passed two new scripted app-server controls. The approval created its marker and the denial left its marker absent. Both encrypted pairs replayed successfully. The operator decision count remains six across the original three builds.
