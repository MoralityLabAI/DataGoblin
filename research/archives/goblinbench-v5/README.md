# GoblinBench v5: scripted baseline and empirical follow-on

| Stage | Evidence | Manifest |
| --- | --- | --- |
| GB-V5, [#327](https://github.com/MoralityLabAI/DataGoblin/pull/327) | 32/32 scripted workflow passes and 32/32 independent scripted replays; no live-model result in this baseline. | [Baseline](PR-327/MANIFEST.json) |
| GB-V5-03, [#333](https://github.com/MoralityLabAI/DataGoblin/pull/333) | Added live Goose and native-tool apprenticeship evaluations. Best reported balanced arm: 30/32 GB-V5 and 8/8 live Goose; the paper also reports 26/32 on the second seed. On the separate live repo gym the base and spectral models each achieved 17/24, short of the target. Some bridges remain fixture-only. | [Follow-on](PR-333/MANIFEST.json) |

These historical figures come from the original reports, not new execution. All 46 baseline paths are also in the follow-on, and 40 have the same blob. The manifests preserve all source versions, including distinct hashes for all six changed paths. Selected docs and worker/provider versions are staged as research records, not executable integration. Raw data, private adapters, end-to-end receipts, and active CLI code were not recopied. The original CLI CodeQL finding is not remediated by archiving and must be resolved before any later integration. No workflow, corpus, or runtime changes.
