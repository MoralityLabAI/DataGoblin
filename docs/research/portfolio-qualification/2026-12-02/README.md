# Portfolio qualification, 2 December 2026

The CPU qualification sweep accounted for 282 registered gyms and lanes. It attempted 215, verified 217 passes and recorded 65 handoffs. Three passes reused receipts at the exact commit.

The recorded traces and execution logs contain **10,520,485 tokens** under `o200k_base`. The 12 trace files account for 8,941,733 tokens and the 303 console logs account for 1,578,752. Including 28 supplementary per-case result files brings the total to 70,689,127. Counts are per serialized file with byte-identical files deduplicated.

- [Short qualification report](qualification-report.txt)
- [Public gym manifest, CI links and local receipt hashes](qualification-manifest.json)
- [Per-file token counts and hashes](trace-log-token-count.json)
- [DataGoblin candidate exports, licenses, splits and schemas](datagoblin-exports.json)
- [BPD runner fix](0001-Prepare-pinned-public-ARG-03-development-fixtures-be.patch)
- [SelfModels line-ending fix](0001-Preserve-canonical-LF-bytes-for-arithmetic-and-quant.patch)

The public manifest lists 281 registrations. One further handoff appears only in the aggregate portfolio counts. The qualification report describes the interrupted SCCG-04 run and the platform-specific SCM-21 result. All 26 candidate exports remain outside training admission.

The token inventory identifies the original local manifest by SHA-256. The public manifest records the same source digest in `publication.original_manifest_sha256`. Local receipt references resolve inside the original evidence archive, SHA-256 `9bc44032a3819fcb1911d96806bcb885c6c2279077da0031d018a5786a49e409`.
