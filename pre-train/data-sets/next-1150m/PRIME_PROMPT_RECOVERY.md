# Prime prompt bank recovery

PR #235 persisted three source indexes: 150,825 source-specific selected rows, 26,751,394 prompt positions and 1,248,443 additional upstream-reference-pair positions. These are unreconciled source counts. INTELLECT-3-RL, SYNTHETIC-2-RL and the Nemotron source were held by license gates. General CI reported two line-length errors, and the organization job hit GitHub REST HTTP 403 rate limiting.

The 65-repo search inventory and 254 pinned environment records in five tree snapshots are now preserved in prime-environment-census.json. Metadata only, no upstream task execution or gold extraction. The recovery scans the HF org directly, without repeating the failed GitHub REST call.

SynLogic MIT source: both easy/hard train members, both validation members for exact prompt and sampled-window exclusion. Strict synthetic family allowlist, no ARC/BBH/BBEH/GPQA or answer payload; ceiling 12M prompt positions and 500k per family. Existing prior frontier, synthetic v1–v4 and HOL screens unchanged. No new training credit. The reconciliation preserves the earlier immutable source indexes and emits one byte per original record (1 keep, 0 duplicate) across Reasoning Core, SynLogic, Dolci and INTELLECT-2. Prioritize the upstream reference pair if duplicate. Masks do not imply new verification, semantic dedup or private admission. Existing checks use canonical casefolded whitespace digest, so retain caution for visual/spacing-sensitive task prompts.

Future game generators should use newly assigned train seeds and separately held diagnostics; no static eval task ingestion. Pinned environment source may still have nested third-party terms. Keep all task bank counts separate from pretrain until admitted. 
