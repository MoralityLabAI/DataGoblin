# DG-LEAN-01 Phase 0 — Fable Research Archive & Forensic Token Audit

**Custody:** `research_only` (`training_eligible: false`)  
**Collector Upgrade:** `src/datagoblin/training_gym/dg_cotp_02/fable_client.py` + `src/datagoblin/training_gym/fable_archive.py`  
**Durable Private Archive URI:** `https://huggingface.co/datasets/AlephFunk/dg-lean01-fable-research-archive/blob/main/fable_complete_archive.jsonl.gz`  
**Archive SHA-256:** `81b25ef03951275a589db5325d833e82ae291fa963a77001acea1b7e2b13ecd2` (`16,026,453` bytes gzipped)  
**Aleph Tokenizer SHA-256 (`llama24`, vocab 49,152):** `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`

## 1. Collector Hardening

Prior to any new paid Fable calls, `poll_and_collect_fable_batch()` in `fable_client.py` was modified to preserve complete raw provider response objects **before** parsing:

- Persists raw Message Batch JSONL bytes directly to `raw_<batch_id>.jsonl.gz` with exact raw and compressed SHA-256 digests, plus raw batch status metadata (`status_<batch_id>.json`).
- Retains full `raw_response`, `raw_content_blocks`, `thinking_blocks` (verbatim `thinking` and `redacted_thinking` blocks including cryptographic signatures), `visible_text`, `truncated` (`stop_reason == "max_tokens"`), `refused` (`stop_reason == "refusal"`), `stop_details`, `model`, `usage`, and `message_id` (`provider_message_id`) per record.
- Never conflates billed provider `thinking_tokens` with retained returned thinking text.

## 2. Historical Batch Recovery & Forensic Token Accounting

A read-only (zero-cost) sweep of Anthropic's `/v1/messages/batches` endpoint enumerated **25** historical batches and recovered **24 of 25** complete raw batch streams (1 batch remained `in_progress` at snapshot time), yielding **176** unique deduplicated records (`175` succeeded, `1` canceled, `0` duplicates dropped).

| Accounting Category | Count | Notes |
| --- | ---: | --- |
| Historical batches enumerated / recovered | 25 / 24 | 1 batch `in_progress` at snapshot |
| Unique records recovered (`succeeded` / `non_succeeded`) | 176 (175 / 1) | Deduplicated by `provider_message_id` |
| Truncated responses (`stop_reason == "max_tokens"`) | 67 | Complete truncated raw responses preserved |
| Refused responses (`stop_reason == "refusal"`) | 3 | 0 output tokens; preserved verbatim |
| **Billed input tokens** (`usage.input_tokens`) | **1,191,657** | Reconciled across all 24 ended batches |
| **Billed output tokens** (`usage.output_tokens`) | **4,120,165** | Includes billed thinking tokens (`$87.169928` batch cost) |
| **Billed thinking tokens** (`output_tokens_details.thinking_tokens`) | **3,232,366** | 78.45% of total billed output tokens |
| **Billed non-thinking output tokens** | **887,799** | `billed_output_tokens - billed_thinking_tokens` |
| **Retained visible text** (chars / words / **Aleph tokens**) | 2,140,002 / 315,679 / **663,760** | Measured with frozen Aleph `llama24` tokenizer |
| **Retained returned thinking text** (chars / **Aleph tokens**) | **0 / 0** | Provider returned empty `thinking: ""` + `signature` only |
| **Unavailable billed thinking content** | **3,232,366 tokens** | Across 172 succeeded non-refused records |

## 3. Campaign Breakdown

| Campaign | Records | Truncated | Refused | Billed Input | Billed Output | Billed Thinking | Retained Visible (Aleph tok) | Retained Thinking (Aleph tok) | Reconciled USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DG-COTP-02` | 96 | 35 | 0 | 276,623 | 2,113,909 | 1,673,600 | 329,696 | 0 | \$43.384672 |
| `DG-RPG-01` | 46 | 12 | 0 | 319,154 | 916,829 | 637,915 | 211,234 | 0 | \$19.613196 |
| `DG-RPG-02` | 16 | 12 | 0 | 201,742 | 720,374 | 637,645 | 62,432 | 0 | \$15.214448 |
| `DG-LEAN-01` (prior attempts) | 3 | 0 | 3 | 85,102 | 0 | 0 | 0 | 0 | \$0.340408 |
| `Other-Fable-Campaign` | 15 | 8 | 0 | 309,036 | 369,053 | 283,206 | 60,398 | 0 | \$8.617204 |
| **Total** | **176** | **67** | **3** | **1,191,657** | **4,120,165** | **3,232,366** | **663,760** | **0** | **\$87.169928** |

## 4. Shared Ledger Reconciliation

- `shared_dg_cotp_02_live` (SHA-256 `feaa6ab9...a2d6`): 157 completed requests, `3,399,791` billed output tokens (`2,594,721` billed thinking), `$71.615072` committed of `$72.00` usable (`$80.00` cap, `$0.384928` remaining usable).
- `dg_rpg_02_live` (SHA-256 `176f11ec...fb4a`): 16 requests (15 succeeded, 1 canceled), `720,374` billed output tokens, `$15.214448` committed of `$129.00` usable (`$137.00` cap).
- All archived Fable records remain strictly `custody: "research_only"` and `training_eligible: false`.
