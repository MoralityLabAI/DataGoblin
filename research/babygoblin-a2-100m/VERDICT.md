# BabyGoblin Direct vs. A2 at the Same First 100M — One-Page Verdict

> **Update (`2026-12-26`) — Provisional Bet Recipe Banked: `A2 + traj_all`**  
> After Exp 1 (`250K–3M`, LoRA & full-weight), `BLiMP`/`dev-gb`/shifted-depth baselines, `23/24` AdamW-non-invariant BPD cells, and **`n = 5` paired post-training seeds (`30/30` cells)**: **`A2 + traj_all`** is banked provisionally ([`BET_PROVISIONAL_RECIPE.md`](nested_plasticity_prereg/BET_PROVISIONAL_RECIPE.md), [`PAIRED_N5_RESULTS.md`](nested_plasticity_prereg/PAIRED_N5_RESULTS.md)). **`A2-VSI` retired**; **`Direct` preserved** as the dependency-graph reasoning comparator (`+6.25 pp`, `5/0`, `p = 0.014` vs `A2 +13.13 pp` on `strict_json_selection`). Next tournament must vary **step-0 pretraining initialization** (the `15/15` `traj_all` retention wins are post-training seeds on 1 pretrained init per arch). `bg_confirm_local` and GRPO remain **sealed**.

**Verdict (initial single-seed screen, `100,000,000` cumulative pretrain positions):**
- **Raw 100M (`step 383`, pretrain only):** **`INCONCLUSIVE / TRADE-OFF — KEEP DIRECT AS REFERENCE`** (`dev_panel −0.004612 nats` for A2 via `code_tests`/`informal_math` vs `scientific_papers`; GB-V5 `pub32` likelihood favored Direct `17/15`; `specialist_16` tied `0/16` vs `0/16`).
- **Matched Fixed SFT 100M (`90` steps, `926,386` sup. tokens, `recipe_sha=8da7bbf76738`):** **`UNANIMOUS SFT-RESPONSIVENESS LIKELIHOOD WIN FOR A2 (40/40 GB-V5 ROOTS), BEHAVIORAL TASK-SUCCESS TIE (0/40 vs 0/40)`**. After identical LoRA + special-token SFT on a strictly disjoint corpus (`overlap_count=0`), **A2 flipped from trailing Direct on raw GB-V5 task-doc likelihood (`15/17`, `+0.004864 nats/B`) to sweeping all `40/40` frozen GB-V5 roots (`8/0/0` `dev8`, `32/0/0` `public_test_32`, `−0.040 to −0.043 nats/B`)**. However, **neither arm achieved verified behavioral task completion (`0/16` `specialist_16`, `0/40` GB-V5)**.

> **Screen status:** One seed is a **screen**, not a final confirmation. Do not scale solely on likelihood; run a stronger/longer shared post-training recipe (or scale past 100M off the `0%` behavioral floor) plus a fresh paired seed before claiming a behavioral A2 win.

---

## Table A — Raw 100M Pretrain Comparison (No SFT)

### A1. Exposure & Schedule Traces
- **Base (`steps 1..39`, `10,000,000` pos, `4,825,552` labels):** `Aleph-10M-replacement-v2.zip` (`a0579b31...`) → `group_039_7fbdb1f91cf8` (`manifest aca6d5c4...`, `state ecd2f81e...`). *Disclosed:* pre-v2 archive was lost prior to this study; v2 is BabyGoblin's actual 100M lineage. A2 warmstarted from 10M Direct (`steps 1..39` Direct, `40..383` diverged).
- **Continuation (`steps 40..383`, `344` updates, `90,000,000` new pos, `89,790,982` new labels):** `stage_100m` (`index 194a8b0f...`, `replay 41a18f99...`), SmolLM2 tokenizer (`9ca9acdd...`), exact per-step positions/labels/LR verified across all 344 updates.
- **Direct (`4c336a2028d5`):** `[0, 1..10, 1..10, 11, 12, 13]` (`P1(A5B5)^2Y2D1`, gap `10`, shared `id()` verified). Export `llama24` `c8d2dc57...` (`3,347,280,432 B`). TPU v5e-1 (`4.848` hrs).
- **A2 (`096177709728`):** `[0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]` (`P1A5^2B5^2Y2D1`, gap `5`, shared `id()` verified). Resumable step-383 HF checkpoint `group_0383_1bee3a2213a5` (`a537f7f6...`); export `llama24` `c9f3fc47...` (`3,347,280,400 B`). RTX 5080 (`40..47`) → Hyperstack A100-80G (`48..97`, parity `|Δloss|=0.000027`) → RTX 5080 (`98..383`). *Do NOT compare wall times.*

### A2. Raw Training & Disjoint `dev_panel` (`1,006,090` pos / `1,003,191` labels / `3,841,735` B)

| Metric | Direct (`P1(A5B5)^2Y2D1`) | A2 (`P1A5^2B5^2Y2D1`) | `A2 − Direct` | Edge |
|---|---:|---:|---:|---|
| Step wins (344 updates) | `104 / 344` | **`240 / 344`** | mean **`−0.004912`** | A2 |
| Last 20 steps (`364..383`) | **`11 / 20`** | `9 / 20` | mean **`+0.009395`** | Direct |
| `dev_panel` **Overall** | `4.547087` (`1.187379`, `94.36`) | **`4.542475`** (`1.186175`, **`93.92`**) | **`−0.004612`** | Tiny A2 |
| `code_tests` (`248,804` lbl) | `2.072855` (`0.688220`, `7.95`) | **`2.030694`** (`0.674221`, **`7.62`**) | **`−0.042161`** | **A2** |
| `informal_math` (`250,128` lbl) | `4.813053` (`1.468461`, `123.11`) | **`4.792384`** (`1.462154`, **`120.59`**) | **`−0.020669`** | **A2** |
| `educational_reference` (`255,196` lbl) | **`5.353811`** (`1.262622`, `211.41`) | `5.354773` (`1.262849`, `211.62`) | `+0.000962` | Tie |
| `scientific_papers` (`249,063` lbl) | **`5.925055`** (`1.239629`, **`374.30`**) | `5.968369` (`1.248692`, `390.87`) | **`+0.043314`** | **Direct** |

### A3. Raw Frozen GoblinBench v5 (`llama24/` BF16, Greedy `T=0`, Offline)
- `specialist_16`: **True `0/16` vs `0/16` (16 ties).** *(Automated substring falsely flagged A2 `math_08` `' 1000000000...'` for gold `'1'`; manual audit confirmed degenerate output in both arms.)*
- `dev8` task-doc likelihood (`8,755` tok, `29,555` B): Direct **`5.791527` (`1.715609 nats/B`)** vs A2 `5.802250` (`1.718785 nats/B`), `Δ = +0.003176 nats/B`, paired **`4 A2 / 4 Direct / 0 ties`**.
- `public_test_32` task-doc likelihood (`36,018` tok, `121,093` B): Direct **`5.757832` (`1.712614 nats/B`)** vs A2 `5.774186` (`1.717478 nats/B`), `Δ = +0.004864 nats/B`, paired **`15 A2 / 17 Direct / 0 ties`**.
- Early `12.1M` (`step 47`) misled (`dev8 5/3`, `pub32 21/11`, `−0.001928 nats/B` for A2) before reversing to `15/17` at `100M`.

---

## Table B — Matched Fixed SFT 100M Comparison (Strictly Separate from Raw)

### B1. Frozen Recipe & Disjoint Custody (`sft_matched/`)
- **Recipe (`recipe_sha256=8da7bbf76738...`, `seed=20261222`, zero eval tuning):** LoRA `r=32, alpha=64, dropout=0.0` on `q/k/v/o/gate/up/down_proj` across all 24 layers (`35,586,048` params) + exact sparse-grad unfreeze of tied `embed_tokens` rows `[0, 1, 2]` (`6,144` params; `embed_lm_head_tied=True`, merge assertion passed on both arms). `lr_lora=2e-4`, `lr_special_embed=1e-3`, warmup `5`, cosine to `0.1×`, `betas=(0.9, 0.95)`, `wd=0.01/0.0`, `clip=1.0`, BF16 base + FP32 loss/LoRA AdamW, `max_seq_len=2048`.
- **Dataset (`ef7cc1635d00...`):** `stage2_v3_anchor20_expanded_packed.jsonl` (`1,110` packed sequences, `1.0×` unique). Split: `step_idx 1..90` train (`1,040` rows, `926,386` sup. tokens, `2,002,002` fwd tokens); `step_idx 91..100` held-out val (`70` rows, `49,366` sup. tokens).
- **Disjoint audit (`sft_matched/disjoint_audit.json`):** **`0` overlaps** against frozen GB-V5 (`dev8`, `public_test_32`, `specialist_16`) **AND** all `920` items (`1,196` recursive strings ≥50 chars) of `dg-checkpoint-bench` `suite_30_v1`.
- **Artifacts (`sft_matched/sft_checkpoint_hashes.json`, no weights in Git):**
  - Direct-SFT: `merged_llama24` `9410762ded1f5881...`, `bg-direct-100m-sft-q8_0.gguf` `e6aad7c94039c4bd...` (`1,780,306,048 B`). Peak VRAM `6.565 GB` alloc / `8.691 GB` res.
  - A2-SFT: `merged_llama24` `dca645f521f4b01d...`, `bg-a2-100m-sft-q8_0.gguf` `554db7b78216a748...` (`1,780,306,048 B`). Peak VRAM `6.565 GB` alloc / `8.691 GB` res.
  - Both `Q8_0` GGUFs verified `general.architecture=llama`, `tokenizer.ggml.model=gpt2`, `pre=smollm`, `bos=eos=0`, `add_bos_token=false`.
- **Contention disclaimer (do NOT compare wall times):** Direct ran `2,686.8 s` (lightly contended start, `~11.1 s/step` solo tail); A2 ran `8,391.2 s` (co-resident with `ab64s-pilot-local` `8.6 GiB` at `~34 W`, `~95–163 s/step`).

### B2. SFT Optimization & Special-Token Separation

| Metric | Direct-100M-SFT | A2-100M-SFT | `A2 − Direct` |
|---|---:|---:|---:|
| Held-out `val@0` (`nll`, PPL) | `5.689097` (`295.63`) | **`5.660279`** (`287.23`) | **`−0.028818`** |
| Held-out `val@30` (`nll`, PPL) | `4.257672` (`70.65`) | **`4.241380`** (`69.50`) | `−0.016292` |
| Held-out `val@60` (`nll`, PPL) | `3.902163` (`49.51`) | **`3.894961`** (`49.15`) | `−0.007202` |
| Held-out `val@90` (`nll`, PPL) | `3.796022` (`44.52`) | **`3.791864`** (`44.34`) | **`−0.004158`** |
| `cos(<|im_start|>, <|im_end|>)` before → after | `0.1395 → 0.0531` | `0.1455 → 0.0692` | both cleanly separated |
| Special-token ΔL2 `[0, 1, 2]` | `[0.351, 0.396, 0.582]` | `[0.374, 0.392, 0.564]` | matched |

### B3. Matched SFT Frozen GoblinBench v5 (`sft_matched/paired_gb5_sft_results.json`)

Strict scorers (zero substring false positives): `\boxed{}` / exact final integer for math, word-boundary first token from `{PROBE, VERIFY, REVISE, ABSTAIN, STOP}` for action, and independent `goblinbench_v5.engine.replay` verification (`8/8` and `32/32` replayed) on `dev8` and `public_test_32` with `Q8_0` GGUFs + `chatml_tools.jinja` (`ctx=4096`, `T=0`).

| Evaluation | Direct-100M-SFT | A2-100M-SFT | `A2 − Direct` | Paired (A2 / Direct / Tie) |
|---|---:|---:|---:|---|
| `specialist_16` (ChatML zero-shot, strict) | `0/16` (`0/8` math, `0/8` act) | `0/16` (`0/8` math, `0/8` act) | `0` | `0 / 0 / 16` |
| `specialist_16` (Base few-shot raw, strict) | `0/16` (`0/8` math, `0/8` act) | `0/16` (`0/8` math, `0/8` act) | `0` | `0 / 0 / 16` |
| `dev8` `structured_text_bridge` task success | `0/8` (`0` calls) | `0/8` (`0` calls) | `0` | `0 / 0 / 8` |
| `dev8` `native_api` task success | `0/8` (`72` calls / `56` valid)* | `0/8` (`0` calls) | `0` | `0 / 0 / 8` |
| `public_test_32` `structured_text_bridge` task success | `0/32` (`0` calls) | `0/32` (`0` calls) | `0` | `0 / 0 / 32` |
| `public_test_32` `native_api` task success | `0/32` (`288` calls / `224` valid)* | `0/32` (`0` calls) | `0` | `0 / 0 / 32` |
| `dev8` task-doc likelihood (`nats/tok` / **`nats/B`**) | `5.366715` / `1.589768` | **`5.222830`** / **`1.547145`** | **`−0.143885`** / **`−0.042623`** | **`8 / 0 / 0`** (all 8 families!) |
| `public_test_32` task-doc likelihood (`nats/tok` / **`nats/B`**) | `5.334928` / `1.586825` | **`5.199911`** / **`1.546666`** | **`−0.135017`** / **`−0.040159`** | **`32 / 0 / 0`** (all 8 families!) |

*\*Audit of Direct `native_api` tool calls (`trace.jsonl`):* every single root (`8/8` `dev8`, `32/32` `public_test_32`) was an identical **degenerate loop** (`list_files({})` × 7 + invalid `read_file({"path": "path_line.csv"})` × 2 = 9 calls, ending in `http_error`), NOT task-solving progress. Native probe: Direct=`native_tool_arguments_invalid`, A2=`native_tool_call_missing`. Both arms collapsed to `"Here is the code to solve this problem:"` on `specialist_16` after 90-step SFT.

- **SFT gain over Raw on GB-V5 task docs (`nats/B`):**
  - Direct: `1.7156 → 1.5898` (`−0.1258`) on `dev8`; `1.7126 → 1.5868` (`−0.1258`) on `pub32`.
  - **A2:** `1.7188 → 1.5471` (**`−0.1716`**) on `dev8`; `1.7175 → 1.5467` (**`−0.1708`**) on `pub32` — **36% larger reduction for A2 at identical SFT exposure!**
- **`dg-checkpoint-bench` `suite_30_v1` note:** `runner.py --profile quick` exited `1` due to missing local dependency `bpd_dory_basil`; both `Q8_0` GGUFs are verified and ready for charting once that module path is mounted.

---

## Recommendation

1. **A2 shows genuine, dramatic post-SFT likelihood responsiveness (`40/40` GB-V5 roots, `−0.040 to −0.043 nats/B`, flipping from raw `15/17` loss to `32/0` sweep)** — A2's `code_tests`/`informal_math` pretrain representation adapts substantially better to code/agentic SFT than Direct under an identical recipe.
2. **However, task success at 100M + 90-step SFT is still `0/40` vs `0/40` (and `0/16` vs `0/16`).** Call this single-seed result a **screen** — it establishes a strong *likelihood/responsiveness* lead for A2, **not yet** a behavioral task-success win.
3. **Next decisive steps before switching the reference schedule:**
   - Run a **longer/stronger matched SFT recipe** (e.g., higher token budget with balanced chat/action/tool-call mix so neither arm collapses into `"Here is the code..."` or degenerate `list_files` loops) on both `c8d2dc57` and `c9f3fc47` — or scale both arms past 100M until task pass rates lift off `0%`.
   - Confirm with a **fresh paired seed from step 0** (no Direct 10M warmstart).

---

## Follow-Up Screen: 2×2 Loop Order × BPD-Informed SFT + Floodgates Stage A

See [bpd_sft_2x2/RESULTS_2X2.md](bpd_sft_2x2/RESULTS_2X2.md) (single-seed screen, `gnorm_ratio=1.0000`, `sup_tokens=926,386`, `neg_cross_task_modules=0` → Stage B not triggered):
- **A2 Stage A coherence:** Pass-1 vs. Pass-2 gradient cosine **`0.6784`/`0.6825`** vs Direct **`0.4745`/`0.4634`**; Floodgates cross-visit paired-token drift under SFT **`−0.0106`** vs **`−0.0374`** (`3.5×` tighter), mean-direction drift **`−0.0048`** vs **`−0.0748`** (`15×` tighter); degenerate loops `1–2/32` vs `4–5/32`.
- **2×2 interaction (`A2 × BPD`) & shuffled-gate specificity:** consistent favorable sign (`sft_val`: `INTERACT=−0.001573`, `INTERACT_SPEC=−0.002083`; `code_tests`: `−0.000223` / `−0.000256`; GB-V5 `pub32`: **`20 A2-BPD / 12 A2-Shuf`** vs **`11 Dir-BPD / 21 Dir-Shuf`**), **tiny magnitude (`10⁻⁴–10⁻³ nats`)** because static pre-AdamW gradient scalars cancel inside AdamW's `sqrt(v_t)` denominator. Next decisive test: **AdamW-non-invariant BPD** (per-visit LR / rank / trajectory protection) + stronger post-training + fresh paired seed.
