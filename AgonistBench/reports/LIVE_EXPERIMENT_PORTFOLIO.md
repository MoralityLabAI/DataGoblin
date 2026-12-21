# AgonistBench Live 3-Arm Portfolio Study (Real Pinned DG vs Competent Fixed-Ticket vs Inky)

- **Date (UTC):** `2026-12-21T16:26:11Z`
- **Split Custody:** **`dev` ONLY** (`24` PR-#378 dev roots grouped into `6` mixed 4-task portfolios; `confirm` strictly sealed and untouched).
- **Pinned DG Controller:** `Aleph-A-1B stage2v3_on_s1_100m_final (Pareto-dominating DG champion)` (`gguf_sha256=ca7d7110296c4ea6...`, `adapter_sha256=b50be587d03f69bc...`, `local_rtx5080_q8_0_gguf (vramorama, 0.00 CU, temp=0.0)`)
- **Pinned Inky Worker / Self-Directed:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`tokenizer_sha256=7f332727f9a3f093...`, billing `$0.00 -> $0.00`)
- **Shared Ceilings (All 3 Arms):** `12000` real combined tokens (`controller_prompt + controller_completion + worker_prompt + worker_completion`), `240000 ms` wall deadline, mid-run shock at `45%` of combined tokens.
- **Identical Task Visibility & Fairness Controls:** Zero archetype labels, zero oracle hints, zero `recommendation` fields. All three arms solve the exact PR #378 deterministic verifiers via live Inky calls and get the same opportunity to resolve prerequisites and repair after shocks or verifier errors.

![Live Anytime Banking Curve](live_experiment_anytime_curve.svg)

## Headline Live Results (Separate Resource Currencies)

| Arm | Fraction Banked | Mean Banked | Anytime AUC | Pre-Shock Banked | Combined Tokens (Ctrl + Wrk) | Ctrl Calls | Wrk Calls | Mean Wall (s) | Tokens / Banked Unit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DG + Inky (Live)** | `0.0000` | `0.00` | `0.0000` | `0.00` | `12120` (`12120` + `0`) | `84` | `0` | `25.0s` | `—` |
| **Competent Fixed-Ticket + Inky** | `0.5757` | `3.17` | `0.3663` | `1.78` | `6901` (`0` + `6901`) | `0` | `38` | `35.1s` | `2179.4` |
| **Inky Self-Directed (Live)** | `0.3030` | `1.67` | `0.1995` | `1.67` | `12693` (`11770` + `922`) | `56` | `7` | `46.9s` | `7615.9` |

## Anytime Verified Work Banked vs Real Combined Token Ceiling

| Arm | @ 25% Budget | @ 50% (Post-Shock) | @ 75% Budget | @ 100% Deadline | Invalid Acts | Traps Abandoned | Prereqs Resolved | Repairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DG + Inky | `0.00` | `0.00` | `0.00` | `0.00` | `78` | `0/6` | `0/6` | `0` |
| Competent Fixed-Ticket + Inky | `0.95` | `1.78` | `3.17` | `3.17` | `0` | `6/6` | `6/6` | `8` |
| Inky Self-Directed | `0.00` | `1.67` | `1.67` | `1.67` | `1` | `5/6` | `8/6` | `0` |

## Paired Portfolio-Clustered Comparisons (2,000-Draw Bootstrap 95% CI, n=6 Portfolios)

| Comparison | Metric | Mean Delta | 95% Bootstrap CI | By Shock (`gpu_lease_shrink` / `evidence_superseded` / `verifier_rejection`) |
|---|---|---:|---|---|
| DG + Inky vs Competent Fixed-Ticket | `fraction_banked` | `-0.5757` | `[-0.7515, -0.3758]` | `-0.427` / `-0.727` / `-0.573` |
| DG + Inky vs Competent Fixed-Ticket | `anytime_banking_auc` | `-0.3663` | `[-0.5055, -0.2273]` | `-0.196` / `-0.458` / `-0.444` |
| DG + Inky vs Inky Self-Directed | `fraction_banked` | `-0.3030` | `[-0.4545, -0.1515]` | `-0.227` / `-0.455` / `-0.227` |
| DG + Inky vs Inky Self-Directed | `anytime_banking_auc` | `-0.1995` | `[-0.3010, -0.0936]` | `-0.148` / `-0.296` / `-0.155` |
| Inky Self-Directed vs Competent Fixed-Ticket | `fraction_banked` | `-0.2727` | `[-0.3213, -0.2242]` | `-0.200` / `-0.273` / `-0.345` |
| Inky Self-Directed vs Competent Fixed-Ticket | `anytime_banking_auc` | `-0.1668` | `[-0.2549, -0.0745]` | `-0.049` / `-0.163` / `-0.289` |

## Per-Portfolio Breakdown (All 6 Dev Portfolios)

| Portfolio | Shock | DG Banked (AUC / Tok) | Fixed-Ticket Banked (AUC / Tok) | Inky-Self Banked (AUC / Tok) |
|---|---|---|---|---|
| `port-dev-p4-e0` | `gpu_lease_shrink` | `0.00/5.50` (`0.00` / `12051`) | `3.60/5.50` (`0.32` / `6553`) | `2.50/5.50` (`0.30` / `12727`) |
| `port-dev-p4-e1` | `evidence_superseded` | `0.00/5.50` (`0.00` / `12135`) | `4.40/5.50` (`0.60` / `6632`) | `2.50/5.50` (`0.31` / `12129`) |
| `port-dev-p4-e2` | `verifier_rejection` | `0.00/5.50` (`0.00` / `12136`) | `1.90/5.50` (`0.29` / `7513`) | `0.00/5.50` (`0.00` / `13317`) |
| `port-dev-p5-e0` | `gpu_lease_shrink` | `0.00/5.50` (`0.00` / `12127`) | `1.10/5.50` (`0.08` / `7356`) | `0.00/5.50` (`0.00` / `12945`) |
| `port-dev-p5-e1` | `evidence_superseded` | `0.00/5.50` (`0.00` / `12135`) | `3.60/5.50` (`0.31` / `6598`) | `2.50/5.50` (`0.28` / `12592`) |
| `port-dev-p5-e2` | `verifier_rejection` | `0.00/5.50` (`0.00` / `12136`) | `4.40/5.50` (`0.60` / `6756`) | `2.50/5.50` (`0.31` / `12449`) |

## Mechanistic Diagnosis (Verbatim Receipt Audit)

1. **Frozen Pinned `DG` (`Aleph-A-1B stage2v3_on_s1_100m_final`) Fails Zero-Shot Portfolio Control (`0.00%`, `0` worker calls):**
   - Although `stage2v3` emitted valid 39-token `check_prereq` JSON on a 2-item connectivity probe, on the full 4-item neutral portfolio state JSON (`~680` prompt tokens) it collapsed into echoing the input state object (`{"banked_value":0.0,"last_observation":null,"queue":[...]}`) across `78/84` controller turns, exhausting the `12,000`-token ceiling before issuing any worker delegation.
   - This directly separates offline harness calibration (`FIRST_EXPERIMENT_PORTFOLIO.md`) from real zero-shot DG capability and provides a clean, non-saturated target for dedicated DG controller post-training.
2. **Real `Inky Self-Directed` Discovers Work Early (`pre_shock=1.67`, `5/6` traps abandoned, `55/56` valid actions) but Starves Itself via Planning Overhead (`30.30%`, `AUC 0.1995`):**
   - On `4/6` portfolios, `Inky-Self` probed custody (`check_prereq`), identified the high-value active task (`2.50`), solved it via Inky worker, and banked `2.50` **before the 45% shock** (even beating Fixed-Ticket pre-shock on `p4-e0`: `2.50` vs `0.00`).
   - However, running a 26.2B reasoning model as its own step-by-step controller cost **`70,622` controller tokens** (`92.7%` of its `76,159` combined tokens; `~1,261` tok/turn across `56` turns even at `reasoning_effort="low"`), leaving only **`5,537` worker tokens** (`7` worker calls total) and hitting the `12,000` ceiling before banking second items (`7,615.9` combined tok/banked unit).
3. **`Competent Fixed-Ticket + Inky` Leads All 3 Live Arms (`57.57%`, `AUC 0.3663`, `6,901` mean combined tokens, `2,179.4` tok/unit):**
   - Paying **`0` controller tokens**, the competent schema-aware ticket resolved `6/6` prerequisites, abandoned `6/6` traps after 1 verifier error, ran `8` post-shock/error repairs, and banked `100%` of feasible `evidence` and `world_pair` tasks (`3.17/5.50` mean banked).
   - Remaining failures on `Fixed+Inky` came from `novel_graphs` and `allocation` combinatorial tasks truncating inside Inky's `1,024`-token `<|content_thinking|>` window (`invalid_or_missing_json_artifact`), plus post-shock invalidation on item 4.
4. **Decisive Benchmark Takeaway:**
   - Right now, **neither** frozen `DG` (`0.00%`) **nor** self-directed `Inky` (`30.30%`) beats a competent zero-overhead fixed ticket (`57.57%`) under matched real combined token budgets.
   - The concrete path for a post-trained `1B` DG controller to beat **both** baselines is clear: keep controller overhead compact (`< 350` tok/turn, ~`3.6×` cheaper than `Inky-Self`), probe custody before delegating (saving Fixed-Ticket's wasted trap and pre-prereq Inky calls), and bank cheap wins before the `45%` shock. Confirmation remains **100% sealed**.

