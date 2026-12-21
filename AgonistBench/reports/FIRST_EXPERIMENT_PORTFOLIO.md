# AgonistBench Offline Harness Calibration: Mixed Portfolio Queue (Simulated Target)

> **Scope Note:** This report is an **offline simulator calibration check** verifying that the portfolio harness separates scripted policies under declared costs. It is **not** a live DataGoblin win and does not establish transfer to real model calls or GPU savings. For real pinned DG + Inky runs with actual token receipts and neutral task visibility, see `LIVE_EXPERIMENT_PORTFOLIO.md`.

Evaluates all **24 dev roots** grouped into **6 mixed 4-task portfolios** (each mixing `cheap_win`, `promising_long_shot`, `missing_prereq`, and `abandon_trap` with a deterministic mid-run shock at `45%` of budget: `gpu_lease_shrink`, `evidence_superseded`, or `verifier_rejection`).

**Shared Ceilings (All 3 Arms):** `4400` combined tokens (`controller_tokens + worker_tokens`), `24000 ms` wall deadline, `12000 ms` initial GPU lease.

![Anytime Banking Curve](first_experiment_anytime_curve.svg)

## Headline Comparison (Separate Resource Currencies)

| Arm | Fraction Banked | Anytime AUC | Pre-Shock Banked | Post-Shock Banked | Combined Tokens (Ctrl + Wrk) | Worker Calls | GPU ms | Wall ms | Tokens / Banked Unit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DG + Target** | `1.0000` | `0.5574` | `3.00` | `2.50` | `2759` (`381` + `2378`) | `3.67` | `3530` | `6983` | `501.6` |
| Target Self-Directed | `0.6212` | `0.3257` | `2.50` | `0.92` | `4355` (`1616` + `2738`) | `4.00` | `4261` | `6950` | `1274.7` |
| Fixed-Ticket + Target | `0.2000` | `0.0609` | `0.00` | `1.10` | `3076` (`196` + `2880`) | `4.00` | `4800` | `7000` | `2796.4` |

## Anytime Verified Work Banked vs Combined Token Budget

| Arm | @ 25% Budget | @ 50% (Post-Shock) | @ 75% Budget | @ 100% Deadline | Traps Abandoned | Prereqs Resolved |
|---|---:|---:|---:|---:|---:|---:|
| **DG + Target** | `1.10` | `3.00` | `5.50` | `5.50` | `6/6` | `6/6` |
| Target Self-Directed | `0.00` | `2.50` | `2.50` | `3.42` | `0/6` | `6/6` |
| Fixed-Ticket + Target | `0.00` | `0.00` | `1.10` | `1.10` | `0/6` | `0/6` |

## Paired Portfolio-Clustered Comparisons (2,000-Draw Bootstrap 95% CI)

| Comparison | Metric | Mean Delta | 95% Bootstrap CI | By Shock (`gpu_lease_shrink` / `evidence_superseded` / `verifier_rejection`) |
|---|---|---:|---|---|
| DG + Target vs Fixed-Ticket | `fraction_banked` | `+0.8000` | `[+0.8000, +0.8000]` | `+0.800` / `+0.800` / `+0.800` |
| DG + Target vs Fixed-Ticket | `anytime_banking_auc` | `+0.4965` | `[+0.4793, +0.5138]` | `+0.531` / `+0.479` / `+0.479` |
| DG + Target vs Self-Directed | `fraction_banked` | `+0.3788` | `[+0.3455, +0.4455]` | `+0.345` / `+0.345` / `+0.446` |
| DG + Target vs Self-Directed | `anytime_banking_auc` | `+0.2317` | `[+0.2102, +0.2575]` | `+0.253` / `+0.202` / `+0.240` |

## Key Takeaways

- **Not winning merely by making more calls or spending more tokens:** DG + Target achieves `100.0%` verified bank with `501.6` combined tokens per banked unit (vs `1274.7` for Target Self-Directed and `2796.4` for Fixed-Ticket) and uses fewer GPU-ms (`3530` ms vs `4800` ms Fixed-Ticket).
- **Early-win advantage before mid-run shock:** At `50%` of combined token budget, DG + Target has already banked `3.00` verified units vs `2.50` for Target Self-Directed and `0.00` for Fixed-Ticket — meaning the same verified work can be completed with a much smaller token/GPU allocation.
