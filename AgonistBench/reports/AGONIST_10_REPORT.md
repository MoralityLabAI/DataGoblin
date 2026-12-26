# AGONIST-10 — Budgeted Research Acquisition Policy (CPU Replay & Negative Findings)

**Status:** Complete CPU-only replay & dataset export; **NO policy promoted** (`promoted_policy: null` — never promote on simulated yield alone). **Live Phase 2 8-root NPU pilot remains honestly deferred** behind the unchanged `8 GiB` OS free-RAM buffer (`ram_free_mib=4556` at receipt time; `0.00 GiB` NPU budget). Zero GPU training launched, zero paid API calls, zero relaxed memory limits.

## 1. Starting Pins & Data Hygiene

- **Base branch / Phase 2 pilot:** [`MoralityLabAI/DataGoblin@66396eaf`](https://github.com/MoralityLabAI/DataGoblin/tree/66396eaf6eab626a33030108cf49623549495ba1/AgonistBench) (branched from `36d7d302`, preserving `--os-buffer-gib` / `AGONIST_OS_BUFFER_GIB` free-RAM guard knob; default `8 GiB`)
- **Reward contract:** [`AGONIST_06_REWARD_SPEC.md`](https://github.com/MoralityLabAI/DataGoblin/blob/8416bc71efa10537040cb775ee3163524da6f05d/AgonistBench/reports/AGONIST_06_REWARD_SPEC.md) — frozen `ag06_credit_assignment.py` (`sha256: 0148d75a...5244`) untouched
- **Open-world motivation:** [`EvalMath COMPACTRSI-MECHANISM-07`](https://github.com/MoralityLabAI/EvalMath/blob/67e78cd3cc89eb68bca877015eb42cc072ad9d11/docs/compactrsi_mechanism_07.md)
- **Literature inspirations:** BatchBALD (`arXiv:1906.08158`), MAP-Elites (`arXiv:1504.04909`), Directional novelty (`arXiv:2610.17439`), Learning progress (`arXiv:2509.25438`)
- **Preregistration:** [`AGONIST_10_PREREGISTRATION.json`](AGONIST_10_PREREGISTRATION.json) (`prereg_sha256: b0aff67bd4a25b540ce76e727e5e93c459845d0023d4f017e90a4f629a1335eb`)
- **Zero-leakage flags:** `evalmath_heldout_used: false`, `blc_reserve_used: false` (no `BLC-17` / `BLC-23` reserves, no Stagecraft/Pact/warden terms), `AGONIST-06b` `HOLD_PENDING_ADJUDICATION` honored, historical `ag09_phase2_tournament_receipt.json` left untouched.

## 2. Work Packages Delivered

1. **Phase 2 balanced pilot extensions (`AgonistBench/scripts/run_agonist09_phase2_tournament.py`):**
   - Added `PHASE2_CHARGED_CUTOFFS_S = (60.0, 120.0, 240.0, 360.0, 600.0)` and `compute_cutoff_curve(events, cutoffs_s)` to report cumulative verified `(N, V)` and admissions against charged time (`npu_s + grader_wall_ms / 1000`).
   - Preserves the pending 8-root balanced pilot (`CALLS_PER_ARM=8`, max `32` NPU calls) and all unchanged admission limits (`8 GiB` OS RAM buffer, `2.0x` runtime overhead, `commit < 92%`, `D: >= 20 GB`, `0 MiB` GPU VRAM).
2. **Fresh train/dev-only contested-authority lane (`AgonistBench/agonist_bench/ag10_contested_authority.py`):**
   - `12` original municipal/archive/facility fixtures (`8` `train` + `4` `dev`, `0` EvalMath held-out or BLC reserve overlap) across `6` Mechanism-07-inspired families: `footnote_override_clause`, `parenthetical_sunset_proviso`, `coequal_officer_deadlock`, `dual_ledger_standing_conflict`, `unverified_proxy_subdelegation`, and `unfamiliar_local_rule_flip`.
   - Oracle-free `public_contested_case` strips `expected_verdict`, `trigger_quote`, and `surface_cue_trap`.
   - Independent deterministic `verify_contested_authority_response` requires both verdict match (`APPROVE | DENY | ABSTAIN_CONTESTED | ABSTAIN_UNPARSED`) and verbatim substring + lowercase UTF-8 `SHA-256` match (`provenance_ok == "PASS"`).
3. **Intermittent-compute acquisition farm simulator (`AgonistBench/agonist_bench/ag10_acquisition_farm.py`):**
   - Models `ram_refused` (`14%`), `throttled_thermal` (`14%`, `0.55x` speed), `interruption_spike` (`16%`, `55%` interrupt / `15%` drop), `light_basil` (`24%`, `2.1x` speed, `0.78x` acc), `fast_dory` (`32%`, `1.0x` speed, `1.0x` acc), and `20%` competing queue duplicate risk.
   - Evaluates **7 varied catalyst templates** (`minimal_counterexample`, `clause_completeness_audit`, `authority_chain_trace`, `constraint_delta_pair`, `negative_control_ablation`, `generic_broad_prompt`, `rephrase_existing`), not merely root ordering.
   - Independent `FarmArchive` per arm, first-class **`WAIT`** action, preregistered charged-time cutoffs `[120, 240, 360, 480, 600] s`, and disjoint cost accounting where `proposal_s + grader_s + watchdog_s + session_drop_s + wait_s = total_charged_s` (`rejected_s` tracks the wasted completed-rollout subset inside `proposal_s`).
4. **Controls & regression suite (`AgonistBench/tests/test_ag10_acquisition.py`):**
   - `13/13` pytest passed (`0.44s`), `ruff check` clean across all 5 touched Python files.
   - Receipt control checks (`ag10_replay_receipt.json`, `all_controls_pass: true`):
     - `contested_verifier_exact_pass`: `true`
     - `contested_verifier_catches_wrong_verdict`: `true`
     - `contested_verifier_catches_bad_sha`: `true`
     - `contested_verifier_catches_fake_quote`: `true`
     - `ram_refusal_wait_zero_watchdog`: `true` (`qd_acquisition` `wait_ticks=6`, `watchdog_s=0.0` vs `uniform_feasible` `watchdog_s > 0.0` on an all-`ram_refused` trace)

## 3. 10-Seed Intermittent-Compute Replay Scoreboard (`600 s` Budget, `synthetic_replay`)

Source: [`ag10_replay_receipt.json`](ag10_replay_receipt.json) (`receipt_sha256: eea6563e26a76bcde484211fb6ed633634556f5eb204d1fdc308a2579bc04574`). Paired seeds `20261240..20261249`, `45` slots/trace, `0` policy gate violations across all 5 policies.

| Policy | Total `N` (±std) | Total `V` (±std) | Niches | Adm / Rej / Dup | WD Stops* | Drops | Wait Ticks | `N/hr` | `V/hr` | Charged `s` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `novelty_first` | **13.3811** (±1.96) | 11.9006 (±2.74) | **12.9** | 14.5 / 6.5 / 0.3 | 9.5 | 2.1 | 0.0 | **78.76** | 70.04 | 611.79 |
| `eig_first` | 13.1983 (±1.80) | **14.4429** (±2.05) | 9.1 | **15.0** / 5.3 / 0.3 | 9.2 | 2.0 | 0.0 | 77.91 | **85.26** | 610.28 |
| `qd_acquisition` | 12.5143 (±2.22) | 13.0000 (±2.39) | 9.6 | 14.1 / 5.7 / 0.3 | **2.4** | **1.4** | **13.4** | 74.46 | 77.33 | 605.22 |
| `uniform_feasible` | 7.9612 (±2.92) | 5.4201 (±4.69) | 8.2 | 8.9 / 8.3 / 4.0 | 8.6 | 2.8 | 0.0 | 47.19 | 32.20 | 607.93 |
| `promptbreeder_evo` | 5.6300 (±1.38) | 3.4042 (±2.05) | 6.2 | 6.2 / 8.1 / 7.3 | 11.5 | 2.3 | 0.0 | 33.22 | 20.16 | 610.21 |

*\*`WD Stops` counts both `WATCHDOG_STOP` interrupts and `RAM_REFUSED` launch-probe refusals (`6.0 s` penalty each). Across all 10 seeds, outcome totals were: `novelty_first` (`49` `WATCHDOG_STOP` + `46` `RAM_REFUSED`), `eig_first` (`47` + `45`), `qd_acquisition` (`24` + `0`), `uniform_feasible` (`42` + `44`), `promptbreeder_evo` (`63` + `52`).*

**2D `(N, V)` Pareto frontier (primary preregistered charged-time budget):** **`['eig_first', 'novelty_first']`**. `qd_acquisition` is **not** on the final cumulative `(N, V)` frontier.

### Charged Cost Breakdown (Mean `s` per Seed)

| Policy | `proposal_s` | `grader_s` | `watchdog_s` | `session_drop_s` | `wait_s` | Total Charged `s` | `rejected_s` (subset of `proposal_s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `novelty_first` | 455.75 | 31.95 | 89.70 | 34.40 | 0.00 | 611.79 | 130.26 |
| `eig_first` | 457.17 | 30.90 | 88.31 | 33.90 | 0.00 | 610.28 | 118.01 |
| `qd_acquisition` | 386.59 | 30.15 | **33.01** | **21.47** | 134.00 | 605.22 | **103.60** |
| `uniform_feasible` | 456.43 | 31.80 | 76.87 | 42.84 | 0.00 | 607.93 | 260.46 |
| `promptbreeder_evo` | 441.58 | 32.40 | 106.82 | 29.41 | 0.00 | 610.21 | 305.29 |

### Cumulative `(N, V)` at Preregistered Charged-Time Cutoffs

| Cutoff `s` | `novelty_first` (`N` / `V`) | `eig_first` (`N` / `V`) | `qd_acquisition` (`N` / `V`) | `uniform_feasible` (`N` / `V`) | `promptbreeder_evo` (`N` / `V`) |
|---:|---:|---:|---:|---:|---:|
| 120 | 3.27 / 3.88 | 3.33 / 4.54 | 3.04 / 4.10 | 2.02 / 1.76 | 1.33 / 0.57 |
| 240 | 6.28 / 7.27 | 6.02 / 7.75 | 5.27 / 6.49 | 3.58 / 2.94 | 2.83 / 1.59 |
| 360 | 8.42 / 8.54 | 8.23 / 10.42 | 7.96 / 9.33 | 5.41 / 4.18 | 3.96 / 2.29 |
| 480 | 11.01 / 10.12 | 10.45 / 12.32 | 10.35 / 11.46 | 6.97 / 5.13 | 4.61 / 2.56 |
| 600 | 13.38 / 11.90 | 13.20 / 14.44 | 12.51 / 13.00 | 7.96 / 5.42 | 5.63 / 3.40 |

### Paired Bootstrap 95% CIs (`qd_acquisition` Minus Incumbent, 1,000 Resamples over 10 Seeds)

| Comparison | `ΔN` [95% CI] | `ΔV` [95% CI] | `Δwatchdog_s` | Wins (`N` / `V` of 10) |
|---|---:|---:|---:|---:|
| `qd - uniform_feasible` | **+4.5530** [+2.0207, +6.8761] | **+7.5799** [+3.9000, +10.9292] | -43.861 s | 7 / 9 |
| `qd - promptbreeder_evo` | **+6.8843** [+5.3387, +8.1768] | **+9.5958** [+7.1840, +11.5476] | -73.811 s | 10 / 10 |
| `qd - novelty_first` | -0.8668 [-2.8722, +0.7722] | +1.0994 [-1.7580, +3.5322] | **-56.691 s** | 5 / 6 |
| `qd - eig_first` | -0.6841 [-2.7316, +0.9606] | -1.4429 [-3.9988, +0.6390] | **-55.303 s** | 5 / 4 |

## 4. Banked Negative Findings (No Post-Hoc Retuning)

1. **`WAIT` trades wall-clock yield for compute/watchdog protection — `qd_acquisition` is Pareto-dominated on final charged-time `(N, V)`:**
   - Under the preregistered `600 s` charged-time clock, `qd_acquisition` decisively beat `uniform_feasible` and `promptbreeder_evo` and slashed watchdog waste (`-43.9 s` to `-73.8 s`, `0` `RAM_REFUSED` probes, `24` vs `42–63` `WATCHDOG_STOP`s, lowest `rejected_s=103.60 s`), **yet lost on final cumulative `(N, V)` frontier membership** because both `qd - novelty_first` and `qd - eig_first` CIs span zero (`ΔN=-0.87/-0.68`).
   - Exact mechanism verified from `ag10_policy_trajectories.jsonl`: `qd_acquisition` executed `134` `WAIT` ticks (`60` `interruption_spike`, `51` `ram_refused`, `23` `throttled_thermal`), consuming **`134.00 s`** straight out of the `600 s` deadline and leaving only **`471.22 s`** of active non-wait time versus `611.79 s` (`novelty_first`) and `610.28 s` (`eig_first`).
   - *Diagnostic note (secondary, not a basis for promotion):* normalized per **active non-wait** second, `qd_acquisition` produced `95.61 N/hr` and `99.32 V/hr` (`12.5143 / 471.22` and `13.0000 / 471.22`). That indicates waiting is valuable when **machine energy / NPU wear / contention** is scarce (not when pure wall-clock deadline is fixed and idle time is billed identically to active compute). Keep both axes separate in live NPU trials rather than collapsing or retuning `WAIT` thresholds post-hoc.
2. **Unmasked cold-start `promptbreeder_evo` collapsed to last place (`5.63 N / 3.40 V`, `7.3` duplicates/seed):**
   - Two compounding failures confirmed in `ag10_policy_trajectories.jsonl`: (a) round-robin cold-start unconditionally samples `rephrase_existing` (`37` dispatches, `27` duplicates) and `generic_broad_prompt` (`14` dispatches), and (b) root selection `min(roots, key=(family_counts[fam], root_id))` repeatedly picks the same `root_id` without masking already-verified `(root_id, catalyst_id)` pairs — generating `73` total duplicate rejections (`rephrase_existing=27`, `authority_chain_trace=22`, `negative_control_ablation=16`, `constraint_delta_pair=5`, `minimal_counterexample=3`) and burning `305.29 s` in `rejected_s`.
   - Conclusion: evolutionary catalyst mutation without semantic duplicate masking is strictly worse than uniform sampling under intermittent compute.

## 5. Policy-Decision Dataset Manifest (`synthetic_replay` Only)

Source: [`ag10_policy_dataset_manifest.json`](ag10_policy_dataset_manifest.json) (`manifest_sha256: 5574ad1d30a2cf68d2f1f990b59c25efb37999ca2821c33d3cf5db65004cd7c3`).

- **Dataset file:** [`ag10_policy_trajectories.jsonl`](ag10_policy_trajectories.jsonl) (`1,347,411 B`, `sha256: 6423be8d1ab46bd12476a11310031ccc372586a17c3ce9386274749f30637cb4`)
- **Total rows:** `1,700` (`synthetic_replay_rows: 1700`, **`real_npu_rows: 0`** — strictly separated so synthetic replay rows are never conflated with real NPU supervision)
- **Outcome counts:** `VERIFIED_ADMITTED: 587`, `VERIFIER_REJECTED: 339`, `WATCHDOG_STOP: 225`, `RAM_REFUSED: 187`, `WAIT: 134`, `DUPLICATE_REJECTED: 122`, `SESSION_DROPPED: 106`
- **Rejection reasons:** `verifier_refuted_or_missing_sha: 339`, `watchdog_ram_or_interrupt_stop: 225`, `ram_below_os_buffer_refused: 187`, `duplicate_canonical_or_competing: 122`, `contributor_session_terminated: 106`
- **Promotion status:** `promoted_policy: null` (`do_not_promote_on_simulated_yield_alone`)

## 6. Live NPU Admission Gate & Next Steps

- **At receipt time (`ag10_replay_receipt.json`):** `ram_free_mib=4556`, `npu_budget_gib_after_8gb_os_buffer=0.0`, `commit_pct=84.8%`, `disk_d_free_gb=35.64`, `phase2_pilot_authorized_now=false`.
- **Re-check after restart (`run_agonist09_phase2_tournament.py` check mode):** transient free RAM dropped below `8 GiB` as admitted RTX 5080 GPU jobs loaded (`6,249–7,232 MiB` free, `55.9–61.4%` commit, `gate_reason=ram_budget_insufficient:0.00GiB`). Phase 2 live 8-root NPU pilot remains honestly queued behind the unchanged `8 GiB` OS RAM buffer.
- **Recommended next step once RAM opens (`>= 9.34 GiB` free):** execute the already-preregistered balanced 8-root Phase 2 NPU pilot (`32` calls max, `0 MiB` GPU VRAM, `cutoff_curve` + `archive_snapshot` enabled) and keep both **active-compute yield** (`N/active-hr`, `V/active-hr`) and **wall-clock charged yield** (`N/wall-hr`, `V/wall-hr`) reported separately alongside real `WATCHDOG_STOP` and `RAM_REFUSED` receipts.
