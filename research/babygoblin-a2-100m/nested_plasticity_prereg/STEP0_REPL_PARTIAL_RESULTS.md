# Step-0 Pretraining Replication — Partial Status Report (`BG-STEP0-REPL-01`)

**Status:** `PAUSED_PARTIAL_N1_PUBLISHED` (`2/6` full runs completed + `1` pretrain saved; stopped cleanly on user request while an external WSL2 `vmwp.exe` process spilled `~20.2 GiB` into system RAM).  
**Verdict scope:** **`n = 1` paired step-0 seed (`20270101`) is a screen only — not a confirmatory architecture verdict.**  
**Scale disclosure:** Scaled-width `SharedCoreBabyGoblin` (`14` physical blocks, `24` executed visits, `d=512`, `ff=2240`, `8h/2kv`, `head_dim=64`, tied `vocab=49,152`, **`82,524,672` unique params**) trained from fresh step-0 init on local `aleph-direct-A-10m-replacement-v2` (`149` steps, **`9,764,864` packed positions**, **`4,710,808` active labels** on `20270101`; exact `init_max_abs_diff = 0.0`, `visit_distances = [10]` vs `[5]`). **Not** a full `1.018B` / `100M`-token rerun.  
**Seals intact:** `bg_confirm_local` (`[54001..54064]`), `[56001..56064]`, GRPO confirmation, and all prior `BPD #438` / external cohorts remain **sealed**.  
**Harness & prereg:** [`run_step0_repl.py`](run_step0_repl.py) (`ae9fe518`), [`STEP0_REPL_PREREG.md`](STEP0_REPL_PREREG.md).

## 1. Raw Pretraining Results (Step-0 Init → 149 Steps)

| Run | Active Labels | `val_10m_mix` (nats/B) | `dev_panel` (nats/B) | `ret_cd` (nats/B) | `BLiMP` (600) | `proc_fc` (256) | `dev-gb` triple | Shifted `dev_panel` `k=1 / k=2 / k=3` | Peak Res (GB) | Wall (s)* |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `direct s=20270101` | 4,710,808 | **1.2872** | **1.8468** | **1.6503** | **0.6017** | **0.4883** | 0.0000 | `1.8673 / 1.8468 / 1.8527` | 5.18 | 1602.9 |
| `a2 s=20270101` | 4,710,808 | 1.3273 | 1.8828 | 1.6788 | 0.5917 | 0.4727 | 0.0000 | `1.8966 / 1.8828 / 1.8921` | 5.23 | 2533.4 |
| `a2 s=20270102` *(pretrain only)* | 4,712,934 | 1.2970 | 1.8567 | 1.6586 | 0.5883 | 0.4570 | 0.0000 | `1.8730 / 1.8567 / 1.8624` | 5.30 | 885.1 |

*\*Wall times are **not** comparable: GPU contention varied across runs (`a2 s=20270102` ran uncontended at `11,033 pos/s`; `s=20270101` shared the card under `sw_power_cap`). Peak VRAM remained strictly inside the `5,500 MiB` VRAMorama lease (`0` spill from `bg-step0-repl-01`).*

- `A2 − Direct` raw delta on paired seed `20270101`: `val_10m_mix +0.0401`, `dev_panel +0.0360`, `ret_cd +0.0285` nats/B (Direct lower/better); `BLiMP −1.00 pp`, `proc_fc −1.56 pp`; shifted-depth `k=2→3` drift `+0.0059` (Direct) vs `+0.0093` (A2).
- `a2 s=20270102` pretrain is notably closer to `direct s=20270101` (`1.2970` vs `1.2872`), underscoring why `n = 1` seed must **not** be read as an architectural verdict.

## 2. Post-Training Results (`bg_fit_atlas → bg_dev_select`, Seed `20270101`)

Identical `LoRA r=24, alpha=48`, `3` epochs, `batch_size=8`, `uniform_base` vs `traj_all` (`λ = 0.05` on all `20` core visits):

| Arch / Arm | `EM` | `Schema` | `fc_acc` | `dec_nll` | `margin` | `strict_json` | `dep_graph` | `state` | `stale` | `alloc` | `val_10m` (n/B) | `dev_panel` (n/B) | `ret_cd` (n/B) | `BLiMP` | `proc_fc` | `fg_cos` | Peak Res |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct / uniform_base` | 0.3571 | 1.000 | **0.5692** | **1.7069** | **0.3831** | 0.0000 | 0.4531 | 0.5234 | 0.0000 | 0.0000 | 1.4634 | 2.0602 | 1.7860 | **0.6033** | 0.4688 | 0.8714 | 2.32 GB |
| `direct / traj_all` | 0.3571 | 1.000 | 0.5647 | 1.7087 | 0.3826 | 0.0000 | 0.4531 | 0.5234 | 0.0000 | 0.0000 | **1.4517** | **2.0455** | **1.7746** | 0.5933 | 0.4727 | 0.9513 | 2.31 GB |
| `a2 / uniform_base` | **0.3594** | 1.000 | 0.5335 | 1.7281 | 0.3763 | 0.0000 | **0.4688** | 0.5234 | 0.0000 | 0.0000 | 1.5434 | 2.1262 | 1.8400 | 0.5967 | **0.4922** | 0.9606 | 2.29 GB |
| `a2 / traj_all` | **0.3594** | 1.000 | 0.5357 | 1.7276 | 0.3761 | 0.0000 | **0.4688** | 0.5234 | 0.0000 | 0.0000 | 1.5305 | 2.1092 | 1.8232 | 0.5933 | **0.4922** | **0.9711** | 2.32 GB |

## 3. Paired Contrasts (Seed `20270101`, `n = 1` Only)

### A. `traj_all − uniform_base` (generic trajectory protection)
- **`Direct`:** `ΔEM = 0.0000`, `ΔSchema = 0.000`, **`Δval_10m = −0.0117`**, **`Δdev_panel = −0.0147`**, **`Δret_cd = −0.0114` nats/B**, `Δfg_cos = +0.0799`, `ΔBLiMP = −1.00 pp`, `Δproc_fc = +0.39 pp`.
- **`A2`:** `ΔEM = 0.0000`, `ΔSchema = 0.000`, **`Δval_10m = −0.0129`**, **`Δdev_panel = −0.0170`**, **`Δret_cd = −0.0168` nats/B**, `Δfg_cos = +0.0105`, `ΔBLiMP = −0.33 pp`, `Δproc_fc = 0.00 pp`.
- **Takeaway:** On this first fresh step-0 pair, `traj_all` reproduces the **same ~`0.011–0.017 nats/B` retention gain at `0.0000` EM cost** observed across `n = 5` post-training seeds on the 1B `100M` checkpoints ([`PAIRED_N5_RESULTS.md`](PAIRED_N5_RESULTS.md)). Magnitude remains slightly below the predeclared `0.02 nats/B` single-metric threshold.

### B. `A2 − Direct` (under `traj_all`)
- **`Direct` leads held-out NLL & forced-choice:** `val_10m +0.0788`, `dev_panel +0.0637`, `ret_cd +0.0486` nats/B; `fc_acc −2.90 pp`, `dec_nll +0.0189`, `margin −0.0064`.
- **`A2` leads slight greedy/procedural edges:** `EM +0.22 pp`, `dep_graph +1.56 pp`, `proc_fc +1.95 pp`, `fg_cos +0.0198`; `BLiMP` tied (`0.00 pp`).
- **Floor limitation (important):** Both `strict_json_selection` and `evidence_staleness_custody` remained at **`0.0000`** for both architectures at `d=512` / `10M` tokens. Therefore, this scaled-width `10M` pair **cannot test** the `A2` `+13.1 pp` `strict_json` / `+2.8 pp` `stale` specialization observed at `1B` / `100M`.

## 4. Receipts (No Weights in Git)
- [`receipts/step0_repl/step0_direct_s20270101.json`](receipts/step0_repl/step0_direct_s20270101.json)
- [`receipts/step0_repl/step0_a2_s20270101.json`](receipts/step0_repl/step0_a2_s20270101.json)
- [`receipts/step0_repl/a2_s20270102_pretrain_only.json`](receipts/step0_repl/a2_s20270102_pretrain_only.json)
- [`receipts/step0_repl/summary_step0_n3.json`](receipts/step0_repl/summary_step0_n3.json)
- [`receipts/step0_repl/mix10m_seq2048_manifest.json`](receipts/step0_repl/mix10m_seq2048_manifest.json)

## 5. Resume Plan
The local workspace retains the completed `a2 s=20270102` pretraining checkpoint (kept out of Git) and packed `10M` `.npz` stream; re-running `run_step0_repl.py` via `vramorama run` once the card is uncontended skips `s=20270101` and resumes directly at `post a2/uniform_base s=20270102`.
