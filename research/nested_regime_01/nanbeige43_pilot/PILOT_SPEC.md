# Bounded Mature `Nanbeige4.3-3B` Post-Training Pilot Specification (Prep-Only — NOT Launched)

- **Target Checkpoint:** `Nanbeige/Nanbeige4.3-3B` @ commit `1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`config_sha256 = 350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d`)
- **Native Looped Backbone:** `22` physical decoder layers × `num_loops = 2` (`44` effective layers, `hidden_size = 3072`, `intermediate_size = 10752`, `48` Q / `8` KV heads, `bfloat16`).
- **Hard Execution Status:** `nanbeige43_gpu_launched = false`, `gpu_vram_mib = 0`, `paid_compute_usd = 0.0`. GPU launch is **fail-closed** (`run_vramorama_pilot_template.ps1` exits `2` unless explicit human authorization `NESTED_REGIME_01_AUTHORIZE_GPU=1` is provided).

## 1. Why `Nanbeige4.3-3B` Is the Direct Mature Target of `NESTED-REGIME-01`

1. `NanbeigeModel.forward` natively executes a 2-loop recurrence (`for loop_idx in range(num_loops)`) collecting `all_loop_outputs[0]` (post-loop 0, 22 layers) and `all_loop_outputs[1]` (post-loop 1, 44 layers).
2. Per `DECISION_HOLD_1B.json @ d009c998`, ordinary `sft_v2_replay` (`40%` pretrain replay, `600` steps, `lr = 1e-4`) eliminates language forgetting (`4.3×–11.3×` reduction), while intermediate next-token LM CE hurts counterfactual constraint integration (`-6` to `-14 pp`).
3. Therefore this bounded pilot **strictly disables intermediate next-token CE (`weight = 0.0`)** and attaches a lightweight **Centipede Verified-Transition Guide (`centipede.verified_transition.v1`, `τ = 0.25`)** across `loop_idx = 0 → 1` on compositional `(L >= 2, G >= 1)` reasoning traces, anchored by `40%` pretrain replay and frozen base weights (LoRA `r = 16, α = 32` on `q/k/v/o/gate/up/down_proj`).

## 2. Controlled 4-Arm Matched-Budget Design

| Arm | Trainable | Replay Anchor | Centipede Transition Guide (`λ = 0.35`) | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| `nanbeige43_base_zero_shot` | No | — | None | Frozen base reference |
| `nanbeige43_replay_ce` | LoRA `r=16` | `40%` | `0.0` (terminal CE only) | Replay-anchored SFT control |
| `nanbeige43_replay_verified_transition` | LoRA `r=16` | `40%` | Verified `loop_0 → loop_1` transitions | Primary intervention |
| `nanbeige43_replay_shuffled_transition` | LoRA `r=16` | `40%` | Batch-shuffled transitions (same budget) | Placebo aux-budget control |

## 3. Fail-Closed Admission Gates & VRAMorama Budget

- **VRAMorama reservation:** `vramorama run --vram 14G --max-commit 92 --guard-power 60 --restart 3 --owner nested-regime-01-nb43` (attached supervision; no `--detach`).
- **Disjoint pilot seeds:** `[1310001..1314999]` (`0` overlap with `NESTED-REGIME-01` `[1300001..1309999]` or any sealed reserve).
- **Mandatory pre-launch checks:** (1) `dry_run_verify.py` passes on CPU (`receipts/nanbeige43_pilot_dry_run.json`), (2) `NESTED-REGIME-01` compositional dev EvalMath preflight passes, (3) explicit human approval.
