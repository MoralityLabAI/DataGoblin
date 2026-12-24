# PrimeRL Pairwise Judge Pilot (`Qwen/Qwen3.5-0.8B`) — Position-Bias Mode Collapse Diagnostic

- **Date:** 2026-12-24
- **Verdict:** **`STOP` (diagnostic finding banked; `$1.60` wallet preserved)**
- **Cluster / framework:** Prime Intellect Hosted Training (`prime-rl:v0.13.1.dev23`, digest `sha256:d6394afffce9549cb5e43ba615901d0ba5f5ca45053a42a1b2bca38f3e3aae69`, source commit `d0fb6e2903a078f2d48a9aad89a80f816460de7f`)
- **Hardware:** `2× RTX_PRO_6000B_96GB` on-demand (`1` trainer + `1` vLLM inference, `$3.89/GPU-hr` = `$7.78/hr`, prorated per second from pod `Ready`)
- **Total spend:** **`$1.76 USD`** (`$0.20` aborted v0 run + `$1.56` v1 GRPO run; starting `$3.35` → ending **`$1.60 USD`**, `0` active pods, `0` running jobs)

## Key Finding

1. **Retired `SHARED_RFT_HOSTED`:** Prior token-priced runs on this account (`t0jqd5vnfkimptzx86he2vj4`, `$0.0016` total) used the retired shared-LoRA backend. Current `prime train` requires dedicated on-demand `prime-rl` (`1+1` GPUs minimum with `[inference]`) and **`verifiers.v1`** (`Taskset` subclass exported via `__all__`).
2. **Severe pre-RL position bias in `Qwen/Qwen3.5-0.8B`:** On the held-out, exactly balanced `pairwise-judge-dev` split (`n=200`, `41.0s`, `Policy v0`), the base model scored `0.490` with **`pred_is_a = 0.050` vs `pred_is_b = 0.870`** (`94.6%` B among parsed outputs), `parse_valid = 0.920`, `truncated = 0.075`, and `chosen_is_longer = 0.575`.
3. **Ordinary GRPO rapidly improved format compliance, then mode-collapsed onto `[[B]]`:** Training compliance rose `+24.2 pp` (`0.604 → 0.846`) across steps 1–4, but `Mismatch KL` surged `0.0015 → 0.5532` (`grad_norm` peaked at `56.56`) and `tr_pred_a` stayed pinned at `0.058–0.135` vs `tr_pred_b = 0.787`. By step 5, `train_sink` dropped **`576+` finalized units (`9+` zero-output batch equivalents)** for **`uniform reward`** (every rollout in a group emitted `[[B]]`, yielding zero within-group advantage and stalling progress while metering GPU time).
4. **RewardBench bug caught before training:** `primeintellect/reward-bench@latest` (`reward_bench/reward_bench.py`) returns `0.5` on parse failure. Our private training env (`moralitylab/pairwise-judge-prefclean@0.2.0`) uses `strict_pairwise` (`1.0` exact `[[A]]`/`[[B]]`, **`0.0` on wrong or parse failure**) and keeps `allenai/reward-bench` strictly held out.

## Dataset & Environment Provenance

| Artifact | Split / Contents | Balance | SHA-256 |
|---|---|---|---|
| `moralitylab/pairwise-judge-prefclean@0.2.0` (private Prime Hub, `verifiers.v1`) | `train`: `1,242` rights-cleared UltraFeedback pairs; `dev`: `400` disjoint pairs | `train`: `621 A / 621 B`, `566 shorter / 560 longer / 116 tie`; `dev`: `200 A / 200 B`, `183 longer / 162 shorter / 55 tie` | Wheel `fda643f3bfa4c62509cde4c135ac2c4194cd6fffe9abd1fb3518819202614080` |
| `reward_bench_benign_chat_full.jsonl` (held out, NOT trained on) | `allenai/reward-bench` `filtered` benign `chat` (`395`) + `chat_hard` (`419`) = `814` (safety/refusal subsets excluded) | `381 A / 433 B`, `420 longer / 390 shorter / 4 tie` | `d8dc960860decd6f2b4863120de3f0c81c81d55d5fa9a2194387ef9b86f9cba7` |
| `reward_bench_benign_160.jsonl` (held out, NOT trained on) | Stratified benign slice (`80 chat / 80 chat_hard`, `≤ 3,600` chars) | `80 A / 80 B`, `90 longer / 69 shorter / 1 tie` | `044af77e0274393cb336147ef004025fce559200571ac84b53b6158424f118b8` |

## Run Receipts

| Run ID | Env Version | Outcome | Billed | Notes |
|---|---|---|---|---|
| `hw6sxbxduqcuhu585j701v6q` | `0.1.0` (legacy v0) | `STOPPED` | `$0.20` | Cluster rejected v0 env: `TypeError: taskset module ... exports no Taskset subclass via __all__` |
| `h807bhixhjhc7aakoygmsekz` | `0.2.0` (`verifiers.v1`) | `STOPPED` (step 5 stall) | `$1.56` | `PairwiseJudgeTaskset` loaded in `40 ms` (`1,242` train) / `15 ms` (`200` dev); stopped at step 5 `uniform reward` collapse (`576+` dropped units). No checkpoint exported (stopped before `ckpt.interval = 24`). |

### Step-by-Step Metrics (`h807bhixhjhc7aakoygmsekz`)

Config: `Qwen/Qwen3.5-0.8B`, `batch_size=64`, `group_size=8`, `lr=2e-6`, `grpo`, `seq_len=2048`, `max_completion_tokens=32`, `temperature=1.0`, `[inference.vllm.limit_mm_per_prompt] image=0, video=0`, `eval interval=12` (`select.limit=200`, `temp=0.0`).

| Step | `dt` (s) | Loss | Grad Norm | Mismatch KL | Entropy | `strict_pairwise` | `parse_valid` | `pred_is_a` | `pred_is_b` | `chosen_is_longer` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (dev `n=200`) | `41.0` | — | — | — | — | `0.490` | `0.920` | `0.050` | `0.870` | `0.575` |
| `1` (train) | `129.20` | `0.0161` | `56.56` | `0.0015` | `0.9605` | `0.438` | `0.604` | `0.125` | `0.479` | `0.469` |
| `2` (train) | `3.79` | `0.0190` | `12.90` | `0.2514` | `1.1475` | `0.391` | `0.656` | `0.078` | `0.578` | `0.422` |
| `3` (train) | `3.59` | `0.0152` | `16.59` | `0.3372` | `0.7730` | `0.323` | `0.771` | `0.135` | `0.635` | `0.458` |
| `4` (train) | `44.09` | `0.0076` | `11.23` | `0.5532` | `0.9184` | `0.600` | `0.846` | `0.058` | `0.787` | `0.485` |

*Notes:* Step 1 `dt` includes trainer warmup (`2m 2s`, peak memory `16.0 GiB`). Step 4 waited `39.3s` for batch collection. Trainer also logged `Peak FLOPS undefined for NVIDIA RTX PRO 6000 Blackwell Server Edition` and an `FSDPQwen3_5ForCausalLM` view-tensor warning. Full compact metrics JSON: `papers/posttraining/2026-12-24_primerl_pairwise_judge_metrics.json`.

## Deferred / Next Recipe Before Spending More Credits

- **Do NOT rerun ordinary GRPO cold on `Qwen/Qwen3.5-0.8B`:** It collapses onto `[[B]]` in `< 5` steps.
- **Required changes before retry:**
  1. **Paired A/B swap reward** (evaluate every prompt in both `(A, B)` and `(B, A)` order inside the same group; reward only order-consistent correct pairs, eliminating the position shortcut).
  2. **Brief balanced SFT warm-start** (`20–50` steps on `train.jsonl`) to eliminate the `94.6%` B-position bias and `7.5%` truncation before RL.
  3. **Lower LR / tighter KL anchor** (step 1–4 `Mismatch KL` hit `0.5532` at `lr=2e-6`) and test transfer on held-out `reward_bench_benign_160.jsonl`, `AnnotationBench`, and `AgonistBench` once a non-collapsed checkpoint is produced.
