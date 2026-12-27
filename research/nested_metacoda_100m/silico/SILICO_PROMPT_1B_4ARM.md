> **BANKED HOLD — DO NOT LAUNCH ON SILICO (`NMC-100M-HOLD-1B-20261227`)**
> Scaling the existing nested-meta-coda recipe (`lambda_aux=0.10` intermediate next-token CE + BPD meta-coda) to `1B` is **held / canceled** based on single-seed development evidence (`results_100m_param_60m_seed20261224/RESULTS_100M_SFT_V2_REPLAY.md`, `DECISION_HOLD_1B.json`). Replay cut forgetting `4.3x-11.3x`, but the auxiliary loss rewarded LM fit (`-50 mnats/B`) at the expense of non-saturated counterfactual reasoning (`a2 56.6%` vs `nested_bpd_metacoda 42.5%` FC; `a2` ordinary softmax `74.0% @50%` vs `M1` `57.3% @50%`; `0/17` EvalMath preflight). This does not establish that nesting itself is inferior, only that this recipe is not ready to scale. Next step: REI prototype training its guide on **independently verified trajectory improvement** (not intermediate next-token CE), using `sft_v2_replay` (`40%` replay, `lr=1e-4`, `600` steps) as the retention baseline.
>
> *(Retained below strictly as an archived 4-arm 1B launcher reference for future REI/post-redesign scaling.)*

Work directly on `MoralityLabAI/DataGoblin`, branch `research/nested-metacoda-100m-tournament`, inside `research/nested_metacoda_100m/`. Do NOT edit or rewrite any of the 10 frozen preregistered tournament files in `SHA256SUMS.json`, and do NOT run exploratory sweeps.

Goal: run the **4-arm 1B-parameter (`1b_aleph`, `N1B_D60M`) replication** of the Nested Meta-Coda tournament (`NMC-100M-PREREG-01`), explicitly including **`a2`** as the strong retention reference alongside the matched-ownership trio so the experiment tests whether extra nesting + BPD meta-coda earns its keep over `a2` (not only over `flat_matched`):
- `a2` (`P1 A5^2 B5^2 Y2 D1`, ordinary CE — strong language-retention reference)
- `flat_matched` (`P1 A2^4 B3^2 M1^2 C7`, ordinary CE — exact parameter-ownership and visit-count control)
- `nested_generic_aux` (`P1 ((A2)^2 B3 M1)^2 C7`, generic uniform stage LM CE, `lambda_aux=0.10`)
- `nested_bpd_metacoda` (`P1 ((A2)^2 B3 M1)^2 C7`, BPD visit credit + explicit observable `M1` meta-coda, `lambda_aux=0.10`)

Scale & exact parameter verification (FAIL-CLOSED):
- Preset MUST be `1b_aleph` (`d=2048, m=8960, 16h/4kv, head_dim=128, SmolLM2 vocab=49,152`, 14 unique physical blocks, 24 logical visits).
- Exact unique parameter count MUST equal **`1,018,226,688`** (`--expected-params 1018226688`). Do NOT substitute `100m_param` or `tiny_smoke`.
- Corpus: exact same unified 60M packed binary corpus (`AlephFunk/nmc-60m-silico-data-v1`, SHA-256 `4d77ae32b84f12be3c174bb801a27cffbbb1128600f55c360753d80b2f7c8896`, `29,296` packs = `60,000,000` tokens, `eff_batch = 32,768 tok/step`).
- Optimizer / LR: `lr_pretrain = 2.5e-4`, continuous 60M cosine horizon (`1,832` steps).
- Seeds: run **1 paired fresh seed (`20261224`) first** (`4` cells total = `2` balanced parallel waves of `2` workers on `1x H100 80GB`), preserving `pretrain_checkpoints/` so replay-anchored SFT v2 (`sft_v2_replay/run_sft_v2_replay.py`) and a second paired seed (`20261223`) can be run cleanly afterward without retraining.

Compute & RU cap:
- Allocate `1x H100 80GB`. `run_silico.sh --preset 1b_aleph` auto-tunes **`workers=2, batch_size=2, grad_accum=8`** (`eff_batch = 32,768 tok/step`, `~26 GiB/worker`, `~52 GiB / 80 GiB` peak VRAM — leaving ample headroom for evaluation with zero OOM).
- Hard wall-clock cap: `25200s` (`7.0` H100-hours; expected runtime for 4 arms x 1 seed at `2x` parallel: ~3.5-4.8 H100-hours total). Record exact uncontended per-arm pretrain/SFT/eval wall seconds, peak VRAM, and tokens/sec.

Straight-through launch (Step 1: 1B 60M pretraining + frozen baseline eval + saved `pretrain_checkpoints/`):
```bash
git clone --depth 1 --branch research/nested-metacoda-100m-tournament \
  https://github.com/MoralityLabAI/DataGoblin.git /work/DataGoblin
cd /work/DataGoblin
bash research/nested_metacoda_100m/silico/run_silico.sh \
  --mode gpu \
  --preset 1b_aleph \
  --expected-params 1018226688 \
  --stage full60m \
  --arms a2,flat_matched,nested_generic_aux,nested_bpd_metacoda \
  --seeds 20261224 \
  --lr-pretrain 2.5e-4 \
  --hard-limit-s 25200
```

Post-training evaluation (Step 2: Replay-Anchored SFT v2 + Non-Saturated Behavioral & M1 Eval on the saved 1B `pretrain_checkpoints/`):
- Do NOT rely on the frozen v1 0%-replay SFT alone for behavioral capability claims (proven at 100M to saturate `dev_gb` at 100%, leave `state_tracking` at ~18% floor, and cause `+0.24..+0.64 nats/B` forgetting).
- Immediately after Step 1 completes, run `research/nested_metacoda_100m/sft_v2_replay/run_sft_v2_replay.py` on `$SILICO_EXPERIMENT_ARTIFACTS_DIR/pretrain_checkpoints` (`--preset 1b_aleph --arms a2,flat_matched,nested_generic_aux,nested_bpd_metacoda --seed 20261224`) to measure replay-anchored retention, non-saturated `dev_decision_v2`, `state_tracking_v2` (in-horizon & beyond-horizon), behavioral depth-shift (`k_outer in {1..4}`), and pre-coda `M1` behavioral risk-coverage vs final-layer softmax confidence.

Scientific & platform guardrails (mandatory):
- Preserve `SHA256SUMS.json` (zero edits to the 10 preregistered tournament files).
- NEVER open, inspect, or evaluate `nmc_confirm_sealed` (`[64001..64128]`). Evaluate ONLY on `nmc_dev_pilot` (`[62001..62096]`).
- Confound discipline: do NOT attribute gains of `flat_matched`/`nested_*` over `a2` solely to `C7` (core block allocation also differs: `A5,B5,Y2,D1` vs `A2,B3,M1,C7`); separate `a2` (overall retention/efficiency reference) from `flat_matched` (exact ownership control) and `nested_generic_aux` vs `nested_bpd_metacoda` (supervision/M1 isolation).
- Do NOT perform unprompted external uploads inside the worker; print the complete `TOURNAMENT_REPORT.md` table, `silico_env_receipt.json`, `sft_v2_summary.json` compact 4-arm table, and EvalMath preflight verdicts directly in the thread.

Empirical gate status from the completed 7-arm `100m_param` Replay-Anchored SFT v2 audit (`results_100m_param_60m_seed20261224/RESULTS_100M_SFT_V2_REPLAY.md`):
- **HOLD / CONDITIONAL BEFORE LAUNCHING 1B SILICO HOURS:**
  - Replay-anchored SFT (`40%` pretrain replay, `lr=1e-4`, `600` steps) cut forgetting `4.3x-11.3x` (`dev_panel Δ = +0.056..+0.058` across all 7 arms), so `nested_bpd_metacoda` (`1.0173`) and `nested_generic_aux` (`1.0174`) kept their full `-50 mnats/B` LM lead over `a2` (`1.0673`) and `-23 mnats/B` over `flat_matched` (`1.0401`), and `nested_bpd_metacoda` preserved pre-`C7` `M1` calibration both on tokens (`AUROC 0.780`, `Brier 0.145`, `ECE 0.030`) and on `dev_decision_v2` (`AUROC 0.712`, `ECE 0.058`, matching its own final-layer softmax 7 blocks early).
  - HOWEVER, on non-saturated 4-choice counterfactual decision reasoning (`dev_decision_v2`), `a2` (`56.6%` FC / `27.1%` strict), `direct` (`50.2%` / `26.6%`), and `flat_matched` (`49.5%` / `26.0%`) beat `nested_ce` (`48.6%` / `21.9%`), `nested_bpd_metacoda` (`42.5%` / `18.2%`), `nested_shuffled_credit` (`42.0%` / `17.7%`), and `nested_generic_aux` (`40.5%` / `14.1%`); `M1 + softmax` gave zero AURC lift over softmax alone (`+0.0115`); depth-shift retention stability tied across nested arms (`+0.0165..+0.0207`); and `0/17` EvalMath preflight contrasts passed (`17/17` `REDESIGN_INTERVENTION`).
  - **Recommended prerequisite before running this 1B prompt:** first test `lambda_aux_sft=0` locally on the cached 100M `nested_bpd_metacoda` checkpoint to confirm whether disabling stage-readout LM CE during SFT closes the behavioral gap against `a2` and `flat_matched`. If you do proceed to 1B, always keep `a2` in `--arms` as the retention and behavioral reference.
