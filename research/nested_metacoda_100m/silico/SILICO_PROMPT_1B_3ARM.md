> **BANKED HOLD / SUPERSEDED (`NMC-100M-HOLD-1B-20261227`) — DO NOT LAUNCH ON SILICO**: Both the 3-arm and 4-arm 1B Silico launches for the existing intermediate-CE nested-meta-coda recipe are **held** (see `results_100m_param_60m_seed20261224/DECISION_HOLD_1B.json` and archived [`SILICO_PROMPT_1B_4ARM.md`](SILICO_PROMPT_1B_4ARM.md)). Next work moves to the REI prototype trained on independently verified trajectory improvement using `sft_v2_replay` as the retention baseline.

Work directly on `MoralityLabAI/DataGoblin`, branch `research/nested-metacoda-100m-tournament`, inside `research/nested_metacoda_100m/`. Do NOT edit or rewrite any of the 10 frozen preregistered tournament files in `SHA256SUMS.json`, and do NOT run exploratory sweeps.

Goal: run the **3-arm 1B-parameter (`1b_aleph`, `N1B_D60M`) replication** of the Nested Meta-Coda tournament (`NMC-100M-PREREG-01`) across the three leading arms identified in the `100m_param` (`100,288,640`) screening run:
- `flat_matched` (`P1 A2^4 B3^2 M1^2 C7`, ordinary CE, exact parameter-ownership and visit-count control)
- `nested_generic_aux` (`P1 ((A2)^2 B3 M1)^2 C7`, generic uniform stage LM CE, `lambda_aux=0.10`)
- `nested_bpd_metacoda` (`P1 ((A2)^2 B3 M1)^2 C7`, BPD visit credit + explicit observable `M1` meta-coda, `lambda_aux=0.10`)

Scale & exact parameter verification (FAIL-CLOSED):
- Preset MUST be `1b_aleph` (`d=2048, m=8960, 16h/4kv, head_dim=128, SmolLM2 vocab=49,152`, 14 unique physical blocks, 24 logical visits).
- Exact unique parameter count MUST equal **`1,018,226,688`** (`--expected-params 1018226688`). Do NOT substitute `100m_param` or `tiny_smoke`.
- Corpus: exact same unified 60M packed binary corpus (`AlephFunk/nmc-60m-silico-data-v1`, SHA-256 `4d77ae32b84f12be3c174bb801a27cffbbb1128600f55c360753d80b2f7c8896`, `29,296` packs = `60,000,000` tokens, `eff_batch = 32,768 tok/step`).
- Optimizer / LR: `lr_pretrain = 2.5e-4`, `lr_sft = 1.5e-4`, continuous 60M cosine horizon (`1,832` steps).
- Seeds: run **1 paired fresh seed (`20261224`) first** (`3` cells total) within a bounded measured compute budget, saving `pretrain_checkpoints/` so a second paired seed (`20261223`) can be added cleanly if the 1B contrast holds.

Compute & RU cap:
- Allocate `1x H100 80GB`. `run_silico.sh --preset 1b_aleph` auto-tunes **`workers=2, batch_size=2, grad_accum=8`** (`eff_batch = 32,768 tok/step`, `~26 GiB/worker`, `~52 GiB / 80 GiB` peak VRAM — leaving ample headroom for Pre/Post-SFT evaluation with zero OOM).
- Hard wall-clock cap: `21600s` (`6.0` H100-hours; expected runtime for 3 arms x 1 seed at `2x` parallel: ~2.5-3.5 H100-hours total). Record exact uncontended per-arm pretrain/SFT/eval wall seconds, peak VRAM, and tokens/sec.

Straight-through launch:
```bash
git clone --depth 1 --branch research/nested-metacoda-100m-tournament \
  https://github.com/MoralityLabAI/DataGoblin.git /work/DataGoblin
cd /work/DataGoblin
bash research/nested_metacoda_100m/silico/run_silico.sh \
  --mode gpu \
  --preset 1b_aleph \
  --expected-params 1018226688 \
  --stage full60m \
  --arms flat_matched,nested_generic_aux,nested_bpd_metacoda \
  --seeds 20261224 \
  --lr-pretrain 2.5e-4 \
  --hard-limit-s 21600
```

Scientific & platform guardrails (mandatory):
- Preserve `SHA256SUMS.json` (zero edits to the 10 preregistered tournament files).
- NEVER open, inspect, or evaluate `nmc_confirm_sealed` (`[64001..64128]`). Evaluate ONLY on `nmc_dev_pilot` (`[62001..62096]`).
- Do NOT claim `C7` alone explains gains over `direct`/`a2` (core allocation is changed jointly); compare strictly across the 3 matched-ownership arms (`flat_matched` vs `nested_generic_aux` vs `nested_bpd_metacoda`).
- Do NOT perform unprompted external uploads inside the worker; first output the complete `TOURNAMENT_REPORT.md` table, `silico_env_receipt.json`, per-arm 6-axis metrics (`dev_panel` 4-lane `nats/B`, `retention_cooldown` `nats/B`, `BLiMP`, `EWoK`, `dev_gb`, `state_tracking` in/beyond horizon, `depth_shift`, `M1` AUROC/Brier/ECE/progress r, `Floodgates`), and EvalMath preflight verdicts directly in the thread.

Empirical note from the completed 7-arm `100m_param` (`100,288,640`) Pre-SFT + Matched-SFT audit (`results_100m_param_60m_seed20261224/RESULTS_100M_PARAM_60M_SEED20261224.md`):
- Pre-SFT (`60M` tok): `nested_generic_aux` and `nested_bpd_metacoda` tied on LM loss (`0.9603` vs `0.9603 nats/B`, beating `flat_matched` `0.9820` by `−21.7 mnats/B` and `nested_ce` `0.9931` by `−32.8 mnats/B`); `nested_bpd_metacoda` separated via `+16.7 pp` `BLiMP` (`68.8%` vs `52.1%`), `M1` calibration (`Brier 0.148` vs `0.424`, `AUROC 0.778` vs `0.477`), and Post-SFT `k_out=2->4` depth-shift stability (`+0.064` vs `+0.111` / `+0.157 nats/B`).
- Matched SFT caveat: All 8 EvalMath contrasts on the frozen 2-epoch 0%-replay SFT stage were `BLOCKED` (`dev_gb` ceiling `1.000`, `state_tracking` floor `~18%` chance, `+0.42..0.64 nats/B` forgetting). Therefore ALWAYS preserve `pretrain_checkpoints/` from the 1B 60M run so replay-anchored / stronger behavioral post-training can be run cleanly on the exact same 1B bases afterward.
