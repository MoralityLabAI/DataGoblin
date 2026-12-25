# AGONIST-08 Report — Inky Agonist v3 Post-Training & 100s VRAMorama Stream

**Branch:** `feat/agonist-08-inky-sft-stream` (merges `feat/agonist-07 @ a0509867` + `feat/agonist-06b-class-validation @ ed5c8ab4`)  
**Receipt:** [agonist_08_inky_sft_receipt.json](./agonist_08_inky_sft_receipt.json) (`sha256`: `65d472759afa69dc3a1d4dc474f7816f760b83b6ef8744a90fa4a5398349fb87`)  
**Adapter URI:** `tinker://01a22109-555e-539e-a7ec-ed08408cb396:train:0/sampler_weights/agonist-v3-expdesign-raw-inky-r16-s20261225`  
**Cost & Hardware:** **`$0.00` incremental USD** (`events: 179 → 179`), **`0 MiB` local GPU VRAM**, **`502.72 s` wall time**, zero writes to low-space `C:` (all logs/state/dataset in `D:\tmp\agonist_stream`).

---

## Scope & Scientific Safety

- **SFT only — NOT RL:** `AGONIST-06b`'s `HOLD_PENDING_ADJUDICATION` remains respected; no RL training was launched on un-adjudicated `v_j` rewards.
- **Train-only, rights-cleared dataset** (`sha256: 1ebb172bb85badf9434e487ddfcd6dc97badf9d78d26d843c957e81460b1b2c0`, `81/81` encoded, `0` skipped `> 4,096`, `154,127` tokens; `INTELLECT-4` excluded; `eval`/`confirm`/`sealed` excluded):
  - `verified_inky_vehicle`: `30`
  - `verified_inky_repair`: `5`
  - `ag05_probe_designer`: `15` (`greedy_eig` + `ABSTAIN` on unidentifiable)
  - `ag05_evidence_editor`: `10` (SHA-256 re-sliced typed edits + abstentions)
  - `ag05_research_curator`: `5` (canonical dedup, eval-collision block, `UNKNOWN` abstention)
  - `ag06_marginal_credit`: `8` (quotient-class Shapley, sybil defense, negative preservation, hindsight rejection, `06b` `HOLD_PENDING_ADJUDICATION`)
  - `ag07_vramorama_scheduler`: `8` (separate `cpu`/`gpu`/`npu` pools, NPU exclusive lock, low-`C:` routing to `D:`, timeout→`UNKNOWN`→`IDLE`)
- **Held-out validation note:** Adapter has **not** yet been evaluated on fresh unseen project-disjoint roots (do not claim generalization uplift before held-out confirmation!).

---

## Training Summary (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, Rank-16 LoRA)

- Hyperparameters: `lora_rank = 16`, `epochs = 2`, `batch_size = 8`, `lr = 1.5e-4` (cosine decay, 2-step warmup), `seed = 20261225`, `max_seq_len = 4096`.
- Loss metric note: Tinker's `fb_res.metrics["loss:sum"]` was recorded (batch token-sum cross-entropy, **not** token-mean `loss:mean`).
  - **Epoch 1** (`steps 1..10`, full `n=8` batches): `942.99 → 1415.61 → 450.13`; tail `step 11` (`n=1`): **`234.32`**.
  - **Epoch 2** (`steps 12..21`, full `n=8` batches): `690.59 → 936.91 → 438.97`; tail `step 22` (`n=1`): **`122.86`** (`-47.6%` vs matched ep1 tail).

---

## Live 100-Second VRAMorama Streaming & Instruction Loop ([ag_stream_supervisor.py](../scripts/ag_stream_supervisor.py))

Runs continuously at `--interval 100 --serve-port 7799` on loopback `127.0.0.1` only:
- `GET http://127.0.0.1:7799/status` → live VRAMorama `leases --json` + `power --json` + `nvidia-smi` + host RAM/commit/disk (`C:` vs `D:`) + sanitized GPU lease holders + NPU `52625` listener + `inky_tinker_sft` step/loss + `AGONIST-07` routing instructions.
- `POST http://127.0.0.1:7799/instruct` (or append to `D:\tmp\agonist_stream\instructions_inbox.jsonl`) → queues routing/prompt/stop instructions, acknowledged into `instructions_ack.jsonl`.
- Live run caught **`commit_pct = 96.0% → 96.7% → 93.9% → 92.6%`** (`> 92%` cap!), **`C:` free `9.34–10.39 GB` (`< 20 GB` floor)**, transient `vramorama` timeouts safely marked **`UNKNOWN`** (zero crashes), and kept GPU held while Inky SFT finished remotely at `0 MiB` VRAM.
- Verified live endpoints after SFT completion: `GET /status` returned `tick=5, sft_state=completed`; `POST /instruct` returned `{"queued":true}`.
