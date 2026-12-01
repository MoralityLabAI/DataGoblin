# DG-RSI-03: Real-Weight Recursive Self-Distillation on Aleph 1B

Follow-up to DG-RSI-01 ([PR #186](https://github.com/MoralityLabAI/DataGoblin/pull/186)), DG-RSI-02 ([PR #189](https://github.com/MoralityLabAI/DataGoblin/pull/189)), and [TT-RSI](https://arxiv.org/abs/2611.30965).

## Protocol

- **Checkpoint custody:** `config.verify_and_stage_checkpoint` verifies SHA-256 digests of the weights, tokenizer, and config and copies them to an isolated post-training directory, leaving the original checkpoint and pretraining optimizer untouched.
- **Lineage-separated bank (`bank.py`):** Uses `datagoblin.training_gym.rlt_gym.tasks`, `corpus.build`, and `training/rlt_gym/rsi02/prepare_requests.py` (`select_requests`). Holds out `table_transform` and `experiment_plan` for `family_heldout` evaluation.
- **Teacher headroom gate (`extensions.py`):** Evaluates frozen checkpoint at 1, 2, 4, and 8 refinement attempts on `calibration`, requiring `>= 5 pp` improvement by attempt 4 before promoting unguided recursive distillation.
- **Matched 9-arm LoRA tournament (`runner.py`, `aleph_model.py`):** All arms `A..I` start from identical BF16 base weights + zero-B LoRA adapters (`rank=4`, `alpha=8.0` on core blocks `1..10`). KL arms align identical sampled completion tokens across plain student context and reference-enriched teacher context via `training/rlt_gym/rsi02/response_kl.py`.
- **Extensions (`extensions.py`):** Compactification ($K_S \approx K_T^m$ for $m \in \{2,4,8\}$) and BPD adaptive-depth continuation predictor.

## Reproduce

Unit and integration tests (offline, tiny Aleph fixture + real RLT verifier):

```sh
PYTHONPATH="src:training/rlt_gym/rsi02:training/rlt_gym/rsi03" python -m pytest training/rlt_gym/rsi03/test_rsi03.py -v
```

Real-weight Aleph 1B smoke campaign (requires local `native/model.safetensors`, `llama24/tokenizer.json`, `llama24/config.json`):

```sh
PYTHONPATH="src:training/rlt_gym/rsi02:training/rlt_gym/rsi03" python training/rlt_gym/rsi03/runner.py \
  --source /path/to/aleph_checkpoint --work /tmp/rsi03_work --out /tmp/rsi03_report.json \
  --train-roots 32 --cal-roots 32 --eval-roots 32 --updates 16
```

See [REPORT.md](REPORT.md) for the empirical results on **Aleph 400M-Gold (step 1528)** and **Inkling 2 Mini**.
