# `NB43-DG-CURATION-01` — Parallel Inter-Pass Incumbents on Real DataGoblin Curation & Annotation

Direct head-to-head evaluation of the two CE-only `2.51M`-parameter inter-pass incumbents qualified in [`MoralityLabAI/BPD` PR #454](https://github.com/MoralityLabAI/BPD/pull/454) — **ordinary residual MLP (`arm1_ordinary_interpass_mlp`)** and **Riemannian `K=3` spherical EBR (`arm2b_ebr_lm_only`)** — on frozen unquantized BF16 [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) across real executable DataGoblin curation and annotation workloads (`\$0.00` paid cloud compute, local RTX 5080 via `vramorama`).

## Deliverables

- **Report & Verdict:** [`REPORT.md`](REPORT.md)
- **Parallel Incumbent Inter-Pass Architecture:** [`interpass_graft.py`](interpass_graft.py)
- **Real Executable DataGoblin Workloads & Oracle Graders:** [`dg_benchmark.py`](dg_benchmark.py)
- **Local RTX 5080 Unquantized BF16 Trainer & Closed-Loop Evaluator:** [`train_eval_dg_5080.py`](train_eval_dg_5080.py)
- **Offline CPU Unit & Custody Tests:** [`test_nb43_dg_curation.py`](test_nb43_dg_curation.py)
- **Verified Receipt & SHA-256 Manifest:** [`receipts/receipt_dg_curation_seed42.json`](receipts/receipt_dg_curation_seed42.json) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)

## Quick Replay

```bash
# Offline CPU unit, parity, oracle, and custody verification
pytest -v Gimme/nb43_dg_curation_01/test_nb43_dg_curation.py
ruff check Gimme/nb43_dg_curation_01

# Full local RTX 5080 unquantized BF16 run (~9.1 GiB peak reserved VRAM, $0.00)
python Gimme/nb43_dg_curation_01/train_eval_dg_5080.py \
  --model-dir /path/to/Nanbeige4.3-3B \
  --out-dir /tmp/nb43_dg_curation_seed42 \
  --epochs 3 --grad-accum 8 --seed 42
```
