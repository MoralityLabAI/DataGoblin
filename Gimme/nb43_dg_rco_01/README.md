# NB43-DG-RCO-01 — Real-Data Research Curriculum Optimization (RCO) on Frozen Nanbeige4.3-3B

Isolated real-data RCO curriculum tournament on frozen unquantized BF16
`Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`2.51M` inter-pass
parameters, zero further architecture surgery, `$0.00` paid cloud compute).

Reuses the exact parallel inter-pass incumbents qualified in `BPD` PR #454 and
`DataGoblin` PR #383 ([`interpass_graft.py`](../nb43_dg_curation_01/interpass_graft.py))
and allocates an **exact `1,000,000` total SFT token budget** (`< 0.18%` deviation) across
three curriculum policies (`rco_primitive_only`, `rco_uniform`, `rco_weighted`) plus an
apples-to-apples MVP comparison (`rco_weighted` EBR vs `rco_weighted_mlp_mvp` MLP).

## Package Layout

- [`dg_rco_corpus.py`](dg_rco_corpus.py): 7-stratum executable-oracle corpus (`P1..P3`
  primitive + `C1..C4` deficit-targeted) and exact token-share stream allocator
  (`build_rco_token_stream`), with programmatic zero-overlap and zero-OOD-leak custody checks.
- [`train_eval_rco_5080.py`](train_eval_rco_5080.py): Local unquantized BF16 RTX 5080
  trainer and multi-token greedy `use_cache=True` evaluator (`arm0_frozen_base` + 4 exact
  `1.0M`-token RCO arms, closed-loop 6-turn curation rollouts, `RETENTION_CANARY_40`,
  `disable_gate` causal ablation).
- [`test_nb43_dg_rco.py`](test_nb43_dg_rco.py): Offline CPU unit tests verifying strict
  custody (`test_reserved_accessed == False`, `0` cross-split root overlap, `0` leak of the
  4 held-out OOD constitutional rules), executable oracle coverage, exact token-budget
  parity, and `SHA256SUMS.txt` integrity.
- [`receipts/receipt_dg_rco_tok1000000_seed42.json`](receipts/receipt_dg_rco_tok1000000_seed42.json):
  Complete verified RTX 5080 BF16 tournament receipt (`$0.00`, `0` host-RAM spill).
- [`REPORT.md`](REPORT.md): Full quantitative analysis, per-stratum diagnostics, negative
  findings on relational zero-shot rules and anchor starvation, and next-step RCO recipe.
- [`SHA256SUMS.txt`](SHA256SUMS.txt): LF-normalized SHA-256 manifest for all tracked files.

## Reproduction

```bash
# Offline CPU unit tests & lint
ruff check .
PYTHONPATH=.:src pytest -v Gimme/nb43_dg_rco_01/test_nb43_dg_rco.py

# Local RTX 5080 BF16 tournament via VRAMorama (~5.3h total for all 5 arms, $0.00)
vramorama run --vram 10240 --owner nb43-dg-rco-bf16 --max-commit 92 --guard-power 60 --restart 3 -- \
  python -u Gimme/nb43_dg_rco_01/train_eval_rco_5080.py \
    --model-dir <PATH_TO_NANBEIGE43_3B_1839E48B> \
    --out-dir <OUT_DIR> \
    --token-budget 1000000 \
    --grad-accum 4 \
    --seed 42
```
