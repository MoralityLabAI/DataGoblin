# D-ADAPTER-02 Reproducible Handoff (`DataGoblin` / `research/d-adapter-02-locality-and-anti-interference`)

- **Screening Policy:** `global_intertwiner = RETIRED`, `cheap_screen = ['ordinary_adapter_sim', 'equal_rank_pca']`
- **Part A Locality Gate:** `PASSING_SITES_FOUND` (`24/24` sites passed)
- **Part B Combined Fresh `F1..F4` Pass Rate:** Base `19.4%` -> Naive `17.1%` -> Anti-Interference `16.8%`
- **Exact Rollback:** `rollback_max_logit_diff = 0.0`, `base_weights_bit_identical = True`
- **Published Anti-Interference Adapters:** `https://huggingface.co/AlephFunk/d-adapter-02-nb43-anti-interference-adapters/tree/2c3aaacfdee4bda4f7c8b701e19d819bbe8f9236`
- **Total Wall Time:** `12332.63 s` | **Peak VRAM:** `8333.9 MiB` | **Cloud Spend:** `$0.00`

## Reproduction
```bash
PYTHONPATH=src:. pytest tests/test_d_adapter_02.py -v
ruff check research/d_adapter_02 tests/test_d_adapter_02.py
```
