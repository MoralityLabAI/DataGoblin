# D-ADAPTER-01 Reproducible Handoff (`DataGoblin` / `research/d-adapter-01-intertwiner-arena`)

- **Promotion Gate:** `PROMOTION_DENIED_BELOW_BASELINE` (`promoted=False`, `human_approved=False`)
- **Registry Manifest SHA-256:** `e9c972f06268dfd892f8004bbdfdcba1496b7d45c9f8cefcbdec52367560ede2` (`78` roots, `0` overlaps, `0` sealed reads)
- **Pre-Arena Prediction Commitment SHA-256:** `fa47d9badcda2d49ef5f9492dca2436d74f77ad6bd1232849f25acb3208ed509` (frozen `2027-01-01T17:46:52.536648+00:00`)
- **Base Model:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (SHA-256 `a2dda88f3c2ad0dea2b24e9480e109166bd1668ca87a8f9444c1710a8eed78c2`)
- **Frozen Adapters:** `AlephFunk/nancloud-02-nb43-adapters@cec94a67d5cab8c3df6dd584126577c3cf0b6866` (9 specialists from PR #392 @ `ba6e15e0d1ad9224838c7a299e66a9aae93f859e`)
- **Pinned KdV Motivation Bundle:** `MoralityLabAI/RSITopology@b2bc6bfff489c2cb32d8029b6f3cef705a17e407`
- **Total Wall Time:** `9162.34 s` | **Peak VRAM:** `9795.0 MiB` | **Cloud Spend:** `$0.00`

## Reproduction
```bash
PYTHONPATH=src:. pytest tests/test_d_adapter_01.py -v
ruff check research/d_adapter_01 tests/test_d_adapter_01.py
```
