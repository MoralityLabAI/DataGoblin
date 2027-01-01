# NANCLOUD-02 Reproducible Handoff (`DataGoblin` / `research/nancloud-02-pass-conditioned-3cycle`)

- **Registry Manifest SHA-256:** `6d50b42c970759d193e31fcd18e6d5b24d8ab08ca81df9bd32b5fd88ca326b0f` (`2300` roots, `0` overlaps, `0` sealed reads)
- **Wall Time:** `21047.93 s` | **Cloud Spend:** `$0.00` | **Published Adapters:** `https://huggingface.co/AlephFunk/nancloud-02-nb43-adapters/tree/cec94a67d5cab8c3df6dd584126577c3cf0b6866`
- **Exact Rollback:** `c3->c2=0.0`, `c3->c1=0.0`, `c3->base=0.0`
- **Promotion Gate:** `QUALIFIED_AWAITING_HUMAN_PROMOTION` (`human_approved=False`)

## Reproduction
```bash
PYTHONPATH=src:. pytest tests/test_nancloud_02.py -v
ruff check research/nancloud_02 tests/test_nancloud_02.py
```
