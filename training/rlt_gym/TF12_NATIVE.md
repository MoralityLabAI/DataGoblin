# TF-12: historical Aleph token and packing qualification

TF-11's compact indexed matrix passed the byte-fixture staging gate with 47/48 matched slots. Its dedicated hosted workflow passed 805 tests (41 skipped) and Ruff. TF-12 repeats the same exposed public synthetic development cohort using the historical production tokenizer. This is an engineering audit only; no fresh statistical evidence or current checkpoint identity is implied.

## Frozen source and tokenizer contract

Use the separate, clean, read-only DataGoblin historical checkout at commit 63e79f3b877ec9368db0b312f17ea38a92cfe34e. The implementation pins the historical tokenizer loader, packer, native eager trainer, model and restart source blobs. Packer SHA-256 6fae20996642ce1bf94a455ad366b7b1db3893761bdb803ed356d5d64795c465. No historical data suites are opened.

Public tokenizer only: HuggingFaceTB/SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2, file tokenizer.json, SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c; tokenizers==0.22.2. The historical loader checks vocabulary 49152, Unicode fixture, and literal control-token spellings. Use ID 0 as explicit EOS and padding, distinguished by segment and target masks. Never download or load pretrained weights. Hosted CI downloads only this public tokenizer file and checks the hash before use. Local GDK recipes consume existing operator files and never download.

## Three engineering checks

1. Recreate the 192 public TF-10 routing graphs with the same seed. Test graph and answer round trips, re-encode TF-11 and original formats with the historical tokenizer, decode the compact numerical fields and answers. Preserve every decode/context failure. Same root intersection, matched family/prompt/response token strata, common order and two epochs; inherited engineering gate retains at least 90% of the half-pool ceiling, more slots than original, eight different roots per arm, full calibration coverage and a lower full-pool nonpadding count. No selector tuning on exposed outcomes.
2. Convert both compact schedules into temporary native checked_response records and a synthetic SQLite custody index. Use the exact historical PackedStream twice: ordinary filling to 2048, and explicit stop positions at whole-record boundaries. Independently compute the expected input IDs, segment IDs, reset positions and labels-at-query for every whole-record pack. Verify requested versus actual labels and count record cuts and padding. Both alternative curricula must have identical shape, label masks and budget counters. A separate two-record, eight-position control forces one supervised target to be lost in ordinary packing and retained by whole-record stops. Its artificial IDs are only a boundary test.
3. In optional CPU eager mode use a fresh width-16 Aleph with the full 49152 vocabulary and the same 24 executed blocks as the historical direct schedule. Compare historical packed logits/loss_sum against native per-segment reference_logits/token_loss_sum on three selected training records, two packs, with the shared global label denominator. Require historical FP32 tolerances: supervised logit atol/rtol 2e-4, mean loss error <=2e-4, gradient relative L2 <=1e-4; independently check exact allowed attention pairs. No optimizer steps, checkpoint save/restore, BF16/GPU parity or real model weights. This is small-width math/adapter parity, not current 1B qualification.

The TF-12 temporary pack store is not an admitted release. Its per-arm schedules are alternatives and cannot be mixed with prior TF-08 through TF-11 views. All protected cohorts remain sealed. Actual trainer use requires a separate authorized measurement checkpoint, resource wrapper, current source/tokenizer attestation, fresh grouped development roots, custody/admission checks and a prospective paired training experiment. Preserve the active pretrain and absolute optimizer clock. EvalMath confirmation remains gated on real learning/sham outcomes.

## Execute

In GDK research_loop, tf12_native_tokens or tf12_native_eager (1 GiB/3 GiB declared RAM, 300 s). Install tokenizers==0.22.2 and, for eager mode, a CPU torch supporting RMSNorm (hosted pin torch==2.9.1). From the TF-12 checkout:

    python -m pytest -q tests/unit/test_tf12_native.py
    python -m datagoblin.training_gym.rlt_gym.tf12_native --tokenizer /path/to/tokenizer.json --historical /path/to/clean-historical-checkout --out runs/tf12/tokens
    python -m datagoblin.training_gym.rlt_gym.tf12_native --tokenizer /path/to/tokenizer.json --historical /path/to/clean-historical-checkout --out runs/tf12/eager --eager

The hosted token job compares two complete manifest replays and uploads the synthetic public summary. The eager job runs separately so a dependency or parity failure cannot erase a successful tokenizer/packer result. Full repository tests and lint are independent. Do not commit generated runs or custody inputs. No promotion is authorized, even if the historical staging and eager tests pass.
