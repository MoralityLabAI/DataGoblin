# ISP-10: conditional parameter certificates

Source: [MathCan ISP-09, pinned written proof](https://github.com/patrickdugan/MathCan/blob/23da77d66ad044f4321b5f70d9815cb163973d7f/research/isp09/README.md).

Two exact arithmetic tasks carry the structured Split construction into DataGoblin:
minimal positive m achieving a strict sufficient error bound, and symbolic dyadic
Reach exponents with witness-degree windows. The minimality check depends on the
strict monotonicity of the sufficient error formula. It does not establish an
optimal construction dimension.

The verifier independently checks integer comparisons and exact output fields.
The evidence scope is conditional arithmetic replay, with the analytic proof
explicitly unverified by this environment. The source is a written derivation;
the environment does not promote it to kernel-checked mathematics.

The deterministic suite contains 120 cases over 60 roots (20 roots and 40 cases
per split). Splits are public development fixtures, not evidence of prospective
model generalization. Train export checks the host-owned registry and rejects
duplicate, relabeled or non-train roots. Records remain training_ready=false.

Replay without checkpoints or model calls:

    python -m pytest tests/test_isp10.py
    python -m research.isp10.run --output /tmp/isp10

No generated runs are committed. No live rollout or GDK hill-climb is initiated.
