# Follow-up: ancestral denoising budget

The registered four-step screen finished before this plan. Native depth four
accepted 19/192 complete answers, including 5/48 development answers. It
supplied 14 training roots and 707 SmolLM2 positions. All five selectors chose
the entire available pool. Their student comparison therefore tests identical
corpora and cannot rank selection policies.

An inspection of the pinned upstream `src/basil_infer/cli.py` found an
ancestral default of 32 steps, thinking enabled and 1,024 output tokens.
Our screen used four steps, an empty think prefill and one 32-token block.
The next experiment changes denoising steps alone. It uses every one of the
48 already exposed development roots, all four core visits and the existing
model, prompt, fixed answer prefix, seed schedule and generation cap.

**Hypothesis:** 32 ancestral steps improve independently verified complete
answers over the saved four-step outputs. The endpoint is paired correct
answer count over these 48 roots. Format failure and missing termination
are secondary diagnostics. All family results and losses remain visible.

This is a follow-up chosen after observing a weak teacher yield. Its evidence
class is exposed development. It creates no additional independent roots,
contributes no training rows, and supplies no result about student uplift.
The full official reasoning configuration remains a separate experiment.

The runner retains its external 8-GiB address-space cap, 3,600 CPU-second cap,
1,200-second wall cap and four-thread limit. Run:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
timeout --kill-after=10s 1200s prlimit --as=8589934592 --cpu=3600 -- \
python -m datagoblin.training_gym.basil_dg01.teacher \
  --input "$BDG01_RUN/suite/teacher_requests.jsonl" \
  --out "$BDG01_RUN/calibration32" \
  --checkpoint "$DATAGOBLIN_BASIL_CHECKPOINT" \
  --upstream "$DATAGOBLIN_BASIL_UPSTREAM" \
  --bc01-dir "$DATAGOBLIN_BASIL_BC01_DIR" \
  --threads 4 --max-rows 48 --split dev --loops 4 --steps 32 --seed 20261210
```
