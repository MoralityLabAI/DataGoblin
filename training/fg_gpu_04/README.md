# FG-GPU-04: Native BF16 CUDA Floodgates (Aleph 400M / RTX 5080)

End-to-end GPU qualification, profiling, CUDA-Graph optimization, rank-4 shallow-loop adapter training, LDT policy distillation, predictive subspace analysis, and sealed 5-domain confirmation for Aleph Direct-A Floodgates (`14` physical blocks, `24` visits).

## Modules
- `engine.py` -- Native `AlephDirectA` BF16 CUDA engine with `C0` (eager dynamic KV) -> `C1` (static KV + O(1) rollback) -> `C2` (compact argmax return) -> `C3` (GPU-resident suffix/periodic proposer + fused block scoring) -> `C4` (CUDA-Graph captured `verify_step` with zero-fallback width padding `1..33` + graphed GPU suffix proposer).
- `adapters.py` -- Phase D causal-aligned rank-4 shallow-loop adapters reading mature pass-2 KV (`ordinary`, parameter-matched `learned_transport`, `bpd_causal`, `gradient_selection`, `random_norm_matched`) across horizons `2/4/8/16/32`.
- `policies.py` -- Phase E FG-X6 GPU controller (`SuffixIndex`, modal `context_table`, `OnlineLongPolicy`) and GPU-timing-distilled LDT policy.
- `subspaces.py` -- Phase F spectral rank probes (`r=16/64/256`), loop residuals, pass-indexed BPD ablations, matched donor swaps, and delayed-observability (`ker(readout)`) probes.
- `panels.py` -- Strictly disjoint 5-domain open (`fit`/`cal`/`dev`) and hash-committed sealed confirmation panels (`procedural_math`, `lean_fragments`, `code`, `research_prose`, `storyworld_trajectories`).
- `telemetry.py` -- Wall-clock session budget guard, NVML power/energy tracker (`mJ/tok`), paired-root bootstrap CIs, atomic JSON IO.
- `runner.py` -- Phases A-G orchestrator (`--fixture`, `--execute`, `--audit`).

## Quick Commands
```bash
# Deterministic CPU CI fixture (Phases A-G) + receipt audit
PYTHONPATH=src:. python -m training.fg_gpu_04.runner --fixture --out /tmp/fg_gpu_04_fixture
PYTHONPATH=src:. python -m training.fg_gpu_04.runner --audit /tmp/fg_gpu_04_fixture

# Audit committed RTX 5080 400M receipts (weight-free)
PYTHONPATH=src:. python -m training.fg_gpu_04.runner --audit training/fg_gpu_04/receipts/rtx5080_400m_20261201
```

## Results
See [receipts/rtx5080_400m_20261201/REPORT.md](receipts/rtx5080_400m_20261201/REPORT.md).
