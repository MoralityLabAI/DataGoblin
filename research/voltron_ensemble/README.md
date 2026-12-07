# GOBLIN-ENSEMBLE-01 / ENGRAM-01 / Thermo adapter

Experimental standalone research path. No modification to the production training loop, tokenizer, corpus, or checkpoint. No actual DataGoblin or Voltron weights were accessible to this CPU session.

## Offline replay
```sh
python ensemble01.py --out ensemble-replay.json
python memory.py
```
The 96-root ensemble test intentionally uses simulated correctness and token counts. Fixture verified solves: Goblin 64, Voltron 71, both/selective 90, extra Goblin 82. Selective policy 128 simulated calls vs 192 both; error phi -0.117485. These are routing smoke results only. The runner actually collects all three candidate responses per root and then computes counterfactual costs for each policy. Selection uses generated exact-answer verifiers; this is an oracle-assisted procedural benchmark, not a general open-ended routing claim.

## Live checkpoint handoff
Start separate compatible inference servers, then set GOBLIN_URL and VOLTRON_URL to their full /v1/chat/completions URLs, GOBLIN_MODEL and VOLTRON_MODEL to loaded model identifiers. Optional GOBLIN_API_KEY and VOLTRON_API_KEY via environment only. Keep checkpoints read-only. Test 3 roots first:
```sh
python ensemble01.py --live --n 3 --out live-smoke.json
python ensemble01.py --live --n 96 --out live-roster.json
```
No live invocation was made here. Validate model versions, errors, actual prompt and completion usage, residency, server latency and peak memory. Endpoint adapter uses completion token usage if provided; it cannot infer missing counts. The second Goblin sample is call-matched, not token- or FLOP-matched. Need cost-matched extra recurrences, independently held-out Lean/code/math and procedural rosters, learned uncertainty routing, critique and latent translator arms before ensemble advancement. Never publish API secrets or private prompt outputs.

## Opt-in module
`memory.py` exposes CausalMemory and ThermoRouter. Run smoke for causal prefix invariance, future mutation, padding, segment isolation, exact disabled bypass, gradient flow and unit initial temperature. All passed locally. The memory is a separate learnable table, does not implicitly port Voltron weights. Example (inside an experimental fork of the model):
```python
memory = CausalMemory(width=hidden_size, rows=1024, dim=32, loops=3)
# construct and register once in model __init__; move to the backbone device
readout = memory.read(input_ids, attention_mask, segment_ids)
# within existing recurrent block, with matching shape:
h = memory(h, readout, loop_index, enabled=enable_engram)
# ThermoRouter receives state and candidate policy logits at the selected loop.
```
Register the adapters as children of the model; freeze backbone initially, train only adapter parameters in a new experimental checkpoint. Segment IDs must identify contiguous packed segments; incremental decoding requires a history/KV-aware adapter before use. No production model wiring, GPU offload benchmark, trained memory checkpoint, or Thermo-RL reproduction yet. Projection research and live trace entry point are in BPD.

Exact source/receipts: https://github.com/MoralityLabAI/BPD/tree/774715b0bedbaa87b7730655eef5149e064458ff/mechinterp/bpd/experiments/voltron_pto. LT follow-up: https://github.com/MoralityLabAI/LoopedTransformers/tree/research/voltron-engram-20261207/experiments/voltron_engram.

Advancement requires genuine model complementarity under matched costs and verified tasks, followed by independent EvalMath confirmation. DataGoblin's active training stays unchanged.
