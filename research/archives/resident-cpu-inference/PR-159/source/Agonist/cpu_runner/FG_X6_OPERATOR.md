# FG-X6 operator

All engineering is in PR #159. The X5.10 real-checkpoint receipts at
535dae9 establish 1.472x and 1.720x fused adaptive end-to-end gains on the
400M checkpoint (32/64 tokens); the MLP projections consume 75.69% of
serial decode. The oracle is not deployable.

FG-X6.1: opt-in VNNI split integer accumulation for gate/up and down.
Hosted Rust test: 36/36 bitwise cells plus native session parity.
The down 2048x8960 kernel reaches 1.145x at batch 3; gate/up batch 1
regresses to .952x. No general dispatch change.

FG-X6.2: incremental causal suffix index, literal and overlapping periodic
copy candidates, fit-only variable-length context table; 31 guesses max.
The calibrated policy uses prefix acceptance, separate fit and calibration
roots, measured verification cost and per-source/quality backoff with at
least two cal roots. A conservative margin allows zero proposals.
The adapter is a real 80/160/240-update AdamW cross-entropy fit with eight
parallel continuation offsets, train-only shortlist and abstention on
unknown predictions. The context-only and low-rank frontier-conditioned
variants are fitted separately. Frozen target weights are never updated.
Frontier parity failure blocks only the frontier adapter. No test labels
enter training or routing. This is an engineering confirmation panel,
not evidence of absence from pretraining or a reasoning capability test.

FG-X6.3: X5.10 launcher with explicit --experiment x6. Held confirmation
roots are newly authored; old fit/cal roots are reused. Smoke/standard/full
evaluate 7/14/21 new real held roots, 32/64/128 emitted tokens, 1/2/3 repeats,
with 64/96/128 teacher tokens. Per-pool tariffs and routing are recalibrated
against the fused ordinary path. Primary pool runs all causal and oracle
arms; extra thread counts run the reduced causal panel. Every result is
checked against same-ISA ordinary greedy. Real target full-size native
checkpoint and tokenizer are pinned by hashes. No GPU, paid APIs or server
changes. Unavailable VNNI blocks MLP arms. Thread sweep is sequential and
explicit; use additional threads only when the host is idle.

    python -m Agonist.cpu_runner.fg_x5_10 --experiment x6 --preset smoke --threads 2 --skip-kernels --tokenizer TOKENIZER --out runs/fg-x6-smoke --model latest SHA SOURCE PACKED

For a separate idle-host standard confirmation with scaling, use
--preset standard --threads 2 --thread-sweep 2 4 6 10, a fresh output path,
and the same source/cache. The launcher retains its RAM/RSS/wall guards.
Return FG_X6_RESULTS.md, operation.json and x6-*.json/jsonl receipts.
Never commit model weights, packed caches or private host paths.

The primary panel also includes ungated token and four-guess frontier adapters, plus the original ridge known-token head on the same fit trajectories. This measures draft quality independently of the calibrated abstention policy. Learned adapter parameters are saved locally in x6-adapter-*.safetensors with mapping and source/fit custody JSON. Return only JSON and timing receipts, never these weight files. No promotion or server change follows automatically.

## FG-X6.4: exact serial bursts and online survival
The experimental long-burst arm advances four ordinary greedy steps in a
single native call after the drafter abstains. It retains the last successor
as the next known token and checks all logits for finiteness, rolling back
the entire burst on error. Default speculative execution is unchanged.
The long-online arm adjusts calibration-only expected prefix progress with
verified within-request feedback (prior weight eight), reset on every
request. Long-online-burst combines both; the primary panel contains both
matched controls. Every thread count now compares against one frozen
primary-pool held reference. Its hash ledger is in x6-frozen-reference.json.
The selected prior, four-step burst and fixed margins are provisional.
The operation command is unchanged.


## FG-X6.5: optional timing sensitivity audit

Add --timing-audit to an X6 operation in a fresh output directory.
Each repeat randomizes root order. Within each root/repeat, the original
randomized ordinary baseline and all trial arms are retained. An extra
same-root ordinary request precedes and follows every four measured
arms. Adjacent blocks share an anchor. These anchors are never draft
teachers or model inputs. They must match the frozen output reference.

The local estimate is geometric interpolation of the two anchor request
durations at the trial's wall-clock midpoint. It assumes smoothly varying
multiplicative timing conditions and is not a measured counterfactual.
A ratio of 1.25 or more between bracketing durations flags variation;
no trial is removed. The calibration-only router uses the smaller of
the raw and bracket-based paired-root lower 95% speedup bounds.
The held host-gate panel criterion requires both bounds to reach 1.03x
and complete parity. No general deployment decision is automatic.

Record per-trial host busy percentage, worker CPU time, and available
memory before/after. Return x6-timing-anchors.jsonl and
x6-timing-brackets.jsonl with the other receipts. The original raw
timings remain in x6-calibration.jsonl and x6-held.jsonl. Partial trials
remain visible even if an anchor cannot be completed. The 4-arm stride
and 25% warning threshold are provisional; extra anchors add wall time
and can trigger the existing resource limit. The flag is optional and
existing X6 commands still work.
