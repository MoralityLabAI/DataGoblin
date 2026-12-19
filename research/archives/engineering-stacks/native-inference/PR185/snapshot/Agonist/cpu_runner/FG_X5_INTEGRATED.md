# FG-X5 integrated frontier host study

This branch ports the compact/projected/last/grouped APIs and Python
modules from #182 (7fa62f5fdc0695d50019474a33dde4f57288b47d) onto the
#159 host worker (8607ec8e3fe9b082cf35c5e91024279a538f4dd0).
It preserves the original branches, receipts and CI histories.
The existing fused Q4/P16 kernel and native compact transaction are
retained. Both native paths use one causal backbone helper. The
historical frontier context tournament is now fg_x5_frontier_context;
the existing context module remains unchanged. No historical workflow
duplication: one new integration workflow qualifies both inherited paths.

## Opt-in experiment

The FG-X5.10 operator accepts --frontier-study. The worker reuses its
ordinary teacher and tapped fit/cal traces, adds 13 matched frontier
arms, uses the same source-bound checkpoint, tokenizer, panel, ISA,
output budgets and supervisor. Cal roots alone determine thresholds
and verifier groups. The original fused greedy path remains the
primary baseline. Unsupported frontier fitting is recorded as blocked.
Request timing, parity, head/backbone accounting and group calibration
receipts are written beside existing host-study outputs. No new model
training, GPU requirement, service change or default routing change.

    python -m Agonist.cpu_runner.fg_x5_10 --fixture --frontier-study --preset smoke --threads 2 --min-free-mib 512 --out runs/fg-x5/integrated-fixture

For real checkpoints, add --frontier-study to the source-bound command
in FG_X5_10_OPERATOR.md. Start with smoke, verify the receipts, then
use standard/full if the local CPU and RAM budgets permit. The full
preset uses the shared 63-root panel. The parent supervises wall time,
RAM and child RSS. A real run needs locally available source or packed
weights and the pinned tokenizer. No such measurement is claimed here.

## Evidence boundary

#179: 11/11 CI green; grouped forced-rejection and carry parity.
#182: dedicated campaign passed, 8 tests, 265 paired cal measurements.
All 353 committed rows per group were accepted, so every routing cell
selected full-group verification. Both held-out routers preserved greedy
outputs, with 1.043x and 1.040x ordinary throughput on the carry fixture.
Receipt: https://github.com/MoralityLabAI/DataGoblin/actions/runs/46323574739/artifacts/15334763993

These synthetic results do not establish language-model acceleration.
The ported native integration and new operator arms require the new CI
qualification before use. Do not infer that old green CI transfers.
