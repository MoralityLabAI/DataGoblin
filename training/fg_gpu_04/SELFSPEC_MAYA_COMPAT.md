# LT-SPEC-01 / FG-SELFSPEC-01: Inkling-style drafting on the Maya/Floodgates runtime

Date: 2026-12-07. Status: source/receipt audit and proposed native development protocol. No new checkpoint inference, model training, GPU allocation, or deployment. Existing runtime defaults and all archived rosters remain unchanged.

## Pinned evidence

- [Inkling-SelfSpec README](https://github.com/TarunTomar122/inkling-selfspec/blob/94de298ef4a5f95dd721378992b755ed0f296a0d/README.md): same-backbone one-loop autoregressive r64 adapter (30.9M parameters, 120 attention modules), copy fallback, unmodified three-loop greedy verifier. 75 reasoning questions: 126 to 65 seconds, 1.93x; 3.2 committed tokens per round; 27% copied, 42% accepted draft, 31% verifier selections. Only 17/75 exact sequences; the remaining first divergences classified as BF16 ties/near-ties by authors. 300-item sealed run pending at this revision. H200 eager batch-1; do not transfer ratios to Maya.
- [DataGoblin X5.10 real-checkpoint economics](https://github.com/MoralityLabAI/DataGoblin/blob/86d67f704b1e871211a82aa0e1a049063f89a08c/Agonist/cpu_runner/receipts/fg-x5-10-20261130/DECODE_ECONOMICS.md): 400M/64 Q4 adaptive 1.783x decode-only, 1.720x end-to-end reported in PR #159; 1,764 committed rows / 940 rounds / 2,532 verified rows. Fixed neural known-token 0.743x decode-only, 266/5,742 accepted, 5,476 rejected rows; adaptive measured draft fraction 0.108%. Native Q4 real receipts supersede fixture-only conclusions. X6 real confirmation is a distinct question; do not label X5.10 as X6.
- [FG-GPU-04 report](https://github.com/MoralityLabAI/DataGoblin/blob/f7baaeaad00140a46abf553314d10c8a35917a1e/training/fg_gpu_04/receipts/rtx5080_400m_20261201/REPORT.md): actual RTX 5080, 400M-token checkpoint label (999,352,320 parameters, 14 physical blocks, 24 visits), native BF16. 71.07 tok/s CUDA Graph AR, 97.19 X6, 100.54 LDT, 153.43 perfect-draft W16 diagnostic. One sealed root diverged; NO-GO. Read the report for exact roster and timing limitations. Existing rank-4 draft uses a shortened four-visit word, not a complete first core pass. Reported r64-256 ridge-probe predictability is observational, not a trained adapter throughput result.
- [LoopD LT06 native driver](https://github.com/MoralityLabAI/LoopedTransformers/tree/b8db30e5a3f724adfe9e29cd056996e57b506eb1/research/loopd/lt06): fixed-width five achieved 1.378x on a synthetic CPU target; constant adaptive gate 1.341x; 72/72 sequence parity. Native GPU driver only mock-qualified. Do not rerun the toy gym as evidence for production.

## Compatibility

Maya Direct-A schedule: embedding/prelude, core blocks 1..10 twice, answer blocks 11..13. The full target retains per-visit KV, unchanged causal mask/positions, native greedy tie rule, and compact grouped prefix acceptance. X6 already has causal literal/periodic context copying and fit-only context tables. Existing GPU engine uses static KV, O(1) truncate and CUDA Graph capture. SelfSpec changes the proposal policy; these optimizations remain useful. Existing copy/grouped-verifier gains overlap with SelfSpec, so multiplying reported speedups is invalid.

The released Inkling LoRA is checkpoint/architecture specific; never attach it to Aleph. For Aleph train a model-specific draft-only adapter with the full first core pass and ordinary answer tail as a candidate, alongside the existing 4-visit shallow word. Keep adapter weights and temporary draft KV separate from target weights and all 24 verifier KV visits. Verify all accepted positions with the same full-depth engine; discard draft state and rejected suffix at EOS/context/generation caps. Prompt/answer copying costs time even when it has no model forward pass. Compare sequential autoregressive proposals against existing parallel masked proposals; their costs and acceptance differ. Do not import upstream Halo code without checking its license.

## Economics: descriptive identity and design targets

Let C be committed rows, R rounds, T total charged decode time, and T0 matched ordinary decode time for the same committed rows. S = T0/T = (C/R) / ((T/R)/(T0/C)). In X5.10 receipts C counts fed rows (N-1), not all emitted tokens; use the original ledger semantics. At 400M/64, 1764/940 = 1.876596 rows per round. The adaptive policy cannot gain much by reducing its measured proposal time alone: even removal of all 0.108% yields only 1/(1-0.00108) = 1.001081x. A learned fallback needs incremental accepted-prefix progress on contexts where cheap proposals are weak. Charge all discarded proposals and rejected target rows.

For GPU planning, current reported LDT throughput is 100.54 tok/s and measured graph verify width 8 is 11.25 ms in a different phase. An illustrative 10% incremental target is 110.594 tok/s. If a candidate commits 3.2 tokens per round, total round allowance is 1000*3.2/110.594 = 28.9347 ms, leaving 17.6847 ms after this isolated verify measurement. At 2 committed tokens the allowance is 18.0842 ms, leaving 6.8342 ms. This is a sensitivity calculation using published aggregates, not a measured paired performance bound. Measure verify, draft, rollback, sync, routing, launch gaps on the same roots and widths; aggregate total committed tokens / total time, preserve per-root ratios. The 153.43 tok/s perfect-draft diagnostic is a measured ceiling for its particular arm, not a universal upper bound.

Recompute illustrative arithmetic offline (Python standard library, no weights):

```python
from fractions import Fraction as F
assert F(1764, 940) == F(441, 235)
assert F(266, 5742) < F(5, 100)
assert F(1, 1) / (1 - F(108, 100000)) < F(1002, 1000)
target = F("100.54") * F("1.10")
assert target == F("110.594")
for committed in (F("2"), F("3.2"), F("4")):
    total_ms = 1000 * committed / target
    print(float(committed), float(total_ms), float(total_ms - F("11.25")))
```

## Native development protocol (operator-run, not registered confirmation)

1. Fix the existing BF16 M=1 vs grouped accumulation discrepancy first. Test a common numerical kernel for sequential and grouped paths (e.g. controlled FP32 accumulation) against the optimized reference with unchanged precision/weights and exact first-argmax convention; a fallback heuristic based only on margin cannot prove general equivalence. Record any changed numerical target as its own baseline and throughput tariff. Reproduce historical failure for debugging only, then use fresh roots. Require full token parity, fresh per-depth KV/logit audits and rejection/EOS/boundary adversaries. Repeat separate same-ISA Q4 parity, never equate BF16 and Q4 outputs.
2. Use existing FG-GPU-04 engine, adapters, policies, runner and X6 CPU infrastructure. Keep qualified incumbent available. Compare on the same backend/precision: graph/optimized serial AR; incumbent copy/context-only X6 and LDT; existing rank-4 parallel drafter; locally trained first-pass autoregressive rank 4/16/64 and parallel alternatives with matched rank/budget; copy-first hybrid that invokes learned drafting only on calibrated weak-copy strata. Rank 64 is a hypothesis informed by source results. Test width grid 2/4/8/16 only on calibration; retain all outcomes. Do not inject Inkling weights into Aleph, disable causal mask, or mutate target. No new toy-model campaign.
3. Operator supplies authorized checkpoint/tokenizer and hashes; cap GPU at existing 10 GiB, 256 updates per arm, 45 min session wall; stop on cap. Include model and kernel revision, GPU free memory, batch/context/output sizes, synchronized warm timing, target/draft/rollback/routing time, train cost, committed/proposed/rejected rows and prefix survival S(j)=P(A>=j); use root-disjoint fit/calibration/dev/confirmation. Separate copy hit/miss strata by an incumbent-only frozen predicate. Freeze fallback criteria using calibration estimated committed tokens / charged ms, compare end-to-end matched arms. Never use future verifier tokens as a deployable proposal. Oracle diagnostic separate.
4. Pilot at least 24 new independent dev roots over the existing domains with multiple rotated repeats, not as independent replicates. A 10% incremental speedup over optimized LDT/X6 (choose incumbent on calibration before dev) is the provisional minimum practical effect; exact parity is mandatory; no regression in VRAM cap. Measure root-level paired uncertainty; set confirmation root count from dev effect and variability via EvalMath; frozen disjoint readout, register one primary contrast, retain all considered variants. If claiming mechanistic advantage of BPD guidance, add ordinary/matched-shuffled/random equal-rank/updates arms, define physical dose and matched sham floor using independent dev worlds, preregister causal contrast, follow EvalMath preflight; acceptance correlation alone has no causal interpretation.

Evidence class: descriptive audit of archived measurements and exact arithmetic over stated numbers. New units=0, new cases=0; no live candidate/causal comparisons, no physical intervention, no estimated confirmation power or matched-sham floor. Proposed engineering threshold 10%; not a registered causal minimum. No fresh sealed readout opened; previous sealed summaries were read for parity debugging rationale. Verdict: REDESIGN_OR_PILOT_ONLY; real native confirmation and parity repair pending. No changes to existing model or runtime.


## Implementation and operator handoff (development branch)

The row-statistics repair adds an opt-in per-position CUDA Graph margin/entropy result. A positive ambiguity threshold automatically activates it. The previous graph output was one margin per lane; the guard required a two-dimensional row tensor and consequently did not activate on captured grouped verification. The old last-row statistic could refer to padding or rejected tokens. The new path slices padding, reports the last committed prediction's statistics and updates them after the empirical single-row fallback. This repair enables the intended guard but does not bound BF16 error or certify numerical equivalence. Default zero-threshold graph calls retain their legacy output shape. The all-row entropy computation has a real cost, charged to both speculative arms.

`selfspec.py` adds a model-specific rank 4/16/64 first-pass draft-only Q/V/O adapter over all ten core blocks and the unchanged answer tail. Parallel learned mask slots and serial causal recomputation are separate arms; serial recomputes the suffix and is not yet a captured or persistent draft cache. Both read only earlier mature target KV. X6 proposals remain unchanged; the candidate invokes the adapter only on X6 abstention. The pilot deliberately tests unthresholded learned proposals with one rank/architecture declared before the run. Further confidence gating and graph capture of the draft are follow-up experiments. The parallel arm has extra learned mask parameters, so equal rank/updates is not equal parameter count.

`selfspec_pilot.py` is an operator-only, X6-first screen. It verifies the explicitly supplied checkpoint SHA-256 and frozen tokenizer SHA-256. It requires an operator-created, local JSON panel:

    {"tokenizer_sha256":"<actual verified frozen tokenizer digest>","rows":[
      {"root":"<unique independent family ID>","domain":"procedural_math","split":"fit","ids":[1,2,3]}
    ]}

This is a schema example, not an experimental roster. Supply 16+ fit, 16+ calibration and 24+ fresh development roots (56..96 total), 1..256 prompt tokens each, and all five existing domains in dev. Do not reuse the old sealed panel; no sealed split is accepted. Unique IDs and exact token arrays are checked; the operator must independently enforce family/source disjointness and remove near duplicates. Do not commit prompts, panel seeds, generated runs or weights. Preserve the private input and raw output separately from Git. Choose one candidate per invocation; rerunning architecture selection on the same dev set invalidates an independent confirmation.

From a clean checkout on this branch, on the existing 5080 WSL environment with the previously authorized checkpoint and actual tokenizer:

```bash
python -m pytest -q tests/test_fg_gpu_04.py
ruff check training/fg_gpu_04 tests/test_fg_gpu_04.py
timeout --signal=TERM --kill-after=10s 2690s \
  python -m training.fg_gpu_04.selfspec_pilot \
  --checkpoint "$CHECKPOINT" --tokenizer "$TOKENIZER" \
  --panel "$PRIVATE_PANEL" --out "$PRIVATE_RESULTS/selfspec-r64-parallel.json" \
  --rank 64 --mode parallel --updates 160 --repeats 3 \
  --max-cuda-gib 10 --wall-seconds 2700
```

Use a new receipt path outside the repository. The existing checkpoint loader enforces geometry, digest, BF16 storage and a CUDA allocator fraction; the external timeout is mandatory. Check free GPU memory before launch, leave pretraining uninterrupted and avoid running if the device is busy. The runner first audits forced input blocks at 0/2/4/8/16/31 guesses against sequential CUDA Graph predictions, including a deliberately wrong suffix and rollback. It records per-row stats shape, finite values and KV max absolute differences; stops on an observed ID mismatch. It then measures calibration-only verification tariffs, trains on fit, and picks width 2/4/8/16 solely from paired warmed calibration. If no width beats X6 with parity, stop and keep the negative result. On dev, measure stock graph AR, rowwise-stat X6 and the selected hybrid, rotating order across repeats. All warmup mismatches count. The gate to further LDT comparison is zero dev mismatch, immutable model digest, <=10 GiB peak allocated and a descriptive paired root-bootstrap lower 95% speedup bound >=1.10 over X6. This is a pilot filter, not promotion or causal/mechanistic evidence. The historical LDT controller remains a necessary matched comparator before any advancement beyond the pilot. A stronger parity qualification (EOS and longer-context edge cases, full prefix rollback matrix, separate Q4 study and numerical bound or a common deterministic kernel) remains outstanding. The harness uses a fixed 64-token generation budget, not EOS stopping. A per-request capture pool can reach the allocator cap; preserve partial receipts rather than relaxing it.

Test status at authoring: new CPU fixture and optional CUDA regression tests have been added to the existing FG-GPU-04 test module, including adapter fitting, target/KV immutability, future-cache isolation, fallback routing, exact fixture output and panel validation. CUDA capture and the native checkpoint campaign require the local operator; do not infer GPU throughput or exact BF16 parity from tests of a mini model. No fresh private data has been accessed or generated here.
