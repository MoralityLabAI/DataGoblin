# ProofCompactBench candidate intake

Canonical scored gym: [EvalMath PR #113](https://github.com/MoralityLabAI/EvalMath/pull/113), pinned at 94c0448b18bd71fdd548372aabda48a8c1ac1538. Execution research: [Compactification-Theory PR #324](https://github.com/MoralityLabAI/Compactification-Theory/pull/324).

The v1 exact development suite contains 576 tasks (384 train, 96 calibration, 96 dev test) covering helper factoring, live-dependency scheduling, retention, uniform witnesses, continuation equivalence and repair. It is separate from the 384-example arithmetic GRH-C curriculum.

From the pinned EvalMath checkout:

    cd gyms/ProofCompactBench
    node bench.mjs self-test
    node bench.mjs build-public /new/pcb-public
    node bench.mjs export-train /new/pcb-public/train.gold.jsonl /new/pcb-train-candidates.jsonl

The export is train-only, typed JSONL, with root/family/claim metadata and verified synthetic certificate labels. It is not an admitted Aleph corpus shard. Review root ancestry and overlap against all existing GRH-C data, freeze tokenizer, adapt to the active collator, measure unique loss-bearing tokens and debit the existing mixture. Keep private, calibration and development gold outside training. Do not label modeled costs as measured Lean costs.

For post-training, compare matched recurrent-cell budgets with exact solver and fixed-depth baselines. Log candidate actions, verifier feedback, accepted terminal certificates and recurrent visits; retain failed actions as proposals rather than proof labels. Native factoring choices use independently produced kernel replay and paired axiom receipts. Import only after the upstream native run is verified. No change to active training. training_ready=false, admitted_tokens=0.
