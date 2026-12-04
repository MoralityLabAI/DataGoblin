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

## Fable decision-trace lane v2

[EvalMath PR #113](https://github.com/MoralityLabAI/EvalMath/pull/113) now contains the explanation-required API path in gyms/ProofCompactBench. Use trace.mjs packets to produce explanation-required prompts, fable.mjs preview/plan/run to collect final visible research explanations, trace.mjs grade for independently checked certificates/evidence/alternatives, and trace.mjs export-fable to export optimal train-only records with model/response/usage/ledger provenance. Six sections explain the decision, derivation, alternative, verification, limits, and next falsifiable experiment. Prose stays attributed and unreviewed even after certificate/evidence acceptance. Provider terms/permission, independent prose review and the standard collator/tokenizer/mixture gate are mandatory. No teacher outputs, native claims or tokens have been admitted.

Pilot intake tooling & non-sensitive receipt (2026-11-29): `prepare_pcb_fable_intake.py` verifies pinned SmolLM2 tokenization (`9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`, `context=2048`), zero holdout overlap, and verified-vs-speculative separation; see `pcb_fable_pilot_intake_receipt.json` (22 unique optimal accepted train candidates staged locally, 35,505 unique SmolLM2 tokens in separated full-trace view / 12,487 verified-facts-only, `provider_rights_status=BLOCKED_PENDING_EXPLICIT_ANTHROPIC_WRITTEN_AUTHORIZATION`, `training_ready=false`, `admitted_tokens=0`).
