# CLV-01 research-taste intake

Companion to [EvalMath CLV-01 draft PR #132](https://github.com/MoralityLabAI/EvalMath/pull/132), initial source commit e989f06c4a46741d3649bdffbc86b02562c73fb9. This is an offline intake adapter for post-evidence claim review, separate from existing RTA-03 ex-ante decision policies.

The candidate adapter binds a source-hashed receipt to a separately curated train registration, checks schema, claim-local lane/action consistency, and preserves the empirical preflight. It emits one grouped candidate with an assistant target listing local verdicts and research actions. It cannot promote a candidate or assign a reward. A trusted host must supply the registration, verify source provenance and independently replay the artifact, check lineage and rights, and perform the existing corpus admission process. The registration is not proof of authority if it comes from a proposer. Do not generate a registration from an untrusted receipt or read one from user/model output.

The old RTA-03 exporters and lifecycle gates remain unchanged. There is no modification to the active pretraining mix. No train or evaluation data are imported by this patch. Original WB-RLT checkpoints are not available here. The test records are synthetic and are not a claim about actual models. Do not put after-evidence judgments into earlier decision-time examples; split by source lineage and retain all claims in one episode.

Research direction: reward reusable verified mathematical constructions and economically sensible research decisions through task-specific verified targets. Keep utility/novelty judgment separate from correctness and scope; do not reward verdict count. An underpowered empirical contrast can coexist with a finite constructive witness. A zero mean in development does not prove equivalence or population refutation. Preserve the option to stop an unproductive contrast without closing unrelated research.

Run `python -m pytest tests/unit/test_claim_taste.py` and `ruff check src/datagoblin/training_gym/rlt_gym/claim_taste.py tests/unit/test_claim_taste.py`.
