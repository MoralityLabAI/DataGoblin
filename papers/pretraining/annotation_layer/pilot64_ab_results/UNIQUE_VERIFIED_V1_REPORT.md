# Unique Verified v1 Dataset Pool (`6,217` Rows, Zero Eval Overlap)

Built directly in response to the Pilot-64 2×2 factorial finding: capping `DB` at `max_reuse=2` without backfilling distinct verified examples cut `DB` supervision `86,077 → 9,234` tokens (`-89.3%`) and raised padding `2.59% → 10.38%`. This pool replaces extreme repetition of tiny subsets with **unique, independently verified, zero-leakage, rights-cleared rows** across all four missing-skill bottlenecks (`$0.00` API, `0 MiB` GPU VRAM).

- **Private HF archive:** `https://huggingface.co/datasets/AlephFunk/aleph-ab-25m-8k-private/tree/8c5404bbefc22ad79da347d27089720090a82984/datasets/unique_verified_v1` (pinned commit `8c5404bbefc22ad79da347d27089720090a82984`)
- **Total:** **`6,217` unique verified rows** | **`5,615,964` total tokens** | **`219,014` unique supervised tokens** | **`100%` `<= 8K`**
- **Leakage & rights:** Official `dev` / `confirm` / `superseded_scope_eval` / `confirmation` splits opened **only** for exact overlap assertions (`0` hits). Every row passed unchanged `datagoblin.annotation_layer.gates.check_rights_and_privacy` (a synthetic `stale_v=1120` false-positive against the tax-form regex was caught and eliminated in generation without weakening the gate).

## Pool Breakdown vs. Previous Tiny Corpus

| Skill Pool | Previous Unique Rows | `unique_verified_v1` Rows | Unique Sup Tok | Max Len | Overlap w/ Eval | Provenance / Verifier |
|---|---:|---:|---:|---:|---:|---|
| **DistillBench** (4 families) | 128 *(w/ dummy-`60` bug)* | **2,048** (`512`/fam, 50/50 pos/stop) | **75,469** | 807 | 0 domains / 0 roots | 24 new disjoint domains, paraphrased templates, unique `sha16` digests, **exact `expected_value`**; `distill_bench.py` all 7 checks `= 1.0` |
| **LMCB** (4 families) | sparse + over-abstain | **2,400** (`600`/fam, `~75%` solvable) | **72,376** | 1,047 | 0 digests / 0 roots | Disjoint `procedural` + `train` worlds; `verify_answer` + `verify_answer_public_feedback` exact |
| **MRMB `superseded_scope`** | 64 | **1,024** (`512` flip pairs) | **31,200** | 742 | 0 scopes / 0 roots | Disjoint scope pairs/keys, `334` indirect + `690` direct; `mcp_retrieval_mesh_bench.py` all 6 checks `= 1.0` |
| **Agonist** (4 families) | 5 clean rows | **94 episodes / 745 turns** | **39,969** | `<= 8K` | 0 catalysts / 0 cases | Official `train` catalysts, `run_strong_reference_policy` (deterministic verified policy, **not LLM-generated**); `integrity_pass=True`, `success=True` (`0.9237–1.0000`) |

### Bug Found & Fixed During Construction
- `build_b_rebalanced_pilot64.py` read `r.get("sections")` instead of `r.get("harness_items")` / `r.get("expected_value")` when synthesizing DistillBench `recovery_schema_validity` repair targets, silently emitting hardcoded dummy argument `60` on every positive recovery row in `M1–M4`. Fixed in `distill_bench_unique_v1.jsonl` (every row emits its exact observable `expected_value` and passes all 7 rubric checks `= 1.0`).

### Honest Caveat Before Training
- All four pools in `unique_verified_v1` are **programmatic / deterministic-policy verified examples** (`0` API cost). They solve the extreme-duplication, schema-coverage, and dummy-`60` bottlenecks cleanly, and should be evaluated in **one matched `1,264 × 8K` (`4,184,554` sup tok, `20.501%` anchor) comparison arm (`arm_u_unique_v1`)** against `arm_a` and `M1/M2` — ideally followed by teacher/model-native paraphrases if transfer on natural-language held-out phrasing needs additional diversity.
