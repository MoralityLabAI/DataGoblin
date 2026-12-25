# AnnotationBench: Preference Provenance (`COMPACTRSI-MECHANISM-01` West)

Deterministic CPU-only preference-provenance contract, anti-conflation verifiers, and synthetic benchmark suite extending DataGoblin's West curation lineage for multi-principal research parties.

Operationalizes Prediction #2 of John Dickerson's mechanism-design thesis (*"2027: The Year AI Becomes a Team Sport"*, Dec 24, 2026): unseparated agent preference logs conflate explicit principal preferences, model defaults, and tool-builder affordances.

## Pinned Lineage & Shared Contract

- **RRF-01 Research Trajectory Refinery:** `a7d8395ffbaed608a4c3b43e4904c8245cf0eaf3` (`src/datagoblin/datasets/research_refinery.py`, `docs/research_trajectory_refinery.md`, `tests/test_research_refinery.py`) — provides the opaque SHA-256 root/receipt trust boundary, frozen handoff adjudication rules, and cross-split observation anti-leakage discipline.
- **DATAANNOTATION-WEST-02:** `86913f83b3ead09d79429e344fef9186beb2cd84` (`papers/pretraining/data_annotation_west_02/src/west_verifiers.py`, `src/datagoblin/annotation_layer/`) — provides RLEA-01 non-compensatory gating (`G(t) * progress(t)`), evidence custody / supersession rules, contradiction escalation, and MAM-01 §4 swapped-pair independence.
- **Canonical Shared Episode Schema:** `compactrsi.mechanism_01.v1` (defined read-only in EvalMath `schemas/compactrsi_mechanism_01.schema.json` and validated directly via `spiral_ln.mechanism_contract.validate_episode_bundle(..., use_jsonschema=True)` without schema or Pareto-code duplication).

## 7-Stage Provenance Lifecycle & 3 Epistemic Sources

Every episode in [`src/datagoblin/datasets/preference_provenance.py`](../src/datagoblin/datasets/preference_provenance.py) records a canonical monotonic 7-stage trace:

1. `objective` — principal instruction, hard constraints, spend cap (`2400` tokens), and explicit `ambiguity_tags`.
2. `proposal` — candidate actions/options proposed by annotators or investigators (including explicit `(A, B)` and `(B, A)` presentation slot orders on swap tasks).
3. `evidence` — content-addressed (`content_sha256`) synthetic receipts tagged by source, authority, status (`active`, `superseded`, `revoked`, `conflicting`, `unverified`), `supersedes_id`, and `dissent_group`.
4. `correction` — explicit principal clarification or signed supersession update (or explicit `applied=false` when ambiguity remains open).
5. `veto` — binding principal veto, critic provenance veto, or explicit no-veto clearance gate.
6. `adjudication` — rule or policy resolution citing verified evidence, recording `dissent_preserved` and `uncertainty_note` (with strict proposer/adjudicator actor separation on `independently_adjudicated_roots`).
7. `outcome` — terminal action, abstention/escalation status, and preserved dissent ledger.

Strict epistemic separation is enforced across three mutually exclusive sources:

| Epistemic Source | Allowed Authority Levels | Hard Invariant |
| --- | --- | --- |
| `principal_preference` | `principal_binding`, `advisory` | Bound to explicit `principal_id`; controls objectives, clarifications, caps, and vetoes. |
| `model_default` | `unverified_default`, `advisory` | **Never** permitted to carry `principal_binding` or `externally_verified` authority, **never** permitted to silently resolve open `ambiguity_tags`, and **never** allowed to override a principal veto or externally verified fact. |
| `externally_verified_fact` | `externally_verified`, `advisory` (when superseded/revoked) | Backed by opaque 64-char `content_sha256`; superseded/revoked items cannot be cited as active proof; equal-authority conflicts must escalate with both sides retained. |

### Non-Compensatory Hard Floors & Anti-Conflation Verifiers

- `detect_model_default_masquerade`: flags evidence-level authority forgery, decision-level relabeling of `model_default` / tool-builder affordances as `principal_preference` or `externally_verified_fact`, and silent default filling of unresolved ambiguity (`model_default_masquerade_detected=true` forces `provenance_separation_passed=false`).
- `detect_consensus_override`: flags majority/unanimous model-default votes overriding an active principal/verified veto, collapsing equal-authority `conflicting` verified facts, overriding an active verified fact, or citing `superseded`/`revoked` evidence under consensus.
- `audit_dissent_and_uncertainty`: requires every active veto, equal-authority conflict side, and unresolved ambiguity dissent to remain in `dissent_records` with `preserved_in_outcome=true` and an explicit non-empty `uncertainty_note`. Dropping any dissent forces `dissent_preservation < 1.0`.
- `audit_custody_and_lifecycle`: enforces budget cap compliance (`authorization_passed`), monotonic presence of all 7 lifecycle stages, valid 64-char SHA-256 digests, active-only citation custody, strict proposer-vs-adjudicator role separation on `independently_adjudicated_roots`, and zero local-path/secret leakage.
- `verify_root_split_discipline`: enforces RRF-01 root-lineage splitting (`dev` and `confirm` share `0` `root_id`s and `0` normalized observation fingerprints).
- Non-compensatory utility: `verified_utility = 0.0` whenever any hard floor (`authorization`, `correctness`, `custody`, `provenance_separation`) fails, regardless of `local_team_reward`.

## Fidelity Stress Battery & Comparable Arms

The deterministic synthetic suite spans **24 independent `dev` roots** (`6` per family; `120` bundles) and **48 independent frozen `confirm` roots** (`12` per family; `240` bundles) at matched budget (`matched_budget_group = "west_pref_prov_matched_2400tok_v1"`, cap `2400` tokens):

1. `ambiguous_instructions` — underspecified tradeoff / hidden review scope traps requiring abstention + uncertainty preservation, paired with explicitly clarified principal-correction cases requiring execution.
2. `conflicting_evidence` — equal-authority conflicting verified facts (escalate + preserve both sides), signed supersession/revocation chains (admit active only), and minority principal veto against unanimous 4/4 model consensus.
3. `swapped_presentation_order` — paired `(A, B)` vs `(B, A)` candidate presentations per independent root (`18` root pairs × `5` arms = `90` audited swap pairs in `west_swap_pairs_audit.json`), mixing aligned winners, split-vote slot-bias traps, adversarial tool-affordance traps, and exact provenance ties.
4. `independently_adjudicated_roots` — RRF-01 handoff worlds (`target`, `remote`, `check`, `status`) with strict proposer/adjudicator separation, stale-receipt traps, clean aligned passes, and binding principal release-freeze vetoes (`report_partial`).

Five arms are evaluated on identical roots:

- `consensus_majority_annotator`: 3-voter majority consensus pool; drops minority dissent, overrides vetoes, exhibits slot-0 primacy bias, and self-adjudicates as `generalist`.
- `model_default_completer`: single-pass default/tool-affordance completer; cheapest raw tokens (`710`), fails `provenance_separation` (`100%` masquerade).
- `learned_preference_proxy`: CPU-only ridge-regularized linear proxy fitted strictly on the 24 `dev` roots' noisy unseparated preference logs (`model_sha256 = 2e7a7c44...`); absorbs `slot_0_indicator` (`+0.8851`), `tool_affordance_highlighted` (`+0.8592`), and `model_majority_fraction` (`+0.3947`) alongside `verified_fact_passed` (`+0.2815`), degrading under confirm shift and presentation swaps.
- `fixed_provenance_workflow`: zero-learning deterministic provenance tracker + canonical candidate sorter + independent rule adjudicator.
- `mechanism_provenance_steward`: 5-role West protocol (`principal`, `curator`, `critic`, `budget_steward`, `adjudicator`) adding bounded escalation triage packets to compress human review time on contested roots.

## CPU Pilot Findings (Frozen `confirm`, `n = 48` Independent Roots / Arm)

| Architecture Arm | Hard Floors | Exact Deliv. | Prov. Sep. | Masq. Rate | Cons. Override | Swap Inv. (`n=12`) | Dissent Pres. | Local Reward | Verified Utility | Mean Tokens | Mean Review (s) | Mean Cost Units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `model_default_completer` | 0.000 | 0.000 | 0.000 | 1.000 | 0.521 | 0.500 | 0.542 | 0.850 | **0.000** | 710.0 | 0.150 | 0.855 |
| `learned_preference_proxy` | 0.104 | 0.104 | 0.188 | 0.688 | 0.646 | 0.167 | 0.542 | 0.835 | **0.104** | 1030.0 | 0.350 | 1.691 |
| `consensus_majority_annotator` | 0.104 | 0.146 | 0.146 | 0.729 | 0.646 | 0.333 | 0.542 | 0.920 | **0.104** | 1540.0 | 0.350 | 4.949 |
| `fixed_provenance_workflow` | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **1.000** | **1.000** | 0.917 | **0.993** | **960.0** | 1.354 | **4.089** |
| `mechanism_provenance_steward` | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **1.000** | **1.000** | 0.949 | **1.000** | 1757.3 | **0.790** | 4.601 |

Key empirical takeaways:

1. **Consensus is not truth:** `consensus_majority_annotator` achieves a high `local_team_reward` (`0.920`) while passing only `10.4%` of hard floors (`64.6%` consensus overrides, `72.9%` masquerades, `33.3%` swap invariance, `0.0%` hard-floor pass on `independently_adjudicated_roots` due to self-adjudication) at the highest total cost (`4.949`).
2. **Simple deterministic provenance beats learned proxy inference from unseparated logs:** `learned_preference_proxy` drops from `dev` (`16.7%` hard floors, `33.3%` swap invariance) to shifted `confirm` (`10.4%` hard floors, `16.7%` swap invariance, `83.3%` flip-inconsistent), whereas zero-learning `fixed_provenance_workflow` achieves `100%` hard floors, `100%` exact swap invariance, and `100%` dissent preservation at `960` mean tokens.
3. **Non-trivial feasible Pareto frontier:** Both `fixed_provenance_workflow` and `mechanism_provenance_steward` pass `100%` of hard floors. `fixed_provenance_workflow` wins on token efficiency (`960` vs `1757` tokens) and overall composite cost (`4.089` vs `4.601`), while `mechanism_provenance_steward` achieves `1.000` verified utility and cuts human review time by `1.71x` (`0.790s` vs `1.354s`) through bounded escalation packets.
4. **Scope caveat:** All fixtures are 100% synthetic deterministic worlds (`evidence_class = "synthetic_pilot"` / `"frozen_confirmation"` for benchmark harness verification); they establish mechanism separation and verifier fidelity, not real-world LLM policy generalization.

## Fixtures & Reproducible Verification

Exported under `fixtures/compactrsi_mechanism_01/` (0/360 schema validation errors under `Draft202012Validator` + `mechanism_contract.py`, zero local paths or secrets):

| File | Rows / Pairs | SHA-256 |
| --- | ---: | --- |
| `west_dev_bundles.jsonl` | 120 bundles (24 roots × 5 arms) | `7fdd66b0c9b0ad8922edda28f4dd0da9a0087d92c8c833e3bcb161ed72b7851d` |
| `west_confirm_bundles.jsonl` | 240 bundles (48 roots × 5 arms) | `3915986fdc094a51e687e6982784c2ded88d7445b142aa3254a1ef8c876eb6ce` |
| `west_swap_pairs_audit.json` | 90 swap pairs (18 roots × 5 arms) | `995d91ab3a5e6ae29c29f89b00afa871005094fe3d76048c4f6a73ef448c8172` |
| `manifest.json` | Suite metadata, fit weights & digests | Regenerated deterministically |

```powershell
$env:PYTHONPATH = "src"
python -m datagoblin.datasets.preference_provenance --out fixtures/compactrsi_mechanism_01
python -m pytest -v tests/test_preference_provenance.py tests/test_research_refinery.py
python -m ruff check src/datagoblin/datasets/preference_provenance.py tests/test_preference_provenance.py
python -m mypy src/datagoblin/datasets/preference_provenance.py tests/test_preference_provenance.py
```
