# Data Curation Audit Schema & Offline CLI

The offline auditor `datagoblin.hillclimb.curation_audit` complements `datagoblin.hillclimb.curate`.
`curate` enforces mechanical split custody (`train`-only, cross-split root leakage guard, exact
deduplication, `max_per_root` cap). `curation_audit` enforces CompactRSI periodic-learning gates
and Cleanroom Lean formal-proof custody gates on structured JSONL metadata, plus integrity checks
on the Goose GDK skill tree itself.

## 1. CLI commands

```bash
# Audit one or more candidate JSONL files (writes report.json, admitted.jsonl, quarantined.jsonl, rejected.jsonl)
python -m datagoblin.hillclimb.curation_audit \
  --inputs path/to/candidates.jsonl \
  --out runs/curation_audit \
  --max-random-legal-rate 0.50

# Strictly fail (nonzero exit) if any row is rejected or quarantined
python -m datagoblin.hillclimb.curation_audit \
  --inputs path/to/candidates.jsonl \
  --out runs/curation_audit \
  --strict

# Verify CompactRSI periodic atlas snapshots satisfy monotone expansion (Z_{k+1} >= Z_k, B_{k+1} >= B_k)
python -m datagoblin.hillclimb.curation_audit \
  --atlas-history path/to/atlas_history.jsonl \
  --out runs/atlas_audit

# Validate Goose GDK skills (frontmatter, <96 KiB cap, LF line endings, load_skill links, secret/path scrub)
python -m datagoblin.hillclimb.curation_audit --check-skills gdk/skills
```

## 2. Optional structured metadata fields on candidate JSONL rows

Rows without `compact_rsi` or `lean_audit` blocks pass through `curation_audit` as ordinary
non-formal candidates (subject to basic root/split presence checks). When either block is present,
every applicable gate is evaluated deterministically:

### `compact_rsi` block (optional object)

```json
{
  "root": "r_001",
  "split": "train",
  "compact_rsi": {
    "budget_k": 8,
    "random_legal_rate": 0.132,
    "has_relational_features": true,
    "info_bits_delta": 12.0,
    "cond_tax_bits_delta": 0.0,
    "wq50_delta": 0.0,
    "det_negative": false,
    "jet_order": 2,
    "norm_y": 1.4,
    "r_curv": 3.01,
    "saddle_node_ghost": false,
    "consortium_loci": {
      "z_spec": false,
      "z_readout": false,
      "z_bethe": false,
      "certification": "cavity_box_saw"
    },
    "sleep_mining": {
      "regime": "regime3_hybrid_svd_exact",
      "exact_post_cert": true,
      "false_positives": 0
    }
  }
}
```

### `lean_audit` block (optional object)

```json
{
  "root": "thm_001",
  "split": "train",
  "lean_audit": {
    "toolchain": "leanprover/lean4:v4.34.1",
    "auto_implicit": false,
    "provenance": "fresh_kernel",
    "source_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "axioms": ["propext", "Classical.choice", "Quot.sound"],
    "vacuity_conflict_detected": false,
    "conditional": true,
    "external_obligations": ["cited_height_lemma"],
    "nonvacuity_witness_checked": true,
    "unconditional_prose_claim": false,
    "lean_proves_weaker_bound": false,
    "mutation_controls_passed": 10,
    "mutation_controls_total": 10,
    "joint_import_ok": true,
    "rosetta_declaration_links": ["FormalCore.main_theorem"]
  }
}
```

## 3. Deterministic verdicts & reason codes

Every audited row receives one disposition (`admitted`, `quarantined`, or `rejected`) and an exact
sorted list of machine-readable reason codes:

| Disposition | Reason codes | Meaning |
|---|---|---|
| `rejected` | `missing_custody_fields`, `non_train_split` | Missing root/split or non-train split |
| `rejected` | `sorry_or_unregistered_axiom` | `sorryAx`, `admit`, or non-standard axiom detected |
| `rejected` | `vacuity_conflict` | Isolated Lean proof detected contradictory hypotheses |
| `rejected` | `missing_nonvacuity_witness` | Conditional theorem lacks a checked concrete witness |
| `rejected` | `conditional_claimed_unconditional` | Prose claims unconditional proof for a conditional theorem |
| `rejected` | `weaker_bound_mismatch` | Formal Lean bound/exponent is strictly weaker than claimed |
| `rejected` | `mutation_controls_failed` | Statement/metadata mutation controls missing or `< 100%` rejected |
| `rejected` | `invalid_source_sha256` | Missing or malformed 64-hex SHA-256 source pin |
| `rejected` | `auto_implicit_enabled` | Cleanroom build allowed `autoImplicit := true` |
| `rejected` | `joint_import_failed` | Audited modules failed cleanroom joint-import collision check |
| `rejected` | `missing_rosetta_links` | Formal row lacks declaration-level Proof Rosetta links |
| `rejected` | `separatrix_foldback_risk` | `jet_order >= 2` applied outside curvature radius (`norm_y >= r_curv`) |
| `rejected` | `unverified_sleep_mining` | Sleep-phase locus mined without Regime-3 exact post-certification |
| `rejected` | `local_contraction_unproven_global` | Consortium consensus claimed on local contraction alone without cavity/exact check |
| `quarantined` | `historical_receipt_only` | Formal evidence not replayed in a fresh stock kernel run |
| `quarantined` | `compiler_trust_required` | Proof relies on `Lean.ofReduceBool` / `Lean.trustCompiler` / `native_decide` |
| `quarantined` | `saturated_curriculum` | `random_legal_rate` exceeds configured saturation ceiling |
| `quarantined` | `conditioning_tax_without_info_gain` | Conditioning tax or `wq50` rose without net `info_bits` gain |
| `quarantined` | `det_negative_quantization_cliff` | Block lies in $\operatorname{Det} < 0$ real-rank-3 quantization cliff regime |
| `quarantined` | `saddle_node_ghost_escalation` | Trajectory near slow-channel ghost ($\lambda_{\max} \approx 1$) needs budget/escalation |
| `quarantined` | `consortium_exceptional_locus` | Instance lies in $Z_{\text{spec}}$, $Z_{\text{readout}}$, or $Z_{\text{bethe}}$; route to exact solver/abstention |
| `quarantined` | `missing_relational_features` | Structured refutation/decision batch stripped relational deficit features |

## 4. Pairing with DataGoblin's `curate` recipe

1. Run `curation_audit` on raw candidate streams (offline operator/CI gate) to partition rows into
   `admitted.jsonl`, `quarantined.jsonl`, and `rejected.jsonl`.
2. Pass `admitted.jsonl` into the hill-climb `curate` recipe (`lane: "curation"`) to apply
   cross-split root leakage checks, exact deduplication, and `max_per_root` presentation caps under
   the hash-chained ledger.
3. Keep `quarantined.jsonl`, `rejected.jsonl`, and `report.json` alongside the ledger so negative
   findings, compiler-trust records, and counterexamples remain auditable.
