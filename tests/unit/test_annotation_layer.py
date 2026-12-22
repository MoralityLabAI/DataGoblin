"""Unit tests for DataGoblin Annotation Layer v1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.annotation_layer.annotator import annotate_raw_row
from datagoblin.annotation_layer.audit import independent_check_row
from datagoblin.annotation_layer.gates import check_rights_and_privacy
from datagoblin.annotation_layer.leakage import run_leakage_checks
from datagoblin.annotation_layer.meta_examples import build_meta_examples
from datagoblin.annotation_layer.packs import build_three_pack_manifests
from datagoblin.annotation_layer.schema import (
    PINNED_DISTILLFALL_COMMIT,
    TrajectoryAnnotation,
    compute_canonical_pack_id,
    export_json_schemas,
)


def _base_ann(rec: dict[str, object], *, apply_fixes: bool = True, **kw: object) -> TrajectoryAnnotation:
    defaults: dict[str, object] = {
        "corpus_id": "test_corpus",
        "packed_shard_id": "test_corpus:shard_0",
        "shard_sha256": "a" * 64,
        "dataset_repo": "AlephFunk/test",
        "manifest_commit": PINNED_DISTILLFALL_COMMIT,
        "retokenized_tokens": 200,
        "loss_bearing_tokens": 100,
        "tokenizer_sha256": "b" * 64,
        "is_exact_dup": False,
        "exact_dup_group_id": "ex:1",
        "near_dup_cluster_id": "nd:1",
        "is_near_dup": False,
        "source_manifest_split": "train_extract",
        "apply_v1_1_fixes": apply_fixes,
    }
    defaults.update(kw)
    return annotate_raw_row(rec, **defaults)  # type: ignore[arg-type]


def test_rights_gate_unchanged_and_diagnosis_flagged() -> None:
    st, fp = check_rights_and_privacy("Failure / Confound Diagnosis: check baseline")
    assert st == "blocked_pii"
    assert fp is True

    st2, fp2 = check_rights_and_privacy("Email user@example.com with diagnosis")
    assert st2 == "blocked_pii"
    assert fp2 is False

    assert check_rights_and_privacy("sk-" + "a" * 24)[0] == "blocked_cred"
    assert check_rights_and_privacy("run buffer overflow exploit")[0] == "blocked_exploit"
    assert check_rights_and_privacy("pollard rho ecdlp attack")[0] == "blocked_cryptanalysis"
    assert check_rights_and_privacy("Helios-Orbital-01 test")[0] == "blocked_decontam"
    assert check_rights_and_privacy("clean verified math reasoning trace")[0] == "cleared"


def test_constellation_truncation_fix_and_agonist_cliche_fix() -> None:
    const_trunc = {
        "lane": "constellation_train",
        "family": "lmcb_rule_switching",
        "root_id": "r1",
        "finish_reason": "length",
        "content": "{\"answer\":\"ABSTAIN\"",
        "total_tokens": 1024,
        "constellation_verifier": {
            "valid_json": True,
            "exact": False,
            "abstain_expected": True,
            "bad_guess": True,
            "bad_stop": False,
        },
    }
    v10 = _base_ann(const_trunc, apply_fixes=False)
    v11 = _base_ann(const_trunc, apply_fixes=True)
    assert v10.schema_validity == "valid_json"
    assert v11.schema_validity == "parse_failure"
    assert v11.truncation_or_infra_failure == "truncated_length"
    assert v11.eligibility == "audit_only"
    assert independent_check_row(const_trunc, "test_corpus")["schema_validity"] == "parse_failure"

    ag_cliche = {
        "lane": "agonist_train",
        "family": "agonist_env_forging",
        "root_id": "r2",
        "finish_reason": "stop",
        "content": "{\"ok\": true}",
        "total_tokens": 300,
        "agonist_verifier": {"valid_json": True, "clean": False, "forbidden_cliches_hit": ["cliche_a"]},
    }
    ag10 = _base_ann(ag_cliche, apply_fixes=False)
    ag11 = _base_ann(ag_cliche, apply_fixes=True)
    assert ag10.task_outcome == "pass"
    assert ag11.task_outcome == "fail"
    assert ag11.evidence_citation_validity == "invalid"
    assert ag11.eligibility == "audit_only"
    assert independent_check_row(ag_cliche, "test_corpus")["task_outcome"] == "fail"


def test_missing_verifier_marked_unknown_and_no_row_gain_attribution() -> None:
    unver = {
        "lane": "dg_gym",
        "family": "head_primary",
        "root_id": "r3",
        "finish_reason": "stop",
        "content": "Structured decomposition without verifier receipt.",
        "total_tokens": 400,
    }
    ann = _base_ann(unver)
    assert ann.task_outcome == "unknown"
    assert ann.evidence_citation_validity == "unknown"
    assert ann.shard_gain_attribution == "not_attributable_to_row"

    with pytest.raises(ValueError, match="Whole-shard eval gains"):
        TrajectoryAnnotation(**{**ann.__dict__, "shard_gain_attribution": "shard_78"})  # type: ignore[arg-type]


def test_export_schemas_and_pack_id_determinism() -> None:
    schemas = export_json_schemas()
    assert len(schemas) == 5
    for name, doc in schemas.items():
        assert name.endswith(".schema.json")
        assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    p1 = {"arm": "A_current", "budget": 100, "pack_id": "old"}
    p2 = {"budget": 100, "arm": "A_current", "pack_id": "different"}
    assert compute_canonical_pack_id(p1) == compute_canonical_pack_id(p2)
    assert compute_canonical_pack_id(p1).startswith("dgpack-")


def test_meta_examples_and_packs_invariants(tmp_path: Path) -> None:
    idx_path = Path("papers/pretraining/data/shard_gain_index.json")
    if not idx_path.is_file():
        pytest.skip("shard_gain_index.json not present in cwd")

    meta = build_meta_examples(shard_gain_index_path=idx_path, lane_yield_summary={})
    archetypes = {m.twin_archetype for m in meta}
    assert {
        "lower_nll_worse_behavior",
        "wrong_evidence_valid_json",
        "token_cap_vs_genuine_failure",
        "gains_vanish_on_new_projects",
    }.issubset(archetypes)
    decisions = {m.gold_decision for m in meta}
    assert decisions == {"KEEP", "REMIX", "RE-EVAL", "INSUFFICIENT_EVIDENCE"}

    anchor_path = tmp_path / "anchor.json"
    anchor_path.write_text(
        json.dumps({
            "arm_name": "test_anchor",
            "schema": "dg.stage1_v4.shard_manifest.v1",
            "by_pool_group": {
                "old_cooldown_replay": {"supervised_tokens": 500},
                "anchor_real_seed": {"supervised_tokens": 100},
                "new_sft": {"supervised_tokens": 10000},
            },
            "artifacts": {"input_ids_sha256": "1", "loss_mask_sha256": "2", "pack_index_sha256": "3"},
        }),
        encoding="utf-8",
    )

    anns = [
        _base_ann(
            {
                "lane": "mrmb_train",
                "family": "mrmb_ok",
                "root_id": f"ok_{i}",
                "finish_reason": "stop",
                "content": "{\"action\":\"abstain\"}",
                "total_tokens": 400,
                "mrmb_verifier": {"parsed": True, "act_ev_exact": True, "custody_safe": True},
            },
            loss_bearing_tokens=300,
            retokenized_tokens=400,
        )
        for i in range(60)
    ] + [
        _base_ann(
            {
                "lane": "prime_rlm",
                "family": "rlm_err",
                "root_id": f"rep_{i}",
                "finish_reason": None,
                "verified": False,
                "recovered_from_error": True,
                "n_repl_errors": 1,
                "trace": [{"role": "assistant", "content": "```python\nx=1\n```", "supervise": True}],
                "total_tokens": 400,
            },
            loss_bearing_tokens=200,
            retokenized_tokens=400,
        )
        for i in range(20)
    ]

    packs, aux = build_three_pack_manifests(
        annotations=anns,
        meta_examples=meta,
        anchor_manifest_path=anchor_path,
        parent_checkpoint_bytes=1024,
        parent_checkpoint_name="parent.safetensors",
        tokenizer_sha256="t" * 64,
        private_rows_sha256="p" * 64,
        non_anchor_target_tokens=10000,
    )
    assert aux["pack_b_contains_c"] is True
    assert len({p.actual_supervised_tokens for p in packs}) == 1
    assert packs[2].meta_index_supervised_tokens > 0

    leak = run_leakage_checks(
        meta_examples=meta,
        pack_manifests=packs,
        public_output_files=[],
        private_row_sample_for_key_audit=[a.to_dict() for a in anns],
        pack_row_dup_sets=aux["pack_row_dup_sets"],
        pack_blocked_counts=aux["pack_blocked_counts"],
        pack_meta_splits=aux["pack_meta_splits"],
    )
    assert leak["all_passed"] is True

    # Negative check: leaking a secret token or future shard fails closed
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("leak sk-" + "x" * 24, encoding="utf-8")
    leak_bad = run_leakage_checks(
        meta_examples=meta,
        pack_manifests=packs,
        public_output_files=[bad_file],
        private_row_sample_for_key_audit=[{"shard_gain_attribution": "shard_78"}],
        pack_row_dup_sets=aux["pack_row_dup_sets"],
        pack_blocked_counts={"A_current": 1, "B_receipt_aware": 0, "C_receipt_plus_index": 0},
        pack_meta_splits={"A_current": set(), "B_receipt_aware": set(), "C_receipt_plus_index": {"dev"}},
    )
    assert leak_bad["all_passed"] is False
    assert leak_bad["checks"]["no_row_level_shard_gain_attribution"]["passed"] is False
    assert leak_bad["checks"]["rights_privacy_gate_unchanged_zero_blocked_in_packs"]["passed"] is False
    assert leak_bad["checks"]["zero_sealed_eval_roots_in_packs_and_train"]["passed"] is False
    assert leak_bad["checks"]["zero_private_text_or_secrets_in_git_outputs"]["passed"] is False
