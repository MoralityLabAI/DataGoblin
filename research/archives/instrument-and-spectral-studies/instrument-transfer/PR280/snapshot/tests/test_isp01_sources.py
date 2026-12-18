"""Check evidence labels, immutable exports, and the source's finite algebra."""

from __future__ import annotations

import copy
import json
import subprocess
import sys

import pytest

from research.isp01.intake import (
    IntakeValidationError,
    audit_intake,
    export_jsonl,
    load_bundle,
    training_jsonl,
    validate_bundle,
)


def test_intake_preserves_source_family_and_evidence():
    assert audit_intake()["record_count"] == 8
    records = [json.loads(line) for line in training_jsonl().splitlines()]
    assert all(row["metadata"]["split"] == "train_only" for row in records)
    assert all(row["metadata"]["source_family"] == "isp01-invariant-subspaces" for row in records)
    assert all(row["metadata"]["source_refs"] for row in records)
    assert training_jsonl() == training_jsonl()


@pytest.mark.parametrize("tamper", ["split", "status", "citation", "duplicate"])
def test_forged_intake_cannot_promote_evidence(tamper):
    bundle, manifest = load_bundle()
    bundle = copy.deepcopy(bundle)
    if tamper == "split":
        bundle["records"][0]["split"] = "confirm"
    elif tamper == "status":
        bundle["records"][0]["evidence_status"] = "locally_kernel_verified"
    elif tamper == "citation":
        bundle["records"][0]["source_refs"][0]["source_id"] = "invented"
    else:
        bundle["records"].append(bundle["records"][0])
    with pytest.raises(IntakeValidationError):
        validate_bundle(bundle, manifest)


def test_editorial_export_cannot_become_holdout():
    with pytest.raises(IntakeValidationError):
        training_jsonl(split="dev")


def test_export_reuses_identical_bytes_and_rejects_changed_output(tmp_path):
    target = tmp_path / "train.jsonl"
    receipt = export_jsonl(target)
    assert receipt == export_jsonl(target)
    target.write_text("prior-evaluated-record\n")
    with pytest.raises(FileExistsError):
        export_jsonl(target)
    assert target.read_text() == "prior-evaluated-record\n"


def test_campaign_refuses_nonempty_output_directory(tmp_path):
    original = tmp_path / "summary.json"
    original.write_text("immutable")
    result = subprocess.run(
        [sys.executable, "-m", "research.isp01.run", "--output", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode != 0
    assert "immutable" in result.stderr
    assert original.read_text() == "immutable"


def test_paper_step_exact_identities_and_scoped_split_bounds():
    pytest.importorskip("sympy")
    from research.isp01.paper_step import run

    result = run()
    assert result["all_exact_checks_passed"]
    assert len(result["exact_certificates"]) == 14
    assert result["exact_cyclic_rank"] == 30
    assert result["S_norm_certified_upper_bound"] == "20/21"
    assert result["exact_reach_witness"]["polynomial_coefficient"] == "1626685535397888"
    assert result["exact_reach_witness"]["polynomial_degree"] == 29
    assert len(result["split_cases"]) == 5
    for case in result["split_cases"]:
        assert case["exact_membership_in_S_squared_C_S"]
        assert case["exact_contraction_from_frobenius_bound"]
        assert type(case["target_norm_float64"]) is float
        assert case["source_error_bound"] == "48"
        assert not case["source_bound_below_unit_target_norm"]
    json.dumps(result, allow_nan=False)
