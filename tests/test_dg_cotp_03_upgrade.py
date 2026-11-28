"""Regression tests for evidence-v2 and exact decision controls."""
from fractions import Fraction
from pathlib import Path

from datagoblin.training_gym.dg_cotp_02.allocation_v2 import (
    Action,
    allocation_oracle,
    xor_memory_control,
)
from datagoblin.training_gym.dg_cotp_02.evidence_v2 import (
    assess_claims,
    audit_legacy,
    digest,
    file_digest,
)


def test_claim_scope_and_receipt_binding(tmp_path: Path):
    p = tmp_path / "receipt.json"
    p.write_text("finite checked fixture", encoding="utf-8")
    claim = {"claim_id": "c1", "statement": "Fixture value is 1/2",
             "scope": "specified finite fixture", "receipt_ids": ["r1"]}
    receipt = {"receipt_id": "r1",
               "claim_sha256": digest({"statement": claim["statement"], "scope": claim["scope"]}),
               "evidence_type": "exact_finite", "verdict": "supported",
               "independent_review": True, "reviewer": "independent test reviewer",
               "scope_match": True, "reviewer_note": "Exact value checked for fixture.",
               "artifact_path": "receipt.json", "artifact_sha256": file_digest(p)}
    assert assess_claims([claim], [receipt], tmp_path)["counts"]["supported"] == 1
    assert assess_claims([claim], [], tmp_path)["counts"]["unresolved"] == 1
    assert assess_claims([dict(claim, universal=True)], [receipt], tmp_path)["counts"]["unresolved"] == 1
    assert assess_claims([dict(claim, scope="all instances")], [receipt], tmp_path)["counts"]["unresolved"] == 1
    p.write_text("changed", encoding="utf-8")
    assert assess_claims([claim], [receipt], tmp_path)["counts"]["unresolved"] == 1


def test_allocation_exact():
    values = (Fraction(1),)
    actions = (Action(0, "high", 1, Fraction(1, 2)), Action(0, "xhigh", 2, Fraction(2, 3)))
    result = allocation_oracle(values, actions, 2)
    assert result["optimal_value"] == "3/4"
    assert result["regret"]["high"] == "0"
    assert result["regret"]["xhigh"] == "1/12"


def test_xor_memory_exact():
    for e in (Fraction(0), Fraction(1, 100), Fraction(1, 4), Fraction(1, 2)):
        r = xor_memory_control(e)
        assert Fraction(r["prediction_tv"]) == e
        assert Fraction(r["decision_regret"]) == Fraction(1, 2) - e


def test_legacy_archive():
    root = Path(__file__).resolve().parents[1] / "reports/dg_cotp_02"
    result = audit_legacy(root)
    assert result["archived_prints"] == 22
    assert result["evalmath_receipts_actual"] == 16
    assert result["claim_level_precision"] is None
    assert any(r["legacy_placeholder_hashes"] for r in result["legacy_lean_artifacts"])
