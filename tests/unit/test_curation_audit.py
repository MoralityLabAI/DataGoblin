from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from datagoblin.hillclimb import curation_audit as ca

ROOT = Path(__file__).resolve().parents[2]
VALID_SHA256 = "a" * 64


def _valid_lean_block(**overrides: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "toolchain": "leanprover/lean4:v4.34.1",
        "auto_implicit": False,
        "provenance": "fresh_kernel",
        "source_sha256": VALID_SHA256,
        "axioms": ["propext", "Classical.choice", "Quot.sound"],
        "vacuity_conflict_detected": False,
        "conditional": True,
        "external_obligations": ["cited_height_lemma"],
        "nonvacuity_witness_checked": True,
        "unconditional_prose_claim": False,
        "lean_proves_weaker_bound": False,
        "mutation_controls_passed": 10,
        "mutation_controls_total": 10,
        "joint_import_ok": True,
        "rosetta_declaration_links": ["FormalCore.main_theorem"],
    }
    block.update(overrides)
    return block


def _valid_compact_rsi_block(**overrides: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "budget_k": 8,
        "random_legal_rate": 0.132,
        "has_relational_features": True,
        "info_bits_delta": 12.0,
        "cond_tax_bits_delta": 0.0,
        "wq50_delta": 0.0,
        "det_negative": False,
        "jet_order": 2,
        "norm_y": 1.4,
        "r_curv": 3.01,
        "saddle_node_ghost": False,
        "consortium_loci": {
            "z_spec": False,
            "z_readout": False,
            "z_bethe": False,
            "certification": "cavity_box_saw",
        },
        "sleep_mining": {
            "regime": "regime3_hybrid_svd_exact",
            "exact_post_cert": True,
            "false_positives": 0,
        },
    }
    block.update(overrides)
    return block


def test_clean_compact_rsi_and_lean_row_admitted() -> None:
    row = {
        "root": "r001",
        "split": "train",
        "compact_rsi": _valid_compact_rsi_block(),
        "lean_audit": _valid_lean_block(),
    }
    verdict = ca.audit_row(row)
    assert verdict["disposition"] == "admitted"
    assert verdict["reasons"] == []


def test_lean_formal_custody_rejections_and_quarantines() -> None:
    # Historical receipt is quarantined, never admitted as freshly verified formal proof.
    hist = ca.audit_row(
        {"root": "t1", "split": "train", "lean_audit": _valid_lean_block(provenance="historical_receipt")}
    )
    assert hist["disposition"] == "quarantined"
    assert hist["reasons"] == ["historical_receipt_only"]

    # Compiler-trust axioms are segregated from pure kernel proofs.
    comp = ca.audit_row(
        {"root": "t2", "split": "train", "lean_audit": _valid_lean_block(axioms=["propext", "Lean.ofReduceBool"])}
    )
    assert comp["disposition"] == "quarantined"
    assert comp["reasons"] == ["compiler_trust_required"]

    # sorryAx and unregistered axioms are hard-rejected.
    sorry = ca.audit_row(
        {"root": "t3", "split": "train", "lean_audit": _valid_lean_block(axioms=["propext", "sorryAx"])}
    )
    assert sorry["disposition"] == "rejected"
    assert "sorry_or_unregistered_axiom" in sorry["reasons"]

    # Vacuity conflict is hard-rejected.
    vac = ca.audit_row(
        {"root": "t4", "split": "train", "lean_audit": _valid_lean_block(vacuity_conflict_detected=True)}
    )
    assert vac["disposition"] == "rejected"
    assert "vacuity_conflict" in vac["reasons"]

    # Conditional theorem without concrete nonvacuity witness or claimed unconditional is rejected.
    no_wit = ca.audit_row(
        {
            "root": "t5",
            "split": "train",
            "lean_audit": _valid_lean_block(
                conditional=True, nonvacuity_witness_checked=False, unconditional_prose_claim=True
            ),
        }
    )
    assert no_wit["disposition"] == "rejected"
    assert {"missing_nonvacuity_witness", "conditional_claimed_unconditional"} <= set(no_wit["reasons"])

    # Weaker Lean bound vs prose claim is rejected.
    weaker = ca.audit_row(
        {"root": "t6", "split": "train", "lean_audit": _valid_lean_block(lean_proves_weaker_bound=True)}
    )
    assert weaker["disposition"] == "rejected"
    assert "weaker_bound_mismatch" in weaker["reasons"]

    # Incomplete statement mutation controls, autoImplicit=true, joint-import failure, bad sha, missing Rosetta links.
    broken = ca.audit_row(
        {
            "root": "t7",
            "split": "train",
            "lean_audit": _valid_lean_block(
                auto_implicit=True,
                source_sha256="not-a-sha",
                mutation_controls_passed=9,
                mutation_controls_total=10,
                joint_import_ok=False,
                rosetta_declaration_links=[],
            ),
        }
    )
    assert broken["disposition"] == "rejected"
    assert {
        "auto_implicit_enabled",
        "invalid_source_sha256",
        "mutation_controls_failed",
        "joint_import_failed",
        "missing_rosetta_links",
    } <= set(broken["reasons"])

    # Boolean false must never coerce to int 0 (regression guard for loose false==0 comparisons).
    bool_trick = ca.audit_row(
        {
            "root": "t8",
            "split": "train",
            "lean_audit": _valid_lean_block(mutation_controls_passed=True, mutation_controls_total=True),
        }
    )
    assert bool_trick["disposition"] == "rejected"
    assert "mutation_controls_failed" in bool_trick["reasons"]


def test_compact_rsi_gates_catch_saturation_conditioning_foldback_and_local_contraction() -> None:
    # Saturated curriculum (FC-05 failure mode).
    sat = ca.audit_row(
        {"root": "c1", "split": "train", "compact_rsi": _valid_compact_rsi_block(random_legal_rate=0.72)}
    )
    assert sat["disposition"] == "quarantined"
    assert sat["reasons"] == ["saturated_curriculum"]

    # Conditioning tax increases without net info gain + Det < 0 cliff (CGC-03).
    cond = ca.audit_row(
        {
            "root": "c2",
            "split": "train",
            "compact_rsi": _valid_compact_rsi_block(
                info_bits_delta=0.0, cond_tax_bits_delta=1.02, wq50_delta=0.4, det_negative=True
            ),
        }
    )
    assert cond["disposition"] == "quarantined"
    assert set(cond["reasons"]) == {"conditioning_tax_without_info_gain", "det_negative_quantization_cliff"}

    # Second-order Sylvester jet outside curvature radius R_curv (NOR-10C fold-back).
    fold = ca.audit_row(
        {"root": "c3", "split": "train", "compact_rsi": _valid_compact_rsi_block(jet_order=2, norm_y=4.65, r_curv=3.01)}
    )
    assert fold["disposition"] == "rejected"
    assert fold["reasons"] == ["separatrix_foldback_risk"]

    # Flat linear normal phi_1 remains valid outside R_curv.
    flat = ca.audit_row(
        {"root": "c4", "split": "train", "compact_rsi": _valid_compact_rsi_block(jet_order=1, norm_y=4.65, r_curv=3.01)}
    )
    assert flat["disposition"] == "admitted"

    # Local fixed-point contraction alone is rejected as global consortium proof (DCF-25/26).
    local_only = ca.audit_row(
        {
            "root": "c5",
            "split": "train",
            "compact_rsi": _valid_compact_rsi_block(
                consortium_loci={
                    "z_spec": False,
                    "z_readout": False,
                    "z_bethe": True,
                    "certification": "local_contraction_only",
                }
            ),
        }
    )
    assert local_only["disposition"] == "rejected"
    assert {"local_contraction_unproven_global", "consortium_exceptional_locus"} <= set(local_only["reasons"])

    # Unverified Regime-1 float CRT sleep-phase mining is rejected (CHS-03).
    bad_mine = ca.audit_row(
        {
            "root": "c6",
            "split": "train",
            "compact_rsi": _valid_compact_rsi_block(
                sleep_mining={"regime": "regime1_float_crt", "exact_post_cert": False, "false_positives": 2}
            ),
        }
    )
    assert bad_mine["disposition"] == "rejected"
    assert bad_mine["reasons"] == ["unverified_sleep_mining"]


def test_atlas_history_monotonicity() -> None:
    good = ca.audit_atlas_history(
        [
            {"cycle": 0, "loci": ["Z_sep:s0"], "bound": 16},
            {"cycle": 1, "loci": ["Z_sep:s0", "Z_cond:L20"], "bound": 16},
            {"cycle": 2, "loci": ["Z_sep:s0", "Z_cond:L20", "Z_bethe:dense"], "bound": 24},
        ]
    )
    assert good["ok"] is True and good["violations"] == []

    bad = ca.audit_atlas_history(
        [
            {"cycle": 0, "loci": ["Z_sep:s0", "Z_cond:L20"], "bound": 24},
            {"cycle": 1, "loci": ["Z_sep:s0"], "bound": 16},
        ]
    )
    assert bad["ok"] is False
    reasons = {item["reason"] for item in bad["violations"]}
    assert reasons == {"loci_regression", "bound_regression"}


def test_cli_partitions_inputs_and_enforces_strict_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "candidates.jsonl"
    rows = [
        {
            "root": "ok_1",
            "split": "train",
            "compact_rsi": _valid_compact_rsi_block(),
            "lean_audit": _valid_lean_block(),
        },
        {"root": "hist_1", "split": "train", "lean_audit": _valid_lean_block(provenance="historical_receipt")},
        {"root": "bad_1", "split": "dev", "lean_audit": _valid_lean_block()},
    ]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "audit_out"

    code = ca.main(["--inputs", str(src), "--out", str(out)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["curation_audit"]["counts"] == {"admitted": 1, "quarantined": 1, "rejected": 1}

    strict_code = ca.main(["--inputs", str(src), "--out", str(tmp_path / "audit_strict"), "--strict"])
    assert strict_code == 2
    capsys.readouterr()


def test_gdk_skills_tree_passes_integrity_and_hygiene_audit() -> None:
    report = ca.audit_skills_dir(ROOT / "gdk" / "skills")
    assert report["ok"] is True, report["errors"]
    assert report["skills"] == ["data-curation", "datagoblin-hillclimb"]
    assert report["files_checked"] >= 11
