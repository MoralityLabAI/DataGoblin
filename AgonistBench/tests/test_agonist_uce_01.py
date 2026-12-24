"""Deterministic unit tests for AGONIST-UCE-01 sidecar, RLEA-01 admission, and Theta observer."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.research_portfolio_uce import (  # noqa: E402
    build_research_corpus,
    open_confirm_cohort,
    run_rlea01_admission,
)
from agonist_bench.theta_observer import (  # noqa: E402
    IN_DECISION_PATH,
    PERMITS_WEIGHT_EDITS,
    WRITES_ENABLED,
    evaluate_theta_triad_within_family,
)
from agonist_bench.uce_sidecar import (  # noqa: E402
    NON_CERTIFYING_FLAGS,
    SIDECAR_ARMS,
    MatchedSidecarSuite,
    assert_no_arm_label_leak,
    assert_non_certifying,
    audit_corpus_duplicates,
    build_bounded_concept_packet,
    build_sidecar_record,
    render_model_visible_evidence_block,
    select_stratified_vs_uce_diversity,
)


def test_uce_sidecar_non_certifying_offsets_and_bounded_packet() -> None:
    text = "Dedicated GPU lease admission checks VRAM headroom and commit charge."
    rec = build_sidecar_record(
        doc_id="doc-1",
        source_ref="unit://doc-1",
        text=text,
        concept_ids=list(range(150)),
        scores=[0.95 - 0.004 * i for i in range(150)],
        concept_labels=[f"concept_{i}" for i in range(150)],
        dense_vec=[0.1] * 16,
        existing_labels={"verified": True},
    )
    assert rec["certification_flags"] == NON_CERTIFYING_FLAGS
    assert len(rec["concept_ids"]) == 128
    assert rec["existing_labels_preserved"] == {"verified": True}
    with pytest.raises(ValueError, match="certification_flags"):
        assert_non_certifying({**NON_CERTIFYING_FLAGS, "certifies_correctness": True})

    pkt = build_bounded_concept_packet(
        {"doc_id": "doc-1", "text": text},
        rec,
        arm="uce_continuous",
        domain_probs={"systems_infra": 0.91, "data_custody": 0.09},
        max_concepts=8,
        max_chars=520,
    )
    assert pkt["certifies_anything"] is False
    assert pkt["packet_chars"] <= 520
    assert len(pkt["concepts"]) <= 8
    assert pkt["offset"] == [0, len(text)]


def test_rlea01_admission_and_confirm_seal(tmp_path: Path) -> None:
    adm = run_rlea01_admission()
    assert adm["all_passed"] is True, adm
    assert adm["uce_in_verifier_or_reward"] is False
    for fam, info in adm["families"].items():
        assert info["passed"] is True, (fam, info)
        assert info["bad_specimens_count"] >= 5
        assert info["bad_specimens_all_rejected"] is True
        assert info["gate_zero_zeroes_reward"] is True
        assert info["deterministic_replay_ok"] is True

    # Tampered freeze hash must block confirm cohort!
    bad_fp = tmp_path / "bad_freeze.json"
    bad = json.loads(json.dumps(adm))
    bad["hashes"]["verifier_sha256"] = "0" * 64
    bad_fp.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(PermissionError, match="Freeze mismatch"):
        open_confirm_cohort(freeze_receipt_path=bad_fp)

    # Valid freeze opens confirm cohort cleanly with unseen skill family.
    ok_fp = tmp_path / "ok_freeze.json"
    ok_fp.write_text(json.dumps(adm), encoding="utf-8")
    conf = open_confirm_cohort(freeze_receipt_path=ok_fp)
    assert conf["tasks"] and all(t["split"] == "confirm" for t in conf["tasks"])
    assert any(t["skill_family"] == "protocol_audit" for t in conf["tasks"])


def test_duplicate_audit_matched_sidecars_and_stratified_diversity() -> None:
    corpus = build_research_corpus(allow_confirm=False, include_duplicates=True)
    dup = audit_corpus_duplicates(corpus["docs"])
    assert dup["exact_duplicate_pairs"] >= 1
    assert dup["structural_duplicate_pairs"] >= 1

    # Mock sparse UCE + dense vectors purely for offline CI unit test.
    train_docs = [d for d in corpus["docs"] if d["split"] == "train"]
    cal_docs = [d for d in corpus["docs"] if d["split"] == "cal"]
    doms = sorted({d["domain_label"] for d in train_docs})

    def _mock_sc(d: dict) -> dict:
        import hashlib

        di = doms.index(d["domain_label"])
        cid_salt = int(hashlib.sha256(d["doc_id"].encode("utf-8")).hexdigest()[:8], 16) % 40
        cids = [di * 10 + j for j in range(5)] + [100 + cid_salt]
        scs = [0.96 - 0.05 * j for j in range(5)] + [0.94]
        dv = [1.0 if i == di else 0.05 for i in range(len(doms))]
        return build_sidecar_record(
            doc_id=d["doc_id"], source_ref="mock", text=d["text"], concept_ids=cids, scores=scs, dense_vec=dv
        )

    tr_sc = [_mock_sc(d) for d in train_docs]
    ca_sc = [_mock_sc(d) for d in cal_docs]
    suite = MatchedSidecarSuite(num_features=200)
    fit = suite.fit_and_calibrate(train_docs, tr_sc, cal_docs, ca_sc)
    assert len(fit["classes"]) == 5
    for arm in ("incumbent", "tfidf", "dense_gemma768", "uce_continuous", "fused_lexical_uce"):
        ranked = suite.rank_evidence(train_docs[0]["text"], tr_sc[0], train_docs[:5], tr_sc[:5], arm=arm, top_k=3)
        assert len(ranked) == 3

    cands = [
        {**d, "skill_family": "multi_doc_curation", "verified_ok": True, "is_abstention": False}
        for d in train_docs[:12]
    ]
    sc_map = {s["doc_id"]: s for s in tr_sc}
    sel = select_stratified_vs_uce_diversity(cands, sc_map, budget_per_stratum=4, rare_concept_ids={105, 112})
    assert sel["stratified_random"]["selected_docs"] == 4
    assert sel["stratified_uce_diversity"]["selected_docs"] == 4
    assert (
        sel["stratified_uce_diversity"]["unique_active_concepts"] >= sel["stratified_random"]["unique_active_concepts"]
    )


def test_theta_observer_is_strictly_read_only_and_within_family() -> None:
    assert WRITES_ENABLED is False
    assert IN_DECISION_PATH is False
    assert PERMITS_WEIGHT_EDITS is False
    rows = []
    for p in range(3):
        for i in range(10):
            err = i % 2
            rows.append(
                {
                    "skill_family": "budget_arithmetic",
                    "project": f"p{p}",
                    "is_error": err,
                    "margin": 0.8 - 0.5 * err + 0.02 * i,
                    "tfidf_score": 0.6,
                    "uce_score": 0.5,
                    "prompt_len_norm": 0.4,
                    "neg_cue_count": err,
                    "logit_entropy": 0.3,
                    "lexical_overlap": 0.7,
                    "theta_latent_l2": 1.0 + 0.01 * i,
                    "theta_latent_std": 0.1,
                    "theta_latent_cos_mean": 0.9,
                    "theta_top_ratio": 0.2,
                    "bpd_l21_delta": 0.5,
                    "bpd_l14_delta": 0.4,
                    "bpd_cos01": 0.05,
                    "bpd_rms_jump": 0.1,
                }
            )
    audit = evaluate_theta_triad_within_family(rows, n_boot=100)
    assert audit["writes_enabled"] is False
    assert audit["in_decision_path"] is False
    assert audit["within_family_lopo"]["budget_arithmetic"]["status"] == "evaluated"


def test_model_visible_evidence_block_strips_arm_labels() -> None:
    doc = {"doc_id": "doc-1", "text": "Active GPU lease check passes."}
    rec = build_sidecar_record(
        doc_id="doc-1",
        source_ref="unit://doc-1",
        text=doc["text"],
        concept_ids=[1, 2],
        scores=[0.95, 0.80],
        concept_labels=["lease", "gpu"],
    )
    rendered: dict[str, str] = {}
    for arm in SIDECAR_ARMS:
        pkt = build_bounded_concept_packet(
            doc, rec, arm=arm, domain_probs={"systems_infra": 0.9, "data_custody": 0.1}
        )
        assert pkt["arm"] == arm  # receipt retains arm metadata
        block = render_model_visible_evidence_block([(doc, pkt)], total_candidates=3)
        assert_no_arm_label_leak(block)
        rendered[arm] = block
    # Identical rankings + identical concept payload must emit byte-for-byte identical prompts.
    assert rendered["uce_continuous"] == rendered["fused_lexical_uce"]
    assert rendered["tfidf"] == rendered["dense_gemma768"]
    with pytest.raises(ValueError, match="leaked arm label"):
        assert_no_arm_label_leak("EVIDENCE (3/5 shown, ranked by uce_continuous):")
    with pytest.raises(ValueError, match="leaked arm label"):
        assert_no_arm_label_leak('hint={"arm":"tfidf","id":"doc-1"}')
