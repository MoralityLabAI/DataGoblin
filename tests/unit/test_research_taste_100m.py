"""Unit tests for DG-ResearchTaste-100M collection, custody, rights, and schema gates."""
from __future__ import annotations

import json
import pytest

from datagoblin.research_taste.extractors import (
    build_elife_episodes_from_parsed,
    extract_ai_researcher_records,
    extract_review_rebuttal_records,
    extract_stackmathqa_stream,
    parse_elife_jats_xml,
)
from datagoblin.research_taste.gates import (
    NearDuplicateIndex,
    UnsafeXMLError,
    assign_connected_component_splits,
    sanitize_jats_xml,
    scan_and_redact_text,
)
from datagoblin.research_taste.schema import (
    MAX_PRESENTATIONS_PER_ROOT,
    NormalizedResearchEpisode,
    empty_labels,
    make_label,
)


def _dummy_episode(
    ep_id: str,
    root: str,
    *,
    source: str = "review_rebuttal",
    original_ids: list[str] | None = None,
    original_split: str = "train",
    split_group: str | None = None,
) -> NormalizedResearchEpisode:
    return NormalizedResearchEpisode(
        episode_id=ep_id,
        family="peer_review_revision",
        parent_lane="scientific_papers",
        source_name=source,
        identity={
            "source_uri": "https://example.org/test",
            "source_revision": "rev1",
            "original_ids": original_ids or [root],
            "canonical_root": root,
            "split_group": split_group or root,
            "lineage_edges": [],
            "original_split": original_split,
            "assigned_split": None,
            "content_sha256": "a" * 64,
            "acquired_date": "2026-11-29",
            "rights_receipt": {"rights_status": "cleared_open_license"},
        },
        context={"budget": None, "budget_observed": False, "timestamps": ["2025-01-01"]},
        action={"chronological_events": [], "outcome": None},
        authority={
            "primary_authority": "human_judgment",
            "rights_status": "cleared_open_license",
            "verification_status": "unverified_human_judgment",
        },
        labels=empty_labels(),
        objectives={"pre_decision_char_end": 10},
        text="Substantive methodological review discussing hypothesis falsification and ablation.",
    )


def test_xxe_and_entity_xml_rejected_before_parsing() -> None:
    xxe = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE article [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>'
        "<article>&xxe;</article>"
    )
    with pytest.raises(UnsafeXMLError):
        sanitize_jats_xml(xxe)

    # Standard JATS DOCTYPE without internal subset is stripped safely
    safe_jats = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Archiving DTD v1.1d3//EN" "JATS.dtd">'
        "<article><front/></article>"
    )
    cleaned = sanitize_jats_xml(safe_jats)
    assert "<!DOCTYPE" not in cleaned
    assert "<article>" in cleaned


def test_review_rebuttal_excludes_union_of_both_official_test_sets() -> None:
    review_body = (
        "This paper evaluates an important hypothesis with a careful ablation study, "
        "but the statistical baseline suffers from confounding bias and missing variance bars. "
        "We request a rigorous counterexample check and updated convergence experiments."
    )
    reviews_train = [
        {
            "paper_id": "P_LEAK_REBUTTAL_TEST",
            "conference_year_track": "ICLR 2024",
            "reviews": [
                {
                    "reviewer_id": "R1",
                    "review_title": "Solid but flawed",
                    "review_content": review_body,
                    "initial_score_unified": {"rating": "4 weak reject"},
                    "final_score_unified": {"rating": "6 weak accept"},
                    "initial_score": {"confidence": "4: confident"},
                }
            ],
            "metareview": "Authors addressed the main methodological criticism.",
            "decision": "Accept",
        },
        {
            "paper_id": "P_CLEAN_TRAIN",
            "conference_year_track": "ICLR 2024",
            "reviews": [
                {
                    "reviewer_id": "R1",
                    "review_title": "Needs better ablation",
                    "review_content": review_body,
                    "initial_score_unified": {"rating": "3 reject"},
                    "final_score_unified": {"rating": "6 weak accept"},
                    "initial_score": {"confidence": "4: confident"},
                },
                {
                    "reviewer_id": "R2",
                    "review_title": "Strong experimental design",
                    "review_content": review_body + " Additional theoretical lemma verification is clear.",
                    "initial_score_unified": {"rating": "8 accept"},
                    "final_score_unified": {"rating": "8 accept"},
                    "initial_score": {"confidence": "5: certain"},
                },
            ],
            "metareview": "Divergent reviews reconciled after rebuttal.",
            "decision": "Accept (Poster)",
        },
    ]
    rebuttals_train = [
        {
            "paper_id": "P_LEAK_REVIEW_TEST",
            "conference_year_track": "ICLR 2024",
            "reviewer_id": "R1",
            "messages": [
                {"role": "system", "content": "You are an experienced academic paper reviewer."},
                {"role": "user", "content": "Now your reviewer ID is assigned <<P_LEAK_REVIEW_TEST>>"},
                {"role": "assistant", "content": review_body},
                {"role": "user", "content": "Thank you; we ran the requested ablation and fixed the bias." * 4},
                {"role": "assistant", "content": "The revision resolves my methodological concern. Raising score."},
            ],
        },
        {
            "paper_id": "P_CLEAN_TRAIN",
            "conference_year_track": "ICLR 2024",
            "reviewer_id": "R1",
            "messages": [
                {"role": "system", "content": "You are an experienced academic paper reviewer."},
                {"role": "user", "content": "Now your reviewer ID is assigned <<P_CLEAN_TRAIN>>"},
                {"role": "assistant", "content": review_body},
                {"role": "user", "content": "We added the requested baseline and statistical hypothesis test." * 4},
                {"role": "assistant", "content": "The rebuttal convincingly addresses the flaw. Raising to 6."},
            ],
        },
    ]
    oc = extract_review_rebuttal_records(
        reviews_train,
        rebuttals_train,
        reviews_test_paper_ids={"P_LEAK_REVIEW_TEST"},
        rebuttals_test_paper_ids={"P_LEAK_REBUTTAL_TEST"},
    )
    assert [e.episode_id for e in oc.episodes] == ["rr:P_CLEAN_TRAIN"]
    assert oc.exclusions["official_test_union_overlap_review"] == 1
    assert oc.exclusions["official_test_union_overlap_rebuttal"] == 1

    ep = oc.episodes[0]
    # Verify synthetic prompt stripped & chronology preserved (initial review -> rebuttal -> followup -> metareview -> decision)
    assert "You are an experienced academic paper reviewer" not in ep.text
    assert "<<P_CLEAN_TRAIN>>" not in ep.text
    roles = [ev["role"] for ev in ep.action["chronological_events"]]
    assert roles.index("reviewer_initial_review") < roles.index("author_rebuttal") < roles.index("reviewer_followup")
    assert roles.index("reviewer_followup") < roles.index("metareview") < roles.index("editorial_decision")
    # Post-decision observations masked after pre_decision_char_end
    pre = ep.text[: ep.objectives["pre_decision_char_end"]]
    post = ep.text[ep.objectives["pre_decision_char_end"] :]
    assert "Area Chair Metareview" not in pre
    assert "Editorial Decision" in post
    # Unknown cost/budget stays None, never 0
    assert ep.context["budget"] is None
    assert ep.labels["cost"]["value"] is None
    assert ep.labels["cost"]["available"] is False
    # Reviewer disagreement recorded (8 - 3 = 5.0)
    assert ep.labels["reviewer_disagreement"]["value"] == 5.0


def test_elife_missing_rights_quarantined_and_evidence_separated_from_importance() -> None:
    no_license_xml = """
    <article>
      <front><article-meta>
        <article-id pub-id-type="doi">10.7554/eLife.99999.1</article-id>
        <title-group><article-title>Test Study</article-title></title-group>
        <abstract><p>Abstract text here.</p></abstract>
      </article-meta></front>
      <sub-article article-type="editor-report"><body><p>Important and compelling study with solid experiments and controls over 100 chars.</p></body></sub-article>
    </article>
    """
    res_missing = parse_elife_jats_xml(no_license_xml, filename="elife-99999-v1.xml")
    assert res_missing["status"] == "quarantine"
    assert res_missing["reason"] == "elife_missing_license"

    cc_by_v1 = """
    <article xmlns:xlink="http://www.w3.org/1999/xlink">
      <front><article-meta>
        <article-id pub-id-type="doi">10.7554/eLife.88888.1</article-id>
        <article-id pub-id-type="publisher-id">88888</article-id>
        <title-group><article-title>Causal Replication of Cellular Signaling</article-title></title-group>
        <pub-date><year>2024</year><month>03</month><day>10</day></pub-date>
        <permissions><license xlink:href="http://creativecommons.org/licenses/by/4.0/"><license-p>CC BY 4.0</license-p></license></permissions>
        <abstract><p>We investigate a causal signaling hypothesis with falsifiable control perturbations across replicates.</p></abstract>
      </article-meta></front>
      <sub-article article-type="editor-report">
        <front-stub><title-group><article-title>eLife assessment</article-title></title-group></front-stub>
        <body><p>This fundamental study addresses a major methodological gap, though the current evidence is incomplete due to missing negative controls and small sample size.</p></body>
      </sub-article>
      <sub-article article-type="referee-report">
        <front-stub><title-group><article-title>Reviewer #1</article-title></title-group></front-stub>
        <body><p>The experimental design lacks a blinded replication baseline; alternative confounding mechanisms should be tested before accepting the conclusion.</p></body>
      </sub-article>
    </article>
    """
    cc_by_v2 = cc_by_v1.replace("88888.1", "88888.2").replace("03", "09").replace(
        "evidence is incomplete", "revised evidence is compelling"
    )
    p1 = parse_elife_jats_xml(cc_by_v1, filename="elife-88888-v1.xml")
    p2 = parse_elife_jats_xml(cc_by_v2, filename="elife-88888-v2.xml")
    oc = build_elife_episodes_from_parsed([p2, p1, res_missing])
    assert len(oc.episodes) == 1
    assert oc.exclusions["elife_missing_license"] == 1
    ep = oc.episodes[0]
    # Ordered v1 -> v2 chronologically and deduplicated identical Reviewer #1 report
    versions_in_events = [e["version"] for e in ep.action["chronological_events"]]
    assert versions_in_events == [1, 1, 2]
    # Importance ("fundamental") strictly separated from strength of evidence ("compelling")
    assert ep.labels["importance"]["value"] == "fundamental"
    assert ep.labels["strength_of_evidence"]["value"] == "compelling"
    assert ep.labels["outcome"]["value"] is None


def test_ai_researcher_consent_gate_and_prospective_vs_realized_delta() -> None:
    ide = {
        "timestamp": ["8/1/2024", "8/2/2024", "8/3/2024"],
        "consent": ["yes", "no", "yes"],
        "no_ai": ["yes", "yes", "yes"],
        "novelty_score": [8, 9, 6],
        "novelty_rationale": ["Novel idea.", "Should be rejected.", "Moderate novelty."],
        "feasibility_score": [7, 7, 8],
        "feasibility_rationale": ["Feasible.", "Feasible.", "Very feasible."],
        "effectiveness_score": [8, 8, 7],
        "effectiveness_rationale": ["Likely strong.", "Strong.", "Reasonable."],
        "excitement_score": [8, 8, 6],
        "excitement_rationale": ["Exciting.", "Exciting.", "Solid."],
        "overall_score": [8, 9, 7],
        "overall_rationale": ["Strong prospective proposal.", "No consent.", "Good baseline."],
        "confidence_score": [4, 4, 4],
        "topic": ["Safety", "Safety", "Math"],
        "condition": ["AI", "AI", "Human"],
        "idea_id": ["Safety_1 _AI", "Safety_1_AI", "Math_1_Human"],
    }
    exe = {
        "timestamp": ["23/05/2025"],
        "consent": ["yes"],
        "no_ai": ["yes"],
        "novelty_score": [5],
        "novelty_rationale": ["Less novel after execution."],
        "soundness_score": [4],
        "soundness_rationale": ["Missing key baseline in execution."],
        "effectiveness_score": [3],
        "effectiveness_rationale": ["Failed to outperform baseline."],
        "faithfulness_score": [7],
        "faithfulness_rationale": ["Followed plan closely."],
        "codebase_quality": [6],
        "overall_score": [4],
        "overall_rationale": ["Significant ideation-execution gap observed."],
        "confidence_score": [4],
        "topic": ["Safety"],
        "condition": ["AI"],
        "idea_id": ["Safety_1_AI"],
    }
    oc = extract_ai_researcher_records(ide, exe, {"Safety_1_AI": "Adaptive Safety Guard"})
    assert oc.exclusions["consent_denied_ideation"] == 1
    assert len(oc.episodes) == 2
    safety_ep = next(e for e in oc.episodes if e.episode_id == "air:Safety_1_AI")
    math_ep = next(e for e in oc.episodes if e.episode_id == "air:Math_1_Human")
    # Prospective overall=8.0 -> Realized overall=4.0 -> delta=-4.0
    assert safety_ep.labels["ideation_execution_delta"]["value"]["overall_delta"] == -4.0
    assert safety_ep.labels["outcome"]["value"] == 4.0
    # Unexecuted Math idea has unknown outcome = None (NEVER 0!)
    assert math_ep.labels["outcome"]["value"] is None
    assert math_ep.labels["outcome"]["available"] is False


def test_stackmathqa_missing_provenance_and_malformed_rejected(tmp_path) -> None:
    p = tmp_path / "mathoverflow.net.jsonl"
    rows = [
        "{bad json",
        json.dumps({"Q": "Missing URL question", "A_list": ["A" * 200], "meta": {}}),
        json.dumps(
            {
                "Q": "Is there a counterexample to this cohomology conjecture under weaker assumptions? " * 4,
                "A_list": [
                    "Yes, we can construct an explicit counterexample using a non-compact manifold and verify the obstruction lemma rigorously." * 2,
                    "Alternatively, adding a finiteness hypothesis restores the theorem via spectral sequence convergence." * 2,
                ],
                "meta": {"url": "https://mathoverflow.net/questions/424242", "timestamp": "2023-03-29", "question_score": "14"},
            }
        ),
    ]
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    oc = extract_stackmathqa_stream([("mathoverflow", p)])
    assert oc.exclusions["malformed_json"] == 1
    assert oc.exclusions["quarantined_missing_provenance_url"] == 1
    assert len(oc.episodes) == 1
    ep = oc.episodes[0]
    assert ep.identity["canonical_root"] == "se:mathoverflow.net:424242"
    assert ep.objectives["pairwise_eligible"] is True
    assert ep.labels["outcome"]["value"] is None


def test_connected_component_custody_holdout_and_4_presentation_cap() -> None:
    # 5 views of the same root: first 4 allowed, 5th quarantined
    eps = [_dummy_episode(f"e{i}", "root:A") for i in range(5)]
    # Connected component linked to official test root via shared original_id -> entire component becomes official_test
    e_train_linked = _dummy_episode("linked_1", "root:B", original_ids=["PAPER_999"])
    e_holdout = _dummy_episode("holdout_1", "root:C", original_ids=["PAPER_999"], original_split="official_test")
    all_eps = eps + [e_train_linked, e_holdout]

    splits, counts = assign_connected_component_splits(all_eps, official_holdout_roots={"PAPER_999"})
    assert counts["root:A"] == 5
    assert splits["e4"] == "quarantine"
    assert all(splits[f"e{i}"] == splits["e0"] for i in range(MAX_PRESENTATIONS_PER_ROOT))
    assert splits["linked_1"] == "official_test"
    assert splits["holdout_1"] == "official_test"


def test_pii_secret_scanner_and_near_duplicate_index() -> None:
    secret_res = scan_and_redact_text("Here is my key hf_abcdefghijklmnopqrstuvwxyz123456")
    assert not secret_res.ok
    assert secret_res.rejection_reason == "secret_or_credential"

    email_res = scan_and_redact_text("Contact researcher@university.edu at C:\\Users\\alice\\secret\\file.txt")
    assert email_res.ok
    assert email_res.redacted_emails == 1
    assert email_res.redacted_paths == 1
    assert "researcher@university.edu" not in email_res.cleaned_text
    assert "C:\\Users\\alice" not in email_res.cleaned_text

    idx = NearDuplicateIndex(jaccard_threshold=0.80)
    base_text = " ".join(f"token{i}" for i in range(80))
    assert idx.check_and_add("d1", base_text)[0] is None
    assert idx.check_and_add("d2", base_text)[0] == "exact"
    near_text = " ".join(f"token{i}" for i in range(78)) + " different_end_word"
    assert idx.check_and_add("d3", near_text)[0] == "near"


def test_unknown_budget_and_unavailable_label_never_coerced_to_zero(tmp_path) -> None:
    ep = _dummy_episode("bad_budget", "root:Z")
    ep.context["budget_observed"] = False
    ep.context["budget"] = 0
    with pytest.raises(ValueError, match="Unobserved budget must be None"):
        ep.validate()

    ep2 = _dummy_episode("bad_label", "root:Y")
    ep2.labels["outcome"] = {"value": 0, "scale": None, "source": None, "available": False}
    with pytest.raises(ValueError, match="Unavailable label outcome must have value=None"):
        ep2.validate()

    # Frozen tokenizer must reject corrupted SHA-256
    from datagoblin.research_taste.gates import FrozenSmolLM2Tokenizer

    bad_tok = tmp_path / "tokenizer.json"
    bad_tok.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer SHA-256 mismatch"):
        FrozenSmolLM2Tokenizer(bad_tok)

