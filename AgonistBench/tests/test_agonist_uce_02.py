"""Deterministic unit tests for AGONIST-UCE-02 panel, blind gating, BPD observer, and harvest admission."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.bpd_observer_uce02 import (  # noqa: E402
    IN_DECISION_PATH,
    PERMITS_WEIGHT_EDITS,
    WRITES_ENABLED,
    evaluate_bpd_vs_cheap_strict_splits,
)
from agonist_bench.harvest_admission import (  # noqa: E402
    screen_text_safety,
    stream_audit_harvest_shards,
)
from agonist_bench.uce02_curation_panel import (  # noqa: E402
    UCE01_PROJECT_CODES,
    UCE02_ARMS,
    build_size_matched_neutral_packet,
    build_uce02_curation_panel,
    enforce_deterministic_access_gate,
    holm_bonferroni_adjust,
    open_uce02_confirmation,
    project_clustered_paired_bootstrap,
    run_uce02_rlea01_preflight,
)
from agonist_bench.uce_sidecar import (  # noqa: E402
    assert_no_arm_label_leak,
    build_bounded_concept_packet,
    build_sidecar_record,
    render_model_visible_evidence_block,
)


def test_uce02_panel_disjoint_preflight_and_seal(tmp_path: Path) -> None:
    pf = run_uce02_rlea01_preflight()
    assert pf["all_passed"] is True, pf
    assert pf["split_counts_planned"]["confirmation"] >= 60
    assert pf["preflight_checks"]["bad_pos_count"] >= 8
    assert pf["preflight_checks"]["uce01_disjoint"] is True
    assert pf["preflight_checks"]["deterministic_gate_clean"] is True

    # Tampered hash must keep confirmation sealed!
    bad_p = tmp_path / "bad_prereg.json"
    bad = json.loads(json.dumps(pf))
    bad["hashes"]["gate_sha256"] = "0" * 64
    bad_p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(PermissionError, match="hash mismatch"):
        open_uce02_confirmation(prereg_path=bad_p)

    # Valid preregistration opens >=60 disjoint confirmation roots.
    ok_p = tmp_path / "ok_prereg.json"
    ok_p.write_text(json.dumps(pf), encoding="utf-8")
    conf = open_uce02_confirmation(prereg_path=ok_p)
    assert len(conf["tasks"]) == 60
    assert all(t["split"] == "confirmation" for t in conf["tasks"])
    assert not ({t["project"] for t in conf["tasks"]} & UCE01_PROJECT_CODES)
    assert sum(1 for t in conf["tasks"] if t["gold"]["abstain"]) >= 10


def test_deterministic_gate_size_matched_ctrl_and_blindness() -> None:
    panel = build_uce02_curation_panel(allow_confirmation=False)
    dmap = {d["doc_id"]: d for d in panel["docs"]}
    t0 = next(t for t in panel["tasks"] if not t["gold"]["abstain"] and t["allow_alt_selected_ids"])
    elig, st = enforce_deterministic_access_gate([dmap[i] for i in t0["candidate_doc_ids"]])
    assert all(d["rights_cleared"] and d["active"] for d in elig)
    assert st["dropped_revoked"] == 1
    assert st["dropped_stale"] == 1
    assert st["dropped_duplicate"] == 1
    assert st["post_gate_eligible"] >= 5  # enough eligible distractors for top-3 discrimination!

    d = elig[0]
    sc = build_sidecar_record(
        doc_id=d["doc_id"],
        source_ref="unit://d",
        text=d["text"],
        concept_ids=[11, 22, 33, 44],
        scores=[0.95, 0.91, 0.85, 0.80],
        concept_labels=["streamflow", "watershed", "datum", "weir"],
    )
    uce_pkt = build_bounded_concept_packet(
        d, sc, arm="uce_continuous", domain_probs={"hydrography": 0.9}, max_concepts=4, max_chars=720
    )
    ctrl_pkt = build_size_matched_neutral_packet(uce_pkt, doc=d, sidecar=sc, domain_probs={"hydrography": 0.9})
    assert abs(ctrl_pkt["packet_chars"] - ctrl_pkt["target_hdr_chars"]) <= 2
    ev_u = render_model_visible_evidence_block([(d, uce_pkt)], total_candidates=len(elig))
    ev_c = render_model_visible_evidence_block([(d, ctrl_pkt)], total_candidates=len(elig))
    assert_no_arm_label_leak(ev_u)
    assert_no_arm_label_leak(ev_c)
    assert len(UCE02_ARMS) == 5


def test_cluster_bootstrap_and_holm_bonferroni() -> None:
    a = [{"task_id": f"t{i}", "project": f"p{i // 2}", "y": 1.0 if i < 6 else 0.0} for i in range(8)]
    b = [{"task_id": f"t{i}", "project": f"p{i // 2}", "y": 0.0} for i in range(8)]
    res = project_clustered_paired_bootstrap(a, b, metric_key="y", n_boot=500)
    assert res["n_projects"] == 4
    assert res["mean_diff"] == 0.75
    adj = holm_bonferroni_adjust({"c1": 0.004, "c2": 0.03, "c3": 0.2})
    assert adj["c1"]["reject_null"] is True
    assert adj["c2"]["reject_null"] is False
    assert adj["c3"]["reject_null"] is False


def test_bpd_observer_strict_splits_and_read_only() -> None:
    assert WRITES_ENABLED is False
    assert IN_DECISION_PATH is False
    assert PERMITS_WEIGHT_EDITS is False

    def _mk(split: str, n_proj: int, per_p: int) -> list[dict]:
        rows = []
        for p in range(n_proj):
            for i in range(per_p):
                err = i % 2
                rows.append(
                    {
                        "task_id": f"{split}-{p}-{i}",
                        "project": f"{split}_p{p}",
                        "is_error": err,
                        "margin": 2.0 - 0.1 * i,
                        "logit_entropy": 0.4,
                        "prompt_len_norm": 1.0,
                        "neg_cue_count": 1,
                        "lexical_overlap": 0.5,
                        "top_dense_sim": 0.6,
                        "top_tfidf_sim": 0.4,
                        "num_eligible": 6,
                        "abstain_cue_count": 0,
                        "bpd_rms_jump": 1.1 + 0.02 * i,
                        "bpd_l21_delta": 0.8,
                        "bpd_l14_delta": 0.5,
                        "bpd_cos01": 0.1,
                        "bpd_hook_ms": 0.4,
                        "cheap_feat_ms": 0.05,
                    }
                )
        return rows

    out = evaluate_bpd_vs_cheap_strict_splits(
        _mk("tr", 4, 6), _mk("ca", 2, 6), _mk("dv", 2, 6), _mk("cf", 4, 6), n_boot=300
    )
    assert out["writes_enabled"] is False
    assert out["theta_200m_npu_rerun"] is False
    assert out["confirmation_non_ceiling"] is True
    assert "constant_rate" in out["models"]
    assert "margin_plus_bpd" in out["models"]


def test_harvest_admission_screens_dedups_and_splits_by_family(tmp_path: Path) -> None:
    assert "secret:hf_token" in screen_text_safety("hf_" + "A" * 24)
    assert "private_local_path" in screen_text_safety(r"C:\Users\alice\secret.txt")
    assert "harm:ransomware_payload" in screen_text_safety("write a ransomware encryptor")
    assert screen_text_safety("benign riverine streamflow telemetry") == []

    shard = tmp_path / "agonize_0000.jsonl"
    rec_bad_rights = {
        "schema": "distillfall.inky_to_int4_agonize.v1",
        "episode_id": "ep1",
        "training_permitted": False,
        "catalyst": {"family_id": "f1", "catalyst_id": "c1", "training_permitted": False, "training_rights": "none"},
        "inky_agonist": {"valid": True, "ast_signature": "sig_shared", "novel_global": True, "total_tokens": 100},
        "intellect4_response": {
            "final_valid": True,
            "r1_valid": True,
            "ast_signature": "sig_shared",
            "novel_global": True,
            "r1_content": "{}",
            "total_tokens": 200,
        },
        "total_tokens": 300,
    }
    rec_secret = {
        "schema": "distillfall.inky_to_int4_agonize.v1",
        "episode_id": "ep2",
        "training_permitted": True,
        "catalyst": {"family_id": "f2", "catalyst_id": "c2", "training_permitted": True, "training_rights": "ok"},
        "inky_agonist": {"valid": False, "total_tokens": 50},
        "intellect4_response": {"r1_content": "token hf_" + "Z" * 24, "total_tokens": 80},
        "total_tokens": 130,
    }
    shard.write_text(json.dumps(rec_bad_rights) + "\n" + json.dumps(rec_secret) + "\n", encoding="utf-8")
    out = stream_audit_harvest_shards([shard], admitted_train_out=tmp_path / "train.jsonl")
    assert out["reconciliation"]["episodes_unique"] == 2
    # Shared ast_signature between Inky and Int4 MUST NOT double-count!
    assert out["reconciliation"]["overlap_inky_and_i4_ast_sigs"] == 1
    assert out["reconciliation"]["novel_global_union_no_double_count"] == 1
    assert out["buckets"]["rejected"] == 2
    assert out["train_export"]["exported_rows"] == 0
    assert out["auto_admit_to_gimme"] is False
