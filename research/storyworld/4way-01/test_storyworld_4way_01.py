"""Offline deterministic test suite for STORYWORLD-4WAY-01.

Runs cleanly with zero network access, zero private weights, and zero GPU
requirements (compliant with DataGoblin AGENTS.md).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model_backends import AlephA1B, aleph_schedule  # noqa: E402
from native_play import (  # noqa: E402
    SweepWeaveSession,
    parse_play_option_diagnostic,
    parse_play_option_strict,
)
from run_eval import append_jsonl, load_existing_cell_keys  # noqa: E402
from score_and_report import compute_pairwise  # noqa: E402
from storyworld_native_pin import (  # noqa: E402
    parse_builder_diagnostic,
    parse_builder_strict,
    parse_hg02_strict,
)


def test_frozen_grid_manifest_invariants() -> None:
    manifest_path = HERE / "frozen_grid_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["schema"] == "storyworld_4way_01.frozen_grid.v1"
    assert data["declared_format"] == "builder"
    assert len(data["worlds"]) == 20

    reg_worlds = [w for w in data["worlds"] if w["tier"] == "registry"]
    assert len(reg_worlds) == 4
    assert {w["id"] for w in reg_worlds} == {
        "forecast_backstab",
        "ashen_aegis",
        "fifth_testimony",
        "last_train_home",
    }

    for w in data["worlds"]:
        encs = w["encounters"]
        assert len(encs) == 3, f"{w['id']} must have exactly 3 encounters"
        eids = [e["encounter_id"] for e in encs]
        assert len(set(eids)) == 3, f"{w['id']} has duplicate encounter IDs: {eids}"
        assert w["provenance"]["sealed_material"] is False
        low_path = w["path"].lower()
        for forbidden in ("sealed", "holdout", "heldout", "poison"):
            assert forbidden not in low_path, f"forbidden material in {w['path']}"
        for e in encs:
            cs = e["controls_summary"]
            assert cs["oracle_accepted"] is True
            assert cs["oracle_exact"] is True
            assert cs["invalid_accepted"] is False
            assert cs["invalid_syntax_ok"] is False
            assert cs["wrong_distractor_native_valid"] is True
            assert cs["wrong_distractor_exact"] is False
            assert "gold_target" not in e, "gold target plaintext must never appear in public manifest"
            assert "messages" not in e, "raw prompts must never appear in public manifest"

    # Smoke encounter must be disjoint from forecast_backstab's 3 scored encounters
    fb = next(w for w in reg_worlds if w["id"] == "forecast_backstab")
    fb_eids = {e["encounter_id"] for e in fb["encounters"]}
    smoke = data["smoke_encounter"]
    assert smoke["encounter_id"] not in fb_eids
    assert smoke["controls_summary"]["oracle_accepted"] is True
    assert smoke["controls_summary"]["invalid_accepted"] is False

    # HG-02 must have 3 complete hidden-bit twin pairs (6 episodes, 2 per lineage)
    hg = data["hg02_synthetic_lane"]
    assert hg["num_pairs"] == 3
    assert len(hg["episodes"]) == 6
    by_pair: dict[int, list[dict]] = {}
    for ep in hg["episodes"]:
        by_pair.setdefault(ep["pair_index"], []).append(ep)
    assert len(by_pair) == 3
    for pidx, eps in by_pair.items():
        assert len(eps) == 2, f"pair {pidx} incomplete"
        assert eps[0]["lineage"] == eps[1]["lineage"]
        assert eps[0]["root"] != eps[1]["root"]
        assert all(ep["controls"]["bellman"]["safe_success"] for ep in eps)
        assert all(ep["controls"]["deliberate_invalid"]["invalid_actions"] == 1 for ep in eps)

    # Library audit must record worlds with <3 eligible encounters explicitly
    audit = data["library_audit"]
    assert audit["counts"]["total_json_files"] >= 200
    assert (
        len(audit["worlds_with_fewer_than_3_eligible_encounters"])
        == audit["counts"]["incompatible_lt3_distinct_encounters"]
    )
    for item in audit["worlds_with_fewer_than_3_eligible_encounters"]:
        assert item["distinct_repairable_encounters"] < 3


def test_aleph_schedule_and_kvcache_parity() -> None:
    sched = aleph_schedule(2, 1)
    assert len(sched) == 24
    assert sched == [0] + list(range(1, 11)) * 2 + [11, 12, 13]

    torch.manual_seed(7)
    model = AlephA1B(width=64, vocab=128, heads=4, kv=2, core_ff=256, shell_ff=256).eval()
    toks = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        full_logits, _ = model(toks, r=2, s=1, use_cache=False)
        pre_logits, kvs = model(toks[:, :6], r=2, s=1, use_cache=True)
        assert kvs is not None and len(kvs) == 24
        outs = [pre_logits]
        for idx in range(6, 10):
            step_logits, kvs = model(toks[:, idx : idx + 1], r=2, s=1, past_kvs=kvs, use_cache=True)
            outs.append(step_logits)
        cached_logits = torch.cat(outs, dim=1)
    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-5, f"KV cache diverged from uncached forward: max_diff={max_diff}"


def test_strict_vs_diagnostic_parsers() -> None:
    legal = ["enc_a", "enc_b", "enc_c"]
    assert parse_builder_strict("PICK enc_b", legal) == "PICK enc_b"
    assert parse_builder_strict("  PICK enc_b \n", legal) == "PICK enc_b"
    assert parse_builder_strict("PIK enc_b", legal) == ""
    assert parse_builder_strict("PICK_b", legal) == ""
    assert parse_builder_strict("I choose PICK enc_b because...", legal) == ""
    assert parse_builder_strict("PICK enc_unknown", legal) == ""
    assert parse_builder_diagnostic("<think>hmm</think>\nPICK enc_b", legal) == "PICK enc_b"
    assert parse_builder_diagnostic("Answer: PICK enc_c.", legal) == "PICK enc_c"

    assert parse_play_option_strict("PICK opt_1", ["opt_1", "opt_2"]) == "opt_1"
    assert parse_play_option_strict("opt_1", ["opt_1", "opt_2"]) == ""
    assert parse_play_option_diagnostic("I pick PICK opt_2 now", ["opt_1", "opt_2"]) == "opt_2"

    assert parse_hg02_strict("inspect", ["inspect", "release_0"]) == "inspect"
    assert parse_hg02_strict("ACTION inspect", ["inspect", "release_0"]) == "inspect"
    assert parse_hg02_strict("invalid_move", ["inspect", "release_0"]) == ""


def test_native_play_session_transitions_and_invalid_action() -> None:
    toy_world = {
        "storyworld_title": "Toy World",
        "characters": [{"id": "hero", "bnumber_properties": {"Trust": 0.2}}],
        "spools": [
            {"id": "sp_start", "starts_active": True, "encounters": ["e0", "e_end"]},
        ],
        "encounters": [
            {
                "id": "e0",
                "title": "Opening",
                "earliest_turn": 0,
                "latest_turn": 5,
                "acceptability_script": True,
                "desirability_script": 1.0,
                "text_script": {"pointer_type": "String Constant", "value": "Start scene"},
                "options": [
                    {
                        "id": "opt_good",
                        "visibility_script": True,
                        "text_script": {"pointer_type": "String Constant", "value": "Help"},
                        "reactions": [
                            {
                                "id": "r0",
                                "desirability_script": 1.0,
                                "consequence_id": "wild",
                                "text_script": {"pointer_type": "String Constant", "value": "Helped"},
                                "after_effects": [
                                    {
                                        "effect_type": "Bounded Number Effect",
                                        "Set": {"character": "hero", "keyring": ["Trust"]},
                                        "to": {"pointer_type": "Bounded Number Constant", "value": 0.8},
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            {
                "id": "e_end",
                "title": "Success Ending",
                "earliest_turn": 1,
                "latest_turn": 5,
                "acceptability_script": True,
                "desirability_script": 1.0,
                "text_script": {"pointer_type": "String Constant", "value": "You won"},
                "options": [],
            },
        ],
    }

    s1 = SweepWeaveSession(toy_world, max_turns=5)
    obs = s1.public_observation()
    assert obs["encounter_id"] == "e0"
    assert [o["id"] for o in obs["legal_options"]] == ["opt_good"]
    res = s1.step("opt_good")
    assert res["status"] == "terminal"
    summ = s1.summary()
    assert summ["ending_id"] == "e_end"
    assert summ["native_success"] is True
    assert summ["invalid_actions"] == 0
    assert s1.state[("hero", "Trust")] == 0.8

    s2 = SweepWeaveSession(toy_world, max_turns=5)
    res_bad = s2.step("illegal_opt")
    assert res_bad["status"] == "invalid_action"
    summ_bad = s2.summary()
    assert summ_bad["ending_id"] == "INVALID_ACTION"
    assert summ_bad["native_success"] is False
    assert summ_bad["invalid_actions"] == 1


def test_resume_preserves_recorded_failures(tmp_path: Path) -> None:
    jsonl = tmp_path / "model.jsonl"
    append_jsonl(jsonl, {"cell_key": "k1", "status": "ok"})
    append_jsonl(jsonl, {"cell_key": "k2", "status": "error", "error_type": "TimeoutError"})
    keys = load_existing_cell_keys(jsonl)
    assert keys == {"k1", "k2"}


def test_pairwise_strict_equal_set() -> None:
    cells = {
        "datagoblin_aleph": {
            "c1": {"regraded": {"accepted": True}},
            "c2": {"regraded": {"accepted": False}},
            "c3": {"regraded": {"accepted": True}},
        },
        "basil": {
            "c1": {"regraded": {"accepted": False}},
            "c2": {"regraded": {"accepted": True}},
            "c3": {"regraded": {"accepted": True}},
        },
        "dory": {
            "c1": {"regraded": {"accepted": False}},
            "c2": {"regraded": {"accepted": False}},
        },
        "nanbeige": {
            "c1": {"regraded": {"accepted": True}},
            "c2": {"regraded": {"accepted": True}},
        },
    }
    pw = compute_pairwise(cells, ["c1", "c2"], "accepted")
    ab = next(p for p in pw if p["model_a"] == "datagoblin_aleph" and p["model_b"] == "basil")
    assert ab["shared_encounters"] == 2
    assert ab["wins_a"] == 1 and ab["wins_b"] == 1 and ab["net_a_minus_b"] == 0


def test_public_deliverables_custody_scrub() -> None:
    secret_patterns = [
        re.compile(r"\bhf_[A-Za-z0-9]{12,}"),
        re.compile(r"\bgh[pousr]_[A-Za-z0-9]{12,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{12,}"),
        re.compile(r"C:\\Users\\", re.IGNORECASE),
        re.compile(r"E:\\storyworld-4way-01\\models", re.IGNORECASE),
        re.compile(r"E:\\storyworld-4way-01\\artifacts", re.IGNORECASE),
    ]
    for fname in (
        "frozen_grid_manifest.json",
        "manifest.json",
        "results_summary.json",
        "REPORT.md",
        "authored_repair_table.csv",
        "pairwise_table.csv",
        "native_play_table.csv",
        "hg02_table.csv",
    ):
        fpath = HERE / fname
        if not fpath.is_file():
            continue
        text = fpath.read_text(encoding="utf-8")
        for pat in secret_patterns:
            assert pat.search(text) is None, f"Custody/secret leak pattern {pat.pattern} found in {fname}"
