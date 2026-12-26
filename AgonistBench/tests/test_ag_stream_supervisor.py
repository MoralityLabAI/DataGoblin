"""Unit tests for AGONIST-08 streaming supervisor NPU RAM budget, Inky parsing & pocketTl0n digest."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = BENCH_ROOT / "scripts"
for p in (str(BENCH_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ag_stream_supervisor as sup  # noqa: E402

from agonist_bench.pockettl0n_digest import (  # noqa: E402
    PocketTl0nDigestCache,
    query_pockettl0n_digest,
    resolve_current_targets,
)


def test_npu_ram_budget_reserves_8gb_os_buffer_and_filters_models() -> None:
    digest = {
        "npu_os_buffer_mib": 8192,
        "npu_runtime_overhead_factor": 2.0,
        "local_npu_models": [
            {"name": "basil-1b-npu", "disk_gib": 0.67, "role": "controller"},
            {"name": "dory-1.0-4b-npu", "disk_gib": 2.47, "role": "teacher"},
            {"name": "qwen3-embedding-8b-npu", "disk_gib": 4.67, "role": "embed"},
        ],
    }
    res = sup.compute_npu_ram_budget({"ram_free_mib": 16896}, digest)
    assert res["os_buffer_mib"] == 8192
    assert res["npu_ram_budget_mib"] == 8704
    assert res["npu_ram_budget_gib"] == 8.5
    assert [m["name"] for m in res["fitting_npu_models"]] == ["basil-1b-npu", "dory-1.0-4b-npu"]
    assert [m["name"] for m in res["over_budget_npu_models"]] == ["qwen3-embedding-8b-npu"]
    assert "--enforce-ram 8G" in res["vramorama_npu_guard_hint"]


def test_npu_ram_budget_handles_low_or_missing_ram_safely() -> None:
    digest = {
        "npu_os_buffer_mib": 8192,
        "npu_runtime_overhead_factor": 2.0,
        "local_npu_models": [{"name": "basil-1b-npu", "disk_gib": 0.67}],
    }
    low = sup.compute_npu_ram_budget({"ram_free_mib": 4096}, digest)
    assert low["npu_ram_budget_mib"] == 0
    assert low["fitting_npu_models"] == []
    assert len(low["over_budget_npu_models"]) == 1
    assert low["vramorama_npu_guard_hint"] is None

    miss = sup.compute_npu_ram_budget({"ram_free_mib": None}, digest)
    assert miss["npu_ram_budget_mib"] is None
    assert miss["fitting_npu_models"] == []
    assert miss["vramorama_npu_guard_hint"] is None


def test_parse_inky_json_handles_raw_fenced_and_invalid() -> None:
    obj, ok = sup.parse_inky_json('{"decision":"DISPATCH","abstention_or_alert":null}')
    assert ok and obj == {"decision": "DISPATCH", "abstention_or_alert": None}

    fenced, ok2 = sup.parse_inky_json('<think>plan</think>\n```json\n{"decision":"IDLE"}\n```')
    assert ok2 and fenced == {"decision": "IDLE"}

    bad, ok3 = sup.parse_inky_json("not valid json")
    assert not ok3 and bad is None


def test_pause_resume_inky_instruction_toggle() -> None:
    assert sup._update_inky_pause([{"instruction": {"target": "inky_director", "action": "pause_inky"}}], False)
    assert not sup._update_inky_pause([{"instruction": {"target": "all", "action": "resume_inky"}}], True)
    assert sup._update_inky_pause([{"instruction": {"target": "other", "action": "resume_inky"}}], True)


def _make_synth_ptl02_db(path: Path, *, with_lineage: bool = True) -> None:
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.execute("CREATE TABLE metadata (key TEXT, value TEXT)")
    cur.executemany(
        "INSERT INTO metadata VALUES (?, ?)",
        [
            ("schema_version", "ptl-02-v1"),
            ("snapshot", "abc123"),
            ("repos_count", "2"),
            ("unique_bonsai_tokens", "12345"),
            ("claims_count", "5"),
            ("edges_count", "2"),
        ],
    )
    cur.execute("CREATE TABLE claims (repo TEXT, claim_type TEXT, status TEXT, statement TEXT)")
    cur.executemany(
        "INSERT INTO claims VALUES (?, ?, ?, ?)",
        [
            ("LudoJinn", "proposed_experiment", "active", "SECRET_NOISY_PROSE_SHOULD_NOT_LEAK"),
            ("LudoJinn", "empirical_finding", "disputed", "NOISY_HEADER"),
            ("LudoJinn", "hardware_measurement", "active", "hw"),
            ("DataGoblin", "empirical_finding", "falsified", "bad"),
            ("DataGoblin", "conjecture", "active", "conj"),
        ],
    )
    cur.execute("CREATE TABLE edges (repo TEXT, edge_type TEXT)")
    cur.executemany(
        "INSERT INTO edges VALUES (?, ?)",
        [
            ("LudoJinn", "contradicts"),
            ("LudoJinn", "benchmarks"),
            ("DataGoblin", "supersedes"),
        ],
    )
    if with_lineage:
        cur.execute(
            "CREATE TABLE revision_lineage "
            "(repo TEXT, source TEXT, revision TEXT, commit_sha TEXT, "
            "content_sha256 TEXT, is_current INT, recorded_at INT)"
        )
        cur.executemany(
            "INSERT INTO revision_lineage VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("LudoJinn", "paper/v2.md", "r2", "deadbeef", "sha_v2", 1, 200),
                ("LudoJinn", "paper/v1.md", "r1", "oldbeef", "sha_v1", 0, 100),
            ],
        )
    con.commit()
    con.close()


def test_pockettl0n_digest_structured_counts_cache_and_targets(tmp_path: Path) -> None:
    db = tmp_path / "ptl02.db"
    _make_synth_ptl02_db(db, with_lineage=True)
    tracked = {
        "LudoJinn": {"cluster": "storyworld_and_games", "lanes": ["storyworld_rollouts"]},
        "DataGoblin": {"cluster": "agonist_and_evalmath", "lanes": ["post_train_judgments"]},
    }
    cache = PocketTl0nDigestCache(db)
    s1 = cache.get(tracked)
    s2 = cache.get(tracked)
    assert s1 is s2  # mtime/size cache hit returns identical object
    assert s1["db_available"] is True
    assert s1["metadata"]["unique_bonsai_tokens"] == 12345
    assert "SECRET_NOISY_PROSE_SHOULD_NOT_LEAK" not in str(s1)
    assert s1["repos"][0]["repo"] == "LudoJinn"
    assert s1["repos"][0]["prop_exp"] == 1
    assert s1["repos"][0]["disputed"] == 1
    assert s1["repos"][0]["contradicts"] == 1
    assert s1["repos"][0]["benchmarks"] == 1
    assert s1["repos"][0]["current_files"] == 1
    assert s1["repos"][0]["tension_score"] == 3
    assert s1["cluster_totals"]["agonist_and_evalmath"]["falsified"] == 1
    assert s1["cluster_totals"]["agonist_and_evalmath"]["supersedes"] == 1

    targets = resolve_current_targets(db, "LudoJinn", limit=5)
    assert targets == [
        {"source": "paper/v2.md", "revision": "r2", "commit_sha": "deadbeef", "content_sha256": "sha_v2"}
    ]


def test_pockettl0n_digest_missing_db_and_no_lineage_table(tmp_path: Path) -> None:
    missing = query_pockettl0n_digest(tmp_path / "nope.db")
    assert missing["db_available"] is False
    assert missing["repos"] == []

    db_no_rev = tmp_path / "no_rev.db"
    _make_synth_ptl02_db(db_no_rev, with_lineage=False)
    snap = query_pockettl0n_digest(db_no_rev, {"LudoJinn": {"cluster": "g", "lanes": []}})
    assert snap["db_available"] is True
    assert snap["repos"][0]["current_files"] is None
    assert resolve_current_targets(db_no_rev, "LudoJinn") == []
