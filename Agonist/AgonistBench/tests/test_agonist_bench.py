"""Offline assertions: fixtures give no model performance evidence."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from unittest.mock import patch

import pytest
from agonist_bench.core import graph_signature, make_roots, parse_final, score
from agonist_bench.report import compare
from agonist_bench.worker import Limits, Meter, ask, fixture_artifact, reserve_run


def final(artifact):
    return json.dumps({"stop": True, "artifact": artifact})


def test_split_projects_disjoint_and_confirmation_private():
    train, dev, confirm = (
        make_roots(split, 2, "operator-fixture-seed")
        for split in ("train", "dev", "confirm")
    )
    sets = [{r.project for r in roots} for roots in (train, dev, confirm)]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]
    assert len({r.id for r in train + dev + confirm}) == len(train + dev + confirm)
    with pytest.raises(ValueError, match="private seed"):
        make_roots("confirm", 2, "public-smoke")


@pytest.mark.parametrize("family", ["evidence", "world_pair", "novel_graphs", "allocation"])
def test_fixture_good_and_explicit_stop_required(family):
    root = next(r for r in make_roots("dev", 1, "fixture") if r.family == family)
    artifact = fixture_artifact(root)
    assert score(root, final(artifact)).fraction == 1
    assert score(root, json.dumps(artifact)).fraction == 0


def test_evidence_rejects_newer_wrong_project_and_duplicate_keys():
    root = make_roots("dev", 1, "fixture")[0]
    wrong = max(root.public["records"], key=lambda r: r["turn"])
    assert score(root, final({k: wrong[k] for k in ("id", "turn", "units")})).fraction == 0
    assert parse_final('{"stop":false,"stop":true,"artifact":{}}') is None


def test_graph_novelty_is_topological_not_a_label_hash():
    root = next(r for r in make_roots("dev", 1, "fixture") if r.family == "novel_graphs")
    example = fixture_artifact(root)["graphs"][0]
    relabel = [[5 - x for x in edge] for edge in reversed(example)]
    assert graph_signature(example) == graph_signature(relabel)
    assert score(root, final({"graphs": [example, relabel]})).accepted == 1
    assert score(root, final({"graphs": root.public["blocked_graphs"]})).accepted == 0
    assert graph_signature([[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 5]]) is None


def test_schedule_bad_shape_and_infeasible_result_have_no_credit():
    root = next(r for r in make_roots("dev", 1, "fixture") if r.family == "allocation")
    for jobs in ([[0]], [True], [0, 0], [123456]):
        assert score(root, final({"jobs": jobs})).accepted == 0


def test_budget_denies_before_worker_and_fixture_records_no_actual_tokens():
    root = make_roots("dev", 1, "fixture")[0]
    meter, limits = Meter(), Limits(calls=1)
    assert ask(root, "delegate", meter, limits)["status"] == "fixture"
    assert ask(root, "retry", meter, limits)["status"] == "budget_exhausted"
    assert (meter.calls, meter.reported_calls, meter.reported_tokens) == (1, 0, 0)


def test_live_disabled_and_run_budget_atomic(tmp_path):
    root = make_roots("dev", 1, "fixture")[0]
    with patch.dict("os.environ", {"AGONIST_LOCAL_WORKER": ""}), pytest.raises(RuntimeError):
        ask(root, "delegate", Meter(), Limits(), "local")
    ledger = str(tmp_path / "budget.sqlite")
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: reserve_run(ledger, "smoke", 10, 6, 30), range(12)))
    assert sum(results) == 3
    assert reserve_run(ledger, "smoke", 1, 12, 300) is False


def test_compare_uses_paired_roots_and_does_not_turn_missing_gpu_into_zero():
    root = make_roots("dev", 1, "fixture")[0]
    result = asdict(score(root, final(fixture_artifact(root))))
    row = dict(root=root.id, project=root.project, family=root.family, fraction=1.0, total_tokens=1024, **result)
    report = compare([row], [{**row, "fraction": 0}])
    assert report["delta_project_mean"] == 1
    assert report["candidate_cost"]["gpu_ms"] is None
    with pytest.raises(ValueError, match="identical"):
        compare([row], [{**row, "root": "different"}])


def test_local_receipts_are_bounded_and_budget_is_not_refunded_on_error(tmp_path):
    root = make_roots("dev", 1, "fixture")[0]
    values = {
        "AGONIST_LOCAL_WORKER": "approved", "AGONIST_WORKER_PORT": "8080",
        "AGONIST_WORKER_MODEL": "test", "AGONIST_RUN_ID": "worker-test",
        "AGONIST_LEDGER": str(tmp_path / "budget.sqlite"), "AGONIST_RUN_CALLS": "2",
        "AGONIST_RUN_RESERVED_TOKENS": "4096",
    }
    meter = Meter()
    with patch.dict("os.environ", values), patch("agonist_bench.worker._local_completion") as submit:
        submit.side_effect = [("{}", 201), TimeoutError]
        assert ask(root, "delegate", meter, Limits(), "local") == {"status": "ok", "artifact_text": "{}"}
        assert ask(root, "revise", meter, Limits(), "local")["status"] == "worker_infra_error"
        assert ask(root, "retry", meter, Limits(), "local")["status"] == "run_budget_exhausted"
        assert submit.call_count == 2
    assert (meter.calls, meter.reported_tokens, meter.errors, meter.reserved_tokens) == (2, 201, 1, 4096)
