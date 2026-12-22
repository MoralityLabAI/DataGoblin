"""Unit tests for Hold-C deliverables: smoke test 18, frozen retrieval baseline, and 96-tx expansion."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

from datagoblin.annotation_layer.frozen_retrieval_baseline import evaluate_frozen_baseline
from datagoblin.annotation_layer.meta_expand import build_hold_c_bundle


def test_hold_c_bundle_and_baseline(tmp_path: Path) -> None:
    pub = Path("papers/pretraining/annotation_layer")
    if not (pub / "meta_examples_dg.jsonl").is_file():
        return

    res = build_hold_c_bundle(
        meta_v1_path=pub / "meta_examples_dg.jsonl",
        packed_shards_path=pub / "packed_shards.json",
        transitions_path=pub / "checkpoint_transitions.json",
        out_dir=tmp_path,
    )
    assert res["smoke_test_18_count"] == 18
    assert res["expanded_96tx_count"] == 96
    assert res["unique_projects"] >= 10
    assert res["frozen_retrieval_baseline"]["dev"]["frozen_dg_plus_retrieval_acc"] >= 0.8
    assert res["frozen_retrieval_baseline"]["sealed_eval"]["frozen_dg_plus_retrieval_acc"] >= 0.8

    # Verify strict JSON Schema & disjoint splits on generated expanded file
    schema = json.loads((pub / "schemas" / "meta_example.schema.json").read_text(encoding="utf-8"))
    exp_rows = [
        json.loads(ln)
        for ln in (tmp_path / "meta_examples_expanded_96tx.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(exp_rows) == 96
    proj_splits: dict[str, set[str]] = {}
    for r in exp_rows:
        jsonschema.validate(r, schema)
        proj_splits.setdefault(r["project_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in proj_splits.values())

    rep = evaluate_frozen_baseline(
        meta_examples_path=pub / "meta_examples_dg.jsonl",
        packed_shards_path=pub / "packed_shards.json",
        transitions_path=pub / "checkpoint_transitions.json",
    )
    assert rep["training_compute_spent"].startswith("NONE")
    assert rep["retrieval_corpus_size"] == 199
