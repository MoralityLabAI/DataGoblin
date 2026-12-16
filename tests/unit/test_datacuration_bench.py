from __future__ import annotations

import json
from pathlib import Path

from datagoblin.datacuration_bench import (
    FAMILIES,
    BenchTask,
    build_benchmark_pack,
    grade_prediction,
    paired_comparison,
    render_prompt,
    summarize_rows,
)
from datagoblin.datacuration_bench.skill_runner import run_skill_qualification

ROOT = Path(__file__).resolve().parents[2]


def test_pack_is_deterministic_disjoint_and_covers_all_six_families() -> None:
    p1 = build_benchmark_pack(train_per_family=4, dev_per_family=2, ood_per_family=2, retention_count=4)
    p2 = build_benchmark_pack(train_per_family=4, dev_per_family=2, ood_per_family=2, retention_count=4)
    assert p1["pack_sha256"] == p2["pack_sha256"]
    for split, expected in (("train", 24), ("dev", 12), ("ood", 12), ("retention", 4)):
        assert len(p1["splits"][split]) == expected
    dev_fams = {r["family"] for r in p1["splits"]["dev"]}
    assert dev_fams == set(FAMILIES)


def test_grading_detects_think_blocks_exact_match_and_false_admit() -> None:
    pack = build_benchmark_pack(train_per_family=2, dev_per_family=2, ood_per_family=2, retention_count=2)
    rej_task = next(
        BenchTask.from_dict(r) for r in pack["splits"]["dev"] if r["gold_disposition"] == "rejected"
    )
    prompt = render_prompt(rej_task)
    assert "DataGoblin `/data-curation`" in prompt

    good_json = json.dumps({"disposition": rej_task.gold_disposition, "reasons": list(rej_task.gold_reasons)})
    good = f"<think>Check every rule carefully.</think>\n```json\n{good_json}\n```"
    g_ok = grade_prediction(rej_task, good)
    assert g_ok["exact_match"] is True and g_ok["false_admit"] is False and g_ok["reason_f1"] == 1.0

    bad = '<think>looks fine</think>\n{"disposition": "admitted", "reasons": []}'
    g_bad = grade_prediction(rej_task, bad)
    assert g_bad["exact_match"] is False and g_bad["false_admit"] is True

    ret_task = BenchTask.from_dict(pack["splits"]["retention"][0])
    ret_ok = grade_prediction(ret_task, f"<think>expand</think>\nANSWER: {ret_task.gold_answer_str}")
    assert ret_ok["exact_match"] is True
    assert grade_prediction(ret_task, "ANSWER: -999999")["exact_match"] is False

    summary = summarize_rows([g_ok, g_bad])
    assert summary["exact_match"] == 0.5 and summary["false_admit_count"] == 1
    cmp = paired_comparison([g_ok], [g_bad])
    assert cmp["wins"] == 1 and cmp["losses"] == 0


def test_end_to_end_skill_qualification_passes_all_gates(tmp_path: Path) -> None:
    receipt = run_skill_qualification(
        tmp_path / "qual",
        skills_dir=ROOT / "gdk" / "skills",
        train_per_family=6,
        dev_per_family=6,
        ood_per_family=6,
    )
    assert all(receipt["gates"].values()), receipt["gates"]
    assert receipt["anti_saturation_random_legal"]["dev"] < 0.20
    assert receipt["anti_saturation_random_legal"]["ood"] < 0.20
    assert receipt["oracle_self_check"]["dev"] == 1.0
    assert receipt["oracle_self_check"]["ood"] == 1.0
    assert receipt["oracle_self_check"]["retention"] == 1.0
