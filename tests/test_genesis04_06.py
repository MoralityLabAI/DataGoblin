"""Offline tests for staged consolidation and one-round curriculum selection."""
import json
from collections import Counter

import pytest

from Agonist import genesis04 as sleep
from Agonist import genesis06 as curr


def result(obj):
    return {"object": obj, "input_tokens": 100, "output_tokens": 10, "clean": True}


class SleepFake:
    def __init__(self):
        self.snapshots = {}
        self.calls = []

    def fit_phases(self, arm, phases):
        learned = {}
        keys = []
        for i, rows in enumerate(phases):
            for row in rows:
                p = json.loads(row[0]["content"])
                assert p["steps"] == 1 and "next" not in p
                learned[(p["world"], p["start"])] = json.loads(row[1]["content"])["answer"]
            key = f"{arm}:{i}"
            self.snapshots[key] = dict(learned)
            keys.append(key)
        return keys

    def sample(self, key, prompt, effort, cap, snapshot=None):
        self.calls.append(key)
        p = json.loads(prompt)
        current = p["start"]
        for _ in range(p["steps"]):
            if "next" in p:
                current = p["next"][current]
            else:
                current = self.snapshots.get(snapshot, {}).get((p["world"], current))
                if current is None:
                    break
        return result({"answer": current})


def test_sleep_fixture_and_exposure():
    assert sleep.fixture()["worlds"] == 12
    old, new, filler, novel, phases = sleep.curriculum(4)
    assert len(old) == len(new) == 4
    assert len(filler) == len(novel) == 2
    with pytest.raises(ValueError, match="novel"):
        sleep.demonstrations(novel)
    for pair in phases.values():
        assert len(pair[0]) == len(pair[1]) == 24
    assert phases["replay"][1][::2] == phases["filler"][1][::2]
    old_ids = {w["world"] for w in old}
    new_ids = {w["world"] for w in new}
    for row in phases["replay"][1][1::2]:
        assert json.loads(row[0]["content"])["world"] in old_ids
    for row in phases["new_only"][1]:
        assert json.loads(row[0]["content"])["world"] in new_ids


def test_sleep_matrix():
    p = SleepFake()
    r = sleep.run_sleep(p, 4)
    assert r["status"] == "complete"
    assert len(r["records"]) == len(p.calls) == 192
    assert len(p.snapshots) == 6
    for row in r["records"]:
        if row["arm"] == "explicit_map":
            assert row["correct"]
        if row["arm"] != "explicit_map" and row["cohort"] == "novel":
            assert not row["correct"]
        if row["arm"].endswith(":before") and row["cohort"] == "old":
            assert row["correct"]
        if row["arm"] == "replay:after" and row["shared_new"]:
            assert row["correct"]
        if row["arm"] == "filler:after" and row["shared_new"]:
            assert row["correct"]


def test_curriculum_fixture_and_balancing():
    assert curr.fixture()["roots"] == 256
    pool = [curr.task_at("train", family, band, i)
            for family in curr.FAMILIES for band in curr.BANDS[:2] for i in range(8)]
    outcomes = {t["root"]: i % 2 == 0 for i, t in enumerate(pool)}
    for arm in ("failure_first", "success_first", "uniform"):
        selected = curr.select(pool, outcomes, 4, arm)
        assert Counter((t["family"], t["band"]) for t in selected) == {
            (f, b): 4 for f in curr.FAMILIES for b in curr.BANDS[:2]}
        if arm != "uniform":
            assert all(outcomes[t["root"]] == (arm == "success_first") for t in selected)
    with pytest.raises(ValueError, match="reserved"):
        curr.task_at("train", "pointer", "long", 0)


class CurriculumFake:
    def __init__(self, uniform_correct=False):
        self.uniform_correct = uniform_correct
        self.fits = {}
        self.calls = []
        self.tasks = {}
        for split in ("train", "dev"):
            for family in curr.FAMILIES:
                for band in curr.BANDS[:2] if split == "train" else curr.BANDS:
                    for i in range(8):
                        t = curr.task_at(split, family, band, i)
                        self.tasks[t["root"]] = (i, t)

    def fit(self, arm, rows):
        self.fits[arm] = rows
        return arm

    def sample(self, key, prompt, effort, cap, snapshot=None):
        self.calls.append(key)
        i, t = self.tasks[key.rsplit(":", 1)[1]]
        assert json.loads(prompt)["problem"] == t["public"]
        ok = self.uniform_correct or i % 2 == 0 or snapshot is not None
        return result({"answer": t["answer"] + int(not ok)})


def test_curriculum_matrix():
    p = CurriculumFake()
    r = curr.run_curriculum(p)
    assert r["status"] == "complete"
    assert len(r["pool"]) == 32
    assert len(r["records"]) == 96
    assert len(p.calls) == 128
    assert all(len(rows) == 16 for rows in p.fits.values())
    train_roots = {row["root"] for row in r["pool"]}
    assert train_roots.isdisjoint(row["root"] for row in r["records"])
    for arm, roots in r["selections"].items():
        assert len(set(roots)) == 16
        assert set(roots) <= train_roots
        if arm != "uniform":
            labels = {row["root"]: row["correct"] for row in r["pool"]}
            assert all(labels[root] == (arm == "success_first") for root in roots)
    assert {r["band"] for r in r["records"]} == set(curr.BANDS)


def test_uninformative_selection_stops():
    p = CurriculumFake(uniform_correct=True)
    r = curr.run_curriculum(p)
    assert r["status"] == "insufficient_selection_contrast"
    assert not p.fits
    assert len(p.calls) == 32
