"""Exact delayed-cue fixture and cheap full-history control contracts."""

import pytest

pytest.importorskip("torch")

from Agonist.cpu_runner import fg_x5_carry as c


def test_first_branch_local_collision():
    a, b = c.make_prompt(0, [64]*4), c.make_prompt(1, [65]*4)
    h0, h1 = [*a, c.COMMON[-1]], [*b, c.COMMON[-1]]
    assert h0[-8:] == h1[-8:]
    assert c.continuation(0, 24)[1] != c.continuation(1, 24)[1]
    assert c.cue(h0) != c.cue(h1)


def test_disjoint_balanced_roots_and_cue_control():
    rows = c.panel()
    assert len({tuple(r["ids"]) for r in rows}) == len(rows)
    for split in ("fit", "cal", "test"):
        group = [r for r in rows if r["split"] == split]
        assert sum(r["bit"] for r in group)*2 == len(group)
    records = [(r["ids"], c.continuation(r["bit"], 24)) for r in rows if r["split"] == "fit"]
    table = c.fit_cue_paths(records)
    for r in rows:
        if r["split"] == "test":
            history = [*r["ids"], c.COMMON[-1]]
            assert c.cue_draft(table, history, 8) == c.answer(r["bit"])
            assert c.cue_draft(table, history[:-1], 8) == []
