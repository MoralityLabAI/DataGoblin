import pytest

from datagoblin.training_gym import lsa_wr02 as wr
from datagoblin.training_gym import lsa_wr03b as b


def test_grid_selection():
    trials = {0.: {"descent": 1., "loss_decrease": .5},
              .0625: {"descent": 1., "loss_decrease": .6},
              .125: {"descent": 1.1, "loss_decrease": .4},
              .25: {"descent": .9, "loss_decrease": .7}}
    assert b.choose(trials) == .0625
    trials[0.]["descent"] = 0.
    assert b.choose(trials) == 0.


@pytest.mark.parametrize("family", ["belief", "horn"])
def test_real_cpu_smoke(family, tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / family
    report = b.run(family, "smoke", out)
    assert report["models"] == report["checkpoints"] == 3
    rows = [wr.read(out / f"{arm}-619-2.json") for arm in b.ARMS]
    assert len({r["initial_sha256"] for r in rows}) == 1
    assert len({r["order_sha256"] for r in rows}) == 1
    for row in rows:
        assert row["diagnostics"]["counterfactual_steps"] == 8
    guard = rows[2]["diagnostics"]
    assert guard["directional_sacrifice"] == guard["finite_loss_sacrifice"] == 0
