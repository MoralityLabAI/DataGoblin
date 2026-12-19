import math
import random

import pytest

from datagoblin.training_gym import lsa_wr03 as w
from datagoblin.training_gym import lsa_wr02 as wr


def test_gradient_budget_geometry():
    rng = random.Random(137)
    for _ in range(1000):
        m2 = 10**rng.uniform(-4, 4)
        a2 = 10**rng.uniform(-4, 4)
        dot = rng.uniform(-1, 1)*math.sqrt(m2*a2)
        lam = w.effective_weight(m2, a2, dot)
        assert 0 <= lam <= w.MAX_WEIGHT
        assert m2 + lam*dot >= w.ETA*m2 - 1e-10
        assert lam*math.sqrt(a2) <= w.RATIO_CAP*math.sqrt(m2) + 1e-10
    assert w.effective_weight(0, 1, 0) == 0
    assert w.effective_weight(1, 0, 0) == 0
    with pytest.raises(ValueError):
        w.effective_weight(1, 1, float("nan"))


def test_delay_boundary():
    assert w.weight_for("delayed", 100, (1, 1, 0)) == 0
    assert w.weight_for("delayed", 101, (1, 1, 0)) == .25


def test_objective_equivalence():
    torch = pytest.importorskip("torch")
    from datagoblin.training_gym.lsa_wr01_model import ScheduledTransformer, objective

    torch.set_num_threads(1)
    source = wr.read(wr.ROOT / "reports/lsa_wr01/round1/belief_frozen.json")
    model = ScheduledTransformer(source["proposal"]["architecture"])
    rows = [r for r in w.fresh_data("smoke")["train"] if r["trace"]][:8]
    main, aux = w.split_losses(model, rows)
    assert aux is not None
    recipe = {**wr.baseline_recipe(), "trace_weight": "1/4"}
    ref = objective(model, rows, recipe)
    torch.testing.assert_close(main+.25*aux, ref)
    params, g, h, *_ = w.raw_gradients(model, rows)
    ref_grads = torch.autograd.grad(ref, params, allow_unused=True)
    for a, b, c in zip(g, h, ref_grads):
        merged = ((a if a is not None else 0) + .25*b) if b is not None else a
        if c is None:
            assert merged is None
        else:
            torch.testing.assert_close(merged, c, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("family", w.FAMILIES)
def test_real_cpu_smoke(family, tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / family
    report = w.run(family, "smoke", out)
    assert report["models"] == 4
    assert report["checkpoints"] == report["expected_checkpoints"] == 4
    rows = [wr.read(out / f"{arm}-601-2.json") for arm in w.ARMS]
    assert len({r["initial_sha256"] for r in rows}) == 1
    assert len({r["order_sha256"] for r in rows}) == 1
    assert rows[3]["gradient_diagnostics"]["below_eta_steps"] == 0
    assert rows[0]["ood"] == rows[2]["ood"]
