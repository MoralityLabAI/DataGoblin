import copy

import pytest

from datagoblin.training_gym import lsa_wr03 as w
from datagoblin.training_gym import lsa_wr03_adamw_audit as a
from datagoblin.training_gym import lsa_wr02 as wr


def test_audit_restores_optimizer_and_parameters():
    torch = pytest.importorskip("torch")
    from datagoblin.training_gym.lsa_wr01_model import ScheduledTransformer

    torch.set_num_threads(1)
    source = wr.read(wr.ROOT/"reports/lsa_wr01/round1/belief_frozen.json")
    model = ScheduledTransformer(source["proposal"]["architecture"])
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    rows = [x for x in w.fresh_data("smoke")["train"] if x["trace"]][:8]
    _, g, h, *stats = w.raw_gradients(model, rows)
    a.apply(model, opt, g, h, .25)
    _, g, h, *stats = w.raw_gradients(model, rows)
    params = copy.deepcopy(model.state_dict())
    state = copy.deepcopy(opt.state_dict())
    result = a.audit(model, opt, rows, g, h, stats, 25)
    assert set(result["trials"]) == set(a.TRIALS)
    assert result["trials"]["budgeted"]["raw_descent_fraction"] >= .9-1e-9
    assert all(torch.equal(v, params[k]) for k, v in model.state_dict().items())
    restored = opt.state_dict()
    assert restored["param_groups"] == state["param_groups"]
    for k, values in state["state"].items():
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(restored["state"][k][name], value)
            else:
                assert restored["state"][k][name] == value
    if result["terminal_reference_positive"]:
        assert result["trials"]["terminal"]["actual_fraction_of_terminal"] == 1.
