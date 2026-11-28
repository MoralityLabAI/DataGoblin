from __future__ import annotations

import itertools

import pytest

from datagoblin.training_gym.horn_gate_01 import (
    FAMILIES,
    bag_key,
    certify_pair,
    forward,
    kernel_source,
    pair,
    replay_first,
    split_pack,
)


@pytest.mark.parametrize("family,depth", itertools.product(FAMILIES, range(2, 13)))
def test_exact_pair(family, depth):
    rows = pair(family, depth, 137)
    assert certify_pair(rows)
    assert bag_key(rows[0]["public"]) == bag_key(rows[1]["public"])
    assert {r["gold"]["target"] for r in rows} == {0, 1}
    for r in rows:
        p, g = r["public"], r["gold"]
        assert g["height"][p["candidate_nodes"][g["target"]]] == depth
        assert g["height"][p["candidate_nodes"][1-g["target"]]] is None
        assert g["proof_cost"] == (depth if family == "unary" else 2*depth) + 2
        assert replay_first(r, g["target"], g["proof_cost"])["closed"]
        assert not replay_first(r, 1-g["target"], g["proof_cost"])["closed"]
        full = replay_first(r, 1-g["target"], g["proof_cost"] + depth + 1)
        assert full["closed"]
        assert full["failed_applications"] == depth + 1
        assert full["attempted_applications"] == g["proof_cost"] + depth + 1
        heights, _ = forward(p["n"], p["rules"])
        assert heights == g["height"]
    source, names = kernel_source(rows)
    assert len(names) == 4
    assert "sorry" not in source
    assert "axiom " not in source


def test_partition():
    pack = split_pack(50, 40, 137)
    assert len(pack["train"]) == 100
    assert len(pack["dev"]) == len(pack["ood"]) == 80
    assert max(r["depth"] for r in pack["train"]) == 6
    assert min(r["depth"] for r in pack["ood"]) == 7
    assert len({r["id"] for rows in pack.values() for r in rows}) == 260


def test_neural_contract():
    torch = pytest.importorskip("torch")
    from datagoblin.training_gym.horn_gate_01_model import (
        ARMS,
        infer,
        make_model,
        public_tensors,
        targets,
        training_loss,
    )

    torch.set_num_threads(1)
    rows = pair("guarded", 5, 137) + pair("unary", 4, 163)
    x = public_tensors(rows)
    y, h = targets(rows)
    for arm in ARMS:
        model = make_model(arm, 32)
        loss, _ = training_loss(model, arm, x, y, h)
        assert torch.isfinite(loss)
        loss.backward()
        model.eval()
        with torch.no_grad():
            scores, _ = infer(model, arm, x, 1)
        assert tuple(scores.shape) == (4, 2)
        if arm == "legacy_bag" or arm.startswith("local_"):
            assert torch.equal(scores[::2], scores[1::2])
