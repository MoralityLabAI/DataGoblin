import pytest

torch = pytest.importorskip('torch')

from Agonist import pkm01, pkm_route  # noqa: E402


def test_world_exact_and_split():
    train, test = pkm01.world(11)
    facts = {(int(x), int(a)): int(mid) for x, a, b, y, mid in train if b == 0}
    assert len(facts) == 448
    assert set(map(tuple, train[:, 1:3].tolist())).isdisjoint(map(tuple, test[:, 1:3].tolist()))
    for x, a, b, y, mid in torch.cat([train, test]).tolist():
        assert mid == facts[x, a]
        assert y == (facts[mid, b] if b else mid)
    assert torch.equal(train, pkm01.world(11)[0])


def test_product_topk_matches_exhaustive():
    torch.manual_seed(9)
    mem = pkm01.Memory('pkm', 16, 8, 4)
    h = torch.randn(7, 16)
    x = torch.zeros(7, dtype=torch.long)
    _, ids, _ = mem(h, x, x)
    q, r = mem.query(h).chunk(2, dim=-1)
    exhaustive = ((q @ mem.left.T)[:, :, None] + (r @ mem.right.T)[:, None, :]).flatten(1)
    assert torch.allclose(exhaustive.gather(1, ids), exhaustive.topk(4).values)


@pytest.mark.parametrize('arm', pkm01.ARMS)
def test_gradient_and_shape(arm):
    model = pkm01.Model(arm, 16, 8, 4, 2, 'ordered')
    train, _ = pkm01.world(19)
    logits, trace, mid = model(train[:8, :3])
    assert logits.shape == mid.shape == (8, 64)
    assert len(trace) == 2
    (logits.square().mean() + mid.square().mean()).backward()
    assert model.output.weight.grad is not None
    assert torch.isfinite(logits).all()


def test_shuffled_addresses_bijective():
    model = pkm_route.Hop('shuffled_aux', seed=11)
    assert sorted(model.permutation.tolist()) == list(range(512))
    x, r = torch.arange(64), torch.arange(64) % 8
    _, _, ids, target = model(x, r)
    assert ids.shape == (64, 4)
    assert torch.equal(target, model.permutation[x * 8 + r])


def test_separable_address_shuffle():
    model = pkm_route.Hop('separable_aux', seed=11)
    table = model.permutation.reshape(64, 8)
    assert sorted(table.flatten().tolist()) == list(range(512))
    assert torch.equal(table // 8, (table[:, :1] // 8).expand_as(table))
    assert torch.equal(table % 8, (table[:1, :] % 8).expand_as(table))


@pytest.mark.parametrize('arm', pkm_route.TOPOLOGY)
def test_topology_gradient(arm):
    model = pkm_route.Hop(arm, seed=11)
    x, r = torch.arange(16), torch.arange(16) % 8
    logits, routing, ids, target = model(x, r)
    (logits.square().mean() + routing).backward()
    assert logits.shape == (16, 64)
    assert ids.shape == (16, 4)
    assert target.shape == (16,)
    assert torch.isfinite(routing)
    assert model.left.grad is not None
