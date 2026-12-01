"""Independent checks of prospective evidence, theory validation and transaction integrity."""
import random
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym import taste_criticism as c


@pytest.mark.parametrize('level', (16, 17, 18))
def test_world(level):
    eps = [c.generate('public-criticism-fixture', 'dev', 1, i, level) for i in range(4)]
    assert {e.category for e in eps} == {'core', 'compound', 'constructed', 'heldout_search'}
    ep = eps[0]
    assert ep.public == c.generate('public-criticism-fixture', 'dev', 1, 0, level).public
    assert ep.public['id'] != c.generate('public-criticism-fixture', 'test', 1, 0, level).public['id']
    assert not {'labels', 'target', 'category'} & ep.public.keys()
    record, grade = c.trial(ep)
    assert grade['work_verified'] and grade['spent'] == ep.public['budget']
    assert grade['registered'] == 2
    assert len(record['transcript']) == grade['spent']+3


def test_theory():
    code = [2, [0, 0], [0, 2], [1, 2, [0, 4], [0, 3]]]
    mask, bits = c.compile_theory(code, 5)
    for row in range(32):
        x, y, z = [(row >> i)&1 for i in range(3)]
        assert (mask >> row)&1 == ((z^(1-y)) if x else y)
    assert bits > 0
    for bad in ([0, True], [0, 10], [3, 2, [0, 1]], [1, 3, [0, 0], [0, 2]]):
        with pytest.raises(ValueError):
            c.compile_theory(bad, 5)


def test_registration_and_lr():
    ep = c.generate('public-criticism-fixture', 'dev', 2, 0)
    s = c.Session(ep)
    req = c.reference(s.observation(), 'criticism', random.Random(0))
    bad = deepcopy(req)
    bad['registration']['prospective_lr'] = '10/1'
    with pytest.raises(ValueError):
        s.submit(bad)
    assert s.observation()['theories'] == []
    s.submit(req)
    obs = s.observation()
    assert obs['theories'][0]['prospective_lr'] == '1/1'
    model = c.Model(obs)
    query = c.reference(obs, 'criticism', random.Random(0))
    row = query['row']
    y = ep.labels[row]
    parts, _ = model.prediction(row)
    den = parts[0] if y else 1-parts[0]
    expected = (parts[1] if y else 1-parts[1])/den
    bad = deepcopy(query)
    bad['receipt']['alarm'] = not bad['receipt']['alarm']
    with pytest.raises(ValueError):
        s.submit(bad)
    assert s.observation() == obs
    s.submit(query)
    after = s.observation()
    assert Fraction(after['theories'][0]['prospective_lr']) == expected
    assert Fraction(after['criticism_e'][0]) == Fraction(1, 2)/den
    with pytest.raises(ValueError):
        s.submit(query)
    assert after == s.observation()


@pytest.mark.parametrize('arm', c.ARMS)
def test_arms(arm):
    ep = c.generate('public-criticism-fixture', 'dev', 3, 0)
    _, grade = c.trial(ep, arm)
    assert grade['spent'] == ep.public['budget']
    assert 0 <= grade['brier'] <= 1
    assert 0 <= grade['coverage'] <= 1
    if arm in ('base', 'base_selective'):
        assert grade['registered'] == 0
    if arm not in ('selective', 'base_selective'):
        assert grade['coverage'] == 1
        assert grade['selective_loss'] == grade['brier']


def test_critic_factors_and_adoption():
    ep = c.generate("public-criticism-fixture", "dev", 1, 1)
    s = c.Session(ep)
    before = s.observation()
    m = c.Model(before)
    row = before["query_rows"][0]
    base = m.prediction(row)[0][0]
    search = m.search_probability(row)
    req = {"kind": "query", "row": row, "forecast": c.Q(base), "receipt": m.receipt()}
    label = s.submit(req)["label"]
    den = base if label else 1-base
    assert Fraction(s.observation()["criticism_e"][3]) == (search if label else 1-search)/den
    while s.observation()["remaining_budget"]:
        s.submit(c.reference(s.observation(), "base", random.Random(0)))
    final = c.reference(s.observation(), "base", random.Random(0))
    bad = deepcopy(final)
    bad["forecasts"][0] = "0/1"
    with pytest.raises(ValueError):
        s.submit(bad)
    assert s.submit(final)["valid"]
    with pytest.raises(ValueError):
        s.submit(final)


def test_live_and_labels(tmp_path, monkeypatch):
    import io
    import json

    from datagoblin.training_gym.taste_criticism_cli import main, serve

    ep = c.generate("public-stdio-fixture", "dev", 1, 0)
    rec, expected = c.trial(ep, "gated")
    source = io.StringIO("".join(json.dumps(x["request"])+"\n" for x in rec["transcript"]))
    sink, out = io.StringIO(), io.StringIO()
    serve(ep, out, source, sink)
    assert json.loads(out.getvalue())["grade"] == expected
    responses = [json.loads(x) for x in sink.getvalue().splitlines()]
    assert responses[-1] == {"accepted": True, "done": True}
    assert not any("grade" in x for x in responses)
    monkeypatch.setenv("DG_TASTE_ROOT", "public-label-fixture")
    labels = tmp_path / "labels.jsonl"
    main(["labels", "--split", "train", "--difficulty", "16", "--output", str(labels)])
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    assert len(rows) == 12
    assert all("grade" not in r for r in rows)
    with pytest.raises(SystemExit):
        main(["labels", "--split", "test", "--output", str(tmp_path / "bad.jsonl")])
