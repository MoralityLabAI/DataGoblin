"""Offline checks with invented prose and test-only scoring coefficients."""

import pytest

from datagoblin.hillclimb.passage import WIDTH, choose, lead, spans

MODEL = {"weights": [0] * 12 + [1, 0, 0], "threshold": 0.5}
PAGE = {
    "title": "Moon Pool",
    "content": "# Moon Pool\nThere was an exhibit.\nMoon Pool is a 1988 film directed by Anne Miles.",
}


@pytest.mark.parametrize("q", ['Who directed the film "Moon Pool"?', 'What year is the movie "Moon Pool" from?'])
def test_select(q):
    answer = choose(MODEL, q, [dict(PAGE, title="Blue Lake"), PAGE])
    assert answer == "[Moon_Pool:article] Moon Pool is a 1988 film directed by Anne Miles."
    assert lead([PAGE]) == "[Moon_Pool:article] There was an exhibit."


def test_no_oracle():
    assert choose(MODEL, 'Who directed "Red Sun"?', [PAGE]) == ""
    assert choose(MODEL, 'Who directed "Moon Pool" and "Blue Lake"?', [PAGE]) == ""
    assert (
        choose(
            MODEL,
            'Who directed "Moon Pool"?',
            [dict(PAGE, content="The sequel to Moon Pool was directed by June King.")],
        )
        == ""
    )


def test_local_windows():
    text = "Unrelated material. " * 28 + "Ari Clover was born in 1911."
    parts = list(spans(text, "born_year"))
    assert all(len(s) <= WIDTH and s in text for s in parts)
    assert parts[-1] == "Ari Clover was born in 1911."


def test_page_budget():
    with pytest.raises(ValueError):
        choose(MODEL, 'Who directed "Moon Pool"?', [PAGE] * 4)
    with pytest.raises(ValueError):
        lead([PAGE] * 4)
