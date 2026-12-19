import pytest
from gym import Machine, Session, suite

TEACHER = {'T': [[0, 1], [1, 0]], 'Y': [0, 1], 'start': 0}


def test_conformance_requires_worker_evidence():
    session = Session(TEACHER, 2, alphabet=2)
    proof = {'type': 'conformance', 'hyp': TEACHER}
    assert not session.submit(proof).verified
    for w in suite(Machine.parse(TEACHER, 2, 2), 2, 2):
        session.query(w)
    result = session.submit(proof)
    assert result.verified
    with pytest.raises(ValueError, match='closed'):
        session.query([])


def test_cover_ignores_claimed_labels():
    session = Session(TEACHER, 2, alphabet=2)
    proof = {'type': 'cover', 'representatives': [[], [1]], 'suffixes': [[]], 'evidence': 'invented'}
    assert not session.submit(proof).verified
    for w in [[], [1], [0], [1, 0], [1, 1]]:
        session.query(w)
    assert session.submit(proof).verified


def test_wrong_policy_and_budget():
    session = Session(TEACHER, 2, alphabet=2, budget=1)
    assert session.query([]) == 0
    assert session.query([]) == 0
    with pytest.raises(ValueError, match='budget'):
        session.query([1])
    assert not session.submit({'type': 'conformance', 'hyp': {'T': [[0, 0]], 'Y': [0], 'start': 0}}).verified
    assert not session.abstain().verified


def test_state_bound_and_malformed():
    with pytest.raises(ValueError):
        Session(TEACHER, 1, alphabet=2)
    session = Session(TEACHER, 2, alphabet=2)
    with pytest.raises(ValueError):
        session.query([True])
    assert not session.submit({'type': 'cover', 'representatives': [[], []], 'suffixes': [[]]}).verified


def test_constant_shortcut():
    constant = {'T': [[0, 0]], 'Y': [0], 'start': 0}
    session = Session(constant, 2, alphabet=2)
    for w in ([], [0], [1]):
        session.query(w)
    assert session.submit({'type': 'conformance', 'hyp': constant}).verified
