import pytest

from census import census, sample, signals


def row(i, **updates):
    return dict(source='fixture', revision='a' * 40, id=str(i), root=str(i),
                text=f'initial input {i} then output', rights_status='cleared',
                custody='train', **{}) | updates


def test_sample_order_and_cap():
    rows = [row(i) for i in range(100)]
    a, _ = sample(rows, seed='fixed', limit=10)
    b, _ = sample(reversed(rows), seed='fixed', limit=10)
    assert a == b and len(a) == 10


def test_quarantine_and_duplicate():
    result = census([row(1), row(1), row(2, rights_status='unknown'), row(3, custody='dev'),
                     row(4, revision='main'), row(5, text='x' * 262145)], seed='fixed')
    assert result['sampled'] == 1
    assert result['counts'] == dict(scanned=6, duplicate_id=1, quarantined=2, unpinned=1, oversize=1)
    assert result['unique_sample_tokens'] is None and result['admitted_positions'] == 0


def test_exact_content_and_token_count():
    result = census([row(1), row(2, text=row(1)['text'])], seed='fixed', encode=str.split)
    assert result['sampled'] == 2 and result['exact_unique'] == 1
    assert result['unique_sample_tokens'] == 5


def test_signals_and_bound():
    assert signals('initial input after output; error fix') == (2, 0, 0, 2, 0)
    with pytest.raises(ValueError):
        sample([], seed='fixed', limit=2001)
