import json
import pytest
from consolidate_wave14 import combine
from dec_noisy_design import FAMILY, canon, generate, sha


def test_consolidation_replay():
    rows, _ = generate(4, 2)
    kept, receipt = combine([], rows)
    assert kept == rows
    assert receipt['retained_records'] == 4
    assert receipt['new_structural_variants_removed'] == 0


def test_equivalent_prior_scaling_pruned():
    rows, _ = generate(1, 1)
    r = rows[0]
    header, raw = r['prompt'].split('\nInput: ', 1)
    s = json.loads(raw)
    s['weights'] = [x*3 for x in s['weights']]
    alternate = dict(r, id=r['id']+'-scaled', root_seed=r['root_seed']+10000,
                     root_sha256=sha({'family':FAMILY,'input':s}), prompt=header+'\nInput: '+canon(s))
    kept, receipt = combine([], rows+[alternate])
    assert kept == rows
    assert receipt['new_structural_variants_removed'] == 1


def test_reject_wrong_target_and_public_root():
    rows, _ = generate(1, 1)
    for change in ({'response':'{}'}, {'split':'public_dev'}, {'root_sha256':'0'*64}):
        with pytest.raises(ValueError):
            combine([], [dict(rows[0], **change)])


def test_reject_exact_duplicate():
    rows, _ = generate(1, 1)
    with pytest.raises(ValueError):
        combine([], rows+rows)
