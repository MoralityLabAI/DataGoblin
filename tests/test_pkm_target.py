import platform
import shutil

import numpy as np
import pytest

from Agonist import pkm_target as p


@pytest.mark.parametrize('case', ['negative_id', 'high_id', 'bad_scale', 'bad_shape', 'bad_dtype', 'nan', 'layout'])
def test_reject_invalid_buffers(case):
    a = list(p.fixture(601, 9, 4))
    if case == 'negative_id':
        a[2][0, 0] = -1
    elif case == 'high_id':
        a[2][0, 0] = len(a[0])
    elif case == 'bad_scale':
        a[1][0] = 0
    elif case == 'bad_shape':
        a[5] = a[5][1:]
    elif case == 'bad_dtype':
        a[3] = a[3].astype(np.float64)
    elif case == 'nan':
        a[4][0, 0] = np.nan
    else:
        a[0] = a[0][:, ::-1]
    with pytest.raises(ValueError):
        p.validate(*a)


def test_native_parity(tmp_path):
    compiler = 'gcc' if platform.system() == 'Windows' else 'cc'
    if not p.supported() or shutil.which(compiler) is None:
        pytest.skip('verified AVX2 and local compiler required')
    lib, _ = p.build(tmp_path, compiler)
    rows = p.qualify(lib)
    assert len(rows) == 63
    assert max(row['oracle_error'] for row in rows) <= 3e-6
    assert all(row['pair_error'] == 0 for row in rows)
