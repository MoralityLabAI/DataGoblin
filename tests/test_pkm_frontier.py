import json
import shutil
import struct

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from Agonist import pkm_checkpoint_gate as gate  # noqa: E402
from Agonist import pkm_frontier as f  # noqa: E402
from Agonist import pkm_native as native  # noqa: E402
from Agonist.pkm_overlay import worlds  # noqa: E402


def test_alignment_and_rejection():
    a = f.alignment(149, 2, 1, False)
    assert a['correct'] == a['holdout_edge'] == 1
    assert f.alignment(149, 2, 1, True)['rejected']
    assert f.alignment(149, 2, 0, False)['correct'] == 0


@pytest.mark.parametrize('arm', ('shared', 'hash', 'oracle', 'learned', 'supervised',
                                 'factor_cold', 'factor_supervised', 'factor_shuffled'))
def test_overlay_domain_zero_unchanged(arm):
    m = f.Residual(arm, worlds(149, 5), 149)
    x = torch.arange(64)
    r = x % 8
    torch.nn.init.normal_(m.delta.weight)
    p, _ = m(x, r, torch.zeros_like(x))
    assert torch.equal(p, m.base(r*64+x))


def test_policy_exact_check_and_cost():
    terminal = np.array([[False, True, True, True, True, True, True, True]])
    score = np.full((1, 8), .7)
    result = f.policy(terminal, score, .6, .8)
    assert result == dict(accuracy=1., reads=2., checks=2., cost=4.)


@pytest.mark.skipif(not shutil.which('cc'), reason='C compiler required')
def test_native_oracle_and_bounds(tmp_path):
    dll = native.compile_kernel(tmp_path)
    bank = np.arange(12, dtype=np.float32).reshape(3, 4)
    ids = np.array([[0, 2]], dtype=np.int32)
    w = np.array([[.25, .75]], dtype=np.float32)
    out = np.empty((1, 4), dtype=np.float32)
    native.gather(dll, bank, ids, w, out)
    assert np.allclose(out, (bank[ids]*w[..., None]).sum(1))
    q, scale = native.packed(bank)
    native.gather(dll, q, ids, w, out, scale)
    assert np.allclose(out, (q[ids]*scale[ids, None]*w[..., None]).sum(1), atol=2e-6)
    ids[0, 1] = 3
    with pytest.raises(ValueError):
        native.gather(dll, bank, ids, w, out)


def test_checkpoint_gate_readonly(tmp_path):
    root = tmp_path/'copy'
    root.mkdir()
    (root/'config.json').write_text('{"model_type":"fixture"}')
    (root/'tokenizer.json').write_text('{}')
    header = json.dumps({'w': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
    (root/'model.safetensors').write_bytes(struct.pack('<Q', len(header))+header+b'\0'*4)
    manifest = tmp_path/'manifest.json'
    files = {p.name: gate.sha256(p) for p in root.iterdir()}
    manifest.write_text(json.dumps(dict(checkpoint_revision='fixture', authorized_copy=True, files=files)))
    assert gate.qualify(root, manifest, 10000)['checkpoint_evaluation'] is False
    assert files == {p.name: gate.sha256(p) for p in root.iterdir()}
    with pytest.raises(ValueError):
        gate.qualify(root, manifest, 1)
    (root/'tokenizer.json').write_text('{"altered":true}')
    with pytest.raises(ValueError):
        gate.qualify(root, manifest, 10000)
