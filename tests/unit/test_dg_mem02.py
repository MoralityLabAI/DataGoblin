import subprocess
import sys

import pytest
import torch

from datagoblin.training_gym.dg_mem02 import Adapter, fit, fixture, load_state, save_state


def test_no_write_and_grad():
    model = Adapter(48)
    w, m, q, y = fixture(10, 4, 4)
    logits, state = model(w, m * 0, q)
    assert torch.count_nonzero(state) == 0
    logits, _ = model(w, m, q)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
    assert all(p.grad is not None for p in (model.key.weight, model.query.weight, model.value.weight, model.gate.weight))


def test_fit_updates():
    train, dev = fixture(11, 40, 4), fixture(12, 8, 4)
    _, report = fit(train, dev, 1, True, 3, steps=3)
    assert report["initial_sha"] != report["final_sha"]
    assert report["total"] == 32
    assert report["state_bytes_per_root"] == 1024


def test_snapshot_restart_and_tamper(tmp_path):
    state = torch.randn(4, 8)
    path = tmp_path / "snapshot"
    binding = {"checkpoint": "fixture", "adapter": "test", "namespace": "a"}
    secret = b"s" * 32
    save_state(path, state, binding, secret)
    torch.testing.assert_close(load_state(path, binding, secret, (4, 8)), state)
    code = """import sys
from datagoblin.training_gym.dg_mem02 import load_state
x = load_state(sys.argv[1], {'checkpoint':'fixture','adapter':'test','namespace':'a'}, b's'*32, (4,8))
print(x.numpy().tobytes().hex())
"""
    output = subprocess.check_output([sys.executable, "-c", code, str(path)], text=True)
    assert output.strip() == state.numpy().tobytes().hex()
    with pytest.raises(ValueError, match="binding"):
        load_state(path, dict(binding, namespace="b"), secret, (4, 8))
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="authentication"):
        load_state(path, binding, secret, (4, 8))


def test_packet_binding(tmp_path):
    import hashlib

    import numpy as np

    from datagoblin.training_gym.dg_mem02 import load_packet

    path = tmp_path / "packet.npz"
    w, m, q, y = fixture(13, 5, 4)
    np.savez(path, identity="fixture-only", roots=np.arange(5), writes=w.numpy(), valid=m.numpy(),
             queries=q.numpy(), targets=y.numpy())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    roots, data = load_packet(path, "fixture-only", sha)
    assert roots == set(range(5))
    torch.testing.assert_close(data[0], w)
    with pytest.raises(ValueError, match="identity"):
        load_packet(path, "other", sha)
    with pytest.raises(ValueError, match="digest"):
        load_packet(path, "fixture-only", "0" * 64)
