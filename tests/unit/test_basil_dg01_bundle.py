"""Verify the bounded public bundle excludes weights and reproduces its bytes."""

from __future__ import annotations

import tarfile

import pytest

from datagoblin.training_gym.basil_dg01.bundle import build_bundle, verify_bundle


def test_bundle_is_deterministic_and_excludes_weights(tmp_path):
    runs = tmp_path / "runs"
    teacher = runs / "teacher"
    teacher.mkdir(parents=True)
    (teacher / "summary.json").write_text('{"synthetic_test":true}\n')
    (teacher / "model.safetensors").write_bytes(b"excluded fixture")
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    build_bundle(runs, a)
    build_bundle(runs, b)
    assert a.read_bytes() == b.read_bytes()
    assert verify_bundle(a)["passed"]
    with tarfile.open(a) as archive:
        assert "teacher/model.safetensors" not in archive.getnames()
    with pytest.raises(ValueError, match="replace"):
        build_bundle(runs, a)


def test_bundle_refuses_symlinked_receipts(tmp_path):
    teacher = tmp_path / "runs/teacher"
    teacher.mkdir(parents=True)
    original = tmp_path / "private.json"
    original.write_text("{}")
    (teacher / "linked.json").symlink_to(original)
    with pytest.raises(ValueError, match="symlinks"):
        build_bundle(tmp_path / "runs", tmp_path / "bundle.tar.gz")
