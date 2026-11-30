import json
import zipfile

import pytest

from Agonist.cpu_runner.fg_x5_receipt_bundle import MODEL_FILES, export, verify


def fixture(root):
    d = root / "100m"
    d.mkdir()
    op = {"schema": "fg-x5.10.operation.v1", "fixture": False, "preset": "smoke",
          "source_commit": "a"*40, "jobs": [{"label": "build", "status": "complete"},
          {"label": "100m", "status": "complete", "log": "/private/user/worker.log"}]}
    (root / "operation.json").write_text(json.dumps(op))
    for name in (*MODEL_FILES, "plan-16.json", "summary-16.json", "route-16.json"):
        (d / name).write_text("{}\n")
    (d / "request.json").write_text(json.dumps({"model": ["100m", "b"*64, "/secret/source", "/secret/packed"],
                                              "tokenizer": "/private/tokenizer.json"}))
    (d / "held.jsonl").write_text('{"status":"error","error":"/private/path"}\n')
    (d / "model-q4.alephp").write_bytes(b"MODEL_BYTES")
    (d / "worker.log").write_text("PRIVATE_LOG")
    return d


def test_export_excludes_weights_and_paths(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "bundle.zip"
    manifest = export(tmp_path, path)
    assert manifest["all_jobs_complete"]
    assert verify(path) == manifest
    with zipfile.ZipFile(path) as z:
        assert "100m/model-q4.alephp" not in z.namelist()
        assert "100m/worker.log" not in z.namelist()
        assert b"/private/" not in b"".join(z.read(n) for n in z.namelist())
        assert b"/secret/" not in z.read("100m/request.json")
        assert json.loads(z.read("100m/request.json"))["model"][:2] == ["100m", "b"*64]


def test_partial_receipt_visible(tmp_path):
    d = fixture(tmp_path)
    (d / "fit.json").unlink()
    (d / "held.jsonl").write_text('{}\n{"truncated":')
    path = tmp_path / "partial.zip"
    m = export(tmp_path, path)
    assert not m["all_jobs_complete"] and len(m["incomplete"]) == 2
    assert verify(path) == m
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read("operation.json"))["jobs"][1]["status"] == "incomplete"


def test_tampering_detected(tmp_path):
    fixture(tmp_path)
    src, dst = tmp_path / "bundle.zip", tmp_path / "tamper.zip"
    export(tmp_path, src)
    with zipfile.ZipFile(src) as old, zipfile.ZipFile(dst, "w") as new:
        for n in old.namelist():
            new.writestr(n, b"{}" if n == "100m/fit.json" else old.read(n))
    with pytest.raises(ValueError, match="digest"):
        verify(dst)


def test_symlink_refused(tmp_path):
    d = fixture(tmp_path)
    (d / "fit.json").unlink()
    (d / "fit.json").symlink_to(d / "model-q4.alephp")
    with pytest.raises(ValueError, match="symlink"):
        export(tmp_path, tmp_path / "bundle.zip")
