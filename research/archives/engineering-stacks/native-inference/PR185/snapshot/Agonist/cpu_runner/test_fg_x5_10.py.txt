"""Launcher contract tests plus split custody and denominator checks."""
import pytest

from Agonist.cpu_runner.fg_x5_10 import KNOWN_SHA, read_rows, validate_models


def test_pinned_model_identity(tmp_path):
    source = tmp_path/"weights.safetensors"
    spec = validate_models([["100m", "known", str(source), "-"]])[0]
    assert spec[1] == KNOWN_SHA["100m"]
    assert spec[2] == str(source.resolve())
    with pytest.raises(ValueError, match="mismatch"):
        validate_models([["100m", "a"*64, str(source), "-"]])
    with pytest.raises(ValueError, match="source or packed"):
        validate_models([["latest", "a"*64, "-", "-"]])
    with pytest.raises(ValueError, match="duplicate"):
        validate_models([["latest", "a"*64, str(source), "-"]]*2)


def test_partial_receipt_reader(tmp_path):
    path = tmp_path/"held.jsonl"
    path.write_text('{"root":"a"}\n{"root":', encoding="utf-8")
    assert read_rows(path) == [{"root": "a"}]


def test_panel_custody_and_denominator():
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from Agonist.cpu_runner.fg_x5_10_panel import TEXTS, validate_panel
    from Agonist.cpu_runner.fg_x5_10_worker import arm_names, summarize_rows

    all_text = [s for family in TEXTS.values() for rows in family.values() for s in rows]
    assert len(all_text) == len(set(all_text)) == 63
    assert all(set(f) == {"fit", "cal", "test"} and all(len(v) == 3 for v in f.values())
               for f in TEXTS.values())
    panel = [{"root": f"{split}-{i}", "split": split, "ids": [j, i]}
             for j, split in enumerate(("fit", "cal", "test")) for i in range(2)]
    validate_panel(panel, 128)
    with pytest.raises(ValueError, match="duplicate"):
        validate_panel([*panel, panel[0]], 128)
    arms = arm_names("full", 128)
    assert "oracle_b32" in arms and "neural_bpd" in arms and "host_gate" in arms
    def cell(root, arm, time, parity=True):
        return {"root": root, "arm": arm, "repeat": 0, "status": "complete" if parity else "mismatch",
                "parity": parity, "total_s": time, "tokens": 16, "stats": {"decode_seconds": time}}
    rows = [cell("a", "ordinary", 2.), cell("b", "ordinary", 2.), cell("a", "x", 1.)]
    assert not summarize_rows(rows, {"ordinary": 2, "x": 2})["x"]["eligible"]
    rows.append(cell("b", "x", 1., False))
    assert summarize_rows(rows, {"ordinary": 2, "x": 2})["x"]["speedup"] is None
    rows[-1] = cell("b", "x", 1.)
    assert summarize_rows(rows, {"ordinary": 2, "x": 2})["x"]["speedup"] == 2.


def test_worker_identity_uses_native_size_property(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from Agonist.cpu_runner import fg_x5_10_worker as worker

    class Model:
        total_bytes = 42
        closed = False

        def close(self):
            self.closed = True

    model = Model()
    monkeypatch.setattr(worker.nb, "cpu_caps", lambda: {})
    monkeypatch.setattr(worker, "cap_guard", lambda config: None)
    monkeypatch.setattr(worker, "supported_isas", lambda caps: ["scalar"])
    monkeypatch.setattr(worker, "open_model", lambda config, caps: (model, SimpleNamespace(), {"fixture": True}))

    def abort_panel():
        raise RuntimeError("stop after identity")

    monkeypatch.setattr(worker, "fixture_rows", abort_panel)
    config = {"directory": str(tmp_path), "isa": "scalar", "fixture": True, "threads": 2, "preset": "smoke"}
    with pytest.raises(RuntimeError, match="stop after identity"):
        worker.model_worker(config)
    assert json.loads((tmp_path/"identity.json").read_text())["packed_bytes"] == 42
    assert model.closed
