import csv
import json
import zipfile

import pytest

from datagoblin import bet_gym as gym
from datagoblin.hillclimb.lanes import Registry


def test_fixture_and_guards(tmp_path):
    assert Registry.load().lanes_using("bet_10m_fixture") == ["research_loop"]
    cfg = gym.fixture(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="budget"):
        gym.run(cfg, tmp_path, out)
    gym.run(cfg, tmp_path, out, demo=True)
    cfg["seeds"] = [42]
    with pytest.raises(ValueError, match="changed plan"):
        gym.run(cfg, tmp_path, out, demo=True)
    cfg["benches"]["order"] = "flip.jsonl"
    with pytest.raises(ValueError, match="held-out root"):
        gym.run(cfg, tmp_path, out, demo=True)


def test_lane_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(gym, "BUDGET", 2050)
    monkeypatch.setattr(gym, "TOKENIZER", gym.digest(b"test"))
    path = tmp_path / "lane.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("index.json", json.dumps({"first_checkpoint": {"lane": 2050}}))
        z.writestr(
            "REPLAY.json", json.dumps({"total_targets": 2047, "lanes": {"lane": {"processed": 2050, "targets": 2047}}})
        )
        z.writestr("lane/tokenizer.json", b"test")
        z.writestr(
            "lane/rows.jsonl",
            "\n".join(
                json.dumps(dict(root="a", split="train", token_ids=[1] * n, target_mask=[False] + [True] * (n - 1)))
                for n in (2046, 6)
            ),
        )
    rows, _ = gym.native(path)
    assert [len(x) for x, _ in rows] == [2046, 2, 2]
    assert rows[-1][1] == [False, True]


def test_cpu_cross_and_resume(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    cfg = gym.fixture(tmp_path)
    out = tmp_path / "run"
    old = torch.get_num_threads()
    try:
        gym.run(cfg, tmp_path, out, True, demo=True)
        table = (out / "matrix.csv").read_text()
        rows = list(csv.DictReader(table.splitlines()))
        assert len(rows) == 16
        assert {r["visits"] for r in rows} == {"24", "26"}
        assert all(float(r["design_delta_exact"]) == 0 for r in rows if r["design"] == "direct")
        monkeypatch.setattr(gym, "fit", lambda *a: pytest.fail("trained a completed cell"))
        gym.run(cfg, tmp_path, out, True, demo=True)
        assert (out / "matrix.csv").read_text() == table
        net = gym.model(16, 256, "reread").eval()
        with torch.no_grad():
            x = net(torch.tensor([[1, 2, 3], [1, 2, 4]]))
            torch.testing.assert_close(x[0, :2], x[1, :2])
    finally:
        torch.set_num_threads(old)
