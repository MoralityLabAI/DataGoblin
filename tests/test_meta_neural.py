import json
import random
import time

import pytest

torch = pytest.importorskip("torch")
from datagoblin.training_gym import meta_neural as m  # noqa: E402


def test_exact_labels_and_prefix():
    table = m.task("xor", 1)
    x, y = m.batch(table, 7, 8, torch.Generator().manual_seed(2), "cpu")
    assert torch.equal(y[:, 0], x[:, 0] - m.MOD)
    assert torch.equal(y[:, 1:], y[:, :-1] ^ x[:, 1:])
    torch.set_num_threads(2)
    for arm in m.ARMS:
        model = m.LoopNet(16, 2, arm).eval()
        altered = x.clone()
        altered[:, -1] = (altered[:, -1] + 1) % m.MOD
        with torch.no_grad():
            before, _ = model(x)
            after, _ = model(altered)
        assert torch.allclose(before[-1][:, :-1], after[-1][:, :-1], atol=1e-5)


def test_replay_and_train_only(tmp_path):
    for split in ("train", "dev"):
        row = {"split": split, "family": "permutation" if split == "dev" else "add",
               "root": 2 if split == "dev" else 1, "length": 7, "arms": {}}
        for i, arm in enumerate(m.ARMS):
            row["arms"][arm] = {"diag": {"acc": i / 10, "first": 0, "norm": 1, "loss": 1, "swap_drop": 0},
                                "score": i / 10, "seconds": 1}
        m.save(tmp_path / f"root-{split}.json", row)
        chosen, actions = m.policy(row, [row], "adaptive", random.Random(1))
        assert len(set(actions)) == 2 and chosen in ["residual", *actions]
    report = m.replay(tmp_path)
    assert report["complete_train"] == report["complete_dev"] == 1
    assert report["promotion_authorized"] is False
    sft = [json.loads(line) for line in (tmp_path / "train_sft.jsonl").read_text().splitlines()]
    assert len(sft) == 6
    assert all(r["root"] == 1 and r["split"] == "train" for r in sft)


def test_cooling_pause_preserves_training(monkeypatch):
    cfg = {"device": "cpu", "steps": 2, "width": 16, "loops": 2, "batch": 4, "eval_size": 8}
    torch.set_num_threads(2)
    baseline = m.fit("xor", 71, 7, "residual", cfg, time.monotonic() + 30)
    pauses = []
    monkeypatch.setattr(m.time, "sleep", pauses.append)
    paced = m.fit("xor", 71, 7, "residual", {**cfg, "step_sleep": 0.05}, time.monotonic() + 30)
    assert pauses == [0.05, 0.05]
    assert (baseline["diag"], baseline["short"], baseline["long"]) == (
        paced["diag"], paced["short"], paced["long"]
    )
