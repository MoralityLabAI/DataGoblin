import json

import pytest

from research.evo_swarm.export import export, inventory, replay


def test_inventory_excludes_other_partitions():
    roots = inventory()
    assert len(roots) == 512
    assert all(1000000 <= root < 1004000 for root in roots)


def test_tampered_trajectory_cannot_emit_labels():
    forged = dict(root=1000000, n=32, shifted=False, split="train", stages=[[8] * 4] * 4)
    with pytest.raises(ValueError, match="independent replay"):
        list(replay(forged, [0.] * 6, inventory()))


@pytest.mark.parametrize("rows", [[], [{"root": 3004000}]])
def test_partial_or_reserved_export_is_atomic(tmp_path, rows):
    source = tmp_path / "source"
    frozen = tmp_path / "frozen"
    output = tmp_path / "output"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    frozen.write_text(json.dumps({"arms": {"cooperative": [0.] * 6}}))
    with pytest.raises(ValueError):
        export(source, frozen, output)
    assert not output.exists()
