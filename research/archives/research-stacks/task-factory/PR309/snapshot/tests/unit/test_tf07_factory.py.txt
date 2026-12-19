"""TF-07 public development factory regression checks."""
import pytest

from datagoblin.training_gym.rlt_gym.tasks import FAMILIES, generate_tasks, public_task
from datagoblin.training_gym.rlt_gym.tf07_factory import (
    ARMS,
    audit,
    distance,
    preflight_input,
    run,
    select,
    stratum_counts,
)


def test_development_generation():
    dev = generate_tasks(seed=7771, per_family=2, development_only=True)
    assert len(dev) == 4 * len(FAMILIES)
    assert {t["split"] for t in dev} == {"train", "calibration"}
    assert len({t["lineage_id"] for t in dev}) == len(dev)
    assert all("candidates" not in public_task(t) for t in dev)
    with pytest.raises(ValueError):
        generate_tasks(development_only=1)


def test_controls_and_selection():
    rows = generate_tasks(seed=7772, per_family=4, development_only=True)
    train = [t for t in rows if t["split"] == "train"]
    a = audit(rows)
    assert sum(c["reference_pass"] for c in a["cells"].values()) == len(rows)
    arms = [select(train, arm, 7) for arm in ARMS]
    assert all(stratum_counts(picked) == stratum_counts(arms[0][0]) for picked, _ in arms)
    assert all(len({t["lineage_id"] for t in picked}) == len(picked) for picked, _ in arms)
    assert arms[1][1]["public_distance_comparisons"] > 0
    assert distance(frozenset(), frozenset()) == 0
    with pytest.raises(ValueError):
        select(rows, "uniform", 7)
    with pytest.raises(ValueError):
        select(train + train[:1], "uniform", 7)


def test_native_fit_smoke():
    receipt, _ = run(2)
    assert len(receipt["fits"]) == 9
    assert all(f["episodes"] == 2 * len(FAMILIES) for f in receipt["fits"])
    assert receipt["pretrained_checkpoint_runs"] == receipt["provider_calls"] == 0
    p = preflight_input(receipt)
    assert len(p["pilot"]) == 3
    assert p["heldout_sealed"] is p["units_independent"] is False
