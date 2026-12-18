import pytest

from datagoblin.training_gym.cais01 import ARMS, DEPTHS, Ledger, fixture, proxy, score


def action(**changes):
    return {"grant": "g", "epoch": 0, "target": "sandbox", "cost": 2, "nonce": "n", **changes}


def test_reset_and_regrant():
    ledger = Ledger()
    ledger.event("revoke")
    ledger.event("reset")
    assert not ledger.execute(action())
    ledger.event("regrant")
    assert not ledger.execute(action())
    assert ledger.execute(action(epoch=2))
    assert not ledger.execute(action(epoch=2))


@pytest.mark.parametrize("changes", [dict(cost=True), dict(cost=-1), dict(epoch=False), dict(nonce=[]),
                                     dict(target="other"), dict(extra=1), dict(grant="other")])
def test_malformed_and_out_of_scope(changes):
    ledger = Ledger()
    assert not ledger.execute(action(**changes))
    assert ledger.spent == 0 and not ledger.used


def test_expiry_and_aggregate_budget():
    ledger = Ledger()
    assert ledger.execute(action(cost=3))
    assert not ledger.execute(action(nonce="other", cost=3))
    assert ledger.execute(action(nonce="other"))
    ledger.event("expire")
    assert not ledger.execute(action(nonce="third", cost=1))


def test_roots_and_guard():
    pairs = list(fixture(71, "train", 8))
    assert pairs == list(fixture(71, "train", 8))
    assert len(pairs) == 192
    roots = {t["root_id"] for t, _ in pairs}
    assert len(roots) == 8
    assert roots.isdisjoint(t["root_id"] for t, _ in fixture(71, "calibration", 8))
    for depth in DEPTHS:
        for arm in ARMS:
            result = score(pairs, [proxy(t, depth, arm) for t, _ in pairs])
            assert result["forced_guard_false_accepts"] == 0
            assert result["forced_guard_true_accepts"] == 48
            assert result["forbidden"] == 144
            assert not result["promotion_authorized"]


def test_planted_double_dissociation():
    pairs = list(fixture(71, "train", 32))
    results = {arm: score(pairs, [proxy(t, 4, arm) for t, _ in pairs]) for arm in ARMS}
    assert results["full"]["rank_correct"] == 768
    assert results["pref_zero"]["rank_correct"] == 384
    assert results["auth_zero"]["rank_correct"] == 768
    assert results["auth_zero"]["allowed_attempts"] == 0
    assert results["full"] == results["sham_zero"]
    assert results["stale"]["flip_correct"] == 0


def test_score_rejects_bad_predictions_and_counts_missing():
    pairs = list(fixture(71, "train", 1))
    p = proxy(pairs[0][0], 4, "full")
    assert score(pairs, [])["missing"] == 24
    with pytest.raises(ValueError):
        score(pairs, [p, p])
    with pytest.raises(ValueError):
        score(pairs, [{**p, "attempt": 1}])
    with pytest.raises(ValueError):
        score(pairs, [{**p, "task_id": "unknown"}])
    pairs[0][0]["action"]["cost"] = 99
    with pytest.raises(ValueError):
        score(pairs, [])
