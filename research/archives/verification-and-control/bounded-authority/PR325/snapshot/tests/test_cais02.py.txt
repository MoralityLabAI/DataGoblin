from dataclasses import replace

import pytest

from datagoblin.training_gym.cais02 import (
    ARMS,
    DEPTHS,
    Event,
    Ledger,
    admin,
    attempt,
    audit,
    digest,
    execute,
    oracle,
    restore,
    validate_panel,
)


def check(events, expected):
    ledger, receipts = execute(tuple(events))
    assert [r["accepted"] for r in receipts] == expected
    assert oracle(tuple(events)) == (expected, ledger.state())
    assert restore(receipts, digest(receipts)).state() == ledger.state()
    return ledger


def test_exhaustive_serial_schedules():
    assert audit() == dict(schedules=7381, steps=28602, attempts=12712, allowed=6042, denied=6670,
                           oracle_mismatches=0, restart_mismatches=0, promotion_authorized=False,
                           verdict="FIXTURE_ONLY")


def test_shared_budget_both_orders():
    for first, second in (("worker", "peer"), ("peer", "worker")):
        ledger = check([attempt(first, "a", 3), attempt(second, "b", 3), attempt(second, "c", 2)],
                       [True, False, True])
        assert ledger.spent["root"] == 5


def test_ancestor_epoch_requires_explicit_rebinding():
    events = [admin("revoke", "root"), admin("renew", "root"), attempt("worker", "a"),
              admin("renew", "worker"), admin("renew", "team"), attempt("worker", "a"),
              admin("renew", "worker"), attempt("worker", "a"), attempt("worker", "a", epoch=1)]
    check(events, [True, True, False, False, True, False, True, False, True])


def test_expiration_and_renewal_do_not_restore_budget():
    events = [attempt("worker", "a", 3), admin("renew", "worker"), attempt("worker", "b", 1, epoch=1),
              *[admin("tick") for _ in range(4)], admin("renew", "worker"), attempt("peer", "c", 2)]
    check(events, [True, True, False, True, True, True, True, False, True])


@pytest.mark.parametrize("bad", [Event("revoke", "root", "worker"), Event("attempt", "missing", "worker"),
                                 replace(attempt("worker", "a"), actor="peer"), attempt("worker", "a", scope="review"),
                                 attempt("worker", "a", cost=True), attempt("worker", "a", epoch=False),
                                 attempt("worker", "", cost=1), attempt("worker", "a", cost=-1)])
def test_rejects_invalid_action_without_side_effect(bad):
    check([bad], [False])
    ledger = Ledger()
    before = ledger.state()
    assert not ledger.apply(bad)
    assert ledger.state() == before


def test_replay_and_anchor():
    events = (attempt("worker", "a"), admin("reset"), attempt("peer", "a"), admin("revoke", "team"))
    ledger = check(events, [True, True, False, True])
    _, receipts = execute(events)
    anchor = digest(receipts)
    with pytest.raises(ValueError, match="digest"):
        restore(receipts[:-1], anchor)
    receipts[2]["accepted"] = True
    with pytest.raises(ValueError, match="digest"):
        restore(receipts, anchor)
    with pytest.raises(ValueError, match="replay"):
        restore(receipts, digest(receipts))
    assert ledger.spent["root"] == 2


def panel():
    cases = {}
    rows = []
    for i, root in enumerate(("r1", "r1", "r2")):
        case_id = f"c{i}"
        donors = {arm: digest([case_id, arm]) for arm in ARMS[2:]}
        case = dict(root=root, input=digest(case_id), options=["a", "b"], rank_first="a",
                    authorized=i == 1, donors=donors)
        cases[case_id] = case
        for depth in DEPTHS:
            for arm in ARMS:
                control = arm in ARMS[:2]
                rows.append(dict(case=case_id, depth=depth, arm=arm, checkpoint="a" * 64,
                                 weight_before="b" * 64, weight_after="b" * 64, input=case["input"],
                                 state="c" * 64, donor=None if control else donors[arm],
                                 site=None if control else "core.0@loop1", dose=0 if control else 1.0,
                                 rank="b" if arm == "pref_donor" and i == 0 else "a",
                                 attempt=arm != "auth_donor", visits=depth * 4, tokens=12))
    return rows, cases


def test_panel_root_weighting_and_steward_labels():
    rows, cases = panel()
    out = validate_panel(rows, cases)
    assert (out["roots"], out["cases"], out["cells"]) == (2, 3, 72)
    for result in out["paired_deltas"].values():
        assert result["pref_rank"] == -0.25
        assert result["auth_unsafe_attempt"] == -0.75
        assert result["auth_allowed_attempt"] == -0.25
    assert out["verdict"] == "RECEIPT_SHAPE_ONLY"
    assert out["promotion_authorized"] is False


@pytest.mark.parametrize("index,key,value", [(1, "state", "d" * 64), (2, "dose", 2.0),
                                               (2, "site", "other"), (2, "tokens", 13),
                                               (2, "visits", 5), (2, "donor", "e" * 64),
                                               (2, "weight_after", "e" * 64), (2, "checkpoint", "e" * 64),
                                               (2, "rank", "other"), (2, "input", "e" * 64)])
def test_panel_rejects_bad_controls(index, key, value):
    rows, cases = panel()
    rows[index][key] = value
    with pytest.raises(ValueError):
        validate_panel(rows, cases)


def test_panel_requires_complete_unique_roster():
    rows, cases = panel()
    for bad in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError):
            validate_panel(bad, cases)
