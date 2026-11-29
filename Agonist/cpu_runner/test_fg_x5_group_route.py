"""Group routing requires complete paired calibration evidence."""

import pytest

from Agonist.cpu_runner.fg_x5_group_route import FULL, GROUPS, cell_for, fit_router, select_group


def rows(n=9, predicted=2., roots=5):
    return [
        {
            "root": f"cal-{r}", "round": k, "n": n, "predicted": predicted,
            "group": g, "seconds": (1. if g == 1 else 2.)*(r+1),
            "parity": True,
        }
        for r in range(roots) for k in range(2) for g in GROUPS
    ]


def test_conservative_selector():
    route, detail = fit_router(rows())
    assert route == {"9:low": 1}
    assert detail["9:low"]["roots"] == 5
    assert select_group(route, 9, 2.) == 1
    assert select_group(route, 9, 8.) == FULL
    assert select_group(route, 5, 1.) == FULL


def test_insufficient_roots_and_incomplete_pairs():
    route, _ = fit_router(rows(roots=3))
    assert route["9:low"] == FULL
    data = rows()
    data.pop(next(i for i, r in enumerate(data) if r["group"] == 1))
    route, _ = fit_router(data)
    assert route["9:low"] == FULL


def test_parity_failure_veto_and_no_spurious_group():
    data = rows()
    next(r for r in data if r["group"] == 1)["parity"] = False
    route, _ = fit_router(data)
    assert route["9:low"] == FULL
    route, _ = fit_router(rows(n=1, predicted=0.))
    assert route == {"1:high": FULL}


def test_prediction_bins_and_length_control():
    assert cell_for(9, 0) == "9:low"
    assert cell_for(9, 4) == "9:mid"
    assert cell_for(9, 8) == "9:high"
    route, _ = fit_router(rows(), conditioned=False)
    assert select_group(route, 9, 8., conditioned=False) == 1
    assert select_group(route, 9, 8., conditioned=True) == FULL


def test_bad_receipt_fails_closed():
    data = rows()
    with pytest.raises(ValueError):
        fit_router([*data, data[0]])
    data[0]["seconds"] = 0.
    with pytest.raises(ValueError):
        fit_router(data)
