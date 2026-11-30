"""Offline gate tests; native integration is explicitly opt-in."""
import pytest

from Agonist.cpu_runner.rsi_runtime import Profile, decide, parse_profile, validate_cases


def test_profile_gate():
    assert parse_profile("auto:2:os_default") == Profile("auto", 2)
    for bad in ("auto:0:os_default", "auto:17:os_default", "evil:2:os_default", "auto:2:evil"):
        with pytest.raises(ValueError):
            parse_profile(bad)


def test_correctness_precedes_speed():
    assert decide([2, 2, 2], parity=False, restored=True) == "reject_correctness"
    assert decide([2, 2, 2], parity=True, restored=False) == "reject_correctness"
    assert decide([1.1, 1.1], parity=True, restored=True) == "incomplete"
    assert decide([1.1, 1.01, 1.1], parity=True, restored=True) == "reject_speed"
    assert decide([1.1, 1.05, 1.2], parity=True, restored=True) == "eligible_confirmation"
    assert decide([1.1, float("nan"), 1.1], parity=True, restored=True) == "incomplete"


def test_case_bounds():
    from types import SimpleNamespace

    cfg = SimpleNamespace(vocab=8, context=16)
    good = {"prompt": [[0, 1]], "continuation": [[2, 3]]}
    assert validate_cases([good, good], cfg)
    for bad in (
        {"prompt": [[8]], "continuation": [[2, 3]]},
        {"prompt": [[True]], "continuation": [[2, 3]]},
        {"prompt": [[0], [1]], "continuation": [[2, 3]]},
        {"prompt": [[0]], "continuation": [[2]]},
    ):
        with pytest.raises(ValueError):
            validate_cases([good, bad], cfg)
