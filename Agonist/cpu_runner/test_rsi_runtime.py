"""Offline gate tests; native integration is explicitly opt-in."""
import pytest

from Agonist.cpu_runner.rsi_runtime import Profile, decide, oracle_bytes, parse_profile, validate_cases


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


def test_oracle_memory_estimate():
    cases = [{"prompt": [[0], [1]], "continuation": [[2, 3], [4, 5]]}]
    assert oracle_bytes(cases, 128) == 2 * 3 * (128 * 4 + 8)


@pytest.mark.parametrize("deployment", [False, True])
def test_native_fixture_if_built(tmp_path, monkeypatch, deployment):
    import json
    import os
    import sys

    pytest.importorskip("torch")
    from Agonist.cpu_runner import native_backend as nb
    from Agonist.cpu_runner.rsi_runtime import main

    if not nb.is_available():
        pytest.skip("native library not built")
    out = tmp_path / "fixture.json"
    argv = [
        "rsi_runtime", "--fixture", "--dtype", "fp32",
        "--baseline", "auto:1:os_default", "--candidate", "scalar:1:os_default",
        "--thread-cap", "1", "--out", str(out),
    ]
    candidate_count = 1
    if deployment:
        argv.append("--deployment-study")
        if (os.cpu_count() or 1) >= 2:
            argv[argv.index("--thread-cap") + 1] = "2"
            argv.extend(["--candidate", "auto:2:os_default"])
            candidate_count += 1
    monkeypatch.setattr(sys, "argv", argv)
    main()
    receipt = json.loads(out.read_text())
    assert receipt["fixture"] is True
    if deployment:
        result = receipt["deployment"]
        assert result["fully_matched"]
        assert result["completed_pairs"] == 3
        for pair in result["pairs"]:
            arms = {arm["mode"]: arm for arm in pair["arms"]}
            assert arms["resident"]["loads"] == 1
            assert arms["cold_model"]["loads"] == candidate_count
            assert arms["resident"]["decode_tokens"] == arms["cold_model"]["decode_tokens"]
        return
    row = receipt["rows"][0]
    assert row["restored"] is True
    assert row["verdict"] in {"eligible_confirmation", "reject_speed"}
    assert len(row["paired_speedups"]) == 3
