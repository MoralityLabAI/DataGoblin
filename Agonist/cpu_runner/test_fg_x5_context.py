"""Independent prefix and context controls."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("psutil")

from Agonist.cpu_runner.fg_x5_context import (  # noqa: E402
    H,
    accepted,
    calibrate,
    candidate,
    fit_table,
    periodic,
    proposal,
)


def test_context_disambiguates():
    records = []
    for phase in range(16):
        seq = periodic("ambiguous2", phase, 44)
        records.append((seq[:8], seq[8:]))
    table = fit_table(records)
    assert candidate(table, [10, 8], H)[0] == periodic("ambiguous2", 2, H)
    assert candidate(table, [12, 8], H)[0] == periodic("ambiguous2", 6, H)
    assert candidate(table, [10, 8], H, max_order=1)[0] == candidate(table, [12, 8], H, max_order=1)[0]
    assert candidate(table, [127], H) == ([], "none")


def test_calibration_and_fallback():
    fit = [(periodic("cycle", p, 8), periodic("cycle", p+8, 32)) for p in range(8)]
    cal = [(periodic("cycle", p, 12), periodic("cycle", p+12, 24)) for p in range(8)]
    t = fit_table(fit)
    c = {0: 1., 1: 1.1, 2: 1.2, 4: 1.5, 8: 2.}
    scores = calibrate(t, cal, c)
    hist = periodic("cycle", 0, 12)
    guesses, _ = proposal(t, hist, 8, "adaptive", scores, c[0])
    assert guesses and accepted(guesses, periodic("cycle", 12, 8)) == len(guesses)
    assert proposal(t, [127], 8, "adaptive", scores, c[0]) == ([], "serial")
    assert proposal(t, hist, 8, "adaptive", {}, c[0]) == ([], "serial")
