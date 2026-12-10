"""Real-confirmation gate contract tests; no actual model runs."""
import pytest

from Agonist.cpu_runner.rsi_confirm import SCHEMA, assess, roots_and_shape, validate_custody, validate_dev
from Agonist.cpu_runner.rsi_runtime import Profile


def _record(i, profile, gain=1.1, *, tokens=4, parity=True):
    def result(seconds, n, ok):
        return {"complete": True, "rows": [{"profile": profile, "restored": True,
                "trial": {"parity": ok, "decode_s": seconds, "decode_tokens": n}}]}

    return {"round": i, "order": ["control", "candidate"] if i % 2 == 0 else ["candidate", "control"],
            "arms": {"control": result(gain, 4, True), "candidate": result(1.0, tokens, parity)}}


def test_real_gate_uses_every_pair_and_refuses_mismatch():
    profile = vars(Profile("avx2", 2))
    rows = [_record(i, profile) for i in range(4)]
    assert assess(rows, profile, 4)["speed_gate"]
    rows[2] = _record(2, profile, gain=1.02)
    assert not assess(rows, profile, 4)["speed_gate"]
    for bad in (_record(2, profile, tokens=5), _record(2, profile, parity=False)):
        rows[2] = bad
        out = assess(rows, profile, 4)
        assert not out["fully_matched"] and out["matched_rounds"] == 2


def test_root_custody_independent_of_batching():
    batched = [{"prompt": [[1, 2], [3, 4]], "continuation": [[5, 6], [7, 8]]},
               {"prompt": [[9, 10]], "continuation": [[11, 12]]}]
    single = [{"prompt": [p], "continuation": [q]}
              for c in batched for p, q in zip(c["prompt"], c["continuation"], strict=True)]
    roots, _ = roots_and_shape(batched)
    assert roots_and_shape(single)[0] == roots
    with pytest.raises(ValueError):
        roots_and_shape([*single, single[0]])
    custody = {"train": [], "dev": roots[:1], "confirm": roots[1:]}
    validate_custody(custody, roots[1:], "confirm")
    with pytest.raises(ValueError):
        validate_custody(custody, roots[:1], "confirm")
    with pytest.raises(ValueError):
        validate_custody({**custody, "train": roots[:1]}, roots[1:], "confirm")


def test_dev_receipt_requires_fixed_contract_and_real_parity():
    profile = vars(Profile("avx512", 4))
    dev_root, confirm_root = "a" * 64, "b" * 64
    custody = {"train": [], "dev": [dev_root], "confirm": [confirm_root]}
    contract = {"profile": profile, "rounds": 4, "packed_sha256": "c" * 64}
    dev = {"schema": SCHEMA, "fixture": False, "phase": "dev", "contract": contract,
           "root_hashes": [dev_root], "rounds": [_record(i, profile) for i in range(4)]}
    validate_dev(dev, contract, [confirm_root], custody)
    for modified in ({**dev, "fixture": True}, {**dev, "rounds": [_record(i, profile, gain=1.0) for i in range(4)]},
                     {**dev, "contract": {**contract, "packed_sha256": "d" * 64}}):
        with pytest.raises(ValueError):
            validate_dev(modified, contract, [confirm_root], custody)
