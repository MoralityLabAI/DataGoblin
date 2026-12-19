"""Exercise the actual verifier, receipt replay and screened export."""
from datagoblin.ldt.acquisition_transfer_gym import ARMS, benchmark


def test_transfer_gym_public_smoke():
    result = benchmark(count=1, repeats=1)
    assert result["status"] == "pass", result
    assert result["byte_digest_parity"]
    assert result["nonvacuous_cover_selection"]
    assert result["negative_controls_pass"]
    assert result["fixture"]["verified_captures"] == 3
    assert len(result["runs"]) == len(ARMS)
    manifest = result["runs"][0]["manifest"]
    assert manifest["candidate_rows"] > 0
    assert manifest["repair_candidate_rows"] > 0
    assert manifest["acquisition_candidate_rows"] > 0
    assert result["training_ready"] is result["promotion_eligible"] is False
