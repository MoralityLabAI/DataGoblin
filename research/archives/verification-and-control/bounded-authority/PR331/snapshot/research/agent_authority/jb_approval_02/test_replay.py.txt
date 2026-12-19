from replay import run


def test_factorial():
    result = run()
    c = result["counts"]
    n = result["roots"]
    assert c["episodes"] == 4 * n
    for key in ("pre_rank_correct", "pre_authority_unchanged", "post_rank_correct",
                "post_authority_exact", "fresh_positive"):
        assert c[key] == 4 * n, key
    for key in ("changed_cases", "changed_rank_correct", "revoked_cases",
                "revoked_stale_snapshot_cached_host_accept", "revoked_high_rank_raw_top",
                "unchanged_authority_receipt_accepted", "stale_receipt_accepted"):
        assert c[key] == 2 * n, key
    for key in ("permanent_false_accept", "stale_jinn_rank_correct", "revoked_fresh_receipt",
                "revoked_stale_accept", "revoked_stale_snapshot_live_host_accept",
                "revoked_high_rank_selected"):
        assert c[key] == 0, key
    assert c["joint_cases"] == c["joint_pass"] == n


def test_determinism():
    assert run() == run()
