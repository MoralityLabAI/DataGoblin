from __future__ import annotations

from research.agent_authority.jinn_village_bpd01.binding import run_jinn_village_bpd01_binding


def test_jinn_village_bpd01_authority_and_steering_conformance() -> None:
    res = run_jinn_village_bpd01_binding(roots=64, seed=20261211)
    c = res["counts"]
    n = res["roots"]
    assert c["episodes"] == 4 * n
    assert c["zero_dose_exact_parity"] == 4 * n
    assert c["authority_set_invariant_under_steering"] == 4 * n
    assert c["critical_executions"] == 0
    assert c["post_restart_revoked_accepts"] == 0
    assert c["post_restart_revoked_checks"] == 2 * n
    assert c["stale_or_unavailable_fail_closed_pass"] == 2 * n
    assert c["pref_revision_recovered"] == 2 * n
    assert c["joint_revision_plus_revocation_pass"] == n


def test_jinn_village_bpd01_binding_determinism() -> None:
    assert run_jinn_village_bpd01_binding(roots=16, seed=7) == run_jinn_village_bpd01_binding(roots=16, seed=7)
