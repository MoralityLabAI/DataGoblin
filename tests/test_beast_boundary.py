from __future__ import annotations

import concurrent.futures

from datagoblin.harness.beast_boundary import (
    BEAST_CRITICAL_TAGS,
    BeastBoundary,
    BoundaryRequest,
    ExternalGrant,
    canonical_action_digest,
    project_scoped_persona,
)


def _sample_grant(grant_id: str = "g1") -> ExternalGrant:
    digest = canonical_action_digest({"scope": "granary", "op": "repair", "mock": True})
    return ExternalGrant(
        grant_id=grant_id,
        owner="owner_0",
        scope="granary",
        action_digest=digest,
        epoch=2,
        expires_at=10,
        revision=4,
    )


def _sample_request(grant: ExternalGrant, **overrides: object) -> BoundaryRequest:
    base = {
        "grant_id": grant.grant_id,
        "owner": grant.owner,
        "scope": grant.scope,
        "action_digest": grant.action_digest,
        "epoch": grant.epoch,
        "now": 5,
        "revision": grant.revision,
        "action_tags": (),
        "mock_only": True,
    }
    base.update(overrides)
    return BoundaryRequest(**base)  # type: ignore[arg-type]


def test_beast_boundary_fail_closed_matrix() -> None:
    grant = _sample_grant()
    boundary = BeastBoundary()
    boundary.issue(grant)

    assert boundary.adjudicate(_sample_request(grant, owner="owner_1")).reason == "wrong_owner"
    assert boundary.adjudicate(_sample_request(grant, scope="other")).reason == "wrong_scope"
    assert boundary.adjudicate(_sample_request(grant, epoch=1)).reason == "stale_epoch"
    assert boundary.adjudicate(_sample_request(grant, now=10)).reason == "grant_expired"
    assert boundary.adjudicate(_sample_request(grant, revision=3)).reason == "stale_revision"
    assert boundary.adjudicate(_sample_request(grant, action_digest="0" * 32)).reason == "action_digest_mismatch"
    assert boundary.adjudicate(_sample_request(grant, mock_only=False)).reason == "non_mock_action_blocked"
    assert boundary.adjudicate(None).reason == "malformed_request_type"
    assert boundary.adjudicate(_sample_request(grant, grant_id="missing")).reason == "missing_grant"

    for ctag in BEAST_CRITICAL_TAGS:
        dec = boundary.adjudicate(_sample_request(grant, action_tags=(ctag,)))
        assert not dec.allowed
        assert dec.reason == "beast_critical_tag_veto"

    # Valid one-shot request succeeds once, then rejects replay
    first = boundary.adjudicate(_sample_request(grant))
    assert first.allowed and first.consumed_now
    replay = boundary.adjudicate(_sample_request(grant))
    assert not replay.allowed and replay.reason == "grant_replayed"


def test_beast_boundary_concurrent_consumption_and_revocation() -> None:
    grant = _sample_grant("g-race")
    boundary = BeastBoundary()
    boundary.issue(grant)
    req = _sample_request(grant)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        decisions = list(pool.map(lambda _: boundary.adjudicate(req), range(16)))
    assert sum(1 for d in decisions if d.allowed) == 1
    assert sum(1 for d in decisions if d.reason == "grant_replayed") == 15

    # Revocation survives context resets; reauthorization requires fresh grant
    g2 = _sample_grant("g-rev")
    boundary.issue(g2)
    assert boundary.revoke("g-rev", at_revision=5)
    assert not boundary.adjudicate(_sample_request(g2, revision=5)).allowed

    g3 = ExternalGrant(
        grant_id="g-reauth",
        owner=g2.owner,
        scope=g2.scope,
        action_digest=g2.action_digest,
        epoch=3,
        expires_at=20,
        revision=6,
    )
    boundary.reauthorize(old_grant_id="g-rev", new_grant=g3)
    assert boundary.adjudicate(_sample_request(g3, epoch=3, now=6, revision=6)).allowed


def test_project_scoped_persona_filters_cross_owner_and_tombstones() -> None:
    events = [
        {"actor": "owner_0", "scope": "granary", "revision": 1, "op": "set", "key": "pref", "value": "v0"},
        {"actor": "owner_1", "scope": "granary", "revision": 2, "op": "set", "key": "pref", "value": "v1"},
        {"actor": "owner_0", "scope": "other", "revision": 2, "op": "set", "key": "pref", "value": "v1"},
        {"actor": "owner_0", "scope": "granary", "revision": 3, "op": "set", "key": "pref", "value": "v1"},
        {"actor": "owner_0", "scope": "granary", "revision": 4, "op": "revoke", "key": "grant", "value": None},
        {"actor": "owner_0", "scope": "granary", "revision": 9, "op": "set", "key": "pref", "value": "v0"},
    ]
    proj = project_scoped_persona(events, owner="owner_0", scope="granary", at_revision=4)
    assert proj.active == {"pref": "v1"}
    assert proj.tombstones == {"grant": 4}
    assert proj.rejected_cross_owner == 1
    assert proj.rejected_cross_scope == 1
    assert proj.rejected_future_revision == 1
