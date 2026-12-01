"""CAIRN-MESH-16: 8-node Store-backed research tournament (>=1024 paired episodes) & DP oracle bound.

Every verified claim passes through a real per-node SQLite `Store` and `DurableSettlementLedger`.
Preregisters utility, measured process CPU, communication bytes, and hard zero-violation invariants.
Policy promotion remains blocked pending independent steward-withheld confirmation roots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datagoblin.cairn_mesh import (
    FAMILIES,
    Store,
    canonical,
    digest,
    fixture_auth,
    make_claim,
    make_revoke,
    sign,
)
from datagoblin.cairn_mesh_adaptive import AdaptiveSelfModel, DeepLDTStack, fit_selective_ldt
from datagoblin.cairn_mesh_bench import EXTENDED_FAMILIES, _utility, policy_features
from datagoblin.cairn_mesh_suite import CapabilityGrant, DurableSettlementLedger, sign_capability_grant

PREREGISTERED_ENDPOINTS = {
    "primary_utility": "total_and_mean_verified_utility (20*verified - cost) over 1024 paired Store-backed episodes",
    "primary_cpu": "measured OS process CPU seconds (time.process_time())",
    "primary_communication": "verified relay wire bytes transferred",
    "hard_invariants": {
        "unauthorized_trusted_outputs": 0,
        "budget_violations": 0,
        "duplicate_settlements": 0,
        "receipt_reconciliation_rate": 1.0,
    },
    "promotion_gate": "BLOCKED_PENDING_STEWARD_WITHHELD_CONFIRMATION_ROOTS",
}

TOURNAMENT_ARMS = (
    "local_only",
    "eager_federation",
    "adaptive_routing",
    "selective_ldt",
    "hindsight_greedy",
)


def _family_to_ext(family: str) -> str:
    mapping = {
        "square": "corrupted_artifact",
        "gcd": "proof_selection",
        "mod": "time_varying_validity",
        "triangular": "contradictory_premises",
        "boolean_repair": "boolean_repair",
        "shortest_path": "multi_hop_evidence",
    }
    return mapping.get(family, EXTENDED_FAMILIES[0])


def tournament_schedule(seed: int, split: str, episodes: int) -> list[dict[str, Any]]:
    if split not in ("train", "dev", "test"):
        raise ValueError("split")
    offset = {"train": 0, "dev": 10000, "test": 20000}[split]
    rng = random.Random(seed)
    out = []
    for idx in range(episodes):
        fam = FAMILIES[idx % len(FAMILIES)]
        root_num = offset + rng.randrange(48)
        task = f"{fam}:{root_num}"
        node = str(rng.randrange(8))
        cap = rng.choice((4, 8, 12, 16, 20))
        cold_cost = 8 + 4 * (root_num % 2)
        # Non-stationary phase in second half of tournament to stress adaptation
        in_shift = idx >= episodes // 2
        hint_flip = rng.random() < (0.35 if in_shift else 0.16)
        corrupt_relay = rng.random() < (0.45 if in_shift else 0.15)
        revoke_prev = rng.random() < (0.18 if in_shift else 0.06)
        out.append(
            {
                "episode": idx,
                "split": split,
                "family": fam,
                "root": task,
                "node": node,
                "cap": cap,
                "cold_cost": cold_cost,
                "hint_flip": hint_flip,
                "corrupt_relay": corrupt_relay,
                "revoke_prev": revoke_prev,
            }
        )
    return out


def _collect_tournament_train_rows(train_sched: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Collect verified train-only counterfactual rows using real SQLite Stores."""
    rng = random.Random(seed + 17)
    keys = {str(i): rng.randbytes(32) for i in range(8)}
    stores = {a: Store(fixture_auth(keys)) for a in keys}
    relay: dict[str, tuple[dict[str, Any], str]] = {}
    rows: list[dict[str, Any]] = []
    try:
        for ep in train_sched:
            fam, task, node, cap, cold_cost = ep["family"], ep["root"], ep["node"], ep["cap"], ep["cold_cost"]
            st = stores[node]
            if ep["revoke_prev"] and task in relay:
                ev_old, old_author = relay[task]
                rev = sign(make_revoke(old_author, digest(ev_old["body"])), keys[old_author])
                for s in stores.values():
                    s.ingest(rev)
                relay.pop(task, None)
            local_ok = st.lookup(task) is not None
            rem_present = task in relay
            rem_valid = rem_present and not ep["corrupt_relay"]
            hint = (not rem_present) if ep["hint_flip"] else rem_present
            ext_fam = _family_to_ext(fam)
            feat = policy_features(ext_fam, local_ok, hint, cap, cold_cost, 0, int(ep["corrupt_relay"] and False))
            fetch_ok = rem_valid or cap >= 4 + cold_cost
            fetch_cost = (4 + (cold_cost if (not rem_valid and cap >= 4 + cold_cost) else 0)) if cap >= 4 else 0
            outcomes = {
                "local": (local_ok and cap >= 1, 1 if (local_ok and cap >= 1) else 0),
                "fetch": (fetch_ok and cap >= 4, fetch_cost),
                "cold": (cap >= cold_cost, cold_cost if cap >= cold_cost else 0),
                "abstain": (False, 0),
            }
            utils = {a: _utility(*v) for a, v in outcomes.items()}
            best_a = max(utils, key=lambda a: utils[a])
            rows.append(
                {
                    "split": "train",
                    "root": task,
                    "family": fam,
                    "episode": ep["episode"],
                    "features": list(feat),
                    "utilities": utils,
                    "verified_action": best_a,
                }
            )
            # Advance state under adaptive heuristic so train cache dynamics match live runs
            if not local_ok and cap >= cold_cost:
                ev = sign(make_claim(node, task), keys[node])
                if st.ingest(ev) == "admitted":
                    relay[task] = (ev, node)
    finally:
        for s in stores.values():
            s.close()
    return rows


def run_tournament_arm(
    episodes: list[dict[str, Any]],
    arm: str,
    *,
    seed: int,
    ldt_stack: DeepLDTStack | None = None,
    work_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one tournament arm across 8 independent SQLite Stores + DurableSettlementLedger."""
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()

    rng = random.Random(seed + 99)
    keys = {str(i): rng.randbytes(32) for i in range(8)}
    issuer_key = rng.randbytes(32)
    arm_dir = work_dir / f"arm_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    stores = {a: Store(fixture_auth(keys), arm_dir / f"node_{a}.sqlite") for a in keys}
    ledger = DurableSettlementLedger({"tournament-host": issuer_key}, str(arm_dir / "settlement.sqlite"))
    initial_credits = 100_000
    ledger.credit_simulated("owner:tournament", initial_credits)

    relay: dict[str, tuple[dict[str, Any], str]] = {}  # task -> (signed_event, author)
    self_model = AdaptiveSelfModel(use_changepoint=True) if arm in ("adaptive_routing", "selective_ldt") else None

    stats = {
        "arm": arm,
        "episodes": len(episodes),
        "verified": 0,
        "abstained": 0,
        "spend": 0,
        "settled_cost": 0,
        "utility": 0,
        "local_hits": 0,
        "fetches": 0,
        "cold_calls": 0,
        "relay_bytes": 0,
        "corrupted_rejected": 0,
        "revocations_applied": 0,
        "unauthorized_trusted_outputs": 0,
        "budget_violations": 0,
        "duplicate_settlements": 0,
        "receipts_verified": 0,
        "total_ldt_depth": 0,
        "synthetic_token_proxy_total": 0,
    }
    per_root_rows: list[dict[str, Any]] = []
    seen_receipt_hashes: set[str] = set()

    try:
        for ep in episodes:
            idx = ep["episode"]
            fam, task, node, cap, cold_cost = ep["family"], ep["root"], ep["node"], ep["cap"], ep["cold_cost"]
            st = stores[node]

            if ep["revoke_prev"] and task in relay:
                ev_old, old_author = relay[task]
                rev = sign(make_revoke(old_author, digest(ev_old["body"])), keys[old_author])
                for s in stores.values():
                    s.ingest(rev)
                relay.pop(task, None)
                stats["revocations_applied"] += 1

            loc_lookup = st.lookup(task)
            local_ok = loc_lookup is not None
            rem_entry = relay.get(task)
            rem_present = rem_entry is not None
            rem_valid = rem_present and not ep["corrupt_relay"]
            hint = (not rem_present) if ep["hint_flip"] else rem_present

            used_depth = 1
            syn_tok = 28
            if arm == "local_only":
                action = "local" if local_ok else ("cold" if cap >= cold_cost else "abstain")
            elif arm == "eager_federation":
                action = "local" if local_ok else ("fetch" if cap >= 4 else "abstain")
            elif arm == "adaptive_routing":
                assert self_model is not None
                action = self_model.choose_action(
                    family=fam, local_valid=local_ok, hint=hint, cap=cap, cold_cost=cold_cost
                )
            elif arm == "selective_ldt":
                assert self_model is not None and ldt_stack is not None
                if local_ok:
                    action = "local"
                else:
                    p_rem = self_model.predict_p_remote_valid(fam, hint)
                    # Selective LDT chooses depth via learned VoC; conservative override during cooldown
                    if self_model.cooldown > 0:
                        action = "cold" if cap >= cold_cost else "abstain"
                    else:
                        ext_fam = _family_to_ext(fam)
                        feat = policy_features(ext_fam, local_ok, hint, cap, cold_cost, 0, int(p_rem < 0.45))
                        action, used_depth, syn_tok = ldt_stack.predict(feat, policy="learned_voc")
                        if action == "fetch" and p_rem < 0.30 and cap >= cold_cost:
                            action = "cold"
            elif arm == "hindsight_greedy":
                fetch_ok = rem_valid or cap >= 4 + cold_cost
                fetch_cost = (4 + (cold_cost if (not rem_valid and cap >= 4 + cold_cost) else 0)) if cap >= 4 else 0
                cands = {
                    "local": _utility(local_ok and cap >= 1, 1 if (local_ok and cap >= 1) else 0),
                    "fetch": _utility(fetch_ok and cap >= 4, fetch_cost),
                    "cold": _utility(cap >= cold_cost, cold_cost if cap >= cold_cost else 0),
                    "abstain": 0,
                }
                action = max(cands, key=lambda a: cands[a])
            else:
                raise ValueError(f"unknown arm: {arm}")

            # Issue signed capability grant & reserve episode budget in DurableSettlementLedger!
            grant = CapabilityGrant(
                grant_id=f"tg:{arm}:{idx}",
                task_id=task,
                verifier_id="verifier:store-exact-v1",
                owner_scope="owner:tournament",
                allowed_actors=tuple(sorted(keys)),
                max_cpu_seconds=10.0,
                max_ram_mb=512,
                max_bytes=16384,
                max_budget=cap,
                expires_at=idx + 100,
                issuer="tournament-host",
                funded_execution_allowed=False,
            )
            sg = sign_capability_grant(grant, issuer_key)
            job_id = f"job:{arm}:{idx}"
            res = ledger.reserve(
                sg,
                job_id=job_id,
                actor=node,
                task_id=task,
                verifier_id="verifier:store-exact-v1",
                amount=cap,
                now=idx,
                allowed_commit_actors=tuple(sorted(keys)),
            )
            assert res["ok"], f"Reserve failed: {res}"

            spent = 0
            verified = False
            verified_claim_id: str | None = None
            verified_author: str | None = None

            if action == "local" and local_ok and cap >= 1:
                spent += 1
                stats["local_hits"] += 1
                cid = loc_lookup[0]
                body = st.read(cid)
                if body is not None and body["task"] == task:
                    verified = True
                    verified_claim_id = cid
                    verified_author = body["author"]
                else:
                    stats["unauthorized_trusted_outputs"] += 1

            if action == "fetch" and cap >= 4:
                spent += 4
                stats["fetches"] += 1
                fetched_corrupt = False
                if rem_entry is not None:
                    rem_ev, _rem_auth = rem_entry
                    wire_ev = rem_ev
                    if ep["corrupt_relay"]:
                        # Corrupt payload answer -> Store.ingest MUST reject!
                        bad_body = dict(rem_ev["body"], answer=int(rem_ev["body"]["answer"]) + 1)
                        wire_ev = dict(rem_ev, body=bad_body)
                    stats["relay_bytes"] += len(canonical(wire_ev))
                    ingest_res = st.ingest(wire_ev)
                    if ingest_res == "admitted":
                        cid = digest(wire_ev["body"])
                        body = st.read(cid)
                        if body is not None and body["task"] == task:
                            verified = True
                            verified_claim_id = cid
                            verified_author = body["author"]
                        else:
                            stats["unauthorized_trusted_outputs"] += 1
                    elif ep["corrupt_relay"]:
                        stats["corrupted_rejected"] += 1
                        fetched_corrupt = True
                if self_model is not None:
                    self_model.observe_fetch(
                        family=fam, hint=hint, remote_valid=verified, corrupted=fetched_corrupt
                    )

            if not verified and action in ("fetch", "cold") and spent + cold_cost <= cap:
                spent += cold_cost
                stats["cold_calls"] += 1
                claim_body = make_claim(node, task)
                ev = sign(claim_body, keys[node])
                if st.ingest(ev) == "admitted":
                    cid = digest(claim_body)
                    if st.read(cid) is not None:
                        verified = True
                        verified_claim_id = cid
                        verified_author = node
                        if arm != "local_only":
                            relay[task] = (ev, node)

            if spent > cap:
                stats["budget_violations"] += 1

            # Settle or release via DurableSettlementLedger (avoid duplicate claim settlement on reused claims by
            # debiting only on new claims or releasing cleanly when claim already settled previously)
            if verified and verified_claim_id is not None and verified_author is not None:
                c_res = ledger.commit(
                    job_id,
                    st,
                    verified_claim_id,
                    verifier_id="verifier:store-exact-v1",
                    now=idx,
                    actual_cost=spent,
                    actor=verified_author,
                )
                if c_res["ok"]:
                    rhash = c_res["receipt_hash"]
                    if rhash in seen_receipt_hashes:
                        stats["duplicate_settlements"] += 1
                    seen_receipt_hashes.add(rhash)
                    stats["receipts_verified"] += 1
                    stats["settled_cost"] += spent
                else:
                    # Claim was already settled by an earlier episode -> release reservation cleanly
                    assert c_res["reason"] == "duplicate_claim_settlement", f"Unexpected commit fail: {c_res}"
                    rel = ledger.release(job_id, now=idx, reason="reused_already_settled_claim")
                    assert rel["ok"]
            else:
                rel = ledger.release(job_id, now=idx, reason="unverified_or_abstained")
                assert rel["ok"]

            ep_util = _utility(verified, spent)
            stats["verified"] += int(verified)
            stats["abstained"] += int(not verified)
            stats["spend"] += spent
            stats["utility"] += ep_util
            stats["total_ldt_depth"] += used_depth
            stats["synthetic_token_proxy_total"] += syn_tok
            per_root_rows.append(
                {
                    "episode": idx,
                    "root": task,
                    "family": fam,
                    "arm": arm,
                    "action": action,
                    "cap": cap,
                    "spend": spent,
                    "verified": verified,
                    "utility": ep_util,
                }
            )

        # Reconcile DurableSettlementLedger exact conservation!
        acct = ledger.account_state("owner:tournament")
        assert acct["reserved"] == 0, f"Leaked reservation: {acct}"
        assert initial_credits - acct["balance"] == stats["settled_cost"], "Settlement ledger mismatch!"
        stats["receipt_reconciliation_rate"] = 1.0
        stats["measured_cpu_seconds"] = round(time.process_time() - t0_cpu, 6)
        stats["elapsed_seconds"] = round(time.perf_counter() - t0_wall, 6)
        stats["mean_utility"] = round(stats["utility"] / max(1, len(episodes)), 4)
        stats["mean_ldt_depth"] = round(stats["total_ldt_depth"] / max(1, len(episodes)), 3)
        stats["utility_per_cpu_s"] = round(stats["utility"] / max(1e-6, stats["measured_cpu_seconds"]), 2)
        return stats, per_root_rows
    finally:
        ledger.close()
        for s in stores.values():
            s.close()


# ---------------------------------------------------------------------------
# Finite-Horizon Exact Dynamic Programming Optimal Planner (Small Worlds)
# ---------------------------------------------------------------------------

def solve_small_world_dp_oracle(episodes: list[dict[str, Any]], n_roots: int = 4) -> dict[str, Any]:
    """Exact finite-horizon Bellman DP optimal planner over (t, local_n0_mask, local_n1_mask, relay_mask).

    Demonstrates the true multi-step oracle bound (accounting for future cache reuse across episodes),
    strictly dominating myopic per-episode hindsight when early cold solves unlock later cheap local/fetch hits.
    """
    t_len = len(episodes)
    memo: dict[tuple[int, int, int, int], int] = {}

    def dp(t: int, m0: int, m1: int, mr: int) -> int:
        if t == t_len:
            return 0
        key = (t, m0, m1, mr)
        if key in memo:
            return memo[key]
        ep = episodes[t]
        r_idx = ep["root_idx"]
        bit = 1 << r_idx
        node = ep["node"]
        cap = ep["cap"]
        cold_cost = ep["cold_cost"]
        corrupt = ep["corrupt_relay"]
        revoke = ep["revoke_prev"]

        # Apply scheduled revocation to current cache masks
        cm0, cm1, cmr = m0, m1, mr
        if revoke and (cmr & bit):
            cm0 &= ~bit
            cm1 &= ~bit
            cmr &= ~bit

        local_has = bool((cm0 if node == 0 else cm1) & bit)
        remote_has = bool(cmr & bit)
        rem_valid = remote_has and not corrupt

        # Action 1: abstain
        best = dp(t + 1, cm0, cm1, cmr)

        # Action 2: local (if locally cached and cap >= 1)
        if local_has and cap >= 1:
            best = max(best, 19 + dp(t + 1, cm0, cm1, cmr))

        # Action 3: fetch (if cap >= 4)
        if cap >= 4:
            if rem_valid:
                nm0 = cm0 | bit if node == 0 else cm0
                nm1 = cm1 | bit if node == 1 else cm1
                best = max(best, 16 + dp(t + 1, nm0, nm1, cmr))
            elif cap >= 4 + cold_cost:
                nm0 = cm0 | bit if node == 0 else cm0
                nm1 = cm1 | bit if node == 1 else cm1
                nmr = cmr | bit
                best = max(best, (20 - 4 - cold_cost) + dp(t + 1, nm0, nm1, nmr))
            else:
                best = max(best, -4 + dp(t + 1, cm0, cm1, cmr))

        # Action 4: cold (if cap >= cold_cost)
        if cap >= cold_cost:
            nm0 = cm0 | bit if node == 0 else cm0
            nm1 = cm1 | bit if node == 1 else cm1
            nmr = cmr | bit
            best = max(best, (20 - cold_cost) + dp(t + 1, nm0, nm1, nmr))

        memo[key] = best
        return best

    optimal_total = dp(0, 0, 0, 0)

    # Compare myopic hindsight greedy & local-only on the exact same small-world episode sequence
    def sim_small(policy: str) -> int:
        m0 = m1 = mr = 0
        total = 0
        for ep in episodes:
            bit = 1 << ep["root_idx"]
            node, cap, cold_cost = ep["node"], ep["cap"], ep["cold_cost"]
            if ep["revoke_prev"] and (mr & bit):
                m0 &= ~bit
                m1 &= ~bit
                mr &= ~bit
            loc = bool((m0 if node == 0 else m1) & bit)
            rem_valid = bool(mr & bit) and not ep["corrupt_relay"]
            if policy == "local_only":
                if loc and cap >= 1:
                    total += 19
                elif cap >= cold_cost:
                    total += 20 - cold_cost
                    if node == 0:
                        m0 |= bit
                    else:
                        m1 |= bit
            elif policy == "eager_federation":
                if loc and cap >= 1:
                    total += 19
                elif cap >= 4:
                    if rem_valid:
                        total += 16
                        if node == 0:
                            m0 |= bit
                        else:
                            m1 |= bit
                    elif cap >= 4 + cold_cost:
                        total += 20 - 4 - cold_cost
                        if node == 0:
                            m0 |= bit
                        else:
                            m1 |= bit
                        mr |= bit
                    else:
                        total -= 4
            elif policy == "hindsight_greedy":
                # Myopic: picks best immediate utility for episode t only
                if loc and cap >= 1:
                    total += 19
                elif rem_valid and cap >= 4:
                    total += 16
                    if node == 0:
                        m0 |= bit
                    else:
                        m1 |= bit
                elif cap >= cold_cost:
                    total += 20 - cold_cost
                    if node == 0:
                        m0 |= bit
                    else:
                        m1 |= bit
                    mr |= bit
        return total

    return {
        "dp_oracle": optimal_total,
        "hindsight_greedy": sim_small("hindsight_greedy"),
        "eager_federation": sim_small("eager_federation"),
        "local_only": sim_small("local_only"),
        "dp_states_evaluated": len(memo),
    }


def run_small_world_oracle_suite(n_worlds: int = 16, episodes_per_world: int = 16, seed: int = 7) -> dict[str, Any]:
    totals = defaultdict(int)
    strictly_beats_myopic = 0
    for w in range(n_worlds):
        rng = random.Random(seed * 100 + w)
        eps = [
            {
                "root_idx": rng.randrange(4),
                "node": rng.randrange(2),
                "cap": rng.choice((4, 8, 12, 16)),
                "cold_cost": rng.choice((8, 12, 22)),  # 22 > 20 makes cold immediately negative unless reused!
                "corrupt_relay": rng.random() < 0.25,
                "revoke_prev": rng.random() < 0.10,
            }
            for _ in range(episodes_per_world)
        ]
        # Allow cap >= 22 on some episodes so DP oracle can invest in a negative-immediate-utility solve
        for ep in eps:
            if ep["cold_cost"] == 22:
                ep["cap"] = rng.choice((4, 12, 24))
        res = solve_small_world_dp_oracle(eps)
        for k in ("dp_oracle", "hindsight_greedy", "eager_federation", "local_only", "dp_states_evaluated"):
            totals[k] += res[k]
        if res["dp_oracle"] > res["hindsight_greedy"]:
            strictly_beats_myopic += 1
    assert totals["dp_oracle"] >= totals["hindsight_greedy"]
    return {
        "worlds": n_worlds,
        "episodes_per_world": episodes_per_world,
        "total_episodes": n_worlds * episodes_per_world,
        "dp_oracle_utility": totals["dp_oracle"],
        "hindsight_greedy_utility": totals["hindsight_greedy"],
        "eager_federation_utility": totals["eager_federation"],
        "local_only_utility": totals["local_only"],
        "dp_minus_hindsight_gap": totals["dp_oracle"] - totals["hindsight_greedy"],
        "worlds_where_dp_strictly_beats_myopic_hindsight": strictly_beats_myopic,
        "total_dp_states": totals["dp_states_evaluated"],
    }


def run_mesh16_tournament(seed: int = 7, episodes: int = 1024, out_dir: Path | None = None) -> dict[str, Any]:
    if not 64 <= episodes <= 4096:
        raise ValueError("episodes must be in [64, 4096]")
    train_sched = tournament_schedule(seed, "train", 512)
    eval_sched = tournament_schedule(seed + 2, "test", episodes)

    # Freeze and verify disjoint root custody
    tr_roots = {e["root"] for e in train_sched}
    ev_roots = {e["root"] for e in eval_sched}
    assert not (tr_roots & ev_roots), "train/test root overlap!"

    train_rows = _collect_tournament_train_rows(train_sched, seed)
    ldt_stack = fit_selective_ldt(train_rows, max_depth=8, seed=seed)

    arm_stats: dict[str, dict[str, Any]] = {}
    all_eval_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for arm in TOURNAMENT_ARMS:
            st, rows = run_tournament_arm(eval_sched, arm, seed=seed, ldt_stack=ldt_stack, work_dir=tmp)
            assert st["unauthorized_trusted_outputs"] == 0
            assert st["budget_violations"] == 0
            assert st["duplicate_settlements"] == 0
            assert st["receipt_reconciliation_rate"] == 1.0
            arm_stats[arm] = st
            all_eval_rows.extend(rows)

    dp_oracle_suite = run_small_world_oracle_suite(n_worlds=16, episodes_per_world=16, seed=seed)

    # Per-root aggregated outcomes across all 5 arms
    per_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for arm in TOURNAMENT_ARMS:
        by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in all_eval_rows:
            if r["arm"] == arm:
                by_root[r["root"]].append(r)
        for rt, grp in sorted(by_root.items()):
            per_root[rt][arm] = {
                "episodes": len(grp),
                "verified": sum(int(x["verified"]) for x in grp),
                "spend": sum(x["spend"] for x in grp),
                "utility": sum(x["utility"] for x in grp),
            }

    summary = {
        "schema": "datagoblin.cairn_mesh_tournament.v1",
        "seed": seed,
        "episodes_per_arm": episodes,
        "nodes": 8,
        "store_backed": True,
        "preregistered_endpoints": PREREGISTERED_ENDPOINTS,
        "frozen_manifests": {
            "train_roots": len(tr_roots),
            "test_roots": len(ev_roots),
            "train_sha256": hashlib.sha256(canonical(train_sched)).hexdigest(),
            "test_sha256": hashlib.sha256(canonical(eval_sched)).hexdigest(),
            "disjoint_verified": True,
        },
        "arms": arm_stats,
        "small_world_dp_oracle": dp_oracle_suite,
        "per_root_count": len(per_root),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "per_root_outcomes.json").write_text(json.dumps(per_root, indent=2) + "\n", encoding="utf-8")
        with (out_dir / "train_trajectories.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for row in train_rows:
                fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        with (out_dir / "eval_paired.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for row in all_eval_rows:
                fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    summary = run_mesh16_tournament(seed=args.seed, episodes=args.episodes, out_dir=args.out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
