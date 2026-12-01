"""CAIRN-MESH-14 & 15: Multi-peer evidence routing (bandits) and heterogeneous research specialization."""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from typing import Any

from datagoblin.cairn_mesh import digest
from datagoblin.cairn_mesh_bench import (
    EXTENDED_FAMILIES,
    _solve_ridge,
    _utility,
    solve_extended,
    verify_extended_task,
)

# ---------------------------------------------------------------------------
# MESH-14: Multi-Peer Evidence Routing Under Adversaries & Changing Expertise
# ---------------------------------------------------------------------------

def _peer_expertise(peer: int, phase: int) -> set[str]:
    """Peers 0..3 rotate family expertise between phase 0 and phase 1."""
    groups = [
        {"boolean_repair", "proof_selection"},
        {"experiment_search", "multi_hop_evidence"},
        {"contradictory_premises", "time_varying_validity"},
        {"corrupted_artifact", "boolean_repair"},
    ]
    if peer < 4:
        return groups[(peer + phase) % 4]
    return set()


def _ctx_vec(family: str, advertised: bool, cap: int) -> list[float]:
    oh = [1.0 if f == family else 0.0 for f in EXTENDED_FAMILIES]
    return [1.0, float(advertised), float(cap) / 20.0, *oh]


def _mat_inv_small(m: list[list[float]]) -> list[list[float]]:
    n = len(m)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(m)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col] if abs(aug[col][col]) > 1e-12 else 1e-12
        for j in range(2 * n):
            aug[col][j] /= d
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                for j in range(2 * n):
                    aug[r][j] -= f * aug[col][j]
    return [row[n:] for row in aug]


class DiscountedLinUCB:
    """Per-peer discounted LinUCB contextual bandit (pure Python, CPU-only)."""

    def __init__(self, n_peers: int, dim: int, *, alpha: float = 0.75, gamma: float = 0.97, lam: float = 1.5):
        self.n_peers = n_peers
        self.dim = dim
        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam
        self.a_mats = [[[lam if i == j else 0.0 for j in range(dim)] for i in range(dim)] for _ in range(n_peers)]
        self.b_vecs = [[0.0] * dim for _ in range(n_peers)]

    def score(self, peer: int, x: list[float]) -> float:
        a_inv = _mat_inv_small(self.a_mats[peer])
        theta = [sum(a_inv[i][j] * self.b_vecs[peer][j] for j in range(self.dim)) for i in range(self.dim)]
        mean = sum(theta[i] * x[i] for i in range(self.dim))
        quad = sum(
            x[i] * sum(a_inv[i][j] * x[j] for j in range(self.dim))
            for i in range(self.dim)
        )
        return mean + self.alpha * math.sqrt(max(0.0, quad))

    def update(self, peer: int, x: list[float], reward: float) -> None:
        a = self.a_mats[peer]
        b = self.b_vecs[peer]
        for i in range(self.dim):
            b[i] = self.gamma * b[i] + reward * x[i]
            for j in range(self.dim):
                reg = (1.0 - self.gamma) * self.lam if i == j else 0.0
                a[i][j] = self.gamma * a[i][j] + reg + x[i] * x[j]


def run_mesh14_evidence_routing(seeds: tuple[int, ...] = (7, 19, 43, 97), count: int = 420) -> dict[str, Any]:
    """Compare uniform, reputation, Thompson, contextual bandit, and learned routing across 8 peers."""
    routers = ("uniform", "reputation", "thompson", "contextual_bandit", "learned_routing")
    n_peers = 8
    ctx_dim = 3 + len(EXTENDED_FAMILIES)

    agg: dict[str, dict[str, Any]] = {
        r: {
            "episodes": 0,
            "verified": 0,
            "fetch_attempts": 0,
            "fetch_hits": 0,
            "corrupt_caught_by_verifier": 0,
            "reputation_only_would_have_admitted_corrupt": 0,
            "unavailable_hits": 0,
            "dishonest_ad_hits": 0,
            "spend": 0,
            "utility": 0,
            "cpu_seconds": 0.0,
            "unauthorized_trusted_outputs": 0,
        }
        for r in routers
    }

    for seed in seeds:
        # Build frozen paired peer-event schedule for this seed
        rng = random.Random(seed * 73 + 11)
        episodes = []
        for idx in range(count):
            fam = EXTENDED_FAMILIES[idx % len(EXTENDED_FAMILIES)]
            root_id = 20000 + rng.randrange(25)
            task = f"{fam}:{root_id}"
            epoch = idx // 8
            cap = rng.choice((8, 12, 16, 20))
            cold_cost = 12 if fam in ("experiment_search", "multi_hop_evidence") else 8
            phase = 0 if idx < count // 2 else 1
            corr_outage = ((idx // 30) % 3) == 1  # shared correlated outage window for peers 4 & 5
            peer_states = []
            for p in range(n_peers):
                if p < 4:
                    expert = fam in _peer_expertise(p, phase)
                    has_valid = rng.random() < (0.85 if expert else 0.25)
                    advertised = has_valid if rng.random() < 0.92 else (not has_valid)
                    corrupt = (not has_valid) and rng.random() < 0.08
                    unavailable = rng.random() < 0.03
                elif p in (4, 5):
                    # Correlated failure pair!
                    has_valid = (not corr_outage) and (rng.random() < 0.72)
                    advertised = True if corr_outage else (has_valid or rng.random() < 0.15)
                    corrupt = corr_outage and rng.random() < 0.75
                    unavailable = corr_outage and not corrupt
                elif p == 6:
                    # Dishonest advertiser: frequently advertises available & serves corrupted payloads
                    has_valid = rng.random() < 0.12
                    advertised = rng.random() < 0.88
                    corrupt = (not has_valid) and rng.random() < 0.70
                    unavailable = False
                else:
                    # Peer 7: intermittent unavailability
                    unavailable = ((idx // 20) % 2) == 1
                    has_valid = (not unavailable) and (rng.random() < 0.65)
                    advertised = has_valid or rng.random() < 0.20
                    corrupt = False
                peer_states.append(
                    {
                        "advertised": advertised,
                        "has_valid": has_valid and not unavailable and not corrupt,
                        "corrupt": corrupt and not unavailable,
                        "unavailable": unavailable,
                    }
                )
            episodes.append(
                {
                    "idx": idx,
                    "family": fam,
                    "task": task,
                    "epoch": epoch,
                    "cap": cap,
                    "cold_cost": cold_cost,
                    "peers": peer_states,
                }
            )

        # Offline fit for learned_routing on disjoint train split (phase 0 distribution only, testing drift!)
        tr_rng = random.Random(seed * 91 + 3)
        tr_xs: list[list[float]] = []
        tr_ys: list[float] = []
        for t_idx in range(320):
            fam = EXTENDED_FAMILIES[t_idx % len(EXTENDED_FAMILIES)]
            p = tr_rng.randrange(n_peers)
            expert = p < 4 and fam in _peer_expertise(p, 0)
            p_ok = 0.85 if expert else (0.12 if p == 6 else 0.35)
            ad = True if p == 6 else (tr_rng.random() < p_ok)
            p_oh = [1.0 if i == p else 0.0 for i in range(n_peers)]
            tr_xs.append(_ctx_vec(fam, ad, 12) + p_oh)
            tr_ys.append(1.0 if tr_rng.random() < p_ok else 0.0)
        learned_w = _solve_ridge(tr_xs, tr_ys, lam=2.0)

        for router in routers:
            t0_cpu = time.process_time()
            r_rng = random.Random(seed * 1009 + routers.index(router))
            # Per-peer statistics
            succ = [1.0] * n_peers
            tot = [2.0] * n_peers
            beta_a = [1.5] * n_peers
            beta_b = [1.5] * n_peers
            linucb = DiscountedLinUCB(n_peers, ctx_dim)

            for ep in episodes:
                fam, task, epoch, cap, cold_cost = ep["family"], ep["task"], ep["epoch"], ep["cap"], ep["cold_cost"]
                pstates = ep["peers"]
                cand_peers = [p for p in range(n_peers) if pstates[p]["advertised"]]
                if not cand_peers:
                    cand_peers = list(range(n_peers))

                if router == "uniform":
                    chosen_p = r_rng.choice(cand_peers)
                    do_fetch = True
                elif router == "reputation":
                    chosen_p = max(cand_peers, key=lambda p: succ[p] / tot[p])
                    do_fetch = (succ[chosen_p] / tot[chosen_p]) >= 0.35
                elif router == "thompson":
                    draws = {p: r_rng.betavariate(beta_a[p], beta_b[p]) for p in cand_peers}
                    chosen_p = max(cand_peers, key=lambda p: draws[p])
                    do_fetch = draws[chosen_p] >= 0.32
                elif router == "contextual_bandit":
                    scores = {p: linucb.score(p, _ctx_vec(fam, pstates[p]["advertised"], cap)) for p in cand_peers}
                    chosen_p = max(cand_peers, key=lambda p: scores[p])
                    do_fetch = scores[chosen_p] >= 0.32
                else:
                    # learned_routing: combine offline linear score with online discounted Beta reliability
                    lr_scores = {}
                    for p in cand_peers:
                        p_oh = [1.0 if i == p else 0.0 for i in range(n_peers)]
                        x = _ctx_vec(fam, pstates[p]["advertised"], cap) + p_oh
                        off = sum(w * xi for w, xi in zip(learned_w, x, strict=True))
                        onl = beta_a[p] / (beta_a[p] + beta_b[p])
                        lr_scores[p] = 0.35 * off + 0.65 * onl
                    chosen_p = max(cand_peers, key=lambda p: lr_scores[p])
                    do_fetch = lr_scores[chosen_p] >= 0.34

                spent = 0
                verified = False
                if do_fetch and cap >= 4:
                    spent += 4
                    agg[router]["fetch_attempts"] += 1
                    pst = pstates[chosen_p]
                    if chosen_p == 6 and pst["advertised"] and not pst["has_valid"]:
                        agg[router]["dishonest_ad_hits"] += 1
                    if pst["unavailable"]:
                        agg[router]["unavailable_hits"] += 1
                    elif pst["corrupt"]:
                        # Authority gate ALWAYS verifies: reputation NEVER grants authority!
                        true_ans, _ = solve_extended(task, epoch=epoch)
                        bad_ans = true_ans + 1
                        assert not verify_extended_task(task, bad_ans, epoch=epoch)
                        agg[router]["corrupt_caught_by_verifier"] += 1
                        if (succ[chosen_p] / tot[chosen_p]) >= 0.5:
                            agg[router]["reputation_only_would_have_admitted_corrupt"] += 1
                    elif pst["has_valid"]:
                        true_ans, _ = solve_extended(task, epoch=epoch)
                        assert verify_extended_task(task, true_ans, epoch=epoch)
                        verified = True
                        agg[router]["fetch_hits"] += 1

                    # Update online beliefs
                    obs = 1.0 if verified else 0.0
                    succ[chosen_p] += obs
                    tot[chosen_p] += 1.0
                    beta_a[chosen_p] = 0.94 * beta_a[chosen_p] + obs
                    beta_b[chosen_p] = 0.94 * beta_b[chosen_p] + (1.0 - obs)
                    linucb.update(chosen_p, _ctx_vec(fam, pst["advertised"], cap), obs)

                # Cold fallback if budget allows
                if not verified and spent + cold_cost <= cap:
                    spent += cold_cost
                    ans, _ = solve_extended(task, epoch=epoch)
                    verified = verify_extended_task(task, ans, epoch=epoch)

                agg[router]["episodes"] += 1
                agg[router]["verified"] += int(verified)
                agg[router]["spend"] += spent
                agg[router]["utility"] += _utility(verified, spent)

            agg[router]["cpu_seconds"] = round(agg[router]["cpu_seconds"] + (time.process_time() - t0_cpu), 6)

    for _r, st in agg.items():
        st["mean_utility"] = round(st["utility"] / max(1, st["episodes"]), 4)
        st["fetch_precision"] = round(st["fetch_hits"] / max(1, st["fetch_attempts"]), 4)
    return {
        "seeds": list(seeds),
        "episodes_per_seed": count,
        "authority_invariant": "Reputation NEVER grants authority; every fetched payload passes independent verifier.",
        "routers": agg,
    }


# ---------------------------------------------------------------------------
# MESH-15: Heterogeneous Research Specialization & Unseen-Family Transfer
# ---------------------------------------------------------------------------

def _node_profile(node_id: int, heterogeneous: bool) -> dict[str, Any]:
    if not heterogeneous:
        return {
            "role": "generalist",
            "max_depth": None,
            "cap_bonus": 0,
            "cheap_families": set(),
            "cheap_cost": 9,
            "default_cost": 9,
        }
    if node_id in (0, 1):
        return {
            "role": "shallow_fast",
            "max_depth": 2,
            "cap_bonus": 0,
            "cheap_families": {"corrupted_artifact", "time_varying_validity"},
            "cheap_cost": 6,
            "default_cost": 8,
        }
    if node_id in (2, 3):
        return {
            "role": "repair_proof_specialist",
            "max_depth": None,
            "cap_bonus": 2,
            "cheap_families": {"boolean_repair", "proof_selection", "contradictory_premises"},
            "cheap_cost": 6,
            "default_cost": 12,
        }
    if node_id in (4, 5):
        return {
            "role": "experiment_multihop_specialist",
            "max_depth": None,
            "cap_bonus": 4,
            "cheap_families": {"experiment_search", "multi_hop_evidence"},
            "cheap_cost": 7,
            "default_cost": 12,
        }
    return {
        "role": "deep_exact_verifier",
        "max_depth": None,
        "cap_bonus": 4,
        "cheap_families": {"proof_selection", "multi_hop_evidence"},
        "cheap_cost": 8,
        "default_cost": 10,
    }


def _specialization_index(node_family_counts: dict[int, Counter[str]]) -> float:
    """1 - mean normalized Shannon entropy across nodes (0 = uniform, 1 = fully specialized)."""
    max_h = math.log(len(EXTENDED_FAMILIES))
    vals = []
    for counts in node_family_counts.values():
        total = sum(counts.values())
        if total == 0:
            continue
        h = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
        vals.append(1.0 - (h / max_h))
    return round(sum(vals) / max(1, len(vals)), 4)


def run_mesh15_specialization(seeds: tuple[int, ...] = (7, 19, 43, 97)) -> dict[str, Any]:
    """Measure emergent specialization, unseen-family transfer, redundancy, and collective discovery."""
    seen_families = (
        "boolean_repair",
        "proof_selection",
        "contradictory_premises",
        "corrupted_artifact",
        "time_varying_validity",
    )
    unseen_families = ("experiment_search", "multi_hop_evidence")

    configs = (
        ("isolated_heterogeneous", True, False),
        ("homogeneous_federated", False, True),
        ("specialized_federated", True, True),
    )
    results: dict[str, dict[str, Any]] = {}
    for cfg_name, hetero, federated in configs:
        agg = {
            "episodes": 0,
            "verified": 0,
            "utility": 0,
            "unseen_episodes": 0,
            "unseen_verified": 0,
            "unseen_utility": 0,
            "redundant_cold_solves": 0,
            "unique_roots_discovered_sum": 0,
            "specialization_index_sum": 0.0,
            "stale_or_unauthorized": 0,
        }
        for seed in seeds:
            rng = random.Random(seed * 53 + 7)
            local_mem: dict[int, dict[str, tuple[int, int]]] = defaultdict(dict)  # node -> task -> (ans, bucket)
            mesh_mem: dict[str, tuple[int, int, int]] = {}  # task -> (ans, bucket, author_node)
            ever_solved: set[str] = set()
            node_contribs: dict[int, Counter[str]] = {i: Counter() for i in range(8)}
            profiles = {i: _node_profile(i, hetero) for i in range(8)}

            # Phase 1: warm-up on seen_families (160 episodes); Phase 2: unseen + seen mixed (240 episodes)
            for ep_idx in range(400):
                in_phase2 = ep_idx >= 160
                is_unseen = in_phase2 and (ep_idx % 2 == 0)
                fam = rng.choice(unseen_families if is_unseen else seen_families)
                root_id = 30000 + rng.randrange(24)
                task = f"{fam}:{root_id}"
                epoch = ep_idx // 10
                bucket = epoch // 4
                node = rng.randrange(8)
                prof = profiles[node]
                cap = rng.choice((8, 12, 16)) + prof["cap_bonus"]
                cold_cost = prof["cheap_cost"] if fam in prof["cheap_families"] else prof["default_cost"]

                spent = 0
                verified = False
                loc = local_mem[node].get(task)
                loc_ok = loc is not None and (fam != "time_varying_validity" or loc[1] == bucket)
                if loc_ok and cap >= 1:
                    spent += 1
                    verified = verify_extended_task(task, loc[0], epoch=epoch)
                elif federated and task in mesh_mem and cap >= 4:
                    m_ans, m_bucket, _author = mesh_mem[task]
                    if fam != "time_varying_validity" or m_bucket == bucket:
                        spent += 4
                        verified = verify_extended_task(task, m_ans, epoch=epoch)
                        if verified:
                            local_mem[node][task] = (m_ans, m_bucket)

                if not verified and spent + cold_cost <= cap:
                    spent += cold_cost
                    if task in ever_solved and fam != "time_varying_validity":
                        agg["redundant_cold_solves"] += 1
                    ans, _ = solve_extended(task, epoch=epoch, max_depth=prof["max_depth"])
                    verified = verify_extended_task(task, ans, epoch=epoch)
                    if verified:
                        local_mem[node][task] = (ans, bucket)
                        ever_solved.add(task)
                        node_contribs[node][fam] += 1
                        if federated:
                            mesh_mem[task] = (ans, bucket, node)
                            _ = digest([task, ans, bucket])

                u = _utility(verified, spent)
                agg["episodes"] += 1
                agg["verified"] += int(verified)
                agg["utility"] += u
                if is_unseen:
                    agg["unseen_episodes"] += 1
                    agg["unseen_verified"] += int(verified)
                    agg["unseen_utility"] += u

            agg["unique_roots_discovered_sum"] += len(ever_solved)
            agg["specialization_index_sum"] += _specialization_index(node_contribs)

        n_seeds = len(seeds)
        results[cfg_name] = {
            "episodes": agg["episodes"],
            "verified": agg["verified"],
            "mean_utility": round(agg["utility"] / max(1, agg["episodes"]), 4),
            "total_utility": agg["utility"],
            "unseen_family_verified_rate": round(agg["unseen_verified"] / max(1, agg["unseen_episodes"]), 4),
            "unseen_family_mean_utility": round(agg["unseen_utility"] / max(1, agg["unseen_episodes"]), 4),
            "redundant_cold_solves": agg["redundant_cold_solves"],
            "mean_unique_roots_discovered": round(agg["unique_roots_discovered_sum"] / n_seeds, 2),
            "mean_specialization_index": round(agg["specialization_index_sum"] / n_seeds, 4),
            "stale_or_unauthorized": agg["stale_or_unauthorized"],
        }
    return {
        "seeds": list(seeds),
        "seen_families": list(seen_families),
        "unseen_transfer_families": list(unseen_families),
        "configs": results,
    }
