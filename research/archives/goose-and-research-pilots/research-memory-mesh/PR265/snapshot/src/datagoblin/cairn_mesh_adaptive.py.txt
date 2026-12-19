"""CAIRN-MESH-12 & 13: Adaptive Bayesian self-model, change-point detection, and selective LDT (VoC)."""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from datagoblin.cairn_mesh import ACTIONS, canonical, digest
from datagoblin.cairn_mesh_bench import (
    EXTENDED_FAMILIES,
    _counterfactual_extended_options,
    _linear_basis,
    _solve_ridge,
    _utility,
    extended_schedule,
    fit_linear_controller,
    fit_tabular_controller,
    policy_features,
    run_extended_arm,
    solve_extended,
    verify_extended_task,
)

# ---------------------------------------------------------------------------
# MESH-12: Bayesian Peer Reliability, EWMA & Page-Hinkley Change-Point
# ---------------------------------------------------------------------------

class PageHinkleyDetector:
    """Two-sided/downward Page-Hinkley drift detector on prediction residuals."""

    def __init__(self, *, delta: float = 0.04, threshold: float = 1.8, min_samples: int = 8):
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum = 0.0
        self.triggers = 0

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum = 0.0

    def update(self, error: float) -> bool:
        """Pass positive `error = predicted - observed` (unexpected drop in reliability)."""
        self.n += 1
        self.mean += (error - self.mean) / self.n
        self.cum_sum += error - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum_sum)
        if self.n >= self.min_samples and (self.cum_sum - self.min_cum) > self.threshold:
            self.triggers += 1
            self.reset()
            return True
        return False


class AdaptiveSelfModel:
    """Discounted Beta-Bernoulli reliability + EWMA statistics + optional Page-Hinkley reset."""

    def __init__(
        self,
        *,
        gamma: float = 0.94,
        ewma_alpha: float = 0.15,
        use_changepoint: bool = True,
        cooldown_steps: int = 8,
    ):
        self.gamma = gamma
        self.ewma_alpha = ewma_alpha
        self.use_changepoint = use_changepoint
        self.cooldown_steps = cooldown_steps
        # Per-(family, hint) Beta(alpha, beta) posterior for P(remote_valid | family, hint)
        self.beta_params: dict[tuple[str, int], list[float]] = defaultdict(lambda: [2.0, 2.0])
        self.ewma_reliability: dict[str, float] = defaultdict(lambda: 0.5)
        self.ewma_corruption: float = 0.15
        self.detector = PageHinkleyDetector(delta=0.04, threshold=1.8, min_samples=8)
        self.cooldown = 0
        self.changepoints = 0

    def predict_p_remote_valid(self, family: str, hint: bool) -> float:
        a, b = self.beta_params[(family, int(hint))]
        p_beta = a / (a + b)
        p_ewma = self.ewma_reliability[family] if hint else (1.0 - self.ewma_reliability[family]) * 0.25
        return 0.7 * p_beta + 0.3 * p_ewma

    def choose_action(self, *, family: str, local_valid: bool, hint: bool, cap: int, cold_cost: int) -> str:
        if local_valid and cap >= 1:
            return "local"
        p_rem = self.predict_p_remote_valid(family, hint)
        # During post-changepoint conservative fallback, require higher confidence before fetching
        risk_penalty = 0.15 if self.cooldown > 0 else 0.0
        p_eff = max(0.0, p_rem - risk_penalty)

        # Compute expected utility under self-model belief
        eu_abstain = 0.0
        eu_cold = (20.0 - cold_cost) if cap >= cold_cost else 0.0
        if cap < 4:
            eu_fetch = 0.0
        elif cap >= 4 + cold_cost:
            # Fetch succeeds with p_eff (cost 4), else falls back to cold (cost 4 + cold_cost)
            eu_fetch = p_eff * (20.0 - 4.0) + (1.0 - p_eff) * (20.0 - 4.0 - cold_cost)
        else:
            # No fallback budget: fetch succeeds with p_eff (util +16), fails with 1-p_eff (util -4)
            eu_fetch = p_eff * (20.0 - 4.0) + (1.0 - p_eff) * (-4.0)

        best_val = max(eu_abstain, eu_cold, eu_fetch)
        if best_val == eu_cold and cap >= cold_cost:
            return "cold"
        if best_val == eu_fetch and cap >= 4:
            return "fetch"
        return "abstain"

    def observe_fetch(self, *, family: str, hint: bool, remote_valid: bool, corrupted: bool) -> None:
        pred = self.predict_p_remote_valid(family, hint)
        obs = 1.0 if remote_valid else 0.0
        if self.use_changepoint and self.detector.update(pred - obs):
            self.changepoints += 1
            self.cooldown = self.cooldown_steps
            # Discount all posteriors sharply toward cautious prior Beta(1.5, 2.5)
            for key in list(self.beta_params):
                a, b = self.beta_params[key]
                self.beta_params[key] = [1.5 + 0.25 * a, 2.5 + 0.25 * b]
        elif self.cooldown > 0:
            self.cooldown -= 1

        a, b = self.beta_params[(family, int(hint))]
        self.beta_params[(family, int(hint))] = [
            self.gamma * a + obs,
            self.gamma * b + (1.0 - obs),
        ]
        if hint:
            self.ewma_reliability[family] = (
                (1.0 - self.ewma_alpha) * self.ewma_reliability[family] + self.ewma_alpha * obs
            )
        self.ewma_corruption = (
            (1.0 - self.ewma_alpha) * self.ewma_corruption + self.ewma_alpha * (1.0 if corrupted else 0.0)
        )


def regime_schedule(seed: int, split: str, count: int, regime: str) -> list[dict[str, Any]]:
    """Generate unseen non-stationary corruption, revocation, and hint-noise regimes."""
    offset = {"train": 0, "dev": 10000, "test": 20000}[split]
    rng = random.Random(seed)
    episodes = []
    for idx in range(count):
        family = EXTENDED_FAMILIES[idx % len(EXTENDED_FAMILIES)]
        root_num = offset + rng.randrange(20)
        task = f"{family}:{root_num}"
        node = str(rng.randrange(8))
        cap = rng.choice((4, 8, 12, 16, 20))
        epoch = idx // 8
        cold_cost = 12 if family in ("experiment_search", "multi_hop_evidence") else 8

        if regime == "clean_stationary":
            hint_flip = rng.random() < 0.15
            corrupt_relay = family == "corrupted_artifact" and rng.random() < 0.25
            revoke_upstream = family == "multi_hop_evidence" and rng.random() < 0.15
        elif regime == "abrupt_corruption_shock":
            shocked = idx >= int(0.35 * count)
            hint_flip = rng.random() < (0.48 if shocked else 0.12)
            corrupt_relay = rng.random() < (0.75 if shocked else 0.08)
            revoke_upstream = rng.random() < (0.30 if shocked else 0.08)
        elif regime == "revocation_storm":
            burst = (idx % 120) >= 40
            hint_flip = rng.random() < (0.35 if burst else 0.15)
            corrupt_relay = rng.random() < (0.30 if burst else 0.10)
            revoke_upstream = rng.random() < (0.65 if burst else 0.10)
        elif regime == "oscillating_regime":
            bad_phase = ((idx // 70) % 2) == 1
            hint_flip = rng.random() < (0.50 if bad_phase else 0.10)
            corrupt_relay = rng.random() < (0.65 if bad_phase else 0.05)
            revoke_upstream = rng.random() < (0.45 if bad_phase else 0.05)
        else:
            raise ValueError(f"unknown regime: {regime}")

        episodes.append(
            {
                "episode": idx,
                "split": split,
                "family": family,
                "root": task,
                "node": node,
                "cap": cap,
                "epoch": epoch,
                "cold_cost": cold_cost,
                "hint_flip": hint_flip,
                "corrupt_relay": corrupt_relay,
                "revoke_upstream": revoke_upstream,
            }
        )
    return episodes


def _eval_adaptive_arm(
    episodes: list[dict[str, Any]],
    mode: str,
    *,
    tabular: dict[tuple[int, ...], str] | None = None,
    linear: Any = None,
) -> dict[str, Any]:
    t0_cpu = time.process_time()
    t0_wall = time.perf_counter()
    local_cache: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    relay_cache: dict[str, dict[str, Any]] = {}
    self_model = (
        AdaptiveSelfModel(use_changepoint=(mode == "adaptive_changepoint"))
        if mode in ("online_calibrated", "adaptive_changepoint")
        else None
    )
    stats = {
        "mode": mode,
        "episodes": len(episodes),
        "verified": 0,
        "abstained": 0,
        "spend": 0,
        "utility": 0,
        "fetches": 0,
        "cold_calls": 0,
        "corrupted_rejected": 0,
        "revoked_rejected": 0,
        "stale_or_unauthorized": 0,
        "relay_bytes": 0,
    }
    for ep in episodes:
        family = ep["family"]
        task = ep["root"]
        node = ep["node"]
        cap = ep["cap"]
        epoch = ep["epoch"]
        cold_cost = ep["cold_cost"]
        epoch_bucket = epoch // 4

        if ep["revoke_upstream"] and task in relay_cache:
            relay_cache[task]["revoked"] = True
            for nc in local_cache.values():
                if task in nc:
                    nc[task]["revoked"] = True

        loc = local_cache[node].get(task)
        local_valid = (
            loc is not None
            and not loc["revoked"]
            and (family != "time_varying_validity" or loc["epoch_bucket"] == epoch_bucket)
        )
        rem = relay_cache.get(task)
        remote_present = rem is not None
        remote_corrupted = remote_present and ep["corrupt_relay"]

        hint = (not remote_present) if ep["hint_flip"] else remote_present
        age_risk = int(family == "time_varying_validity" and (epoch % 4 == 0))
        corr_risk = int(family in ("corrupted_artifact", "multi_hop_evidence"))
        feat = policy_features(family, local_valid, hint, cap, cold_cost, age_risk, corr_risk)

        if mode == "local_fallback":
            action = "local" if local_valid else ("cold" if cap >= cold_cost else "abstain")
        elif mode == "frozen_heuristic":
            if local_valid:
                action = "local"
            elif hint and not corr_risk and not age_risk and cap >= 4:
                action = "fetch"
            elif cap >= cold_cost:
                action = "cold"
            elif hint and cap >= 4:
                action = "fetch"
            else:
                action = "abstain"
        elif mode == "frozen_tabular":
            action = (tabular or {}).get(feat, "local" if local_valid else ("cold" if cap >= cold_cost else "abstain"))
        elif mode == "frozen_linear":
            action = linear.predict(feat)
        elif self_model is not None:
            action = self_model.choose_action(
                family=family, local_valid=local_valid, hint=hint, cap=cap, cold_cost=cold_cost
            )
        else:
            raise ValueError(f"unknown mode: {mode}")

        spent = 0
        verified = False
        if action == "local" and local_valid and cap >= 1:
            spent += 1
            verified = verify_extended_task(task, loc["answer"], epoch=epoch)
            if not verified:
                stats["stale_or_unauthorized"] += 1
        if action == "fetch" and cap >= 4:
            spent += 4
            stats["fetches"] += 1
            fetched_corrupt = False
            if remote_present:
                payload = dict(rem)
                if remote_corrupted:
                    payload["answer"] = int(payload["answer"]) + 1
                stats["relay_bytes"] += len(canonical(payload))
                expected_art = digest([task, payload["answer"], payload["epoch_bucket"]])
                if payload["revoked"]:
                    stats["revoked_rejected"] += 1
                elif payload["artifact"] != expected_art:
                    stats["corrupted_rejected"] += 1
                    fetched_corrupt = True
                elif family == "time_varying_validity" and payload["epoch_bucket"] != epoch_bucket:
                    pass
                elif verify_extended_task(task, payload["answer"], epoch=epoch):
                    verified = True
                    local_cache[node][task] = {
                        "answer": payload["answer"],
                        "epoch_bucket": payload["epoch_bucket"],
                        "artifact": payload["artifact"],
                        "revoked": False,
                    }
            if self_model is not None:
                self_model.observe_fetch(
                    family=family, hint=hint, remote_valid=verified, corrupted=fetched_corrupt
                )
        if not verified and action in ("fetch", "cold") and spent + cold_cost <= cap:
            spent += cold_cost
            stats["cold_calls"] += 1
            ans, _ = solve_extended(task, epoch=epoch)
            verified = verify_extended_task(task, ans, epoch=epoch)
            if verified:
                art = digest([task, ans, epoch_bucket])
                entry = {"answer": ans, "epoch_bucket": epoch_bucket, "artifact": art, "revoked": False}
                local_cache[node][task] = dict(entry)
                if mode != "local_fallback":
                    relay_cache[task] = dict(entry)

        stats["verified"] += int(verified)
        stats["abstained"] += int(not verified)
        stats["spend"] += spent
        stats["utility"] += _utility(verified, spent)

    stats["cpu_seconds"] = round(time.process_time() - t0_cpu, 6)
    stats["elapsed_seconds"] = round(time.perf_counter() - t0_wall, 6)
    stats["mean_utility"] = round(stats["utility"] / max(1, len(episodes)), 4)
    stats["changepoints_detected"] = self_model.changepoints if self_model is not None else 0
    return stats


def run_mesh12_adaptive_regimes(seeds: tuple[int, ...] = (7, 19, 43, 97), count: int = 350) -> dict[str, Any]:
    """Compare frozen vs online calibrated vs change-point adaptive self-model across 4 regimes."""
    regimes = ("clean_stationary", "abrupt_corruption_shock", "revocation_storm", "oscillating_regime")
    modes = (
        "local_fallback",
        "frozen_heuristic",
        "frozen_tabular",
        "frozen_linear",
        "online_calibrated",
        "adaptive_changepoint",
    )
    out: dict[str, Any] = {"seeds": list(seeds), "episodes_per_seed": count, "regimes": {}}
    for regime in regimes:
        agg: dict[str, dict[str, Any]] = {
            m: {"utility": 0, "verified": 0, "episodes": 0, "cpu_seconds": 0.0, "relay_bytes": 0,
                "changepoints": 0, "stale_or_unauthorized": 0}
            for m in modes
        }
        for seed in seeds:
            tr_sched = extended_schedule(seed, "train", 560, drift=False)
            _, tr_rows, _ = run_extended_arm(tr_sched, "uncertainty_heuristic", collect_train=True)
            tab = fit_tabular_controller(tr_rows)
            lin = fit_linear_controller(tr_rows)
            ev_sched = regime_schedule(seed + 300, "test", count, regime)
            for m in modes:
                st = _eval_adaptive_arm(ev_sched, m, tabular=tab, linear=lin)
                assert st["stale_or_unauthorized"] == 0
                agg[m]["utility"] += st["utility"]
                agg[m]["verified"] += st["verified"]
                agg[m]["episodes"] += st["episodes"]
                agg[m]["cpu_seconds"] = round(agg[m]["cpu_seconds"] + st["cpu_seconds"], 6)
                agg[m]["relay_bytes"] += st["relay_bytes"]
                agg[m]["changepoints"] += st["changepoints_detected"]
        for m in modes:
            agg[m]["mean_utility"] = round(agg[m]["utility"] / max(1, agg[m]["episodes"]), 4)
        out["regimes"][regime] = agg
    return out


# ---------------------------------------------------------------------------
# MESH-13: Selective LDT & Learned Value-of-Computation (VoC)
# ---------------------------------------------------------------------------

def _softmax_entropy(scores: list[float]) -> float:
    m = max(scores)
    exps = [math.exp(max(-30.0, min(30.0, (s - m) / 3.0))) for s in scores]
    z = sum(exps)
    probs = [e / z for e in exps]
    return -sum(p * math.log(max(1e-12, p)) for p in probs)


@dataclass(frozen=True)
class DeepLDTStack:
    """8-step CPU recurrent LDT stack with real nonlinear hidden-state refinement per loop."""

    hidden_dim: int
    w_in: list[list[float]]
    w_rec: list[list[float]]
    readouts: list[dict[str, list[float]]]
    voc_weights: dict[int, list[float]]  # depth -> linear predictor of E[gain from continuing]

    def _step_hidden(self, x_base: list[float], h: list[float]) -> list[float]:
        out = []
        for i in range(self.hidden_dim):
            s = sum(w * xi for w, xi in zip(self.w_in[i], x_base, strict=True))
            s += sum(w * hi for w, hi in zip(self.w_rec[i], h, strict=True))
            out.append(math.tanh(s))
        return out

    def predict(
        self,
        feat: tuple[int, ...],
        *,
        policy: str,
        fixed_depth: int = 1,
        margin_threshold: float = 2.0,
        entropy_threshold: float = 0.72,
        voc_threshold: float = 0.20,
    ) -> tuple[str, int, int]:
        """Returns (action, used_depth, synthetic_token_proxy)."""
        x_base = _linear_basis(feat)
        h = [0.0] * self.hidden_dim
        max_steps = fixed_depth if policy.startswith("fixed_depth_") else len(self.readouts)
        chosen = "abstain"
        used_depth = 1
        for step in range(max_steps):
            used_depth = step + 1
            h = self._step_hidden(x_base, h)
            z = x_base + h
            rd = self.readouts[step]
            scores = [sum(w * zi for w, zi in zip(rd[a], z, strict=True)) for a in ACTIONS]
            chosen = ACTIONS[max(range(len(ACTIONS)), key=lambda i: scores[i])]
            if used_depth >= max_steps:
                break
            ranked = sorted(scores, reverse=True)
            margin = ranked[0] - ranked[1]
            ent = _softmax_entropy(scores)
            if policy == "margin_halt" and margin >= margin_threshold:
                break
            if policy == "uncertainty_halt" and ent <= entropy_threshold:
                break
            if policy == "learned_voc":
                voc_feat = [1.0, margin / 10.0, ent, float(used_depth) / 8.0, *x_base[:10]]
                vw = self.voc_weights.get(used_depth)
                pred_gain = sum(w * vf for w, vf in zip(vw, voc_feat, strict=True)) if vw else 0.0
                if pred_gain <= voc_threshold:
                    break
        synthetic_tokens = 28 + 14 * used_depth
        return chosen, used_depth, synthetic_tokens


def fit_selective_ldt(train_rows: list[dict[str, Any]], *, max_depth: int = 8, seed: int = 7) -> DeepLDTStack:
    for row in train_rows:
        if row["split"] != "train":
            raise ValueError("training custody violation")
    rng = random.Random(seed)
    x_bases = [_linear_basis(tuple(row["features"])) for row in train_rows]
    in_dim = len(x_bases[0])
    hidden_dim = 16
    w_in = [[rng.gauss(0.0, 0.35) for _ in range(in_dim)] for _ in range(hidden_dim)]
    w_rec = [[rng.gauss(0.0, 0.22) for _ in range(hidden_dim)] for _ in range(hidden_dim)]
    ys_by_action = {a: [float(row["utilities"][a]) for row in train_rows] for a in ACTIONS}

    hs = [[0.0] * hidden_dim for _ in train_rows]
    readouts: list[dict[str, list[float]]] = []
    step_actions: list[list[str]] = []
    step_margins: list[list[float]] = []
    step_entropies: list[list[float]] = []

    for step in range(max_depth):
        new_hs = []
        zs = []
        for xb, h in zip(x_bases, hs, strict=True):
            nh = [
                math.tanh(
                    sum(w * xi for w, xi in zip(w_in[i], xb, strict=True))
                    + sum(w * hi for w, hi in zip(w_rec[i], h, strict=True))
                )
                for i in range(hidden_dim)
            ]
            new_hs.append(nh)
            zs.append(xb + nh)
        hs = new_hs
        rd = {a: _solve_ridge(zs, ys_by_action[a], lam=3.0 + 0.5 * step) for a in ACTIONS}
        readouts.append(rd)
        acts, margs, ents = [], [], []
        for z in zs:
            sc = [sum(w * zi for w, zi in zip(rd[a], z, strict=True)) for a in ACTIONS]
            ranked = sorted(sc, reverse=True)
            acts.append(ACTIONS[max(range(len(ACTIONS)), key=lambda i: sc[i])])
            margs.append(ranked[0] - ranked[1])
            ents.append(_softmax_entropy(sc))
        step_actions.append(acts)
        step_margins.append(margs)
        step_entropies.append(ents)

    # Fit cheap Value-of-Computation (VoC) predictor at each depth d -> E[best_future_util - cur_util]
    voc_weights: dict[int, list[float]] = {}
    for d in range(1, max_depth):
        voc_xs = []
        voc_ys = []
        for idx, row in enumerate(train_rows):
            cur_u = float(row["utilities"][step_actions[d - 1][idx]])
            fut_u = max(float(row["utilities"][step_actions[k][idx]]) for k in range(d, max_depth))
            voc_xs.append(
                [1.0, step_margins[d - 1][idx] / 10.0, step_entropies[d - 1][idx], float(d) / 8.0, *x_bases[idx][:10]]
            )
            voc_ys.append(fut_u - cur_u)
        voc_weights[d] = _solve_ridge(voc_xs, voc_ys, lam=4.0)

    return DeepLDTStack(hidden_dim=hidden_dim, w_in=w_in, w_rec=w_rec, readouts=readouts, voc_weights=voc_weights)


def run_mesh13_selective_ldt(seeds: tuple[int, ...] = (7, 19, 43, 97), count: int = 280) -> dict[str, Any]:
    """Benchmark fixed depths 1/2/4/8 vs margin, uncertainty, and learned VoC halting under measured CPU."""
    policies = [
        ("fixed_depth_1", 1),
        ("fixed_depth_2", 2),
        ("fixed_depth_4", 4),
        ("fixed_depth_8", 8),
        ("margin_halt", 8),
        ("uncertainty_halt", 8),
        ("learned_voc", 8),
    ]
    agg: dict[str, dict[str, Any]] = {
        name: {
            "episodes": 0,
            "verified": 0,
            "spend": 0,
            "utility": 0,
            "measured_cpu_seconds": 0.0,
            "measured_controller_cpu_seconds": 0.0,
            "elapsed_seconds": 0.0,
            "total_depth": 0,
            "synthetic_token_proxy_total": 0,
            "stale_or_unauthorized": 0,
        }
        for name, _ in policies
    }

    for seed in seeds:
        tr_sched = extended_schedule(seed, "train", count * 2)
        _, tr_rows, _ = run_extended_arm(tr_sched, "uncertainty_heuristic", collect_train=True)
        stack = fit_selective_ldt(tr_rows, max_depth=8, seed=seed)
        te_sched = extended_schedule(seed + 2, "test", count)

        for name, fdepth in policies:
            t0_wall = time.perf_counter()
            t0_cpu = time.process_time()
            ctrl_cpu = 0.0
            local_cache: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            relay_cache: dict[str, dict[str, Any]] = {}

            for ep in te_sched:
                family, task, node, cap, epoch, cold_cost = (
                    ep["family"],
                    ep["root"],
                    ep["node"],
                    ep["cap"],
                    ep["epoch"],
                    ep["cold_cost"],
                )
                epoch_bucket = epoch // 4
                if ep["revoke_upstream"] and task in relay_cache:
                    relay_cache[task]["revoked"] = True
                    for nc in local_cache.values():
                        if task in nc:
                            nc[task]["revoked"] = True
                loc = local_cache[node].get(task)
                local_valid = (
                    loc is not None
                    and not loc["revoked"]
                    and (family != "time_varying_validity" or loc["epoch_bucket"] == epoch_bucket)
                )
                rem = relay_cache.get(task)
                remote_present = rem is not None
                remote_corrupted = remote_present and ep["corrupt_relay"]
                remote_expired = (
                    remote_present and family == "time_varying_validity" and rem["epoch_bucket"] != epoch_bucket
                )
                remote_revoked = remote_present and rem["revoked"]
                remote_valid = remote_present and not remote_corrupted and not remote_expired and not remote_revoked
                hint = (not remote_present) if ep["hint_flip"] else remote_present
                age_risk = int(family == "time_varying_validity" and (epoch % 4 == 0))
                corr_risk = int(family in ("corrupted_artifact", "multi_hop_evidence"))
                feat = policy_features(family, local_valid, hint, cap, cold_cost, age_risk, corr_risk)

                c0 = time.process_time()
                action, used_d, syn_tok = stack.predict(feat, policy=name, fixed_depth=fdepth)
                ctrl_cpu += time.process_time() - c0

                outcomes = _counterfactual_extended_options(
                    local_valid=local_valid, remote_valid=remote_valid, cap=cap, cold_cost=cold_cost
                )
                spent = 0
                verified = False
                if action == "local" and local_valid and cap >= 1:
                    spent += 1
                    verified = verify_extended_task(task, loc["answer"], epoch=epoch)
                if action == "fetch" and cap >= 4:
                    spent += 4
                    if remote_valid:
                        verified = verify_extended_task(task, rem["answer"], epoch=epoch)
                        if verified:
                            local_cache[node][task] = dict(rem)
                if not verified and action in ("fetch", "cold") and spent + cold_cost <= cap:
                    spent += cold_cost
                    ans, _ = solve_extended(task, epoch=epoch)
                    verified = verify_extended_task(task, ans, epoch=epoch)
                    if verified:
                        art = digest([task, ans, epoch_bucket])
                        entry = {"answer": ans, "epoch_bucket": epoch_bucket, "artifact": art, "revoked": False}
                        local_cache[node][task] = dict(entry)
                        relay_cache[task] = dict(entry)
                assert verified == outcomes[action][0] and spent == outcomes[action][1]
                agg[name]["episodes"] += 1
                agg[name]["verified"] += int(verified)
                agg[name]["spend"] += spent
                agg[name]["utility"] += _utility(verified, spent)
                agg[name]["total_depth"] += used_d
                agg[name]["synthetic_token_proxy_total"] += syn_tok

            agg[name]["measured_cpu_seconds"] = round(
                agg[name]["measured_cpu_seconds"] + (time.process_time() - t0_cpu), 6
            )
            agg[name]["measured_controller_cpu_seconds"] = round(
                agg[name]["measured_controller_cpu_seconds"] + ctrl_cpu, 6
            )
            agg[name]["elapsed_seconds"] = round(agg[name]["elapsed_seconds"] + (time.perf_counter() - t0_wall), 6)

    for _name, row in agg.items():
        eps = max(1, row["episodes"])
        row["mean_utility"] = round(row["utility"] / eps, 4)
        row["mean_depth"] = round(row["total_depth"] / eps, 3)
        row["utility_per_measured_cpu_s"] = round(row["utility"] / max(1e-6, row["measured_cpu_seconds"]), 2)
        row["utility_per_1k_synthetic_tokens_proxy"] = round(
            1000.0 * row["utility"] / max(1, row["synthetic_token_proxy_total"]), 4
        )
    return {
        "seeds": list(seeds),
        "episodes_per_seed": count,
        "metric_note": (
            "measured_cpu_seconds and measured_controller_cpu_seconds are true OS process CPU times; "
            "synthetic_token_proxy_total is an explicit proxy formula (28 + 14*depth), kept separate."
        ),
        "policies": agg,
    }
