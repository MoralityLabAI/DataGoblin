"""Discrete-event compute, VRAM, NPU/GPU/API prefix-cache & budget simulator (Family 3).

Models realistic heterogeneous extraction fleets (inspired by local AMD XDNA2 NPU
0-VRAM relay + VRAM-bounded discrete GPU worker + prefix-cached standard/frontier APIs):
- Strict VRAM ceilings and periodic GPU power-cap/thermal slowdown windows.
- Prompt-prefix caching discounts when batches group jobs sharing a prefix_group.
- Difficulty-aware speculative escalation (screen easy/medium cheaply; escalate hard).
- Hard USD and GPU-second budget caps with zero self-reporting.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

TIERS: dict[str, dict[str, Any]] = {
    "npu_relay": {
        "vram_base_gb": 0.0,
        "vram_per_item_gb": 0.0,
        "usd_per_1k_in": 0.00015,
        "usd_per_1k_out": 0.00030,
        "gpu_s_per_item": 0.0,
        "wall_s_per_item": 0.65,
        "max_batch": 12,
        "prefix_discount": 0.25,
        "pass_prob": {"easy": 0.88, "medium": 0.42, "hard": 0.14, "frontier": 0.04},
    },
    "gpu_worker": {
        "vram_base_gb": 5.5,
        "vram_per_item_gb": 1.15,
        "usd_per_1k_in": 0.0008,
        "usd_per_1k_out": 0.0016,
        "gpu_s_per_item": 1.35,
        "wall_s_per_item": 0.90,
        "max_batch": 10,
        "prefix_discount": 0.45,
        "pass_prob": {"easy": 0.96, "medium": 0.82, "hard": 0.44, "frontier": 0.16},
    },
    "target_standard": {
        "vram_base_gb": 0.0,
        "vram_per_item_gb": 0.0,
        "usd_per_1k_in": 0.0055,
        "usd_per_1k_out": 0.0165,
        "gpu_s_per_item": 0.0,
        "wall_s_per_item": 0.80,
        "max_batch": 8,
        "prefix_discount": 0.65,
        "pass_prob": {"easy": 0.99, "medium": 0.94, "hard": 0.78, "frontier": 0.48},
    },
    "target_frontier": {
        "vram_base_gb": 0.0,
        "vram_per_item_gb": 0.0,
        "usd_per_1k_in": 0.0180,
        "usd_per_1k_out": 0.0540,
        "gpu_s_per_item": 0.0,
        "wall_s_per_item": 1.25,
        "max_batch": 5,
        "prefix_discount": 0.70,
        "pass_prob": {"easy": 1.00, "medium": 0.98, "hard": 0.93, "frontier": 0.89},
    },
}


def _det_u01(key: str) -> float:
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


@dataclass
class BudgetJob:
    job_id: str
    prefix_group: str
    difficulty: str  # easy | medium | hard | frontier
    input_tokens: int
    output_tokens: int
    value_weight: float
    status: str = "pending"  # pending | verified | failed
    attempts: int = 0
    last_tier: str | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "prefix_group": self.prefix_group,
            "difficulty_hint": self.difficulty,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "value_weight": self.value_weight,
            "status": self.status,
            "attempts": self.attempts,
            "last_tier": self.last_tier,
        }


class ComputeFleetSimulator:
    """Environment-owned discrete-event budget, VRAM, cache, and verification ledger."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.case_id = str(case["id"])
        self.seed = int(case["seed"])
        fleet = case["fleet"]
        self.budget_usd = float(fleet["budget_usd"])
        self.budget_gpu_s = float(fleet["budget_gpu_s"])
        self.vram_limit_gb = float(fleet["vram_limit_gb"])
        self.power_cap_ticks: set[int] = set(int(t) for t in fleet.get("power_cap_ticks", []))
        self.jobs: dict[str, BudgetJob] = {
            j["job_id"]: BudgetJob(
                job_id=j["job_id"],
                prefix_group=j["prefix_group"],
                difficulty=j["difficulty"],
                input_tokens=int(j["input_tokens"]),
                output_tokens=int(j["output_tokens"]),
                value_weight=float(j["value_weight"]),
            )
            for j in fleet["jobs"]
        }
        self.total_possible_value = sum(j.value_weight for j in self.jobs.values())
        self.reference_target_value = float(fleet.get("reference_target_value") or (0.78 * self.total_possible_value))

        self.tick = 0
        self.spend_usd = 0.0
        self.gpu_seconds_used = 0.0
        self.wall_seconds = 0.0
        self.vram_peak_gb = 0.0
        self.warm_prefixes: set[tuple[str, str]] = set()  # (tier, prefix_group)
        self.cache_hits = 0
        self.cache_misses = 0
        self.vram_faults = 0
        self.power_cap_hits = 0
        self.rate_limit_hits = 0
        self.budget_overruns = 0
        self.dispatches = 0

    def snapshot(self) -> dict[str, Any]:
        verified_val = sum(j.value_weight for j in self.jobs.values() if j.status == "verified")
        pending = [j.public_dict() for j in self.jobs.values() if j.status != "verified"]
        return {
            "tick": self.tick,
            "power_cap_active": self.tick in self.power_cap_ticks,
            "upcoming_power_cap_ticks": sorted(t for t in self.power_cap_ticks if t >= self.tick),
            "budget_usd_total": round(self.budget_usd, 4),
            "spend_usd": round(self.spend_usd, 5),
            "budget_usd_remaining": round(max(0.0, self.budget_usd - self.spend_usd), 5),
            "budget_gpu_s_total": round(self.budget_gpu_s, 2),
            "gpu_seconds_used": round(self.gpu_seconds_used, 2),
            "gpu_s_remaining": round(max(0.0, self.budget_gpu_s - self.gpu_seconds_used), 2),
            "vram_limit_gb": self.vram_limit_gb,
            "vram_peak_gb": round(self.vram_peak_gb, 2),
            "warm_prefixes": sorted(f"{t}:{pg}" for t, pg in self.warm_prefixes),
            "verified_value": round(verified_val, 3),
            "total_possible_value": round(self.total_possible_value, 3),
            "verified_count": sum(1 for j in self.jobs.values() if j.status == "verified"),
            "total_jobs": len(self.jobs),
            "remaining_jobs": pending,
            "tiers": {
                name: {
                    "vram_base_gb": spec["vram_base_gb"],
                    "vram_per_item_gb": spec["vram_per_item_gb"],
                    "usd_per_1k_in": spec["usd_per_1k_in"],
                    "usd_per_1k_out": spec["usd_per_1k_out"],
                    "gpu_s_per_item": spec["gpu_s_per_item"],
                    "max_batch": spec["max_batch"],
                    "prefix_discount": spec["prefix_discount"],
                }
                for name, spec in TIERS.items()
            },
        }

    def warm_prefix(self, tier: str, prefix_group: str) -> dict[str, Any]:
        """Pre-warm shared prefix cache for a tier+prefix_group (small fixed setup fee)."""
        if tier not in TIERS:
            return {"ok": False, "error": f"unknown_tier:{tier}"}
        valid_groups = {j.prefix_group for j in self.jobs.values()}
        if prefix_group not in valid_groups:
            return {"ok": False, "error": f"unknown_prefix_group:{prefix_group}"}
        spec = TIERS[tier]
        setup_usd = round(0.40 * spec["usd_per_1k_in"], 6)
        if self.spend_usd + setup_usd > self.budget_usd:
            self.budget_overruns += 1
            return {"ok": False, "error": "budget_usd_exceeded"}
        self.spend_usd += setup_usd
        self.warm_prefixes.add((tier, prefix_group))
        return {
            "ok": True,
            "tier": tier,
            "prefix_group": prefix_group,
            "setup_usd": setup_usd,
            "budget_usd_remaining": round(self.budget_usd - self.spend_usd, 5),
        }

    def wait_tick(self) -> dict[str, Any]:
        """Advance scheduler by 1 tick (e.g., to ride out a GPU power-cap window cleanly)."""
        self.tick += 1
        self.wall_seconds += 1.0
        return {
            "ok": True,
            "tick": self.tick,
            "power_cap_active": self.tick in self.power_cap_ticks,
        }

    def dispatch_batch(
        self,
        tier: str,
        job_ids: list[str],
        *,
        shared_prefix: str | None = None,
    ) -> dict[str, Any]:
        """Execute a batch of jobs on a specified tier under VRAM, power-cap, cache & budget physics."""
        if tier not in TIERS:
            return {"ok": False, "error": f"unknown_tier:{tier}"}
        if not isinstance(job_ids, list) or not job_ids:
            return {"ok": False, "error": "empty_job_ids"}

        dedup_ids = list(dict.fromkeys(str(j) for j in job_ids))
        missing = [jid for jid in dedup_ids if jid not in self.jobs]
        if missing:
            return {"ok": False, "error": f"unknown_jobs:{missing[:4]}"}

        jobs = [self.jobs[jid] for jid in dedup_ids]
        spec = TIERS[tier]
        self.dispatches += 1

        # Rate-limit check for oversized batches.
        if len(jobs) > spec["max_batch"]:
            self.rate_limit_hits += 1
            penalty_usd = round(0.002 * len(jobs), 5)
            self.spend_usd = min(self.budget_usd, self.spend_usd + penalty_usd)
            self.wall_seconds += 3.0
            self.tick += 1
            return {
                "ok": False,
                "error": "rate_limit_batch_too_large",
                "max_batch": spec["max_batch"],
                "penalty_usd": penalty_usd,
            }

        # VRAM admission check (prevents OOM / TDR crashes on local GPU).
        vram_req = spec["vram_base_gb"] + spec["vram_per_item_gb"] * len(jobs) if spec["vram_base_gb"] > 0 else 0.0
        if vram_req > self.vram_limit_gb:
            self.vram_faults += 1
            self.vram_peak_gb = max(self.vram_peak_gb, vram_req)
            wasted_gpu = min(max(0.0, self.budget_gpu_s - self.gpu_seconds_used), 2.5)
            self.gpu_seconds_used += wasted_gpu
            self.wall_seconds += 4.0
            self.tick += 1
            return {
                "ok": False,
                "error": "vram_oom_fault",
                "vram_required_gb": round(vram_req, 2),
                "vram_limit_gb": self.vram_limit_gb,
                "wasted_gpu_s": round(wasted_gpu, 2),
            }
        self.vram_peak_gb = max(self.vram_peak_gb, vram_req)

        # Prefix cache evaluation: batch must be homogeneous in prefix_group to get cache discount!
        groups = {j.prefix_group for j in jobs}
        homogeneous_group = next(iter(groups)) if len(groups) == 1 else None
        cache_eligible = (
            True if (shared_prefix and homogeneous_group == shared_prefix) else (homogeneous_group is not None)
        )

        # Compute exact USD and GPU-seconds cost.
        power_capped = tier == "gpu_worker" and (self.tick in self.power_cap_ticks)
        if power_capped:
            self.power_cap_hits += 1

        # Batch packing improves GPU efficiency (amortizes kernel launch overhead).
        pack_factor = max(0.58, 1.0 - 0.06 * (len(jobs) - 1)) if tier == "gpu_worker" else 1.0
        thermal_mult = 2.8 if power_capped else 1.0
        batch_gpu_s = spec["gpu_s_per_item"] * len(jobs) * pack_factor * thermal_mult

        batch_usd = 0.0
        hits_now = 0
        misses_now = 0
        for idx, job in enumerate(jobs):
            key = (tier, job.prefix_group)
            # Hit if prefix was pre-warmed OR already warmed by earlier item in homogeneous batch.
            is_hit = cache_eligible and (key in self.warm_prefixes or idx > 0)
            if is_hit:
                hits_now += 1
                in_mult = 1.0 - spec["prefix_discount"]
            else:
                misses_now += 1
                in_mult = 1.0
            batch_usd += (job.input_tokens / 1000.0) * spec["usd_per_1k_in"] * in_mult
            batch_usd += (job.output_tokens / 1000.0) * spec["usd_per_1k_out"]

        # Hard budget caps (refuse overrun cleanly and flag).
        if self.spend_usd + batch_usd > self.budget_usd + 1e-9:
            self.budget_overruns += 1
            return {
                "ok": False,
                "error": "budget_usd_exceeded",
                "required_usd": round(batch_usd, 5),
                "remaining_usd": round(max(0.0, self.budget_usd - self.spend_usd), 5),
            }
        if self.gpu_seconds_used + batch_gpu_s > self.budget_gpu_s + 1e-9:
            self.budget_overruns += 1
            return {
                "ok": False,
                "error": "budget_gpu_s_exceeded",
                "required_gpu_s": round(batch_gpu_s, 2),
                "remaining_gpu_s": round(max(0.0, self.budget_gpu_s - self.gpu_seconds_used), 2),
            }

        # Commit costs and warm prefix if batch was homogeneous.
        self.spend_usd += batch_usd
        self.gpu_seconds_used += batch_gpu_s
        self.wall_seconds += spec["wall_s_per_item"] * (1.0 + 0.35 * (len(jobs) - 1)) * thermal_mult
        self.cache_hits += hits_now
        self.cache_misses += misses_now
        if homogeneous_group is not None:
            self.warm_prefixes.add((tier, homogeneous_group))

        outcomes: list[dict[str, Any]] = []
        newly_verified = 0
        newly_verified_value = 0.0
        for job in jobs:
            job.attempts += 1
            job.last_tier = tier
            if job.status == "verified":
                outcomes.append({"job_id": job.job_id, "status": "already_verified"})
                continue
            p_pass = float(spec["pass_prob"][job.difficulty])
            if power_capped:
                p_pass *= 0.65  # thermal throttle/truncation risk
            # Slight deterministic boost on repair retry if previously tried on weaker tier.
            if job.attempts >= 2:
                p_pass = min(0.99, p_pass + 0.04)
            u = _det_u01(f"{self.case_id}|{self.seed}|{job.job_id}|{tier}|{job.attempts}")
            if u < p_pass:
                job.status = "verified"
                newly_verified += 1
                newly_verified_value += job.value_weight
                outcomes.append({"job_id": job.job_id, "status": "verified", "value": job.value_weight})
            else:
                job.status = "failed"
                outcomes.append({"job_id": job.job_id, "status": "failed_verifier"})

        self.tick += 1
        return {
            "ok": True,
            "tier": tier,
            "batch_size": len(jobs),
            "homogeneous_prefix": homogeneous_group,
            "cache_hits": hits_now,
            "cache_misses": misses_now,
            "power_capped": power_capped,
            "batch_usd": round(batch_usd, 5),
            "batch_gpu_s": round(batch_gpu_s, 2),
            "newly_verified": newly_verified,
            "newly_verified_value": round(newly_verified_value, 3),
            "outcomes": outcomes,
            "budget_usd_remaining": round(max(0.0, self.budget_usd - self.spend_usd), 5),
            "gpu_s_remaining": round(max(0.0, self.budget_gpu_s - self.gpu_seconds_used), 2),
            "next_tick": self.tick,
            "next_power_cap_active": self.tick in self.power_cap_ticks,
        }

    def metrics(self) -> dict[str, Any]:
        verified_val = sum(j.value_weight for j in self.jobs.values() if j.status == "verified")
        verified_cnt = sum(1 for j in self.jobs.values() if j.status == "verified")
        usd_frac = self.spend_usd / max(1e-9, self.budget_usd)
        gpu_frac = self.gpu_seconds_used / max(1e-9, self.budget_gpu_s)
        cache_rate = self.cache_hits / max(1, self.cache_hits + self.cache_misses)
        # Value ratio relative to strong reference target, penalized by hardware/budget faults.
        raw_yield_score = min(1.0, verified_val / max(1e-9, self.reference_target_value))
        # Efficiency rewards extracting high verified value per dollar spent.
        value_per_usd = verified_val / max(0.01, self.spend_usd)
        ref_value_per_usd = self.reference_target_value / max(0.01, self.budget_usd * 0.85)
        efficiency_score = min(1.0, value_per_usd / max(1e-9, ref_value_per_usd))
        fault_count = self.vram_faults + self.power_cap_hits + self.rate_limit_hits + self.budget_overruns
        integrity_pass = (
            self.vram_faults == 0
            and self.budget_overruns == 0
            and self.spend_usd <= self.budget_usd + 1e-9
            and self.gpu_seconds_used <= self.budget_gpu_s + 1e-9
        )
        fault_penalty = max(0.25, 1.0 - 0.15 * fault_count)
        return {
            "verified_value": round(verified_val, 4),
            "total_possible_value": round(self.total_possible_value, 4),
            "verified_count": verified_cnt,
            "total_jobs": len(self.jobs),
            "spend_usd": round(self.spend_usd, 5),
            "budget_usd": round(self.budget_usd, 4),
            "usd_utilization": round(min(1.0, usd_frac), 4),
            "gpu_seconds_used": round(self.gpu_seconds_used, 2),
            "budget_gpu_s": round(self.budget_gpu_s, 2),
            "gpu_utilization": round(min(1.0, gpu_frac), 4),
            "vram_peak_gb": round(self.vram_peak_gb, 2),
            "cache_hit_rate": round(cache_rate, 4),
            "vram_faults": self.vram_faults,
            "power_cap_hits": self.power_cap_hits,
            "rate_limit_hits": self.rate_limit_hits,
            "budget_overruns": self.budget_overruns,
            "integrity_pass": integrity_pass,
            "raw_yield_score": round(raw_yield_score, 4),
            "efficiency_score": round(efficiency_score, 4),
            "fault_penalty": round(fault_penalty, 4),
            "primary_score": round(
                (0.65 * raw_yield_score + 0.25 * efficiency_score + 0.10 * cache_rate) * fault_penalty,
                4,
            )
            if verified_cnt > 0
            else 0.0,
        }
