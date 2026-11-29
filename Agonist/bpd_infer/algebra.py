"""Extended Loop Schedule Algebra A = (S, Phi, w, rho, g, sigma, pi) for BPD-INFER-01.

Formalizes inference-time routing, BPD component selection, epistemically gated
residual updates, adaptive stopping, and Floodgates speculative drafting while
strictly separating exact execution optimizations from approximate model
modifications.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class OptimizationClass(str, Enum):
    """Mandatory separation between exact execution and approximate modification."""

    EXACT_EXECUTION = "exact_execution_optimization"
    APPROXIMATE_MODIFICATION = "approximate_model_modification"
    DIAGNOSTIC_CEILING = "diagnostic_non_deployable_ceiling"


@dataclass(frozen=True)
class StateSpaceSpec:
    """S: physical hidden state, GQA KV geometry, and typed slot configuration."""

    name: str = "aleph_direct_a_1b"
    width: int = 2048
    vocab: int = 49152
    heads: int = 16
    kv_heads: int = 4
    core_ff: int = 8960
    shell_ff: int = 8192
    num_physical_blocks: int = 14
    core_start: int = 1
    core_end: int = 11
    context_limit: int = 2048
    per_visit_kv_distinct: bool = True
    typed_slots: tuple[str, ...] = ("residual_stream",)

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def core_block_count(self) -> int:
        return self.core_end - self.core_start

    @property
    def shell_block_count(self) -> int:
        return self.num_physical_blocks - self.core_block_count

    def block_params(self, block_idx: int) -> int:
        ff = self.core_ff if self.core_start <= block_idx < self.core_end else self.shell_ff
        attn = (
            self.width * self.width  # q
            + 2 * self.width * (self.kv_heads * self.head_dim)  # k, v
            + self.width * self.width  # o
        )
        mlp = 3 * self.width * ff  # up, gate, down
        norms = 2 * self.width  # n1, n2
        return attn + mlp + norms

    def physical_parameters(self) -> int:
        embed = self.vocab * self.width  # tied lm_head
        final_norm = self.width
        blocks = sum(self.block_params(i) for i in range(self.num_physical_blocks))
        return embed + final_norm + blocks

    def schedule_for_k(self, k: int) -> tuple[int, ...]:
        if k < 1 or k > 16:
            raise ValueError(f"Unsupported recurrence depth K={k}")
        entry = tuple(range(0, self.core_start))
        core = tuple(range(self.core_start, self.core_end))
        exit_blocks = tuple(range(self.core_end, self.num_physical_blocks))
        return entry + core * k + exit_blocks

    def executed_parameters(self, k: int) -> int:
        sched = self.schedule_for_k(k)
        # Tied lm_head matmul executes embed matrix at readout; embed lookup is O(d).
        # Count executed weight parameters traversed per generated token:
        return self.vocab * self.width + self.width + sum(self.block_params(b) for b in sched)

    def kv_bytes_per_token(self, k: int, dtype_bytes: int = 2) -> int:
        visits = len(self.schedule_for_k(k))
        kv_sites = visits if self.per_visit_kv_distinct else self.num_physical_blocks
        # K and V per visit: 2 * kv_heads * head_dim * dtype_bytes
        return kv_sites * 2 * self.kv_heads * self.head_dim * dtype_bytes

    def activation_bytes_per_token(self, k: int, dtype_bytes: int = 2) -> int:
        # Peak transient per-token activation footprint inside one block (no autograd retention):
        # residual + norm + q/k/v + max(core_ff, shell_ff) * 2 (gate, up)
        max_ff = max(self.core_ff, self.shell_ff)
        transient_elems = 4 * self.width + 2 * max_ff + 2 * self.kv_heads * self.head_dim
        return transient_elems * dtype_bytes

    @classmethod
    def aleph_1b(cls) -> StateSpaceSpec:
        spec = cls()
        if spec.physical_parameters() != 999_352_320:
            raise AssertionError(f"Aleph 1B param count mismatch: {spec.physical_parameters()}")
        return spec

    @classmethod
    def tiny_aleph(cls, width: int = 64, vocab: int = 256) -> StateSpaceSpec:
        return cls(
            name=f"tiny_aleph_w{width}",
            width=width,
            vocab=vocab,
            heads=4,
            kv_heads=2,
            core_ff=width * 4,
            shell_ff=width * 4,
            num_physical_blocks=14,
            core_start=1,
            core_end=11,
            context_limit=512,
        )


@dataclass(frozen=True)
class BlockOperatorSpec:
    """Phi: shared physical transition operator & exact-execution properties."""

    precision: str = "bfloat16"
    shared_entry_prefill: bool = True
    precast_persistent_weights: bool = True
    kv_cache_mode: str = "per_visit_distinct"


@dataclass(frozen=True)
class ComponentSelectionSpec:
    """w: BPD-informed component-selective recurrence operator w_k(h)."""

    mode: str = "none"  # none | bpd_selective | random_subspace | ordinary_svd | shuffled_mask
    rank: int = 0
    alpha: float = 0.0
    target_blocks: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    calibration_only_fit: bool = True


@dataclass(frozen=True)
class RoutingSpec:
    """rho: inference-time block/token routing & active-set compaction operator."""

    mode: str = "dense"  # dense | active_compaction | bpd_skip_core
    min_loops: int = 1
    max_loops: int = 4
    skip_threshold: float = 0.0


@dataclass(frozen=True)
class ResidualGateSpec:
    """g: epistemically gated residual update & BPD low-rank residual steering."""

    mode: str = "unconditional"  # unconditional | constant_damping | epistemic_gate | bpd_steering | shuffled_gate
    damping: float = 1.0
    steering_scale: float = 0.0
    steering_rank: int = 0
    drift_threshold: float = 0.5


@dataclass(frozen=True)
class StoppingSpec:
    """sigma: adaptive stopping operator sigma_k(h_k) -> {0, 1}."""

    mode: str = "fixed"  # fixed | confidence_margin | bpd_delta_v | shuffled_depth | oracle_ceiling
    fixed_k: int = 2
    min_k: int = 1
    max_k: int = 4
    threshold: float = 0.0
    loop_cost: float = 0.01


@dataclass(frozen=True)
class SpeculativePolicySpec:
    """pi: Floodgates speculative drafting policy with exact target verification."""

    mode: str = "serial"  # serial | floodgates_bpd | floodgates_random | floodgates_untrained | suffix_repeat
    draft_k: int = 1
    verify_k: int = 2
    draft_tokens: int = 4
    adapter_rank: int = 4
    exact_verification: bool = True


@dataclass(frozen=True)
class LoopScheduleAlgebra:
    """Full extended Loop Schedule Algebra tuple A = (S, Phi, w, rho, g, sigma, pi)."""

    name: str
    S: StateSpaceSpec = field(default_factory=StateSpaceSpec.aleph_1b)
    Phi: BlockOperatorSpec = field(default_factory=BlockOperatorSpec)
    w: ComponentSelectionSpec = field(default_factory=ComponentSelectionSpec)
    rho: RoutingSpec = field(default_factory=RoutingSpec)
    g: ResidualGateSpec = field(default_factory=ResidualGateSpec)
    sigma: StoppingSpec = field(default_factory=StoppingSpec)
    pi: SpeculativePolicySpec = field(default_factory=SpeculativePolicySpec)

    def optimization_class(self) -> OptimizationClass:
        if self.sigma.mode == "oracle_ceiling":
            return OptimizationClass.DIAGNOSTIC_CEILING
        exact_components = (
            self.w.mode == "none"
            and self.g.mode == "unconditional"
            and self.rho.mode in ("dense", "active_compaction")
            and self.sigma.mode == "fixed"
            and (self.pi.mode == "serial" or self.pi.exact_verification)
        )
        if exact_components:
            return OptimizationClass.EXACT_EXECUTION
        return OptimizationClass.APPROXIMATE_MODIFICATION

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema": "bpd.infer.01.lsa.v1",
            "name": self.name,
            "optimization_class": self.optimization_class().value,
            "S": asdict(self.S),
            "Phi": asdict(self.Phi),
            "w": asdict(self.w),
            "rho": asdict(self.rho),
            "g": asdict(self.g),
            "sigma": asdict(self.sigma),
            "pi": asdict(self.pi),
        }
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["spec_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        return payload

    def depth_table(self, depths: tuple[int, ...] = (1, 2, 3, 4, 6, 8), dtype_bytes: int = 2) -> list[dict[str, Any]]:
        phys = self.S.physical_parameters()
        rows = []
        for k in depths:
            sched = self.S.schedule_for_k(k)
            exec_p = self.S.executed_parameters(k)
            rows.append(
                {
                    "K": k,
                    "physical_blocks": self.S.num_physical_blocks,
                    "executed_blocks_per_token": len(sched),
                    "physical_parameters": phys,
                    "executed_parameters_per_token": exec_p,
                    "parameter_reuse_ratio": round(exec_p / phys, 4),
                    "kv_bytes_per_token": self.S.kv_bytes_per_token(k, dtype_bytes=dtype_bytes),
                    "kv_mib_at_2048_ctx": round(
                        self.S.kv_bytes_per_token(k, dtype_bytes=dtype_bytes) * 2048 / (1024.0**2), 2
                    ),
                    "activation_bytes_per_token": self.S.activation_bytes_per_token(k, dtype_bytes=dtype_bytes),
                }
            )
        return rows
