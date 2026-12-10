"""DG-CUDA-04A Phase E: strictly read-only native Floodgates observer & seeded spectral BPD/VPD stats.

Observes native functional Direct-A block visits (schedule(2, 1): 24 executed visits across 14
physical blocks) in an isolated evaluation pass without mutating activations, logits, gradients,
or KV semantics. Uses deterministic seeded random projections with calibrated fidelity and
distinguishes paired token-aligned cross-visit cosine from mean-direction cosine.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]


def block_site(physical_block: int) -> str:
    if physical_block == 0:
        return "input_shell"
    if 1 <= physical_block <= 10:
        return "core"
    if physical_block in (11, 12):
        return "answer"
    if physical_block == 13:
        return "output_shell"
    raise ValueError(f"physical_block out of pinned 0..13 range: {physical_block}")


def site_family(site: str) -> str:
    """Group into recurrent BPD (core blocks 1..10) vs fixed-depth VPD (shells & answer)."""
    return "recurrent_bpd" if site == "core" else "fixed_depth_vpd"


def seeded_projection_matrix(in_dim: int, sketch_dim: int, *, seed: int = 20261208) -> torch.Tensor:
    """Deterministic seeded dense Gaussian projection R in R^{in_dim x sketch_dim}, scaled 1/sqrt(k)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((in_dim, sketch_dim), generator=gen, dtype=torch.float32) / math.sqrt(sketch_dim)


def projection_fidelity(hidden: torch.Tensor, *, sketch_dim: int, seed: int = 20261208) -> dict[str, float]:
    """Quantify seeded random projection fidelity vs exact centered covariance on a calibration batch."""
    with torch.no_grad():
        x = hidden.detach().to(device="cpu", dtype=torch.float32).reshape(-1, hidden.shape[-1])
        if x.shape[0] < 2:
            raise ValueError("need at least 2 tokens to compute centered covariance fidelity")
        xc = x - x.mean(dim=0, keepdim=True)
        cov_exact = (xc.T @ xc) / float(xc.shape[0])
        eig_exact = torch.linalg.eigvalsh(cov_exact).clamp(min=0.0)
        trace_exact = float(eig_exact.sum().item())

        proj = seeded_projection_matrix(x.shape[-1], sketch_dim, seed=seed)
        xp = xc @ proj
        cov_proj = (xp.T @ xp) / float(xp.shape[0])
        eig_proj = torch.linalg.eigvalsh(cov_proj).clamp(min=0.0)
        trace_proj = float(eig_proj.sum().item())

        def _eff_rank(eigs: torch.Tensor, total: float) -> float:
            if total <= 0.0:
                return 0.0
            p = (eigs / total).clamp(min=1e-12)
            return math.exp(float(-(p * p.log()).sum().item()))

        er_exact = _eff_rank(eig_exact, trace_exact)
        er_proj = _eff_rank(eig_proj, trace_proj)
        return {
            "in_dim": float(x.shape[-1]),
            "sketch_dim": float(sketch_dim),
            "trace_exact": trace_exact,
            "trace_projected": trace_proj,
            "trace_rel_error": abs(trace_proj - trace_exact) / max(trace_exact, 1e-12),
            "eff_rank_exact": er_exact,
            "eff_rank_projected": er_proj,
            "eff_rank_rel_error": abs(er_proj - er_exact) / max(er_exact, 1e-12),
        }


@dataclass
class StreamingSiteStats:
    """Bounded-memory streaming centered covariance via seeded random projection (O(k^2) FP32)."""

    physical_block: int
    visit: int
    site: str
    family: str
    sketch_dim: int
    token_count: int = 0
    masked_count: int = 0
    sum_sq_norm: float = 0.0
    max_norm: float = 0.0
    gram: torch.Tensor | None = field(default=None, repr=False)
    sum_proj: torch.Tensor | None = field(default=None, repr=False)

    def update(self, valid_proj: torch.Tensor, valid_norms: torch.Tensor, masked_count: int) -> None:
        n = int(valid_proj.shape[0])
        self.masked_count += int(masked_count)
        if n == 0:
            return
        self.token_count += n
        self.sum_sq_norm += float(valid_norms.square().sum().item())
        self.max_norm = max(self.max_norm, float(valid_norms.max().item()))
        k = valid_proj.shape[-1]
        if self.gram is None:
            self.gram = torch.zeros((k, k), dtype=torch.float32)
            self.sum_proj = torch.zeros(k, dtype=torch.float32)
        self.gram.add_(valid_proj.T @ valid_proj)
        self.sum_proj.add_(valid_proj.sum(dim=0))

    def summary(self) -> dict[str, Any]:
        if self.token_count == 0 or self.gram is None or self.sum_proj is None:
            return {
                "physical_block": self.physical_block,
                "visit": self.visit,
                "site": self.site,
                "family": self.family,
                "token_count": 0,
                "masked_count": self.masked_count,
                "rms_norm": 0.0,
                "max_norm": 0.0,
                "centered_effective_spectral_rank": 0.0,
                "centered_top_singular_value": 0.0,
            }
        mean = self.sum_proj / float(self.token_count)
        cov = (self.gram / float(self.token_count)) - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        total = float(eigvals.sum().item())
        if total > 0.0:
            probs = (eigvals / total).clamp(min=1e-12)
            eff_rank = math.exp(float(-(probs * probs.log()).sum().item()))
            top_sv = math.sqrt(float(eigvals[-1].item()))
        else:
            eff_rank = 0.0
            top_sv = 0.0
        return {
            "physical_block": self.physical_block,
            "visit": self.visit,
            "site": self.site,
            "family": self.family,
            "token_count": self.token_count,
            "masked_count": self.masked_count,
            "rms_norm": math.sqrt(self.sum_sq_norm / self.token_count),
            "max_norm": self.max_norm,
            "centered_effective_spectral_rank": eff_rank,
            "centered_top_singular_value": top_sv,
        }


class FloodgatesSpectralCollector:
    """Strictly read-only collector keyed by (physical_block, visit) with paired cross-visit cosine."""

    def __init__(self, *, sketch_dim: int = 64, projection_seed: int = 20261208) -> None:
        if not 1 <= sketch_dim <= 256:
            raise ValueError("sketch_dim must be in [1, 256] to bound streaming memory")
        self.sketch_dim = sketch_dim
        self.projection_seed = int(projection_seed)
        self.stats: dict[tuple[int, int], StreamingSiteStats] = {}
        self.executed_visits: list[tuple[int, int]] = []
        self._visit_counter: dict[int, int] = {}
        self._active_mask: torch.Tensor | None = None
        self._proj_cache: dict[int, torch.Tensor] = {}
        # Transient per-forward visit-1 unit-normalized sketches for paired token cosine (cleared on begin_forward)
        self._v1_unit_cache: dict[int, torch.Tensor] = {}
        self._paired_cos_sum: dict[int, float] = {}
        self._paired_cos_cnt: dict[int, int] = {}

    def _proj_for(self, in_dim: int) -> torch.Tensor:
        if in_dim not in self._proj_cache:
            self._proj_cache[in_dim] = seeded_projection_matrix(in_dim, self.sketch_dim, seed=self.projection_seed)
        return self._proj_cache[in_dim]

    def begin_forward(self, mask: torch.Tensor | None = None) -> None:
        """Reset per-forward visit counters and clear transient visit-1 paired cache."""
        self._visit_counter.clear()
        self._v1_unit_cache.clear()
        self._active_mask = mask

    def observe(self, physical_block: int, hidden: torch.Tensor, *, mask: torch.Tensor | None = None) -> None:
        """Record one read-only observation of a physical block's output without retaining raw activations."""
        site = block_site(physical_block)
        visit = self._visit_counter.get(physical_block, 0) + 1
        self._visit_counter[physical_block] = visit
        self.executed_visits.append((physical_block, visit))
        key = (physical_block, visit)
        if key not in self.stats:
            self.stats[key] = StreamingSiteStats(
                physical_block=physical_block,
                visit=visit,
                site=site,
                family=site_family(site),
                sketch_dim=self.sketch_dim,
            )
        use_mask = mask if mask is not None else self._active_mask
        with torch.no_grad():
            x = hidden.detach().to(device="cpu", dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            b, t, d = x.shape
            if use_mask is not None:
                m = use_mask.detach().to(device="cpu", dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0)
                if m.shape != (b, t):
                    raise ValueError(f"mask shape {tuple(m.shape)} != hidden (B, T) {(b, t)}")
                valid = x[m]
                masked_cnt = int((~m).sum().item())
            else:
                valid = x.reshape(-1, d)
                masked_cnt = 0
            norms = torch.linalg.vector_norm(valid, dim=-1) if valid.shape[0] > 0 else torch.empty(0)
            proj = valid @ self._proj_for(d) if valid.shape[0] > 0 else torch.empty((0, self.sketch_dim))
            self.stats[key].update(proj, norms, masked_cnt)

            # Paired token-aligned cross-visit cosine on recurrent core blocks (1..10)
            if site == "core" and valid.shape[0] > 0:
                unit = proj / torch.linalg.vector_norm(proj, dim=-1, keepdim=True).clamp(min=1e-12)
                if visit == 1:
                    self._v1_unit_cache[physical_block] = unit
                elif visit == 2 and physical_block in self._v1_unit_cache:
                    v1 = self._v1_unit_cache.pop(physical_block)
                    if v1.shape == unit.shape:
                        cos = (v1 * unit).sum(dim=-1)
                        self._paired_cos_sum[physical_block] = (
                            self._paired_cos_sum.get(physical_block, 0.0) + float(cos.sum().item())
                        )
                        self._paired_cos_cnt[physical_block] = self._paired_cos_cnt.get(physical_block, 0) + int(
                            cos.numel()
                        )

    def mean_direction_cross_visit_cosine(self) -> dict[int, float]:
        """Cosine similarity of mean projected directions between visit 1 and visit 2 (distinct from paired cosine)."""
        out: dict[int, float] = {}
        for blk in range(1, 11):
            s1 = self.stats.get((blk, 1))
            s2 = self.stats.get((blk, 2))
            if s1 is None or s2 is None or s1.sum_proj is None or s2.sum_proj is None:
                continue
            n1 = float(torch.linalg.vector_norm(s1.sum_proj).item())
            n2 = float(torch.linalg.vector_norm(s2.sum_proj).item())
            if n1 > 0.0 and n2 > 0.0:
                out[blk] = float(torch.dot(s1.sum_proj, s2.sum_proj).item() / (n1 * n2))
        return out

    def paired_cross_visit_cosine(self) -> dict[int, float]:
        """Token-aligned paired cosine similarity between visit 1 and visit 2 on recurrent core blocks."""
        return {
            blk: self._paired_cos_sum[blk] / float(self._paired_cos_cnt[blk])
            for blk in sorted(self._paired_cos_cnt)
            if self._paired_cos_cnt[blk] > 0
        }

    def export_report(self) -> dict[str, Any]:
        sites = [self.stats[k].summary() for k in sorted(self.stats)]
        bpd = [s for s in sites if s["family"] == "recurrent_bpd"]
        vpd = [s for s in sites if s["family"] == "fixed_depth_vpd"]
        return {
            "schema": "aleph.floodgates-spectral-summary.v2",
            "read_only": True,
            "projection": {
                "kind": "seeded_gaussian_random_projection",
                "sketch_dim": self.sketch_dim,
                "seed": self.projection_seed,
                "centered_covariance": True,
            },
            "executed_visit_count": len(self.executed_visits),
            "recurrent_bpd_sites": bpd,
            "fixed_depth_vpd_sites": vpd,
            "core_paired_token_cross_visit_cosine": self.paired_cross_visit_cosine(),
            "core_mean_direction_cross_visit_cosine": self.mean_direction_cross_visit_cosine(),
        }


def make_observed_native_loss_fn(
    net: torch.nn.Module,
    collector: FloodgatesSpectralCollector,
) -> Any:
    """Isolated read-only native Direct-A forward+loss observer matching tpu_backend._tpu_block_op.

    Observes every executed block visit output directly in the pinned schedule(2, 1) (24 visits
    across 14 physical blocks) without modifying make_tpu_loss_fn, Block.forward, or KV semantics.
    For isolated evaluation passes only; never use during remat/training.
    """
    for rel in (
        "training/aleph_next/continuation10b",
        "training/aleph_rlt_placement",
        "training/aleph_next/candidate01",
    ):
        p = str(ROOT / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    from packing import sdpa_mask
    from restart import schedule
    from tpu_backend import _tpu_block_op, _tpu_head_loss_op

    def _observed_fwd(ids: torch.Tensor, pos: torch.Tensor, seg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        collector.begin_forward(mask=(y != -100))
        h = net.embed(ids).float()
        mask = sdpa_mask(seg)
        for i in schedule(2, 1):
            blk = net.blocks[i]
            h = _tpu_block_op(
                h,
                pos,
                mask,
                blk.n1,
                blk.q.weight,
                blk.kp.weight,
                blk.v.weight,
                blk.o.weight,
                blk.n2,
                blk.gate.weight,
                blk.up.weight,
                blk.down.weight,
                blk.h,
                blk.kv,
                blk.k,
            )
            collector.observe(i, h)
        return _tpu_head_loss_op(h, net.norm, net.embed.weight, y)

    return _observed_fwd
