"""DG-CUDA-04 Phase E: strictly read-only Floodgates extraction hooks & streaming BPD/VPD stats.

Indexed by (physical_block, recurrent_visit, pass_idx, token_position, mask) for Aleph's pinned
Direct-A R=2, S=1 schedule (14 physical blocks: input_shell 0, recurrent core 1..10 x2 visits,
answer 11..12, output_shell 13). Never mutates forward activations, gradients, or KV cache, and
never persists raw full-sequence activations by default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch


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
    """Group into recurrent BPD (core) vs fixed-depth VPD (input/answer/output shells)."""
    return "recurrent_bpd" if site == "core" else "fixed_depth_vpd"


@dataclass
class StreamingSiteStats:
    """Bounded-memory streaming covariance/spectral summary (sketch_dim x sketch_dim FP32)."""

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
    mean_dir: torch.Tensor | None = field(default=None, repr=False)

    def update(self, hidden: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Observe detached hidden states [B, T, D] without mutating inputs or retaining graphs."""
        with torch.no_grad():
            x = hidden.detach().to(device="cpu", dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            b, t, d = x.shape
            if mask is not None:
                m = mask.detach().to(device="cpu", dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0)
                if m.shape != (b, t):
                    raise ValueError(f"mask shape {tuple(m.shape)} != hidden (B, T) {(b, t)}")
                valid = x[m]
                self.masked_count += int((~m).sum().item())
            else:
                valid = x.reshape(-1, d)
            n = int(valid.shape[0])
            if n == 0:
                return
            norms = torch.linalg.vector_norm(valid, dim=-1)
            self.token_count += n
            self.sum_sq_norm += float(norms.square().sum().item())
            self.max_norm = max(self.max_norm, float(norms.max().item()))

            # Deterministic bounded sketch projection (first k dims if d > sketch_dim) for O(k^2) Gram
            k = min(d, self.sketch_dim)
            proj = valid[:, :k]
            if self.gram is None:
                self.gram = torch.zeros((k, k), dtype=torch.float32)
                self.mean_dir = torch.zeros(k, dtype=torch.float32)
            self.gram.add_(proj.T @ proj)
            self.mean_dir.add_(proj.sum(dim=0))

    def summary(self) -> dict[str, Any]:
        if self.token_count == 0 or self.gram is None:
            return {
                "physical_block": self.physical_block,
                "visit": self.visit,
                "site": self.site,
                "family": self.family,
                "token_count": 0,
                "masked_count": self.masked_count,
                "rms_norm": 0.0,
                "max_norm": 0.0,
                "effective_spectral_rank": 0.0,
                "top_singular_value": 0.0,
            }
        cov = self.gram / float(self.token_count)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        total = float(eigvals.sum().item())
        if total > 0.0:
            probs = (eigvals / total).clamp(min=1e-12)
            entropy = float(-(probs * probs.log()).sum().item())
            eff_rank = math.exp(entropy)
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
            "effective_spectral_rank": eff_rank,
            "top_singular_value": top_sv,
        }


class FloodgatesSpectralCollector:
    """Read-only collector keyed by (physical_block, visit) for recurrent BPD and fixed-depth VPD."""

    def __init__(self, *, sketch_dim: int = 64) -> None:
        if not 1 <= sketch_dim <= 256:
            raise ValueError("sketch_dim must be in [1, 256] to bound streaming memory")
        self.sketch_dim = sketch_dim
        self.stats: dict[tuple[int, int], StreamingSiteStats] = {}
        self._visit_counter: dict[int, int] = {}
        self._active_mask: torch.Tensor | None = None
        self._handles: list[Any] = []

    def begin_forward(self, mask: torch.Tensor | None = None) -> None:
        """Reset per-forward visit counters and bind the active valid-token mask [B, T]."""
        self._visit_counter.clear()
        self._active_mask = mask

    def observe(self, physical_block: int, hidden: torch.Tensor, *, mask: torch.Tensor | None = None) -> None:
        """Record one read-only observation of a physical block's output."""
        site = block_site(physical_block)
        visit = self._visit_counter.get(physical_block, 0) + 1
        self._visit_counter[physical_block] = visit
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
        self.stats[key].update(hidden, mask=use_mask)

    def attach_to_blocks(self, blocks: torch.nn.ModuleList) -> None:
        """Register strictly read-only forward hooks (returning None) on net.blocks[0..13]."""
        if len(blocks) != 14:
            raise ValueError(f"expected 14 physical blocks, got {len(blocks)}")
        self.detach()
        for idx, blk in enumerate(blocks):
            def _hook(_mod: torch.nn.Module, _inp: Any, out: Any, block_idx: int = idx) -> None:
                if isinstance(out, torch.Tensor):
                    self.observe(block_idx, out)
                return None

            self._handles.append(blk.register_forward_hook(_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def cross_visit_alignment(self) -> dict[int, float]:
        """Cosine similarity of mean sketch directions between visit 1 and visit 2 on recurrent core blocks."""
        out: dict[int, float] = {}
        for blk in range(1, 11):
            s1 = self.stats.get((blk, 1))
            s2 = self.stats.get((blk, 2))
            if s1 is None or s2 is None or s1.mean_dir is None or s2.mean_dir is None:
                continue
            n1 = float(torch.linalg.vector_norm(s1.mean_dir).item())
            n2 = float(torch.linalg.vector_norm(s2.mean_dir).item())
            if n1 > 0.0 and n2 > 0.0:
                out[blk] = float(torch.dot(s1.mean_dir, s2.mean_dir).item() / (n1 * n2))
        return out

    def export_report(self) -> dict[str, Any]:
        sites = [self.stats[k].summary() for k in sorted(self.stats)]
        bpd = [s for s in sites if s["family"] == "recurrent_bpd"]
        vpd = [s for s in sites if s["family"] == "fixed_depth_vpd"]
        return {
            "schema": "aleph.floodgates-spectral-summary.v1",
            "read_only": True,
            "sketch_dim": self.sketch_dim,
            "recurrent_bpd_sites": bpd,
            "fixed_depth_vpd_sites": vpd,
            "core_cross_visit_cosine": self.cross_visit_alignment(),
        }
