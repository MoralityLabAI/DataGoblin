"""Read-only visit-resolved BPD diagnostic observer for QWEN-GIMME-01.

Design invariants (cross-referencing BPD PR #438 and TGR-03):
  - writes_enabled = False
  - in_decision_path = False
  - steers_model = False
  - can_disable_bit_exact = True

This observer NEVER mutates hidden states, NEVER attaches gradients to the model
graph, NEVER feeds signals back into routing/generation, and can be disabled
(`observer=None`) with proven bitwise-identical logits, loss, and gradients.

All contraction/expansion diagnostics are explicitly empirical finite-horizon
observables inspired by BPD-TGR-01 and BPD-TGR-03 — NOT exact rational neural
certificates (respecting the TGR-03 §4 applicability boundary).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .schedules import ExecutionSchedule, VisitSpec


@dataclass(frozen=True)
class VisitRecord:
    visit_idx: int
    physical_layer_idx: int
    stage: str
    stage_role: str
    inner_cycle: int
    outer_cycle: int
    occurrence_of_physical: int
    layer_type: str
    h_in_norm: float
    h_out_norm: float
    delta_norm: float
    rel_step_ratio: float
    prev_same_physical_cos: float | None
    prev_same_physical_delta_cos: float | None
    step_expansion_ratio: float | None
    is_finite: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "visit_idx": self.visit_idx,
            "physical_layer_idx": self.physical_layer_idx,
            "stage": self.stage,
            "stage_role": self.stage_role,
            "inner_cycle": self.inner_cycle,
            "outer_cycle": self.outer_cycle,
            "occurrence_of_physical": self.occurrence_of_physical,
            "layer_type": self.layer_type,
            "h_in_norm": self.h_in_norm,
            "h_out_norm": self.h_out_norm,
            "delta_norm": self.delta_norm,
            "rel_step_ratio": self.rel_step_ratio,
            "prev_same_physical_cos": self.prev_same_physical_cos,
            "prev_same_physical_delta_cos": self.prev_same_physical_delta_cos,
            "step_expansion_ratio": self.step_expansion_ratio,
            "is_finite": self.is_finite,
        }


@dataclass
class ReadOnlyVisitBPDObserver:
    """Detached, strictly read-only per-visit BPD diagnostic recorder."""

    schedule: ExecutionSchedule
    capture_vectors_cpu: bool = False
    writes_enabled: bool = field(default=False, init=False)
    in_decision_path: bool = field(default=False, init=False)
    steers_model: bool = field(default=False, init=False)
    can_disable_bit_exact: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        self._records: list[VisitRecord] = []
        self._last_phys_h: dict[int, torch.Tensor] = {}
        self._last_phys_delta: dict[int, torch.Tensor] = {}
        self._prev_delta_norm: float | None = None
        self._metacoda_exit_vecs: list[tuple[int, torch.Tensor]] = []
        self._captured_vectors: dict[int, torch.Tensor] = {}

    def reset(self) -> None:
        self._records.clear()
        self._last_phys_h.clear()
        self._last_phys_delta.clear()
        self._prev_delta_norm = None
        self._metacoda_exit_vecs.clear()
        self._captured_vectors.clear()

    @staticmethod
    def _select_probe_vector(hidden: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        """Select detached FP32 last-non-padding-token vector of sample 0."""
        # hidden: [B, S, D]
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == hidden.shape[1]:
            mask0 = attention_mask[0]
            nz = torch.nonzero(mask0 > 0, as_tuple=False)
            pos = int(nz[-1].item()) if nz.numel() > 0 else hidden.shape[1] - 1
        else:
            pos = hidden.shape[1] - 1
        return hidden[0, pos, :].detach().to(dtype=torch.float32)

    def observe_visit(
        self,
        visit: VisitSpec,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> None:
        """Record read-only metrics for a single visit without touching h_in or h_out."""
        with torch.no_grad():
            v_in = self._select_probe_vector(h_in, attention_mask)
            v_out = self._select_probe_vector(h_out, attention_mask)
            delta = v_out - v_in

            h_in_norm = float(torch.linalg.vector_norm(v_in).item())
            h_out_norm = float(torch.linalg.vector_norm(v_out).item())
            delta_norm = float(torch.linalg.vector_norm(delta).item())
            rel_step = delta_norm / (h_in_norm + 1e-8)
            is_finite = bool(math.isfinite(h_in_norm) and math.isfinite(h_out_norm) and math.isfinite(delta_norm))

            prev_h = self._last_phys_h.get(visit.physical_layer_idx)
            prev_d = self._last_phys_delta.get(visit.physical_layer_idx)
            prev_cos = None
            prev_d_cos = None
            if prev_h is not None and h_out_norm > 0.0:
                prev_h_norm = float(torch.linalg.vector_norm(prev_h).item())
                if prev_h_norm > 0.0:
                    prev_cos = float(F.cosine_similarity(v_out.unsqueeze(0), prev_h.unsqueeze(0)).item())
            if prev_d is not None and delta_norm > 0.0:
                prev_d_norm = float(torch.linalg.vector_norm(prev_d).item())
                if prev_d_norm > 0.0:
                    prev_d_cos = float(F.cosine_similarity(delta.unsqueeze(0), prev_d.unsqueeze(0)).item())

            step_exp = None
            if self._prev_delta_norm is not None and self._prev_delta_norm > 1e-12:
                step_exp = delta_norm / self._prev_delta_norm

            self._records.append(
                VisitRecord(
                    visit_idx=visit.visit_idx,
                    physical_layer_idx=visit.physical_layer_idx,
                    stage=visit.stage,
                    stage_role=visit.stage_role,
                    inner_cycle=visit.inner_cycle,
                    outer_cycle=visit.outer_cycle,
                    occurrence_of_physical=visit.occurrence_of_physical,
                    layer_type=visit.layer_type,
                    h_in_norm=h_in_norm,
                    h_out_norm=h_out_norm,
                    delta_norm=delta_norm,
                    rel_step_ratio=rel_step,
                    prev_same_physical_cos=prev_cos,
                    prev_same_physical_delta_cos=prev_d_cos,
                    step_expansion_ratio=step_exp,
                    is_finite=is_finite,
                )
            )

            # Store detached CPU copies to avoid retaining GPU memory across visits
            v_out_cpu = v_out.cpu()
            delta_cpu = delta.cpu()
            self._last_phys_h[visit.physical_layer_idx] = v_out_cpu
            self._last_phys_delta[visit.physical_layer_idx] = delta_cpu
            self._prev_delta_norm = delta_norm

            if visit.is_metacoda_exit:
                self._metacoda_exit_vecs.append((visit.visit_idx, v_out_cpu))
            if self.capture_vectors_cpu:
                self._captured_vectors[visit.visit_idx] = v_out_cpu

    @property
    def records(self) -> tuple[VisitRecord, ...]:
        return tuple(self._records)

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable visit-resolved diagnostic summary."""
        if not self._records:
            return {
                "arm": self.schedule.arm,
                "num_recorded_visits": 0,
                "writes_enabled": self.writes_enabled,
                "in_decision_path": self.in_decision_path,
                "steers_model": self.steers_model,
                "all_finite": True,
            }

        repeated_cos = [r.prev_same_physical_cos for r in self._records if r.prev_same_physical_cos is not None]
        repeated_d_cos = [
            r.prev_same_physical_delta_cos for r in self._records if r.prev_same_physical_delta_cos is not None
        ]
        exp_ratios = [r.step_expansion_ratio for r in self._records if r.step_expansion_ratio is not None]

        metacoda_cycle_cos: list[float] = []
        for idx in range(1, len(self._metacoda_exit_vecs)):
            _, v_prev = self._metacoda_exit_vecs[idx - 1]
            _, v_cur = self._metacoda_exit_vecs[idx]
            n1 = float(torch.linalg.vector_norm(v_prev).item())
            n2 = float(torch.linalg.vector_norm(v_cur).item())
            if n1 > 0.0 and n2 > 0.0:
                metacoda_cycle_cos.append(float(F.cosine_similarity(v_cur.unsqueeze(0), v_prev.unsqueeze(0)).item()))

        stage_means: dict[str, dict[str, float]] = {}
        for stage in sorted({r.stage for r in self._records}):
            srecs = [r for r in self._records if r.stage == stage]
            stage_means[stage] = {
                "visits": len(srecs),
                "mean_h_out_norm": sum(r.h_out_norm for r in srecs) / len(srecs),
                "mean_delta_norm": sum(r.delta_norm for r in srecs) / len(srecs),
                "mean_rel_step_ratio": sum(r.rel_step_ratio for r in srecs) / len(srecs),
            }

        return {
            "arm": self.schedule.arm,
            "lsa_word": self.schedule.lsa_word,
            "num_recorded_visits": len(self._records),
            "expected_visits": self.schedule.num_visits,
            "writes_enabled": self.writes_enabled,
            "in_decision_path": self.in_decision_path,
            "steers_model": self.steers_model,
            "empirical_diagnostic_only": True,
            "not_exact_tgr03_neural_certificate": True,
            "all_finite": all(r.is_finite for r in self._records),
            "final_h_out_norm": self._records[-1].h_out_norm,
            "max_h_out_norm": max(r.h_out_norm for r in self._records),
            "mean_rel_step_ratio": sum(r.rel_step_ratio for r in self._records) / len(self._records),
            "mean_repeated_physical_cos": (sum(repeated_cos) / len(repeated_cos)) if repeated_cos else None,
            "mean_repeated_delta_cos": (sum(repeated_d_cos) / len(repeated_d_cos)) if repeated_d_cos else None,
            "max_step_expansion_ratio": max(exp_ratios) if exp_ratios else None,
            "metacoda_exit_visits": [v for v, _ in self._metacoda_exit_vecs],
            "metacoda_cycle_cosines": metacoda_cycle_cos,
            "stage_summaries": stage_means,
        }

    def feature_vector(self) -> list[float]:
        """Flat numeric vector for offline read-only stratified calibration (never fed into model)."""
        feats: list[float] = []
        for r in self._records:
            feats.extend(
                (
                    r.h_out_norm,
                    r.delta_norm,
                    r.rel_step_ratio,
                    0.0 if r.prev_same_physical_cos is None else r.prev_same_physical_cos,
                )
            )
        return feats
