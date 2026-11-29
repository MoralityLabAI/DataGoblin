"""Extensible third-model interface for future triad expansion (Ternary Bonsai / Inkling 2 Mini).

Kept strictly as a qualified interface + capability contract until dyad qualification is complete.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from runtime import ModelAdapter


@dataclass(frozen=True)
class ThirdModelSpec:
    model_id: str
    family: str          # e.g. "ternary_bonsai" or "inkling_2_mini"
    backend: str         # e.g. "llama.cpp" or "native_ternary"
    quant: str
    expected_rss_gib: float
    threads: int = 2
    context: int = 1024


TERNARY_BONSAI_SPEC = ThirdModelSpec(
    model_id="AlephFunk/ternary-bonsai-2-27b-gguf",
    family="ternary_bonsai",
    backend="llama.cpp",
    quant="TQ1_0",
    expected_rss_gib=2.5,
)

INKLING_2_MINI_SPEC = ThirdModelSpec(
    model_id="AlephFunk/inkling-2-mini",
    family="inkling_2_mini",
    backend="native_looped",
    quant="q4",
    expected_rss_gib=1.2,
)


class ThirdModelAdapter(ModelAdapter):
    """Unified adapter contract for adding a 3rd model into ``calls.Table`` and ``controller.Router``."""

    def __init__(self, spec: ThirdModelSpec, weights_path: Path | None = None, server_path: Path | None = None):
        self.spec = spec
        self.name = spec.family
        self.weights_path = weights_path
        self.server_path = server_path
        self._loaded = False

    def load(self) -> dict:
        if self.weights_path is None or not self.weights_path.exists():
            raise FileNotFoundError(f"Third-model weights not staged for {self.spec.model_id}")
        self._loaded = True
        return {"model_id": self.spec.model_id, "backend": self.spec.backend, "quant": self.spec.quant, "loaded": True}

    def score(self, prompt: str, n_labels: int, depth: int | None = None) -> dict:
        raise NotImplementedError(
            f"Triad execution for {self.spec.model_id} is deferred until dyad qualification completes."
        )
