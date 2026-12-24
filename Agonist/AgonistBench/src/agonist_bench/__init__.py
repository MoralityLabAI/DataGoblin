"""AgonistBench v2 entry point (keeps the offline core importable without Verifiers)."""

from __future__ import annotations

from typing import Any

__all__ = ["AgonistTaskset"]


def __getattr__(name: str) -> Any:
    if name == "AgonistTaskset":
        from .taskset import AgonistTaskset

        return AgonistTaskset
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
