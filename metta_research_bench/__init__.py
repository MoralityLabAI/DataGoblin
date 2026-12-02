"""Prime Intellect Verifiers taskset for MeTTa Research Bench."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .taskset import MeTTaResearchBench

MAX_DECISIONS = 10

__all__ = ["MeTTaResearchBench"]


def __getattr__(name):
    if name == "MeTTaResearchBench":
        from .taskset import MeTTaResearchBench

        return MeTTaResearchBench
    raise AttributeError(name)
