"""Versioned lexical marker vocabularies for GoblinBench v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from datagoblin.config import load_config
from datagoblin.hashing import sha256_json


@dataclass(frozen=True)
class GoblinMarkerSet:
    version: str
    description: str
    categories: Mapping[str, tuple[str, ...]]
    anti_markers: Mapping[str, tuple[str, ...]]
    digest_sha256: str

    @property
    def markers(self) -> tuple[str, ...]:
        ordered: list[str] = []
        seen: set[str] = set()
        for terms in self.categories.values():
            for term in terms:
                if term not in seen:
                    seen.add(term)
                    ordered.append(term)
        return tuple(ordered)

    @property
    def all_anti_markers(self) -> tuple[str, ...]:
        ordered: list[str] = []
        seen: set[str] = set()
        for terms in self.anti_markers.values():
            for term in terms:
                if term not in seen:
                    seen.add(term)
                    ordered.append(term)
        return tuple(ordered)

    @classmethod
    def load(cls, path: Path | None = None) -> GoblinMarkerSet:
        data = load_config(path, "goblin_markers_v1.yaml")
        raw_categories = data.get("categories")
        raw_anti = data.get("anti_markers")
        if not isinstance(raw_categories, Mapping) or not raw_categories:
            raise ValueError("goblin_markers_v1.yaml missing non-empty categories mapping")
        if not isinstance(raw_anti, Mapping) or not raw_anti:
            raise ValueError("goblin_markers_v1.yaml missing non-empty anti_markers mapping")

        categories: dict[str, tuple[str, ...]] = {}
        for name, values in raw_categories.items():
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"category {name!r} must be a list of strings")
            categories[str(name)] = tuple(v.strip().casefold() for v in values if v.strip())

        anti_markers: dict[str, tuple[str, ...]] = {}
        for name, values in raw_anti.items():
            if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
                raise ValueError(f"anti_markers category {name!r} must be a list of strings")
            anti_markers[str(name)] = tuple(v.strip().casefold() for v in values if v.strip())

        return cls(
            version=str(data["version"]),
            description=str(data["description"]),
            categories=categories,
            anti_markers=anti_markers,
            digest_sha256=sha256_json(data),
        )


@lru_cache(maxsize=1)
def default_marker_set() -> GoblinMarkerSet:
    return GoblinMarkerSet.load()
