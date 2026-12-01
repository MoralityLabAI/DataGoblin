"""Matched roots, strict view caps, and non-additive selection accounting."""
import importlib
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[2]/"pre-train"/"data-sets"/"next-1150m"


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_DIR))
    return importlib.import_module("taste_compare")


def row(root, sha, stage=7, tokens=64, selected=True):
    return {"root": f"dg-taste:{stage:02d}:{root}", "source_id": root, "stage": stage,
            "level": 13 if stage == 7 else 1, "source_sha256": "parent-"+root, "sha256": sha,
            "token_sha256": sha, "lane": "research_trace", "disposition": "candidate",
            "aleph_tokens": tokens, "strict_selected": selected}


def test_matched_replacement(comparison):
    original = [row("a", "oa", selected=False), row("b", "ob"), row("c", "oc"), row("d", "od", stage=1)]
    compact = [row("a", "ca"), row("b", "cb"), row("b", "cb2")]
    report, ledger = comparison.compare(original, compact)
    assert report["newly_covered_interactive_roots"] == 1
    assert report["original_only_interactive_roots"] == 1
    assert report["uncovered_by_either"] == 0
    assert report["original_full_strict"]["documents"] == 3
    assert report["compact_first_with_original_fallback"]["documents"] == 5
    assert {r["sha256"] for r in ledger} == {"ca", "cb", "cb2", "oc", "od"}
    assert report["admitted_positions"] == 0


def test_foreign_and_view_cap(comparison):
    original = [row("a", "oa")]
    with pytest.raises(ValueError, match="foreign"):
        comparison.compare(original, [row("b", "cb")])
    with pytest.raises(ValueError, match="root cap"):
        comparison.compare(original, [row("a", str(i)) for i in range(5)])


def test_cross_representation_exact_duplicate(comparison):
    original = [row("a", "old"), row("d", "shared", stage=1)]
    compact = [row("a", "shared")]
    report, ledger = comparison.compare(original, compact)
    assert len(ledger) == 1
    assert report["selection_accounting"]["cross_representation_exact_duplicates"] == 1
