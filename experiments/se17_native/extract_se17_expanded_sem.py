"""SE17-NATIVE Stage E: Expanded 96-entity disjoint fact/paraphrase extraction from frozen aleph_1b_100m.

Expands SE15/SE16's 48-entity panel to 96 strictly disjoint entities across 8 balanced domain
classes (32 train / 32 calibration / 32 confirmation), with 4 disjoint fact templates and
4 disjoint paraphrase query templates plus near-neighbor hard-negative pairs (same class &
same template, different entity). Streams frozen aleph_1b_100m via ZeroMmapSafetensors on
2 CPU threads (< 1.5 GiB RSS).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "experiments" / "se15_native"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import extract_se15_aleph  # noqa: E402

from datagoblin.research.se13_adapters import memory_usage_mib, sha256_file  # noqa: E402

SEMANTIC_CLASSES: tuple[str, ...] = (
    "astronomy",
    "botany",
    "chemistry",
    "geology",
    "marine",
    "music",
    "optics",
    "robotics",
)

_FACT_TEMPLATES: tuple[str, ...] = (
    "Record: project {entity} belongs to the {label} division.",
    "Archive entry: {entity} is classified under {label} research.",
    "Catalog note: team {entity} specializes in {label} systems.",
    "Registry log: initiative {entity} operates within {label} studies.",
)

_PARAPHRASE_TEMPLATES: tuple[str, ...] = (
    "Which scientific field covers the work of {entity}?",
    "Identify the research domain assigned to {entity}:",
    "What discipline corresponds to project {entity}?",
    "Name the department responsible for initiative {entity}:",
)

# 96 unique entity names (32 train, 32 calibration, 32 confirmation — strictly disjoint!)
_ENTITIES_96: tuple[str, ...] = (
    "Alder", "Beryl", "Cairn", "Draco", "Eiger", "Fjord", "Grove", "Helix",
    "Ibis", "Joule", "Kestrel", "Lumen", "Mica", "Nadir", "Onyx", "Prism",
    "Quartz", "Rift", "Sable", "Talon", "Umbra", "Verve", "Wren", "Xenon",
    "Yarrow", "Zenith", "Amber", "Basalt", "Cedar", "Delta", "Ember", "Flint",
    "Glade", "Haven", "Ivory", "Jasper", "Krypton", "Larch", "Maple", "Nova",
    "Ochre", "Pebble", "Quill", "Ridge", "Spire", "Topaz", "Urchin", "Vortex",
    "Agate", "Birch", "Cobalt", "Dune", "Estuary", "Falcon", "Granite", "Harbor",
    "Indigo", "Juniper", "Kelp", "Lagoon", "Marble", "Nebula", "Obsidian", "Paladin",
    "Quasar", "Redwood", "Sequoia", "Tundra", "Upland", "Valence", "Willow", "Xylem",
    "Yucca", "Zephyr", "Aether", "Boreal", "Cirrus", "Diode", "Equinox", "Fulcrum",
    "Geyser", "Halcyon", "Isotope", "Kodiak", "Lantern", "Monolith", "Nimbus", "Osprey",
    "Pinnacle", "Ravine", "Solstice", "Terrace", "Vanguard", "Warden", "Zircon", "Beacon",
)


def build_se17_expanded_panel(tokenizer: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, entity in enumerate(_ENTITIES_96):
        split = "train" if idx < 32 else ("calibration" if idx < 64 else "confirmation")
        cls_id = idx % len(SEMANTIC_CLASSES)
        label = SEMANTIC_CLASSES[cls_id]
        f_tpl = idx % len(_FACT_TEMPLATES)
        q_tpl = (idx + 1) % len(_PARAPHRASE_TEMPLATES)
        fact_txt = _FACT_TEMPLATES[f_tpl].format(entity=entity, label=label)
        query_txt = _PARAPHRASE_TEMPLATES[q_tpl].format(entity=entity)
        f_ids = list(tokenizer.encode(fact_txt).ids)
        q_ids = list(tokenizer.encode(query_txt).ids)
        rows.append(
            {
                "pair_id": idx,
                "split": split,
                "entity": entity,
                "class_id": cls_id,
                "label": label,
                "fact_template_id": f_tpl,
                "query_template_id": q_tpl,
                "fact_text": fact_txt,
                "query_text": query_txt,
                "fact_ids": f_ids,
                "query_ids": q_ids,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--checkpoint-id", type=str, default="aleph_1b_100m")
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-meta", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    torch.set_num_threads(args.threads)
    ckpt_sha = sha256_file(args.checkpoint)
    tok_sha = sha256_file(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    panel = build_se17_expanded_panel(tokenizer)
    n_p = len(panel)
    print(f"[SE17 EXTRACT] Built expanded panel: {n_p} disjoint entity pairs (32/32/32)", flush=True)

    tokens = [r["fact_ids"] for r in panel] + [r["query_ids"] for r in panel]
    out = extract_se15_aleph.run_batched_zero_mmap(args.checkpoint, tokens, max_passes=2, return_logits=False)
    fact_h = out["hidden_by_pass"][:n_p, 2, :]
    query_h = out["hidden_by_pass"][n_p:, 2, :]

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        fact_hidden_p2=fact_h,
        query_hidden_p2=query_h,
        class_ids=np.array([r["class_id"] for r in panel], dtype=np.int64),
        split_ids=np.array(
            [0 if r["split"] == "train" else (1 if r["split"] == "calibration" else 2) for r in panel],
            dtype=np.int64,
        ),
        fact_template_ids=np.array([r["fact_template_id"] for r in panel], dtype=np.int64),
        query_template_ids=np.array([r["query_template_id"] for r in panel], dtype=np.int64),
    )

    wall = round(time.perf_counter() - t0, 3)
    mem = memory_usage_mib()
    meta = {
        "schema": "se17.expanded_semantic_extraction.v1",
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_sha256": ckpt_sha,
        "tokenizer_sha256": tok_sha,
        "hidden_width": int(fact_h.shape[1]),
        "total_pairs": n_p,
        "split_counts": {"train": 32, "calibration": 32, "confirmation": 32},
        "fact_texts": [r["fact_text"] for r in panel],
        "query_texts": [r["query_text"] for r in panel],
        "entities": [r["entity"] for r in panel],
        "all_finite": bool(np.isfinite(fact_h).all() and np.isfinite(query_h).all()),
        "wall_seconds": wall,
        "memory_mib": mem,
        "within_1_5_gib_ram_cap": mem["peak_rss_mib"] < 1536.0,
    }
    args.out_meta.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[SE17 EXTRACT DONE] pairs={n_p} | wall={wall}s | peak_rss={mem['peak_rss_mib']} MiB", flush=True)


if __name__ == "__main__":
    main()
