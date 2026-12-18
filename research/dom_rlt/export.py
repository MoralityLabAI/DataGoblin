"""Export independently verified train trajectories into DataGoblin's curation pipeline."""

import argparse
import json
from pathlib import Path

from verify import PAIR_SHA256, require, verify_corpus, walk
from worlds import QUERIES, family, verify_tensor_labels

from datagoblin.hashing import sha256_json
from datagoblin.hillclimb.curate import curate


def export(out):
    pairs = verify_corpus()
    out.mkdir(parents=True, exist_ok=False)
    rows = out / "verified-trajectories.jsonl"
    count = 0
    with rows.open("w", encoding="utf-8", newline="\n") as stream:
        for pair in pairs:
            world, root = pair["world"], pair["root_sha256"]
            for branch in pair["branches"]:
                for query in QUERIES:
                    inputs = {"world": world, "history": branch["actions"], "query_actions": list(query)}
                    actions = (*branch["actions"], *query)
                    trace = walk(world, actions)
                    verify_tensor_labels(world, actions, trace)
                    trajectory = [{"node": node, "mode": mode} for node, mode in trace]
                    row = {
                        "id": sha256_json([root, inputs]), "root": root, "split": "train",
                        "family": sha256_json(family(world)), "source_pair_id": pair["id"],
                        "source_sha256": PAIR_SHA256, "verified": True, "input": inputs, "target": trajectory,
                        "loss": {"field": "target", "boundary": "response_only"},
                    }
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    count += 1
    receipt = curate([rows], out / "curated", max_per_root=16)
    require(len((out / "curated" / "admitted.jsonl").read_bytes().splitlines()) == count,
            "curation failed to admit every independent training trajectory")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.out), sort_keys=True))


if __name__ == "__main__":
    main()
