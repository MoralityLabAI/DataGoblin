"""Qualify the FILT-LDT integer-action encoder and reconcile the prior private split manifest."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from custody import digest
from splits import stream


def action_example(state, decision, scope):
    from controller import OUTPUTS, features

    return {
        "evidence_class": "historical_scoped_human_decision",
        "messages": [
            {"role": "user", "content": json.dumps(list(features(state, True)))},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "name": "shadow_authorization_recommendation",
                        "arguments": {
                            "decision_index": OUTPUTS.index(decision),
                            "scope_index": {"once": 1, "session": 2, "workspace": 3, "global": 4, "project": 5}.get(
                                scope, 0
                            ),
                        },
                    }
                ),
            },
        ],
    }


def reconcile(handoff_dir, pipeline_root, run):
    from tokenizers import Tokenizer

    # The operator-selected reference is a different DataGoblin revision. Load its
    # encoder before importing the current checkout's independent array model.
    sys.path.insert(0, str(pipeline_root / "src"))
    sys.path.insert(0, str(pipeline_root))
    from controller import historical_state
    from datagoblin.ldt.student_comparison import TOKENIZER, encode_action

    first = json.loads((handoff_dir / "FILT_LDT_17_operator_receipt.json").read_bytes())
    second = json.loads((handoff_dir / "FILT_LDT_18_operator_handoff.json").read_bytes())
    manifest = Path(first["manifest"])
    actual = digest(manifest)
    if (
        actual != first["manifest_sha256"]
        or actual != second["custody_sha256"]
        or digest(Path(second["custody_path"])) != actual
    ):
        raise ValueError("FILT-LDT custody digest mismatch")
    tasks = json.loads(manifest.read_bytes())["tasks"]
    splits = Counter("confirmation" if t["split"] == "test" else t["split"] for t in tasks)
    for key in ("lineage_id", "semantic_sha256", "config_sha256", "task_id"):
        membership = defaultdict(set)
        for task in tasks:
            membership[task[key]].add(task["split"])
        if any(len(parts) != 1 for parts in membership.values()):
            raise ValueError("FILT-LDT cross-split collision")
    if splits != first["split_counts"]:
        raise ValueError("FILT-LDT split counts disagree")
    tokenizer = Path(second["tokenizer_path"])
    if digest(tokenizer) != TOKENIZER:
        raise ValueError("tokenizer digest mismatch")
    encoder = Tokenizer.from_file(str(tokenizer))
    count = 0
    with (run / "distillation-gold.jsonl").open("x", encoding="utf8") as out:
        for row in stream(run):
            if row["post"]["tier"] != "Gold":
                continue
            state = historical_state(row["pre"])
            scope = row["post"]["scope"]
            prefix, target = encode_action(action_example(state, row["post"]["decision"], scope), encoder)
            alternate, alternate_target = encode_action(action_example(state, "DENY", scope), encoder)
            if prefix != alternate or target == alternate_target:
                raise ValueError("post-action target isolation failed")
            out.write(
                json.dumps(
                    {
                        "session": row["session"],
                        "event": row["event"],
                        "input_ids": prefix,
                        "target_ids": target,
                        "tier": "Gold",
                        "use": "audit_only",
                    }
                )
                + "\n"
            )
            count += 1
    return {
        "legacy_split_counts": splits,
        "legacy_manifest_sha256": actual,
        "cross_split_collisions": 0,
        "tokenizer_sha256": TOKENIZER,
        "audited_gold_token_pairs": count,
        "target_isolation_checks": count,
        "encoder_source_sha256": digest(pipeline_root / "src/datagoblin/ldt/student_comparison.py"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("handoff_dir", "pipeline_root", "run"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    print(json.dumps(reconcile(args.handoff_dir, args.pipeline_root, args.run), indent=2))
