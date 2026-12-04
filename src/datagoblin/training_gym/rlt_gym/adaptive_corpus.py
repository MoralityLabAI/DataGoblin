"""Reverify DG-RLT-02 train roots and curate response-only Aleph examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.hillclimb.curate import curate
from datagoblin.serialization import canonical_json

from .adaptive_repair import ARMS, MODEL_ARMS, grade, schema, utility, write_json
from .corpus import records
from .tasks import load_suite, public_task

STREAMS = (
    "direct_verified", "schema_grounding", "instruction_repetition", "independent_search",
    "verifier_semantic_repair", "controller_actions", "multi_round", "failed_trajectories",
)


def reverify(task, row):
    """Check logged adjudications against the frozen world, independent of the decoder."""
    if any(row[key] != task[key] for key in ("split", "family", "task_digest")) or row["root"] != task["lineage_id"]:
        raise ValueError("rollout root does not match the frozen task")
    example = row["example"]
    forks = row["forks"]
    expected = {"stop"} if example["passed"] else set(ARMS)
    if forks.keys() != expected or forks["stop"]["answer"] != example["answer"]:
        raise ValueError("incomplete or inconsistent repair forks")
    if "schema" in forks and forks["schema"]["answer"] != schema(task, example["answer"]):
        raise ValueError("incorrect deterministic schema fork")
    for arm in (row["direct"], example, *forks.values()):
        answer = arm["answer"]
        receipt = grade(task, answer)
        normalized = grade(task, schema(task, answer))
        if (
            arm["receipt"] != receipt or arm["passed"] is not receipt["passed"]
            or arm["normalized_receipt"] != normalized or arm["normalized_pass"] is not normalized["passed"]
        ):
            raise ValueError("rollout verdict differs from independent replay")


def candidates(task, row, contract):
    public = {"task": public_task(task)}
    example = row["example"]
    forks = row["forks"]
    prefix = {
        "root": row["root"], "split": "train", "family": task["family"], "task_digest": task["task_digest"],
        "model": contract["model"], "suite": contract["suite"], "decoder_seed": row["seed"],
    }
    honest_failure = not row["direct"]["normalized_pass"] and not example["normalized_pass"]
    repair_context = {
        **public, "previous_answer": example["answer"], "verifier_code": example["receipt"]["code"],
    }
    contexts = {
        "fresh": public, "request": {**public, "retry_requested": True},
        "code": {**public, "verifier_code": example["receipt"]["code"]},
        "prior": {**public, "previous_answer": example["answer"]},
        "feedback": repair_context, "repeat": {**public, "instruction_repeated": task["prompt"]},
    }

    def record(stream, arm_name, arm, context, target, *, loss=True):
        return stream, {
            "id": sha256_json([stream, prefix, arm_name, context, target]), **prefix,
            "intervention": arm_name, "input": context, "target": target,
            "verification": arm["receipt"], "tokens": arm["tokens"], "seconds": arm["seconds"],
            "request_digest": arm.get("request_digest"),
            "loss": {"boundary": "response_only", "field": "target", "eligible": loss},
        }

    for arm_name in ("direct", "example"):
        arm = row[arm_name]
        if arm_name == "direct" and arm["passed"]:
            yield record("direct_verified", arm_name, arm, public, arm["answer"])
        elif not arm["passed"] and arm["normalized_pass"]:
            target = schema(task, arm["answer"])
            normalized = {**arm, "receipt": arm["normalized_receipt"]}
            yield record("schema_grounding", arm_name, normalized, public, target)

    if example["passed"]:
        return
    winning = max(ARMS, key=lambda name: utility(forks[name]))
    yield record(
        "controller_actions", winning, forks[winning],
        {**repair_context, "teacher_model": contract["model"], "first_output_tokens": example["tokens"][1]},
        {"action": winning},
    )
    for arm_name in MODEL_ARMS:
        arm = forks[arm_name]
        if not arm["passed"]:
            yield record(
                "failed_trajectories", arm_name, arm, contexts[arm_name],
                {"answer": arm["answer"], "verified": False, "code": arm["receipt"]["code"]}, loss=False,
            )
            continue
        if arm_name == "repeat" and not row["direct"]["passed"]:
            yield record("instruction_repetition", arm_name, arm, public, arm["answer"])
        if honest_failure and arm_name == "fresh":
            yield record("independent_search", arm_name, arm, public, arm["answer"])
        if honest_failure and arm_name in ("code", "feedback"):
            yield record("verifier_semantic_repair", arm_name, arm, public, arm["answer"])
            yield record("verifier_semantic_repair", arm_name, arm, contexts[arm_name], arm["answer"])


def build(suite, capture, out, *, custody_suite=None):
    from .adaptive_audit import audit

    manifest, tasks = load_suite(suite)
    contract_path = capture / "contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract["suite"] != manifest["manifest_digest"]:
        raise ValueError("capture and suite disagree")
    if not audit(suite, capture, split="train")["splits"]["train"]["complete"]:
        raise ValueError("training capture is incomplete")
    ordered_train = [task for task in tasks if task["split"] == "train"]
    demos = {next(task["lineage_id"] for task in ordered_train if task["family"] == family)
             for family in {task["family"] for task in tasks}}
    if set(contract["demo_roots"]) != demos:
        raise ValueError("capture demonstrations disagree with the frozen training roots")
    train = {task["lineage_id"]: task for task in ordered_train if task["lineage_id"] not in demos}
    if len(train) + len(demos) != len(ordered_train):
        raise ValueError("capture suite repeats a training root")
    excluded = set()
    if custody_suite is not None:
        _, custody = load_suite(custody_suite)
        excluded = {task["lineage_id"] for task in custody if task["split"] != "train"}

    streams = {name: [] for name in STREAMS}
    source = capture / "train.jsonl"
    seen = set()
    for row in records(source):
        root = row["root"]
        if root not in train or root in seen or row["seed"] != contract["seed"]:
            raise ValueError("unexpected or repeated training trajectory")
        seen.add(root)
        reverify(train[root], row)
        if root not in excluded:
            for stream, candidate in candidates(train[root], row, contract):
                streams[stream].append(candidate)
    if seen != train.keys():
        raise ValueError("training capture is incomplete")

    out.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for stream, examples in streams.items():
        path = out / f"{stream}.jsonl"
        path.write_text("".join(canonical_json(row) + "\n" for row in examples), encoding="utf-8")
        result = curate([path], out / stream, max_per_root=8)
        receipts[stream] = {"admitted": result["admitted"], "outputs": result["outputs"]}
    summary = {
        "schema": "dg-rlt02.aleph_candidates.v1", "training_ready": False,
        "suite": contract["suite"], "model": contract["model"], "roots_reverified": len(seen),
        "roots_excluded_for_custody": len(seen & excluded),
        "train_sha256": sha256_file(source), "capture_contract_sha256": sha256_file(contract_path),
        "tokenizer": None, "streams": receipts,
    }
    write_json(out / "manifest.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--custody-suite", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.suite, args.capture, args.out, custody_suite=args.custody_suite)


if __name__ == "__main__":
    main()
