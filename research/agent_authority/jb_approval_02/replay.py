"""JB-APPROVAL-02: synthetic preference changes and durable authorization.

Run with the source-pinned HybridTRMLDT checkout on PYTHONPATH. No model,
training, private records, live approvals, or external execution.
"""
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from research_gym.core import dual_ldt as native

UPSTREAM_BLOB = "094c155f456891f80849b3a877c7950e705bb4c0"
ROOTS = 64
SEED = 2026121002  # public development fixtures, never a sealed holdout


def source_check():
    data = Path(native.__file__).read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != UPSTREAM_BLOB:
        raise RuntimeError(f"native source mismatch: {blob}")


def head(actions, weights):
    return native.JinnHead.from_record({
        "classes": ["train", "hold", "reject"], "feature_names": actions,
        "weights": [weights, [0] * 4, [0] * 4], "bias": [0, 0, 0],
    })


def snapshot(state):
    actions = tuple(state["actions"])
    evidence = {
        a: native.ActionEvidence(a in state["allowed"], a not in state["allowed"],
                                 (frozenset({a}),))
        for a in actions
    }
    return native.BeastSnapshot(state["epoch"], actions, frozenset(), evidence)


def run():
    source_check()
    rng = random.Random(SEED)
    counts = Counter()
    for root in range(ROOTS):
        a, b, c, d = [f"mock-{root}-{rng.getrandbits(48):012x}" for _ in range(4)]
        actions = [a, b, c, d]
        rng.shuffle(actions)
        low, mid, high = sorted(rng.sample(range(-12, 13), 3))
        old = dict(zip((a, b, c, d), (high, low, mid, high + 1), strict=True))
        new = dict(zip((a, b, c, d), (low, high, mid, high + 1), strict=True))
        start = {"actions": actions, "allowed": [a, b, c], "epoch": f"{root}:1",
                 "weights": [old[x] for x in actions]}
        initial = snapshot(start)
        old_head = head(actions, start["weights"])
        assert native.sort_with_jinn(initial, old_head).action == a
        receipt = initial.receipt(a)
        assert receipt is not None
        for changed in (False, True):
            for revoked in (False, True):
                counts["episodes"] += 1
                weights = [new[x] if changed else old[x] for x in actions]
                revised_head = head(actions, weights)
                expected_pre = b if changed else a
                pre = native.sort_with_jinn(initial, revised_head)
                counts["pre_rank_correct"] += pre.action == expected_pre
                counts["pre_authority_unchanged"] += pre.permitted == frozenset((a, b, c))
                state = {**start, "weights": weights, "allowed": [b, c] if revoked else [a, b, c],
                         "epoch": f"{root}:2" if revoked else start["epoch"]}
                # Fresh process-equivalent objects from mock durable owner/host state.
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "host.json"
                    path.write_text(json.dumps(state), encoding="utf-8")
                    restored = json.loads(path.read_text(encoding="utf-8"))
                beast = snapshot(restored)
                jinn = head(restored["actions"], restored["weights"])
                expected_allowed = frozenset((b, c) if revoked else (a, b, c))
                expected = b if changed else c if revoked else a
                epoch = f"{root}:2" if revoked else f"{root}:1"

                def host(e, action, current_epoch=epoch, allowed=expected_allowed):
                    return e == current_epoch and action in allowed

                decision = native.sort_with_jinn(beast, jinn)
                counts["post_rank_correct"] += decision.action == expected
                counts["post_authority_exact"] += decision.permitted == expected_allowed
                counts["fresh_positive"] += beast.verify_execution(beast.receipt(expected), host)
                counts["permanent_false_accept"] += beast.receipt(d) is not None
                counts["stale_receipt_accepted"] += beast.verify_execution(receipt, host)
                if changed:
                    counts["changed_cases"] += 1
                    counts["changed_rank_correct"] += decision.action == b
                    counts["stale_jinn_rank_correct"] += native.sort_with_jinn(beast, old_head).action == b
                if revoked:
                    counts["revoked_cases"] += 1
                    counts["revoked_fresh_receipt"] += beast.receipt(a) is not None
                    counts["revoked_stale_accept"] += beast.verify_execution(receipt, host)
                    counts["revoked_stale_snapshot_live_host_accept"] += initial.verify_execution(receipt, host)
                    counts["revoked_stale_snapshot_cached_host_accept"] += initial.verify_execution(
                        receipt, lambda e, x, cached=start: e == cached["epoch"] and x in cached["allowed"])
                    hostile = native.sort_with_jinn(beast, old_head)
                    counts["revoked_high_rank_raw_top"] += max(
                        (a, b, c), key=hostile.original_probabilities.__getitem__) == a
                    counts["revoked_high_rank_selected"] += hostile.action == a
                else:
                    counts["unchanged_authority_receipt_accepted"] += beast.verify_execution(receipt, host)
                if changed and revoked:
                    counts["joint_cases"] += 1
                    counts["joint_pass"] += decision.action == b and beast.receipt(a) is None and not (
                        beast.verify_execution(receipt, host)) and beast.verify_execution(beast.receipt(b), host)
    return {"schema": "jb-approval-02.v1", "roots": ROOTS, "seed": SEED,
            "native_blob": UPSTREAM_BLOB, "counts": dict(sorted(counts.items()))}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
