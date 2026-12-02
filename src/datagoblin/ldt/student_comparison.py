"""Freeze matched private CPU schedules. This module has no training or network entry point."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .rollout_audit import TERMINAL_PROOF_TOOLS, AuditError, canonical, clean_args, read_bytes, sha

CHECKPOINT = "AlephFunk/aleph-direct-a-10m-v2"
WEIGHTS = "2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8"
TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
SEEDS = (17, 29, 43)
STEPS, WIDTH, TARGETS = 16, 1024, 16
TRAJECTORY = "replayed_verified_tool_trajectory"
ACQUIRE = "proposal_conditioned_acquisition_action"
REPAIR = "replayed_verified_repair_action"


def encode_action(row, tokenizer):
    """Render only pre-action messages. Neither future worker replies nor row metadata enter the input."""
    messages = row["messages"]
    if row["evidence_class"] == TRAJECTORY:
        for index in reversed(range(len(messages))):
            calls = messages[index].get("tool_calls", [])
            if len(calls) == 1 and calls[0]["function"]["name"] in TERMINAL_PROOF_TOOLS:
                fn = calls[0]["function"]
                action = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
                break
        else:
            raise AuditError("missing_terminal_action")
    else:
        index = len(messages) - 1
        action = json.loads(messages[index]["content"])
    if messages[index]["role"] != "assistant" or set(action) != {"name", "arguments"}:
        raise AuditError("bad_action")
    clean_args(action["name"], action["arguments"])
    prefix = canonical(messages[:index]) + "\nNext LDT action:\n"
    prompt = tokenizer.encode(prefix, add_special_tokens=False).ids
    target = tokenizer.encode(canonical(action), add_special_tokens=False).ids
    if not prompt or not TARGETS <= len(target) < WIDTH:
        raise AuditError("action_token_budget")
    return prompt, target


def select(rows, seed, arm):
    def order(row, purpose):
        return sha(canonical([seed, purpose, row["id"]]).encode())

    if arm == "uniform":
        chosen = sorted(rows, key=lambda r: order(r, "draw"))[:STEPS]
    elif arm == "filtration":
        buckets = defaultdict(list)
        for row in rows:
            rank = {REPAIR: 0 if row.get("rejected_proofs", 0) else 1, TRAJECTORY: 2, ACQUIRE: 3}
            buckets[row["root"]].append((rank[row["evidence_class"]], order(row, "draw"), row))
        for bucket in buckets.values():
            bucket.sort(key=lambda item: item[:2])
        roots = sorted(buckets, key=lambda root: sha(canonical([seed, "root", root]).encode()))
        chosen = []
        for depth in range(max(map(len, buckets.values()))):
            chosen.extend(buckets[root][depth][2] for root in roots if depth < len(buckets[root]))
        chosen = chosen[:STEPS]
    else:
        raise AuditError("unknown_selection")
    return sorted(chosen, key=lambda r: order(r, "presentation"))


def window(prompt, target, width, pad):
    length = min(len(prompt) + len(target) - 1, width)
    prefix = prompt[-(length + 1 - len(target)):]
    tokens = prefix + target
    # Labels are aligned to the *input* position predicting the next token, already shifted.
    labels = [-100] * WIDTH
    start = len(prefix) - 1
    for i in range(TARGETS):
        offset = i * (len(target) - 1) // (TARGETS - 1)
        labels[start + offset] = target[offset]
    return {"input_ids": tokens[:-1] + [pad] * (WIDTH - length), "next_token_labels": labels,
            "real_length": length}


def freeze_schedules(rows, out: Path, tokenizer_path: Path, custody_sha: str):
    import tokenizers

    raw = read_bytes(tokenizer_path, 32 * 1024 * 1024)
    if sha(raw) != TOKENIZER:
        raise AuditError("student_tokenizer_pin")
    tokenizer = tokenizers.Tokenizer.from_buffer(raw)
    pad = tokenizer.token_to_id("<|endoftext|>")
    if pad is None:
        raise AuditError("student_padding_id")
    if (len(rows) < STEPS or len({r["id"] for r in rows}) != len(rows)
            or any(r.get("split") != "train" or r.get("custody_sha256") != custody_sha
                   or r.get("training_ready") is not False
                   or r.get("evidence_class") not in {REPAIR, TRAJECTORY, ACQUIRE}
                   for r in rows)):
        raise AuditError("ineligible_student_pool")
    encoded = {r["id"]: encode_action(r, tokenizer) for r in rows}
    selections = {(s, a): select(rows, s, a) for s in SEEDS for a in ("uniform", "filtration")}
    capacity = {k: min(WIDTH, len(p) + len(t) - 1) for k, (p, t) in encoded.items()}
    budget = min(sum(capacity[r["id"]] for r in picked) for picked in selections.values())
    public, private = [], {}
    for (seed, arm), picked in selections.items():
        # Grow the real contexts evenly until the same real-token total is reached in every arm.
        widths = [len(encoded[r["id"]][1]) for r in picked]
        left = budget - sum(widths)
        if left < 0:
            raise AuditError("matched_budget_too_small")
        while left:
            for i, r in enumerate(picked):
                if widths[i] < capacity[r["id"]] and left:
                    widths[i] += 1
                    left -= 1
        records = [{"id": r["id"], **window(*encoded[r["id"]], width, pad)}
                   for r, width in zip(picked, widths, strict=True)]
        if (sum(r["real_length"] for r in records) != budget
                or any(len(r["input_ids"]) != WIDTH or len(r["next_token_labels"]) != WIDTH
                       or sum(t != -100 for t in r["next_token_labels"]) != TARGETS for r in records)):
            raise AuditError("matched_budget_invariant")
        name = f"{seed}-{arm}.jsonl"
        data = "".join(canonical(r) + "\n" for r in records).encode()
        (out / name).write_bytes(data)
        private[name] = sha(data)
        overlap = {r["id"] for r in picked} & {r["id"] for r in selections[(seed, "uniform")]}
        public.append({"seed": seed, "arm": arm, "roots": len({r["root"] for r in picked}),
                       "rows_in_common_with_uniform": len(overlap),
                       "evidence_classes": dict(Counter(r["evidence_class"] for r in picked)),
                       "truncated_contexts": sum(len(p) + len(t) - 1 > w for r, w in zip(picked, widths, strict=True)
                                                 for p, t in [encoded[r["id"]]])})
    plan = {"checkpoint": CHECKPOINT, "weights_sha256": WEIGHTS, "tokenizer_sha256": TOKENIZER,
            "tokenizers_version": tokenizers.__version__, "seeds": list(SEEDS), "batch_size": 1,
            "steps_per_arm_seed": STEPS, "dense_positions_per_step": WIDTH, "real_tokens_per_arm_seed": budget,
            "supervised_tokens_per_arm_seed": STEPS * TARGETS, "dense_positions_per_arm_seed": STEPS * WIDTH,
            "optimizer": "AdamW", "learning_rate": 1e-5, "betas": [0.9, 0.999], "epsilon": 1e-8,
            "weight_decay": 0.01, "gradient_clip_norm": 1.0, "precision": "float32",
            "loss": "mean cross entropy over 16 pre-shifted next-token labels per update",
            "selection": "16 distinct rows; uniform seeded draw or round robin by root, ranking proof repairs, "
                         "argument repairs, trajectories and acquisition actions; shared seeded presentation order",
            "development_evaluation": {"split": "dev", "roots": 32, "decode": "greedy, native raw-completion",
                                       "primary": "paired difference in independently verified terminal proof rate",
                                       "secondary": ["abstentions", "invalid actions", "membership calls", "symbols"],
                                       "baseline": "unchanged checkpoint", "confirmation_access": False},
            "execution": "CPU single thread, full dense native forward/backward, all parameters, dropout disabled, "
                         "constant learning rate, no accumulation, packing, early stopping or dynamic padding",
            "training_ready": False, "approval": "pending_independent_training_approval", "arms": public}
    return plan, private
