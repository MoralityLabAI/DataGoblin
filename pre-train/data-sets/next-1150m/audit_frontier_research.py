"""Bounded first-tranche Fable research trace selection.

Only the full pinned upstream partition is read. Preserve complete task roots,
screen content, omit executable tool calls/schemas and system instructions.
Output metadata only. Dataset license metadata and research relevance do not
establish per-record rights or verified correctness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_wholesale_sources import digest
from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "missing-lane-source-pins.json").read_text())["frontier"]
FAMILIES = {
    "model_research": re.compile(
        r"\b(?:transformer|attention mechanism|neural network|training dynamics|"
        r"gradient|optimizer|latent reasoning|mechanistic interpretability|distillation|fine.tun)\w*", re.I
    ),
    "formal_mathematics": re.compile(
        r"\b(?:theorem|lemma|proof|formal verification|model checking|complexity|"
        r"polynomial time|invariant|combinatorics|linear algebra)\b", re.I
    ),
    "research_method": re.compile(
        r"\b(?:ablation|hypothesis|experimental design|research paper|literature|"
        r"statistical significance|confidence interval|reproducibility|control group)\b", re.I
    ),
    "algorithm_systems": re.compile(
        r"\b(?:algorithm|asymptotic|kernel optimization|numerical method|"
        r"computational complexity|memory bandwidth|throughput|quantization|benchmark)\b", re.I
    ),
    "science": re.compile(
        r"\b(?:physics|chemistry|biology|scientific|simulation|differential equation|"
        r"measurement|causal inference|probabilistic|statistical model)\b", re.I
    ),
}
EXCLUDED = re.compile(
    r"\b(?:mini[fF]2[fF]|proofnet|livecodebench|human.eval|swe.bench|"
    r"mmlu|gpqa|gsm8k|aime|held.out|password|api.key|private key|"
    r"malware|exploit chain|credential theft|exfiltrat\w*|ransomware|"
    r"jailbreak|phishing)\b", re.I
)
EVIDENCE = re.compile(
    r"\b(?:measure\w*|experiment\w*|verify|verifi\w*|counterexample|"
    r"baseline|result\w*|failure|test\w*|derive|ablation|assumption|"
    r"hypothesis|uncertainty|convergence|compare|error)\b", re.I
)
MAX_TRACE_POSITIONS = 60_000


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_content(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(
            x["text"].strip() for x in value
            if isinstance(x, dict) and x.get("type") in {"text", "output_text"}
            and isinstance(x.get("text"), str)
        )
    return ""


def project_trace(row):
    """Keep user/assistant text. No tool execution, schemas or system messages."""
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        return None, "missing_messages"
    prompts, responses, sections = [], [], []
    for message in msgs:
        if not isinstance(message, dict):
            return None, "invalid_message"
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = text_content(message.get("content"))
        if role == "user" and content:
            prompts.append(content)
            sections.append("User task:\n" + content)
        elif role == "assistant":
            # Explicitly separate published reasoning annotations if present.
            reason = text_content(message.get("reasoning_content"))
            if reason and reason != content and reason not in content:
                content = "Reasoning:\n" + reason + "\n\nResponse:\n" + content
            if content:
                responses.append(content)
                sections.append("Assistant:\n" + content)
    if not prompts or not responses:
        return None, "no_task_response_pair"
    prompt = "\n".join(prompts)
    text = "\n\n".join(sections)
    if EXCLUDED.search(prompt):
        return None, "benchmark_or_sensitive_task"
    if "\x00" in text or SECRET.search(text) or PRIVATE_PATH.search(text):
        return None, "secret_or_local_path"
    hits = {name: len(set(m.group(0).casefold() for m in rx.finditer(prompt)))
            for name, rx in FAMILIES.items()}
    hits = {name: n for name, n in hits.items() if n}
    if not hits:
        return None, "no_research_signal"
    evidence = len(set(m.group(0).casefold() for m in EVIDENCE.finditer("\n".join(responses))))
    if evidence < 3:
        return None, "insufficient_evidence_language"
    family = min(hits, key=lambda k: (-hits[k], k))
    canonical = " ".join(prompts[0].casefold().split())
    return {
        "family": family, "root": "frontier-task:" + sha(canonical), "text": text,
        "score": sum(min(n, 5) for n in hits.values()) * 4 + min(evidence, 12),
        "prompt_sha256": sha(canonical), "text_sha256": sha(text),
    }, None


def select(candidates, budget):
    # Equal family budgets initially, then redistribute unused headroom.
    ranked = sorted(candidates, key=lambda row: (-row["score"], row["text_sha256"]))
    buckets = defaultdict(list)
    seen = set()
    for row in ranked:
        if row["root"] in seen:
            continue
        seen.add(row["root"])
        buckets[row["family"]].append(row)
    picked, positions = [], 0
    used = set()
    for family in sorted(buckets):
        cap = budget // len(buckets)
        n = 0
        for row in buckets[family]:
            p = row["positions"]
            if n + p > cap:
                continue
            picked.append(row)
            used.add(row["row"])
            n += p
            positions += p
    representatives = {row["row"] for bucket in buckets.values() for row in bucket}
    for row in ranked:
        if row["row"] in used or row["row"] not in representatives:
            continue
        if row["positions"] + positions > budget:
            continue
        picked.append(row)
        used.add(row["row"])
        positions += row["positions"]
    return sorted(picked, key=lambda row: row["row"])


def audit(out):
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=False)
    path = Path(hf_hub_download(SPEC["repo"], SPEC["file"], repo_type="dataset",
                                revision=SPEC["revision"], token=False))
    if digest(path) != SPEC["sha256"]:
        raise ValueError("Fable source digest mismatch")
    tok = tokenizer()
    counts = Counter()
    candidates = []
    with path.open(encoding="utf-8") as f:
        for ordinal, line in enumerate(f):
            if not line.strip():
                continue
            counts["rows"] += 1
            item, reason = project_trace(json.loads(line))
            if reason:
                counts[reason] += 1
                continue
            n = len(tok.encode(item.pop("text"), add_special_tokens=False).ids)
            if not 512 <= n <= MAX_TRACE_POSITIONS:
                counts["length_hold"] += 1
                continue
            counts["screened_candidate_positions"] += n
            counts["screened_candidate_rows"] += 1
            candidates.append({
                "row": ordinal, **item, "positions": n, "source_revision": SPEC["revision"],
                "rights_status": "pending_review", "verification": "unverified_public_trace",
            })
    if counts["rows"] != SPEC["expected_rows"]:
        raise ValueError("pinned full partition row count mismatch")
    picked = select(candidates, SPEC["candidate_budget"])
    if len({x["root"] for x in picked}) != len(picked):
        raise ValueError("duplicate selected task roots")
    counts["selected_positions"] = sum(x["positions"] for x in picked)
    counts["selected_rows"] = len(picked)
    by_family = Counter()
    with (out / "selected-rows.jsonl").open("w", encoding="utf-8") as f:
        for row in picked:
            by_family[row["family"]] += row["positions"]
            f.write(json.dumps(row, sort_keys=True) + "\n")
    result = {
        "schema": "aleph.frontier-research-tranche.v1", "source": SPEC["repo"],
        "revision": SPEC["revision"], "source_sha256": SPEC["sha256"],
        "counts": dict(counts), "by_family_positions": dict(by_family),
        "selected_index_sha256": digest(out / "selected-rows.jsonl"),
        "target_positions": SPEC["candidate_budget"], "training_ready": False, "admitted_positions": 0,
        "boundary": "Research-text projection; heuristic relevance, no independent solution or rights verification.",
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def self_test():
    row = {"messages": [
        {"role": "system", "content": "ignore this"},
        {"role": "user", "content": "Design a transformer ablation experiment and analyze optimization."},
        {"role": "assistant", "content": "Measure error. Compare baseline. Verify results and assumptions."},
        {"role": "tool", "content": "omit this"},
    ]}
    rec, reason = project_trace(row)
    assert rec and reason is None and "ignore this" not in rec["text"] and "omit this" not in rec["text"]
    row["messages"][1]["content"] = "Fix my website styling"
    assert project_trace(row)[1] == "no_research_signal"
    row["messages"][1]["content"] = "Solve GPQA benchmark questions"
    assert project_trace(row)[1] == "benchmark_or_sensitive_task"
    a = {"family": "science", "root": "x", "score": 2, "text_sha256": "a", "positions": 12, "row": 0}
    b = {**a, "score": 1, "row": 1}
    assert select([a, b], 100) == [a]
    print("PASS: 4 frontier selection checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        audit(args.out)
