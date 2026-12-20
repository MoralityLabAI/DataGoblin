"""Replay frozen response prefixes through READOUT-05. No model loading or timing."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

QWEN = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SMOL = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
FILES = {
    "propose.py": "6e72585ddef5d77ab102c46da4ee037efed94544112be63b06e3117851655b2b",
    "cases.json": "45403471d974a5a8a1d055139ba06b9d12d1d1ad684abecc0a082bf4974db27c",
    "receipts/paired.jsonl": "17c390f2abcb6998536da929da3b717f53bafa17d890d1666211c95bb6e1d43b",
    "receipts/stock.jsonl": "7ef8b25fd786ab36bc9c0a3d2603a12598b14807ca9079d6f9e5480177a11cad",
    "receipts/replay.json": "c50aac2253050a974f8930e1b38447bcac5dc68ec2c8e6bb748f1f3cb1bc5226",
}
ORIGINAL = ("serial", "lookup", "suffix", "longest", "transfer")
FALLBACK_WIDTHS = {f"hybrid{w}": w for w in range(1, 8)}
FIELDS = ("calls", "proposed", "accepted", "transfer_calls", "transfer_proposed", "transfer_accepted")


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected bytes in {path.name}")
    return data


class Codec:
    """Adapt pinned tokenizer JSON files to the draft module's small API."""

    def __init__(self, path, digest):
        from tokenizers import Tokenizer

        self.codec = Tokenizer.from_str(checked(path, digest).decode("utf-8"))
        if digest == SMOL:
            self.codec.encode_special_tokens = True  # Treat literal special spellings as ordinary text.

    def encode(self, text, *, add_special_tokens=False):
        return self.codec.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        if clean_up_tokenization_spaces:
            raise ValueError("The audit requires literal spaces")
        return self.codec.decode(ids, skip_special_tokens=skip_special_tokens)


def load_proposer(root):
    for name, digest in FILES.items():
        checked(root / name, digest)
    spec = importlib.util.spec_from_file_location("readout05_propose", root / "propose.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def simulate(module, codec, user, prompt, target, policy, width=7):
    """Condition on a fixed text prefix. Each round spends one position on a correction or bonus."""
    if not target or not 0 <= width <= 7 or policy not in (*ORIGINAL, "gate", *FALLBACK_WIDTHS):
        raise ValueError("Invalid prefix, width or policy")
    if policy == "gate":
        policy = "transfer" if module.table(user) else "lookup"
    planner = module.Transfer(user) if policy == "transfer" or policy in FALLBACK_WIDTHS else None
    fallback = "lookup" if policy in FALLBACK_WIDTHS else policy
    if policy == "transfer":
        fallback = "suffix"
    metrics = Counter(dict.fromkeys(FIELDS, 0))
    metrics.update(calls=1, tokens=len(target))
    committed = target[:1]
    while len(committed) < len(target):
        budget = min(width, len(target) - len(committed) - 1)
        proposal = planner.predict(committed.copy(), codec, budget) if planner and budget else []
        via_template = bool(proposal)
        if not proposal and budget and fallback != "serial":
            limit = min(budget, FALLBACK_WIDTHS.get(policy, width))
            proposal = getattr(module, fallback)(prompt + committed, limit)
        if len(proposal) > budget:
            raise ValueError("Draft leaves no room for the correction")
        # Compare only after selecting the draft. A mismatch ends the speculative prefix.
        matched = 0
        for guess in proposal:
            if guess != target[len(committed)]:
                break
            committed.append(guess)
            matched += 1
        committed.append(target[len(committed)])
        metrics.update(calls=1, proposed=len(proposal), accepted=matched)
        if via_template:
            metrics.update(transfer_calls=1, transfer_proposed=len(proposal), transfer_accepted=matched)
    metrics["positions"] = metrics["calls"] + metrics["proposed"]
    if committed != target or metrics["calls"] + metrics["accepted"] != len(target):
        raise AssertionError("Replay accounting failed")
    return metrics


def order_witness(proposer, codec):
    """A fixed counterexample to using draft agreement as a correctness score."""
    rows = ("AB", "CD", "EF", "GH", "IJ", "KL")
    user = "Write each row as left/right, one pair per line. Omit the header.\n\nleft|right\n"
    user += "\n".join("|".join(row) for row in rows)
    targets = {
        "correct": "\n".join("/".join(row) for row in rows),
        "swapped": "\n".join("/".join(reversed(row)) for row in rows),
    }
    out = {}
    for label, text in targets.items():
        ids = codec.encode(text)
        if codec.decode(ids) != text:
            raise ValueError("Witness round trip failed")
        out[label] = simulate(proposer, codec, user, codec.encode(user), ids, "transfer")
    if out["correct"] != out["swapped"] or not out["correct"]["transfer_accepted"]:
        raise AssertionError("Witness failed")
    return out


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(root, qwen_path, smol_path):
    proposer = load_proposer(root)
    qwen = Codec(qwen_path, QWEN)
    smol = Codec(smol_path, SMOL)
    cases = json.loads((root / "cases.json").read_bytes())
    stock = {r["case"]: r for r in jsonl(root / "receipts/stock.jsonl") if r["arm"] == "stock"}
    paired = jsonl(root / "receipts/paired.jsonl")
    canonical = {r["case"]: r["canonical"] for r in json.loads((root / "receipts/replay.json").read_bytes())["scores"]}
    if set(stock) != set(range(20)) or len(cases) != 20 or set(canonical) != set(range(12)):
        raise ValueError("Unexpected panel")
    totals, expected, detail = {}, {}, []
    for i, case in enumerate(cases):
        user = case["user"]
        response = stock[i]["ids"]
        frame = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        prompt = qwen.encode(frame)
        text = qwen.decode(response)
        if len(prompt) != stock[i]["input_tokens"] or len(response) != case["limit"]:
            raise ValueError("Prompt framing or output cap changed")
        if set(response) & proposer.EOS or qwen.encode(text) != response:
            raise ValueError("Only exact, EOS-free stock prefixes are supported")
        for arm in ORIGINAL:
            expected[i, arm] = simulate(proposer, qwen, user, prompt, response, arm)
        for tokenizer, codec in (("qwen", qwen), ("smol", smol)):
            # Common framing for the cross-tokenizer comparison. No Qwen role markers.
            raw = codec.encode(user)
            panels = {"tables" if i < 12 else "other": text}
            if i in canonical:
                panels["ideal"] = canonical[i]
            for panel, string in panels.items():
                tokens = codec.encode(string)
                if codec.decode(tokens) != string or codec.decode(raw) != user:
                    raise ValueError("Byte round trip failed")
                for arm in ("serial", "lookup", "transfer", "gate", *FALLBACK_WIDTHS):
                    count = simulate(proposer, codec, user, raw, tokens, arm)
                    key = f"{tokenizer}/{panel}/{arm}"
                    totals.setdefault(key, Counter()).update(count)
                    detail.append({"case": i, "group": key, **count})
    pending = {(i, arm, r) for i, arm in expected for r in (0, 1)}
    for row in paired:
        k = row["case"], row["arm"]
        pending.remove((*k, row["round"]))
        if row["ids"] != stock[k[0]]["ids"] or any(expected[k][f] != row[f] for f in FIELDS):
            raise AssertionError(f"Counter or ID mismatch at {k}")
    if pending:
        raise ValueError("Missing paired rows")
    witness = {"qwen": order_witness(proposer, qwen), "smol": order_witness(proposer, smol)}
    return {"paired_rows_checked": len(paired), "totals": totals, "detail": detail, "order_witness": witness}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("readout05", "qwen", "smol"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.readout05, args.qwen, args.smol), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
