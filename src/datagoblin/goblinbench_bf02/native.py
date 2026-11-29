"""CPU-only native Aleph checkpoint evaluation; no downloads or paid calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch

from . import SCHEMA, TOKENIZER_SHA256
from .codec import canon, digest
from .corpus import FAMILIES, evaluate_public
from .probe import grade_json, greedy, ids, json_contract, permutation, probe

ROOT = Path(__file__).resolve().parents[3]
# The native implementation is pinned by the checked-out repository commit.
sys.path.insert(0, str(ROOT / "scripts" / "research_v2"))
from local_worker import AlephNativeModel  # noqa: E402


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class NativeScorer:
    def __init__(self, model, k):
        if not 1 <= k <= 4:
            raise ValueError("registered recurrence depths 1..4")
        self.model = model
        self.k = k
        self.schedule = [0] + list(range(1, 11)) * k + [11, 12, 13]

    @torch.inference_mode()
    def forward(self, token_ids, pos, caches):
        x = self.model.embed(torch.tensor([token_ids], dtype=torch.long))
        new = []
        for i, physical in enumerate(self.schedule):
            x, cache = self.model.blocks[physical](x, start_pos=pos, kv_cache=None if caches is None else caches[i])
            new.append(cache)
        logits = torch.nn.functional.linear(self.model.norm(x[:, -1, :]), self.model.embed.weight)[0].float()
        return (pos + len(token_ids), new), logits.tolist()

    def prefill(self, prefix):
        return self.forward(prefix, 0, None)

    def advance(self, state, token):
        pos, caches = state
        return self.forward([token], pos, caches)


def load_checkpoint(path):
    from safetensors import safe_open

    # Allocate no initial billion-parameter FP32 copy.
    with torch.device("meta"):
        model = AlephNativeModel()
    expected = model.state_dict()
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as source:
        if set(source.keys()) != set(expected):
            raise ValueError("native checkpoint key mismatch")
        for name, value in expected.items():
            weight = source.get_tensor(name)
            if tuple(weight.shape) != tuple(value.shape):
                raise ValueError("checkpoint tensor shape mismatch: " + name)
            if not weight.is_floating_point():
                raise ValueError("checkpoint tensor dtype mismatch")
            state[name] = weight.to(dtype=torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    if sum(p.numel() for p in model.parameters()) != 999352320:
        raise ValueError("unexpected parameter count")
    return model.eval()


def panel(path, split, n):
    if split not in ("dev", "ood") or not 1 <= n <= 64:
        raise ValueError("fixed held-out evaluation panel")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["teacher_data_included"] is not False:
        raise ValueError("invalid provenance")
    files = manifest["splits"][split]["files"]
    data = []
    for role in ("public", "gold"):
        name = f"{split}.{role}.jsonl"
        p = path / name
        if file_sha(p) != files[name]:
            raise ValueError("panel artifact changed")
        data.append([json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()])
    pubs, golds = data
    if len(pubs) != len(golds) or len({p["id"] for p in pubs}) != len(pubs):
        raise ValueError("panel uniqueness/join")
    selected = []
    for family in FAMILIES:
        group = [(p, g) for p, g in zip(pubs, golds, strict=True) if p["family"] == family]
        group = sorted(group, key=lambda pair: pair[0]["id"])[:n]
        if len(group) != n:
            raise ValueError("incomplete panel")
        for p, g in group:
            q = evaluate_public(p["family"], p["input"])
            if p["id"] != g["id"] or p["actions"] != [a for a, _ in q] or g["q"] != [str(v) for _, v in q]:
                raise ValueError("panel gold mismatch")
        selected.extend(group)
    return selected


def run(args):
    from tokenizers import Tokenizer

    if not 1 <= args.threads <= 16 or not 1 <= args.permutations <= 4:
        raise ValueError("bounded CPU sweep")
    if args.decode_per_family < 0 or args.decode_per_family > args.per_family:
        raise ValueError("decode subset")
    if not 256 <= args.context <= 4096 or any(not 1 <= b <= 512 for b in args.output_budgets):
        raise ValueError("bounded context/output")
    if len(set(args.depths)) != len(args.depths) or not set(args.depths) <= set(range(1, 5)):
        raise ValueError("depth menu")
    if len(set(args.output_budgets)) != len(args.output_budgets):
        raise ValueError("duplicate budget")
    torch.set_num_threads(args.threads)
    wsha = file_sha(args.weights)
    if wsha != args.weights_sha256:
        raise ValueError("weights digest mismatch")
    if file_sha(args.tokenizer) != TOKENIZER_SHA256:
        raise ValueError("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(args.tokenizer))
    eos = 0  # Existing native Aleph backend contract.
    if tok.get_vocab_size() != 49152 or tok.id_to_token(eos) is None:
        raise ValueError("unexpected tokenizer")
    rows = panel(args.pack, args.split, args.per_family)
    panel_sha = digest(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": SCHEMA,
        "checkpoint": args.checkpoint,
        "positions": args.positions,
        "weights_sha256": wsha,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "native_worker_sha256": file_sha(ROOT / "scripts" / "research_v2" / "local_worker.py"),
        "panel_sha256": panel_sha,
        "split": args.split,
        "roots": len(rows),
        "depths": args.depths,
        "permutations": args.permutations,
        "context": args.context,
        "output_budgets": args.output_budgets,
        "decode_per_family": args.decode_per_family,
        "dtype": "bfloat16",
        "device": "cpu",
        "teacher_data_included": False,
        "scope": "fixed synthetic decision panel",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    model = load_checkpoint(args.weights)
    receipts = []
    with (args.out / "rows.jsonl").open("x", encoding="utf-8") as h:
        for k in args.depths:
            scorer = NativeScorer(model, k)
            for mode in ("original", "compact"):
                for i, (p, g) in enumerate(rows):
                    for j in range(args.permutations):
                        result = probe(scorer, tok, p, g, mode, j, context=args.context)
                        result.update({"K": k, "executed_blocks_per_token": len(scorer.schedule), "kind": "semantic"})
                        h.write(canon(result) + "\n")
                        h.flush()
                        receipts.append(result)
                    if i % args.per_family >= args.decode_per_family:
                        continue
                    perm = permutation(p, 0)
                    prompt, paths = json_contract(tok, p, mode, perm, eos)
                    prefix = ids(tok, prompt)
                    for budget in args.output_budgets:
                        for label, restriction in (("free", None), ("trie", paths)):
                            t0 = time.perf_counter()
                            r = {
                                "id": p["id"],
                                "family": p["family"],
                                "mode": mode,
                                "K": k,
                                "kind": label,
                                "output_budget": budget,
                                "prompt_tokens": len(prefix),
                                "executed_blocks_per_token": len(scorer.schedule),
                            }
                            if len(prefix) + budget > args.context:
                                r["status"] = "context_overflow"
                            else:
                                d = greedy(scorer, prefix, budget, eos, paths=restriction)
                                r.update(grade_json(tok, d, p, g, eos, paths=restriction))
                                r["actual_block_token_visits"] = r["work"] * len(scorer.schedule)
                            r["wall_seconds"] = time.perf_counter() - t0
                            h.write(canon(r) + "\n")
                            h.flush()
                            receipts.append(r)
    groups = {}
    for r in receipts:
        key = canon([r["kind"], r["K"], r["mode"], r.get("output_budget")])
        groups.setdefault(key, []).append(r)
    summary = {}
    for key, group in groups.items():
        complete = [r for r in group if r.get("correct") is not None]
        summary[key] = {
            "total": len(group),
            "graded": len(complete),
            "correct_all": sum(r.get("correct", False) for r in group) / len(group),
            "mean_regret_graded": float(
                sum(Fraction(r["regret"]) for r in complete if r.get("regret") is not None)
                / sum(r.get("regret") is not None for r in complete)
            )
            if any(r.get("regret") is not None for r in complete)
            else None,
            "statuses": {s: sum(r["status"] == s for r in group) for s in sorted({r["status"] for r in group})},
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--weights-sha256", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--positions", type=int, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "ood"], default="dev")
    p.add_argument("--per-family", type=int, default=2)
    p.add_argument("--permutations", type=int, default=2)
    p.add_argument("--decode-per-family", type=int, default=0)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--output-budgets", type=int, nargs="+", default=[64, 128, 512])
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--threads", type=int, default=4)
    print(json.dumps(run(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
