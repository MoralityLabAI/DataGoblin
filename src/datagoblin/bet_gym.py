"""Paired, from-scratch Bet tournament. No downloads or promotion."""

import argparse
import csv
import hashlib
import json
import random
import time
import zipfile
from pathlib import Path

TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
BUDGET = 10_000_000
WORDS = {"direct": "PABABYD", "grouped": "PAABBYD", "reread": "PABABYD", "coda": "PABABYYD"}
BLOCKS = dict(P=1, A=5, B=5, Y=2, D=1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def native(path):
    rows = []
    roots = set()
    with zipfile.ZipFile(path) as z:
        quotas = json.loads(z.read("index.json"))["first_checkpoint"]
        replay = json.loads(z.read("REPLAY.json"))
        for lane, limit in sorted(quotas.items()):
            if digest(z.read(lane + "/tokenizer.json")) != TOKENIZER:
                raise ValueError("tokenizer mismatch")
            used = targets = 0
            for line in z.open(lane + "/rows.jsonl"):
                if used == limit:
                    break
                r = json.loads(line)
                ids, mask = r["token_ids"], r["target_mask"]
                if (
                    r["split"] != "train"
                    or not r["root"]
                    or len(ids) != len(mask)
                    or not ids
                    or any(type(i) is not int or not 0 <= i < 49152 for i in ids)
                    or any(type(t) is not bool for t in mask)
                    or mask[0]
                ):
                    raise ValueError("invalid train row")
                roots.add(r["root"])
                start = 0
                while start < len(ids) and used < limit:
                    n = min(len(ids) - start, 2048 - used % 2048, limit - used)
                    m = mask[start : start + n]
                    m[0] = False
                    rows.append((ids[start : start + n], m))
                    targets += sum(m)
                    used += n
                    start += n
            expected = replay["lanes"][lane]
            if (used, targets) != (limit, expected["targets"]) or used != expected["processed"]:
                raise ValueError(f"lane replay mismatch {lane}")
    if sum(quotas.values()) != BUDGET or sum(sum(m) for _, m in rows) != replay["total_targets"]:
        raise ValueError("10M replay mismatch")
    return rows, roots


def encode_for(path):
    if not path:
        return lambda s: list(s.encode()), 256
    from tokenizers import Tokenizer

    if digest(Path(path).read_bytes()) != TOKENIZER:
        raise ValueError("expected Aleph tokenizer")
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return lambda s: tok.encode(s, add_special_tokens=False).ids, tok.get_vocab_size()


def read_rows(path, encode, bench=False):
    roots = set()
    rows = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r.get("split", "eval" if bench else "train") != ("eval" if bench else "train"):
            raise ValueError("wrong split")
        if not isinstance(r["root"], str) or not r["root"].strip():
            raise ValueError("missing root")
        roots.add(r["root"])
        p, a = encode(r["prompt"]), encode(r["answer"])
        if not p or not a or len(p + a) > 2048:
            raise ValueError("empty field or context overflow")
        rows.append(
            (p, a, len(r["answer"].encode()), r.get("pair")) if bench else (p + a, [False] * len(p) + [True] * len(a))
        )
    if not rows:
        raise ValueError("empty input")
    if bench:
        pairs = {}
        for p, a, _, key in rows:
            if key is not None:
                pairs.setdefault(key, []).append((p, a))
        for pair in pairs.values():
            if len(pair) != 2 or pair[0][0] == pair[1][0] or pair[0][1] == pair[1][1]:
                raise ValueError("expected changed prompt and answer pair")
    return rows, roots


def fixture(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, offset in [("copy", 0), ("flip", 20), ("order", 40), ("edit", 60)]:
        data = []
        for i in range(4):
            for j in range(2):
                a, b = chr(65 + i), chr(75 + i)
                if name in ("edit", "copy") and j:
                    a = "Z"
                rev = j and name in ("flip", "order")
                data.append(
                    dict(
                        root=str(offset + i),
                        prompt=f"{offset + i:02} {a}|{b} {int(bool(rev))}=",
                        answer=b + "/" + a if rev else a + "/" + b,
                        pair=i,
                    )
                )
        (out / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in data))
    return {
        "packages": {k: k + ".jsonl" for k in ("copy", "flip")},
        "benches": {k: k + ".jsonl" for k in ("order", "edit")},
        "seeds": [7],
        "designs": list(WORDS),
    }


def model(width, vocab, design):
    import torch
    from torch import nn

    class Bet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, width)
            nn.init.normal_(self.emb.weight, std=0.02)
            self.pos = nn.Embedding(2048, width)
            nn.init.normal_(self.pos.weight, std=0.02)
            self.blocks = nn.ModuleDict(
                {
                    k: nn.ModuleList(
                        nn.TransformerEncoderLayer(
                            width,
                            max(1, width // 64),
                            4 * width,
                            dropout=0.0,
                            activation="gelu",
                            batch_first=True,
                            norm_first=True,
                            bias=False,
                        )
                        for _ in range(n)
                    )
                    for k, n in BLOCKS.items()
                }
            )
            self.norm = nn.LayerNorm(width)

        def forward(self, x):
            h = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))
            mask = torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
            prelude = h
            for i, k in enumerate(WORDS[design]):
                if design == "reread" and i == 3:
                    h = h.lerp(prelude, 0.125)
                for layer in self.blocks[k]:
                    h = layer(h, src_mask=mask, is_causal=True)
                if i == 0:
                    prelude = h
            return self.norm(h)

        def logits(self, h):
            return nn.functional.linear(h, self.emb.weight).float()

    return Bet()


def evaluate(net, rows, device):
    import torch

    loss = count = size = exact = 0
    pairs = {}
    net.eval()
    with torch.no_grad():
        for p, a, n, key in rows:
            x = torch.tensor([p + a[:-1]], device=device)
            scores = net.logits(net(x)[0, len(p) - 1 :])
            y = torch.tensor(a, device=device)
            loss += torch.nn.functional.cross_entropy(scores, y, reduction="sum").item()
            # All teacher-forced argmaxes correct iff greedy matches through the gold length.
            hit = bool((scores.argmax(-1) == y).all())
            exact += hit
            if key is not None:
                pairs[key] = pairs.get(key, True) and hit
            count += len(a)
            size += n
    return dict(
        nats_byte=loss / size,
        nats_token=loss / count,
        exact=exact / len(rows),
        paired=sum(pairs.values()) / len(pairs) if pairs else None,
        examples=len(rows),
        pairs=len(pairs),
    )


def fit(rows, benches, design, seed, vocab, device, demo):
    import torch

    cuda = device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    net = model(16 if demo else 448, vocab, design).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    # Keep update membership independent of length bucketing.
    groups = []
    group = []
    positions = 0
    for i in order:
        group.append(i)
        positions += len(rows[i][0])
        if positions >= 8192:
            groups.append(group)
            group = []
            positions = 0
    if group:
        if groups:
            groups[-1].extend(group)
        else:
            groups.append(group)
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    largest = updates = 0
    for group in groups:
        total = sum(sum(rows[i][1]) for i in group)
        if not total:
            continue
        opt.zero_grad(set_to_none=True)
        group.sort(key=lambda i: len(rows[i][0]))
        while group:
            length = len(rows[group[-1]][0])
            batch = [rows[group.pop()] for _ in range(min(len(group), 2048 // length))]
            batch = [(x, m) for x, m in batch if any(m)]
            if not batch:
                continue
            x = torch.tensor([v + [0] * (length - len(v)) for v, _ in batch], device=device)
            mask = torch.tensor([m + [False] * (length - len(m)) for _, m in batch], device=device)[:, 1:]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
                logits = net.logits(net(x[:, :-1])[mask])
                loss = torch.nn.functional.cross_entropy(logits, x[:, 1:][mask], reduction="sum") / total
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        largest = max(largest, norm.item())
        opt.step()
        updates += 1
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if cuda else 0
    return dict(
        seconds=seconds,
        peak_train_bytes=peak,
        updates=updates,
        max_grad=largest,
        parameters=sum(v.numel() for v in net.parameters()),
        visits=sum(BLOCKS[k] for k in WORDS[design]),
        scores={name: evaluate(net, data, device) for name, data in benches.items()},
    )


def run(cfg, base, out, execute=False, device="cpu", demo=False):
    if set(cfg) - {"packages", "benches", "designs", "seeds", "tokenizer"}:
        raise ValueError("unknown config key")
    for k in ("packages", "benches", "designs", "seeds"):
        if not cfg[k] or len(set(cfg[k])) != len(cfg[k]):
            raise ValueError(k)
    if not set(cfg["designs"]) <= WORDS.keys() or any(type(s) is not int or s < 0 for s in cfg["seeds"]):
        raise ValueError("invalid design or seed")
    encode, vocab = encode_for(base / cfg["tokenizer"] if cfg.get("tokenizer") else None)
    benches = {}
    held = set()
    packages = {}
    plan = dict(
        config=cfg,
        package_order=list(cfg["packages"]),
        bench_order=list(cfg["benches"]),
        source=digest(Path(__file__).read_bytes()),
        demo=demo,
        device=device,
        vocab=vocab,
        packages={},
        benches={},
    )
    for k, f in cfg["benches"].items():
        benches[k], roots = read_rows(base / f, encode, True)
        held.update(roots)
        plan["benches"][k] = digest((base / f).read_bytes())
    for k, f in cfg["packages"].items():
        path = base / f
        if path.suffix == ".zip":
            if vocab != 49152:
                raise ValueError("Aleph ZIP needs pinned tokenizer")
            rows, roots = native(path)
        else:
            rows, roots = read_rows(path, encode)
        positions = sum(len(x) for x, _ in rows)
        targets = sum(sum(m) for _, m in rows)
        if positions != (96 if demo else BUDGET) or not targets:
            raise ValueError(f"{k}: invalid budget {positions} positions, {targets} targets")
        if roots & held:
            raise ValueError("held-out root in train")
        gold = {tuple(p + a) for data in benches.values() for p, a, _, _ in data}
        if any(tuple(x) in gold for x, _ in rows):
            raise ValueError("held-out sequence in train")
        packages[k] = rows
        plan["packages"][k] = dict(sha256=digest(path.read_bytes()), positions=positions, targets=targets)
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "plan.json"
    if frozen.exists() and json.loads(frozen.read_text()) != plan:
        raise ValueError("changed plan, use fresh output")
    save(frozen, plan)
    if not execute:
        return plan
    import torch

    if demo:
        torch.set_num_threads(1)
    runtime = dict(torch=str(torch.__version__), hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    results = []
    for k, rows in packages.items():
        for design in cfg["designs"]:
            for seed in cfg["seeds"]:
                receipt = out / f"cell-{len(results):04}.json"
                identity = dict(package=k, design=design, seed=seed, plan=digest(frozen.read_bytes()), runtime=runtime)
                if receipt.exists():
                    cell = json.loads(receipt.read_text())
                    if cell["identity"] != identity:
                        raise ValueError("stale receipt")
                else:
                    cell = dict(identity=identity, **fit(rows, benches, design, seed, vocab, device, demo))
                    save(receipt, cell)
                results.append(cell)
    controls = {}
    with (out / "matrix.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "package",
                "design",
                "seed",
                "bench",
                "nats_byte",
                "nats_token",
                "exact",
                "paired",
                "delta_nats_byte",
                "delta_exact",
                "package_delta_nats_byte",
                "design_delta_nats_byte",
                "package_delta_exact",
                "design_delta_exact",
                "seconds",
                "visits",
            ]
        )
        for cell in results:
            ident = cell["identity"]
            for b in benches:
                s = cell["scores"][b]
                key = (ident["seed"], b)
                ref = controls.setdefault(key, s)
                package_ref = controls.setdefault((*key, "package", ident["design"]), s)
                design_ref = controls.setdefault((*key, "design", ident["package"]), s)
                writer.writerow(
                    [
                        ident["package"],
                        ident["design"],
                        ident["seed"],
                        b,
                        s["nats_byte"],
                        s["nats_token"],
                        s["exact"],
                        s["paired"],
                        s["nats_byte"] - ref["nats_byte"],
                        s["exact"] - ref["exact"],
                        s["nats_byte"] - package_ref["nats_byte"],
                        s["nats_byte"] - design_ref["nats_byte"],
                        s["exact"] - package_ref["exact"],
                        s["exact"] - design_ref["exact"],
                        cell["seconds"],
                        cell["visits"],
                    ]
                )
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "demo", "check", "train"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.mode in ("demo", "fixture"):
        run(fixture(args.out), args.out, args.out, args.mode == "demo", demo=True)
    elif args.config:
        run(json.loads(args.config.read_text()), args.config.parent, args.out, args.mode == "train", args.device)
    else:
        parser.error("--config required")
