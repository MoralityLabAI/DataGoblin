"""TF-12: pinned historical Aleph tokenizer, packer and tiny eager parity audit.

Public development fixtures only. No pretrained weights, GPU, provider, or live run.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import math
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from datagoblin.hashing import sha256_file, sha256_json, sha256_text
from datagoblin.serialization import canonical_json

from .tf08_budget import CONTEXT, EPOCHS, render
from .tf10_routing import generate
from .tf11_compact import attach_keys, audit, compact_row, compare_rows, decode_answer, decode_prompt, encode_prompt

HISTORICAL = "63e79f3b877ec9368db0b312f17ea38a92cfe34e"
TOKENIZER_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
PACKER_SHA256 = "6fae20996642ce1bf94a455ad366b7b1db3893761bdb803ed356d5d64795c465"
PRODUCTION = "training/aleph_next/candidate01"
PACKING = "training/aleph_rlt_placement"
BLOBS = {
    f"{PRODUCTION}/production.py": "3da6d379d0db4a50b47dafa4a6131f894f7baf4e",
    f"{PACKING}/packing.py": "cd7b016d1899910a4ca50a16ed7e95cdae43e909",
    f"{PRODUCTION}/colab10m_xla.py": "613665a0642e1f82b009fad8cbdc927457f73db2",
    f"{PRODUCTION}/restart.py": "43d4840b389b6589819c0ba4a53e3f1100e0ed42",
    f"{PRODUCTION}/colab10m.py": "724728ccf7ed4d745fc61720aeadda392d518f3d",
    f"{PACKING}/gym.py": "3553cfc77a86ab6957816aaac82565c5da68275e",
}


def historical_modules(root):
    """Verify a separate read-only historical checkout before any import."""
    root = root.resolve(strict=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != HISTORICAL or git(
        "status", "--porcelain", "--untracked-files=all", "--", PRODUCTION, PACKING
    ):
        raise ValueError("historical runner must be the exact clean pinned checkout")
    for path, blob in BLOBS.items():
        if git("hash-object", path) != blob:
            raise ValueError("historical source blob mismatch: " + path)
    if sha256_file(root / PACKING / "packing.py") != PACKER_SHA256:
        raise ValueError("historical packer SHA-256 mismatch")
    sys.path[:0] = [str(root / PRODUCTION), str(root / PACKING)]
    production = importlib.import_module("production")
    packing = importlib.import_module("packing")
    if Path(production.__file__).resolve() != root / PRODUCTION / "production.py":
        raise ValueError("unexpected production import")
    if Path(packing.__file__).resolve() != root / PACKING / "packing.py":
        raise ValueError("unexpected packer import")
    return production, packing


class HistoricalCodec:
    def __init__(self, path, production):
        if path.is_symlink() or not path.is_file() or sha256_file(path) != TOKENIZER_SHA256:
            raise ValueError("require exact public historical tokenizer bytes")
        self.backend = production.load_tokenizer(path)
        self.backend.no_padding()
        self.backend.no_truncation()
        self.eos = self.backend.token_to_id("<|endoftext|>")
        if self.eos != 0 or self.backend.get_vocab_size() != 49152:
            raise ValueError("unexpected historical tokenizer geometry")
        self.identity = {
            "kind": "historical_public_smolLM2", "repo": "HuggingFaceTB/SmolLM2-135M",
            "revision": TOKENIZER_REVISION, "sha256": TOKENIZER_SHA256,
            "version": "0.22.2", "vocab": 49152, "eos": self.eos,
            "literal_control_tokens_as_text": True,
        }

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=False)


def record(row, presentation):
    """Convert one checked TF-11 response to the historical token-mask contract."""
    if row["split"] != "train" or row["verification"]["passed"] is not True:
        raise ValueError("only verified training candidates")
    if type(presentation) is not int or not 1 <= presentation <= 4:
        raise ValueError("invalid presentation")
    ids, labels, start = row["input_ids"], row["labels"], row["prompt_tokens"]
    if not 0 < start < len(ids) <= CONTEXT or len(ids) != len(labels):
        raise ValueError("invalid response geometry")
    if labels[:start] != [-100] * start or labels[start:] != ids[start:]:
        raise ValueError("incorrect response-only loss mask")
    if row["response_tokens"] != len(ids) - start or row["nonpadding_tokens"] != len(ids):
        raise ValueError("incorrect token accounting")
    return {
        "root": row["root"], "family": row["family"], "split": "train", "presentation": presentation,
        "lane": "tf12_public_fixture", "objective": "checked_response",
        "response_start": start, "token_ids": ids, "target_mask": [i >= start for i in range(len(ids))],
        "receipt_sha256": sha256_json(row["verification"]),
    }


def records_for(rows, orders):
    result = []
    presentations = Counter()
    for order in orders:
        if sorted(order) != list(range(len(rows))):
            raise ValueError("invalid epoch permutation")
        for i in order:
            r = rows[i]
            presentations[r["root"]] += 1
            result.append(record(r, presentations[r["root"]]))
    return result


def whole_batches(rows, context):
    if type(context) is not int or context < 2:
        raise ValueError("invalid context")
    batches, batch, used = [], [], 0
    for row in rows:
        n = len(row["token_ids"])
        if not 1 <= n <= context:
            raise ValueError("record outside context")
        if used + n > context:
            batches.append(batch)
            batch, used = [], 0
        batch.append(row)
        used += n
    if batch:
        batches.append(batch)
    return batches


def expected_pack(rows, context, pad_id=0):
    """Independent query-index target alignment, with isolated full records."""
    ids, seg, pos, labels = [], [], [], []
    for j, row in enumerate(rows):
        tokens, mask = row["token_ids"], row["target_mask"]
        if len(tokens) != len(mask) or not tokens or mask[0]:
            raise ValueError("invalid record")
        ids.extend(tokens)
        seg.extend([j] * len(tokens))
        pos.extend(range(len(tokens)))
        labels.extend(tokens[i] if mask[i] else -100 for i in range(1, len(tokens)))
        labels.append(-100)
    used = len(ids)
    padding = context - used
    if not used or padding < 0:
        raise ValueError("invalid whole-record pack")
    ids.extend([pad_id] * padding)
    seg.extend([-1] * padding)
    pos.extend([0] * padding)
    labels.extend([-100] * padding)
    return {
        "input_ids": ids, "segment_ids": seg, "position_ids": pos,
        "labels_at_query": labels, "nonpadding": used,
    }


def boundary_counts(rows, context):
    """Predict split fragments and dropped supervised targets without the packer."""
    offset = cut = lost = affected = 0
    for row in rows:
        n = len(row["token_ids"])
        inside = [i for i in range(1, n) if (offset + i) % context == 0]
        cut += len(inside)
        lost += sum(row["target_mask"][i] for i in inside)
        affected += bool(inside)
        offset += n
    return {"record_cuts": cut, "lost_supervised_targets": lost, "records_cut": affected}


def store(folder, rows, tokenizer, packing, context):
    """Create a temporary synthetic native-stream fixture with exact row custody."""
    folder.mkdir()
    shard = folder / "train.jsonl"
    lines = [canonical_json(r) for r in rows]
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    digest = sha256_file(shard)
    index = folder / "index.sqlite"
    with closing(sqlite3.connect(index)) as db:
        db.executescript(packing.INDEX_SCHEMA)
        for family in sorted({r["family"] for r in rows}):
            db.execute("INSERT INTO families VALUES (?,?)", (family, "train"))
        for ordinal, (row, line) in enumerate(zip(rows, lines, strict=True)):
            db.execute("INSERT OR IGNORE INTO roots VALUES (?,?)", (row["root"], row["family"]))
            db.execute("INSERT INTO views VALUES (?,?,?,?,?,?)", (
                row["root"], row["presentation"], digest, ordinal, sha256_text(line), row["receipt_sha256"],
            ))
        db.commit()
    target = folder / "tokenizer.json"
    shutil.copyfile(tokenizer, target)
    manifest = {
        "schema": "aleph.packed-stream.v1", "context": context, "vocab_size": 49152, "pad_id": 0,
        "tokenizer": {"path": target.name, "sha256": sha256_file(target)},
        "registry": {"path": index.name, "sha256": sha256_file(index)},
        "shards": [{"path": shard.name, "sha256": digest, "split": "train", "records": len(rows)}],
    }
    path = folder / "manifest.json"
    path.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return path


def shape(pack):
    seg = Counter(x for x in pack["segment_ids"] if x >= 0)
    return {
        "nonpadding": pack["nonpadding"], "labels": sum(x != -100 for x in pack["labels_at_query"]),
        "segments": list(seg.values()), "padding": len(pack["input_ids"]) - pack["nonpadding"],
        "label_positions_sha256": sha256_json([x != -100 for x in pack["labels_at_query"]]),
    }


def pack_audit(rows, tokenizer, packing, folder, context=CONTEXT):
    if not rows:
        raise ValueError("no matched training slots")
    path = store(folder, rows, tokenizer, packing, context)
    total = sum(len(r["token_ids"]) for r in rows)
    targets = sum(sum(r["target_mask"]) for r in rows)
    predicted = boundary_counts(rows, context)
    ordinary, whole = [], []
    with packing.PackedStream(path, sha256_file(path), "train") as stream:
        while (pack := stream.next_pack(total)) is not None:
            ordinary.append(shape(pack))
        if stream.state["processed"] != total:
            raise ValueError("ordinary packing lost input positions")
    ordinary_targets = sum(s["labels"] for s in ordinary)
    if targets - ordinary_targets != predicted["lost_supervised_targets"]:
        raise ValueError("ordinary boundary accounting differs")
    if sum(len(s["segments"]) for s in ordinary) != len(rows) + predicted["record_cuts"]:
        raise ValueError("ordinary record fragmentation differs")
    stop = 0
    with packing.PackedStream(path, sha256_file(path), "train") as stream:
        for batch in whole_batches(rows, context):
            expected = expected_pack(batch, context)
            stop += expected["nonpadding"]
            got = stream.next_pack(stop)
            if got != expected:
                raise ValueError("historical whole-record pack differs from independent construction")
            whole.append(shape(got))
        if stream.state["processed"] != total or stream.state["targets"] != targets:
            raise ValueError("whole-record packing lost positions or targets")
    return {
        "rows": len(rows), "positions": total, "requested_targets": targets,
        "ordinary": {
            **predicted, "actual_targets": ordinary_targets, "packs": len(ordinary),
            "padding": sum(s["padding"] for s in ordinary), "shape_sha256": sha256_json(ordinary),
        },
        "whole_records": {
            "record_cuts": 0, "lost_supervised_targets": 0, "actual_targets": targets, "packs": len(whole),
            "padding": sum(s["padding"] for s in whole), "shape_sha256": sha256_json(whole),
        },
    }


def eager_parity(rows, packing, root):
    """Tiny random native Aleph, full tokenizer vocab, CPU FP32; no checkpoint load."""
    import torch

    native = importlib.import_module("colab10m_xla")
    if Path(native.__file__).resolve() != root.resolve() / PRODUCTION / "colab10m_xla.py":
        raise ValueError("unexpected historical trainer import")
    torch.set_num_threads(1)
    torch.manual_seed(1212)
    model = native.Aleph(width=16, vocab=49152, heads=4, kv=1, core_ff=70)
    challenger = copy.deepcopy(model)
    selected = rows[:3]
    if len(selected) != 3:
        raise ValueError("eager parity requires three records")
    context = max(sum(len(r["token_ids"]) for r in selected[:2]), len(selected[2]["token_ids"])) + 2
    if context > 1024:
        raise ValueError("tiny eager fixture exceeds cap")
    packs = [expected_pack(selected[:2], context), expected_pack(selected[2:], context)]
    count = sum(sum(v != -100 for v in p["labels_at_query"]) for p in packs)
    ref_loss = got_loss = max_logit = 0.0
    for pack in packs:
        z = packing.reference_logits(model, pack)
        num, _ = packing.token_loss_sum(z, pack["labels_at_query"])
        valid = torch.tensor(pack["labels_at_query"]) != -100
        ref_selected = z.detach()[0, valid].clone()
        (num / count).backward()
        ref_loss += float(num.detach())
        del z, num
        ids, pos, seg, y = native.tensors(pack, torch.device("cpu"), context)
        z = native.logits(challenger, ids, pos, seg, torch.float32, False)
        actual = z.detach()[0, valid]
        torch.testing.assert_close(actual, ref_selected, atol=2e-4, rtol=2e-4)
        max_logit = max(max_logit, float((actual - ref_selected).abs().max()))
        num = native.loss_sum(z, y)
        (num / count).backward()
        got_loss += float(num.detach())
        del z, num
    error = scale = 0.0
    for (name, p), (other, q) in zip(model.named_parameters(), challenger.named_parameters(), strict=True):
        if name != other or p.grad is None or q.grad is None or not torch.isfinite(q.grad).all():
            raise ValueError("missing or invalid native gradient")
        error += float((p.grad - q.grad).square().sum())
        scale += float(p.grad.square().sum())
    rel = math.sqrt(error / max(scale, 1e-30))
    delta = abs(got_loss - ref_loss) / count
    if rel > 1e-4 or delta > 2e-4:
        raise ValueError("historical FP32 loss/gradient tolerance failed")
    # Native allowed-pair mask must agree with direct segment/causality construction.
    for pack in packs:
        segments = pack["segment_ids"]
        expected = torch.tensor([
            [(a >= 0 and a == b and j <= i) or (a < 0 and i == j) for j, b in enumerate(segments)]
            for i, a in enumerate(segments)
        ], dtype=torch.bool)
        if not torch.equal(packing.sdpa_mask(segments)[0, 0], expected):
            raise ValueError("segment attention mask differs")
    return {
        "status": "HISTORICAL_TINY_EAGER_PARITY_PASSED", "torch": torch.__version__,
        "model_parameters": sum(p.numel() for p in model.parameters()), "vocab": 49152, "width": 16,
        "context": context, "packs": len(packs), "global_labels": count,
        "reference_mean_loss": ref_loss / count, "native_mean_loss": got_loss / count,
        "mean_loss_abs_error": delta, "max_supervised_logit_abs_error": max_logit, "gradient_relative_l2": rel,
        "loss_limit": 2e-4, "gradient_limit": 1e-4, "segment_mask_exact": True,
        "optimizer_steps": 0, "pretrained_checkpoint_loaded": False,
    }


def run(tokenizer, historical, n=96, eager=False):
    production, packing = historical_modules(historical)
    codec = HistoricalCodec(tokenizer, production)
    tasks, rejected = generate(n)
    original, compact, failures = [], [], Counter()
    for t in tasks:
        audit(t)
        prompt, names = encode_prompt(t)
        a, b = render(t, codec), compact_row(t, codec)
        if a is None or b is None:
            failures[f"{t['split']}/over_context"] += 1
            continue
        p = b["prompt_tokens"]
        decoded_prompt = codec.decode(b["input_ids"][:p])
        decoded_answer = codec.decode(b["input_ids"][p:-1])
        try:
            if decode_prompt(decoded_prompt) != decode_prompt(prompt):
                raise ValueError("matrix changed")
            if decode_answer(decoded_answer, names) != decode_answer(b["target"], names):
                raise ValueError("path changed")
        except ValueError:
            failures[f"{t['split']}/semantic_decode"] += 1
            continue
        if decoded_prompt != prompt or decoded_answer != b["target"]:
            failures[f"{t['split']}/nonidentical_surface"] += 1
        original.append(attach_keys(a, t))
        compact.append(attach_keys(b, t))
    a, _, _, _ = compare_rows(original)
    b, u, v, orders = compare_rows(compact)
    if not u or not v:
        raise ValueError("tokenizer produced no matched slots")
    ru, rv = records_for(u, orders), records_for(v, orders)
    exposures = Counter(r["root"] for r in [*ru, *rv])
    if max(exposures.values()) > 4:
        raise ValueError("exposure cap exceeded")
    with tempfile.TemporaryDirectory(prefix="tf12-native-") as tmp:
        folder = Path(tmp)
        pu = pack_audit(ru, tokenizer, packing, folder / "uniform")
        pv = pack_audit(rv, tokenizer, packing, folder / "novelty")
        # Two individually in-context records force an ordinary cut at a supervised token.
        control_rows = [
            {**ru[0], "token_ids": [2, 3, 4, 5, 6, 0],
             "target_mask": [False, False, True, True, True, True],
             "response_start": 2, "root": f"public-boundary-control-{i}", "presentation": 1}
            for i in range(2)
        ]
        control = pack_audit(control_rows, tokenizer, packing, folder / "control", context=8)
        if control["ordinary"]["lost_supervised_targets"] != 1:
            raise ValueError("historical boundary-loss negative control failed")
    if pu != pv:
        raise ValueError("paired native pack shapes or loss budgets differ")
    passed = (
        len(tasks) == 2 * n and not failures and b["calibration_rows"] == n
        and b["matched_slots"] * 20 >= n * 9 and b["matched_slots"] > a["matched_slots"]
        and b["different_roots_per_arm"] >= 8 and b["all_train_nonpadding"] < a["all_train_nonpadding"]
    )
    return {
        "schema": "TF-12/v1", "scope": "public historical tokenizer and packer engineering audit",
        "historical_commit": HISTORICAL, "historical_source_blobs": BLOBS,
        "tokenizer": codec.identity, "context": CONTEXT, "epochs": EPOCHS,
        "tasks": len(tasks), "suite_sha256": sha256_json(tasks), "rejected": rejected,
        "decode_failures": dict(failures),
        "original": a, "compact": b, "native_pack_audit": pu, "boundary_control": control,
        "max_shared_presentations": max(exposures.values()),
        "eager": eager_parity(ru, packing, historical) if eager else {"status": "NOT_RUN"},
        "decision": "HISTORICAL_TOKEN_STAGING_PASSED" if passed else "HISTORICAL_TOKEN_STAGING_FAILED",
        "source_sha256": sha256_file(Path(__file__)), "current_checkpoint_attested": False,
        "training_ready": False, "checkpoint_training_authorized": False, "model_api_calls": 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--historical", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-split", type=int, default=96)
    p.add_argument("--eager", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = run(a.tokenizer, a.historical, a.per_split, a.eager)
    a.out.mkdir(parents=True)
    (a.out / "manifest.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
    print("TF12_SUMMARY " + canonical_json(result))


if __name__ == "__main__":
    main()
