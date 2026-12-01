"""Train-only, auditable export of all twelve DG-TASTE curriculum stages."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

VERSION = "dg-taste-corpus-v1"
PACKAGE = "datagoblin.training_gym."
# Stage versions 06/07 revisit 13-15, stage 09 revisits 16-18.
STAGES = {
    1: ("taste_cli", (1, 2, 3), None),
    2: ("taste_deep_cli", (4, 5, 6), None),
    3: ("taste_adaptive_cli", (7, 8, 9), None),
    4: ("taste_open_cli", (10, 11, 12), None),
    5: ("taste_prospective_cli", (13, 14, 15), "expanded"),
    6: ("taste_acquisition_cli", (13, 14, 15), "target"),
    7: ("taste_robust_cli", (13, 14, 15), "robust"),
    8: ("taste_criticism_cli", (16, 17, 18), "gated"),
    9: ("taste_gate_cli", (16, 17, 18), None),
    10: ("taste_meta", (19, 20, 21), None),
    11: ("taste_delayed", (22, 23, 24), None),
    12: ("taste_transfer", (25, 26, 27), None),
}


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_plan(stages, profile):
    return [(s, d) for s in stages for d in STAGES[s][1][:1 if profile == "smoke" else 3]]


def command(stage, level, count, path, length, mode="labels"):
    module, levels, arm = STAGES[stage]
    if level not in levels:
        raise ValueError("unsupported level")
    cmd = [sys.executable, "-m", PACKAGE+module, mode, "--count", str(count), "--output", str(path)]
    if stage <= 9:
        cmd.extend(("--split", "train"))
    cmd.extend(("--difficulty" if stage <= 8 else "--levels", str(level)))
    if arm:
        cmd.extend(("--arm", arm))
    if stage == 12:
        cmd.extend(("--length", str(length)))
    return cmd


def environment(root, stage):
    env = {k: v for k, v in os.environ.items() if not (k.startswith("DG_TASTE") and k.endswith("ROOT"))}
    key = "DG_TASTE_ROOT" if stage <= 8 else f"DG_TASTE{stage:02d}_TRAIN_ROOT"
    env[key] = digest(f"{VERSION}:{stage}:{root}".encode())
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    return env


def check_observation(obs, level):
    if not isinstance(obs, dict) or not isinstance(obs.get("id"), str):
        raise ValueError("missing public observation identity")
    if obs.get("split", "train") != "train":
        raise ValueError("non-training observation")
    if obs.get("difficulty", obs.get("level")) != level:
        raise ValueError("unexpected difficulty")
    if {"root", "seed", "labels", "outcomes", "latent", "actual", "true_class", "category"} & obs.keys():
        raise ValueError("unexpected private top-level observation field")


def normalize(stage, level, row):
    """Stage-specific allowlists. Return source identity, lane and payload.

    This is not a semantic privacy or deduplication proof. Sources are the
    trusted train-only curriculum exporters; never import arbitrary runs here.
    """
    if not isinstance(row, dict):
        raise ValueError("invalid source row")
    if stage == 9:
        if row.get("split") != "train" or "snapshot" not in row or "work" not in row:
            raise ValueError("expected train-only paired supervision")
        check_observation(row["snapshot"]["observation"], level)
        if row["id"] != row["snapshot"]["observation"]["id"]:
            raise ValueError("checkpoint identity mismatch")
        # Outcome-derived fields live exclusively under supervision.
        payload = {"input": {k: row[k] for k in ("snapshot", "snapshot_sha256", "feature_names", "features")},
                   "supervision": {k: row[k] for k in ("continue_loss", "register_loss", "gross_gain",
                                                       "description_cost", "delta", "label", "work")}}
        yield row["id"], "decision_supervision", payload
        return
    if stage == 12:
        receipts = row["receipts"]
        if not receipts:
            raise ValueError("empty certificate stream")
        ids = []
        for rec in receipts:
            obs = rec["observation"]
            check_observation(obs, level)
            if obs["stream_id"] != row["stream"]:
                raise ValueError("wrong stream")
            ids.append(obs["id"])
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate stream observation")
        yield row["stream"], "research_trace", {"receipts": receipts}
        if row["candidate_labels"]:
            if any(x["id"] not in ids or x["source"] not in ids for x in row["candidate_labels"]):
                raise ValueError("foreign candidate label")
            yield row["stream"], "decision_supervision", {"candidate_labels": row["candidate_labels"]}
        return
    obs = row["observation"]
    check_observation(obs, level)
    if stage == 1:
        payload = {"observation": obs, "action": row["action"]}
    elif stage <= 4:
        if "grade" in row and not row["grade"].get("joint_pass"):
            raise ValueError("unverified reference")
        payload = {"observation": obs, "response": row["response"]}
    elif stage <= 8:
        tr = row["transcript"]
        if (not tr or tr[-1]["request"]["kind"] != "finish" or "result" in tr[-1]
                or any("grade" in entry for entry in tr)):
            raise ValueError("invalid or outcome-leaking transcript")
        payload = {"observation": obs, "transcript": tr}
    else:
        if not row["work"]:
            raise ValueError("empty research work")
        payload = {"observation": obs, "work": row["work"]}
    yield obs["id"], "research_trace", payload


def tokenizer(encoding=None, tokenizer_json=None, expected_sha=None):
    if tokenizer_json:
        if not expected_sha:
            raise ValueError("pin local tokenizer JSON SHA256")
        data = Path(tokenizer_json).read_bytes()
        sha = digest(data)
        if sha != expected_sha.lower():
            raise ValueError("tokenizer digest mismatch")
        from tokenizers import Tokenizer

        obj = Tokenizer.from_str(data.decode("utf-8"))
        return lambda text: len(obj.encode(text, add_special_tokens=False).ids), {
            "kind": "local_tokenizer_json", "sha256": sha, "version": importlib.metadata.version("tokenizers"),
            "special_tokens": False,
        }
    if encoding:
        import tiktoken

        obj = tiktoken.get_encoding(encoding)
        return lambda text: len(obj.encode_ordinary(text)), {
            "kind": "reference_tiktoken", "encoding": encoding, "version": importlib.metadata.version("tiktoken"),
            "special_tokens": False,
        }
    return None, {"kind": "unmeasured"}


def source_revision():
    p = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True)
    if dirty.stdout.strip():
        raise ValueError("commit tracked source changes before corpus generation")
    return p.stdout.strip()


def file_summary(path):
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
            size += len(block)
    return {"sha256": h.hexdigest(), "file_bytes": size}


def export(dest, root, plan, count, length, measure, tokenizer_info, max_tokens, timeout, revision):
    if dest.exists() or not root or count < 1 or length < 2 or timeout <= 0:
        raise ValueError("invalid output, root or resource limits")
    if max_tokens is not None and (max_tokens < 1 or measure is None):
        raise ValueError("context limit requires a tokenizer")
    dest.parent.mkdir(parents=True, exist_ok=True)
    seen, seen_ids = set(), set()
    manifest = {"schema": VERSION, "split": "train", "source_commit": revision,
                "tokenizer": tokenizer_info, "max_document_tokens": max_tokens,
                "count_per_context_level": count, "transfer_stream_length": length,
                "plan": plan, "shards": [], "totals": {}, "dedup": "exact serialized payload SHA256 only",
                "admission": "candidate_only",
                "token_scope": "text only; excludes wrappers, packing, BOS/EOS and padding"}
    totals = Counter()
    with tempfile.TemporaryDirectory(prefix=".taste-export-", dir=dest.parent) as tmp:
        tmp = Path(tmp)
        package = tmp/"package"
        package.mkdir()
        for stage, level in plan:
            raw = tmp/"source.jsonl"
            started = time.monotonic()
            subprocess.run(command(stage, level, count, raw, length), env=environment(root, stage),
                           check=True, timeout=timeout)
            counters, handles = {}, {}
            source_rows = 0
            try:
                with raw.open(encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        source_rows += 1
                        for source_id, lane, payload in normalize(stage, level, row):
                            key = stage, source_id, lane
                            if key in seen_ids:
                                raise ValueError("duplicate source identity")
                            seen_ids.add(key)
                            text = canonical(payload)
                            data = text.encode("utf-8")
                            sha = digest(data)
                            if sha in seen:
                                totals["exact_duplicates_removed"] += 1
                                continue
                            seen.add(sha)
                            n = None if measure is None else measure(text)
                            oversized = max_tokens is not None and n > max_tokens
                            disposition = "oversized" if oversized else "candidate"
                            group = f"{lane}-{disposition}"
                            filename = f"taste{stage:02d}-l{level}-{group}.jsonl"
                            if group not in handles:
                                handles[group] = (package/filename).open("x", encoding="utf-8", newline="\n")
                                counters[group] = Counter()
                            handles[group].write(canonical({
                                "schema": VERSION, "split": "train", "stage": stage, "level": level,
                                "source_id": source_id, "lane": lane, "disposition": disposition,
                                "sha256": sha, "text_tokens": n, "text": text,
                            })+"\n")
                            counters[group].update(documents=1, text_bytes=len(data), tokens=n or 0)
                if source_rows != 12*count:
                    raise ValueError(f"stage {stage} level {level}: expected {12*count}, got {source_rows}")
            finally:
                for f in handles.values():
                    f.close()
            raw.unlink()
            totals["source_rows"] += source_rows
            for group, counter in sorted(counters.items()):
                filename = f"taste{stage:02d}-l{level}-{group}.jsonl"
                row = {"file": filename, "stage": stage, "level": level, "group": group, **counter,
                       **file_summary(package/filename), "generation_wall_s": round(time.monotonic()-started, 4)}
                if measure is None:
                    row["tokens"] = None
                manifest["shards"].append(row)
                for metric in ("documents", "text_bytes", "tokens"):
                    totals[group+"_"+metric] += counter[metric]
        manifest["totals"] = dict(totals)
        if measure is None:
            for key in manifest["totals"]:
                if key.endswith("_tokens"):
                    manifest["totals"][key] = None
        (package/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        if dest.exists():
            raise FileExistsError(dest)
        package.rename(dest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "export"))
    parser.add_argument("--profile", choices=("smoke", "all"), default="smoke")
    parser.add_argument("--stages", type=int, nargs="+", choices=range(1, 13), default=list(STAGES))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--length", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-tokens", type=int)
    tok = parser.add_mutually_exclusive_group()
    tok.add_argument("--encoding")
    tok.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--tokenizer-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if len(set(args.stages)) != len(args.stages) or args.count < 1 or args.length < 2:
        parser.error("distinct stages, positive count and length >= 2 required")
    plan = make_plan(args.stages, args.profile)
    if args.mode == "plan":
        print(json.dumps({"plan": plan, "source_rows": len(plan)*12*args.count}, indent=2))
        return
    root = os.environ.get("DG_TASTE_CORPUS_TRAIN_ROOT")
    if not args.output or not root:
        parser.error("output and dedicated DG_TASTE_CORPUS_TRAIN_ROOT required")
    measure, info = tokenizer(args.encoding, args.tokenizer_json, args.tokenizer_sha256)
    report = export(args.output.resolve(), root, plan, args.count, args.length, measure, info,
                    args.max_tokens, args.timeout, source_revision())
    print(json.dumps(report["totals"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
