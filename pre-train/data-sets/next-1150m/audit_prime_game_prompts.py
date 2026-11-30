"""Pointer-only, train-split prompt census for Prime Intellect and game tasks.

Do not execute upstream game code or publish prompt text, hidden rules, answer
columns, completions, tests, or verifier payloads. Training admission is private.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath

from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "prime-game-prompt-plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
SHA40 = re.compile(r"^[a-f0-9]{40}$")
SHA64 = re.compile(r"^[a-f0-9]{64}$")
TRAIN = re.compile(r"^train(?:[-_][^/]*)?\.parquet$")
HOLD = re.compile(
    r"(?i)(?:^|[/_. -])(?:test|eval|validation|valid|dev|heldout|holdout|sealed|"
    r"benchmark|benchmarks|mini[-_]?f2f|aime(?:20)?\d*|math500|gpqa|bbh|bbeh|"
    r"mmlu|arc[-_]?agi|rearc|humaneval|livecodebench|hle|gsm8k)(?:$|[/_. -])"
)
GAME = re.compile(
    r"(?i)boxnet|countdown|sudoku|futoshiki|kakurasu|knight.swap|mahjong|maze|"
    r"n.queens|puzzle24|game.of.24|rush.hour|sokoban|survo|hanoi|tsumego|"
    r"rubik|game.of.life|mastermind|hanabi|wordle|nonogram|cryptarithm|"
    r"slitherlink|zebra|chess|tic.tac.toe|othello|nim|battleship"
)
META_COLS = ("task", "data_source", "task_type", "task_group", "problem_id",
             "metadata", "source_dataset", "level", "mode", "difficulty", "info")
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc0-1.0",
              "cc-by-4.0", "cc-by-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0"}


def sha(raw):
    return hashlib.sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def train_member(path, config):
    parts = PurePosixPath(path).parts
    if not parts or any(HOLD.search(p) for p in parts):
        return False
    if config and config not in parts[:-1] and not parts[-1].startswith(config+"-train"):
        return False
    return bool(TRAIN.fullmatch(parts[-1]) or (
        parts[-1].endswith(".parquet") and "train" in parts[:-1]
    ) or (config and re.fullmatch(re.escape(config)+r"-train(?:[-_].*)?\.parquet", parts[-1])))


def project(value):
    if isinstance(value, str):
        if re.search(r"(?i)<\|(?:im_start\|>assistant|assistant\|>|start_header_id\|>assistant)", value):
            return None
        return value.strip()
    if isinstance(value, list) and value:
        messages = []
        for item in value:
            if not isinstance(item, dict):
                return None
            role, content = item.get("role"), item.get("content")
            if role not in {"system", "user"} or not isinstance(content, str):
                return None
            messages.append((role, content.strip()))
        if not any(role == "user" for role, _ in messages):
            return None
        if len(messages) == 1 and messages[0][0] == "user":
            return messages[0][1]
        return "\n".join(role+": "+content for role, content in messages)
    return None


def label(row):
    for k in ("metadata", "info"):
        obj = row.get(k)
        if isinstance(obj, str) and len(obj) <= 1_000_000:
            try:
                obj = json.loads(obj)
            except json.JSONDecodeError:
                obj = None
        if isinstance(obj, dict):
            for name in ("source_dataset", "task", "task_name", "data_source", "task_type"):
                v = obj.get(name)
                if isinstance(v, str) and 0 < len(v) <= 120:
                    return v
    for k in ("task", "data_source", "source_dataset", "task_type", "task_group"):
        v = row.get(k)
        if isinstance(v, str) and 0 < len(v) <= 120:
            return v
    pid = row.get("problem_id")
    if isinstance(pid, str):
        match = re.match(r"^([A-Za-z][A-Za-z_.-]{2,80})[_-]\d+$", pid)
        if match:
            return match.group(1)
    return "unclassified"


def gate(row, source):
    family = label(row)
    pid = str(row.get("problem_id") or "")
    if HOLD.search(family) or HOLD.search(pid):
        return None, None, "benchmark_hold"
    if source["filter"] == "reasoning_gym" and row.get("task_type") != "reasoning_gym":
        return None, None, "nonprocedural_hold"
    if source["filter"] == "named_procedural" and family == "unclassified":
        return None, None, "unclassified_hold"
    if source["filter"] != "general" and re.search(
            r"(?i)unscramble|verbatim.copy|memorization|wikipedia|new.york.times", family):
        return None, None, "source_text_hold"
    prompt = project(row.get(source["projection"]))
    if not prompt or not 24 <= len(prompt) <= 64000:
        return None, None, "projection_hold"
    if "\x00" in prompt or SECRET.search(prompt) or PRIVATE_PATH.search(prompt):
        return None, None, "sensitive_hold"
    # Preserve source-specific family in the manifest, never infer a game solely
    # from a narrative coding-problem title.
    return prompt, family, None


def prior_hashes(indexes):
    manifest = json.loads((HERE / PLAN["prior_exact_manifest"]).read_text())
    checked, hashes = [], set()
    for item in manifest["packages"]:
        if item["id"] not in PLAN["prior_package_ids"]:
            continue
        path = indexes / item["artifact"] / item["manifest"]
        require(digest(path) == item["manifest_sha256"], "prior manifest SHA mismatch")
        opener = gzip.open if path.suffix == ".gz" else open
        n = 0
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                v = row.get("prompt_sha256")
                if isinstance(v, str) and SHA64.fullmatch(v):
                    hashes.add(v)
                    n += 1
        checked.append({"id": item["id"], "prompt_hash_rows": n})
    require(len(checked) == len(PLAN["prior_package_ids"]), "missing prior manifest")
    return hashes, checked


def api_members(source):
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(source["repo"], token=False)
    revision = info.sha
    require(isinstance(revision, str) and SHA40.fullmatch(revision), "unresolved revision")
    pinned = api.dataset_info(source["repo"], revision=revision, token=False)
    require(pinned.sha == revision, "pinned source mismatch")
    card = pinned.card_data
    license_label = card.get("license") if card is not None else None
    if not isinstance(license_label, str):
        license_label = None
    rights = "dataset_license_review_pending" if license_label in PERMISSIVE else "rights_hold"
    members = []
    for f in api.list_repo_tree(source["repo"], repo_type="dataset", revision=revision,
                                recursive=True, token=False):
        if not train_member(f.path, source.get("config")):
            continue
        size = getattr(f, "size", None)
        lfs = getattr(f, "lfs", None)
        oid = getattr(lfs, "sha256", None)
        if isinstance(size, int) and size > 0 and isinstance(oid, str) and SHA64.fullmatch(oid):
            members.append({"path": f.path, "size": size, "sha256": oid})
    members.sort(key=lambda r: sha(r["path"]))
    chosen, total = [], 0
    for m in members:
        if total + m["size"] <= source["max_bytes"]:
            chosen.append(m)
            total += m["size"]
    return revision, license_label, rights, members, chosen


def audit(source, indexes, out):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=False)
    counts, families, game = Counter(), Counter(), Counter()
    hashes, checked = prior_hashes(indexes)
    seen = set()
    tok = tokenizer()
    rev, license_label, rights, members, chosen = api_members(source)
    result = {"repo": source["repo"], "revision": rev, "license_metadata": license_label,
              "rights_status": rights, "all_train_members": len(members),
              "selected_members": chosen, "prior_packages": checked}
    (out / "source-pins.json").write_text(json.dumps(result, sort_keys=True, indent=2)+"\n")
    idx = out / "selected-prompts.jsonl.gz"
    with idx.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        for m in chosen:
            if counts["positions"] >= source["max_positions"]-32 or counts["rows"] >= PLAN["max_rows_per_source"]:
                break
            path = Path(hf_hub_download(source["repo"], m["path"], repo_type="dataset", revision=rev, token=False))
            require(path.stat().st_size == m["size"] and digest(path) == m["sha256"], "source member hash mismatch")
            pf = pq.ParquetFile(path)
            fields = set(pf.schema_arrow.names)
            if source["projection"] not in fields:
                counts["schema_hold_members"] += 1
                continue
            cols = [source["projection"], *(k for k in META_COLS if k in fields)]
            ordinal = 0
            for batch in pf.iter_batches(batch_size=128, columns=cols):
                for row in batch.to_pylist():
                    rn = ordinal
                    ordinal += 1
                    if counts["rows"] >= PLAN["max_rows_per_source"]:
                        break
                    counts["rows"] += 1
                    text, family, reason = gate(row, source)
                    if reason:
                        counts[reason] += 1
                        continue
                    h, norm = sha(text), sha(normalize(text))
                    if h in hashes or norm in hashes or h in seen or norm in seen:
                        counts["duplicate_hold"] += 1
                        continue
                    n = len(tok.encode(text, add_special_tokens=False).ids)
                    if not 8 <= n <= 8192 or n+families[family] > PLAN["per_family_positions"] \
                            or n+counts["positions"] > source["max_positions"]:
                        counts["budget_or_length_hold"] += 1
                        continue
                    rec = {
                        "source_id": source["id"], "repo": source["repo"], "revision": rev,
                        "member": m["path"], "member_sha256": m["sha256"], "row": rn,
                        "source_split": "train", "projection": source["projection"], "family": family,
                        "game_family": bool(GAME.search(family)), "prompt_sha256": h,
                        "normalized_prompt_sha256": norm, "positions": n,
                        "license_metadata": license_label, "rights_status": rights,
                        "root": "prompt:"+norm, "lane": "prompt_bank", "training_ready": False,
                    }
                    f.write((json.dumps(rec, sort_keys=True, separators=(",", ":"))+"\n").encode())
                    counts["selected_rows"] += 1
                    counts["positions"] += n
                    families[family] += n
                    game["game" if rec["game_family"] else "other"] += n
                    seen.update((h, norm))
                if counts["rows"] >= PLAN["max_rows_per_source"] or counts["positions"] >= source["max_positions"]-32:
                    break
            print(json.dumps({"member": m["path"], "counts": dict(counts)}), flush=True)
    receipt = {"schema": "aleph.prime-game-prompt.source.v1", "source_id": source["id"], **result,
               "counts": dict(counts), "family_positions": dict(families), "game_positions": dict(game),
               "index_sha256": digest(idx), "pins_sha256": digest(out / "source-pins.json"),
               "plan_sha256": digest(PLAN_PATH), "tokenizer_sha256": PLAN["tokenizer_sha256"],
               "admitted_positions": 0, "training_ready": False,
               "boundary": "Prompt pointers only; underlying licenses and private history/eval review pending."}
    (out / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    print(json.dumps(receipt), flush=True)


def census(out):
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for info in HfApi().list_datasets(author="PrimeIntellect", limit=500, token=False):
        rows.append({"repo": info.id, "revision_if_returned": getattr(info, "sha", None),
                     "tags": sorted(getattr(info, "tags", None) or []), "metadata_only": True})
    rows.sort(key=lambda r: r["repo"])
    path = out / "prime-hf-datasets.json"
    path.write_text(json.dumps(rows, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    result = {"schema": "aleph.prime-org.census.v1", "dataset_records": len(rows),
              "github_search_records": PLAN["prime_org_census"]["search_result_count"],
              "index_sha256": digest(path), "admitted_positions": 0, "training_ready": False,
              "boundary": "Bounded public discovery; no claim of exhaustive organization coverage."}
    (out / "receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(json.dumps(result), flush=True)


def reconcile(results, out):
    out.mkdir(parents=True, exist_ok=False)
    receipts = []
    for source_id in PLAN["source_priority"]:
        src = results / ("prompt-bank-"+source_id)
        if not (src / "receipt.json").is_file():
            continue
        r = json.loads((src / "receipt.json").read_text())
        require(r["source_id"] == source_id and r["plan_sha256"] == digest(PLAN_PATH)
                and r["index_sha256"] == digest(src / "selected-prompts.jsonl.gz")
                and r["pins_sha256"] == digest(src / "source-pins.json")
                and r["admitted_positions"] == 0 and r["training_ready"] is False, "worker receipt mismatch")
        receipts.append((src, r))
    require(receipts, "no completed prompt workers")
    # Prefer source-level permissive metadata; held rows never displace
    # reviewable rows when two sources carry identical prompts.
    receipts.sort(key=lambda x: (x[1]["rights_status"] == "rights_hold",
                                  PLAN["source_priority"].index(x[1]["source_id"])))
    seen, counts, by_source, by_family = set(), Counter(), Counter(), Counter()
    idx = out / "combined-prompt-index.jsonl.gz"
    with idx.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as dest:
        for src, r in receipts:
            nrows = npos = 0
            with gzip.open(src / "selected-prompts.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    require(row["source_id"] == r["source_id"] and row["revision"] == r["revision"]
                            and row["source_split"] == "train", "invalid source row")
                    nrows += 1
                    npos += row["positions"]
                    keys = (row["prompt_sha256"], row["normalized_prompt_sha256"])
                    if any(k in seen for k in keys):
                        counts["cross_source_duplicate_rows"] += 1
                        counts["cross_source_duplicate_positions"] += row["positions"]
                        continue
                    n = row["positions"]
                    if counts["positions"]+n > PLAN["global_max_positions"]:
                        counts["global_budget_hold_positions"] += n
                        continue
                    seen.update(keys)
                    counts["rows"] += 1
                    counts["positions"] += n
                    counts[row["rights_status"]+"_positions"] += n
                    counts["game_positions"] += n if row["game_family"] else 0
                    by_source[row["source_id"]] += n
                    by_family[row["family"]] += n
                    dest.write(line.encode())
            require(nrows == r["counts"].get("selected_rows", 0) and npos == r["counts"].get("positions", 0),
                    "worker index counts mismatch")
    report = {"schema": "aleph.prime-game-prompt.combined.v1", "counts": dict(counts),
              "source_positions": dict(by_source), "family_positions": dict(by_family),
              "completed_sources": [r["source_id"] for _, r in receipts],
              "missing_sources": [s for s in PLAN["source_priority"] if s not in {r["source_id"] for _, r in receipts}],
              "index_sha256": digest(idx), "plan_sha256": digest(PLAN_PATH),
              "admitted_positions": 0, "training_ready": False,
              "boundary": "Independent prompt-only task bank. No pretrain quota credit, completion labels, "
                          "semantic dedup, or private heldout admission."}
    (out / "SUMMARY.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(json.dumps(report), flush=True)


def self_test():
    require(train_member("data/train-00000-of-00003.parquet", None), "train member")
    require(train_member("logic/train.parquet", "logic"), "logic member")
    require(not train_member("math/train.parquet", "logic"), "config gate")
    require(not train_member("test/train.parquet", None), "test member")
    require(not train_member("data/validation.parquet", None), "validation member")
    require(project([{"role": "user", "content": "task"}]) == "task", "user projection")
    require(project([{"role": "assistant", "content": "answer"}]) is None, "answer exclusion")
    require(project("<|im_start|>assistant\nanswer") is None, "chat answer exclusion")
    s = PLAN["sources"][0]
    require(gate({"task_type": "reasoning_gym", "metadata": '{"source_dataset":"arc_agi"}',
                  "prompt": "A sufficiently long test puzzle."}, s)[2] == "benchmark_hold", "benchmark hold")
    require(gate({"task_type": "unscramble_sentence", "prompt": "A sufficiently long prompt."},
                 s)[2] == "nonprocedural_hold", "nonprocedural hold")
    require(label({"metadata": '{"source_dataset":"sudoku"}', "task_type": "reasoning_gym"})
            == "sudoku", "family identity")
    print("PASS: train split, prompt projection, answer exclusion, family and benchmark gates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("self-test", "audit", "census", "reconcile"))
    p.add_argument("--source", choices=PLAN["source_priority"])
    p.add_argument("--indexes", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "audit":
        audit(next(s for s in PLAN["sources"] if s["id"] == a.source), a.indexes, a.out)
    elif a.action == "census":
        census(a.out)
    else:
        reconcile(a.results, a.out)
