"""Bounded prompt-source intake and Prime environment census; no training admission."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_wholesale_sources import digest
from dedup import window_keys
from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer
from replay_games_prior import Screen, synthetic_prior
from replay_remaining_lanes import public_file

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/"prime-game-prompts-plan.json").read_text())
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
HOLD = re.compile(r"(?i)\b(?:AIME\s*20\d\d|MATH[- ]500|GPQA|HLE|miniF2F|HumanEval|LiveCodeBench|"
                  r"SWE[- ]bench|ARC[- ]AGI|held[- ]out|test[- ]split|benchmark[- ]answer)\b")
CONTACT = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
DOLCI_HOLD = re.compile(r"(?i)wildchat|wildjailbreak|wildguard|openthought|coconot|guanaco|aya|flan|"
                        r"sciriff|codealpaca|persona")
DOLCI_KEEP = re.compile(r"(?i)logic|puzzle|verifiable|precise|tool[-_ ]use|instruction[-_ ]following")
ENV_HOLD = re.compile(r"(?i)(?:^|[/_.-])(?:evals?|benchmarks?|heldout|sealed|outputs?|logs?|"
                      r"results?|fixtures?|testdata|gold|answer[-_]?key|snapshots?|vendor)(?:$|[/_.-])")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2)+"\n", encoding="utf-8")


def canonical(text):
    return sha(" ".join(text.casefold().split()))


def safe_text(text):
    return (isinstance(text, str) and 20 <= len(text) <= 65536 and "\x00" not in text
            and not SECRET.search(text) and not PRIVATE_PATH.search(text)
            and not CONTACT.search(text) and not HOLD.search(text))


def old_frontier(indexes):
    ledger = json.loads((HERE/"first-tranche-unified-bundle.json").read_text())
    keys, roots, counts = set(), set(), Counter()
    for p in ledger["packages"]:
        if p["id"] not in PLAN["prior_packages"]:
            continue
        path = indexes/p["artifact"]/p["manifest"]
        need(digest(path) == p["manifest_sha256"], "prior manifest mismatch")
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("prompt_sha256"):
                keys.add(row["prompt_sha256"])
            roots.add(row["root"])
            counts[p["id"]] += 1
    need(set(counts) == set(PLAN["prior_packages"]), "missing prior packages")
    # The persisted frontier expansion is in the shared ancestor branch.
    index = HERE/"frontier-scale-index"/"selected-rows.jsonl.gz"
    receipt = json.loads((index.parent/"receipt.json").read_text())
    raw = gzip.decompress(index.read_bytes())
    need(sha(raw) == receipt["selected_index_sha256"], "frontier index digest mismatch")
    for line in raw.splitlines():
        row = json.loads(line)
        keys.add(row["prompt_sha256"])
        roots.add(row["root"])
        counts["frontier_scale"] += 1
    need(counts["frontier_scale"] == 12258, "frontier scale count")
    pin = PLAN["prior_frontier"]
    url = f"https://raw.githubusercontent.com/MoralityLabAI/DataGoblin/{pin['commit']}/{pin['path']}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(20_000_001)
    need(len(data) <= 20_000_000 and sha(data) == pin["sha256"], "OpenR1 index mismatch")
    for line in gzip.decompress(data).splitlines():
        row = json.loads(line)
        keys.add(row["prompt_sha256"])
        roots.add(row["root"])
        counts["openr1"] += 1
    need(counts["openr1"] == pin["rows"], "OpenR1 count mismatch")
    return keys, roots, dict(counts)


def select_members(spec):
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(spec["repo"], token=False)
    revision = info.sha
    need(isinstance(revision, str) and HEX40.fullmatch(revision), "unresolved dataset revision")
    card = info.card_data
    lic = card.get("license") if card is not None else None
    if lic not in spec["license"]:
        return {"repo": spec["repo"], "revision": revision, "license": lic,
                "status": "license_hold", "train_members": [], "test_members": []}
    train, test = [], []
    files = [f for directory in spec.get("directories", [spec["directory"]])
             for f in api.list_repo_tree(spec["repo"], path_in_repo=directory,
                                         repo_type="dataset", revision=revision, token=False)]
    for f in files:
        name = Path(f.path).name
        split = "train" if re.fullmatch(spec["train_pattern"], name) else (
            "test" if spec.get("test_pattern") and re.fullmatch(spec["test_pattern"], name) else None)
        if split is None:
            continue
        h = getattr(getattr(f, "lfs", None), "sha256", None)
        need(isinstance(h, str) and HEX64.fullmatch(h) and isinstance(f.size, int)
             and f.size > 0, "missing source object digest")
        row = {"path": f.path, "sha256": h, "bytes": f.size}
        (train if split == "train" else test).append(row)
    need(train, "no declared train files")
    if spec.get("expected_train_members"):
        need(len(train) == spec["expected_train_members"], "incomplete train split")
        need(len(test) == spec["expected_test_members"], "incomplete validation split")
    if spec.get("test_pattern"):
        need(test and sum(x["bytes"] for x in test) <= spec["max_test_bytes"], "test coverage exceeds budget")
    selected, size = [], 0
    # Fixed path-hash order; no content-dependent selection of the archive members.
    for m in sorted(train, key=lambda x: sha(x["path"])):
        if len(selected) >= spec["max_train_members"] or size+m["bytes"] > spec["max_train_bytes"]:
            continue
        selected.append(m)
        size += m["bytes"]
    need(selected, "no train file fits")
    return {"repo": spec["repo"], "revision": revision, "license": lic, "status": "candidate_only",
            "train_members": selected, "test_members": sorted(test, key=lambda x: x["path"]),
            "available_train_members": len(train), "available_train_bytes": sum(x["bytes"] for x in train),
            "selected_train_bytes": size}


def iter_rows(spec, pin, member, *, test=False):
    import pyarrow.parquet as pq

    path = public_file(pin["repo"], pin["revision"], member["path"], member["sha256"], member["bytes"])
    if path.suffix == ".jsonl" or member["path"].endswith(".jsonl"):
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield i, json.loads(line)
        return
    file = pq.ParquetFile(path)
    names = set(file.schema_arrow.names)
    cols = {"procedural": ["task", "prompt", "answer", "level", "mode"],
            "prime": ["problem_id", "prompt", "task_type"],
            "i3": ["question", "info"],
            "synlogic": ["prompt", "data_source"],
            "dolci": ["id", "messages", "source_dataset", "domain"]}[spec["kind"]]
    if spec["kind"] == "prime" and "task_type" not in names:
        cols = [x for x in cols if x != "task_type"]
    if test and spec["kind"] != "synlogic":
        cols = ["task", "prompt"]
    need(set(cols) <= names, "unexpected parquet schema")
    i = 0
    for batch in file.iter_batches(batch_size=256, columns=cols):
        for row in batch.to_pylist():
            yield i, row
            i += 1
    need(i == file.metadata.num_rows, "incomplete parquet scan")


def meta_dict(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def synlogic_prompt(row):
    value = row.get("prompt")
    if (isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict)
            and value[0].get("role") == "user" and isinstance(value[0].get("content"), str)):
        return value[0]["content"]
    return None


def synlogic_family(row):
    value = row.get("data_source")
    return value.split("/")[-1].lower().replace("-", "_") if isinstance(value, str) else None


def project(spec, row):
    kind = spec["kind"]
    answer = None
    difficulty = None
    upstream_id = None
    if kind == "procedural":
        family = row.get("task")
        if family not in spec["families"] or row.get("mode") != "instruct":
            return None, "family_or_mode_hold"
        prompt, answer = row.get("prompt"), row.get("answer")
        difficulty = row.get("level")
        if not isinstance(answer, str) or not 0 < len(answer.strip()) <= 8192:
            return None, "answer_hold"
        if SECRET.search(answer) or PRIVATE_PATH.search(answer) or CONTACT.search(answer) or "\x00" in answer:
            return None, "answer_hold"
    elif kind == "synlogic":
        family = synlogic_family(row)
        if family not in spec["families"]:
            return None, "family_hold"
        prompt = synlogic_prompt(row)
    elif kind == "nemotron":
        if row.get("license") != "cc-by-4.0":
            return None, "row_license_hold"
        family = meta_dict(row.get("metadata")).get("source_dataset")
        prompt = row.get("question")
        answer = row.get("answer")
        upstream_id = row.get("uuid")
        if not isinstance(answer, str) or not answer.strip():
            return None, "answer_hold"
    elif kind == "prime":
        upstream_id = row.get("problem_id")
        if not isinstance(upstream_id, str) or not upstream_id:
            return None, "source_id_hold"
        family = row.get("task_type") or re.sub(r"[-_]\d+$", "", upstream_id)
        if re.search(r"(?i)(?:^|[-_])(?:code|coding|swe)(?:$|[-_])", str(family)):
            return None, "code_hold"
        prompt = row.get("prompt")
    elif kind == "i3":
        family = meta_dict(row.get("info")).get("task_name")
        prompt = row.get("question")
    else:
        family = row.get("source_dataset")
        if not isinstance(family, str) or DOLCI_HOLD.search(family) or not DOLCI_KEEP.search(family):
            return None, "source_hold"
        upstream_id = row.get("id")
        messages = row.get("messages")
        if not isinstance(messages, list):
            return None, "schema_hold"
        # Single first user turn only; no assistant answers or tool results.
        prompt = next((m.get("content") for m in messages if isinstance(m, dict)
                       and m.get("role") == "user"), None)
    if not isinstance(family, str) or not 0 < len(family) <= 160 or HOLD.search(family):
        return None, "family_hold"
    if not safe_text(prompt):
        return None, "prompt_hold"
    prompt = prompt.strip()
    if upstream_id is not None and (not isinstance(upstream_id, str) or len(upstream_id) > 200):
        upstream_id = None
    pkey = canonical(prompt)
    # Only Reasoning Core has a dedicated upstream reference-answer pair view.
    # The other sources are a separate prompt bank; never include targets in the prompt.
    pair = "User task:\n"+prompt+"\n\nReference answer:\n"+answer.strip() if kind == "procedural" else None
    return {"family": family, "prompt": prompt, "prompt_sha256": pkey,
            "root": "prompt:"+pkey, "upstream_id": upstream_id,
            "difficulty": difficulty, "answer_sha256": sha(answer.strip()) if isinstance(answer, str) else None,
            "pair": pair}, None


def audit(source, indexes, out):
    spec = next(s for s in PLAN["datasets"] if s["id"] == source)
    out.mkdir(parents=True, exist_ok=False)
    pin = select_members(spec)
    write(out/"source-pins.json", pin)
    idx = out/"selected-rows.jsonl.gz"
    counts, families, by_prompt, receipts = Counter(), Counter(), Counter(), []
    if pin["status"] != "candidate_only":
        write(out/"receipt.json", {"schema":"aleph.prompt-bank.v1", "source":source,
              "status":pin["status"], "counts":{}, "admitted_positions":0, "training_ready":False})
        return
    tok = tokenizer()
    old, _, prior_counts = old_frontier(indexes)
    prior = synthetic_prior(indexes, tok)
    screen = Screen(prior)
    # Include already persisted HOL candidates, checking their actual hashes.
    hol_dir = HERE/"games-replay-expansion/games-replay-hol/hol-replay-payload"
    hol = json.loads((hol_dir/"SUMMARY.json").read_text())
    hol_n = 0
    for src in hol["sources"]:
        path = hol_dir/(src["source"]["id"]+".jsonl.gz")
        need(digest(path) == src["payload_sha256"], "HOL payload mismatch")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids, dtype=np.uint32)
                need(len(ids) == row["frozen_tokenizer_positions"], "HOL token mismatch")
                prior[0].add(row["root"])
                prior[1].add(sha(ids.tobytes()))
                prior[2].update(int(k) for k in window_keys(ids))
                hol_n += len(ids)
    need(hol_n == hol["counts"]["selected_positions"] == 4206091, "HOL prior count")
    held, held_windows = set(), set()
    for member in pin["test_members"]:
        for _, row in iter_rows(spec, pin, member, test=True):
            counts["test_rows_scanned"] += 1
            if spec["kind"] == "synlogic":
                prompt = synlogic_prompt(row)
            else:
                prompt = row.get("prompt") if row.get("task") in spec["families"] else None
            if not isinstance(prompt, str):
                continue
            held.add(canonical(prompt))
            ids = np.asarray(tok.encode(prompt, add_special_tokens=False).ids, dtype=np.uint32)
            held_windows.update(int(x) for x in window_keys(ids))
    seen = set()
    h = hashlib.sha256()
    with idx.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as f:
        for member in pin["train_members"]:
            local = Counter()
            for ordinal, row in iter_rows(spec, pin, member):
                local["scanned_rows"] += 1
                item, reason = project(spec, row)
                if reason:
                    local[reason] += 1
                    continue
                key = item["prompt_sha256"]
                if key in old or key in held or key in seen:
                    local["exact_prompt_hold"] += 1
                    continue
                prompt = item.pop("prompt")
                pair = item.pop("pair")
                pids = np.asarray(tok.encode(prompt, add_special_tokens=False).ids, dtype=np.uint32)
                keys = {int(x) for x in window_keys(pids)}
                if keys and len(keys & held_windows)/len(keys) >= .20:
                    local["test_window_hold"] += 1
                    continue
                text = pair if pair is not None else prompt
                ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                n = len(ids)
                family = item["family"]
                if not 32 <= len(pids) <= 8192 or not n <= 12288:
                    local["length_hold"] += 1
                    continue
                if (families[family]+n > spec["per_family"]
                        or counts["selected_positions"]+local["selected_positions"]+n > spec["positions"]):
                    local["budget_hold"] += 1
                    continue
                # Screen the question itself, since copying the answer must not hide overlap.
                reason = screen.evaluate(item["root"], pids)
                if reason != "selected":
                    local[reason] += 1
                    continue
                seen.add(key)
                families[family] += n
                by_prompt[family] += len(pids)
                record = {**item, "source_repo": pin["repo"], "source_revision": pin["revision"],
                          "member": member["path"], "row": ordinal, "positions": n,
                          "prompt_positions": len(pids), "source_sha256": sha(text),
                          "view": "upstream_reference_pair" if pair else "prompt_only",
                          "lane": "game_planning_reference_reserve" if pair else "prompt_bank",
                          "verification": "upstream_generator_reference_not_replayed" if pair else "prompt_only",
                          "rights": pin["license"], "rights_status": "pending_review",
                          "training_ready": False}
                line = (compact(record)+"\n").encode()
                h.update(line)
                f.write(line)
                local["selected_rows"] += 1
                local["selected_positions"] += n
                local["prompt_positions"] += len(pids)
            counts.update(local)
            receipts.append({"member":member["path"], **dict(local)})
            print(compact(receipts[-1]), flush=True)
            if counts["selected_positions"] >= spec["positions"]-512:
                break
    need(counts["selected_rows"] == len(seen), "index accounting")
    receipt = {"schema":"aleph.prompt-bank.v1", "source":source, "status":"candidate_only",
               "source_pins_sha256":digest(out/"source-pins.json"), "index_sha256":h.hexdigest(),
               "compressed_sha256":digest(idx), "counts":dict(counts),
               "positions_by_family":dict(families), "prompt_positions_by_family":dict(by_prompt),
               "prior_frontier":prior_counts, "prior_synthetic":prior[3], "prior_hol_positions":hol_n,
               "test_prompt_keys":len(held), "member_receipts":receipts,
               "tokenizer_sha256":PLAN["tokenizer_sha256"], "admitted_positions":0,
               "training_ready":False, "boundary":"Prompt pointers, not jointly admitted. "
               "Reference pairs use upstream targets; no native answer replay here. "
               "OpenSpiel, Lichess, newer source workers, private history/eval and semantic dedup pending."}
    write(out/"receipt.json", receipt)
    omit = {"positions_by_family", "prompt_positions_by_family", "member_receipts"}
    print(compact({k: v for k, v in receipt.items() if k not in omit}), flush=True)


def env_census(out):
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=False)
    api = HfApi()
    datasets = []
    for d in api.list_datasets(author=PLAN["hf_author"], full=True, token=False):
        tags = sorted(d.tags or [])
        datasets.append({"repo":d.id, "revision":d.sha, "tags":tags,
                         "license_tags":[x for x in tags if x.startswith("license:")],
                         "private":bool(d.private), "gated":d.gated,
                         "status":"discovery_only"})
    write(out/"hf-organization.json", sorted(datasets, key=lambda d:d["repo"].casefold()))
    write(out/"github-organization.json", PLAN["github_discovery"])
    reports, inventory = [], []
    for src in PLAN["environment_sources"]:
        url = f"https://api.github.com/repos/{src['repo']}/git/trees/{src['tree_sha']}?recursive=1"
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read(20_000_001)
        need(len(raw) <= 20_000_000, "oversized environment tree")
        tree = json.loads(raw)
        need(tree["sha"] == src["tree_sha"] and not tree["truncated"], "incomplete environment tree")
        envs = defaultdict(list)
        for item in tree["tree"]:
            path = item["path"]
            parts = path.split("/")
            if item["type"] != "blob" or not path.startswith("environments/") or len(parts) <= src["prefix_depth"]:
                continue
            env = "/".join(parts[:src["prefix_depth"]])
            if ENV_HOLD.search(path):
                continue
            envs[env].append(item)
        for env, files in sorted(envs.items()):
            # Source and configuration pointers only. No execution and no static data
            # or gold extraction, even when a repository itself has a permissive license.
            docs = [x for x in files if Path(x["path"]).name in {"README.md","pyproject.toml","LICENSE"}]
            candidates = [{"path":x["path"],"blob":x["sha"],"bytes":x["size"]}
                          for x in docs]
            inventory.append({"repo":src["repo"],"commit":src["commit"],"environment":env,
                              "files":len(files),"metadata_pointers":candidates,
                              "status":"generator_review_only"})
        reports.append({"repo":src["repo"],"commit":src["commit"],"environments":len(envs),
                        "tree_response_sha256":sha(raw)})
    write(out/"environment-index.json", inventory)
    write(out/"receipt.json", {"schema":"aleph.prime-organization-census.v1",
          "github_discovered":len(PLAN["github_discovery"]),"hf_discovered":len(datasets),
          "environment_records":len(inventory),"repositories":reports,
          "held_repositories":PLAN["held_repos"],"admitted_positions":0,"training_ready":False})
    print(compact({"github_discovered":len(PLAN["github_discovery"]),"hf_discovered":len(datasets),
                   "environment_records":len(inventory)}), flush=True)


def self_test():
    spec = next(s for s in PLAN["datasets"] if s["kind"] == "procedural")
    row = {"task":"game_forced_win","prompt":"Find a winning move in this fictional game state.",
           "answer":"move 3","level":2,"mode":"instruct"}
    x, why = project(spec,row)
    need(why is None and x["pair"] and x["answer_sha256"] == sha("move 3"), "pair fixture")
    need(project(spec,{**row,"mode":"verification"})[0] is None, "mode fixture")
    need(project(spec,{**row,"prompt":"AIME 2025 benchmark-answer example."})[0] is None, "held task fixture")
    need(canonical(" Foo \n BAR ") == canonical("foo bar"), "prompt canonicalization")
    d = next(s for s in PLAN["datasets"] if s["kind"] == "dolci")
    item, _ = project(d,{"source_dataset":"logic_puzzles","messages":[
        {"role":"user","content":"Solve this fictional constraint puzzle."},
        {"role":"assistant","content":"secret target"}]})
    need(item and item["pair"] is None and "secret target" not in item["prompt"], "prompt-only fixture")
    need(project(d,{"source_dataset":"wildchat","messages":[]})[0] is None,"privacy source hold")
    if any(s["kind"] == "synlogic" for s in PLAN["datasets"]):
        syn = next(s for s in PLAN["datasets"] if s["kind"] == "synlogic")
        item, reason = project(syn, {"data_source": "sudoku", "prompt": [
            {"role": "user", "content": "Solve this fictional Sudoku instance."}]})
        need(item and reason is None and item["pair"] is None, "SynLogic prompt fixture")
        need(project(syn, {"data_source": "arc_agi", "prompt": []})[0] is None, "SynLogic ARC hold")
    print("PASS: prompt projection, provenance and split fixtures")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=[s["id"] for s in PLAN["datasets"]]+["org"])
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.source == "org":
        env_census(a.out)
    else:
        need(a.source and a.indexes and a.out, "missing input")
        audit(a.source,a.indexes,a.out)
