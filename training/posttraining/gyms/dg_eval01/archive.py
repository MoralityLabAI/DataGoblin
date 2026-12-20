"""Read historical aggregates and completed replay outputs, never the sealed datasets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from score_dev import ARMS, digest, rows, verify

from datagoblin.hillclimb.paired import check, sha, transitions

BASE = "frozen_aleph"
FINAL = "ckpt_final"
PLAIN = "plain_topk"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]


def norm(text):
    return " ".join(text.lower().split())


def write(p, value):
    p.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")


def bounds(a, b):
    old, new = a["samples"], b["samples"]
    check([x["id"] for x in old] == [x["id"] for x in new] and a["n"] == b["n"], "prefix mismatch")
    both = sum(x["ok"] and y["ok"] for x, y in zip(old, new, strict=True))
    u, v = a["answer_correct"], b["answer_correct"]
    left = u - sum(x["ok"] for x in old)
    right = v - sum(x["ok"] for x in new)
    n = a["n"]
    low = both + max(0, left + right - (n - len(old)))
    high = both + min(left, right)
    return {
        "delta": (v - u) / n,
        "n_logged": len(old),
        "n": n,
        "possible_pp_pf_fp_ff": [[i, u - i, v - i, n - u - v + i] for i in range(low, high + 1)],
    }


def first_effect(old, new):
    if old and not new:
        return "answer_string_lost"
    if not old and new:
        return "answer_string_added"
    return "changed_note_with_string" if old else "changed_note_without_string"


def envelope(a, b, pages):
    """Bound the dev interval across every completion of the two missing success sets."""
    n = len(pages)
    first = len(a["samples"])
    cats = sorted(set(pages))
    idx = [cats.index(g) for g in pages]

    def options(cell):
        yes = [i for i, x in enumerate(cell["samples"]) if x["ok"]]
        sizes = cell["answer_correct"] - len(yes)
        return {tuple(sorted(idx[i] for i in (*yes, *rest))) for rest in combinations(range(first, n), sizes)}

    left, right = options(a), options(b)
    # The mean paired contrast depends only on the signed total in each page.
    # Both success sets can overlap, so every cross-product combination is possible.
    k = len(cats)
    draws = np.random.default_rng(20261220).integers(0, k, (10000, k))
    denominator = np.bincount(idx)[draws].sum(1)

    def sums(support):
        return np.array([np.bincount(x, minlength=k)[draws].sum(1) for x in support], dtype=np.int16)

    x, y = sums(left), sums(right)
    limits = []
    for v in y:
        limits.append(np.quantile((v - x) / denominator, [0.025, 0.975], axis=1))
    return {
        "lower_min": float(min(lo.min() for lo, _ in limits)),
        "upper_max": float(max(hi.max() for _, hi in limits)),
        "possible_source_assignments": len(x) * len(y),
        "clusters": k,
        "draws": 10000,
    }


def archived(root):
    path = root / "runs/tpu_sft_01/final_handoff_receipt.json"
    run = read(verify(path, "1e6177274c8b64d0e8ade319d1a49a7ce2199d7fb3c0d2b1a0cf6c80bfb823d9"))
    manifest = read(
        verify(root / "data/splits/manifest.json", "d3f2cb860784bdf4f10645095a21810a422fd8c08213d131ef84b267cf85b2a7")
    )
    pins = {
        k: digest(root / k)
        for k in (
            "build_overnight_data.py",
            "tpu_sft_and_eval.py",
            "replay_wiki_reader.py",
            "eval_smoldata_and_gen_wiki.py",
            "action_parser.py",
        )
    }
    pins["receipt"] = digest(path)
    pins["base_local_bf16"] = "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3"
    for arm, h in ARMS.items():
        if h:
            pins[arm] = digest(verify(path.parent / "checkpoints" / (arm + ".safetensors"), h))
    pins["tokenizer"] = manifest["base_checkpoint"]["tokenizer_sha256"]
    pins["datasets"] = {x["repo"]: x["revision"] for x in manifest["pinned_datasets"].values() if not x.get("status")}
    pins["base_revision"] = manifest["base_checkpoint"]["revision"]
    result = {
        "study": manifest["id"],
        "pins": pins,
        "selected": run["best_checkpoint_tag"],
        "train_tokens": sum(r["sup_toks"] for r in run["train_log"]),
        "steps": len(run["train_log"]),
    }
    for domain in ("wiki", "smoldata"):
        data = rows(root, domain)
        ids = [r["id"] for r in data]
        result[domain + "_dev"] = {
            "ordered_id_sha256": sha(ids),
            "rows": len(data),
            "sources": len({r["page_id" if domain == "wiki" else "kaggle_dataset"] for r in data}),
            "file_sha256": manifest["file_sha256"][domain + "_dev.jsonl"],
            "shifted_mask": sum(sum(r["loss_mask"][1:]) for r in data),
        }
    for split in ("dev_results", "held_out_results"):
        raw = run[split]
        cells = {}
        for arm, v in raw.items():
            cell = v["wiki"]
            check(cell["answer_acc"] == round(cell["answer_correct"] / cell["n"], 4), "bad historical rate")
            if split == "dev_results":
                check([s["id"] for s in cell["samples"]] == [r["id"] for r in rows(root, "wiki")[:4]], "bad order")
            cells[arm] = {
                "wiki": {k: y for k, y in cell.items() if k != "samples"},
                "smoldata": v.get("smoldata"),
                "vs_frozen": bounds(raw[BASE]["wiki"], cell) if arm != BASE else None,
            }
        result[split] = cells
    dev = run["dev_results"]
    result["historical_final_interval_envelope"] = envelope(
        dev[BASE]["wiki"], dev[FINAL]["wiki"], [r["page_id"] for r in rows(root, "wiki")]
    )
    return result


def dory_match(gold, pred):
    g, p = (norm(x).strip(" .,:;\"'") for x in [gold, pred])
    return bool(g and p and p != "unknown" and (g in p or (len(p) >= 3 and p in g)))


def completed_replay(root):
    folder = root / "runs/wiki_replay_01"
    recorded = read(folder / "reader_replay_receipt.json")
    score = {}
    notes = {}
    hashes = {}
    for arm in [*ARMS, PLAIN, "gold_excerpt"]:
        files = [folder / f"{k}_{arm}.jsonl" for k in ("reader_scores", "entries")]
        hashes[arm] = [digest(p) for p in files]
        score[arm], notes[arm] = map(lines, files)
    ids = [x["id"] for x in notes[BASE]]
    groups = [x["gold_section_id"].partition(":")[0] for x in notes[BASE]]
    check(len(set(ids)) == 36 and len(groups) == 36, "incomplete archive")
    result = {
        "reader": recorded["reader"],
        "sources": len(set(groups)),
        "id_commitment": sha(ids),
        "archive_commitment": sha(hashes),
        "arms": {},
    }
    for arm, answers in score.items():
        check([x["id"] for x in answers] == ids == [x["id"] for x in notes[arm]], "unpaired archive")
        check(
            all(
                (x["gold"], x["retriever_hit"], y["gold_section_id"])
                == (z["answer"], z["retriever_hit"], z["gold_section_id"])
                for x, y, z in zip(answers, notes[arm], notes[BASE], strict=True)
            ),
            "root or reference drift",
        )
        passed = [x["ok"] for x in answers]
        old = [x["ok"] for x in score[BASE]]
        check(sum(passed) == recorded["results"][arm]["all_correct"], "receipt mismatch")
        diag = Counter()
        for i, (x, y) in enumerate(zip(answers, notes[arm], strict=True)):
            gold = norm(x["gold"])
            hit = gold in norm(y["entry"])
            before = gold in norm(notes[BASE][i]["entry"])
            diag["answer_in_note"] += hit
            diag["hit_and_kept"] += hit and x["retriever_hit"]
            diag["passes_without_string"] += x["ok"] and not hit
            diag["regrade_mismatch"] += dory_match(x["gold"], x["pred"]) != x["ok"]
            diag["pred_at_storage_cap"] += len(x["pred"]) == 100
            diag["strict_normalized_correct"] += gold == norm(x["pred"])
            if old[i] != passed[i]:
                effect = first_effect(before, hit)
                diag[("regression_" if old[i] else "rescue_") + effect] += 1
        result["arms"][arm] = {
            **recorded["results"][arm],
            "diagnostics": dict(diag),
            "vs_frozen": transitions(old, passed, groups),
            "vs_plain": transitions([x["ok"] for x in score[PLAIN]], passed, groups),
        }
    return result


def freegen(root):
    folder = root / "runs/smoldata_freegen_01"
    report = read(folder / "dev_summary.json")
    ids = None
    for arm in ARMS:
        items = lines(folder / f"dev_{arm}.jsonl")
        keys = [r["root_id"] for r in items]
        if ids is None:
            ids = keys
        check(keys == ids and len(set(ids)) == 24, "freegen grid mismatch")
        check(
            sum(x["correct"] for x in items) == report[arm]["correct"]
            and sum(x["out_tokens"] for x in items) == report[arm]["total_out_tokens"],
            "episode mismatch",
        )
    fields = ("n", "correct", "tool_failure", "invalid_output", "truncation", "mean_out_tokens", "wall_s")
    return {"ids_commitment": sha(ids), "arms": {a: {k: report[a][k] for k in fields} for a in ARMS}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(
        a.out,
        {
            "original": archived(a.root),
            "changed_reader_replay": completed_replay(a.root),
            "free_generation": freegen(a.root),
        },
    )


if __name__ == "__main__":
    main()
