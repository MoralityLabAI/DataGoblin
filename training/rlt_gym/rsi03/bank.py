"""Lineage-separated RLT task bank and request-bank builder for DG-RSI-03."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from config import HELD_OUT_FAMILIES, ProtocolConfig
from prepare_requests import select_requests

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json, dump_structured
from datagoblin.training_gym.rlt_gym.corpus import build as build_corpus
from datagoblin.training_gym.rlt_gym.runner import replay_run, run_suite
from datagoblin.training_gym.rlt_gym.tasks import (
    FAMILIES,
    generate_tasks,
    public_task,
    reference_answer,
    verify,
    write_suite,
)

LABELS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class MenuItem:
    root: str
    family: str
    split: str
    prompt: str
    choices: tuple[dict, ...]
    gold_index: int
    raw_task: dict
    fixed_reference_index: int | None = None
    prior_failed_index: int | None = None

    def verify_choice(self, idx: int) -> bool:
        return bool(verify(self.raw_task, self.choices[idx])["passed"])


def _make_item(task: dict, seed: int, fixed_ref: dict | None = None,
               prior_fail: dict | None = None) -> MenuItem:
    rng = random.Random(int(sha256_json(["menu", seed, task["task_id"]]), 16))
    gold = reference_answer(task)
    distractors = [c for c in task["candidates"] if not verify(task, c)["passed"]]
    # Ensure 3 distinct non-passing distractors
    uniq = []
    seen = {canonical_json(gold)}
    for c in distractors:
        s = canonical_json(c)
        if s not in seen:
            seen.add(s)
            uniq.append(c)
        if len(uniq) == 3:
            break
    while len(uniq) < 3:
        uniq.append({"invalid_option": len(uniq) + 1})
    pool = [gold, *uniq[:3]]
    order = list(range(4))
    rng.shuffle(order)
    choices = tuple(pool[i] for i in order)
    gold_index = order.index(0)

    pub = public_task(task)
    lines = [f"{LABELS[i]}: {canonical_json(c)}" for i, c in enumerate(choices)]
    prompt = f"Task ({task['family']}): {pub['prompt']}\nOptions:\n" + "\n".join(lines) + "\nAnswer:"

    fixed_idx = None
    if fixed_ref is not None:
        ref_s = canonical_json(fixed_ref)
        for i, c in enumerate(choices):
            if canonical_json(c) == ref_s:
                fixed_idx = i
                break
    fail_idx = None
    if prior_fail is not None:
        fail_s = canonical_json(prior_fail)
        for i, c in enumerate(choices):
            if canonical_json(c) == fail_s:
                fail_idx = i
                break
    return MenuItem(
        root=task["lineage_id"],
        family=task["family"],
        split=task["split"],
        prompt=prompt,
        choices=choices,
        gold_index=gold_index,
        raw_task=task,
        fixed_reference_index=fixed_idx if fixed_idx is not None else gold_index,
        prior_failed_index=fail_idx if fail_idx is not None else (gold_index + 1) % 4,
    )


def build_banks(cfg: ProtocolConfig, work_dir: Path) -> dict:
    """Build RLT suite, checked repair corpus via prepare_requests, and disjoint splits."""
    work_dir.mkdir(parents=True, exist_ok=True)
    suite_dir = work_dir / "suite"
    per_family = max(4, (max(cfg.train_roots, cfg.cal_roots, cfg.eval_roots) + len(FAMILIES) - 1) // len(FAMILIES) + 4)
    if not (suite_dir / "manifest.json").exists():
        write_suite(suite_dir, seed=cfg.seed, per_family=per_family)

    run_dir = work_dir / "rlt_run"
    replay_path = work_dir / "replay.json"
    corpus_dir = work_dir / "checked_corpus"
    if not (corpus_dir / "manifest.json").exists():
        run_suite(suite_dir, run_dir, seeds=(11,), modes=("direct",), depths=(2,), splits=("train",))
        dump_structured(replay_path, replay_run(suite_dir, run_dir))
        spec = {
            "suites": [str(suite_dir)],
            "sources": [{"suite": str(suite_dir), "rollouts": str(run_dir / "rollouts.jsonl"),
                         "receipt": str(replay_path)}],
        }
        build_corpus(spec, corpus_dir)

    repairs_path = corpus_dir / "repairs.jsonl"
    repair_rows = [json.loads(ln) for ln in repairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    requests = select_requests(repair_rows) if repair_rows else []
    req_by_root = {r["root"]: r for r in requests}

    all_tasks = generate_tasks(seed=cfg.seed, per_family=per_family)
    in_fam = [f for f in FAMILIES if f not in HELD_OUT_FAMILIES]

    train_pool = [t for t in all_tasks if t["split"] == "train" and t["family"] in in_fam]
    cal_pool = [t for t in all_tasks if t["split"] == "calibration" and t["family"] in in_fam]
    ord_pool = [t for t in all_tasks if t["split"] == "ordinary_test" and t["family"] in in_fam]
    fam_pool = [t for t in all_tasks if t["split"] == "ood_test" and t["family"] in HELD_OUT_FAMILIES]

    def take_balanced(pool: list[dict], n: int) -> list[dict]:
        by_f = {f: [t for t in pool if t["family"] == f] for f in sorted({t["family"] for t in pool})}
        out, idx = [], 0
        fams = sorted(by_f)
        while len(out) < n and any(idx < len(by_f[f]) for f in fams):
            for f in fams:
                if idx < len(by_f[f]) and len(out) < n:
                    out.append(by_f[f][idx])
            idx += 1
        return out

    train_tasks = take_balanced(train_pool, cfg.train_roots)
    cal_tasks = take_balanced(cal_pool, cfg.cal_roots)
    ord_tasks = take_balanced(ord_pool, cfg.eval_roots)
    fam_tasks = take_balanced(fam_pool, cfg.eval_roots)

    # Verify strict lineage separation
    sets = [{t["lineage_id"] for t in s} for s in (train_tasks, cal_tasks, ord_tasks, fam_tasks)]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i] & sets[j]:
                raise ValueError("Lineage overlap detected across splits")

    def to_items(ts: list[dict]) -> list[MenuItem]:
        items = []
        for t in ts:
            req = req_by_root.get(t["lineage_id"])
            fixed_ref = req["fixed_reference"] if req else None
            prior_fail = None
            if req and req["prior_failed_history"]:
                prior_fail = req["prior_failed_history"][-1].get("candidate")
            items.append(_make_item(t, cfg.seed, fixed_ref=fixed_ref, prior_fail=prior_fail))
        return items

    return {
        "train": to_items(train_tasks),
        "calibration": to_items(cal_tasks),
        "ordinary_test": to_items(ord_tasks),
        "family_heldout": to_items(fam_tasks),
        "request_bank_size": len(requests),
        "suite_manifest_sha256": sha256_file(suite_dir / "manifest.json"),
        "corpus_manifest_sha256": sha256_file(corpus_dir / "manifest.json"),
        "repairs_sha256": sha256_file(repairs_path),
    }
