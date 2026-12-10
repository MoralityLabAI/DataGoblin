"""Split-safe GoblinBench v3 corpus generation, dual-order prompts, and exact grading."""

from __future__ import annotations

import hashlib
import json
import random
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import DEFAULT_SEED, FAMILIES, SCHEMA, SPLITS
from .bf02_bridge import LETTERS, bf02_legacy_panel, bf02_menu_prompt, bf02_permutation, create_bf02_task
from .codec import canon, digest
from .families import V3_RULES, create_formal_series_task, create_v3_task

ANSWER_LETTER_RE = re.compile(r"ANSWER:\s*([A-Z])\s*$")
ANSWER_INT_RE = re.compile(r"ANSWER:\s*(-?\d+)\s*$")


def option_permutation(public: dict[str, Any], order: int) -> list[int]:
    """Deterministic option permutation keyed by root ID and order index."""
    if public.get("bf02_family"):
        return bf02_permutation(public, order)
    rng = random.Random(int(digest([public["id"], "v3_option_permutation", order])[:16], 16))
    perm = list(range(len(public["actions"])))
    rng.shuffle(perm)
    return perm


def render_prompt(public: dict[str, Any], order: int = 0) -> tuple[str, list[int]]:
    """Render the self-contained public decision prompt and option permutation."""
    if public["family"] == "formal_series":
        return str(public["prompt"]), []
    perm = option_permutation(public, order)
    if public.get("bf02_family"):
        return bf02_menu_prompt(public, perm), perm
    rule_key = public["rule_key"]
    rule = V3_RULES[rule_key]
    if rule_key == "synergy_mining":
        rule = rule.format(m_minus_1=int(public["input"]["m"]) - 1)
    menu = [f"{LETTERS[i]} = {canon(public['actions'][j])}" for i, j in enumerate(perm)]
    text = (
        rule
        + "\nState:\n"
        + canon(public["input"])
        + "\nOptions:\n"
        + "\n".join(menu)
        + "\nReturn exactly one final line: ANSWER: <option letter>."
    )
    return text, perm


def grade_response(
    public: dict[str, Any],
    gold: dict[str, Any],
    perm: list[int],
    text: str,
    *,
    clean: bool,
) -> dict[str, Any]:
    """Grade one rendered response against the exact rational oracle."""
    stripped = text.strip()
    if public["family"] == "formal_series":
        match = ANSWER_INT_RE.search(stripped)
        parsed = match.group(1) if match else None
        # Require single final line match when clean.
        last_line = stripped.splitlines()[-1].strip() if stripped else ""
        strict_match = ANSWER_INT_RE.fullmatch(last_line)
        valid = bool(clean and strict_match is not None)
        chosen_str = strict_match.group(1) if strict_match else parsed
        correct = bool(valid and chosen_str == str(gold["answer"]))
        return {
            "valid_format": valid,
            "chosen_index": None,
            "chosen_answer": chosen_str,
            "correct": correct,
            "regret": "0" if correct else ("1" if valid else None),
            "wrong_completed": bool(clean and not correct),
            "truncated": not clean,
        }

    last_line = stripped.splitlines()[-1].strip() if stripped else ""
    match = ANSWER_LETTER_RE.fullmatch(last_line)
    pos = (ord(match.group(1)) - ord("A")) if match else None
    valid = bool(clean and pos is not None and 0 <= pos < len(perm))
    chosen = perm[pos] if valid and pos is not None else None
    q_vals = [Fraction(v) for v in gold["q"]]
    best_q = max(q_vals)
    opt_set = set(gold["optimal_indices"])
    correct = bool(valid and chosen in opt_set)
    regret = str(best_q - q_vals[chosen]) if (valid and chosen is not None) else None
    return {
        "valid_format": valid,
        "position": pos,
        "chosen_index": chosen,
        "correct": correct,
        "regret": regret,
        "wrong_completed": bool(clean and not correct),
        "truncated": not clean,
    }


def generate_pack(
    out_dir: Path,
    *,
    train_per_family: int = 24,
    dev_per_family: int = 4,
    ood_per_family: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Generate a frozen, split-disjoint GoblinBench v3 pack plus companion panels.

    Evaluation splits (`ood`, then `dev`) are generated BEFORE `train` so any
    semantic collision is strictly excluded from `train` (priority-first custody).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # First reserve legacy BF-02 dev & ood acquisition roots so v3 voi_acquisition never overlaps them.
    bf02_dev_acq = bf02_legacy_panel("dev", family="acquisition", size=8)
    bf02_ood_acq = bf02_legacy_panel("ood", family="acquisition", size=8)
    bf02_ret_res = bf02_legacy_panel("dev", family="resource", size=4)
    bf02_ret_art = bf02_legacy_panel("dev", family="artifact", size=4)
    bf02_train_acq = bf02_legacy_panel("train", family="acquisition", size=24)

    seen_ids: set[str] = {p["id"] for p, _ in bf02_dev_acq + bf02_ood_acq + bf02_ret_res + bf02_ret_art}

    # Generate retention formal-series eval (8) and disjoint train (16) tasks.
    ret_algebra: list[tuple[dict[str, Any], dict[str, Any]]] = []
    train_algebra: list[tuple[dict[str, Any], dict[str, Any]]] = []
    cursor = 0
    while len(ret_algebra) < 8:
        pub, gld = create_formal_series_task("retention", cursor, seed=seed)
        cursor += 1
        if pub["id"] not in seen_ids:
            seen_ids.add(pub["id"])
            ret_algebra.append((pub, gld))
    cursor = 0
    while len(train_algebra) < 16:
        pub, gld = create_formal_series_task("train_anchor", cursor, seed=seed)
        cursor += 1
        if pub["id"] not in seen_ids:
            seen_ids.add(pub["id"])
            train_algebra.append((pub, gld))

    # Generate v3 splits priority-first: ood -> dev -> train.
    split_counts = {"ood": ood_per_family, "dev": dev_per_family, "train": train_per_family}
    v3_splits: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {s: [] for s in SPLITS}
    for split in ("ood", "dev", "train"):
        target_n = split_counts[split]
        for family in FAMILIES:
            got = 0
            attempt = 0
            while got < target_n:
                pub, gld = create_v3_task(family, split, attempt, seed=seed)
                attempt += 1
                if pub["id"] in seen_ids:
                    continue
                seen_ids.add(pub["id"])
                v3_splits[split].append((pub, gld))
                got += 1

    # Also build disjoint BF-02 train resource/artifact anchors (4 each) for retention replay.
    bf02_train_anchors: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for fam in ("resource", "artifact"):
        got = 0
        idx = 0
        while got < 4:
            pub, gld = create_bf02_task(fam, "train", idx)
            idx += 1
            if pub["id"] not in seen_ids:
                seen_ids.add(pub["id"])
                bf02_train_anchors.append((pub, gld))
                got += 1

    # Filter bf02_train_acq strictly against eval seen_ids.
    eval_ids = {p["id"] for p, _ in bf02_dev_acq + bf02_ood_acq + bf02_ret_res + bf02_ret_art + ret_algebra} | {
        p["id"] for p, _ in v3_splits["dev"] + v3_splits["ood"]
    }
    bf02_train_acq_clean = [(p, g) for p, g in bf02_train_acq if p["id"] not in eval_ids]

    def _write_pair(stem: str, rows: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        pub_path = out_dir / f"{stem}.public.jsonl"
        gld_path = out_dir / f"{stem}.gold.jsonl"
        pub_path.write_text("".join(canon(p) + "\n" for p, _ in rows), encoding="utf-8")
        gld_path.write_text("".join(canon(g) + "\n" for _, g in rows), encoding="utf-8")
        return {
            "roots": len(rows),
            "public_sha256": hashlib.sha256(pub_path.read_bytes()).hexdigest(),
            "gold_sha256": hashlib.sha256(gld_path.read_bytes()).hexdigest(),
        }

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "seed": seed,
        "families": list(FAMILIES),
        "leakage_verified": True,
        "splits": {
            "train": _write_pair("train", v3_splits["train"]),
            "dev": _write_pair("dev", v3_splits["dev"]),
            "ood": _write_pair("ood", v3_splits["ood"]),
            "bf02_dev_acq": _write_pair("bf02_dev_acq", bf02_dev_acq),
            "bf02_ood_acq": _write_pair("bf02_ood_acq", bf02_ood_acq),
            "bf02_train_acq": _write_pair("bf02_train_acq", bf02_train_acq_clean),
            "retention_eval": _write_pair("retention_eval", ret_algebra + bf02_ret_res + bf02_ret_art),
            "retention_train": _write_pair("retention_train", train_algebra + bf02_train_anchors),
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_panel(pack_dir: Path, stem: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Load paired public and gold records from a generated GoblinBench v3 pack."""
    pub_lines = (pack_dir / f"{stem}.public.jsonl").read_text(encoding="utf-8").splitlines()
    gld_lines = (pack_dir / f"{stem}.gold.jsonl").read_text(encoding="utf-8").splitlines()
    if len(pub_lines) != len(gld_lines):
        raise ValueError(f"public/gold row mismatch in {stem}")
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pl, gl in zip(pub_lines, gld_lines, strict=True):
        p = json.loads(pl)
        g = json.loads(gl)
        if p["id"] != g["id"]:
            raise ValueError(f"root id mismatch in {stem}: {p['id']} != {g['id']}")
        rows.append((p, g))
    return rows
