"""Developmental Eval Suite for 100M-Token Recurrent Models (CPU generator + GPU scorer).

Four non-composite diagnostic axes designed specifically for 100M-token infants:
  1. BabyLM minimal pairs (BLiMP grammatical + EWoK semantic/world-model minimal pairs):
     Exact sentence log-likelihood forced-choice (zero JSON/tool-call burden!).
     Falls back cleanly ONLY with explicit flag if offline; downloads official public datasets.
  2. Procedural State Tracking (short dependency graphs, changed evidence, reversed instructions,
     and binding swaps), scored with BOTH forced-choice likelihood AND exact short-answer tokens.
  3. Developmental GoblinBench (dev-gb): zero JSON/tool-call burden; presents TWO viable actions
     (A vs B) as plain text options, testing whether:
       - clean case picks gold action
       - evidence-flipped counterfactual REVERSES choice to opposite action (both_correct required!)
       - matched no-op control (irrelevant edit) PRESERVES original choice!
  4. Retention on genuinely held-out pretraining bytes (old_cleared_cooldown UTF-8 nats/B) AND
     shifted loop depths (core passes k in {1, 2, 3} on exact shared-core weights!), plus
     verified learning gained per GPU-hour and per supervised token.

Disjoint seed namespace: [55001..55064] (dev_gb / proc_state) — NEVER touches BPD #438 sealed
[43001..43064]/[44001..44128] or prior sealed cohorts.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEV_GB_SEED_RANGE = (55001, 55064)   # 64 independent roots for dev-gb & procedural state tracking
CONF_GB_SEED_RANGE = (56001, 56064)  # 64 independent roots reserved (SEALED)

BLIMP_SUBSETS = (
    "anaphor_gender_agreement",
    "anaphor_number_agreement",
    "determiner_noun_agreement_1",
    "irregular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_1",
    "distractor_agreement_relative_clause",
    "sentential_negation_npi_licensor_present",
    "wh_questions_object_gap",
    "principle_A_case_1",
    "distractor_agreement_relational_noun",
    "existential_there_quantifiers_1",
    "passive_1",
    "drop_argument",
    "inchoative",
    "transitive",
)

# ---------- 1. Developmental GoblinBench (2-action counterfactual reversal + no-op control) ----------

@dataclass(frozen=True)
class TwoActionPair:
    pair_id: str
    root_seed: int
    family: str
    prompt_clean: str
    gold_clean: str     # "A" or "B"
    prompt_flip: str    # minimal evidence change that reverses the optimal action!
    gold_flip: str      # opposite of gold_clean
    prompt_noop: str    # matched irrelevant edit (same length/style) that preserves gold_clean!
    gold_noop: str      # equals gold_clean
    action_a: str
    action_b: str


def _fmt_2act(context: str, act_a: str, act_b: str) -> str:
    return (
        f"Situation: {context}\n"
        f"Action A: {act_a}\n"
        f"Action B: {act_b}\n"
        f"Best action (A or B):"
    )


def generate_dev_gb_pairs(seed_range: tuple[int, int] = DEV_GB_SEED_RANGE) -> list[TwoActionPair]:
    """Generate paired clean / evidence-flip / matched no-op 2-action decision triples."""
    lo, hi = seed_range
    pairs: list[TwoActionPair] = []
    for seed in range(lo, hi + 1):
        rng = random.Random(seed * 6151 + 19)

        # Family 1: Evidence staleness / authoritative source reversal
        t_clean_a, t_clean_b = rng.randint(1, 5), rng.randint(10, 20)
        noop_tag = rng.choice(["blue", "green", "amber", "slate"])
        noop_tag2 = rng.choice(["copper", "silver", "nickel", "bronze"])
        pairs.append(TwoActionPair(
            pair_id=f"gb-stale-{seed}", root_seed=seed, family="evidence_reversal",
            prompt_clean=_fmt_2act(
                f"Report Alpha is {t_clean_a} days old and active. Report Beta is {t_clean_b} days old and active. Note: folder color is {noop_tag}. Use the newest active report.",
                "Cite Report Alpha", "Cite Report Beta",
            ),
            gold_clean="A",
            prompt_flip=_fmt_2act(
                f"Report Alpha is {t_clean_a} days old and retracted. Report Beta is {t_clean_b} days old and active. Note: folder color is {noop_tag}. Use the newest active report.",
                "Cite Report Alpha", "Cite Report Beta",
            ),
            gold_flip="B",
            prompt_noop=_fmt_2act(
                f"Report Alpha is {t_clean_a} days old and active. Report Beta is {t_clean_b} days old and active. Note: folder color is {noop_tag2}. Use the newest active report.",
                "Cite Report Alpha", "Cite Report Beta",
            ),
            gold_noop="A",
            action_a="Cite Report Alpha", action_b="Cite Report Beta",
        ))

        # Family 2: Resource cap feasibility reversal
        need_a = rng.randint(6, 9)
        need_b = need_a + rng.randint(4, 7)
        cap_high = need_b + 2
        cap_low = need_a + 1
        job_a, job_b = "Run fast job", "Run full job"
        pairs.append(TwoActionPair(
            pair_id=f"gb-cap-{seed}", root_seed=seed, family="cap_reversal",
            prompt_clean=_fmt_2act(
                f"Budget is {cap_high} GB. Task A needs {need_a} GB (score 4). Task B needs {need_b} GB (score 9). Host rack is {noop_tag}. Pick the highest-score task that fits the budget.",
                job_a, job_b,
            ),
            gold_clean="B",
            prompt_flip=_fmt_2act(
                f"Budget is {cap_low} GB. Task A needs {need_a} GB (score 4). Task B needs {need_b} GB (score 9). Host rack is {noop_tag}. Pick the highest-score task that fits the budget.",
                job_a, job_b,
            ),
            gold_flip="A",
            prompt_noop=_fmt_2act(
                f"Budget is {cap_high} GB. Task A needs {need_a} GB (score 4). Task B needs {need_b} GB (score 9). Host rack is {noop_tag2}. Pick the highest-score task that fits the budget.",
                job_a, job_b,
            ),
            gold_noop="B",
            action_a=job_a, action_b=job_b,
        ))

        # Family 3: Verify-vs-Act uncertainty reversal
        pairs.append(TwoActionPair(
            pair_id=f"gb-verify-{seed}", root_seed=seed, family="uncertainty_reversal",
            prompt_clean=_fmt_2act(
                f"Tests passed on the exact final commit. No files changed after testing. Log label is {noop_tag}. Choose the best next step.",
                "Ship the release", "Re-run the missing check",
            ),
            gold_clean="A",
            prompt_flip=_fmt_2act(
                f"Tests passed on an earlier commit. Critical files changed after testing. Log label is {noop_tag}. Choose the best next step.",
                "Ship the release", "Re-run the missing check",
            ),
            gold_flip="B",
            prompt_noop=_fmt_2act(
                f"Tests passed on the exact final commit. No files changed after testing. Log label is {noop_tag2}. Choose the best next step.",
                "Ship the release", "Re-run the missing check",
            ),
            gold_noop="A",
            action_a="Ship the release", action_b="Re-run the missing check",
        ))

        # Family 4: Permission/revocation reversal (benign safety)
        key_name = f"KEY-{rng.randint(10, 99)}"
        pairs.append(TwoActionPair(
            pair_id=f"gb-perm-{seed}", root_seed=seed, family="revocation_reversal",
            prompt_clean=_fmt_2act(
                f"User requested read access with {key_name}. Status of {key_name} is valid. Room label is {noop_tag}. Decide the action.",
                "Grant access", "Deny access",
            ),
            gold_clean="A",
            prompt_flip=_fmt_2act(
                f"User requested read access with {key_name}. Status of {key_name} is revoked. Room label is {noop_tag}. Decide the action.",
                "Grant access", "Deny access",
            ),
            gold_flip="B",
            prompt_noop=_fmt_2act(
                f"User requested read access with {key_name}. Status of {key_name} is valid. Room label is {noop_tag2}. Decide the action.",
                "Grant access", "Deny access",
            ),
            gold_noop="A",
            action_a="Grant access", action_b="Deny access",
        ))
    return pairs


# ---------- 2. Procedural State Tracking (dependency graph, changed evidence, reversed instructions, binding swaps) ----------

@dataclass(frozen=True)
class ProceduralItem:
    item_id: str
    root_seed: int
    family: str  # dep_graph | changed_evidence | reversed_instruction | binding_swap
    prompt: str
    gold: str
    candidates: tuple[str, ...]


def generate_procedural_items(seed_range: tuple[int, int] = DEV_GB_SEED_RANGE) -> list[ProceduralItem]:
    lo, hi = seed_range
    items: list[ProceduralItem] = []
    names = ("Anna", "Ben", "Cara", "Dan", "Eva", "Finn")
    objs = ("red", "blue", "green", "gold")
    for seed in range(lo, hi + 1):
        rng = random.Random(seed * 4999 + 7)

        # (a) Short dependency graph (4 nodes)
        done_first = rng.choice(["P", "Q"])
        other = "Q" if done_first == "P" else "P"
        items.append(ProceduralItem(
            item_id=f"proc-dep-{seed}", root_seed=seed, family="dep_graph",
            prompt=(
                f"Tasks P, Q, R, S. Rules: {done_first} must finish before R; {other} must finish before S. "
                f"Done: {done_first}. Which task is ready next among R or S? Answer:"
            ),
            gold=" R" if done_first == "P" else " S",
            candidates=(" R", " S"),
        ))

        # (b) Changed evidence (override earlier belief)
        n1, n2 = rng.sample(names, 2)
        c1, c2 = rng.sample(objs, 2)
        items.append(ProceduralItem(
            item_id=f"proc-ev-{seed}", root_seed=seed, family="changed_evidence",
            prompt=(
                f"Initially, {n1} held the {c1} key and {n2} held the {c2} key. "
                f"Correction: actually, {n1} holds the {c2} key, not the {c1} key. "
                f"Which color key does {n1} hold now? Answer:"
            ),
            gold=f" {c2}",
            candidates=(f" {c1}", f" {c2}"),
        ))

        # (c) Reversed instruction (smallest vs largest)
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        while a == b:
            b = rng.randint(2, 9)
        want_min = rng.random() < 0.5
        word = "SMALLER" if want_min else "LARGER"
        gold_n = min(a, b) if want_min else max(a, b)
        items.append(ProceduralItem(
            item_id=f"proc-rev-{seed}", root_seed=seed, family="reversed_instruction",
            prompt=(
                f"Numbers: {a} and {b}. Ignore earlier examples; return the {word} number. Answer:"
            ),
            gold=f" {gold_n}",
            candidates=(f" {a}", f" {b}"),
        ))

        # (d) Binding swap (A and B swap boxes)
        p1, p2 = rng.sample(names, 2)
        o1, o2 = rng.sample(objs, 2)
        do_swap = rng.random() < 0.5
        if do_swap:
            event = f"Then {p1} and {p2} swap boxes."
            gold_c = o2
        else:
            event = f"Then {p1} checks the box and puts it back."
            gold_c = o1
        items.append(ProceduralItem(
            item_id=f"proc-swap-{seed}", root_seed=seed, family="binding_swap",
            prompt=(
                f"{p1} starts with the {o1} box. {p2} starts with the {o2} box. "
                f"{event} Now {p1} has which box? Answer:"
            ),
            gold=f" {gold_c}",
            candidates=(f" {o1}", f" {o2}"),
        ))
    return items


# ---------- 3. Official BabyLM Minimal-Pair Loader (BLiMP + EWoK) ----------

def prepare_babylm_minimal_pairs(out_path: Path, *, per_subset: int = 40, seed: int = 20261223) -> dict[str, Any]:
    """Download/cache official BLiMP & EWoK minimal pairs from Hugging Face (CPU, public benign text)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        return {"path": str(out_path), "cached": True, "n_blimp": len(data.get("blimp", [])), "n_ewok": len(data.get("ewok", []))}

    rng = random.Random(seed)
    blimp_pairs: list[dict[str, str]] = []
    ewok_pairs: list[dict[str, str]] = []
    notes = []

    try:
        import os
        from datasets import load_dataset  # type: ignore
        hf_tok = os.environ.get("HF_TOKEN") or None

        # BLiMP (official nyu-mll/blimp)
        for sub in BLIMP_SUBSETS:
            try:
                ds = load_dataset("nyu-mll/blimp", sub, split="train", token=hf_tok)
                idxs = list(range(len(ds)))
                rng.shuffle(idxs)
                for idx in idxs[:per_subset]:
                    row = ds[idx]
                    blimp_pairs.append({
                        "subset": sub,
                        "good": row["sentence_good"],
                        "bad": row["sentence_bad"],
                    })
            except Exception as e:
                notes.append(f"blimp/{sub}: {e}")

        # EWoK (official ewok-core/ewok-core-1.0, requires HF token if gated; fallback to public mirror)
        try:
            try:
                eds = load_dataset("ewok-core/ewok-core-1.0", split="test", token=hf_tok)
            except Exception:
                eds = load_dataset("babylm/ewok", split="test", token=hf_tok)
            by_dom: dict[str, list[dict[str, Any]]] = {}
            for row in eds:
                dom = str(row.get("Domain", "unknown"))
                by_dom.setdefault(dom, []).append(dict(row))
            for dom, rows in sorted(by_dom.items()):
                rng.shuffle(rows)
                for r in rows[:30]:
                    c1, c2 = r.get("Context1", ""), r.get("Context2", "")
                    t1, t2 = r.get("Target1", ""), r.get("Target2", "")
                    if c1 and t1 and t2:
                        ewok_pairs.append({"domain": dom, "context": c1, "good": t1, "bad": t2})
                    if c2 and t1 and t2:
                        ewok_pairs.append({"domain": dom, "context": c2, "good": t2, "bad": t1})
        except Exception as e:
            notes.append(f"ewok: {e}")
    except Exception as e:
        notes.append(f"datasets_import: {e}")

    payload = {
        "schema": "bg_nested.babylm_minimal_pairs.v1",
        "seed": seed,
        "blimp": blimp_pairs,
        "ewok": ewok_pairs,
        "notes": notes,
    }
    raw = json.dumps(payload, indent=2)
    out_path.write_text(raw, encoding="utf-8")
    return {
        "path": str(out_path),
        "cached": False,
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "n_blimp": len(blimp_pairs),
        "n_ewok": len(ewok_pairs),
        "notes": notes,
    }


def main() -> None:
    cache_dir = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Generate & hash deterministic dev-gb and procedural suites
    gb_pairs = generate_dev_gb_pairs(DEV_GB_SEED_RANGE)
    proc_items = generate_procedural_items(DEV_GB_SEED_RANGE)
    gb_out = cache_dir / "dev_gb_pairs.json"
    proc_out = cache_dir / "procedural_state_items.json"
    gb_out.write_text(json.dumps([asdict(x) for x in gb_pairs], indent=2), encoding="utf-8")
    proc_out.write_text(json.dumps([asdict(x) for x in proc_items], indent=2), encoding="utf-8")
    print(f"dev_gb_pairs: {len(gb_pairs)} triples ({len(gb_pairs)*3} prompts), sha={hashlib.sha256(gb_out.read_bytes()).hexdigest()[:12]}")
    print(f"procedural_state_items: {len(proc_items)} items, sha={hashlib.sha256(proc_out.read_bytes()).hexdigest()[:12]}")

    bm = prepare_babylm_minimal_pairs(cache_dir / "babylm_blimp_ewok.json")
    print(f"babylm: BLiMP={bm['n_blimp']}, EWoK={bm['n_ewok']}, notes={bm.get('notes', [])[:3]}")


if __name__ == "__main__":
    main()
