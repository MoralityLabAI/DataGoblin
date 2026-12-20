"""Build private matched inputs and export aggregate-only DG-EVAL-01 diagnostics."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from archive import BASE, FINAL, PLAIN, first_effect, norm, read, write
from audit import tally
from loss import TOKENIZER, group, token_data
from repair import data
from score_dev import SPLITS, verify
from tokenizers import Tokenizer

from datagoblin.hillclimb.paired import check, crossed, evaluate, sha, transitions

ORDER = (BASE, "ckpt_early", "ckpt_mid", FINAL)


def first_change(left, right):
    for i, (x, y) in enumerate(zip(left["tokens"], right["tokens"], strict=False)):
        if x != y:
            return {
                "step": i + 1,
                "old_top_gap": left["top"][i][1],
                "new_top_gap": right["top"][i][1],
                "old_runner_up_is_new": left["top"][i][2] == y,
                "new_runner_up_is_old": right["top"][i][2] == x,
            }
    return None


def materialize(args, tok, archive):
    original = archive["original"]
    wiki, labels, forced = token_data(args.root, args.dev, tok, "wiki")
    support = read(args.blind / "support.json")
    groups = [r["page_id"] for r in wiki]
    n = len(wiki)
    ids = [r["id"] for r in wiki]
    grades = {}
    answers = {}
    notes = {}
    for arm in (*ORDER, PLAIN):
        notes[arm] = (
            [read(args.dev / f"entry-{arm}-{i}.json") for i in range(n)]
            if arm != PLAIN
            else [{"text": r["plain_topk_capped"]} for r in wiki]
        )
        for reader in (BASE, FINAL):
            ans = [read(args.dev / f"read-{arm}-{reader}-{i}.json") for i in range(n)]
            answers[arm, reader] = ans
            grades[arm, reader] = [x["ok"] for x in ans]
            check(
                all((norm(r["answer"]) in norm(x["text"])) == x["ok"] for r, x in zip(wiki, ans, strict=True)),
                "frozen rule changed",
            )
    retention = {a: read(args.dev / f"arc-{a}.json") for a in ORDER}
    sources = original["pins"]
    plan = {
        "version": 1,
        "split": "dev",
        "incumbent": BASE,
        "checkpoints": {a: sources["base_local_bf16" if a == BASE else a] for a in ORDER},
        "dataset": SPLITS["wiki"][0],
        "tokenizer": TOKENIZER,
        "mask": sha([r["loss_mask"] for r in wiki]),
        "retrieval": sha([r["prompt_text"] for r in wiki]),
        "grader": sources["tpu_sft_and_eval.py"],
        "decoding": sha(["cuda-greedy", 1024, 160, 512, 32, [0, 2]]),
        "reader": sources["base_local_bf16"],
        "retention": sha(["arc-40", "0f87ccd8f51196b3c5923b66e270f8550a13adab0a64b4dc5d24b9ffe793e3f8", "choice"]),
        "questions": [dict(id=i, cluster=g) for i, g in zip(ids, groups, strict=True)],
        "controls": [dict(id=f"arc{i}", cluster=f"arc{i}") for i in range(40)],
    }
    review = tally(args.blind, wiki, list(zip(answers[BASE, BASE], answers[FINAL, BASE], strict=True)))
    records = {}
    details = {}
    by_arm = {}
    for arm in ORDER:
        obs = []
        changes = []
        for i, r in enumerate(wiki):
            ent = notes[arm][i]
            ans = answers[arm, BASE][i]
            y = ans["ok"]
            survives = norm(r["answer"]) in norm(ent["text"])
            f = ans["forced"]
            gold = math.exp(-f["nll"][0])
            margin = gold - math.exp(-f["nll"][0] - f["margin"][0])
            conf = mean(step[0] for step in ans["top"])
            gen = len(ent["tokens"]) + len(ans["tokens"])
            obs.append(
                {
                    "id": ids[i],
                    "pass": y,
                    "generated": gen,
                    "cost": gen + ent["prompt_len"] + ans["prompt_len"],
                    "hit": bool(r["retriever_hit"]),
                    "sufficient": survives,
                    "confidence": conf,
                    "margin": margin,
                    "loss": group(labels[i], forced[arm][i]["nll"]),
                }
            )
            old = grades[BASE, BASE][i]
            if y != old:
                before = norm(r["answer"]) in norm(notes[BASE][i]["text"])
                changes.append(
                    {
                        "id": ids[i],
                        "kind": "rescue" if y else "regression",
                        "effect": first_effect(before, survives),
                        "support_before": support.get(f"entry-{BASE}-{i}.json", False),
                        "support_after": support.get(f"entry-{arm}-{i}.json", False),
                        "writer": first_change(notes[BASE][i], ent),
                        "reader": first_change(answers[BASE, BASE][i], ans),
                    }
                )
        details[arm] = changes
        printed = original["dev_results"][arm]["wiki"]
        ans = answers[arm, BASE]
        observed = grades[arm, BASE]
        nll = [v for x in ans for v in x["forced"]["nll"]]
        by_arm[arm] = {
            "prefix_matches": sum(
                x["ok"] == v
                for x, v in zip(
                    read(args.root / "runs/tpu_sft_01/final_handoff_receipt.json")["dev_results"][arm]["wiki"][
                        "samples"
                    ],
                    observed[:4],
                    strict=True,
                )
            ),
            "historical_correct": printed["answer_correct"],
            "correct": sum(observed),
            "reader_gold_nll": sum(nll) / len(nll),
            "reader_gold_tokens": len(nll),
            "entry_length": mean(len(x["tokens"]) for x in notes[arm]),
            "reader_reached_cap": sum(len(x["tokens"]) == 32 and x["tokens"][-1] not in (0, 2) for x in ans),
            "reference_in_note": sum(x["sufficient"] for x in obs),
            "strict_support": sum(support.get(f"entry-{arm}-{j}.json", False) for j in range(n)),
            "source_hit_and_kept": sum(x["sufficient"] and x["hit"] for x in obs),
            "reference_survives_but_failed": sum(x["sufficient"] and not x["pass"] for x in obs),
            "case_counts": dict(Counter(x["kind"] + "_" + x["effect"] for x in changes)),
            "vs_plain": transitions(grades[PLAIN, BASE], observed, groups),
        }
        records[arm] = {
            "plan": sha(plan),
            "checkpoint": plan["checkpoints"][arm],
            "grader": plan["grader"],
            "review": bool(
                review["original_vs_adjudicated"]
                or review["unresolved"]
                or review["order_disagreements"]
                or arm not in (BASE, FINAL)
            ),
            "questions": obs,
            "controls": [{"id": f"arc{i}", "pass": v} for i, v in enumerate(retention[arm])],
        }
    hits = {f"entry-{a}-{i}.json" for a in ORDER for i, r in enumerate(records[a]["questions"]) if r["sufficient"]}
    check(set(support) == hits and all(type(x) is bool for x in support.values()), "incomplete support judgments")
    args.private.mkdir(exist_ok=True, parents=True)
    for name, v in (("plan", plan), ("records", records), ("discordances", details)):
        write(args.private / f"{name}.json", v)
    report = evaluate(plan, records)
    primary = crossed(grades[BASE, BASE], grades[BASE, FINAL], grades[FINAL, BASE], grades[FINAL, FINAL], groups)
    same = crossed(grades[BASE, BASE], grades[FINAL, BASE], grades[BASE, BASE], grades[FINAL, BASE], groups)
    plain = crossed(grades[PLAIN, BASE], grades[PLAIN, FINAL], grades[FINAL, BASE], grades[FINAL, FINAL], groups)
    page_hits = sum("Passage [" + str(r["page_id"]) + ":" in r["prompt_text"] for r in wiki)
    return {
        "audit": review,
        "decision_gaps": {
            a: {
                side: {
                    "n": len(v),
                    "mean_step": mean(x[side]["step"] for x in v),
                    "mean_old_top_gap": mean(x[side]["old_top_gap"] for x in v),
                    "mean_new_top_gap": mean(x[side]["new_top_gap"] for x in v),
                }
                for side in ("writer", "reader")
                if v and all(x[side] for x in v)
            }
            for a, v in details.items()
        },
        "writers": by_arm,
        "plain_correct": sum(grades[PLAIN, BASE]),
        "page_recall_numerator": page_hits,
        "logged_hit_count": sum(bool(r["retriever_hit"]) for r in wiki),
        "note_reader_cross": primary,
        "plain_final_cross": plain,
        "identical_retrieval_cross": same,
        "matched": report,
    }


def assess_suffix(args, study, loss):
    _, fresh = data(args.root)
    groups = [r["page_id"] for r in fresh]
    grades = {}
    matches = {}
    for arm in (*ORDER, PLAIN, "control", "weighted"):

        def combine(key, a=arm):
            return [v for i in range(0, len(fresh), 12) for v in read(args.suffix / f"{key}-{a}-{i}.json")]

        grades[arm] = [norm(x["answer"]) in norm(y["text"]) for x, y in zip(fresh, combine("answers"), strict=True)]
        matches[arm] = [norm(x["answer"]) in norm(y) for x, y in zip(fresh, combine("notes"), strict=True)]
    ret = read(args.suffix / "arc.json")
    out = {
        "n": len(groups),
        "pages": len(set(groups)),
        "training": read(args.suffix / "counts.json"),
        "retention": transitions(read(args.dev / f"arc-{BASE}.json"), ret, list(range(len(ret)))),
        "arc_correct": sum(ret),
        "correct": {k: sum(v) for k, v in grades.items()},
        "note_hits": {k: sum(v) for k, v in matches.items()},
    }
    for subset, values in (("primary", grades), ("secondary", matches)):
        out[subset] = {a: transitions(values[a], values["weighted"], groups) for a in ("control", PLAIN)}
    checkpoints = study["matched"]["checkpoints"]
    predictors = {
        "smoldata_lower": [-loss["smoldata"][a]["loss"]["all"]["nll"] for a in ORDER],
        "wiki_lower": [-loss["wiki"][a]["loss"]["all"]["nll"] for a in ORDER],
        "answer_lower": [-study["writers"][a]["reader_gold_nll"] for a in ORDER],
        "writer_answer_lower": [-checkpoints[a]["loss"]["answer"]["nll"] for a in ORDER],
        "margin": [checkpoints[a]["margin"] for a in ORDER],
        "survival": [checkpoints[a]["sufficient"] for a in ORDER],
        "ece_lower": [-checkpoints[a]["calibration"]["ece10"] for a in ORDER],
    }
    validation = {}
    for i in (2, 3):
        a, b = ORDER[i - 1], ORDER[i]
        t = transitions(grades[a], grades[b], groups)

        def sign(x):
            return int(x > 0) - int(x < 0)

        truth = sign(t["delta"]["estimate"])
        predicted = {name: sign(v[i] - v[i - 1]) for name, v in predictors.items()}
        validation[b] = {
            "vs": a,
            "observed": t,
            "directions": predicted,
            "hits": [k for k, v in predicted.items() if v == truth and truth != 0],
            "misses": [k for k, v in predicted.items() if v and truth and v != truth],
        }
    out["prospective"] = validation
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "tokenizer", "dev", "blind", "private", "archive", "loss", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--suffix", type=Path)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(verify(a.tokenizer, TOKENIZER)))
    result = materialize(a, tok, read(a.archive))
    if a.suffix:
        result["intervention"] = assess_suffix(a, result, read(a.loss))
    write(a.output, result)


if __name__ == "__main__":
    main()
