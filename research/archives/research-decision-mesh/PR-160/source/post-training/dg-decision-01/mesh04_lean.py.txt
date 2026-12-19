"""Native Lean proof-repair menus over the pinned MathCan rank-box module.

The exact candidate proof is checked in its own file by Lean. Only closed,
hardcoded proof templates are admitted; no generated tactic or model output
is executed. Root units are theorem schemas, not cosmetic menu permutations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path

MATHCAN_SHA = "8892c0a190e446638fa87f0a913a3557b1de2b85"
MODULE = "MathCan.RankBoxCertificate"
SPLITS = {
    "repair_bound": "train",
    "replication_bound": "train",
    "lower_rank_gap": "train",
    "bounded_rank_gap": "dev",
    "transport_optimum": "confirm",
    "residual_challenger": "confirm",
    "cheapest_challenger": "confirm",
}

# Each family has a typed local context, goal, and four distinct candidate terms.
# No predicted label is used in the scoring path.
MENUS = {
    "repair_bound": (
        "(a b c la ub uc : Int) (ha : la ≤ a) (hb : b ≤ ub) (hc : c ≤ uc)",
        "2 * la - ub - uc ≤ 2 * a - b - c",
        (
            "repair_lower_bound a b c la ub uc ha hb hc",
            "repair_lower_bound a c b la ub uc ha hb hc",
            "replication_lower_bound a b c la ub uc ha hb hc",
            "repair_lower_bound a b c la ub uc ha hc hb",
        ),
    ),
    "replication_bound": (
        "(a b c la ub lc : Int) (ha : la ≤ a) (hb : b ≤ ub) (hc : lc ≤ c)",
        "la - 2 * ub + lc ≤ a - 2 * b + c",
        (
            "replication_lower_bound a b c la ub lc ha hb hc",
            "replication_lower_bound c b a la ub lc ha hb hc",
            "repair_lower_bound a b c la ub lc ha hb hc",
            "replication_lower_bound a b c la ub lc hc hb ha",
        ),
    ),
    "lower_rank_gap": (
        "(x : Nat → Int) (m i j : Nat) "
        "(strict : ∀ a b, a < b → b < m → x a < x b) (hij : i ≤ j) (hj : j < m)",
        "(j : Int) - (i : Int) ≤ x j - x i",
        (
            "lower_rank_gap x m strict i j hij hj",
            "lower_rank_gap x m strict j i hij hj",
            "lower_rank_gap x m strict i j hj hij",
            "lower_rank_gap x j strict i m hij hj",
        ),
    ),
    "bounded_rank_gap": (
        "(x : Nat → Int) (m i j : Nat) (D : Int) "
        "(strict : ∀ a b, a < b → b < m → x a < x b) "
        "(bounds : ∀ r, r < m → 1 ≤ x r ∧ x r ≤ D) (hij : i ≤ j) (hj : j < m)",
        "(j : Int) - (i : Int) ≤ x j - x i ∧ "
        "x j - x i ≤ (j : Int) - (i : Int) + (D - (m : Int))",
        (
            "bounded_rank_gap x m D strict bounds i j hij hj",
            "lower_rank_gap x m strict i j hij hj",
            "bounded_rank_gap x m D strict bounds j i hij hj",
            "bounded_rank_gap x m D bounds strict i j hij hj",
        ),
    ),
    "transport_optimum": (
        "(Action : Type) (u v : Action → Int) (F G : Action → Prop) (p : Action) "
        "(feas : ∀ a, F a ↔ G a) (ord : ∀ a b, u a ≤ u b → v a ≤ v b) "
        "(hp : F p) (opt : ∀ a, F a → u a ≤ u p)",
        "G p ∧ ∀ a, G a → v a ≤ v p",
        (
            "transport_optimum u v F G p feas ord hp opt",
            "transport_optimum v u F G p feas ord hp opt",
            "transport_optimum u v G F p feas ord hp opt",
            "transport_optimum u v F G p feas ord opt hp",
        ),
    ),
    "residual_challenger": (
        "(Action : Type) (score lower : Action → Int) (p : Action) "
        "(sound : ∀ a, lower a ≤ score p - score a) "
        "(checked : ∀ a, lower a < 0 → score a ≤ score p)",
        "∀ a, score a ≤ score p",
        (
            "residual_challenger_sound score lower p sound checked",
            "residual_challenger_sound lower score p sound checked",
            "residual_challenger_sound score lower p checked sound",
            "fun a => checked a",
        ),
    ),
    "cheapest_challenger": (
        "(Action : Type) (benefit cost : Action → Int) (compliant : Action → Prop) "
        "(threshold : Int) (p q : Action) (hp : compliant p ∧ cost p ≤ threshold) "
        "(qmin : ∀ a, compliant a → benefit p < benefit a → cost q ≤ cost a) "
        "(hq : threshold < cost q)",
        "compliant p ∧ cost p ≤ threshold ∧ "
        "∀ a, compliant a → cost a ≤ threshold → benefit a ≤ benefit p",
        (
            "cheapest_challenger_sound benefit cost compliant threshold p q hp qmin hq",
            "cheapest_challenger_sound cost benefit compliant threshold p q hp qmin hq",
            "cheapest_challenger_sound benefit cost compliant threshold q p hp qmin hq",
            "cheapest_challenger_sound benefit cost compliant threshold p q hp hq qmin",
        ),
    ),
}


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def command(args, cwd, timeout=120):
    return subprocess.run(args, cwd=cwd, text=True, encoding="utf-8", errors="replace",
                          capture_output=True, timeout=timeout, check=False)


def verify_checkout(root):
    p = command(["git", "rev-parse", "HEAD"], root)
    if p.returncode or p.stdout.strip() != MATHCAN_SHA:
        raise ValueError("MathCan checkout does not match the registered commit")
    dirty = command(["git", "diff", "--quiet", "HEAD", "--", "MathCan", "lean-toolchain"], root)
    if dirty.returncode:
        raise ValueError("MathCan tracked proof sources have local changes")
    module = root / "MathCan" / "RankBoxCertificate.lean"
    return digest(module.read_text(encoding="utf-8"))


def proof_source(context, goal, candidate):
    return (
        f"import {MODULE}\n"
        "open MathCan.RankBoxCertificate\n"
        f"theorem mesh04_candidate {context} : {goal} := by\n"
        f"  exact ({candidate})\n"
        "#print axioms mesh04_candidate\n"
    )


def check_candidate(root, work, context, goal, candidate):
    src = proof_source(context, goal, candidate)
    file = work / "Candidate.lean"
    file.write_text(src, encoding="utf-8")
    start = time.monotonic()
    p = command(["lake", "env", "lean", str(file)], root, timeout=60)
    log = p.stdout + p.stderr
    accepted = p.returncode == 0
    if accepted and ("sorryAx" in log or "ofReduceBool" in log or "mesh04_candidate" not in log):
        raise RuntimeError("inadmissible or missing kernel axiom receipt")
    if not accepted:
        # Environment, elaborator crashes, missing modules, timeout, and unknown
        # tactics are blockers rather than negative examples.
        if "error:" not in log or not any(x in log.lower() for x in (
            "application type mismatch", "type mismatch", "has type", "unsolved goals",
        )):
            raise RuntimeError("unclassified Lean failure: " + log[-1500:])
        if any(x in log.lower() for x in ("unknown module", "object file", "unknown identifier", "unknown tactic")):
            raise RuntimeError("Lean dependency failure: " + log[-1500:])
    # The exact source and digest are reproducible. Keep logs locally.
    log = log.replace(str(file), "Candidate.lean").replace(str(root), "<MATHCAN>")
    return {"accepted": accepted, "returncode": p.returncode, "source_sha256": digest(src),
            "log_sha256": digest(log), "log": log, "wall_seconds": time.monotonic() - start}


def campaign(mathcan, out):
    mathcan = mathcan.resolve(strict=True)
    module_digest = verify_checkout(mathcan)
    out.mkdir(parents=True, exist_ok=False)
    p = command(["lake", "build", MODULE], mathcan, timeout=180)
    if p.returncode:
        raise RuntimeError("MathCan build failed: " + (p.stdout + p.stderr)[-2000:])
    version = command(["lake", "env", "lean", "--version"], mathcan)
    if version.returncode:
        raise RuntimeError("Lean version probe failed")
    results = []
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        for family, (context, goal, terms) in MENUS.items():
            options = list(terms)
            random.Random("mesh04:" + family).shuffle(options)
            checks = [check_candidate(mathcan, work, context, goal, x) for x in options]
            good = [i for i, row in enumerate(checks) if row["accepted"]]
            if not good:
                raise RuntimeError(f"no verified candidate in {family}")
            results.append({
                "schema": "dg-mesh04.lean.menu.v1", "family": family, "split": SPLITS[family],
                "context": context, "goal": goal, "candidates": options, "checks": checks,
                "valid_indices": good, "unique": len(good) == 1, "training_ready": False,
            })
    with (out / "menus.jsonl").open("x", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {"schema": "dg-mesh04.lean.receipt.v1", "evidence": "native Lean kernel, finite authored proof menus",
               "mathcan_commit": MATHCAN_SHA, "module_text_sha256": module_digest,
               "lean_version": version.stdout.strip(), "independent_units": len(results),
               "candidate_checks": sum(len(x["checks"]) for x in results),
               "accepted_candidates": sum(len(x["valid_indices"]) for x in results),
               "unique_menus": sum(x["unique"] for x in results),
               "splits": {k: sum(x["split"] == k for x in results) for k in ("train", "dev", "confirm")},
               "promotion_authorized": False}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mathcan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(campaign(a.mathcan, a.out), indent=2))


if __name__ == "__main__":
    main()
