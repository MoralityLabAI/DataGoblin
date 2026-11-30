"""DG-TASTE-02: harder public decision worlds and checked research receipts."""
from __future__ import annotations

import hashlib
import itertools as it
import json
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .taste_gym import SPLITS, TASKS

VERSION = "dg-taste-02-v1"
WORK = (
    "Return a JSON object: action and alternative (distinct feasible integer arrays); selected_evidence and "
    "alternative_evidence (listed evidence_fields plus integer score); delta=selected score minus alternative score; "
    "stress={selected,alternative,best_action,best_evidence} after the specified intervention. "
    "Use null evidence if an original action becomes infeasible. Reoptimize stress best_action. "
    "note={assumption,limitation,next_test}, each a short research-facing statement."
)
STRESS = {
    1: "Reduce budget by one", 2: "Reduce budget by one", 3: "Remove first observation",
    4: "Flip first signal", 5: "Increase adjustment cost of node 0 by one", 6: "Reduce budget by one",
    7: "Reduce budget by one", 8: "Flip first signal", 9: "Remove lexicographically first target edge",
    10: "Reduce memory budget by one", 11: "Flip first comparison sign (zero becomes +1)",
    12: "Flip first signal",
}
EVIDENCE = {
    1: "cost, terms, dependencies", 2: "cost, lab_counts, conflicting_pairs", 3: "truth_mask, mismatched_rows",
    4: "posterior_mass, normalizer", 5: "cost, reachable_after_moralization", 6: "cost, scenario_totals, worst",
    7: "cost, fixed, regressions, dependencies",
    8: "posterior_mass, normalizer, probability_ratio, squared_error_numerator",
    9: "matched, extra", 10: "time, memory, edge_costs", 11: "posterior_utility_numerators, normalizer",
    12: "posterior_mass, normalizer, negative_branch, positive_branch, cost_numerator",
}


def subsets(n):
    return it.chain.from_iterable(it.combinations(range(n), k) for k in range(n + 1))


def draw(r, n, lo=1, hi=9):
    return [r.randint(lo, hi) for _ in range(n)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def deps(r, n):
    return [sorted(r.sample(range(i), min(i, r.randrange(3)))) for i in range(n)]


def mask(op, x, y):
    return (x & y, x | y, x ^ y)[op]


def circuits(n):
    for i, j, k, l_ in it.permutations(range(n), 4):
        for x, y, z in it.product(range(3), repeat=3):
            yield (x, i, j, y, k, z, l_)


@lru_cache(maxsize=8)
def input_masks(n):
    return tuple(sum(((b >> u) & 1) << b for b in range(1 << n)) for u in range(n))


def truth(a, n):
    x, i, j, y, k, z, l_ = a
    xs = input_masks(n)
    return mask(z, mask(y, mask(x, xs[i], xs[j]), xs[k]), xs[l_])


def posterior(p):
    return [w * math.prod(q if y else 10 - q for q, y in zip(row, p["signals"], strict=True))
            for w, row in zip(p["prior"], p["likelihood"], strict=True)]


def rank_value(a, s):
    return sum(s[i] >= s[j] for i, j in it.combinations(a, 2))


def generate(root, split, task, index, difficulty=4):
    if not root or split not in SPLITS or task not in range(1, 13) or difficulty not in (4, 5, 6) or index < 0:
        raise ValueError("invalid generation parameters")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, index, difficulty]).encode()).digest()
    r = random.Random(int.from_bytes(seed, "big"))
    n = difficulty + 3
    p: dict[str, Any] = {"schema": VERSION, "id": hashlib.sha256(seed).hexdigest()[:32],
                         "task": task, "family": TASKS[task - 1], "difficulty": difficulty, "work_contract": WORK,
                         "stress_instruction": STRESS[task], "evidence_fields": EVIDENCE[task]}
    private = None
    if task in (1, 2, 6, 7):
        p.update(n=n, costs=draw(r, n, 1, 5), budget=n + 2)
    if task == 1:
        p.update(requires=deps(r, n), impacts=draw(r, n), success=draw(r, n),
                 instruction="Select sorted dependency-closed project set. Maximize sum(impact*success).")
    elif task == 2:
        p.update(weights=draw(r, n), covers=[sorted(r.sample(range(n), 3)) for _ in range(n)],
                 labs=draw(r, n, 0, 3), conflicts=[list(x) for x in r.sample(list(it.combinations(range(n), 2)), 3)],
                 instruction="Select papers under budget. Score weighted coverage plus independent-lab corroboration; "
                             "subtract 4 per selected conflicting pair. A concept gets 1x weight for one lab, "
                             "2x for at least two labs.")
    elif task == 3:
        n = difficulty
        target = truth(r.choice(list(circuits(n))), n)
        all_masks = {truth(a, n) for a in circuits(n)}
        order = list(range(1 << n))
        r.shuffle(order)
        seen = order[:len(order) // 3]
        rivals = all_masks - {target}
        for b in order:
            rivals = {v for v in rivals if all(((v ^ target) >> j) & 1 == 0 for j in seen)}
            if rivals and b not in seen and any(((v ^ target) >> b) & 1 for v in rivals):
                seen.append(b)
        p.update(n=n, observations=[[b, (target >> b) & 1] for b in sorted(seen)],
                 instruction="Synthesize [op,i,j,op,k,op,l], four distinct inputs, 0=AND,1=OR,2=XOR. "
                             "Predict the full truth table, including unobserved rows.")
        private = target
    elif task in (4, 8, 12):
        m = difficulty + 1
        prior = draw(r, m)
        likelihood = [draw(r, difficulty, 1, 9) for _ in range(m)]
        h = r.choices(range(m), weights=prior)[0]
        signals = [int(r.randrange(10) < q) for q in likelihood[h]]
        p.update(n=m, prior=prior, likelihood=likelihood, signals=signals)
        if task == 4:
            p["instruction"] = "Rank hypotheses after all conditionally independent binary observations."
        elif task == 8:
            p.update(gates=[draw(r, 3, 1, 9) for _ in range(m)],
                     instruction="Return success probability in integer percent; gates independent within a regime.")
        else:
            p.update(tests=[draw(r, m, 1, 9) for _ in range(3)], test_cost=draw(r, 3, 1, 3),
                     payoff=[[r.randint(-5, 12) for _ in range(m)] for _ in range(m)] + [[0] * m],
                     instruction="Return [test,decision_if_negative,decision_if_positive]. Test 3 skips testing; "
                                 "then both decisions must agree. Maximize expected payoff minus test cost.")
    elif task == 5:
        # A graph with multiple confounding forks, intermediates and collider traps.
        labels = list(range(n))
        r.shuffle(labels)
        edges = [(labels[0], "T"), (labels[0], labels[1]), (labels[1], "Y"),
                 (labels[2], "T"), (labels[2], "Y"), ("T", "Y"),
                 ("T", labels[3]), ("Y", labels[3]), (labels[3], labels[4])]
        for u in labels[5:]:
            edges.append((r.choice(labels[:3]), u))
        p.update(n=n, edges=[list(e) for e in edges], costs=draw(r, n, 1, 5),
                 instruction="Choose sorted minimum-cost valid backdoor adjustment set; no descendants of T.")
    elif task == 6:
        p.update(scenarios=[draw(r, n, -4, 12) for _ in range(difficulty)],
                 instruction="Select portfolio under budget. Score sum of scenario payoffs plus "
                             "twice the worst scenario payoff.")
    elif task == 7:
        p.update(requires=deps(r, n), weights=draw(r, n), fixes=[sorted(r.sample(range(n), 3)) for _ in range(n)],
                 regressions=[r.sample(range(n), 1) for _ in range(n)],
                 conflicts=[list(x) for x in r.sample(list(it.combinations(range(n), 2)), 3)],
                 instruction="Choose dependency-closed compatible patches. Score fixed severity excluding "
                             "all regressions, minus severity of regressions, under budget.")
    elif task == 9:
        n = difficulty + 1
        edges = list(r.sample([(i, j, k) for i in range(n) for j in range(n) if i != j for k in range(2)], 2*n))
        perm = r.sample(range(n + 1), n)
        target = {(perm[i], perm[j], k) for i, j, k in edges}
        target.remove(r.choice(sorted(target)))
        for _ in range(difficulty):
            i, j = r.sample(range(n + 1), 2)
            target.add((i, j, r.randrange(2)))
        p.update(n=n, source=[list(e) for e in edges], target=[list(e) for e in sorted(target)],
                 instruction="Return injective source-to-target mapping. Maximize 2*matched minus spurious "
                             "induced target edges.")
    elif task == 10:
        edges = [[i, j, r.randint(1, 12), r.randint(1, 4)] for i, j in it.combinations(range(n), 2)
                 if j == i + 1 or r.random() < .5]
        p.update(n=n, edges=edges, budget=4*n,
                 instruction="Return path from 0 to n-1. Minimize time subject to memory budget; "
                             "edge fields are from,to,time,memory.")
        # Make the resource constraint bind without losing the known chain.
        p["budget"] = sum(e[3] for e in edges if e[1] == e[0] + 1)
        if not any(e[:2] == [0, n - 1] for e in edges):
            edges.append([0, n - 1, r.randint(1, 12), r.randint(1, 4)])
    elif task == 11:
        dim = difficulty - 1
        true = draw(r, dim, 1, 3)
        examples = []
        for _ in range(3*difficulty):
            x, y = draw(r, dim, 0, 5), draw(r, dim, 0, 5)
            delta = dot(true, x) - dot(true, y)
            s = (delta > 0) - (delta < 0)
            if r.randrange(10) < 2:
                s = r.choice([j for j in (-1, 0, 1) if j != s])
            examples.append([x, y, s])
        p.update(n=n, dim=dim, examples=examples, proposals=[draw(r, dim, 0, 5) for _ in range(n)],
                 instruction="Rank proposals by posterior expected utility. Uniform weights in {1,2,3}; "
                             "comparison likelihood 8/10 when predicted sign matches, 1/10 otherwise.")
    p["score_units"] = {
        3: "Count matching observed rows; bit b of truth_mask predicts row b with x_i=(b>>i)&1.",
        4: "Number of pairs in nonincreasing posterior order, including ties; likelihood rates in tenths.",
        8: "Rates in tenths; posterior mass uses integer likelihood products; score = -(q*D-100*N)^2 "
           "where N=sum(mass*product(gate rates)), D=1000*sum(mass).",
        11: "Number of pairs in nonincreasing posterior mean order, including ties. Use likelihood weights 8 or 1.",
        12: "Unnormalized branch payoff numerators using rates in tenths; subtract cost*10*sum(posterior mass).",
    }.get(task, "Use the integer objective in instruction; for minimization return negative cost as score.")
    return DeepEpisode(p, private)


def adjustment(p, a):
    edges = [tuple(e) for e in p["edges"]]
    descendants = {"T"}
    for _ in range(p["n"] + 2):
        descendants |= {v for u, v in edges if u in descendants}
    if descendants & set(a):
        return None
    edges = [(u, v) for u, v in edges if u != "T"]
    ancestors = {"T", "Y", *a}
    for _ in range(p["n"] + 2):
        ancestors |= {u for u, v in edges if v in ancestors}
    graph = {u: set() for u in ancestors}
    for v in ancestors:
        parents = [u for u, w in edges if w == v and u in ancestors]
        for u in parents:
            graph[v].add(u)
            graph[u].add(v)
        for u, w in it.combinations(parents, 2):
            graph[u].add(w)
            graph[w].add(u)
    reached = {"T"}
    for _ in range(len(graph)):
        reached |= {v for u in reached for v in graph[u] if v not in a}
    return sorted(map(str, reached)) if "Y" not in reached else None


def domain(p):
    t, n = p["task"], p["n"]
    if t in (1, 2, 5, 6, 7):
        return subsets(n)
    if t == 3:
        return circuits(n)
    if t in (4, 11):
        return it.permutations(range(n))
    if t == 8:
        return ((q,) for q in range(101))
    if t == 9:
        return it.permutations(range(n + 1), n)
    if t == 10:
        return ((0, *(i + 1 for i in a), n - 1) for a in subsets(n - 2))
    return it.product(range(4), range(len(p["payoff"])), range(len(p["payoff"])))


@lru_cache(maxsize=128)
def specialist_statistics(dim, examples, proposals, stress):
    mass = []
    for w in it.product((1, 2, 3), repeat=dim):
        likelihood = 1
        for i, (x, y, s) in enumerate(examples):
            v = dot(w, x) - dot(w, y)
            sign = (v > 0) - (v < 0)
            observed = (-s or 1) if stress and i == 0 else s
            likelihood *= 8 if sign == observed else 1
        mass.append((w, likelihood))
    return tuple(sum(m*dot(w, x) for w, m in mass) for x in proposals), sum(m for _, m in mass)


def rank_statistics(p, stress=False):
    if p["task"] == 4:
        q = {**p, "signals": [1 - p["signals"][0], *p["signals"][1:]]} if stress else p
        mass = posterior(q)
        return mass, sum(mass)
    totals, normalizer = specialist_statistics(
        p["dim"], tuple((tuple(x), tuple(y), s) for x, y, s in p["examples"]),
        tuple(map(tuple, p["proposals"])), stress,
    )
    return list(totals), normalizer


def evidence(p, a, stress=False):
    """Public evidence, score in exact integer units. None means infeasible."""
    t = p["task"]
    if t in (1, 2, 6, 7):
        cost = sum(p["costs"][i] for i in a)
        if cost > p["budget"] - int(stress):
            return None
        out = {"cost": cost}
        if t in (1, 7) and any(not set(p["requires"][i]) <= set(a) for i in a):
            return None
        if t == 1:
            terms = [p["impacts"][i] * p["success"][i] for i in a]
            score = sum(terms)
            out.update(terms=terms, dependencies=[p["requires"][i] for i in a])
        elif t == 2:
            labs = [len({p["labs"][i] for i in a if j in p["covers"][i]}) for j in range(p["n"])]
            conflicts = sum(set(x) <= set(a) for x in p["conflicts"])
            score = dot(p["weights"], [min(2, x) for x in labs]) - 4*conflicts
            out.update(lab_counts=labs, conflicting_pairs=conflicts)
        elif t == 6:
            totals = [sum(row[i] for i in a) for row in p["scenarios"]]
            score = sum(totals) + 2*min(totals)
            out.update(scenario_totals=totals, worst=min(totals))
        else:
            if any(set(x) <= set(a) for x in p["conflicts"]):
                return None
            reg = {j for i in a for j in p["regressions"][i]}
            fixed = {j for i in a for j in p["fixes"][i]} - reg
            score = sum(p["weights"][j] for j in fixed) - sum(p["weights"][j] for j in reg)
            out.update(fixed=sorted(fixed), regressions=sorted(reg), dependencies=[p["requires"][i] for i in a])
    elif t == 3:
        table = truth(a, p["n"])
        rows = p["observations"][1:] if stress else p["observations"]
        errors = [b for b, y in rows if (table >> b) & 1 != y]
        score, out = len(rows) - len(errors), {"truth_mask": table, "mismatched_rows": errors}
    elif t == 5:
        reached = adjustment(p, a)
        if reached is None:
            return None
        cost = sum(p["costs"][i] for i in a) + int(stress and 0 in a)
        score, out = -cost, {"cost": cost, "reachable_after_moralization": reached}
    elif t in (4, 11):
        totals, norm = rank_statistics(p, stress)
        key = "posterior_mass" if t == 4 else "posterior_utility_numerators"
        score, out = rank_value(a, totals), {key: totals, "normalizer": norm}
    elif t in (8, 12):
        q = {**p, "signals": [1 - p["signals"][0], *p["signals"][1:]]} if stress else p
        mass = posterior(q)
        out = {"posterior_mass": mass, "normalizer": sum(mass)}
        if t == 8:
            numerator = dot(mass, [math.prod(g) for g in p["gates"]])
            denominator = 1000*sum(mass)
            score = -(a[0]*denominator - 100*numerator)**2
            out.update(probability_ratio=[numerator, denominator], squared_error_numerator=-score)
        else:
            test, neg, pos = a
            if test == 3 and neg != pos:
                return None
            rates = p["tests"][test] if test < 3 else [0]*p["n"]
            negative = dot([w*(10-r) for w, r in zip(mass, rates, strict=True)], p["payoff"][neg])
            positive = dot([w*r for w, r in zip(mass, rates, strict=True)], p["payoff"][pos])
            cost = (p["test_cost"][test] if test < 3 else 0)*10*sum(mass)
            score = negative + positive - cost
            out.update(negative_branch=negative, positive_branch=positive, cost_numerator=cost)
    elif t == 9:
        target = {tuple(e) for e in p["target"]}
        if stress:
            target.remove(min(target))
        mapped = {(a[i], a[j], k) for i, j, k in p["source"]}
        induced = {e for e in target if e[0] in a and e[1] in a}
        matched, extra = mapped & target, induced - mapped
        score = 2*len(matched) - len(extra)
        out = {"matched": sorted(map(list, matched)), "extra": sorted(map(list, extra))}
    elif t == 10:
        edges = {(i, j): (w, m) for i, j, w, m in p["edges"]}
        pairs = list(zip(a[:-1], a[1:], strict=True))
        if any(x not in edges for x in pairs):
            return None
        time = sum(edges[x][0] for x in pairs)
        memory = sum(edges[x][1] for x in pairs)
        if memory > p["budget"] - int(stress):
            return None
        score, out = -time, {"time": time, "memory": memory, "edge_costs": [list(edges[x]) for x in pairs]}
    return {**out, "score": score}


def best_public(p, stress=False):
    if p["task"] in (4, 11):
        values, _ = rank_statistics(p, stress)
        a = tuple(sorted(range(len(values)), key=values.__getitem__, reverse=True))
        return a, evidence(p, a, stress)
    candidates = ((e["score"], a, e) for a in domain(p) if (e := evidence(p, a, stress)) is not None)
    _, a, e = max(candidates, key=lambda row: (row[0], row[1]))
    return a, e


def in_domain(p, a):
    if p["task"] in (4, 11):
        return sorted(a) == list(range(p["n"]))
    return a in domain(p)


def work(p, a, b):
    selected, alternative = evidence(p, a), evidence(p, b)
    if selected is None or alternative is None or a == b:
        raise ValueError("work requires two distinct feasible actions")
    stressed_action, stressed_evidence = best_public(p, True)
    return {"action": list(a), "alternative": list(b), "selected_evidence": selected,
            "alternative_evidence": alternative, "delta": selected["score"] - alternative["score"],
            "stress": {"selected": evidence(p, a, True), "alternative": evidence(p, b, True),
                       "best_action": list(stressed_action), "best_evidence": stressed_evidence},
            "note": {
                "assumption": p["instruction"],
                "limitation": "Objective and evidence are restricted to the declared finite world.",
                "next_test": p["stress_instruction"],
            }}


@dataclass(frozen=True)
class DeepEpisode:
    observation: dict[str, Any]
    target: int | None = None

    def public(self):
        return json.loads(json.dumps(self.observation))

    def candidates(self):
        p = self.observation
        for a in domain(p):
            e = evidence(p, a)
            if e is not None:
                score = -(truth(a, p["n"]) ^ self.target).bit_count() if self.target is not None else e["score"]
                yield a, score

    def grade(self, record):
        p = self.observation
        if not isinstance(record, dict):
            return {"valid": False, "work_verified": False, "reward": 0.0}
        a, b = record.get("action"), record.get("alternative")
        if not isinstance(a, list) or any(type(i) is not int for i in a):
            return {"valid": False, "work_verified": False, "reward": 0.0}
        b_is_list = isinstance(b, list) and all(type(i) is int for i in b)
        a, b = tuple(a), tuple(b) if b_is_list else ()
        if p["task"] in (4, 11):
            values, _ = rank_statistics(p)
            ordered = tuple(sorted(range(len(values)), key=values.__getitem__, reverse=True))
            valid = sorted(a) == list(range(len(values)))
            b_valid = sorted(b) == list(range(len(values)))
            best, worst = rank_value(ordered, values), rank_value(tuple(reversed(ordered)), values)
            score = rank_value(a, values) if valid else worst
        else:
            scores = dict(self.candidates())
            valid, b_valid = a in scores, b in scores
            best, worst = max(scores.values()), min(scores.values())
            score = scores.get(a, worst)
        if not valid:
            return {"valid": False, "work_verified": False, "reward": 0.0}
        reward = (score - worst)/(best - worst) if best != worst else 1.0
        checked = False
        if b_is_list and b_valid and a != b:
            expected = work(p, a, b)
            keys = ("selected_evidence", "alternative_evidence", "delta")

            def equal(x, y):
                return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)

            checked = all(equal(record.get(k), expected[k]) for k in keys)
            stress = record.get("stress")
            if isinstance(stress, dict):
                candidate = stress.get("best_action")
                legal = (isinstance(candidate, list) and all(type(i) is int for i in candidate)
                         and in_domain(p, tuple(candidate)))
                calculated = evidence(p, tuple(candidate), True) if legal else None
                checked = checked and all(equal(stress.get(k), expected["stress"][k])
                                          for k in ("selected", "alternative"))
                checked = checked and calculated is not None and equal(stress.get("best_evidence"), calculated)
                checked = checked and calculated["score"] == expected["stress"]["best_evidence"]["score"]
            else:
                checked = False
        note = record.get("note")
        note_present = isinstance(note, dict) and all(
            isinstance(note.get(k), str) and 0 < len(note[k].strip()) <= 1000
            for k in ("assumption", "limitation", "next_test")
        )
        return {"valid": True, "optimal": score == best, "reward": reward, "work_verified": checked,
                "note_present": note_present, "joint_pass": checked and note_present and score == best,
                "score": score, "oracle_score": best}


def solve_public(p):
    """Explicit search reference using only public observations (not a neural model)."""
    if p["task"] in (4, 11):
        values, _ = rank_statistics(p)
        a = tuple(sorted(range(len(values)), key=values.__getitem__, reverse=True))
        b = list(a)
        i = next((i for i in range(len(a) - 1) if values[a[i]] > values[a[i+1]]), 0)
        b[i], b[i+1] = b[i+1], b[i]
        return work(p, a, tuple(b))
    feasible = [(e["score"], a) for a in domain(p) if (e := evidence(p, a)) is not None]
    feasible.sort(reverse=True)
    if len(feasible) < 2:
        raise ValueError("degenerate world")
    score, a = feasible[0]
    b = next((b for s, b in feasible[1:] if s < score), feasible[1][1])
    return work(p, a, b)
