"""HORN-GATE-01: bag-indistinguishable pairs with certified relational answers.

Every pair changes only two premise occurrences far from the queried rules.
The statement token multiset, ordered candidate menu and goal are identical.
The unique provable candidate changes. IDs and pair membership are host-only.
All examples are independently authored; no teacher or archived eval outputs.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
from collections import Counter
from hashlib import blake2s, sha256
from pathlib import Path

SCHEMA = "dg.horn_gate01.v1"
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
VOCAB = 8192
DEPTHS = {"train": (2, 3, 4, 5, 6), "dev": (2, 3, 4, 5, 6),
          "ood": (7, 8, 9, 10, 11, 12)}
FAMILIES = ("unary", "guarded")
MAX_NODES = 40
MAX_RULES = 40


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def lexical_ids(text):
    # Same hashing contract as DG-LEAN-01's encode, independent of torch.
    return [1 + int.from_bytes(blake2s(t.encode(), digest_size=4).digest(), "big") % (VOCAB - 1)
            for t in TOKEN.findall(text)]


def atom(i):
    return f"P{i}"


def text_statement(n, rules, goal, declaration_order):
    binders = " ".join(atom(i) for i in declaration_order)
    hs = " ".join(
        f"({name} : {' → '.join([*(atom(p) for p in premises), atom(head)])})"
        for name, premises, head in rules
    )
    return f"∀ ({binders} : Prop) {hs}, {atom(goal)}"


def forward(n, rules, rounds=None):
    """Independent finite least fixed point. Height 0 means initial fact."""
    heights = [None] * n
    for _, ps, h in rules:
        if not ps:
            heights[h] = 0
    layers = [[int(v is not None) for v in heights]]
    for k in range(1, (n if rounds is None else rounds) + 1):
        nxt = heights[:]
        for _, ps, h in rules:
            if ps and all(heights[p] is not None for p in ps):
                candidate = 1 + max(heights[p] for p in ps)
                if nxt[h] is None or candidate < nxt[h]:
                    nxt[h] = candidate
        heights = nxt
        layers.append([int(v is not None) for v in heights])
    return heights, layers


def shortest(n, rules):
    """Separate min-cost proof-tree dynamic program, with exact named scripts."""
    best = [None] * n
    for _ in range(n + 1):
        changed = False
        for name, ps, h in rules:
            if any(best[p] is None for p in ps):
                continue
            script = [f"apply {name}"] + [t for p in ps for t in best[p]]
            if best[h] is None or (len(script), script) < (len(best[h]), best[h]):
                best[h] = script
                changed = True
        if not changed:
            return best
    raise AssertionError("proof relaxation did not stabilize")


def pair(family, depth, seed):
    if family not in FAMILIES or not 2 <= depth <= 12:
        raise ValueError("registered family and depth required")
    rng = random.Random(seed)
    # Named vertices are independently permuted per pair. Shared guards are
    # facts; never add global features distinguishing which chain is seeded.
    n = 2 * depth + 3 + (3 if family == "guarded" else 0)
    ids = rng.sample(range(n), n)
    start, dead, goal = ids[:3]
    lanes = [ids[3:3+depth], ids[3+depth:3+2*depth]]
    guards = ids[3+2*depth:]
    specs = [("fact", [], start)]
    specs += [("guard", [], g) for g in guards]
    for lane in lanes:
        for k, h in enumerate(lane):
            prev = start if k == 0 else lane[k-1]
            ps = [prev] + ([guards[k % len(guards)]] if guards else [])
            specs.append(("switch" if k == 0 else "edge", ps, h))
        specs.append(("candidate", [lane[-1]], goal))
    # All names are random, same within pair; declaration order is shared.
    names = [f"r{i}" for i in rng.sample(range(len(specs)), len(specs))]
    switch = [i for i, s in enumerate(specs) if s[0] == "switch"]
    candidates = [i for i, s in enumerate(specs) if s[0] == "candidate"]
    rng.shuffle(candidates)
    order = rng.sample(range(len(specs)), len(specs))
    declarations = rng.sample(range(n), n)
    pair_id = digest([SCHEMA, family, depth, seed])
    rows = []
    for version in (0, 1):
        chosen = rng.choice((0, 1)) if version == 0 else 1 - chosen
        altered = [(tag, ps[:], h) for tag, ps, h in specs]
        for j, idx in enumerate(switch):
            altered[idx][1][0] = start if j == chosen else dead
        rules = [(names[i], altered[i][1], altered[i][2]) for i in order]
        candidate_names = [names[i] for i in candidates]
        candidate_nodes = [altered[i][1][0] for i in candidates]
        height, layers = forward(n, rules)
        scripts = shortest(n, rules)
        valid = [int(height[v] is not None) for v in candidate_nodes]
        if sum(valid) != 1 or any((scripts[j] is None) != (height[j] is None) for j in range(n)):
            raise AssertionError("independent proof solvers disagree")
        positive = valid.index(1)
        proof = [f"apply {candidate_names[positive]}"] + scripts[candidate_nodes[positive]]
        wrong = candidate_nodes[1-positive]
        countermodel = layers[-1]
        if countermodel[wrong] or any(
            all(countermodel[v] for v in ps) and not countermodel[h]
            for _, ps, h in rules
        ):
            raise AssertionError("invalid finite countermodel")
        stmt = text_statement(n, rules, goal, declarations)
        public = {"statement": stmt, "goal": atom(goal), "candidates": [f"apply {v}" for v in candidate_names],
                  "n": n, "rules": [[name, ps, h] for name, ps, h in rules],
                  "goal_node": goal, "candidate_nodes": candidate_nodes,
                  "declarations": declarations}
        # A deterministic proof-tree search simulator, without Lean kernel claims.
        gold = {"target": positive, "height": height, "proof": proof,
                "proof_cost": len(proof), "wrong_premise": wrong, "countermodel": countermodel}
        rows.append({"pair_id": pair_id, "id": digest(public), "family": family, "depth": depth,
                     "public": public, "gold": gold})
    certify_pair(rows)
    return rows


def bag_key(public):
    return (tuple(sorted(lexical_ids("STATEMENT " + public["statement"] + " GOAL " + public["goal"]))),
            tuple(tuple(lexical_ids(c)) for c in public["candidates"]))


def certify_pair(rows):
    a, b = rows
    pa, pb = a["public"], b["public"]
    if a["pair_id"] != b["pair_id"] or a["id"] == b["id"]:
        raise AssertionError("pair identity")
    if Counter(TOKEN.findall(pa["statement"])) != Counter(TOKEN.findall(pb["statement"])):
        raise AssertionError("literal token multiset mismatch")
    if bag_key(pa) != bag_key(pb) or pa["candidates"] != pb["candidates"] or pa["goal"] != pb["goal"]:
        raise AssertionError("bag-visible contract differs")
    if a["gold"]["target"] == b["gold"]["target"]:
        raise AssertionError("opposite labels required")
    # For the directed local message-passing model, no differing premise
    # can enter a candidate's causal cone before depth visits.
    intern = {}
    left = local_signatures(pa, a["depth"], intern)
    right = local_signatures(pb, a["depth"], intern)
    for k in range(a["depth"]):
        if any(left[k][v] != right[k][v] for v in pa["candidate_nodes"]):
            raise AssertionError("premature local distinction")
    if any(left[a["depth"]][v] == right[a["depth"]][v] for v in pa["candidate_nodes"]):
        raise AssertionError("missing depth boundary")
    return True


def local_signatures(public, depth, intern):
    """Exact interned structural tuples, with one shared table across a pair.

    Equality is literal tuple equality, not probabilistic hash equality.
    The signatures cover permutation-invariant, node-anonymous incoming
    message passing with shared weights and fact-only initial features.
    """
    facts = {h for _, ps, h in public["rules"] if not ps}
    incoming = [[] for _ in range(public["n"])]
    for _, ps, h in public["rules"]:
        if ps:
            incoming[h].append(ps)

    def identify(key):
        return intern.setdefault(key, len(intern))

    layers = [[identify(("fact", int(v in facts))) for v in range(public["n"])]]
    for _ in range(depth):
        old = layers[-1]
        layers.append([
            identify(("step", int(v in facts), old[v],
                      tuple(sorted(tuple(sorted(old[p] for p in ps)) for ps in incoming[v]))))
            for v in range(public["n"])
        ])
    return layers


def dataset(split, count, seed):
    if split not in DEPTHS or not 1 <= count <= 20000:
        raise ValueError("bounded named split")
    depths = DEPTHS[split]
    out = []
    for i in range(count):
        family = FAMILIES[(i // len(depths)) % len(FAMILIES)]
        depth = depths[i % len(depths)]
        root = int(digest([SCHEMA, split, seed, family, depth, i])[:16], 16)
        out.extend(pair(family, depth, root))
    if len({r["id"] for r in out}) != len(out):
        raise ValueError("exact public duplicate; change registered seed")
    return out


def split_pack(train_count, eval_count, seed):
    pack = {s: dataset(s, train_count if s == "train" else eval_count, seed) for s in DEPTHS}
    ids = [set(r["id"] for r in pack[s]) for s in DEPTHS]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i)):
        raise ValueError("exact input split collision")
    return pack


def kernel_source(rows):
    """Native Lean proofs and explicit propositional countermodel refutations.

    No arbitrary external strings are evaluated: all source is reconstructed
    from the bounded typed generator. Positive proof and negative premise
    theorem are separately kernel checked.
    """
    source = []
    names = []
    for i,row in enumerate(rows):
        p,g = row["public"],row["gold"]
        pos = f"hg_pos_{i}"
        neg = f"hg_neg_{i}"
        names.extend((pos,neg))
        stmt = p["statement"]
        # All public inputs are generated locally, never model-provided code.
        binders = stmt.removeprefix("∀ ").rsplit(", ",1)[0]
        source.append(f"theorem {pos} {binders} : {p['goal']} := by")
        source.extend("  "+x for x in g["proof"])
        bad = atom(g["wrong_premise"])
        source.append(f"theorem {neg} : ¬ (∀ {binders}, {bad}) := by")
        source.append("  intro h")
        values = g["countermodel"]
        props = ["True" if values[v] else "False" for v in p["declarations"]]
        args = []
        for _,ps,head in p["rules"]:
            if values[head]:
                term = "True.intro"
            else:
                false = next(j for j,v in enumerate(ps) if not values[v])
                term = f"v{false}"
            if ps:
                term = f"(fun {' '.join(f'v{j}' for j in range(len(ps)))} => {term})"
            args.append(term)
        source.append("  exact h "+" ".join(props+args))
        source += [f"#print axioms {pos}",f"#print axioms {neg}"]
    return "\n".join(source)+"\n",names


def verify_lean(rows, lean, chunk_size=24):
    if not 1 <= chunk_size <= 64:
        raise ValueError("bounded Lean batch")
    checked = []
    for i in range(0,len(rows),chunk_size):
        chunk=rows[i:i+chunk_size]
        src,names=kernel_source(chunk)
        with tempfile.TemporaryDirectory(prefix="horn_gate01_") as tmp:
            path=Path(tmp)/"Certificates.lean"
            path.write_text(src,encoding="utf-8")
            proc=subprocess.run([str(lean),str(path)],capture_output=True,text=True,timeout=120,check=False)
        output=proc.stdout+proc.stderr
        ok=[name for name in names if f"'{name}' does not depend on any axioms" in output]
        receipt={"roots":[r["id"] for r in chunk],"source_sha256":sha256(src.encode()).hexdigest(),
                 "expected_theorems":len(names),"axiom_free_theorems":len(ok),"returncode":proc.returncode}
        if proc.returncode or len(ok)!=len(names):
            raise RuntimeError(f"Lean certificate failure: {output[-6000:]}")
        checked.append(receipt)
    return {"roots":len(rows),"positive_proofs":len(rows),"negative_refutations":len(rows),
            "all_axiom_free":True,"batches":checked}


def replay_first(row, first, budget):
    """Exact work for this two-branch Horn graph, first-choice DFS.

    Count attempted applications, including a failed branch before fallback.
    No assertion these were live Lean calls; positive scripts are separately
    certified. In a guarded chain DFS first explores the chain premise;
    guard facts remain pending and never execute on a dead branch.
    """
    if first not in (0,1) or budget < 0:
        raise ValueError("invalid search")
    public=row["public"]
    gold=row["gold"]
    by_head={}
    for name,ps,h in public["rules"]:
        by_head.setdefault(h,[]).append((name,ps))
    spent=0
    failed=0
    def visit(goals):
        nonlocal spent,failed
        if not goals:
            return True
        if spent>=budget:
            return False
        g=goals[0]
        options=by_head.get(g,[])
        if g==public["goal_node"]:
            candidates=public["candidates"]
            order=[candidates[first].split()[1],candidates[1-first].split()[1]]
            options=sorted(options,key=lambda r:order.index(r[0]))
        for _,ps in options:
            if spent>=budget:
                break
            spent+=1
            if visit(ps+goals[1:]):
                return True
            failed+=1
        return False
    closed=visit([public["goal_node"]])
    return {"closed":closed,"attempted_applications":spent,"failed_applications":failed,
            "proof_cost":gold["proof_cost"]}
