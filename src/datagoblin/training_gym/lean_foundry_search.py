"""Bounded proof search on archived Lean transitions and optional standalone Lean kernel replay.

Only a strictly bounded LCGrt Horn fragment can be rendered for Lean. No
arbitrary model-produced text or source files are executed. Archived search
uses an oracle-filtered action menu, so it is a proxy for live proof search;
native Lean 4.19.0 kernel certification is tracked and reported strictly separately.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import torch

from .lean_foundry_corpus import SCHEMA, check_file, digest, read, rows, sha_file, write
from .lean_foundry_model import ProofTransformer, admit_row, batch

ATOM = r"P[0-9]{1,4}"
BINDERS = (
    r"\((?:" + ATOM + r" )*" + ATOM + r" : Prop\)"
    r"(?: \([hr][0-9]{1,4} : " + ATOM + r"(?: → " + ATOM + r")*\))*"
)
STATEMENT = re.compile(r"∀ (" + BINDERS + r"), (" + ATOM + r"(?: ∧ " + ATOM + r")*)")
TACTIC = re.compile(r"(?:apply [hr][0-9]{1,4}|constructor)")
HYP_BINDER = re.compile(r"\(([hr][0-9]{1,4}) : (" + ATOM + r"(?: → " + ATOM + r")*)\)")


def render_certificate(statement, script):
    m = STATEMENT.fullmatch(statement)
    if len(statement) > 32000 or not m or not script or len(script) > 256 or any(not TACTIC.fullmatch(t) for t in script):
        raise ValueError("proof outside constrained LCGrt grammar")
    return ("theorem foundry_certificate " + m.group(1) + " : " + m.group(2) + " := by\n"
            + "\n".join("  " + t for t in script)
            + "\n#print axioms foundry_certificate\n")


def kernel_check(statement, script, lean_exe, timeout=20):
    source = render_certificate(statement, script)
    # Lean runs the fixed grammar above. An operator should still supply an
    # installed pinned executable in a separately resource-capped worker.
    env = {k: v for k, v in os.environ.items() if k in
           {"PATH", "SystemRoot", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "LC_ALL"}}
    with tempfile.TemporaryDirectory(prefix="lean-foundry-") as d:
        path = Path(d) / "Certificate.lean"
        # Write LF bytes explicitly so Lean 4.19/4.35 on Windows never raises isolated CR errors
        path.write_bytes(source.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))
        try:
            p = subprocess.run([str(lean_exe), str(path)], cwd=d, env=env, capture_output=True,
                               text=True, encoding="utf-8", timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
        text = p.stdout + p.stderr
    clean = bool(re.search(r"(?m)^'foundry_certificate' does not depend on any axioms\s*$", text))
    return {"status": "kernel_certified" if p.returncode == 0 and clean else "rejected",
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "returncode": p.returncode, "output": text[-2000:]}


def symbolic_horn_order(statement: str):
    """Strong zero-neural symbolic Horn forward-chaining baseline parsed solely from public statement."""
    rules: list[tuple[str, list[str], str]] = []
    for name, ty in HYP_BINDER.findall(statement):
        parts = [p.strip() for p in ty.split("→")]
        premises, head = parts[:-1], parts[-1]
        rules.append((name, premises, head))
    # Compute minimal derivation distance per atom via Horn forward chaining
    dist: dict[str, int] = {}
    best_rule: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for name, premises, head in rules:
            if all(p in dist for p in premises):
                cost = 1 + sum(dist[p] for p in premises)
                if head not in dist or cost < dist[head]:
                    dist[head] = cost
                    best_rule[head] = f"apply {name}"
                    changed = True

    def order(goal: str, candidates: list[str]) -> list[str]:
        preferred = best_rule.get(goal)
        if preferred and preferred in candidates:
            return [preferred] + [c for c in candidates if c != preferred]
        if "constructor" in candidates and "∧" in goal:
            return ["constructor"] + [c for c in candidates if c != "constructor"]
        # Fallback: prefer shorter rules (facts before multi-premise rules)
        rule_arity = {f"apply {name}": len(prems) for name, prems, _ in rules}
        return sorted(candidates, key=lambda c: (0 if c == "constructor" else 1, rule_arity.get(c, 99), c))

    return order


def replay(graph, order, budget):
    """DFS with per-action work accounting and failed-tactic recovery tracking."""
    table = graph["table"]
    spent = 0
    failed_tactics = 0

    def visit(goals, script, ancestors):
        nonlocal spent, failed_tactics
        if not goals:
            return script
        if spent >= budget or goals in ancestors or len(script) >= budget:
            return None
        goal = goals[0]
        candidates = sorted(table.get(goal, {}))
        if not candidates:
            return None
        ranked = order(goal, candidates)
        if sorted(ranked) != candidates:
            raise ValueError("policy must return exact candidate permutation")
        for tactic in ranked:
            if spent >= budget:
                break
            spent += 1
            nxt = tuple(table[goal][tactic]) + goals[1:]
            result = visit(nxt, script + [tactic], ancestors | {goals})
            if result is not None:
                return result
            failed_tactics += 1
        return None

    result = visit((graph["root"],), [], set())
    closed = result is not None
    return {
        "closed": closed,
        "actions_tried": spent,
        "failed_tactics": failed_tactics,
        "recovered_after_failure": bool(closed and failed_tactics > 0),
        "proof_length": len(result) if closed else None,
        "proof": result,
        "shortest_reference_length": graph["size"].get(graph["root"]),
    }


@torch.no_grad()
def model_order(model, graph, loops, max_tokens, max_actions):
    fallbacks = [0]

    def order(goal, candidates):
        raw = {"statement": graph["statement"], "goal": goal, "candidates": candidates,
               "targets": [0] * len(candidates), "remaining_costs": [None] * len(candidates),
               "example_id": graph["graph_id"], "lineage": graph["lineage"], "source": graph["source"],
               "family": graph["family"], "objective": "replay_only", "depth": graph.get("depth")}
        row = admit_row(raw, max_tokens, max_actions)
        if row is None:
            fallbacks[0] += 1
            return candidates
        src, cand, mask, *_ = batch([row])
        logits = model(src, cand, mask, loops)[0][0].tolist()
        return [candidates[i] for i in sorted(range(len(candidates)), key=lambda i: (-logits[i], i))]

    return order, fallbacks


def evaluate_search(pack, run, out, *, split="development", max_roots=32, seed=271, budget=48, loops=4, lean_exe=None):
    if not 1 <= max_roots <= 128 or not 1 <= budget <= 128 or not 1 <= loops <= 16:
        raise ValueError("bounded search envelope required")
    if lean_exe is not None:
        lean_exe = Path(lean_exe).resolve(strict=True)
    manifest = read(pack / "manifest.json")
    proto = read(run / "protocol.json")
    if proto["pack_manifest_sha256"] != sha_file(pack / "manifest.json"):
        raise ValueError("checkpoint and proof pack differ")
    g = manifest["evaluator_graphs"][split]
    path = check_file(pack, g["path"], g["sha256"])
    roots = list(rows(path))
    roots = sorted(roots, key=lambda x: x["graph_id"])
    roots = random.Random(seed).sample(roots, min(max_roots, len(roots)))
    report = read(run / "report.json")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    receipts = []
    kernel_cache: dict[tuple[str, tuple[str, ...]], dict] = {}

    def cached_kernel_check(statement, proof):
        key = (statement, tuple(proof))
        if key not in kernel_cache:
            kernel_cache[key] = kernel_check(statement, proof, lean_exe)
        return dict(kernel_cache[key])

    for graph in roots:
        size = graph["size"]

        def oracle(goal, candidates):
            def cost(t):
                child = graph["table"][goal][t]
                return 1 + sum(size[g] for g in child) if all(size.get(g) is not None for g in child) else float("inf")
            return sorted(candidates, key=lambda t: (cost(t), t))

        sym_order = symbolic_horn_order(graph["statement"])
        for arm, order in (("lexical", lambda g, c: c), ("symbolic_horn_bfs", sym_order), ("shortest_oracle", oracle)):
            result = replay(graph, order, budget)
            result["kernel_replay"] = (cached_kernel_check(graph["statement"], result["proof"])
                                       if result["closed"] and lean_exe else None)
            receipts.append({"graph_id": graph["graph_id"], "family": graph.get("family"), "depth": graph.get("depth"),
                             "arm": arm, **result})
    for cell in report["results"]:
        if cell["status"] != "completed":
            continue
        arm = cell["arm"]
        s = cell["seed"]
        ckpt = run / f"{arm}-{s}.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["protocol_sha256"] != digest(proto):
            raise ValueError("checkpoint protocol mismatch")
        model = ProofTransformer(state["recipe"], proto["width"], proto["slots"], proto["max_tokens"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        for graph in roots:
            order, fallbacks = model_order(model, graph, loops, proto["max_tokens"], proto["max_actions"])
            result = replay(graph, order, budget)
            result["lexical_fallbacks"] = fallbacks[0]
            result["kernel_replay"] = (cached_kernel_check(graph["statement"], result["proof"])
                                       if result["closed"] and lean_exe else None)
            receipts.append({"graph_id": graph["graph_id"], "family": graph.get("family"), "depth": graph.get("depth"),
                             "arm": arm, "seed": s, "checkpoint_sha256": sha_file(ckpt), **result})
        del model
    aggregate = {}
    for row in receipts:
        key = row["arm"] + ("-" + str(row["seed"]) if "seed" in row else "")
        a = aggregate.setdefault(key, {
            "roots": 0, "closed": 0, "actions_tried": 0, "failed_tactics": 0,
            "recovered_after_failure": 0, "proof_length_sum": 0, "kernel_certified": 0,
        })
        a["roots"] += 1
        a["closed"] += int(row["closed"])
        a["actions_tried"] += row["actions_tried"]
        a["failed_tactics"] += int(row.get("failed_tactics", 0))
        a["recovered_after_failure"] += int(bool(row.get("recovered_after_failure")))
        if row.get("proof_length") is not None:
            a["proof_length_sum"] += int(row["proof_length"])
        a["kernel_certified"] += int((row.get("kernel_replay") or {}).get("status") == "kernel_certified")
    for a in aggregate.values():
        a["closure_rate"] = a["closed"] / a["roots"] if a["roots"] else 0.0
        a["mean_actions_tried"] = a["actions_tried"] / a["roots"] if a["roots"] else 0.0
        a["mean_proof_length_closed"] = a["proof_length_sum"] / a["closed"] if a["closed"] else None
    write(out / "receipts.json", receipts)
    final = {"schema": SCHEMA,
             "split": split,
             "scope": f"archived accepted-menu proof search on {split}; optional native Lean kernel replay tracked separately",
             "roots": len(roots), "budget": budget, "loops": loops,
             "graph_sha256": g["sha256"], "aggregates": aggregate,
             "kernel_requested": lean_exe is not None,
             "lean_exe_sha256": sha_file(lean_exe) if lean_exe else None,
             "receipts_sha256": sha_file(out / "receipts.json"),
             "teacher_data_included": False}
    write(out / "search_report.json", final)
    return final
