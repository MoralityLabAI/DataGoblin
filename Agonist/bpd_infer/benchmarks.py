"""Phase C: Eight-family research capability suite with disjoint calibration & eval roots.

Integrates:
  1. GB-BF-02 (PR #143): resource allocation, artifact selection, experiment acquisition.
  2. HORN-GATE-01: finite Horn-clause forward-chaining deduction.
  3. HG-EPD-07 (PR #138): epistemically gated full-horizon vs myopic decision control.
  4. Procedural mathematics: multi-step modular recurrence evaluation.
  5. Proof ranking: topological dependency-chain verification & ranking.
  6. Delayed memory: key-value retrieval across distractor spans.
  7. Pointer chasing: multi-hop graph/permutation traversal (depth 1..6).
  8. Research experiment selection: closed-loop Bayesian acquisition regret.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from fractions import Fraction as F
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.goblinbench_bf02.corpus import FAMILIES as BF02_FAMILIES  # noqa: E402
from datagoblin.goblinbench_bf02.corpus import create as bf02_create  # noqa: E402
from datagoblin.goblinbench_bf02.probe import permutation as bf02_permutation  # noqa: E402
from datagoblin.goblinbench_bf02.probe import semantic_contract as bf02_semantic_contract  # noqa: E402
from datagoblin.training_gym.hg_epd_07 import dataset as epd_dataset  # noqa: E402

ALL_CAPABILITY_FAMILIES: tuple[str, ...] = (
    "gb_bf_02",
    "horn_gate_01",
    "hg_epd_07",
    "procedural_math",
    "proof_ranking",
    "delayed_memory",
    "pointer_chasing",
    "research_experiment_selection",
)

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _root_rng(family: str, split: str, idx: int, salt: int = 1401) -> random.Random:
    seed_hex = hashlib.sha256(f"bpd-infer-01:{family}:{split}:{idx}:{salt}".encode()).hexdigest()[:16]
    return random.Random(int(seed_hex, 16))


def _make_option_prompt(header: str, body: str, options: list[str]) -> str:
    lines = [header, body, "Options:"]
    for i, opt in enumerate(options):
        lines.append(f"{LETTERS[i]} = {opt}")
    lines.append("Choose exactly one option letter.")
    return "\n".join(lines)


def _gen_horn_gate_item(split: str, idx: int) -> dict[str, Any]:
    rng = _root_rng("horn_gate_01", split, idx)
    n_atoms = 7
    atoms = [f"P{i}" for i in range(n_atoms)]
    # Plant a clean multi-hop Horn derivation chain of length 2..4
    order = atoms[:]
    rng.shuffle(order)
    depth = rng.choice([2, 3, 4])
    facts = {order[0], order[1]}
    rules: list[tuple[tuple[str, ...], str]] = []
    # Guaranteed chain: order[0]&order[1] -> order[2], order[2] -> order[3], ...
    rules.append(((order[0], order[1]), order[2]))
    for step in range(2, min(depth + 1, n_atoms - 1)):
        rules.append(((order[step],), order[step + 1]))
    # Distractor unsatisfied rules
    for _ in range(3):
        a, _b = (
            rng.sample(order[depth + 1 :], min(2, len(order[depth + 1 :])))
            if len(order[depth + 1 :]) >= 2
            else (order[-1], order[-1])
        )
        head = rng.choice(order[depth + 1 :] if order[depth + 1 :] else [order[-1]])
        if a != head:
            rules.append(((a,), head))
    rng.shuffle(rules)
    # Exact forward-chaining closure
    derived = set(facts)
    changed = True
    while changed:
        changed = False
        for body_atoms, head in rules:
            if all(b in derived for b in body_atoms) and head not in derived:
                derived.add(head)
                changed = True
    target = order[min(depth + 1, n_atoms - 1)]
    is_derivable = target in derived
    options = ["DERIVABLE", "NOT_DERIVABLE", "INSUFFICIENT_FACTS", "CONFLICT"]
    gold_idx = 0 if is_derivable else 1
    q_vals = [F(1) if i == gold_idx else F(0) for i in range(len(options))]
    rule_txt = "; ".join(f"{' & '.join(b)} -> {h}" for b, h in rules)
    body = f"Facts: {', '.join(sorted(facts))}\nRules: {rule_txt}\nQuery: Is {target} derivable?"
    return {
        "id": f"horn_gate_01:{split}:{idx}",
        "family": "horn_gate_01",
        "split": split,
        "required_hops": depth,
        "prompt": _make_option_prompt("Task: HORN-GATE-01 finite Horn closure.", body, options),
        "options": options,
        "q_values": [str(v) for v in q_vals],
        "optimal_indices": [gold_idx],
    }


def _gen_procedural_math_item(split: str, idx: int) -> dict[str, Any]:
    rng = _root_rng("procedural_math", split, idx)
    p = rng.choice([17, 19, 23, 29])
    a0 = rng.randint(1, p - 1)
    mul = rng.randint(2, p - 2)
    add = rng.randint(1, p - 1)
    steps = rng.choice([2, 3, 4])
    val = a0
    for _ in range(steps):
        val = (mul * val + add) % p
    distractors = []
    while len(distractors) < 3:
        cand = rng.randint(0, p - 1)
        if cand != val and cand not in distractors:
            distractors.append(cand)
    raw_opts = [val, *distractors]
    rng.shuffle(raw_opts)
    gold_idx = raw_opts.index(val)
    options = [str(x) for x in raw_opts]
    q_vals = [F(1) if i == gold_idx else F(0) for i in range(4)]
    body = f"Recurrence: a_0 = {a0}, a_(t+1) = ({mul} * a_t + {add}) mod {p}. Compute a_{steps}."
    return {
        "id": f"procedural_math:{split}:{idx}",
        "family": "procedural_math",
        "split": split,
        "required_hops": steps,
        "prompt": _make_option_prompt("Task: Procedural modular recurrence.", body, options),
        "options": options,
        "q_values": [str(v) for v in q_vals],
        "optimal_indices": [gold_idx],
    }


def _gen_proof_ranking_item(split: str, idx: int) -> dict[str, Any]:
    rng = _root_rng("proof_ranking", split, idx)
    lemmas = [f"L{i}" for i in range(5)]
    rng.shuffle(lemmas)
    # Valid proof: L0 -> L1 -> L2 -> L3
    valid = f"{lemmas[0]} => {lemmas[1]} => {lemmas[2]} => {lemmas[3]}"
    # Invalid candidates: cyclic, skipping premise, reversed order
    inv1 = f"{lemmas[0]} => {lemmas[2]} => {lemmas[1]} => {lemmas[3]}"
    inv2 = f"{lemmas[1]} => {lemmas[2]} => {lemmas[3]} => {lemmas[0]}"
    inv3 = f"{lemmas[0]} => {lemmas[1]} => {lemmas[4]} => {lemmas[3]}"
    cands = [(valid, True), (inv1, False), (inv2, False), (inv3, False)]
    rng.shuffle(cands)
    options = [c[0] for c in cands]
    gold_idx = next(i for i, c in enumerate(cands) if c[1])
    q_vals = [F(1) if i == gold_idx else F(0) for i in range(4)]
    axioms = (
        f"Axiom: {lemmas[0]}. Allowed steps: "
        f"({lemmas[0]}=>{lemmas[1]}), ({lemmas[1]}=>{lemmas[2]}), ({lemmas[2]}=>{lemmas[3]})."
    )
    body = f"{axioms}\nSelect the strictly valid proof chain reaching {lemmas[3]}."
    return {
        "id": f"proof_ranking:{split}:{idx}",
        "family": "proof_ranking",
        "split": split,
        "required_hops": 3,
        "prompt": _make_option_prompt("Task: Proof dependency ranking.", body, options),
        "options": options,
        "q_values": [str(v) for v in q_vals],
        "optimal_indices": [gold_idx],
    }


def _gen_delayed_memory_item(split: str, idx: int) -> dict[str, Any]:
    rng = _root_rng("delayed_memory", split, idx)
    keys = [f"K{i}" for i in range(6)]
    vals = [f"V{rng.randint(10, 99)}" for _ in range(6)]
    while len(set(vals)) < 6:
        vals = [f"V{rng.randint(10, 99)}" for _ in range(6)]
    pairs = list(zip(keys, vals, strict=False))
    target_k, target_v = rng.choice(pairs[:2])  # early key -> long delay
    distractors_txt = "; ".join(f"noise_{j}={rng.randint(100, 999)}" for j in range(10))
    cand_vals = [target_v, *[v for k, v in pairs if v != target_v][:3]]
    rng.shuffle(cand_vals)
    gold_idx = cand_vals.index(target_v)
    q_vals = [F(1) if i == gold_idx else F(0) for i in range(4)]
    body = (
        f"Store: {', '.join(f'{k}={v}' for k, v in pairs)}.\nLog: {distractors_txt}.\nRecall value for key {target_k}."
    )
    return {
        "id": f"delayed_memory:{split}:{idx}",
        "family": "delayed_memory",
        "split": split,
        "required_hops": 2,
        "prompt": _make_option_prompt("Task: Delayed memory key-value recall.", body, cand_vals),
        "options": cand_vals,
        "q_values": [str(v) for v in q_vals],
        "optimal_indices": [gold_idx],
    }


def _gen_pointer_chasing_item(split: str, idx: int) -> dict[str, Any]:
    rng = _root_rng("pointer_chasing", split, idx)
    n = 8
    nodes = [f"N{i}" for i in range(n)]
    perm = list(range(n))
    rng.shuffle(perm)
    start = rng.randint(0, n - 1)
    hops = rng.choice([2, 3, 4, 6])
    cur = start
    for _ in range(hops):
        cur = perm[cur]
    target = nodes[cur]
    distractors = [nodes[i] for i in range(n) if i != cur]
    rng.shuffle(distractors)
    options = [target, *distractors[:3]]
    rng.shuffle(options)
    gold_idx = options.index(target)
    q_vals = [F(1) if i == gold_idx else F(0) for i in range(4)]
    edges = ", ".join(f"{nodes[i]}->{nodes[perm[i]]}" for i in range(n))
    body = f"Pointer map: {edges}.\nStart at {nodes[start]} and follow exactly {hops} hops. Where do you land?"
    return {
        "id": f"pointer_chasing:{split}:{idx}",
        "family": "pointer_chasing",
        "split": split,
        "required_hops": hops,
        "prompt": _make_option_prompt("Task: Multi-hop pointer chasing.", body, options),
        "options": options,
        "q_values": [str(v) for v in q_vals],
        "optimal_indices": [gold_idx],
    }


def _gen_research_experiment_item(split: str, idx: int) -> dict[str, Any]:
    """Closed-loop Bayesian research experiment acquisition with exact rational Q-values."""
    rng = _root_rng("research_experiment_selection", split, idx)
    # Prior P(H=1) = p_num / 16
    p_num = rng.randint(5, 11)
    prior = F(p_num, 16)
    # 3 candidate experiments with cost c_i and accuracy a_i in {11/16, 13/16, 15/16}, plus STOP
    c_stop = max(prior, F(1) - prior)
    exps = []
    for j in range(3):
        acc = F(rng.choice([10, 12, 14, 15]), 16)
        cost = F(rng.choice([1, 2, 3, 4]), 32)
        # Exact expected value of one binary experiment with accuracy `acc`:
        # P(y=1) = prior*acc + (1-prior)*(1-acc); posterior max = max(prior*acc, (1-prior)*(1-acc))
        v_y1 = max(prior * acc, (F(1) - prior) * (F(1) - acc))
        v_y0 = max(prior * (F(1) - acc), (F(1) - prior) * acc)
        ev = v_y1 + v_y0 - cost
        exps.append((f"EXP_{j + 1}(acc={acc},cost={cost})", ev))
    all_opts = [(f"STOP(payoff={c_stop})", c_stop), *exps]
    rng.shuffle(all_opts)
    options = [o[0] for o in all_opts]
    q_vals = [o[1] for o in all_opts]
    best_q = max(q_vals)
    opt_idx = [i for i, q in enumerate(q_vals) if q == best_q]
    body = f"Hypothesis prior P(H=1) = {prior}. Terminal correct decision pays 1. Choose optimal next action."
    return {
        "id": f"research_experiment_selection:{split}:{idx}",
        "family": "research_experiment_selection",
        "split": split,
        "required_hops": 3,
        "prompt": _make_option_prompt("Task: Closed-loop Bayesian research experiment selection.", body, options),
        "options": options,
        "q_values": [str(v) for v in q_vals],
        "optimal_indices": opt_idx,
    }


def _gen_hg_epd_07_items(split: str, count: int) -> list[dict[str, Any]]:
    """Wrap exact HG-EPD-07 worlds (PR #138) into semantic decision probes with exact Fraction Q."""
    epd_split = split if split in ("train", "dev", "ood") else "dev"
    pack = epd_dataset(epd_split, max(1, count), 20261207)[:count]
    items: list[dict[str, Any]] = []
    for i, (pub, gold) in enumerate(pack):
        step0 = pub["steps"][0]
        tgt0 = gold["targets"][0]
        q_map = tgt0["q_full"]
        allowed = sorted(int(k) for k in q_map)
        names = {0: "STOP", 1: "CONSULT_A", 2: "CONSULT_B", 3: "AUDIT_A", 4: "AUDIT_B"}
        options = [names[a] for a in allowed]
        q_vals = [F(q_map[str(a)]) for a in allowed]
        best_q = max(q_vals)
        opt_idx = [j for j, q in enumerate(q_vals) if q == best_q]
        cfg = pub["config"]
        body = (
            f"World: {pub['family']}, horizon={cfg['horizon']}, budget={step0['budget']}, "
            f"cues={pub['cues']}, engine_acc={cfg['engine_accuracy']}/8, "
            f"good_acc={cfg['good_accuracy']}/8, bad_acc={cfg['bad_accuracy']}/8."
        )
        items.append(
            {
                "id": f"hg_epd_07:{split}:{i}:{pub['id']}",
                "family": "hg_epd_07",
                "split": split,
                "required_hops": 3,
                "prompt": _make_option_prompt("Task: HG-EPD-07 full-horizon epistemic decision.", body, options),
                "options": options,
                "q_values": [str(v) for v in q_vals],
                "optimal_indices": opt_idx,
            }
        )
    return items


def _gen_gb_bf_02_items(split: str, per_subfamily: int) -> list[dict[str, Any]]:
    """Wrap exact GB-BF-02 corpus items (PR #143) with Fraction Q-values."""
    bf_split = split if split in ("train", "dev", "ood") else "dev"
    rows = [bf02_create(fam, bf_split, 20261209, i) for i in range(per_subfamily) for fam in BF02_FAMILIES]
    items: list[dict[str, Any]] = []
    for pub, gold in rows:
        perm = bf02_permutation(pub, 0)
        q_orig = [F(v) for v in gold["q"]]
        q_perm = [q_orig[j] for j in perm]
        best_q = max(q_perm)
        opt_idx = [i for i, q in enumerate(q_perm) if q == best_q]
        options = [json.dumps(pub["actions"][j], sort_keys=True, separators=(",", ":")) for j in perm]
        items.append(
            {
                "id": f"gb_bf_02:{split}:{pub['id']}",
                "family": "gb_bf_02",
                "subfamily": pub["family"],
                "split": split,
                "required_hops": 2,
                "bf02_public": pub,
                "bf02_gold": gold,
                "bf02_perm": perm,
                "prompt": _make_option_prompt(
                    f"Task: GB-BF-02 {pub['family']}.",
                    json.dumps(pub["input"], sort_keys=True, separators=(",", ":")),
                    options,
                ),
                "options": options,
                "q_values": [str(v) for v in q_perm],
                "optimal_indices": opt_idx,
            }
        )
    return items


def build_capability_panel(
    split: str,
    *,
    per_family: int = 4,
    tokenizer: Any | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic, split-disjoint 8-family research capability panel.

    When a tokenizer (frozen Aleph SmolLM2 tokenizer) is provided, attaches exact
    boundary-safe one-token option IDs and prompt token IDs.
    """
    items: list[dict[str, Any]] = []
    items.extend(
        _gen_gb_bf_02_items(split, max(1, (per_family + len(BF02_FAMILIES) - 1) // len(BF02_FAMILIES)))[:per_family]
    )
    for i in range(per_family):
        items.append(_gen_horn_gate_item(split, i))
    items.extend(_gen_hg_epd_07_items(split, per_family))
    for i in range(per_family):
        items.append(_gen_procedural_math_item(split, i))
    for i in range(per_family):
        items.append(_gen_proof_ranking_item(split, i))
    for i in range(per_family):
        items.append(_gen_delayed_memory_item(split, i))
    for i in range(per_family):
        items.append(_gen_pointer_chasing_item(split, i))
    for i in range(per_family):
        items.append(_gen_research_experiment_item(split, i))

    if tokenizer is not None:
        for item in items:
            if item["family"] == "gb_bf_02" and "bf02_public" in item:
                prompt, opt_toks = bf02_semantic_contract(tokenizer, item["bf02_public"], "compact", item["bf02_perm"])
                item["prompt_text"] = prompt
                item["token_ids"] = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
                item["option_tokens"] = opt_toks
            else:
                prompt, opt_toks = _bind_tokenizer_options(tokenizer, item["prompt"], len(item["options"]))
                item["prompt_text"] = prompt
                item["token_ids"] = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
                item["option_tokens"] = opt_toks
    else:
        # Synthetic integer tokenizer for fast CI tiny-model fixtures
        for item in items:
            h = hashlib.sha256(item["id"].encode("utf-8")).digest()
            item["token_ids"] = [10 + (b % 200) for b in h[:16]]
            item["option_tokens"] = [220 + i for i in range(len(item["options"]))]
    return items


def _bind_tokenizer_options(tok: Any, base_prompt: str, n_options: int) -> tuple[str, list[int]]:
    for ending in ("\nAnswer:\n", "\nAnswer:", " \nChoice:\n"):
        prompt = base_prompt + ending
        prefix = list(tok.encode(prompt, add_special_tokens=False).ids)
        for space in ("", " "):
            toks = []
            ok = True
            for i in range(n_options):
                whole = list(tok.encode(prompt + space + LETTERS[i], add_special_tokens=False).ids)
                if whole[: len(prefix)] != prefix or len(whole) != len(prefix) + 1:
                    ok = False
                    break
                t = whole[-1]
                if tok.decode([t], skip_special_tokens=False).strip() != LETTERS[i]:
                    ok = False
                    break
                toks.append(t)
            if ok and len(set(toks)) == n_options:
                return prompt, toks
    raise ValueError("Failed to bind boundary-safe one-token option codebook")
