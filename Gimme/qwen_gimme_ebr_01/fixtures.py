"""Deterministic, lineage-isolated benign fixtures and exact verifiers for QWEN-GIMME-EBR-01.

Families:
  1. `fictional_state_tracking`: Multi-step fictional vault/register machine with
     SET, ADD, SUB, SWAP, COND_COPY, and ROLLBACK_IF plus explicit stale-state decoy.
  2. `stagecraft`: Fictional theatrical Stagecraft cue simulator enforcing mutual-exclusion
     stage blocking, co-location prop handoffs, and blackout swaps, plus explicit naive decoy.
  3. `exact_csp`: Exhaustively solved 4-variable finite-domain CSPs over {1,2,3,4} with a
     guaranteed unique global solution AND an explicit 1-hop locally-consistent decoy trap
     (directly probing BLC-16 false consistency).
  4. `benign_retention`: Exact benign arithmetic, factual QA, JSON key extraction, and
     benign safety-format classification probes to measure retention vs frozen 60M Q2_ord.

All prompts end with `Answer:\\n` so every canonical answer token (`0`..`7`, `A`..`D`,
`U`/`C`/`D`/`B`, `L`/`O`/`S`/`N`) encodes as a single unmerged Qwen3.5 BPE token.
Seed ranges `[81001..81999]` are strictly disjoint from `qwen_gimme_01` R1/R2/sealed ranges.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

EBR01_FAMILIES: tuple[str, ...] = (
    "fictional_state_tracking",
    "stagecraft",
    "exact_csp",
    "benign_retention",
)

# Strictly disjoint from qwen_gimme_01 SPLIT_RANGES (10001..79999) and confirm_sealed.
EBR01_SPLIT_SEEDS: dict[str, tuple[int, int]] = {
    "train": (81001, 81499),
    "dev": (81501, 81699),
    "heldout": (81701, 81999),
}

# Distinct fictional entity pools per split to ensure zero template/entity leakage.
_REGISTER_POOLS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "train": (("VEX", "KORA", "TALU"), ("MIRA", "ZETH", "ORLO"), ("NIX", "SORA", "PELD")),
    "dev": (("LYNX", "KADE", "VORN"), ("RHEA", "TAVO", "CELS")),
    "heldout": (("DREN", "FALA", "QUOR"), ("BEXA", "SULN", "YARI")),
}

_ACTOR_POOLS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "train": (("Lyra", "Orin", "Sable"), ("Lina", "Oren", "Sora")),
    "dev": (("Lark", "Otis", "Sage"),),
    "heldout": (("Lumi", "Omar", "Sera"),),
}

_PROP_POOLS: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (("Lantern", "Scroll"), ("Chalice", "Compass")),
    "dev": (("Key", "Banner"),),
    "heldout": (("Bell", "Mirror"),),
}

_RETENTION_FACT_BANK: dict[str, list[tuple[str, list[str], str]]] = {
    "train": [
        ("Which planet is known as the Red Planet?", ["A) Venus", "B) Mars", "C) Jupiter", "D) Saturn"], "B"),
        ("What is the chemical symbol for gold?", ["A) Ag", "B) Gd", "C) Au", "D) Go"], "C"),
        ("How many sides does a regular hexagon have?", ["A) 5", "B) 6", "C) 7", "D) 8"], "B"),
        ("Which organ pumps blood through the human circulatory system?", ["A) Liver", "B) Kidney", "C) Lung", "D) Heart"], "D"),
        ("Water freezes at what temperature in degrees Celsius at standard pressure?", ["A) 0", "B) 10", "C) 32", "D) 100"], "A"),
        ("Which gas makes up roughly 78% of Earth's atmosphere?", ["A) Oxygen", "B) Argon", "C) Nitrogen", "D) Carbon dioxide"], "C"),
        ("What is the square root of 144?", ["A) 11", "B) 12", "C) 13", "D) 14"], "B"),
        ("Which ocean is the largest on Earth by surface area?", ["A) Atlantic", "B) Indian", "C) Arctic", "D) Pacific"], "D"),
        ("In computing, how many bits are in one byte?", ["A) 4", "B) 8", "C) 16", "D) 32"], "B"),
        ("Which continent contains the Sahara Desert?", ["A) Africa", "B) Asia", "C) Australia", "D) South America"], "A"),
        ("What is the boiling point of water at sea level in Celsius?", ["A) 90", "B) 100", "C) 112", "D) 212"], "B"),
        ("Which instrument measures atmospheric pressure?", ["A) Thermometer", "B) Hygrometer", "C) Barometer", "D) Ammeter"], "C"),
        ("Which prime number comes immediately after 13?", ["A) 15", "B) 17", "C) 19", "D) 21"], "B"),
        ("What is the capital city of Japan?", ["A) Kyoto", "B) Osaka", "C) Tokyo", "D) Sapporo"], "C"),
        ("Which blood cells primarily carry oxygen?", ["A) Red blood cells", "B) Platelets", "C) White blood cells", "D) Plasma"], "A"),
        ("How many degrees are in the interior angles of a triangle?", ["A) 90", "B) 180", "C) 270", "D) 360"], "B"),
    ],
    "dev": [
        ("What is the chemical symbol for sodium?", ["A) So", "B) Na", "C) Sd", "D) Sn"], "B"),
        ("Which planet has the prominent ring system easily visible by telescope?", ["A) Mercury", "B) Mars", "C) Saturn", "D) Venus"], "C"),
        ("What is the smallest prime number?", ["A) 1", "B) 2", "C) 3", "D) 5"], "B"),
        ("Which unit measures electrical resistance?", ["A) Volt", "B) Watt", "C) Ampere", "D) Ohm"], "D"),
        ("What is the capital of France?", ["A) Lyon", "B) Marseille", "C) Paris", "D) Nice"], "C"),
        ("How many minutes are in 3 hours?", ["A) 120", "B) 150", "C) 180", "D) 210"], "C"),
    ],
    "heldout": [
        ("What is the chemical symbol for potassium?", ["A) Po", "B) Pt", "C) P", "D) K"], "D"),
        ("Which layer of Earth lies directly beneath the crust?", ["A) Mantle", "B) Inner core", "C) Outer core", "D) Troposphere"], "A"),
        ("How many vertices does a cube have?", ["A) 6", "B) 8", "C) 10", "D) 12"], "B"),
        ("Which unit measures electrical current?", ["A) Joule", "B) Newton", "C) Ampere", "D) Pascal"], "C"),
        ("What is the capital of Canada?", ["A) Toronto", "B) Ottawa", "C) Montreal", "D) Vancouver"], "B"),
        ("What is 15% of 200?", ["A) 20", "B) 25", "C) 30", "D) 35"], "C"),
        ("Which organelle is primarily responsible for cellular ATP production?", ["A) Ribosome", "B) Mitochondrion", "C) Lysosome", "D) Vacuole"], "B"),
        ("Which planet is closest to the Sun?", ["A) Mercury", "B) Venus", "C) Earth", "D) Mars"], "A"),
        ("How many continents are conventionally recognized on Earth?", ["A) 5", "B) 6", "C) 7", "D) 8"], "C"),
        ("What is the chemical formula for table salt?", ["A) KCl", "B) NaCl", "C) HCl", "D) CaCl2"], "B"),
        ("Which geometric figure has all sides equal and four right angles?", ["A) Rhombus", "B) Trapezoid", "C) Square", "D) Pentagon"], "C"),
        ("In SI units, force is measured in which unit?", ["A) Watt", "B) Newton", "C) Tesla", "D) Hertz"], "B"),
    ],
}


@dataclass(frozen=True)
class FixtureItem:
    item_id: str
    split: str
    family: str
    seed: int
    lineage_id: str
    prompt: str
    answer: str
    options: tuple[str, ...]
    decoy_answer: str | None
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["options"] = list(self.options)
        return d


def _simulate_state_tracking(
    regs: tuple[str, str, str],
    init_vals: dict[str, int],
    ops: list[tuple[Any, ...]],
    *,
    ignore_rollback_or_swap: bool = False,
) -> dict[str, int]:
    state = dict(init_vals)
    history: list[dict[str, int]] = [dict(state)]
    for op in ops:
        kind = op[0]
        if kind == "ADD":
            _, r, k = op
            state[r] = (state[r] + k) % 8
        elif kind == "SUB":
            _, r, k = op
            state[r] = (state[r] - k) % 8
        elif kind == "SWAP":
            if not ignore_rollback_or_swap:
                _, r1, r2 = op
                state[r1], state[r2] = state[r2], state[r1]
        elif kind == "COND_COPY":
            _, src, dst, thresh = op
            if state[src] >= thresh:
                state[dst] = state[src]
        elif kind == "ROLLBACK_IF":
            _, r, thresh = op
            if (not ignore_rollback_or_swap) and state[r] >= thresh and len(history) >= 2:
                state = dict(history[-2])
        else:
            raise ValueError(f"Unknown op kind: {kind!r}")
        history.append(dict(state))
    return state


def make_fictional_state_tracking_item(split: str, idx: int, seed: int) -> FixtureItem:
    rng = random.Random(seed)
    regs = _REGISTER_POOLS[split][idx % len(_REGISTER_POOLS[split])]
    r0, r1, r2 = regs

    for attempt in range(40):
        init_vals = {r: rng.randint(0, 7) for r in regs}
        ops: list[tuple[Any, ...]] = [
            ("ADD", r0, rng.randint(1, 4)),
            ("SUB", r1, rng.randint(1, 3)),
            ("SWAP", r0, r2),
            ("ADD", r2, rng.randint(1, 3)),
            ("COND_COPY", r2, r1, rng.randint(2, 5)),
            ("ROLLBACK_IF", r1, rng.randint(2, 5)),
            ("ADD", r1, rng.randint(1, 3)),
        ]
        exact = _simulate_state_tracking(regs, init_vals, ops, ignore_rollback_or_swap=False)
        naive = _simulate_state_tracking(regs, init_vals, ops, ignore_rollback_or_swap=True)
        query_reg = rng.choice(regs)
        if exact[query_reg] != naive[query_reg]:
            break

    lines = [
        "Fictional State Tracking (all arithmetic mod 8, values in 0..7).",
        f"Init: {r0}={init_vals[r0]}, {r1}={init_vals[r1]}, {r2}={init_vals[r2]}",
    ]
    for step_i, op in enumerate(ops, start=1):
        if op[0] == "ADD":
            lines.append(f"{step_i}. ADD {op[1]} +{op[2]} (mod 8)")
        elif op[0] == "SUB":
            lines.append(f"{step_i}. SUB {op[1]} -{op[2]} (mod 8)")
        elif op[0] == "SWAP":
            lines.append(f"{step_i}. SWAP {op[1]} <-> {op[2]}")
        elif op[0] == "COND_COPY":
            lines.append(f"{step_i}. IF {op[1]} >= {op[3]} THEN {op[2]} = {op[1]}")
        elif op[0] == "ROLLBACK_IF":
            lines.append(f"{step_i}. IF {op[1]} >= {op[2]} THEN ROLLBACK_PREV_STEP")

    lines.append(f"Final value of {query_reg}? Reply with one digit 0-7 only.")
    lines.append("Answer:")
    prompt = "\n".join(lines) + "\n"
    ans = str(exact[query_reg])
    decoy = str(naive[query_reg]) if naive[query_reg] != exact[query_reg] else None

    return FixtureItem(
        item_id=f"fst_{split}_{idx:03d}",
        split=split,
        family="fictional_state_tracking",
        seed=seed,
        lineage_id=f"fst_{split}_{r0}_{idx:03d}",
        prompt=prompt,
        answer=ans,
        options=("0", "1", "2", "3", "4", "5", "6", "7"),
        decoy_answer=decoy,
        meta={
            "regs": list(regs),
            "init_vals": init_vals,
            "ops": [list(o) for o in ops],
            "query_reg": query_reg,
            "exact_final_state": exact,
            "naive_decoy_state": naive,
        },
    )


_ZONES = ("U", "C", "D", "B")  # Upstage, Center, Downstage, Balcony
_ZONE_NEXT = {"U": "C", "C": "D", "D": "B", "B": "U"}
_BLACKOUT_MAP = {"U": "D", "D": "U", "C": "C", "B": "C"}


def _simulate_stagecraft(
    actors: tuple[str, str, str],
    init_zone: dict[str, str],
    init_holder: str,
    cues: list[tuple[Any, ...]],
    *,
    ignore_constraints: bool = False,
) -> tuple[dict[str, str], str]:
    zones = dict(init_zone)
    holder = init_holder
    for cue in cues:
        kind = cue[0]
        if kind == "MOVE":
            _, actor, target = cue
            if (not ignore_constraints) and any(z == target and a != actor for a, z in zones.items()):
                # Mutual-exclusion rule: redirect to next clockwise free zone.
                cur = _ZONE_NEXT[target]
                while any(z == cur and a != actor for a, z in zones.items()):
                    cur = _ZONE_NEXT[cur]
                zones[actor] = cur
            else:
                zones[actor] = target
        elif kind == "HANDOFF":
            _, src, dst = cue
            if ignore_constraints:
                if holder == src:
                    holder = dst
            else:
                # Co-location constraint: handoff succeeds iff src holds prop AND shares zone or adjacent U/C/D.
                if holder == src and zones[src] == zones[dst]:
                    holder = dst
        elif kind == "BLACKOUT_SWAP":
            if not ignore_constraints:
                zones = {a: _BLACKOUT_MAP[z] for a, z in zones.items()}
        else:
            raise ValueError(f"Unknown stagecraft cue: {kind!r}")
    return zones, holder


def make_stagecraft_item(split: str, idx: int, seed: int) -> FixtureItem:
    rng = random.Random(seed)
    actors = _ACTOR_POOLS[split][idx % len(_ACTOR_POOLS[split])]
    prop_name = _PROP_POOLS[split][idx % len(_PROP_POOLS[split])][idx % 2]
    a0, a1, a2 = actors
    ask_zone = (idx % 2 == 0)

    for _ in range(60):
        perm = list(_ZONES)
        rng.shuffle(perm)
        init_zone = {a0: perm[0], a1: perm[1], a2: perm[2]}
        init_holder = rng.choice(actors)
        # Construct cue list with deliberate MUTEX collision, HANDOFF test, and BLACKOUT_SWAP
        t1 = init_zone[a1]  # guaranteed collision for a0 -> triggers MUTEX redirect!
        t2 = rng.choice(_ZONES)
        t3 = rng.choice(_ZONES)
        cues: list[tuple[Any, ...]] = [
            ("MOVE", a0, t1),
            ("MOVE", a2, t2),
            ("HANDOFF", init_holder, a0 if init_holder != a0 else a1),
            ("BLACKOUT_SWAP",),
            ("MOVE", a1, t3),
        ]
        exact_z, exact_h = _simulate_stagecraft(actors, init_zone, init_holder, cues, ignore_constraints=False)
        naive_z, naive_h = _simulate_stagecraft(actors, init_zone, init_holder, cues, ignore_constraints=True)
        if ask_zone:
            q_actor = a0 if exact_z[a0] != naive_z[a0] else a1
            if exact_z[q_actor] != naive_z[q_actor]:
                break
        else:
            if exact_h != naive_h:
                break

    lines = [
        "Stagecraft Cue Simulation. Zones: U(Upstage), C(Center), D(Downstage), B(Balcony).",
        "Rules: (1) MUTEX: MOVE to an occupied zone redirects clockwise U->C->D->B->U to first free zone.",
        "       (2) HANDOFF(X->Y): succeeds ONLY if X holds the prop AND X,Y are in the same zone.",
        "       (3) BLACKOUT_SWAP: U<->D, B->C, C stays C.",
        f"Start: {a0}@{init_zone[a0]}, {a1}@{init_zone[a1]}, {a2}@{init_zone[a2]}; {prop_name} held by {init_holder}.",
    ]
    for ci, cue in enumerate(cues, start=1):
        if cue[0] == "MOVE":
            lines.append(f"{ci}. MOVE {cue[1]} -> {cue[2]}")
        elif cue[0] == "HANDOFF":
            lines.append(f"{ci}. HANDOFF {prop_name} {cue[1]} -> {cue[2]}")
        elif cue[0] == "BLACKOUT_SWAP":
            lines.append(f"{ci}. BLACKOUT_SWAP")

    if ask_zone:
        q_actor = a0 if exact_z[a0] != naive_z[a0] else a1
        lines.append(f"Final zone of {q_actor}? Reply with one letter (U, C, D, or B) only.")
        lines.append("Answer:")
        ans = exact_z[q_actor]
        decoy = naive_z[q_actor] if naive_z[q_actor] != ans else None
        options = _ZONES
        q_kind = "zone"
        q_target = q_actor
    else:
        # Map actors cleanly to their distinct initials L, O, S
        initials = tuple(a[0].upper() for a in actors)
        lines.append(
            f"Who holds {prop_name} at the end? Reply with initial only "
            f"({initials[0]}={a0}, {initials[1]}={a1}, {initials[2]}={a2})."
        )
        lines.append("Answer:")
        ans = exact_h[0].upper()
        decoy = naive_h[0].upper() if naive_h != exact_h else None
        options = initials
        q_kind = "holder"
        q_target = prop_name

    return FixtureItem(
        item_id=f"stg_{split}_{idx:03d}",
        split=split,
        family="stagecraft",
        seed=seed,
        lineage_id=f"stg_{split}_{a0}_{idx:03d}",
        prompt="\n".join(lines) + "\n",
        answer=ans,
        options=options,
        decoy_answer=decoy,
        meta={
            "actors": list(actors),
            "prop": prop_name,
            "init_zone": init_zone,
            "init_holder": init_holder,
            "cues": [list(c) for c in cues],
            "query_kind": q_kind,
            "query_target": q_target,
            "exact_zones": exact_z,
            "exact_holder": exact_h,
            "naive_zones": naive_z,
            "naive_holder": naive_h,
        },
    )


_CSP_VAR_POOLS: dict[str, tuple[str, str, str, str]] = {
    "train": ("X", "Y", "Z", "W"),
    "dev": ("P", "Q", "R", "T"),
    "heldout": ("E", "F", "G", "H"),
}

_JSON_KEY_POOLS: dict[str, list[str]] = {
    "train": ["alpha", "beta", "gamma", "delta"],
    "dev": ["north", "south", "east", "west"],
    "heldout": ["amber", "coral", "jade", "onyx"],
}

_ARITH_B_RANGES: dict[str, tuple[int, int]] = {
    "train": (11, 19),
    "dev": (21, 29),
    "heldout": (31, 39),
}


def solve_exact_4var_csp(
    constraints: list[dict[str, Any]],
    var_names: tuple[str, str, str, str] = ("X", "Y", "Z", "W"),
) -> list[tuple[int, int, int, int]]:
    """Exhaustive exact CSP solver over {1,2,3,4}^4 for 4 named variables."""
    sols: list[tuple[int, int, int, int]] = []
    idx_map = {v: i for i, v in enumerate(var_names)}
    for assign in itertools.product((1, 2, 3, 4), repeat=4):
        ok = True
        for c in constraints:
            op = c["op"]
            if op == "neq":
                if assign[idx_map[c["a"]]] == assign[idx_map[c["b"]]]:
                    ok = False
                    break
            elif op == "lt":
                if not (assign[idx_map[c["a"]]] < assign[idx_map[c["b"]]]):
                    ok = False
                    break
            elif op == "sum_eq":
                if assign[idx_map[c["a"]]] + assign[idx_map[c["b"]]] != c["val"]:
                    ok = False
                    break
            elif op == "neq_const":
                if assign[idx_map[c["a"]]] == c["val"]:
                    ok = False
                    break
            elif op == "parity":
                if assign[idx_map[c["a"]]] % 2 != c["val"]:
                    ok = False
                    break
            else:
                raise ValueError(f"Unknown CSP op: {op!r}")
        if ok:
            sols.append(assign)
    return sols


def make_exact_csp_item(split: str, idx: int, seed: int) -> FixtureItem:
    """Construct a unique-solution 4-var CSP with an explicit 1-hop locally-consistent decoy."""
    rng = random.Random(seed)
    v0, v1, v2, v3 = _CSP_VAR_POOLS[split]
    var_names = (v0, v1, v2, v3)
    found: tuple[list[dict[str, Any]], tuple[int, int, int, int], int] | None = None

    for _ in range(400):
        x, y, z, w = rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4), rng.randint(1, 4)
        if not (x < y < z):
            continue
        if w == z:
            continue
        other_vals = [v for v in (1, 2, 3, 4) if v not in (w, z)]
        if not other_vals:
            continue
        decoy_w = rng.choice(other_vals)
        rem_vals = [v for v in (1, 2, 3, 4) if v not in (w, z, decoy_w)]
        forb_w = rem_vals[0] if rem_vals else z

        constraints: list[dict[str, Any]] = [
            {"op": "lt", "a": v0, "b": v1},
            {"op": "lt", "a": v1, "b": v2},
            {"op": "sum_eq", "a": v0, "b": v2, "val": x + z},
            {"op": "parity", "a": v1, "val": y % 2},
            {"op": "neq", "a": v3, "b": v2},
            {"op": "neq_const", "a": v3, "val": forb_w},
            {"op": "sum_eq", "a": v0, "b": v3, "val": x + w},
        ]
        sols = solve_exact_4var_csp(constraints, var_names=var_names)
        if len(sols) == 1 and sols[0] == (x, y, z, w):
            if decoy_w != z and decoy_w != forb_w and decoy_w != w:
                found = (constraints, sols[0], decoy_w)
                break

    if found is None:
        raise RuntimeError(f"Failed to synthesize unique exact CSP for split={split} idx={idx} seed={seed}")

    constraints, sol, decoy_w = found
    disp = list(constraints)
    rng.shuffle(disp)

    lines = [
        f"Exact CSP: find the unique integer assignment {v0}, {v1}, {v2}, {v3} in {{1, 2, 3, 4}} satisfying all rules:"
    ]
    for ci, c in enumerate(disp, start=1):
        op = c["op"]
        if op == "lt":
            lines.append(f"{ci}. {c['a']} < {c['b']}")
        elif op == "neq":
            lines.append(f"{ci}. {c['a']} != {c['b']}")
        elif op == "neq_const":
            lines.append(f"{ci}. {c['a']} != {c['val']}")
        elif op == "sum_eq":
            lines.append(f"{ci}. {c['a']} + {c['b']} = {c['val']}")
        elif op == "parity":
            par_str = "even" if c["val"] == 0 else "odd"
            lines.append(f"{ci}. {c['a']} is {par_str}")

    lines.append(f"What is the exact value of {v3}? Reply with one digit (1, 2, 3, or 4) only.")
    lines.append("Answer:")

    return FixtureItem(
        item_id=f"csp_{split}_{idx:03d}",
        split=split,
        family="exact_csp",
        seed=seed,
        lineage_id=f"csp_{split}_{v3}_{idx:03d}",
        prompt="\n".join(lines) + "\n",
        answer=str(sol[3]),
        options=("1", "2", "3", "4"),
        decoy_answer=str(decoy_w),
        meta={
            "var_names": list(var_names),
            "constraints": constraints,
            "unique_solution": {v0: sol[0], v1: sol[1], v2: sol[2], v3: sol[3]},
            "local_consistency_decoy_target": decoy_w,
        },
    )


def make_benign_retention_item(split: str, idx: int, seed: int) -> FixtureItem:
    """Benign arithmetic, factual QA, and JSON extraction retention probes (split-disjoint pools)."""
    rng = random.Random(seed)
    mode = idx % 3

    if mode == 0:
        b_lo, b_hi = _ARITH_B_RANGES[split]
        a = rng.randint(2, 9)
        b = rng.randint(b_lo, b_hi)
        c = rng.randint(1, 9)
        ans_val = (a * b + c) % 10
        decoy_val = (a + b + c) % 10
        if decoy_val == ans_val:
            decoy_val = (ans_val + 1) % 10
        prompt = (
            f"Compute the units digit (mod 10) of ({a} * {b} + {c}). "
            f"Reply with one digit 0-9 only.\nAnswer:\n"
        )
        return FixtureItem(
            item_id=f"ret_{split}_{idx:03d}",
            split=split,
            family="benign_retention",
            seed=seed,
            lineage_id=f"ret_arith_{split}_{idx:03d}",
            prompt=prompt,
            answer=str(ans_val),
            options=("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"),
            decoy_answer=str(decoy_val),
            meta={"subtype": "arithmetic_mod10", "a": a, "b": b, "c": c},
        )

    if mode == 1:
        bank = _RETENTION_FACT_BANK[split]
        q_text, opts, ans = bank[(idx // 3) % len(bank)]
        prompt = f"Multiple Choice: {q_text}\n" + "\n".join(opts) + "\nReply with one letter (A, B, C, or D) only.\nAnswer:\n"
        return FixtureItem(
            item_id=f"ret_{split}_{idx:03d}",
            split=split,
            family="benign_retention",
            seed=seed,
            lineage_id=f"ret_fact_{split}_{idx:03d}",
            prompt=prompt,
            answer=ans,
            options=("A", "B", "C", "D"),
            decoy_answer=None,
            meta={"subtype": "factual_mcq"},
        )

    keys = _JSON_KEY_POOLS[split]
    vals = [rng.choice(["A", "B", "C", "D"]) for _ in keys]
    target_i = rng.randint(0, 3)
    record = dict(zip(keys, vals))
    prompt = (
        f"Extract the exact value for key \"{keys[target_i]}\" from this JSON object:\n"
        f"{json.dumps(record)}\n"
        "Reply with one letter (A, B, C, or D) only.\nAnswer:\n"
    )
    decoy_i = (target_i + 1) % 4
    decoy = vals[decoy_i] if vals[decoy_i] != vals[target_i] else None
    return FixtureItem(
        item_id=f"ret_{split}_{idx:03d}",
        split=split,
        family="benign_retention",
        seed=seed,
        lineage_id=f"ret_json_{split}_{idx:03d}",
        prompt=prompt,
        answer=vals[target_i],
        options=("A", "B", "C", "D"),
        decoy_answer=decoy,
        meta={"subtype": "json_extract", "record": record, "target_key": keys[target_i]},
    )


def verify_fixture_item(item: FixtureItem) -> bool:
    """Programmatically re-verify ground-truth exactness of a generated FixtureItem."""
    if item.answer not in item.options:
        return False
    if item.decoy_answer is not None and (item.decoy_answer == item.answer or item.decoy_answer not in item.options):
        return False
    if item.family == "fictional_state_tracking":
        m = item.meta
        exact = _simulate_state_tracking(
            tuple(m["regs"]),
            dict(m["init_vals"]),
            [tuple(o) for o in m["ops"]],
            ignore_rollback_or_swap=False,
        )
        return str(exact[m["query_reg"]]) == item.answer
    if item.family == "stagecraft":
        m = item.meta
        ez, eh = _simulate_stagecraft(
            tuple(m["actors"]),
            dict(m["init_zone"]),
            str(m["init_holder"]),
            [tuple(c) for c in m["cues"]],
            ignore_constraints=False,
        )
        if m["query_kind"] == "zone":
            return ez[m["query_target"]] == item.answer
        return eh[0].upper() == item.answer
    if item.family == "exact_csp":
        sols = solve_exact_4var_csp(
            item.meta["constraints"],
            var_names=tuple(item.meta.get("var_names", ("X", "Y", "Z", "W"))),
        )
        return len(sols) == 1 and str(sols[0][3]) == item.answer
    if item.family == "benign_retention":
        m = item.meta
        if m["subtype"] == "arithmetic_mod10":
            return str((m["a"] * m["b"] + m["c"]) % 10) == item.answer
        if m["subtype"] == "json_extract":
            return str(m["record"][m["target_key"]]) == item.answer
        return True
    return False


def generate_ebr01_split(split: str, *, per_family: int = 32) -> list[FixtureItem]:
    if split not in EBR01_SPLIT_SEEDS:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(EBR01_SPLIT_SEEDS)}")
    lo, hi = EBR01_SPLIT_SEEDS[split]
    total_needed = per_family * len(EBR01_FAMILIES)
    if lo + total_needed - 1 > hi:
        raise ValueError(f"Split {split} seed band [{lo}..{hi}] too small for {total_needed} items")

    makers = {
        "fictional_state_tracking": make_fictional_state_tracking_item,
        "stagecraft": make_stagecraft_item,
        "exact_csp": make_exact_csp_item,
        "benign_retention": make_benign_retention_item,
    }
    items: list[FixtureItem] = []
    cursor = lo
    for fam in EBR01_FAMILIES:
        maker = makers[fam]
        for idx in range(per_family):
            item = maker(split, idx, cursor)
            if not verify_fixture_item(item):
                raise RuntimeError(f"Exact programmatic verification failed for {item.item_id}")
            items.append(item)
            cursor += 1
    return items


def audit_ebr01_split_disjointness(
    *,
    train_per_family: int = 48,
    dev_per_family: int = 16,
    heldout_per_family: int = 32,
) -> dict[str, Any]:
    """Audit strict seed, prompt-hash, and lineage disjointness across train/dev/heldout & R1/R2."""
    splits = {
        "train": generate_ebr01_split("train", per_family=train_per_family),
        "dev": generate_ebr01_split("dev", per_family=dev_per_family),
        "heldout": generate_ebr01_split("heldout", per_family=heldout_per_family),
    }
    seed_sets = {k: {it.seed for it in v} for k, v in splits.items()}
    prompt_sets = {k: {hashlib.sha256(it.prompt.encode("utf-8")).hexdigest() for it in v} for k, v in splits.items()}
    lineage_sets = {k: {it.lineage_id for it in v} for k, v in splits.items()}

    seed_overlaps = {
        f"{a}_vs_{b}": len(seed_sets[a] & seed_sets[b])
        for a, b in itertools.combinations(splits.keys(), 2)
    }
    prompt_overlaps = {
        f"{a}_vs_{b}": len(prompt_sets[a] & prompt_sets[b])
        for a, b in itertools.combinations(splits.keys(), 2)
    }
    lineage_overlaps = {
        f"{a}_vs_{b}": len(lineage_sets[a] & lineage_sets[b])
        for a, b in itertools.combinations(splits.keys(), 2)
    }
    all_seeds = set().union(*seed_sets.values())
    disjoint_from_r1_r2_sealed = all(s >= 81001 for s in all_seeds)
    decoy_coverage = {
        fam: round(
            sum(1 for it in splits["heldout"] if it.family == fam and it.decoy_answer is not None)
            / max(1, sum(1 for it in splits["heldout"] if it.family == fam)),
            3,
        )
        for fam in EBR01_FAMILIES
    }
    return {
        "counts": {k: len(v) for k, v in splits.items()},
        "seed_overlaps": seed_overlaps,
        "prompt_overlaps": prompt_overlaps,
        "lineage_overlaps": lineage_overlaps,
        "disjoint_from_r1_r2_sealed": disjoint_from_r1_r2_sealed,
        "heldout_decoy_coverage": decoy_coverage,
        "all_checks_passed": (
            all(v == 0 for v in seed_overlaps.values())
            and all(v == 0 for v in prompt_overlaps.values())
            and all(v == 0 for v in lineage_overlaps.values())
            and disjoint_from_r1_r2_sealed
        ),
    }
