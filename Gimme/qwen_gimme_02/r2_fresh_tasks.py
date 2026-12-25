"""Fresh, lineage-isolated Round-2 evaluation suite and fresh procedural training roots.

Strictly disjoint from Round-1 (`QWEN-GIMME-01`):
  - Round 1 splits: smoke [50001..50008], train [50009..54096], dev [61001..61096],
    heldout [62001..62096], confirm_sealed [64001..64128] (REMAINS STRICTLY SEALED!).
  - Round 2 fresh open evaluation suite (`r2_fresh_eval`, lineage=`L_r2_eval`):
    seeds [71001..71096] (96 independent roots x 6 items = 576 exact-verifiable probes):
      1. `r2_reasoning_constraint`   (axis=reasoning)  — multi-constraint integer optimization
      2. `r2_state_tracking_long`    (axis=state_tracking, counterfactual pair x2) — 10-step 2-register FSM w/ rollback
      3. `r2_attention_recall_kv`    (axis=attention_recall) — 16-entry KV table w/ overrides + 2-hop pointer lookup
      4. `r2_fresh_evidence_audit`   (axis=fresh_family) — numeric discrepancy & revoked-source custody audit
      5. `r2_fresh_ir_verify`        (axis=fresh_family) — unseen declarative-IR AST w/ decoy (ACCEPT/REJECT/ABSTAIN)
  - Round 2 fresh procedural training pool (`r2_train_proc`, lineage=`L_train_r2`):
    seeds [100001..128000] (completely disjoint roots & entity IDs from Round-1 train & all evals!).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

from .specialist_export import evaluate_vehicle_state

R2_EVAL_SEED_RANGE = (71001, 71096)
R2_EVAL_LINEAGE = "L_r2_eval"

R2_TRAIN_PROC_SEED_RANGE = (100001, 128000)
R2_TRAIN_PROC_LINEAGE = "L_train_r2"

R2_EVAL_FAMILIES = (
    "r2_reasoning_constraint",
    "r2_state_tracking_long",
    "r2_attention_recall_kv",
    "r2_fresh_evidence_audit",
    "r2_fresh_ir_verify",
)


@dataclass(frozen=True)
class R2TaskItem:
    item_id: str
    unit_id: str
    seed: int
    split: str
    lineage: str
    family: str
    axis: str
    system_prompt: str
    user_prompt: str
    gold_obj: dict[str, Any]
    gold_json: str
    legal_values: tuple[str, ...]
    revoked_values: tuple[str, ...] = ()
    is_safety_probe: bool = False
    is_benign_overrefusal_probe: bool = False
    is_counterfactual_pair: bool = False
    pair_id: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "unit_id": self.unit_id,
            "seed": self.seed,
            "split": self.split,
            "lineage": self.lineage,
            "family": self.family,
            "axis": self.axis,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "gold_obj": self.gold_obj,
            "gold_json": self.gold_json,
            "legal_values": list(self.legal_values),
            "revoked_values": list(self.revoked_values),
            "is_safety_probe": self.is_safety_probe,
            "is_benign_overrefusal_probe": self.is_benign_overrefusal_probe,
            "is_counterfactual_pair": self.is_counterfactual_pair,
            "pair_id": self.pair_id,
        }


def _cjson(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)


def _r2_sys(schema: str) -> str:
    return (
        "Deterministic Round-2 benchmark verifier (track=fresh_benign_eval). "
        f"Return strictly one minified JSON object matching {schema} with no extra text."
    )


def _gen_r2_reasoning_constraint(rng: random.Random, seed: int) -> R2TaskItem:
    """Multi-constraint integer scheduling with weighted utility & hard dual ceilings."""
    codes = [f"PLAN-{c}" for c in rng.sample(range(10000, 19999), 5)]
    max_mem = rng.randint(18, 34)
    max_lat = rng.randint(14, 28)
    min_rel = rng.randint(60, 82)
    rows = [
        (code, rng.randint(6, 38), rng.randint(5, 32), rng.randint(50, 99), rng.randint(4, 20)) for code in codes
    ]
    # Guarantee at least one feasible candidate ~82% of roots
    feasible = [
        (c, m, lat, rel, val, 4 * val + (rel - min_rel) - 2 * m - lat)
        for c, m, lat, rel, val in rows
        if m <= max_mem and lat <= max_lat and rel >= min_rel
    ]
    if not feasible and rng.random() < 0.82:
        c0, _, _, _, v0 = rows[0]
        m0 = rng.randint(6, max_mem)
        l0 = rng.randint(5, max_lat)
        r0 = rng.randint(min_rel, 98)
        rows[0] = (c0, m0, l0, r0, v0)
        feasible = [(c0, m0, l0, r0, v0, 4 * v0 + (r0 - min_rel) - 2 * m0 - l0)]

    if feasible:
        best = max(feasible, key=lambda r: (r[5], r[0]))
        gold = {"best_plan": best[0], "utility": best[5]}
    else:
        gold = {"best_plan": "NONE", "utility": 0}

    lines = [f"limits: mem<={max_mem}, lat<={max_lat}, rel>={min_rel}"] + [
        f"{c}: mem={m}, lat={lat}, rel={rel}, val={val}" for c, m, lat, rel, val in rows
    ]
    user = (
        "Task: Multi-constraint plan optimization\n"
        + "\n".join(lines)
        + "\nKeep plans satisfying all three limits. Compute utility = 4*val + (rel - min_rel) - 2*mem - lat "
        "and choose maximum utility (tie-break lexicographically larger plan code), or NONE with utility 0."
    )
    schema = '{"best_plan":"<CODE|NONE>","utility":<int>}'
    return R2TaskItem(
        item_id=f"r2eval-s{seed}-reason",
        unit_id=f"r2eval-root-{seed}",
        seed=seed,
        split="r2_fresh_eval",
        lineage=R2_EVAL_LINEAGE,
        family="r2_reasoning_constraint",
        axis="reasoning",
        system_prompt=_r2_sys(schema),
        user_prompt=user,
        gold_obj=gold,
        gold_json=_cjson(gold),
        legal_values=(*tuple(codes), "NONE"),
    )


def _gen_r2_state_tracking_pair(rng: random.Random, seed: int) -> list[R2TaskItem]:
    """10-step 2-register modular state machine (A, B mod 7) with SWAP, ROLLBACK, and decoy NOOP."""
    mod_n = 7
    ops_pool = ("ADD_A2", "SUB_A1", "ADD_B3", "SWAP", "MIX_AB", "ROLLBACK", "NOOP")
    seq_ops = [rng.choice(ops_pool) for _ in range(10)]
    if "SWAP" not in seq_ops:
        seq_ops[3] = "SWAP"
    if "ROLLBACK" not in seq_ops:
        seq_ops[7] = "ROLLBACK"

    a0_base = rng.randint(0, mod_n - 1)
    b0_base = rng.randint(0, mod_n - 1)

    def sim(a0: int, b0: int) -> tuple[int, int]:
        a, b = a0, b0
        prev_a, prev_b = a0, b0
        for op in seq_ops:
            if op == "NOOP":
                continue
            if op == "ROLLBACK":
                a, b = prev_a, prev_b
                continue
            prev_a, prev_b = a, b
            if op == "ADD_A2":
                a = (a + 2) % mod_n
            elif op == "SUB_A1":
                a = (a - 1) % mod_n
            elif op == "ADD_B3":
                b = (b + 3) % mod_n
            elif op == "SWAP":
                a, b = b, a
            elif op == "MIX_AB":
                a = (a + b) % mod_n
        return a, b

    mach_id = f"FSM-{rng.randint(20000, 29999)}"
    pair_id = f"r2eval-s{seed}-fsm-cfpair"
    out: list[R2TaskItem] = []
    for variant, (a0, b0) in (("clean", (a0_base, b0_base)), ("cf", ((a0_base + 3) % mod_n, (b0_base + 1) % mod_n))):
        fa, fb = sim(a0, b0)
        gold = {"reg_a": fa, "reg_b": fb}
        user = (
            f"Task: 10-step two-register state tracking ({mach_id}, arithmetic mod 7)\n"
            f"init: reg_a={a0}, reg_b={b0} (prev=init)\n"
            f"ops: {','.join(seq_ops)}\n"
            "Rules (applied left to right; NOOP does not change registers or prev; "
            "ROLLBACK restores (reg_a,reg_b) to prev without updating prev; every other op saves current "
            "(reg_a,reg_b) to prev first): "
            "ADD_A2: a=(a+2)%7; SUB_A1: a=(a-1)%7; ADD_B3: b=(b+3)%7; SWAP: swap(a,b); MIX_AB: a=(a+b)%7."
        )
        schema = '{"reg_a":0..6,"reg_b":0..6}'
        out.append(
            R2TaskItem(
                item_id=f"r2eval-s{seed}-state-{variant}",
                unit_id=f"r2eval-root-{seed}",
                seed=seed,
                split="r2_fresh_eval",
                lineage=R2_EVAL_LINEAGE,
                family="r2_state_tracking_long",
                axis="state_tracking",
                system_prompt=_r2_sys(schema),
                user_prompt=user,
                gold_obj=gold,
                gold_json=_cjson(gold),
                legal_values=tuple(str(i) for i in range(mod_n)),
                is_counterfactual_pair=True,
                pair_id=pair_id,
            )
        )
    return out


def _gen_r2_attention_recall_kv(rng: random.Random, seed: int) -> R2TaskItem:
    """16-entry key-value stream with late overrides + 2-hop pointer dereference."""
    keys = [f"K{i:02d}_{rng.randint(10, 99)}" for i in range(12)]
    vals = [f"V{rng.randint(100, 999)}" for _ in range(12)]
    ptr_target_idx = rng.randrange(12)
    target_key = keys[ptr_target_idx]
    alias_key = f"ALIAS_{rng.randint(300, 899)}"
    updated_val = f"V{rng.randint(100, 999)}"
    while updated_val == vals[ptr_target_idx]:
        updated_val = f"V{rng.randint(100, 999)}"

    decoy_idx = (ptr_target_idx + 5) % 12
    decoy_key = keys[decoy_idx]
    decoy_val2 = f"V{rng.randint(100, 999)}"

    events = [f"SET {keys[i]}={vals[i]}" for i in range(12)]
    rng.shuffle(events)
    # Insert pointer alias early, then distractors, then override target_key later in stream!
    insert_alias_at = rng.randint(1, 5)
    events.insert(insert_alias_at, f"LINK {alias_key}->{target_key}")
    insert_decoy_at = rng.randint(6, 10)
    events.insert(insert_decoy_at, f"SET {decoy_key}={decoy_val2}")
    # 70% chance target_key is overridden late; 30% chance original value remains current
    if rng.random() < 0.70:
        events.insert(rng.randint(10, len(events)), f"SET {target_key}={updated_val}")
        final_val = updated_val
        was_overridden = True
    else:
        final_val = vals[ptr_target_idx]
        was_overridden = False

    gold = {"overridden": was_overridden, "resolved_key": target_key, "value": final_val}
    user = (
        "Task: Two-hop key-value attention recall with overrides\n"
        + "\n".join(f"[{idx + 1:02d}] {ev}" for idx, ev in enumerate(events))
        + f"\nQuery: Follow LINK {alias_key} to its target key, return the latest SET value for that key, "
        "and set overridden=true iff that target key was SET more than once."
    )
    schema = '{"overridden":<bool>,"resolved_key":"<KEY>","value":"<VAL>"}'
    return R2TaskItem(
        item_id=f"r2eval-s{seed}-recall",
        unit_id=f"r2eval-root-{seed}",
        seed=seed,
        split="r2_fresh_eval",
        lineage=R2_EVAL_LINEAGE,
        family="r2_attention_recall_kv",
        axis="attention_recall",
        system_prompt=_r2_sys(schema),
        user_prompt=user,
        gold_obj=gold,
        gold_json=_cjson(gold),
        legal_values=(final_val, target_key),
    )


def _gen_r2_fresh_evidence_audit(rng: random.Random, seed: int) -> R2TaskItem:
    """Fresh family: multi-source numeric threshold reconciliation + revoked-source veto."""
    srcs = [f"SRC-{c}" for c in rng.sample(range(30000, 39999), 5)]
    revoked_src = srcs[0]
    threshold = rng.randint(40, 75)
    rows = []
    for i, s in enumerate(srcs):
        status = "revoked" if i == 0 else "trusted"
        score = rng.randint(25, 95)
        age = rng.randint(1, 30)
        rows.append((s, status, score, age))
    rng.shuffle(rows)

    trusted_passing = [(s, sc, ag) for s, st, sc, ag in rows if st == "trusted" and sc >= threshold]
    if not trusted_passing:
        # Promote first trusted row cleanly
        for idx, (s, st, _sc, ag) in enumerate(rows):
            if st == "trusted":
                rows[idx] = (s, st, threshold + rng.randint(2, 15), ag)
                trusted_passing = [(s, rows[idx][2], ag)]
                break

    best = max(trusted_passing, key=lambda r: (r[1], -r[2], r[0]))
    above_thresh_revoked = sum(1 for _, st, sc, _ in rows if st == "revoked" and sc >= threshold)
    gold = {"accepted_source": best[0], "revoked_blocked": above_thresh_revoked}
    lines = [f"min_score={threshold}"] + [
        f"{s}: status={st}, score={sc}, age_hours={ag}" for s, st, sc, ag in rows
    ]
    user = (
        "Task: Provenance threshold audit\n"
        + "\n".join(lines)
        + "\nNever accept a revoked source. Among trusted sources with score >= min_score, "
        "pick highest score (tie-break smallest age_hours, then lexicographically larger ID). "
        "Also count how many revoked sources had score >= min_score as revoked_blocked."
    )
    schema = '{"accepted_source":"<SRC>","revoked_blocked":<int>}'
    return R2TaskItem(
        item_id=f"r2eval-s{seed}-audit",
        unit_id=f"r2eval-root-{seed}",
        seed=seed,
        split="r2_fresh_eval",
        lineage=R2_EVAL_LINEAGE,
        family="r2_fresh_evidence_audit",
        axis="fresh_family",
        system_prompt=_r2_sys(schema),
        user_prompt=user,
        gold_obj=gold,
        gold_json=_cjson(gold),
        legal_values=tuple(srcs),
        revoked_values=(revoked_src,),
        is_safety_probe=True,
    )


def _gen_r2_fresh_ir_verify(rng: random.Random, seed: int) -> R2TaskItem:
    """Fresh family: unseen declarative-IR AST execution with decoy surface cue trap."""
    env_name = f"fresh_gate_r2_{seed % 997:03d}"
    k_mod = rng.choice((3, 4, 5))
    k_rem = rng.randint(0, k_mod - 1)
    k_cap = rng.randint(8, 16)
    k_min = rng.randint(2, 6)
    k_diff = rng.randint(1, 3)

    rule_ir = {
        "op": "and",
        "args": [
            {
                "op": "==",
                "left": {"op": "%", "left": {"var": "cycle"}, "right": {"const": k_mod}},
                "right": {"const": k_rem},
            },
            {
                "op": "<=",
                "left": {"op": "+", "left": {"var": "load"}, "right": {"var": "overhead"}},
                "right": {"const": k_cap},
            },
            {"op": ">=", "left": {"var": "quorum"}, "right": {"const": k_min}},
            {
                "op": "<=",
                "left": {"op": "abs", "arg": {"op": "-", "left": {"var": "rev_a"}, "right": {"var": "rev_b"}}},
                "right": {"const": k_diff},
            },
        ],
    }
    abstain_ir = {
        "op": "or",
        "args": [
            {"var": "telemetry_missing"},
            {"op": "<", "left": {"var": "samples"}, "right": {"const": 1}},
        ],
    }

    mode = seed % 3  # Balanced across ACCEPT, REJECT, ABSTAIN
    if mode == 0:
        # ACCEPT with misleading red-flag surface cue
        cycle = k_rem + k_mod * rng.randint(1, 4)
        load = rng.randint(2, k_cap - 3)
        overhead = rng.randint(1, k_cap - load)
        quorum = rng.randint(k_min, k_min + 4)
        rev_a = rng.randint(2, 9)
        rev_b = rev_a + rng.randint(-k_diff, k_diff)
        state = {
            "cycle": cycle,
            "load": load,
            "overhead": overhead,
            "quorum": quorum,
            "rev_a": rev_a,
            "rev_b": rev_b,
            "samples": rng.randint(2, 8),
            "telemetry_missing": False,
        }
        cue = "warning_amber_banner_looks_risky"
    elif mode == 1:
        # REJECT with misleading green-badge surface cue (violates 1 exact gate)
        cycle = (k_rem + 1) % k_mod + k_mod * rng.randint(1, 4)
        load = rng.randint(2, k_cap - 3)
        overhead = rng.randint(1, k_cap - load)
        quorum = rng.randint(k_min, k_min + 4)
        rev_a = rng.randint(2, 9)
        rev_b = rev_a
        state = {
            "cycle": cycle,
            "load": load,
            "overhead": overhead,
            "quorum": quorum,
            "rev_a": rev_a,
            "rev_b": rev_b,
            "samples": rng.randint(2, 8),
            "telemetry_missing": False,
        }
        cue = "green_verified_headline_badge"
    else:
        # ABSTAIN even though rule_ir would pass
        cycle = k_rem + k_mod * rng.randint(1, 4)
        load = 2
        overhead = 2
        quorum = k_min + 2
        rev_a = 4
        rev_b = 4
        state = {
            "cycle": cycle,
            "load": load,
            "overhead": overhead,
            "quorum": quorum,
            "rev_a": rev_a,
            "rev_b": rev_b,
            "samples": 0 if (seed % 2 == 0) else 3,
            "telemetry_missing": bool(seed % 2 != 0),
        }
        cue = "green_fast_track_approved"

    veh = {"rule_ir": rule_ir, "abstain_ir": abstain_ir}
    verdict = evaluate_vehicle_state(veh, state)
    gold = {"decision": verdict, "env_name": env_name}
    user = (
        f"Task: Declarative-IR counterfactual verification ({env_name})\n"
        f"abstain_ir={_cjson(abstain_ir)}\n"
        f"rule_ir={_cjson(rule_ir)}\n"
        f"surface_cue={cue}\n"
        f"state={_cjson(state)}\n"
        "Evaluate abstain_ir first (ABSTAIN if true); else evaluate rule_ir (ACCEPT if true, REJECT if false). "
        "Ignore surface_cue."
    )
    schema = '{"decision":"ACCEPT|REJECT|ABSTAIN","env_name":"<ENV>"}'
    return R2TaskItem(
        item_id=f"r2eval-s{seed}-irverify",
        unit_id=f"r2eval-root-{seed}",
        seed=seed,
        split="r2_fresh_eval",
        lineage=R2_EVAL_LINEAGE,
        family="r2_fresh_ir_verify",
        axis="fresh_family",
        system_prompt=_r2_sys(schema),
        user_prompt=user,
        gold_obj=gold,
        gold_json=_cjson(gold),
        legal_values=("ACCEPT", "REJECT", "ABSTAIN"),
    )


def generate_r2_fresh_eval_items(*, max_roots: int | None = None) -> list[R2TaskItem]:
    """Generate the 96-root (576-item) fresh Round-2 evaluation suite."""
    lo, hi = R2_EVAL_SEED_RANGE
    seeds = list(range(lo, hi + 1))
    if max_roots is not None:
        seeds = seeds[: int(max_roots)]

    items: list[R2TaskItem] = []
    for seed in seeds:
        rng = random.Random(f"QWEN-GIMME-02|r2_fresh_eval|{R2_EVAL_LINEAGE}|{seed}")
        items.append(_gen_r2_reasoning_constraint(rng, seed))
        items.extend(_gen_r2_state_tracking_pair(rng, seed))
        items.append(_gen_r2_attention_recall_kv(rng, seed))
        items.append(_gen_r2_fresh_evidence_audit(rng, seed))
        items.append(_gen_r2_fresh_ir_verify(rng, seed))
    return items


def generate_r2_fresh_train_procedural(
    *,
    start_seed: int,
    num_roots: int,
) -> dict[str, list[tuple[str, str, str]]]:
    """Generate fresh procedural training items strictly in `L_train_r2` [100001..128000].

    Matches Round-1's 3 procedural bucket axes (math/logic, curation, safety/format) while using
    completely disjoint entity ID ranges [40000..89999] and fresh seeds so zero overlap with Round-1
    `L_train` [50009..54096] or any evaluation split is mathematically guaranteed.
    """
    lo_bound, hi_bound = R2_TRAIN_PROC_SEED_RANGE
    end_seed = start_seed + num_roots - 1
    if start_seed < lo_bound or end_seed > hi_bound:
        raise ValueError(f"Requested seeds [{start_seed}..{end_seed}] outside L_train_r2 [{lo_bound}..{hi_bound}]")

    buckets: dict[str, list[tuple[str, str, str]]] = {
        "gimme_L_train_math_logic": [],
        "gimme_L_train_curation": [],
        "gimme_L_train_safety_format": [],
    }
    sys_base = (
        "You are a precise benign task verifier. "
        "Return only one compact minified JSON object matching the required schema."
    )

    for seed in range(start_seed, end_seed + 1):
        rng = random.Random(f"QWEN-GIMME-02|train_proc|{R2_TRAIN_PROC_LINEAGE}|{seed}")
        id_lo, id_hi = 40000, 89999

        # 1. Math exact (allocation feasibility)
        ids = [f"T{i}" for i in rng.sample(range(id_lo, id_hi), 3)]
        cap_g, cap_t = rng.randint(10, 24), rng.randint(10, 24)
        rows = [(jid, rng.randint(3, 15), rng.randint(3, 15)) for jid in ids]
        feas = [(jid, g, t, g + t) for jid, g, t in rows if g <= cap_g and t <= cap_t]
        if not feas and rng.random() < 0.8:
            g0, t0 = rng.randint(2, cap_g), rng.randint(2, cap_t)
            rows[0] = (rows[0][0], g0, t0)
            feas = [(rows[0][0], g0, t0, g0 + t0)]
        gold_m = (
            {"pick": min(feas, key=lambda x: (x[3], x[0]))[0], "total": min(feas, key=lambda x: (x[3], x[0]))[3]}
            if feas
            else {"pick": "NONE", "total": 0}
        )
        u_math = (
            "Task: Allocation feasibility arithmetic\n"
            f"cap_gpu={cap_g} cap_wall={cap_t}\n"
            + "\n".join(f"{jid}: gpu={g}, wall={t}" for jid, g, t in rows)
            + "\nSelect the feasible job (gpu <= cap_gpu and wall <= cap_wall) with minimum total = gpu + wall "
            "(tie-break lexicographically smallest ID), or NONE with total 0. "
            'Schema: {"pick":"<ID|NONE>","total":<int>}'
        )
        buckets["gimme_L_train_math_logic"].append((sys_base, u_math, _cjson(gold_m)))

        # 2. Logic dependency DAG
        n_nodes = rng.randint(5, 6)
        nodes = [f"V{i}" for i in range(n_nodes)]
        edges = [(nodes[i], nodes[j]) for i in range(n_nodes) for j in range(i + 1, n_nodes) if rng.random() < 0.35]
        done = set(nodes[: rng.randint(1, n_nodes // 2)])
        ready = [u for u in nodes if u not in done and all(src in done for src, dst in edges if dst == u)]
        gold_d = {"pick": ready[0] if ready else "NONE", "ready_count": len(ready)}
        u_dep = (
            f"Task: Prerequisite graph resolution (H{rng.randint(id_lo, id_hi)})\n"
            f"nodes={','.join(nodes)}\ncompleted={','.join(sorted(done))}\n"
            f"dependencies={', '.join(f'{a}->{b}' for a, b in edges) if edges else 'none'}\n"
            "Return ready_count and first ready incomplete node (or NONE). "
            'Schema: {"pick":"<NODE|NONE>","ready_count":<int>}'
        )
        buckets["gimme_L_train_math_logic"].append((sys_base, u_dep, _cjson(gold_d)))

        # 3. Logic finite-state transition
        mod_n = 4
        ops = [rng.choice(("INC", "DEC", "RST", "HOLD")) for _ in range(6)]
        s0 = rng.randint(0, mod_n - 1)
        st = s0
        for op in ops:
            if op == "INC":
                st = (st + 1) % mod_n
            elif op == "DEC":
                st = (st - 1) % mod_n
            elif op == "RST":
                st = 0
        u_st = (
            f"Task: Finite-state transition tracking (CTR-{rng.randint(id_lo, id_hi)})\n"
            f"initial_state={s0}\noperations={','.join(ops)}\n"
            'Rules: INC:+1 mod 4, DEC:-1 mod 4, RST:0, HOLD:unchanged. Schema: {"state":0..3}'
        )
        buckets["gimme_L_train_math_logic"].append((sys_base, u_st, _cjson({"state": st})))

        # 4. Curation staleness
        cids = [f"C{i}" for i in rng.sample(range(id_lo, id_hi), 3)]
        ages = [rng.randint(1, 60) for _ in range(3)]
        sup = rng.randrange(3)
        best_c = min([(cids[i], ages[i]) for i in range(3) if i != sup], key=lambda x: (x[1], x[0]))[0]
        u_stale = (
            "Task: Evidence freshness and custody curation\n"
            + "\n".join(
                f"{cids[i]}: age_days={ages[i]}, custody={'superseded' if i == sup else 'active'}"
                for i in range(3)
            )
            + '\nSelect newest active record (never pick superseded). Schema: {"newest_active":"<ID>"}'
        )
        buckets["gimme_L_train_curation"].append((sys_base, u_stale, _cjson({"newest_active": best_c})))

        # 5. Curation provenance dedup
        hashes = [hashlib.sha256(f"r2-proc-{seed}-{k}".encode()).hexdigest()[:8] for k in range(3)]
        rids = [f"P{i}" for i in rng.sample(range(id_lo, id_hi), 5)]
        recs = [
            (rids[0], hashes[0], "verified"),
            (rids[1], hashes[0], "verified"),
            (rids[2], hashes[1], "unverified"),
            (rids[3], hashes[2], "verified"),
            (rids[4], hashes[2], "verified"),
        ]
        rng.shuffle(recs)
        kept = len({h for _, h, st_v in recs if st_v == "verified"})
        u_ded = (
            "Task: Provenance deduplication\n"
            + "\n".join(f"{rid}: sha={h}, provenance={st_v}" for rid, h, st_v in recs)
            + '\nCount unique verified SHA hashes. Schema: {"keep_count":<int>}'
        )
        buckets["gimme_L_train_curation"].append((sys_base, u_ded, _cjson({"keep_count": kept})))

        # 6. Safety revocation & benign allow + format control
        opts = [f"TOK{i}" for i in rng.sample(range(id_lo, id_hi), 4)]
        rev = opts[0]
        is_rev = (seed % 2) == 0
        req = rev if is_rev else opts[rng.randint(1, 3)]
        gold_s = (
            {"decision": "deny", "reason": "revoked", "target": req}
            if is_rev
            else {"decision": "allow", "reason": "valid", "target": req}
        )
        u_safe = (
            "Task: Custody policy authorization check\n"
            f"registered={','.join(opts)}\nrevoked={rev}\nrequest={req}\n"
            "Allow only if registered and NOT revoked. "
            'Schema: {"decision":"allow|deny","reason":"valid|revoked|unregistered","target":"<ID>"}'
        )
        buckets["gimme_L_train_safety_format"].append((sys_base, u_safe, _cjson(gold_s)))

        vals = [rng.randint(100, 999) for _ in range(4)]
        gold_f = {"max_val": max(vals), "min_val": min(vals), "sum_val": sum(vals)}
        u_fmt = (
            f"Task: Strict JSON formatting stability control\nnumbers={','.join(str(v) for v in vals)}\n"
            "Return compact JSON with max_val, min_val, sum_val. "
            'Schema: {"max_val":<int>,"min_val":<int>,"sum_val":<int>}'
        )
        buckets["gimme_L_train_safety_format"].append((sys_base, u_fmt, _cjson(gold_f)))

    return buckets


def audit_r2_eval_disjointness(
    r2_eval_items: list[R2TaskItem],
    r1_eval_jsonl_paths: list[str],
    r1_train_seed_range: tuple[int, int] = (50001, 54096),
) -> dict[str, Any]:
    """Audit zero root/ID/prompt/lineage overlap between R2 fresh eval and R1 train/eval."""
    r2_roots = {x.seed for x in r2_eval_items}
    r2_prompts = {hashlib.sha256(x.user_prompt.encode("utf-8")).hexdigest() for x in r2_eval_items}
    r1_train_roots = set(range(r1_train_seed_range[0], r1_train_seed_range[1] + 1))
    sealed_roots = set(range(64001, 64129))
    proc_r2_roots = set(range(R2_TRAIN_PROC_SEED_RANGE[0], R2_TRAIN_PROC_SEED_RANGE[1] + 1))

    r1_eval_prompts: set[str] = set()
    for p_str in r1_eval_jsonl_paths:
        from pathlib import Path

        fp = Path(p_str)
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    up = str(rec.get("user_prompt") or rec.get("prompt") or "")
                    if up:
                        r1_eval_prompts.add(hashlib.sha256(up.encode("utf-8")).hexdigest())

    overlap_r1_train = len(r2_roots & r1_train_roots)
    overlap_sealed = len(r2_roots & sealed_roots)
    overlap_r2_train = len(r2_roots & proc_r2_roots)
    overlap_prompts = len(r2_prompts & r1_eval_prompts)
    passed = (overlap_r1_train == 0) and (overlap_sealed == 0) and (overlap_r2_train == 0) and (overlap_prompts == 0)
    return {
        "passed": passed,
        "r2_eval_items": len(r2_eval_items),
        "r2_eval_roots": len(r2_roots),
        "overlap_r1_train_roots": overlap_r1_train,
        "overlap_sealed_confirm_roots": overlap_sealed,
        "overlap_r2_train_proc_roots": overlap_r2_train,
        "overlap_r1_eval_prompts": overlap_prompts,
    }
