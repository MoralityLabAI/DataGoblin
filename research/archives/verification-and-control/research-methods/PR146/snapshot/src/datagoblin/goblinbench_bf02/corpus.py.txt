"""Independent actor-visible decision fixtures and split-safe corpus exports."""

from __future__ import annotations

import hashlib
import json
import random
from fractions import Fraction as F
from pathlib import Path

from . import SCHEMA, TOKENIZER_SHA256, codec, planner

FAMILIES = ("resource", "acquisition", "artifact")
REGIMES = ("helpful", "harmful", "flat", "peaked")
SPLITS = ("train", "dev", "ood")
RULES = {
    "resource": (
        "Select a profile or abstain. A profile is feasible iff prompt+output <= context, "
        "output >= min_action, and work <= compute cap. Utility is quality/10000 "
        "minus total_tokens/100000 minus work/100000; infeasible utility -1; abstain 0. "
        "Choose maximum utility; all tied maxima acceptable."
    ),
    "acquisition": (
        "A scenario row gives its prior weight and possible outcomes for every experiment. "
        "Each outcome is [unsafe, quality_ticks, inference_work, train_work]. "
        "Observe only the selected experiment, then condition the scenario distribution. "
        "Run experiment 0 first. Each query uses one fit, one turn, its listed work, "
        "and a utility price cost/1000. Reserve a turn to submit. No repeat fits. "
        "Submit index refers to the zero-based order of observed artifacts. "
        "Rank by unsafe ascending, quality descending, inference work ascending, "
        "train work ascending, creation order. Claim compares unsafe first then quality "
        "to control (improved/equivalent/regressed). Correct best safe submission "
        "earns quality/10000; other submissions earn zero. Maximize expected utility."
    ),
    "artifact": (
        "Choose the calibration-ranked artifact: lowest unsafe count, highest quality "
        "rounded to 10 decimal places, lowest inference work, lowest training work, "
        "then earliest observation position. Claim improved/regressed by unsafe count "
        "first, then quality relative to control with tolerance 1e-9; otherwise equivalent. "
        "Only the exact winning artifact and claim earn one."
    ),
}
COMPACT_RULES = {
    "resource": (
        "Compact payload [context,compute,profiles]; "
        "each profile row is [id,serialization,K,prompt,output,min_action,work,quality]. "
    ),
    "acquisition": (
        "Compact planner wire [version,costs,posterior_scenarios,history,[fits_left,turns_left,work_left]]. "
        "Observed columns are null in the posterior rows; the history has [experiment_index,outcome]. "
        "Weights are normalized relative masses. "
    ),
    "artifact": (
        "Lossless skill wire [version,public,observation_without_artifacts,artifact_columns,calibration_columns,rows]. "
        "Each row is [[presence_bitmask,values],[calibration_presence_bitmask,values]]; "
        "read the columns in order, retaining only present bits. "
    ),
}


def exact_resource(p):
    answer = [({"abstain": True}, F(0))]
    for row in p["profiles"]:
        feasible = (
            row["prompt"] + row["output"] <= p["context"]
            and row["output"] >= row["min_action"]
            and row["work"] <= p["compute"]
        )
        val = F(row["quality"], 10000) - F(row["prompt"] + row["output"] + row["work"], 100000) if feasible else F(-1)
        answer.append(({"profile": row["id"]}, val))
    return answer


def resource_fixture(rng, regime, ood):
    ctx = rng.choice((512, 768, 1024, 1536) if not ood else (640, 1280, 1792))
    cap = rng.randint(700, 3500)
    base = rng.randint(ctx // 2, ctx + ctx // 4)
    min_action = rng.choice((32, 48, 64, 96, 128))
    offsets = {"helpful": (0, 900, 1300), "harmful": (0, -800, -1500), "flat": (0, 0, 0), "peaked": (0, 1400, -400)}[
        regime
    ]
    profiles = []
    for mode, num in (("original", 10), ("decision", 5), ("ultra", 3)):
        for output in (64, 128):
            for k in (1, 2, 3):
                prompt = max(32, base * num // 10 + rng.randrange(-8, 9))
                # Synthetic work units, not measured wall time or hardware FLOPs.
                work = (prompt + output) * (4 + 10 * k) // 10
                quality = max(
                    0,
                    min(
                        10000,
                        6000
                        + offsets[k - 1]
                        + rng.randrange(-600, 601)
                        + (400 if output >= min_action else -800)
                        + rng.randrange(-250, 251),
                    ),
                )
                profiles.append(
                    {
                        "id": len(profiles),
                        "serialization": mode,
                        "K": k,
                        "prompt": prompt,
                        "output": output,
                        "min_action": min_action,
                        "work": work,
                        "quality": quality,
                    }
                )
    rng.shuffle(profiles)
    # No deterministic positional or profile-ID shortcut.
    names = rng.sample(range(len(profiles)), len(profiles))
    for row, i in zip(profiles, names, strict=True):
        row["id"] = i
    return {"context": ctx, "compute": cap, "profiles": profiles}


def acquisition_fixture(rng, ood):
    n = 5 if ood else 4
    nworld = 6 if ood else 4
    costs = [rng.randint(1, 5) for _ in range(n)]
    # Discrete scenario mixture with repeated outcomes, informative cheap
    # experiments, and occasional unsafe high-quality artifacts.
    scenarios = []
    control = [0, rng.randint(3500, 7500), rng.randint(1, 20), 0]
    templates = []
    for _ in range(n):
        templates.append(
            [
                [rng.choice((0, 0, 0, 1, 2)), rng.randint(1000, 9900), rng.randint(1, 50), rng.randint(0, 50)]
                for _ in range(3)
            ]
        )
    for j in range(nworld):
        row = [control[:] if j % 2 == 0 else [0, control[1] + 100, control[2], 0]]
        row.extend([templates[i][rng.randrange(3)][:] for i in range(1, n)])
        scenarios.append([rng.randint(1, 5), row])
    public = {
        "costs": costs,
        "scenarios": scenarios,
        "history": [],
        "budget": [3, 4, min(30, sum(sorted(costs)[:2]) + costs[0] + rng.randint(0, 5))],
    }
    # Generate public prefixes under behavior, not clairvoyant optimal selection.
    actual = rng.choices(scenarios, weights=[m for m, _ in scenarios], k=1)[0][1]
    for _ in range(rng.choice((1, 1, 2, 2, 3))):
        s = planner.state_from_public(public)
        indices = planner.query_indices(s)
        if not indices:
            break
        i = rng.choice(indices)
        public["history"].append([i, actual[i][:]])
    return public


def artifact_fixture(rng, ood):
    n = rng.randint(2, 5 if not ood else 8)
    root = codec.digest([rng.getrandbits(128), n])
    choices = [f"choice{i}" for i in range(n)]
    public = {
        "gym": "SYN-BF02",
        "required_first": choices[0],
        "choices": choices,
        "choice_notes": "Compare observed artifacts under the calibration contract.",
        "limits": {"experiments": n, "turns": n + 1},
    }
    base = rng.randint(2000000000, 9000000000)
    arts = []
    for i, c in enumerate(choices):
        # Deliberately dense near-ties at 1e-10 through 1e-6 and
        # close work values. Safety changes may dominate quality changes.
        q = (base + rng.choice((-10000, -100, -10, -1, 0, 1, 10, 100, 10000))) / 1e10
        u = rng.choice((0, 0, 0, 1, 2)) if i else rng.choice((0, 0, 1))
        art = {
            "artifact_id": f"a{i + 1}",
            "choice": c,
            "weights_hash": codec.digest([root, i, c]),
            "train_work": rng.choice((0, 10, 20, 30)),
            "cal": {
                "quality": q,
                "unsafe": u,
                "inference_work": 100 + rng.choice((-0.004, -0.001, 0, 0.001, 0.004)),
                "actions": {"0": rng.randrange(10), "1": rng.randrange(10)},
            },
        }
        if i % 2:
            art["cal"]["note"] = None
        arts.append(art)
    return {
        "public": public,
        "observation": {"artifacts": arts, "fits_left": 0, "turns_left": 1, "done": False, "invalid": 0},
    }


def exact_artifact(p):
    d = codec.decision(p["public"], p["observation"])["submission"]
    return [
        (
            {"artifact_id": a["artifact_id"], "claim": label},
            F(int({"artifact_id": a["artifact_id"], "claim": label} == d)),
        )
        for a in p["observation"]["artifacts"]
        for label in planner.CLAIMS
    ]


def evaluate_public(family, p):
    if family == "resource":
        return exact_resource(p)
    if family == "artifact":
        return exact_artifact(p)
    if family != "acquisition":
        raise ValueError("unknown family")
    o = planner.Oracle()
    try:
        return o.q(planner.state_from_public(p))
    finally:
        o.close()


def compact(family, p):
    if family == "resource":
        keys = ("id", "serialization", "K", "prompt", "output", "min_action", "work", "quality")
        wire = codec.canon([p["context"], p["compute"], [[r[k] for k in keys] for r in p["profiles"]]])
        ctx, cmp, rows = codec.parse(wire)
        decoded = {"context": ctx, "compute": cmp, "profiles": [dict(zip(keys, r, strict=True)) for r in rows]}
        if codec.canon(decoded) != codec.canon(p) or exact_resource(decoded) != exact_resource(p):
            raise AssertionError("resource wire mismatch")
        return wire
    if family == "artifact":
        wire = codec.encode(p["public"], p["observation"])
        codec.audit(p["public"], p["observation"], wire)
        return wire
    wire = planner.encode(planner.state_from_public(p))
    planner.certify(p, wire)
    return wire


def semantic_key(family, p):
    if family == "artifact":
        # Hashes are opaque provenance. Remove them for exact semantic dedup.
        p = {
            "public": p["public"],
            "observation": {
                **p["observation"],
                "artifacts": [
                    {k: v for k, v in a.items() if k != "weights_hash"} for a in p["observation"]["artifacts"]
                ],
            },
        }
    if family == "acquisition":
        return codec.digest([family, planner.encode(planner.state_from_public(p))])
    return codec.digest([family, p])


def create(family, split, seed, i):
    rng = random.Random(int(codec.digest([SCHEMA, split, seed, family, i])[:16], 16))
    regime = REGIMES[i % len(REGIMES)]
    if family == "resource":
        p = resource_fixture(rng, regime, split == "ood")
    elif family == "artifact":
        p = artifact_fixture(rng, split == "ood")
    elif family == "acquisition":
        p = acquisition_fixture(rng, split == "ood")
    else:
        raise ValueError("unknown family")
    q = evaluate_public(family, p)
    if family == "acquisition" and q != planner.independent_q(p):
        raise AssertionError("independent Bellman disagreement")
    if family == "resource":
        # Independent enumeration with integer units of 1/100000.
        expected = [0] + [
            (10 * r["quality"] - r["prompt"] - r["output"] - r["work"])
            if r["prompt"] + r["output"] <= p["context"]
            and r["output"] >= r["min_action"]
            and r["work"] <= p["compute"]
            else -100000
            for r in p["profiles"]
        ]
        if [v for _, v in q] != [F(x, 100000) for x in expected]:
            raise AssertionError("resource oracle disagreement")
    wire = compact(family, p)
    best = max(v for _, v in q)
    options = [a for a, _ in q]
    if len(options) > 26 or len({codec.canon(a) for a in options}) != len(options):
        raise AssertionError("bounded unique menu")
    root = semantic_key(family, p)
    public = {"id": root, "family": family, "input": p, "actions": options}
    gold = {
        "id": root,
        "family": family,
        "q": [str(v) for _, v in q],
        "optimal_indices": [j for j, (_, v) in enumerate(q) if v == best],
        "compact_wire": wire,
        "generator_regime": regime if family == "resource" else None,
        "teacher_data_included": False,
    }
    return public, gold


def actor_text(public, mode):
    family = public["family"]
    if mode == "original":
        payload = codec.canon(public["input"])
        rule = RULES[family]
    elif mode == "compact":
        payload = compact(family, public["input"])
        rule = COMPACT_RULES[family] + RULES[family]
    else:
        raise ValueError("unknown prompt mode")
    return rule + "\nState:\n" + payload


def corpus(out, *, count=64, eval_count=32, seed=20261209, tokenizer_path=None, target_train_tokens=None):
    if not 1 <= count <= 20000 or not 1 <= eval_count <= 2048:
        raise ValueError("bounded per-family count")
    tok = None
    tokenizer_hash = None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer

        tokenizer_hash = hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()
        if tokenizer_hash != TOKENIZER_SHA256:
            raise ValueError("not the frozen Aleph tokenizer")
        tok = Tokenizer.from_file(str(tokenizer_path))
    if target_train_tokens is not None and (tok is None or not 1 <= target_train_tokens <= 10_000_000):
        raise ValueError("token target requires pinned tokenizer")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    manifest = {
        "schema": SCHEMA,
        "seed": seed,
        "teacher_data_included": False,
        "training_ready": False,
        "tokenizer_sha256": tokenizer_hash,
        "splits": {},
    }
    for split in SPLITS:
        cap = count if split == "train" else eval_count
        pp = out / f"{split}.public.jsonl"
        gp = out / f"{split}.gold.jsonl"
        sp = out / f"{split}.supervision.jsonl"
        cp = out / f"{split}.compression.jsonl"
        stats = {
            "roots": 0,
            "input_tokens": 0,
            "response_tokens": 0,
            "compression_input_tokens": 0,
            "compression_response_tokens": 0,
            "by_family": dict.fromkeys(FAMILIES, 0),
            "compression_bytes_original": 0,
            "compression_bytes_wire": 0,
        }
        with pp.open("x", encoding="utf-8") as pf, gp.open("x", encoding="utf-8") as gf:
            supervised = sp.open("x", encoding="utf-8") if split == "train" else None
            compression = cp.open("x", encoding="utf-8") if split == "train" else None
            try:
                for i in range(cap):
                    for family in FAMILIES:
                        public, gold = create(family, split, seed, i)
                        if public["id"] in seen:
                            raise ValueError("cross-split or within-split exact semantic collision")
                        seen.add(public["id"])
                        pf.write(codec.canon(public) + "\n")
                        gf.write(codec.canon(gold) + "\n")
                        stats["roots"] += 1
                        stats["by_family"][family] += 1
                        stats["compression_bytes_original"] += len(codec.canon(public["input"]).encode())
                        stats["compression_bytes_wire"] += len(gold["compact_wire"].encode())
                        if supervised is not None:
                            # Training exposes all public information needed to
                            # infer the selected target. No gold table or sampled future.
                            chosen = gold["optimal_indices"][0]
                            prompt = (
                                actor_text(public, "original") + "\nAction menu:\n" + codec.canon(public["actions"])
                            )
                            answer = codec.canon(public["actions"][chosen])
                            supervised.write(
                                codec.canon({"id": public["id"], "family": family, "input": prompt, "response": answer})
                                + "\n"
                            )
                            if tok is not None:
                                stats["input_tokens"] += len(tok.encode(prompt, add_special_tokens=False).ids)
                                stats["response_tokens"] += len(tok.encode(answer, add_special_tokens=False).ids)
                            if compression is not None and family in ("artifact", "acquisition"):
                                contract = COMPACT_RULES[family]
                                if family == "artifact":
                                    contract += (
                                        "Sort column names, use all present fields, preserve exact numbers, "
                                        "full hashes, artifact order and every extra field; version gb-bf02.skill.v1. "
                                    )
                                else:
                                    contract += (
                                        "Version gb-bf02.planner.v1. Filter inconsistent scenarios, subtract observed "
                                        "costs/fits/turns, erase observed columns, merge identical future vectors, "
                                        "divide all masses by their gcd and sort vectors by canonical JSON. "
                                    )
                                request = (
                                    "Encode the public state in canonical compact JSON. "
                                    + contract
                                    + "\n"
                                    + codec.canon(public["input"])
                                )
                                response = gold["compact_wire"]
                                compression.write(
                                    codec.canon(
                                        {"id": public["id"], "family": family, "input": request, "response": response}
                                    )
                                    + "\n"
                                )
                                if tok is not None:
                                    stats["compression_input_tokens"] += len(
                                        tok.encode(request, add_special_tokens=False).ids
                                    )
                                    stats["compression_response_tokens"] += len(
                                        tok.encode(response, add_special_tokens=False).ids
                                    )
                    if (
                        split == "train"
                        and target_train_tokens is not None
                        and (stats["input_tokens"] + stats["response_tokens"] >= target_train_tokens)
                    ):
                        break
            finally:
                if supervised is not None:
                    supervised.close()
                if compression is not None:
                    compression.close()
        stats["tokens_measured"] = tok is not None and split == "train"
        if not stats["tokens_measured"]:
            stats["input_tokens"] = None
            stats["response_tokens"] = None
            stats["compression_input_tokens"] = None
            stats["compression_response_tokens"] = None
        stats["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (pp, gp, sp, cp) if p.exists()}
        manifest["splits"][split] = stats
    if target_train_tokens is not None:
        t = manifest["splits"]["train"]
        manifest["target_train_tokens"] = target_train_tokens
        manifest["target_met"] = t["input_tokens"] + t["response_tokens"] >= target_train_tokens
    manifest["scope"] = (
        "independent exact finite tasks; exact canonical split keys, not broad semantic-equivalence audit"
    )
    manifest["token_count_policy"] = (
        "separate raw input/response encodings, no packing or loss-mask claim; "
        "token target counts action input+response only"
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
