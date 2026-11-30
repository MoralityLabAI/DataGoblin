"""RSI-K05: balanced, common-oracle 2x2 VNNI binary qualification.

Use operator-reviewed libraries only. Each worker loads the same immutable
packed checkpoint and checks against an independent baseline oracle. No
candidate is loaded into the supervisor; no automatic production promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from statistics import median

from .rsi_runtime import Profile, case_digest, file_sha256
from .rsi_worker import checked_file, digest, invoke, write_json

ARMS = ("control", "split", "pair", "both")
# Williams design: each arm occupies every position and each ordered pair
# of distinct adjacent arms occurs once per complete four-round block.
ORDERS = (
    ("control", "split", "both", "pair"),
    ("split", "pair", "control", "both"),
    ("pair", "both", "split", "control"),
    ("both", "control", "pair", "split"),
)
REQUIRED_CAPS = ("avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512vnni")
FLOOR = 1.03


def block_ratios(results, profiles):
    """Return per-profile ratios or refuse the entire unmatched block."""
    if set(results) != set(ARMS) or any(r.get("complete") is not True for r in results.values()):
        return None
    expected = [vars(p) for p in profiles]
    for r in results.values():
        if [row.get("profile") for row in r["rows"]] != expected:
            return None
        if any(not row.get("restored") or row["trial"].get("parity") is not True for row in r["rows"]):
            return None
    output = []
    for i, profile in enumerate(profiles):
        trials = {arm: results[arm]["rows"][i]["trial"] for arm in ARMS}
        counts = [t["decode_tokens"] for t in trials.values()]
        elapsed = {arm: t["decode_s"] for arm, t in trials.items()}
        if len(set(counts)) != 1 or counts[0] <= 0:
            return None
        if any(not math.isfinite(t) or t <= 0 for t in elapsed.values()):
            return None
        base = elapsed["control"]
        ratios = {arm: base / elapsed[arm] for arm in ARMS[1:]}
        interaction = ratios["both"] / (ratios["split"] * ratios["pair"])
        if any(not math.isfinite(v) or v <= 0 for v in [*ratios.values(), interaction]):
            return None
        output.append({"profile": vars(profile), "decode_tokens": counts[0],
                       "decode_s": elapsed, "ratios": ratios, "interaction": interaction})
    return output


def summarize(blocks, profiles, requested_rounds):
    """Gate each thread/affinity stratum separately; no pooled winner."""
    complete = len(blocks) == requested_rounds and all(b["ratios"] is not None for b in blocks)
    rows = []
    for p in profiles:
        key = vars(p)
        cells = [x for b in blocks if b["ratios"] is not None for x in b["ratios"] if x["profile"] == key]
        gains = {}
        for arm in ARMS[1:]:
            values = [x["ratios"][arm] for x in cells]
            gains[arm] = {
                "median": median(values) if values else None,
                "minimum": min(values) if values else None,
                "ratios": values,
                "speed_gate": bool(complete and len(values) == requested_rounds and min(values) >= FLOOR),
            }
        interactions = [x["interaction"] for x in cells]
        rows.append({"profile": key, "matched_rounds": len(cells), "arms": gains,
                     "median_interaction": median(interactions) if interactions else None})
    return {"fully_matched": complete, "strata": rows, "speed_floor": FLOOR}


def campaign(spec, directory, *, call=invoke):
    start = time.perf_counter()
    if type(spec["fixture"]) is not bool or spec["rounds"] not in (4, 8):
        raise ValueError("require four or eight balanced rounds")
    if not 1 <= spec["thread_cap"] <= min(16, os.cpu_count() or 1):
        raise ValueError("invalid thread cap")
    budget, timeout = spec["budget_s"], spec["timeout_s"]
    if not all(math.isfinite(x) and x > 0 for x in (budget, timeout)):
        raise ValueError("invalid budget")
    if set(spec["libraries"]) != set(ARMS):
        raise ValueError("require four named binaries")
    libraries = {}
    for arm in ARMS:
        library = dict(spec["libraries"][arm])
        library["path"] = str(checked_file(library))
        libraries[arm] = library
    if len({x["sha256"] for x in libraries.values()}) != len(ARMS):
        raise ValueError("factorial requires four distinct binaries")
    profiles = [Profile(**x) for x in spec["profiles"]]
    if (not 1 <= len(profiles) <= 4 or len(set(profiles)) != len(profiles)
            or any(p.isa != "avx512" or p.threads > spec["thread_cap"] for p in profiles)
            or not any(p.threads >= 2 for p in profiles)):
        raise ValueError("require distinct VNNI profiles including multi-threaded execution")
    baseline = Profile("avx512", 1)
    packed = directory / "fixture.alephp" if spec["fixture"] else checked_file(spec["packed"])
    common = {"fixture": spec["fixture"], "fixture_variant": spec.get("fixture_variant", "q4-medium"),
              "dtype": "q4", "cases": spec["cases"], "baseline": vars(baseline),
              "source_sha256": digest(spec["source_sha256"]), "thread_cap": spec["thread_cap"],
              "required_caps": list(REQUIRED_CAPS), "packed": str(packed), "oracle": str(directory / "oracle.npz")}
    index = 0

    def run(kind, arm, ordered):
        nonlocal index
        index += 1
        remaining = budget - (time.perf_counter() - start)
        if remaining <= 0:
            return {"complete": False, "failure": "budget"}
        return call({**common, "kind": kind, "library": libraries[arm], "profiles": [vars(p) for p in ordered]},
                    directory, min(timeout, remaining), index)

    reference = run("reference", "control", [])
    receipt = {"schema": "rsi-k05-factorial-v1", "fixture": spec["fixture"],
               "fixture_variant": common["fixture_variant"], "source_sha256": common["source_sha256"],
               "cases_sha256": case_digest(spec["cases"]),
               "binary_sha256": {a: b["sha256"] for a, b in libraries.items()},
               "profiles": [vars(p) for p in profiles], "requested_rounds": spec["rounds"],
               "reference": reference, "blocks": [], "budget_s": budget}
    if reference.get("complete"):
        common["oracle_sha256"] = digest(reference["oracle_sha256"])
        receipt["packed_sha256"] = file_sha256(packed)
        for i in range(spec["rounds"]):
            shift = i % len(profiles)
            ordered = [*profiles[shift:], *profiles[:shift]]
            order = ORDERS[i % len(ORDERS)]
            results = {}
            for arm in order:
                results[arm] = run("evaluate", arm, ordered)
                if not results[arm].get("complete"):
                    break
            ratios = block_ratios(results, ordered)
            receipt["blocks"].append({"round": i, "order": order, "results": results, "ratios": ratios})
            if ratios is None:
                break
    receipt.update(summarize(receipt["blocks"], profiles, spec["rounds"]))
    receipt["wall_s"] = time.perf_counter() - start
    return receipt


def fixture_spec(libraries, variant):
    cap = min(4, os.cpu_count() or 1)
    threads = sorted({1, 2, cap})
    if cap < 2:
        raise ValueError("factorial needs at least two available CPUs")
    cases = [{"prompt": [[(i * 13 + 1) % 512 for i in range(p)]],
              "continuation": [[(i * 11 + 5) % 512 for i in range(s)]]}
             for p, s in ((8, 24), (32, 24), (64, 24))]
    return {"fixture": True, "fixture_variant": variant, "libraries": libraries, "cases": cases,
            "source_sha256": hashlib.sha256(("fixture-v1:" + variant).encode()).hexdigest(),
            "profiles": [{"isa": "avx512", "threads": t, "affinity": "os_default"} for t in threads],
            "thread_cap": cap, "rounds": 4, "timeout_s": 150, "budget_s": 540}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path)
    for arm in ARMS:
        p.add_argument(f"--{arm}-library", type=Path)
    p.add_argument("--variant", choices=("q4-medium", "q4-wide"), default="q4-medium")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("fresh receipt path required")
    if args.manifest:
        spec = json.loads(args.manifest.read_text())
    else:
        from . import native_backend as nb

        caps = nb.cpu_caps()
        if not all(caps.get(key, False) for key in REQUIRED_CAPS) or (os.cpu_count() or 1) < 2:
            write_json(args.out, {"schema": "rsi-k05-factorial-v1", "fixture": True,
                                  "status": "unsupported_host", "cpu_caps": caps, "fully_matched": False})
            print("RSI-K05 unsupported host; no measurements")
            return
        paths = {arm: getattr(args, f"{arm}_library") for arm in ARMS}
        if not all(paths.values()):
            p.error("all four library paths required")
        libraries = {arm: {"path": str(path.resolve()), "sha256": file_sha256(path)}
                     for arm, path in paths.items()}
        spec = fixture_spec(libraries, args.variant)
    with tempfile.TemporaryDirectory(prefix="rsi-k05-") as tmp:
        receipt = campaign(spec, Path(tmp))
    write_json(args.out, receipt)
    print(f"RSI-K05 variant={receipt['fixture_variant']} complete={receipt['fully_matched']}")
    for row in receipt["strata"]:
        print(f"K05 {row['profile']}: {json.dumps(row['arms'], sort_keys=True)} "
              f"interaction={row['median_interaction']}")
    if not receipt["fully_matched"]:
        raise SystemExit("incomplete factorial; see receipt")


if __name__ == "__main__":
    main()
