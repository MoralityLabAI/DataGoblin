"""RSI-K06: prospective real-weight qualification of one frozen kernel candidate.

Each campaign has a single workload/thread stratum and independent baseline
oracle. A confirmation campaign needs a digest-pinned eligible development
receipt and disjoint operator-owned prompt roots. No production promotion.
Use externally capped, isolated workers and immutable reviewed artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from .rsi_factorial import FLOOR, REQUIRED_CAPS
from .rsi_runtime import Profile, case_digest, file_sha256, oracle_bytes, validate_cases
from .rsi_worker import checked_file, digest, invoke, write_json

SCHEMA = "rsi-k06-real-confirmation-v1"
CANDIDATES = {"k02": "avx2", "k04": "avx512", "k05": "avx512"}
PHASES = ("dev", "confirm")
CFG = SimpleNamespace(vocab=49152, context=2048)


def roots_and_shape(cases):
    """Hash each individual prompt, independent of batch grouping."""
    validate_cases(cases, CFG)
    if oracle_bytes(cases, CFG.vocab) > 128 << 20:
        raise ValueError("oracle memory exceeds 128 MiB")
    roots = [case_digest([{"prompt": [p]}]) for c in cases for p in c["prompt"]]
    if len(set(roots)) != len(roots):
        raise ValueError("duplicate prompt root")
    shapes = [[len(c["prompt"]), len(c["prompt"][0]), len(c["continuation"][0])] for c in cases]
    return sorted(roots), shapes


def validate_custody(custody, roots, phase):
    if phase not in PHASES or set(custody) != {"train", "dev", "confirm"}:
        raise ValueError("invalid split custody")
    sets = {k: {digest(x) for x in v} for k, v in custody.items()}
    if (sets["train"] & sets["dev"] or sets["train"] & sets["confirm"]
            or sets["dev"] & sets["confirm"]):
        raise ValueError("overlapping custody")
    if not roots or not set(roots) <= sets[phase]:
        raise ValueError("prompt roots outside assigned split")


def ratio(pair, profile):
    if set(pair) != {"control", "candidate"}:
        return None
    trials = {}
    for arm, result in pair.items():
        if result.get("complete") is not True or len(result.get("rows", [])) != 1:
            return None
        row = result["rows"][0]
        if (row.get("profile") != profile or row.get("restored") is not True
                or row.get("trial", {}).get("parity") is not True):
            return None
        trials[arm] = row["trial"]
    a, b = trials["control"], trials["candidate"]
    if a["decode_tokens"] != b["decode_tokens"] or a["decode_tokens"] <= 0:
        return None
    before, after = a["decode_s"], b["decode_s"]
    if not all(math.isfinite(x) and x > 0 for x in (before, after)):
        return None
    gain = before / after
    return gain if math.isfinite(gain) else None


def assess(rounds, profile, requested):
    ratios = []
    for i, record in enumerate(rounds):
        order = ["control", "candidate"] if i % 2 == 0 else ["candidate", "control"]
        if record.get("round") != i or record.get("order") != order:
            raise ValueError("unbalanced or out-of-order receipt")
        gain = ratio(record["arms"], profile)
        if gain is None:
            break
        ratios.append(gain)
    complete = len(rounds) == len(ratios) == requested
    return {
        "fully_matched": complete, "matched_rounds": len(ratios), "ratios": ratios,
        "median_speedup": median(ratios) if ratios else None,
        "minimum_speedup": min(ratios) if ratios else None,
        "speed_gate": bool(complete and min(ratios) >= FLOOR),
    }


def validate_dev(dev, contract, roots, custody):
    if (dev.get("schema") != SCHEMA or dev.get("fixture") is not False or dev.get("phase") != "dev"
            or dev.get("contract") != contract):
        raise ValueError("development contract mismatch")
    dev_roots = dev.get("root_hashes", [])
    validate_custody(custody, dev_roots, "dev")
    if set(dev_roots) & set(roots):
        raise ValueError("development/confirmation root overlap")
    if not assess(dev["rounds"], contract["profile"], contract["rounds"])["speed_gate"]:
        raise ValueError("development gate did not pass")


def prepare(spec):
    if spec["phase"] not in PHASES or spec["candidate"] not in CANDIDATES or spec["rounds"] not in (4, 6, 8):
        raise ValueError("invalid phase, candidate or round count")
    if not re.fullmatch(r"[a-f0-9]{40}", spec["source_commit"]):
        raise ValueError("pin reviewed source commit")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", spec["host_tag"]):
        raise ValueError("operator pseudonymous host/condition tag required")
    profile = Profile(**spec["profile"])
    if profile.isa != CANDIDATES[spec["candidate"]] or (spec["candidate"] != "k02" and profile.threads < 2):
        raise ValueError("candidate/profile mismatch")
    for k in ("timeout_s", "budget_s"):
        if not math.isfinite(spec[k]) or spec[k] <= 0:
            raise ValueError("invalid budget")
    libraries = {}
    for name in ("control", "candidate"):
        entry = dict(spec["libraries"][name])
        entry["path"] = str(checked_file(entry))
        libraries[name] = entry
    if libraries["control"]["sha256"] == libraries["candidate"]["sha256"]:
        raise ValueError("require distinct reviewed binaries")
    packed = checked_file(spec["packed"])
    cases = json.loads(checked_file(spec["cases"]).read_text())
    custody = json.loads(checked_file(spec["custody"]).read_text())
    roots, shapes = roots_and_shape(cases)
    validate_custody(custody, roots, spec["phase"])
    # K04/K05 change the B=1 VNNI path. Mixed batch workloads must be separate.
    if spec["candidate"] != "k02" and any(s[0] != 1 for s in shapes):
        raise ValueError("VNNI confirmation requires single-stream cases")
    contract = {
        "source_commit": spec["source_commit"], "host_tag": spec["host_tag"],
        "candidate": spec["candidate"], "profile": vars(profile), "dtype": "q4",
        "source_sha256": digest(spec["source_sha256"]), "packed_sha256": spec["packed"]["sha256"],
        "binary_sha256": {k: v["sha256"] for k, v in libraries.items()},
        "custody_sha256": spec["custody"]["sha256"], "shapes": shapes, "rounds": spec["rounds"],
        "speed_floor": FLOOR, "timeout_s": spec["timeout_s"], "budget_s": spec["budget_s"],
    }
    dev = None
    if spec["phase"] == "confirm":
        dev = json.loads(checked_file(spec["dev_receipt"]).read_text())
        validate_dev(dev, contract, roots, custody)
    return libraries, packed, cases, roots, contract, dev


def campaign(spec, directory, *, call=invoke):
    start = time.perf_counter()
    libraries, packed, cases, roots, contract, dev = prepare(spec)
    profile = contract["profile"]
    caps = ("avx2", "fma") if spec["candidate"] == "k02" else REQUIRED_CAPS
    common = {"fixture": False, "dtype": "q4", "cases": cases, "baseline": profile,
              "source_sha256": contract["source_sha256"], "thread_cap": profile["threads"],
              "required_caps": list(caps), "packed": str(packed), "oracle": str(directory / "oracle.npz")}
    index = 0

    def run(kind, name):
        nonlocal index
        remaining = spec["budget_s"] - (time.perf_counter() - start)
        if remaining <= 0:
            return {"complete": False, "failure": "budget"}
        index += 1
        return call({**common, "kind": kind, "library": libraries[name],
                     "profiles": [] if kind == "reference" else [profile]},
                    directory, min(remaining, spec["timeout_s"]), index)

    reference = run("reference", "control")
    receipt = {"schema": SCHEMA, "fixture": False, "phase": spec["phase"], "contract": contract,
               "root_hashes": roots, "cases_sha256": case_digest(cases), "reference": reference,
               "rounds": [], "dev_receipt_sha256": spec["dev_receipt"]["sha256"] if dev else None}
    if reference.get("complete"):
        hardware = reference.get("cpu_caps")
        if not hardware or not all(hardware.get(k, False) for k in caps):
            receipt["failure"] = "missing required hardware evidence"
        elif dev and dev["reference"].get("cpu_caps") != hardware:
            receipt["failure"] = "dev/confirm CPU capability drift"
        else:
            common["oracle_sha256"] = digest(reference["oracle_sha256"])
            for i in range(spec["rounds"]):
                order = ["control", "candidate"] if i % 2 == 0 else ["candidate", "control"]
                arms = {}
                for name in order:
                    arms[name] = run("evaluate", name)
                    if arms[name].get("cpu_caps") != hardware:
                        arms[name]["complete"] = False
                        arms[name]["failure"] = "CPU capability drift"
                    if not arms[name].get("complete"):
                        break
                receipt["rounds"].append({"round": i, "order": order, "arms": arms})
                if ratio(arms, profile) is None:
                    break
    receipt.update(assess(receipt["rounds"], profile, spec["rounds"]))
    receipt["status"] = ("eligible_independent_review" if spec["phase"] == "confirm"
                         else "eligible_confirmation") if receipt["speed_gate"] else "not_qualified"
    receipt["wall_s"] = time.perf_counter() - start
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("fresh receipt required")
    spec = json.loads(args.manifest.read_text())
    with tempfile.TemporaryDirectory(prefix="rsi-k06-") as tmp:
        receipt = campaign(spec, Path(tmp))
    write_json(args.out, receipt)
    print(receipt["status"], receipt["median_speedup"], receipt["minimum_speedup"])
    if not receipt["fully_matched"]:
        raise SystemExit("incomplete campaign; see receipt")


if __name__ == "__main__":
    main()
