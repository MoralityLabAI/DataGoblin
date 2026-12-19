"""Run the creative-induction program under explicit custody and resource bounds."""

from __future__ import annotations

import argparse
import fcntl
import json
import resource
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import monotonic, process_time

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json

from .archive import Archive
from .benchmark import ARMS, REGIMES, compact, counterfactuals, fit, match_arms, parameters
from .distill import LANES, emit, load_shard
from .language import parse
from .teacher import Teacher, collect
from .verify import replay
from .worlds import SPECS, make_worlds, private_worlds

PROFILES = {"smoke": (12, 6, 1), "development": (36, 24, 5),
            "confirmation": (120, 240, 5), "production": (120, 240, 5)}
ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research" / "creative_induction"
ENGINE = Path(__file__).parent


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(canonical_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def commit_digest(paths):
    return sha256_json({p.name: sha256_file(p) for p in paths})


def frozen_plan(args, *, confirmation_digest=None):
    calibration, development, seeds = PROFILES[args.profile]
    teacher_config = Teacher.env() if args.teacher == "inky" else None
    return {"schema": "creative-induction-freeze-v1", "campaign": "CI-13", "profile": args.profile,
            "protocol_sha256": sha256_file(RESEARCH / "ci13" / "protocol.json"),
            "engine_sha256": commit_digest(sorted(ENGINE.glob("*.py"))),
            "calibration_worlds": calibration, "development_worlds": development, "seed": args.seed,
            "seeds": seeds, "confirmation_sha256": confirmation_digest, "regimes": REGIMES, "arms": list(ARMS),
            "device": args.device, "max_rss_mib": args.max_rss_mib, "arm_seconds": args.arm_seconds,
            "teacher": args.teacher, "teacher_token_cap": args.teacher_token_cap,
            "teacher_settings": teacher_config.public_settings() if teacher_config else None,
            "tokenizer_sha256": sha256_file(args.tokenizer) if args.tokenizer else None}


def _replay_rows(world, rows):
    for row in rows:
        if row["program"] is None:
            continue
        candidate = parse(row["program"], limit=512)
        bindings = {name: parse(value) for name, value in row["definitions"].items()}
        replay(row["verification"], world.domain, world.signature, candidate, world.target, bindings)


def _checkpoint(path, freeze, compute):
    if path.exists():
        wrapper = read(path)
        payload = wrapper["payload"]
        if wrapper["freeze"] != freeze or wrapper["sha256"] != sha256_json(payload):
            raise ValueError(f"invalid checkpoint {path.name}")
        return payload
    payload = compute()
    write(path, {"freeze": freeze, "sha256": sha256_json(payload), "payload": payload})
    return payload


def _bill(logs, prices):
    return sum(prices[0] * row["costs"]["acquisition_queries"]
               + prices[1] * (row["costs"]["synthesis_expansions"] + row["costs"]["internal_evaluations"])
               + prices[2] * row["costs"]["verifier_evaluations"] for row in logs)


def _aggregate(rows, offline, teacher):
    result = {}
    for regime in REGIMES:
        prices = REGIMES[regime]["prices"]
        by_arm = defaultdict(list)
        for row in rows:
            if row["regime"] == regime:
                by_arm[row["arm"]].append(row)
        table = {}
        for arm, group in by_arm.items():
            costs = {key: sum(r["costs"][key] for r in group) for key in group[0]["costs"]}
            accrual = 0
            pricing_stage = offline["induction_work"].get(arm, {})
            if arm in {"random", "frequency", "compression", "learned", "hybrid"}:
                accrual += _bill(offline["source_runs"], prices)
            if arm == "learned":
                accrual += _bill([r for r in offline["ranking_runs"] if r["regime"] == regime], prices)
                incumbent = [r for r in offline["routing_runs"]
                             if r["regime"] == regime and r["arm"] == "semantic"]
                accrual += _bill(incumbent, prices)
            if arm == "hybrid":
                accrual += _bill([r for r in offline["routing_runs"] if r["regime"] == regime], prices)
                pricing_stage = offline["induction_work"]["compression"]
            accrual += sum(prices[1] * cost["work"] + prices[2] * cost["checks"] for cost in pricing_stage.values())
            if arm == "teacher":
                costs["teacher_tokens"] = teacher["prompt_tokens"] + teacher["completion_tokens"]
            table[arm] = {"worlds": len(group), "exact": sum(r["exact"] for r in group),
                          "unseen_correct": sum(r["unseen_correct"] for r in group),
                          "unseen_total": sum(r["unseen_total"] for r in group),
                          "costs": costs, "offline_priced_work": accrual,
                          "wall_seconds": round(sum(r["wall_seconds"] for r in group), 6),
                          "wall_timeouts": sum(r["stop"] == "wall_limit" for r in group)}
        for arm, metric in table.items():
            baseline = {r["world_id"]: r for r in by_arm["flat"]}
            group = by_arm[arm]
            metric["paired_wins"] = sum(r["exact"] > baseline[r["world_id"]]["exact"] for r in group)
            metric["paired_losses"] = sum(r["exact"] < baseline[r["world_id"]]["exact"] for r in group)
            metric["net_priced_work_savings_vs_flat"] = (
                table["flat"]["costs"]["unit_cost"] - metric["costs"]["unit_cost"] - metric["offline_priced_work"])
        result[regime] = table
    return result


def ci13(args, out):
    started, cpu = monotonic(), process_time()
    private = args.confirmation is not None
    if (args.profile in {"confirmation", "production"}) != private:
        raise ValueError("confirmation and production require a private --confirmation suite and preregistered digest")
    if private:
        if not args.confirmation_sha256 or sha256_file(args.confirmation) != args.confirmation_sha256:
            raise ValueError("private suite does not match the preregistered SHA-256")
        if args.confirmation.resolve().is_relative_to(ROOT):
            raise ValueError("keep private confirmation suites outside the checkout")
    plan = frozen_plan(args, confirmation_digest=args.confirmation_sha256)
    freeze = sha256_json(plan)
    freeze_path = out / "freeze.json"
    if freeze_path.exists() and read(freeze_path) != plan:
        raise ValueError("configuration changed since freeze")
    write(freeze_path, plan)
    seeds = tuple(args.seed + 1009 * i for i in range(plan["seeds"]))
    calibration_seeds = tuple(args.seed + 1013 * i for i in range((plan["calibration_worlds"] + 11) // 12))
    development_seeds = tuple(args.seed + 100_003 + 1013 * i for i in range((plan["development_worlds"] + 5) // 6))
    calibration = make_worlds("train", calibration_seeds, plan["calibration_worlds"])
    development = make_worlds("development", development_seeds, plan["development_worlds"])
    evaluation = private_worlds(read(args.confirmation)) if private else make_worlds(
        "smoke_eval", tuple(seed + 400_009 for seed in seeds))
    if private and args.profile == "confirmation" and len(evaluation) != 480:
        raise ValueError("confirmation profile requires 480 steward worlds")
    excluded = {w.identity for w in (*development, *evaluation)}
    # Public smoke can audit equivalent fixtures. Private qualification cannot
    # use the suite to choose calibration or library membership after freezing.
    if private and {w.identity for w in (*calibration, *development)} & {w.identity for w in evaluation}:
        raise ValueError("private suite intersects calibration/development semantics")
    calibration = [w for w in calibration if w.identity not in {x.identity for x in development}]
    checkpoint = out / "checkpoints"
    checkpoint.mkdir(exist_ok=True)

    def propose():
        result, records = (collect([d for d, spec in SPECS.items() if spec[1]],
                                   calls=1 if args.profile == "smoke" else 6,
                                   completion_cap=args.teacher_token_cap) if args.teacher == "inky" else
                           ({"status": "disabled", "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                             "verified": 0, "receipts": []}, []))
        return {"result": result, "records": records}

    source = _checkpoint(checkpoint / "teacher.json", freeze, propose)

    def fit_stage():
        libraries, choices, bill = fit(calibration, development, args.arm_seconds, args.seed, source["records"])
        return {"libraries": libraries, "choices": [[list(k), v] for k, v in sorted(choices.items())], "bill": bill}

    fitted = _checkpoint(checkpoint / "fit.json", freeze, fit_stage)
    libraries = fitted["libraries"]
    choices = {tuple(k): v for k, v in fitted["choices"]}
    archive = Archive(out / "archive")
    for collection in libraries.values():
        for records in collection.values():
            for record in records:
                archive.add(record)
    evaluated, train_groups = [], []
    for world in (*evaluation, *(calibration if args.emit_distillation else ())):
        for regime in REGIMES:
            batch = checkpoint / f"{world.world_id}-{regime}.json"
            rows = _checkpoint(batch, freeze, lambda w=world, r=regime: match_arms(
                w, r, args.arm_seconds, libraries, choices, bool(source["records"])))
            _replay_rows(world, rows)
            if world.split == "train":
                if world.identity not in excluded:
                    train_groups.append(rows)
            else:
                evaluated.extend(rows)
    # Commit measured branch outcomes independently of the training projection.
    trajectory = []
    for group in train_groups:
        state, receipts = counterfactuals(group, parameters(group[0]["regime"], args.arm_seconds))
        trajectory.append({"world_id": group[0]["world_id"], "split": "train", "state": state, "branches": receipts})
    write(out / "research-trajectories.json", trajectory)
    write(out / "metrics.json", [compact(row) for row in evaluated])
    distillation = None
    if args.emit_distillation:
        derivations = []
        distillation = emit(train_groups, out / "train-only", excluded, args.arm_seconds, args.tokenizer,
                            worlds={w.world_id: w for w in calibration}, audit_sink=derivations)
        write(out / "distillation-derivations.json", derivations)
        for kind in LANES:
            list(load_shard(out / "train-only", kind))
    result = {"schema": "creative-induction-results-v1", "freeze": freeze, "cohort": evaluation[0].split,
              "calibration_worlds": len(calibration), "development_worlds": len(development),
              "evaluation_worlds": len(evaluation), "episodes": len(evaluated),
              "verified_program_replays": sum(row["program"] is not None for row in evaluated),
              "train_program_replays": sum(r["program"] is not None for g in train_groups for r in g),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "wall_seconds": round(monotonic() - started, 6), "cpu_seconds": round(process_time() - cpu, 6),
              "teacher": {k: v for k, v in source["result"].items() if k != "receipts"},
              "distillation": distillation, "metrics": _aggregate(evaluated, fitted["bill"], source["result"]),
              "artifacts": {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*.json"))
                            if p.name != "manifest.json"},
              "accounting": {"wall_and_cpu": "this invocation, including replay; resumed work remains in checkpoints",
                             "unit_cost": "regime-weighted queries, expansions, internal and verifier evaluations",
                             "teacher_cost": "provider-reported tokens, outside symbolic priced work"}}
    write(out / "manifest.json", result)
    return result


def args_for_run(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", choices=["all", *(f"ci{i:02}" for i in range(1, 14))], default="ci13")
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--teacher", choices=["none", "inky"], default="none")
    parser.add_argument("--verify", action="store_true", help="explicit alias for mandatory independent verification")
    parser.add_argument("--emit-distillation", action="store_true")
    parser.add_argument("--tokenizer", type=Path, help="local tokenizer.json or cl100k_base.tiktoken")
    parser.add_argument("--out", type=Path, default=Path("runs/creative_induction"))
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--confirmation-sha256")
    parser.add_argument("--arm-seconds", type=float, default=2.0)
    parser.add_argument("--teacher-token-cap", type=int, default=4096)
    parser.add_argument("--max-rss-mib", type=int, default=5 * 1024)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)
    if (not 0 < args.arm_seconds <= 3600 or not 0 <= args.teacher_token_cap <= 1_000_000
            or not 128 <= args.max_rss_mib <= 6144):
        parser.error("invalid resource caps")
    return args


def main(argv=None):
    args = args_for_run(argv)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.out = args.out.resolve()
    memory = args.max_rss_mib * 1024 * 1024
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (memory if hard == resource.RLIM_INFINITY else min(memory, hard), hard))
    with (args.out / ".lock").open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registry = read(RESEARCH / "manifest.json")
        if args.campaign in {"ci12", "all"}:
            for followup in (False, True):
                stage = args.out / ("ci12-followup" if followup else "ci12-initial")
                if not (stage / "manifest.json").exists():
                    script = ROOT / "research/creative_induction_tail/gym.py"
                    command = [sys.executable, str(script), "--out", str(stage)]
                    subprocess.run(command + (["--followup"] if followup else []), check=True)
        if args.campaign == "all":
            write(args.out / "historical-availability.json", registry)
        if args.campaign in {"ci13", "all"}:
            result = ci13(args, args.out)
            print(canonical_json({k: result[k] for k in ("freeze", "cohort", "episodes", "verified_program_replays",
                                                         "wall_seconds", "peak_rss_kib", "teacher", "metrics")}))
        else:
            print(canonical_json(registry["campaigns"][args.campaign]))


if __name__ == "__main__":
    main()
