"""Single entry point for the pinned Fable research campaign portfolio."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import packets as p
from . import transport as t


def summary(plan):
    return {
        "plan_sha256": plan["plan_sha256"],
        "requests": len(plan["jobs"]),
        "campaigns": dict(Counter(j["campaign"] for j in plan["jobs"])),
        "maximum_output_tokens": sum(j["max_tokens"] for j in plan["jobs"]),
        "paid_calls": 0,
        "custody": "research_only",
    }


def prepare_options(parser):
    parser.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--max-tokens", type=int, default=16384)


def prepare_kw(args):
    return {name: getattr(args, name) for name in ("profile", "limit", "seed", "effort", "max_tokens")}


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("catalog")
    a = sub.add_parser("prepare")
    a.add_argument("--campaign", required=True)
    a.add_argument("--checkout", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    prepare_options(a)
    a = sub.add_parser("prepare-all")
    a.add_argument("--checkouts", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--include", nargs="+", default=["DISTILL-EXAMS", "DG-COTP-02", "LSA-WR-01", "PROOF-COMPACT-BENCH"])
    a.add_argument("--bundles", nargs="*", type=Path, default=[])
    prepare_options(a)
    a = sub.add_parser("import")
    a.add_argument("--campaign", required=True)
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    a.add_argument("--max-tokens", type=int, default=16384)
    a = sub.add_parser("plan")
    a.add_argument("--bundles", nargs="+", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("inspect")
    a.add_argument("--plan", type=Path, required=True)
    a = sub.add_parser("init")
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--cap-usd", required=True)
    a.add_argument("--reserve-usd", required=True)
    a.add_argument("--historical-usd", required=True)
    a.add_argument("--reconciliation", type=Path, required=True)
    a.add_argument("--rates", type=Path, required=True)
    a = sub.add_parser("protect-math")
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--verified-remaining-usd", required=True)
    a.add_argument("--balance-evidence", type=Path, required=True)
    a.add_argument("--confirm-allocation", action="store_true")
    a.add_argument("--supersede-unused", metavar="POLICY_SHA256",
                   help="authorize a fresh envelope by replacing this unused allocation")
    a = sub.add_parser("status")
    a.add_argument("--ledger", type=Path, required=True)
    a = sub.add_parser("submit")
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--plan", type=Path, required=True)
    a.add_argument("--archive", type=Path, required=True)
    a.add_argument("--approved-sha", required=True)
    a.add_argument("--public-review", type=Path, required=True)
    a.add_argument("--max-new-usd", required=True)
    a.add_argument("--mode", choices=t.KINDS, default="batch")
    a.add_argument("--execute", action="store_true")
    a = sub.add_parser("collect")
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--submission", required=True)
    a = sub.add_parser("export-native")
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--submission", required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("bridge")
    a.add_argument("--ledger", type=Path, required=True)
    a.add_argument("--archive", type=Path, required=True)
    a.add_argument("--grant", type=Path, required=True)
    a.add_argument("--approved-sha", required=True)
    a.add_argument("--port", type=int, default=18752)
    a.add_argument("--execute", action="store_true")
    return ap


def run(args):
    command = args.command
    if command == "catalog":
        return p.catalog()
    if command == "prepare":
        bundle = p.prepare(args.campaign, args.checkout, args.out, **prepare_kw(args))
        return {"campaign": args.campaign, "requests": len(bundle["jobs"]), "paid_calls": 0}
    if command == "prepare-all":
        p.require(len(set(args.include)) == len(args.include), "duplicate campaign")
        checkouts = p.read(args.checkouts)
        # Fail early on missing or dirty source trees, before starting a large roster.
        for cid in args.include:
            p.checked_checkout(checkouts[cid], p.campaign(cid))
        args.out.mkdir(parents=True, exist_ok=False)
        bundles = [p.prepare(cid, checkouts[cid], args.out / cid, **prepare_kw(args)) for cid in args.include]
        bundles.extend(p.read(path) for path in args.bundles)
        plan = p.make_plan(bundles)
        p.write(args.out / "plan.json", plan)
        return summary(plan)
    if command == "import":
        bundle = p.import_native(args.campaign, args.input, effort=args.effort, max_tokens=args.max_tokens)
        p.write(args.out, bundle)
        return {"campaign": args.campaign, "requests": len(bundle["jobs"]), "paid_calls": 0}
    if command == "plan":
        plan = p.make_plan([p.read(path) for path in args.bundles])
        p.write(args.out, plan)
        return summary(plan)
    if command == "inspect":
        return summary(p.verify_plan(p.read(args.plan)))
    if command == "init":
        ledger = t.Ledger.create(args.ledger, cap=t.dollars(args.cap_usd), reserve=t.dollars(args.reserve_usd),
                                 historical=t.dollars(args.historical_usd), evidence=args.reconciliation,
                                 rates=p.read(args.rates))
    else:
        ledger = t.Ledger(args.ledger)
    try:
        if command == "protect-math":
            from .allocation import activation
            return activation(ledger, t.dollars(args.verified_remaining_usd),
                              args.balance_evidence, args.confirm_allocation,
                              supersede_unused=args.supersede_unused)
        if command in {"init", "status"}:
            return ledger.status()
        if command == "submit":
            return t.submit(ledger, p.read(args.plan), archive=args.archive, approved=args.approved_sha,
                            public_review=p.read(args.public_review), execute=args.execute,
                            local_cap=t.dollars(args.max_new_usd), mode=args.mode)
        if command == "collect":
            return t.collect(ledger, args.submission)
        if command == "export-native":
            return t.export_native(ledger, args.submission, args.out)
        if command == "bridge":
            from .bridge import serve
            return serve(ledger, args.archive, p.read(args.grant), args.approved_sha, args.port, args.execute)
        raise ValueError("unknown command")
    finally:
        ledger.close()


def main():
    try:
        result = run(parser().parse_args())
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print("fable_master: " + str(exc), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
