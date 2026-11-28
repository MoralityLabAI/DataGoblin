"""Local operator CLI for DG-SRS-01. Offline except explicit batch commands."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from decimal import Decimal
from pathlib import Path

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.budget import (
    BudgetLedger,
    estimate_max_cost_micro_usd,
)
from datagoblin.training_gym.dg_cotp_02.evidence_v2 import assess_claims
from datagoblin.training_gym.dg_cotp_02.evalmath_adapters import mechinterp_power_preflight
from datagoblin.training_gym.dg_cotp_02.fable_client import (
    poll_and_collect_fable_batch,
    submit_fable_batch,
)

CATALOG = Path("configs/dg_srs_01/seed_catalog.json")


def draft_review(args):
    catalog = srs.read(args.catalog)
    root = srs.root_from_catalog(catalog, args.root)
    recipe = srs.recipe_record(args.recipe, args.kind)
    snapshot = srs.read(args.snapshot)
    checkouts = srs.read(args.checkouts)
    rows = []
    for source in catalog["sources"]:
        if source["id"] not in root["sources"]:
            continue
        raw = subprocess.check_output(
            ["git", "-C", str(checkouts[source["repo"]]), "show",
             f"{source['commit']}:{source['path']}"]
        )
        lines = raw.decode("utf-8").splitlines()
        last = min(args.lines, len(lines))
        excerpt = "\n".join(lines[:last])
        rows.append({"source_id": source["id"], "first_line": 1, "last_line": last,
                     "excerpt_sha256": srs.digest(excerpt), "excerpt_preview": excerpt,
                     "approved_for_actor": False, "reviewer": "", "review_note": ""})
    srs.write_once(args.out, {"approved_for_actor": False, "reviewer": "", "review_note": "",
                              "recipe_sha256": recipe["config_sha256"],
                              "snapshot_sha256": srs.digest(snapshot),
                              "excerpts": rows, "checkouts": checkouts})


def prepare(args):
    catalog = srs.read(args.catalog)
    root = srs.root_from_catalog(catalog, args.root)
    review = srs.read(args.review)
    context = srs.reviewed_sources(catalog, root, review, review["checkouts"])
    packet = srs.prepare(catalog, args.root, srs.recipe_record(args.recipe, args.kind),
                         srs.read(args.snapshot), context, review, mode=args.mode)
    srs.write_once(args.out / "packet.json", packet)
    print(packet["packet_sha256"])


def request(args):
    packet = srs.read(args.case / "packet.json")
    if args.round == 1:
        prompt = srs.proposal_prompt(packet)
    else:
        prompt = srs.continuation_prompt(packet, srs.read(args.case / "frozen.json"),
                                         srs.read(args.case / "observation.json"))
    row = {"custom_id": f"srs01-r{args.round}-{packet['packet_sha256'][:32]}",
           "root_id": packet["root"]["id"], "system": srs.SYSTEM, "user": prompt}
    srs.write_once(args.out, srs.bind({"schema": srs.SCHEMA, "custody": "research_only",
                                     "round": args.round, "requests": [row]}, "request_sha256"))


def load_case(args):
    packet = srs.read(args.case / "packet.json")
    frozen = srs.read(args.case / "frozen.json")
    return packet, frozen


def freeze(args):
    packet = srs.read(args.case / "packet.json")
    raw = args.response.read_text(encoding="utf-8")
    obj = srs.freeze(packet, raw, {"provider": args.provider, "model_id": args.model,
                                   "execution_attestation": "operator_supplied_visible_response"})
    srs.write_once(args.case / "frozen.json", obj)


def observe(args):
    packet, frozen = load_case(args)
    obj = srs.observe(packet, frozen, srs.read(args.receipt), args.artifacts)
    srs.write_once(args.case / "observation.json", obj)


def revise(args):
    packet, frozen = load_case(args)
    obj = srs.revise(packet, frozen, srs.read(args.case / "observation.json"),
                     args.response.read_text(encoding="utf-8"))
    srs.write_once(args.case / "revision.json", obj)


def render(args):
    packet, frozen = load_case(args)
    observation = args.case / "observation.json"
    revision = args.case / "revision.json"
    md = srs.render_print(packet, frozen, srs.read(observation) if observation.exists() else None,
                          srs.read(revision) if revision.exists() else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(md)


def audit(args):
    packet, frozen = load_case(args)
    srs.verify_bound(packet, "packet_sha256")
    srs.verify_bound(frozen, "freeze_sha256")
    if frozen["packet_sha256"] != packet["packet_sha256"]:
        raise ValueError("claim ledger belongs to a different packet")
    ledger = srs.read(args.ledger)
    registered = {c["claim_id"]: c for c in frozen["proposal"]["claims"]}
    claims = ledger["claims"]
    if len(claims) != len(registered) or {c["claim_id"] for c in claims} != set(registered):
        raise ValueError("claim ledger must cover every registered claim")
    for claim in claims:
        original = registered[claim["claim_id"]]
        if any(claim[k] != original[k] for k in ("statement", "scope")):
            raise ValueError("review changed the frozen claim")
    srs.write_once(args.out, assess_claims(claims, ledger["receipts"], args.artifacts))


def power(args):
    spec = srs.read(args.spec)
    receipt = mechinterp_power_preflight(spec)
    srs.write_once(args.out, srs.bind({"spec_sha256": srs.digest(spec), "receipt": receipt,
                                     "scope": "EvalMath planning adapter; not execution authorization"},
                                    "receipt_sha256"))


def import_batch(args):
    packet = srs.read(args.case / "packet.json")
    srs.verify_bound(packet, "packet_sha256")
    cid = f"srs01-r{args.round}-{packet['packet_sha256'][:32]}"
    result = srs.read(args.results)[cid]
    ledger = load_existing_budget(args.ledger)
    entry = ledger.data["requests"].get(cid)
    if not entry or entry["status"] != "succeeded":
        raise ValueError("response not in reconciled shared ledger")
    if entry.get("provider_message_id") != result.get("message_id"):
        raise ValueError("provider message identity mismatch")
    if result.get("status") != "succeeded" or result.get("stop_reason") != "end_turn":
        srs.write_once(args.case / f"round{args.round}_rejected.json", result)
        raise ValueError("incomplete or rejected response retained")
    # Retain original API result separately even if the schema parser rejects it.
    srs.write_once(args.case / f"round{args.round}_provider_result.json", result)
    if args.round == 1:
        obj = srs.freeze(packet, result["visible_text"], {
            "provider": "anthropic", "model_id": "claude-fable-5-2",
            "execution_attestation": "reconciled_local_provider_result",
            "provider_message_id": result["message_id"],
            "result_sha256": srs.digest(result),
        })
        srs.write_once(args.case / "frozen.json", obj)
    else:
        obj = srs.revise(packet, srs.read(args.case / "frozen.json"),
                         srs.read(args.case / "observation.json"), result["visible_text"])
        srs.write_once(args.case / "revision.json", obj)


def load_existing_budget(path):
    if not path.is_file():
        raise ValueError("existing shared campaign ledger required; never reset spending history")
    cap = int(srs.read(path)["cap_micro_usd"])
    return BudgetLedger(path, cap_micro_usd=cap)


def submit(args):
    if not args.confirm_paid or not args.approved_request or args.max_new_usd is None:
        raise PermissionError("confirm promo balance, provider-side limit and exact reviewed request digests")
    rows = []
    seen = set()
    expected = set(args.approved_request)
    for path in args.requests:
        doc = srs.read(path)
        srs.verify_bound(doc, "request_sha256")
        if doc["request_sha256"] not in expected or doc["custody"] != "research_only":
            raise PermissionError("unreviewed research request")
        for row in doc["requests"]:
            if row["custom_id"] in seen or not row["custom_id"].startswith("srs01-"):
                raise ValueError("duplicate or foreign request")
            seen.add(row["custom_id"])
            rows.append(row)
    if not 1 <= len(rows) <= 8:
        raise ValueError("pilot wave limited to eight requests")
    # Same persistent ledger as DG-COTP-02; run one operator process only.
    lock = args.ledger.with_suffix(".srs.lock")
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    try:
        ledger = load_existing_budget(args.ledger)
        fresh = [r for r in rows if not ledger.has_request(r["custom_id"])]
        estimate = sum(estimate_max_cost_micro_usd(
            input_tokens_est=max(256, int((len(r["system"]) + len(r["user"])) / 3.2)),
            max_output_tokens=args.max_tokens, mode="batch") for r in fresh)
        local_limit = int(args.max_new_usd * 1000000)
        if local_limit <= 0 or estimate > local_limit or estimate > ledger.summary()["remaining_usable_micro_usd"]:
            raise ValueError("batch reservation exceeds local or shared usable budget")
        if not fresh:
            raise ValueError("no fresh requests; reconcile existing reservation instead")
        result = submit_fable_batch(ledger=ledger, wave_name="srs01_science",
                                    requests_spec=fresh, out_dir=args.out,
                                    effort="high", max_tokens=args.max_tokens)
        print(json.dumps(result, indent=2))
    finally:
        lock.unlink()


def collect(args):
    ledger = load_existing_budget(args.ledger)
    batch = ledger.data["batches"].get(args.batch_id)
    if not batch or not all(cid.startswith("srs01-") for cid in batch["custom_ids"]):
        raise ValueError("batch not registered to DG-SRS-01")
    result = poll_and_collect_fable_batch(
        ledger=ledger, batch_id=args.batch_id, out_dir=args.out,
        poll_interval_seconds=10.0, max_wait_seconds=30.0)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func in (("draft-review", draft_review), ("prepare", prepare)):
        sp = sub.add_parser(name)
        sp.set_defaults(func=func)
        sp.add_argument("--catalog", type=Path, default=CATALOG)
        sp.add_argument("--root", required=True)
        sp.add_argument("--recipe", type=Path, required=True)
        sp.add_argument("--kind", choices=["DataRecipe", "training_config"], required=True)
        sp.add_argument("--snapshot", type=Path, required=True)
        sp.add_argument("--out", type=Path, required=True)
        if name == "draft-review":
            sp.add_argument("--checkouts", type=Path, required=True)
            sp.add_argument("--lines", type=int, default=80)
        else:
            sp.add_argument("--review", type=Path, required=True)
            sp.add_argument("--mode", choices=["retrospective", "prospective"], required=True)
    for name, func in (("request", request), ("freeze", freeze), ("observe", observe),
                       ("revise", revise), ("render", render), ("audit", audit)):
        sp = sub.add_parser(name)
        sp.set_defaults(func=func)
        sp.add_argument("--case", type=Path, required=True)
        if name in {"request", "render", "audit"}:
            sp.add_argument("--out", type=Path, required=True)
        if name == "request":
            sp.add_argument("--round", type=int, choices=[1, 2], required=True)
        if name in {"freeze", "revise"}:
            sp.add_argument("--response", type=Path, required=True)
        if name == "freeze":
            sp.add_argument("--provider", required=True)
            sp.add_argument("--model", required=True)
        if name == "observe":
            sp.add_argument("--receipt", type=Path, required=True)
        if name == "audit":
            sp.add_argument("--ledger", type=Path, required=True)
        if name in {"observe", "audit"}:
            sp.add_argument("--artifacts", type=Path, required=True)
    sp = sub.add_parser("import-batch")
    sp.set_defaults(func=import_batch)
    sp.add_argument("--case", type=Path, required=True)
    sp.add_argument("--round", type=int, choices=[1, 2], required=True)
    sp.add_argument("--results", type=Path, required=True)
    sp.add_argument("--ledger", type=Path, required=True)
    sp = sub.add_parser("power")
    sp.set_defaults(func=power)
    sp.add_argument("--spec", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp = sub.add_parser("submit")
    sp.set_defaults(func=submit)
    sp.add_argument("--ledger", type=Path, required=True)
    sp.add_argument("--requests", type=Path, nargs="+", required=True)
    sp.add_argument("--approved-request", nargs="+")
    sp.add_argument("--max-new-usd", type=Decimal)
    sp.add_argument("--confirm-paid", action="store_true")
    sp.add_argument("--max-tokens", type=int, choices=[24576, 36000], default=36000)
    sp.add_argument("--out", type=Path, required=True)
    sp = sub.add_parser("collect")
    sp.set_defaults(func=collect)
    sp.add_argument("--ledger", type=Path, required=True)
    sp.add_argument("--batch-id", required=True)
    sp.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
