"""DG-LEAN-01 local corpus and architecture research runner.

The paid path only reviews independently sourced research. Fable is never a
proof-label provider, never writes weights, and never receives held-out gold.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import subprocess
from decimal import Decimal
from pathlib import Path

from datagoblin.training_gym import lean_foundry_corpus as corpus

CATALOG = Path("training/data/lean_foundry/source_catalog.json")
SYSTEM = """You are the experimental architect for a small recurrent Lean proof
transformer. Review the actual proof-corpus inventory, matched training pilot
and source-pinned architecture reports. Propose a precise scientific hypothesis
about tied depth, source rereading, proof-workspace slots, recurrence aliasing,
value supervision or answer feedback. Choose a legal next training recipe
from the registered menu. Give an extended public mathematical derivation,
competing hypotheses, expected gains and explicit falsifiers. Distinguish
offline action ranking from live kernel-verified proof search, and pool misses
from ranking errors. Account for parameters, actual visits, verifier calls and
the known mirror-holdout shortcut problem. Preserve the incumbent and use no
protected evaluation data. Return one JSON object with keys:
scientific_print (Markdown string), decision_proxy (concise public rationale),
action (one registered arm ID), predictions (object with expected changes and
uncertainty), controls (array), falsifiers (array), followup_gym (object).
Your response is research-only, advisory and not training data. Do not provide
arbitrary executable code or request access to credentials."""


def discover(args):
    found={}
    ambiguous=[]
    for base in args.roots:
        for directory, subdirs, files in os.walk(base):
            if ".git" in subdirs or ".git" in files:
                root=Path(directory)
                try:
                    remote=corpus.git(root,"config","--get","remote.origin.url").decode().strip()
                except (OSError,subprocess.CalledProcessError):
                    subdirs[:]=[]
                    continue
                match=re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$",remote,re.I)
                if match:
                    repo="/".join(match.groups())
                    if repo.split("/")[0].lower() in {"moralitylabai","patrickdugan"}:
                        if repo in found and found[repo]!=str(root):
                            ambiguous.append(repo)
                        else:
                            found[repo]=str(root)
                subdirs[:]=[]
            else:
                subdirs[:]=[d for d in subdirs if d not in {".git",".lake","node_modules",
                            "__pycache__", ".venv","venv","runs","build"}]
    if ambiguous:
        raise ValueError("multiple local checkouts for "+", ".join(sorted(set(ambiguous))))
    corpus.write(args.out,found)
    print(json.dumps({"local_checkouts":len(found),"out":str(args.out)},indent=2))


def draft_review(args):
    checkouts=corpus.read(args.checkouts)
    pins=[
        ("MoralityLabAI/LoopedTransformers","f86175f6a31c4d64f86f773df8e5cd78b70e5684",
         "research/lean_cgrt_hrm400/LEAN_DATA_PIPELINE.md"),
        ("MoralityLabAI/LoopedTransformers","f86175f6a31c4d64f86f773df8e5cd78b70e5684",
         "research/lean_cgrt_hrm400/LOCAL_SCALING_RESULTS.md"),
        ("MoralityLabAI/LoopedTransformers","f86175f6a31c4d64f86f773df8e5cd78b70e5684",
         "research/lean_cgrt_hrm400/PPT_PLAN_A_DRAM_PLASTIC_PROOF_TRANSFORMER.md"),
        ("MoralityLabAI/DataGoblin","2b472ec6c63c46c29b62616c58314d5cb9c70d8a",
         "reports/dg_rpg_01/monographs/GW-01_monograph.md"),
        ("MoralityLabAI/DataGoblin","2b472ec6c63c46c29b62616c58314d5cb9c70d8a",
         "reports/dg_rpg_01/monographs/GW-06_monograph.md"),
        ("MoralityLabAI/EvalMath","3c9afc089d4e3ef57b876d19952a270fe44944dc",
         "experiments/bpd_lean_curriculum_v2/README.md"),
    ]
    sources=[]
    missing=[]
    for repo,commit,path in pins:
        if repo not in checkouts:
            missing.append({"repo":repo,"path":path,"reason":"checkout missing"})
            continue
        try:
            raw=corpus.git(Path(checkouts[repo]),"show",f"{commit}:{path}")
        except subprocess.CalledProcessError:
            missing.append({"repo":repo,"path":path,"reason":"pinned source missing"})
            continue
        lines=raw.decode("utf-8").splitlines()
        n=min(len(lines),100)
        excerpt="\n".join(lines[:n])
        sources.append({"repo":repo,"checkout":checkouts[repo],"commit":commit,"path":path,
                        "file_sha256":hashlib.sha256(raw).hexdigest(),"first_line":1,"last_line":n,
                        "excerpt_sha256":corpus.digest(excerpt),"excerpt_preview":excerpt,
                        "approved_for_actor":False,"rights_basis":""})
    result={"approved_for_actor":False,"reviewer":"",
            "pack_manifest_sha256":corpus.sha_file(args.pack/"manifest.json"),
            "sources":sources,"missing_sources":missing}
    for name in ("report","prior_decision","search_report"):
        p=getattr(args,name,None)
        if p:result[name+"_sha256"]=corpus.sha_file(p)
    corpus.write(args.out,result)
    print(json.dumps({"sources":len(sources),"missing":len(missing)},indent=2))


def scan(args):
    approved = set()
    if args.approved_sources:
        for r in corpus.read(args.approved_sources)["sources"]:
            if r.get("approved_for_reference_copy") is True and r.get("reviewer") and r.get("rights_basis"):
                approved.add((r["repo"],r["commit"],r["path"]))
    result=corpus.scan_repositories(corpus.read(args.catalog),corpus.read(args.checkouts),args.out,
                                  copy_sources=bool(approved),approved_source_paths=approved)
    print(json.dumps(result,indent=2))


def collate(args):
    print(json.dumps(corpus.collate(corpus.read(args.admission),args.out),indent=2))


def train(args):
    from datagoblin.training_gym.lean_foundry_model import train_tournament
    arms=args.arms
    if args.decision:
        frozen=corpus.read(args.decision)
        claimed=frozen.pop("decision_sha256")
        if corpus.digest(frozen)!=claimed or frozen["custody"]!="research_only":
            raise ValueError("frozen decision identity mismatch")
        if frozen["pack_manifest_sha256"]!=corpus.sha_file(args.pack/"manifest.json"):
            raise ValueError("decision and corpus pack differ")
        arms=list(dict.fromkeys([*frozen["required_controls"],frozen["proposal"]["action"]]))
    print(json.dumps(train_tournament(args.pack,args.out,arms=arms,seeds=args.seeds,
        steps=args.steps,batch_size=args.batch_size,width=args.width,wall_seconds=args.wall_seconds,
        train_cap=args.train_cap,eval_cap=args.eval_cap),indent=2))


def search(args):
    from datagoblin.training_gym.lean_foundry_search import evaluate_search
    print(json.dumps(evaluate_search(args.pack,args.run,args.out,max_roots=args.max_roots,
        budget=args.budget,loops=args.loops,lean_exe=args.lean_exe),indent=2))


def prepare(args):
    from datagoblin.training_gym.lean_foundry_model import RECIPES
    m=corpus.read(args.pack/"manifest.json")
    if m.get("teacher_data_included") is not False or m.get("training_ready") is not True:
        raise PermissionError("review requires admitted independent proof pack")
    report=corpus.read(args.report) if args.report else None
    if report and (report.get("teacher_data_included") is not False
                   or report.get("scope","").find("offline")<0 and not report.get("results")):
        raise PermissionError("unrecognized report")
    context=[]
    review=corpus.read(args.review)
    if review.get("approved_for_actor") is not True or not review.get("reviewer"):
        raise PermissionError("reviewed source excerpts required")
    if review.get("pack_manifest_sha256")!=corpus.sha_file(args.pack/"manifest.json"):
        raise ValueError("review must bind exact proof pack")
    if args.report and review.get("report_sha256")!=corpus.sha_file(args.report):
        raise ValueError("review must bind exact report")
    for s in review["sources"]:
        if not s.get("approved_for_actor") or not s.get("rights_basis"):
            raise PermissionError("source not approved")
        raw=corpus.git(Path(s["checkout"]),"show",f"{s['commit']}:{s['path']}")
        if hashlib.sha256(raw).hexdigest()!=s["file_sha256"]:
            raise ValueError("source identity mismatch")
        lines=raw.decode("utf-8").splitlines()
        a,b=s["first_line"],s["last_line"]
        if not 1<=a<=b<=len(lines):
            raise ValueError("bad excerpt range")
        excerpt="\n".join(lines[a-1:b])
        if corpus.digest(excerpt)!=s["excerpt_sha256"]:
            raise ValueError("reviewed excerpt mismatch")
        context.append({"repo":s["repo"],"commit":s["commit"],"path":s["path"],
                        "lines":[a,b],"excerpt":excerpt,"excerpt_sha256":s["excerpt_sha256"]})
    if not context or sum(len(x["excerpt"]) for x in context)>65000:
        raise ValueError("bounded substantive reviewed excerpts required")
    prior=None
    if args.prior_decision:
        prior=corpus.read(args.prior_decision)
        if review.get("prior_decision_sha256")!=corpus.sha_file(args.prior_decision):
            raise ValueError("prior decision review missing")
        if prior["pack_manifest_sha256"]!=corpus.sha_file(args.pack/"manifest.json"):
            raise ValueError("prior decision and corpus differ")
    search_report=None
    if args.search_report:
        search_report=corpus.read(args.search_report)
        if review.get("search_report_sha256")!=corpus.sha_file(args.search_report):
            raise ValueError("search report review missing")
    packet={"schema":corpus.SCHEMA,"source_catalog":corpus.read(args.catalog),
            "corpus_summary":{k:m[k] for k in ("roots_loaded","rows_by_split","rows_by_source",
                                                "excluded","scope","split_scope")},
            "pack_manifest_sha256":corpus.sha_file(args.pack/"manifest.json"),
            "architecture_recipes":RECIPES,"actual_development_report":report,
            "prior_frozen_decision":prior,"actual_search_report":search_report,
            "sources":context,"authority":"research_only",
            "constraints":"CPU pilot only; fixed data/seed schedule; choose one proposed variant; no automatic promotion"}
    packet["packet_sha256"]=corpus.digest(packet)
    requests={"schema":corpus.SCHEMA,"custody":"research_only","training_eligible":False,
              "packet":packet,"max_tokens":args.max_tokens,
              "requests":[{"custom_id":"dglean01_"+packet["packet_sha256"][:24],
                           "root_id":"lean_architecture","system":SYSTEM,"user":corpus.canonical(packet)}]}
    requests["request_sha256"]=corpus.digest(requests)
    corpus.write(args.out,requests)
    print(requests["request_sha256"])


def existing_ledger(path):
    from datagoblin.training_gym.dg_cotp_02.budget import BudgetLedger
    if not path.is_file():
        raise ValueError("existing shared budget ledger required")
    return BudgetLedger(path,cap_micro_usd=int(corpus.read(path)["cap_micro_usd"]))


def checked_request(path):
    d=corpus.read(path)
    sha=d.pop("request_sha256")
    if corpus.digest(d)!=sha or d.get("custody")!="research_only" or d.get("training_eligible") is not False:
        raise PermissionError("request hash or custody mismatch")
    d["request_sha256"]=sha
    return d


def submit(args):
    from datagoblin.training_gym.dg_cotp_02.budget import estimate_max_cost_micro_usd
    from datagoblin.training_gym.dg_cotp_02.fable_client import submit_fable_batch
    d=checked_request(args.requests)
    if not args.confirm_paid or args.approved_sha!=d["request_sha256"]:
        raise PermissionError("explicit promotional credit and request approval required")
    ledger=existing_ledger(args.ledger)
    req=d["requests"][0]
    if ledger.has_request(req["custom_id"]):
        raise ValueError("already reserved; reconcile instead of resubmitting")
    estimate=estimate_max_cost_micro_usd(input_tokens_est=max(256,int((len(req["system"])+len(req["user"]))/3.2)),
                                         max_output_tokens=d["max_tokens"],mode="batch")
    if estimate>int(args.max_new_usd*1_000_000) or estimate>ledger.summary()["remaining_usable_micro_usd"]:
        raise ValueError("reservation exceeds approved or remaining budget")
    print(json.dumps(submit_fable_batch(ledger=ledger,wave_name="dg_lean_foundry01",
        requests_spec=d["requests"],out_dir=args.out,effort="high",max_tokens=d["max_tokens"]),indent=2))


def collect(args):
    from datagoblin.training_gym.dg_cotp_02.fable_client import poll_and_collect_fable_batch
    ledger=existing_ledger(args.ledger)
    b=ledger.data["batches"].get(args.batch_id)
    if not b or not all(c.startswith("dglean01_") for c in b["custom_ids"]):
        raise ValueError("foreign batch")
    print(json.dumps(poll_and_collect_fable_batch(ledger=ledger,batch_id=args.batch_id,
        out_dir=args.out,poll_interval_seconds=args.poll_interval_seconds,
        max_wait_seconds=args.max_wait_seconds),indent=2))


def decision(args):
    from datagoblin.training_gym.dg_cotp_02.fable_client import extract_json_object
    from datagoblin.training_gym.lean_foundry_model import RECIPES
    req=checked_request(args.requests)
    cid=req["requests"][0]["custom_id"]
    result=corpus.read(args.results)[cid]
    args.out.mkdir(parents=True,exist_ok=False)
    corpus.write(args.out/"provider_result.json",result)
    if result.get("status")!="succeeded" or result.get("stop_reason")!="end_turn":
        raise ValueError("incomplete provider response retained")
    proposal=extract_json_object(result["visible_text"])
    if proposal.get("action") not in RECIPES or not proposal.get("decision_proxy") or not proposal.get("predictions"):
        raise ValueError("invalid proposal")
    record={"schema":corpus.SCHEMA,"request_sha256":req["request_sha256"],
            "pack_manifest_sha256":req["packet"]["pack_manifest_sha256"],
            "provider_result_sha256":corpus.digest(result),"proposal":proposal,
            "training_eligible":False,"custody":"research_only",
            "status":"advisory_pending_operator_run","required_controls":["flat","tied","untied"]}
    record["decision_sha256"]=corpus.digest(record)
    corpus.write(args.out/"frozen_decision.json",record)
    print(json.dumps({"proposed_arm":proposal["action"],"decision_sha256":record["decision_sha256"]},indent=2))


def main():
    p=argparse.ArgumentParser()
    sp=p.add_subparsers(dest="cmd",required=True)
    a=sp.add_parser("discover");a.set_defaults(fn=discover)
    a.add_argument("--roots",type=Path,nargs="+",required=True)
    a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("draft-review");a.set_defaults(fn=draft_review)
    a.add_argument("--checkouts",type=Path,required=True);a.add_argument("--pack",type=Path,required=True)
    a.add_argument("--report",type=Path);a.add_argument("--prior-decision",type=Path)
    a.add_argument("--search-report",type=Path);a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("scan");a.set_defaults(fn=scan)
    a.add_argument("--catalog",type=Path,default=CATALOG);a.add_argument("--checkouts",type=Path,required=True)
    a.add_argument("--approved-sources",type=Path);a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("collate");a.set_defaults(fn=collate)
    a.add_argument("--admission",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("train");a.set_defaults(fn=train)
    a.add_argument("--pack",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--arms",nargs="+",default=["flat","tied","untied","reread","coprime"])
    a.add_argument("--seeds",nargs="+",type=int,default=[137,163])
    a.add_argument("--steps",type=int,default=120);a.add_argument("--batch-size",type=int,default=8)
    a.add_argument("--width",type=int,default=64);a.add_argument("--wall-seconds",type=int,default=900)
    a.add_argument("--train-cap",type=int,default=4096);a.add_argument("--eval-cap",type=int,default=512)
    a.add_argument("--decision",type=Path)
    a=sp.add_parser("search");a.set_defaults(fn=search)
    a.add_argument("--pack",type=Path,required=True);a.add_argument("--run",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True);a.add_argument("--max-roots",type=int,default=32)
    a.add_argument("--budget",type=int,default=48);a.add_argument("--loops",type=int,default=4)
    a.add_argument("--lean-exe",type=Path)
    a=sp.add_parser("prepare");a.set_defaults(fn=prepare)
    a.add_argument("--pack",type=Path,required=True);a.add_argument("--catalog",type=Path,default=CATALOG)
    a.add_argument("--review",type=Path,required=True);a.add_argument("--report",type=Path)
    a.add_argument("--prior-decision",type=Path);a.add_argument("--search-report",type=Path)
    a.add_argument("--max-tokens",type=int,choices=[16384,24576,36000],default=24576)
    a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("submit");a.set_defaults(fn=submit)
    a.add_argument("--requests",type=Path,required=True);a.add_argument("--approved-sha",required=True)
    a.add_argument("--ledger",type=Path,required=True);a.add_argument("--max-new-usd",type=Decimal,required=True)
    a.add_argument("--confirm-paid",action="store_true");a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("collect");a.set_defaults(fn=collect)
    a.add_argument("--ledger",type=Path,required=True);a.add_argument("--batch-id",required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--poll-interval-seconds",type=float,default=10.0)
    a.add_argument("--max-wait-seconds",type=float,default=1800.0)
    a=sp.add_parser("decision");a.set_defaults(fn=decision)
    a.add_argument("--requests",type=Path,required=True);a.add_argument("--results",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.fn(args)


if __name__=="__main__":
    main()
