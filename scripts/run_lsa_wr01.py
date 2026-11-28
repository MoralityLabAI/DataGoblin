"""Fable architecture and data-recipe research loop for LSA-WR-01.

All provider outputs stay under runs/lsa_wr01. No provider text, answer,
or reasoning becomes student supervision. Architecture/recipe JSON is
a bounded experimental configuration only. No automatic paid execution.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from datagoblin.training_gym.lsa_wr01_arch import (
    LSA_PIN, SOURCE_LANES, baseline_arch, native_identity, validate_proposal,
)
from datagoblin.training_gym.lsa_wr01_work import (
    DEPTHS, DESCRIPTIONS, FAMILIES, SCHEMA, TRACE_FAMILIES, build, canonical, digest,
    independent, pack, public, solve,
)

SOURCE_CONTEXT = Path("configs/lsa_wr01/source_context.json")
RUN_ROOT = Path("runs/lsa_wr01")
DELIM_JSON = "===JSON_METADATA==="
DELIM_MD = "===MARKDOWN_BODY==="
SYSTEM = """You are a senior machine learning researcher specializing in looped transformer
architectures and algorithmic sequence reasoning (experiment LSA-WR-01).
Given a mathematical work-problem family, ten exact probe instances, source-pinned
literature on Loop Schedule Algebra A=(S,Phi,w,rho,g,sigma,pi) and prior empirical
results, design a small CPU-trainable recurrent attention architecture within the
bounded grammar and a concrete executable training mixture plus a 20M-token
prospective curriculum plan. Predict measurable development/OOD accuracy, exact
unique parameter count, and exact visit count before any model training runs.
Solve all ten probe instances exactly. Distinguish exact probe solutions, structural
guarantees, and uncertain empirical accuracy forecasts, citing the provided source
excerpts and accounting for prior null results.
Output EXACTLY TWO sections separated by these literal delimiter lines:
===JSON_METADATA===
One strict JSON object matching the exact keys of `illustrative_response_contract`
(with `scientific_print` set to "" because the full mathematical rationale follows below):
  architecture, recipe, scale_recipe, predictions, probe_answers,
  scientific_print, decision_proxy, falsifiers.
===MARKDOWN_BODY===
Extensive public mathematical architecture rationale (500 to 2,200 words, clean
Markdown, no outer code fences): equations, competing designs, task-conditioned
data/supervision recipe, 20M-token curriculum justification, parameter/visit
accounting, and failure analysis."""
CONTRACT = {
    "architecture": {
        "S": ["x","h","z"],
        "Phi": ["m0","m1"],
        "symbols": {
            "L": {"module":"m0","reads":["x","h","z"],"writes":"h"},
            "H": {"module":"m1","reads":["h","z"],"writes":"z"},
        },
        "w": "(L^2.H)^2",
        "rho": {"m0":{"alpha":"1","beta":"1"},"m1":{"alpha":"1","beta":"1/2"}},
        "g": {"last_k":6},
        "sigma": [1,3,5],
        "pi": {"persistent":[],"detached":[]},
        "readout":"z","width":32,
    },
    "recipe": {"weights":{f:125 for f in FAMILIES},"curriculum":"mixed","trace_weight":"1/4"},
    "scale_recipe":{"target_unique_tokens":20000000,
                    "lanes":[{"source":"independent_work_problems","unique_tokens":20000000,
                              "repeat_cap":2,"objective":"verified_response",
                              "verification":"independent exact answer oracle and leakage audit",
                              "holdout_rule":"reserve structurally disjoint problem families"}]},
    "predictions":{"candidate_dev":0.35,"candidate_ood":0.25,"baseline_dev":0.3,"baseline_ood":0.2,
                   "candidate_target_family_ood":0.4,"expected_unique_parameters":27552,"expected_visits":6},
    "probe_answers":{"REPLACE_WITH_EVERY_ACTUAL_PROBE_ID":0},
    "scientific_print":"350 to 2500 words, mathematical derivation, competing designs, task-conditioned recipe, constraints and failure analysis.",
    "decision_proxy":"10 to 100 words before experiment.",
    "falsifiers":["One or more specific observable outcomes that would disconfirm the hypothesis."],
}
RULES = """The example is illustrative, not an empirical result or mandatory
design. x is immutable input, h/z are two slots each. Each physical module is
the same trainable attention+MLP schema. Use canonical module IDs m0..m3,
at most four modules, 2..12 expanded visits, <=8 symbols. Read sets explicit
and include write register; only h/z writable. Dot-separated schedule words,
parentheses and integer powers 1..12. Width 16/32/48/64. Residual coefficients
each in {1,3/4,1/2,1/4}, expressed as strings. Each residual sublayer uses
alpha*old+beta*update. Last-k gradient suffix; zero-based loss sites in that
suffix including final readout. No cross-example carry. Every module and
symbol must appear; final visit writes the declared readout. Parameter count
P=(128+160+4+2+32)*d+32+K*(8*d*d+11*d). Predict parameters and visits exactly.
Input is padded integer tokens, 128 vocabulary, 160 maximum context.
The baseline has the same physical module count, width and visit count, uses
cyclic dispatch to the chosen readout stream, all three registers read,
unit residuals, full gradient, and the same registered loss sites. Four
cells AA, AB, BA, BB compare candidate/baseline architecture and candidate/uniform
recipe. Uniform recipe has all eight family weights 125, mixed depth, no
intermediate loss. The proposed recipe uses integer permille weights summing
to 1000, mixed or easy_then_hard curriculum, trace_weight encoded
as one of the strings 0, 1/4, 1/2, 1. Nonzero trace weight requires a
nonfinal supervision site. Trace-capable families use independently computed
algorithm prefixes, aligned to visit fraction; DAG and retention final-only.
Accuracy forecasts are probabilities 0..1, macro across all families except
the named target family forecast. Probe answers are integer classes 0..31.
Scale recipe is a planning target, not evidence that the quota exists:
allocate unique tokens exactly, use 1..4 repeat cap, explicit verifier and
holdout rule, objective next_token/verified_response/intermediate/preference.
No protected gold or Fable-derived training material. Cite source excerpts
for design decisions. Report uncertainty and prior nulls; do not presume
recurrence or curriculum wins."""


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as h:
        json.dump(obj,h,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        h.write("\n")


def local(path):
    path=Path(path).resolve()
    if not path.is_relative_to(RUN_ROOT.resolve()):
        raise ValueError("research artifacts must remain under runs/lsa_wr01")
    return path


def check_hash(record,key):
    value=record[key]
    if digest({k:v for k,v in record.items() if k!=key})!=value:
        raise ValueError("artifact digest mismatch: "+key)


def prepare(args):
    dest=local(args.out)
    dest.mkdir(parents=True,exist_ok=False)
    protocol={"steps":args.steps,"count":args.count,"eval_count":args.eval_count,
              "batch_size":args.batch_size,"seeds":args.seeds,"wall_seconds":args.wall_seconds}
    if not (1<=args.steps<=1000 and 2<=args.count<=256 and 2<=args.eval_count<=128
            and 1<=args.batch_size<=32 and 1<=len(args.seeds)<=5 and len(set(args.seeds))==len(args.seeds)
            and 1<=args.wall_seconds<=7200):
        raise ValueError("bounded training protocol")
    planned=pack(args.data_seed,args.count,args.eval_count)
    data_sha256={k:digest(v) for k,v in planned.items()}
    reserved={r["id"] for rows in planned.values() for r in rows}
    rng=random.Random(args.probe_seed)
    from datagoblin.training_gym.lsa_wr01_work import case, encode
    probes=[]; gold={}
    for f in FAMILIES+(args.family,args.family):
        for _ in range(100):
            x=case(f,rng.choice((3,4,5)),rng)
            key=digest([f,x])
            if key not in gold and key not in reserved:
                break
        else:
            raise ValueError("probe domain exhausted")
        ans,trace=solve(f,x)
        if ans!=independent(f,x):
            raise AssertionError("probe oracle disagreement")
        probes.append(public({"id":key,"family":f,"depth":len(trace) if trace else len(x.get("weights",x.get("intervals",[]))),
                              "input":x,"tokens":encode(f,x)}))
        gold[key]=ans
    prior=None
    if args.prior_report:
        report=read(local(args.prior_report))
        previous=read(local(args.prior_frozen))
        check_hash(previous,"frozen_sha256")
        if report["frozen_sha256"]!=previous["frozen_sha256"] or previous["data_seed"]==args.data_seed:
            raise ValueError("follow-up requires exact prior and a fresh evaluation seed")
        prior={"frozen_proposal":previous["proposal"],"independent_observations":report["factorial_and_forecast"],
               "planned_cells":report["planned_cells"],"completed_cells":report["completed_cells"],
               "scope":"prior public development outcomes; no task gold, no sealed evaluation"}
    host={"schema":SCHEMA,"gold":gold,"data_seed":args.data_seed,"protocol":protocol,
          "data_sha256":data_sha256}
    host["host_sha256"]=digest(host)
    source=read(args.source_context)
    packet={"schema":SCHEMA,"target_family":args.family,"architecture_source_pin":LSA_PIN,
            "source_context":source,"source_context_sha256":digest(source),
            "work_problem_contracts":DESCRIPTIONS,"probes":probes,"depths":DEPTHS,
            "trace_families":sorted(TRACE_FAMILIES),"allowed_scale_sources":SOURCE_LANES,
            "scale_target":args.scale_target,"training_protocol":protocol,"host_sha256":host["host_sha256"],
            "prior":prior,"rules":RULES,"illustrative_response_contract":CONTRACT,
            "custody":"research_only","training_eligible":False}
    user_text = json.dumps(packet, indent=2, sort_keys=True, ensure_ascii=False)
    cid_digest = digest({"system": SYSTEM, "user": user_text})[:28]
    request={"schema":SCHEMA,"packet":packet,"effort":args.effort,"max_tokens":args.max_tokens,
             "requests":[{"custom_id":"lsawr01_"+cid_digest,"root_id":args.family,
                          "system":SYSTEM,"user":user_text}]}
    request["request_sha256"]=digest(request)
    write(dest/"request.json",request)
    write(dest/"host.json",host)
    print(json.dumps({"request_sha256":request["request_sha256"],"root":args.family,
                      "probes":len(probes),"request":str(dest/"request.json")},indent=2))


def ledger(path):
    from datagoblin.training_gym.dg_cotp_02.budget import BudgetLedger
    path=Path(path)
    if not path.is_file():
        raise ValueError("existing reconciled shared ledger required; no new ledger")
    return BudgetLedger(path,cap_micro_usd=int(read(path)["cap_micro_usd"]))


def submit(args):
    from datagoblin.training_gym.dg_cotp_02.budget import estimate_max_cost_micro_usd
    from datagoblin.training_gym.dg_cotp_02.fable_client import submit_fable_batch
    request=read(local(args.request));check_hash(request,"request_sha256")
    if not args.confirm_paid or args.approved_sha!=request["request_sha256"]:
        raise PermissionError("explicit reviewed request approval required")
    l=ledger(args.ledger)
    req=request["requests"][0]
    if l.has_request(req["custom_id"]):
        raise ValueError("already reserved; reconcile, do not retry")
    cost=estimate_max_cost_micro_usd(input_tokens_est=max(256,int((len(req["system"])+len(req["user"]))/3.2)),
                                     max_output_tokens=request["max_tokens"],mode="batch")
    if cost>int(args.max_new_usd*1000000) or cost>l.summary()["remaining_usable_micro_usd"]:
        raise ValueError("reservation exceeds approved cap or remaining usable budget")
    print(json.dumps(submit_fable_batch(ledger=l,wave_name="lsa_wr01",requests_spec=[req],
                                       out_dir=local(args.out),effort=request["effort"],
                                       max_tokens=request["max_tokens"]),indent=2))


def submit_wave(args):
    from datagoblin.training_gym.dg_cotp_02.budget import estimate_max_cost_micro_usd
    from datagoblin.training_gym.dg_cotp_02.fable_client import submit_fable_batch
    if not args.confirm_paid:
        raise PermissionError("explicit paid confirmation required")
    if len(args.requests) != len(args.approved_shas) or not args.requests:
        raise ValueError("each request file must have a matching approved_sha")
    l = ledger(args.ledger)
    specs = []
    effort = None
    max_tokens = None
    total_est = 0
    for rpath, expected_sha in zip(args.requests, args.approved_shas):
        request = read(local(rpath))
        check_hash(request, "request_sha256")
        if request["request_sha256"] != expected_sha:
            raise PermissionError(f"request sha mismatch for {rpath}")
        if effort is None:
            effort = request["effort"]
            max_tokens = request["max_tokens"]
        elif request["effort"] != effort or request["max_tokens"] != max_tokens:
            raise ValueError("all requests in a parallel wave must share effort and max_tokens")
        req = request["requests"][0]
        if l.has_request(req["custom_id"]):
            raise ValueError(f"already reserved: {req['custom_id']}; reconcile, do not retry")
        total_est += estimate_max_cost_micro_usd(
            input_tokens_est=max(256, int((len(req["system"]) + len(req["user"])) / 3.2)),
            max_output_tokens=max_tokens,
            mode="batch",
        )
        specs.append(req)
    if total_est > int(args.max_new_usd * 1000000) or total_est > l.summary()["remaining_usable_micro_usd"]:
        raise ValueError(f"wave reservation {total_est} exceeds approved cap or remaining usable budget")
    print(
        json.dumps(
            submit_fable_batch(
                ledger=l,
                wave_name="lsa_wr01",
                requests_spec=specs,
                out_dir=local(args.out),
                effort=effort,
                max_tokens=max_tokens,
            ),
            indent=2,
        )
    )


def collect(args):
    """Archive the complete provider-returned bytes before parsing/reconciling.

    This cannot recover reasoning withheld by the API. Never log API keys.
    No resubmit on timeout; use the same batch ID. Raw results research-only.
    """
    import time
    import httpx
    from datagoblin.training_gym.dg_cotp_02.budget import load_anthropic_api_key
    from datagoblin.training_gym.dg_cotp_02.fable_client import _anthropic_headers
    l=ledger(args.ledger)
    batch=l.data["batches"].get(args.batch_id)
    if (not batch or batch["wave"]!="lsa_wr01" or not re.fullmatch(r"msgbatch_[A-Za-z0-9]+",args.batch_id)
            or not all(cid.startswith("lsawr01_") for cid in batch["custom_ids"])):
        raise ValueError("foreign batch")
    out=local(args.out);out.mkdir(parents=True,exist_ok=True)
    rawpath=out/f"raw_{args.batch_id}.jsonl.gz"
    resultpath=out/f"results_{args.batch_id}.json"
    if resultpath.exists():
        existing=read(resultpath)
        if not rawpath.exists() or sha256(gzip.decompress(rawpath.read_bytes())).hexdigest()!=existing["raw_sha256"]:
            raise ValueError("raw archive absent or changed")
        print(json.dumps({"status":"already_collected","batch_id":args.batch_id,"archive_sha256":existing["raw_sha256"]}))
        return
    if rawpath.exists():
        raw=gzip.decompress(rawpath.read_bytes())
    else:
        url=f"https://api.anthropic.com/v1/messages/batches/{args.batch_id}"
        headers=_anthropic_headers(load_anthropic_api_key())
        deadline=time.monotonic()+max(0,int(getattr(args,"max_wait",0)))
        with httpx.Client(timeout=60.0,follow_redirects=False) as client:
            while True:
                status=client.get(url,headers=headers)
                status.raise_for_status()
                state=status.json()
                if state.get("processing_status")=="ended":
                    break
                if time.monotonic()>=deadline:
                    print(json.dumps({"batch_id":args.batch_id,"status":state.get("processing_status")}))
                    return
                time.sleep(10.0)
            response=client.get(url+"/results",headers=headers,timeout=120.0)
            response.raise_for_status()
            raw=response.content
        with rawpath.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
    rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows)!=len(batch["custom_ids"]) or {r["custom_id"] for r in rows}!=set(batch["custom_ids"]):
        raise ValueError("batch result IDs mismatch; raw bytes retained")
    records={}
    for row in rows:
        cid=row["custom_id"];r=row["result"];kind=r["type"]
        message=r.get("message",{});usage=message.get("usage",{})
        status="succeeded" if kind=="succeeded" else kind
        cost=l.reconcile_request(custom_id=cid,status=status,usage=usage if usage else None,
                                 provider_message_id=message.get("id"))
        records[cid]={"custom_id":cid,"status":status,"message_id":message.get("id"),
                      "stop_reason":message.get("stop_reason"),"usage":usage,
                      "visible_text":"\n".join(b.get("text","") for b in message.get("content",[])
                                               if b.get("type")=="text"),
                      "returned_block_types":[b.get("type") for b in message.get("content",[])],
                      "cost_micro_usd":cost}
    write(resultpath,{"batch_id":args.batch_id,"raw_sha256":sha256(raw).hexdigest(),"records":records,
                      "custody":"research_only","training_eligible":False})
    print(json.dumps({"batch_id":args.batch_id,"records":len(records),"results_path":str(resultpath),
                      "ledger_summary":l.summary()},indent=2))


def freeze(args):
    request=read(local(args.request));check_hash(request,"request_sha256")
    host=read(local(args.host));check_hash(host,"host_sha256")
    packet=request["packet"]
    if packet["host_sha256"]!=host["host_sha256"] or packet["training_protocol"]!=host["protocol"]:
        raise ValueError("host/protocol mismatch")
    cid=request["requests"][0]["custom_id"]
    if args.mock:
        p=json.loads(json.dumps(CONTRACT))
        p["scale_recipe"]["target_unique_tokens"]=packet["scale_target"]
        p["scale_recipe"]["lanes"][0]["unique_tokens"]=packet["scale_target"]
        p["probe_answers"]={k:0 for k in host["gold"]}
        p["scientific_print"]="Offline synthetic fixture for integration testing; no provider was called. "*50
        p["decision_proxy"]="Use a fixed synthetic proposal to check the full offline research workflow."
        provenance={"kind":"operator_mock","training_eligible":False}
    else:
        if not args.results:
            raise ValueError("complete provider result required")
        result=read(local(args.results));row=result["records"][cid]
        rawfile=local(args.results).parent/f"raw_{result['batch_id']}.jsonl.gz"
        if sha256(gzip.decompress(rawfile.read_bytes())).hexdigest()!=result["raw_sha256"]:
            raise ValueError("provider archive mismatch")
        if row["status"]!="succeeded" or row["stop_reason"]!="end_turn":
            raise ValueError("incomplete provider response retained in raw archive")
        from datagoblin.training_gym.dg_cotp_02.fable_client import extract_json_object
        vis = row["visible_text"]
        if DELIM_JSON in vis and DELIM_MD in vis:
            after_json = vis.split(DELIM_JSON, 1)[1]
            json_part, md_part = after_json.split(DELIM_MD, 1)
            p = extract_json_object(json_part.strip())
            if md_part.strip():
                p["scientific_print"] = md_part.strip()
        else:
            p = extract_json_object(vis)
        provenance={"kind":"fable_research","message_id":row["message_id"],"raw_sha256":result["raw_sha256"],
                    "usage":row["usage"],"returned_block_types":row.get("returned_block_types",[]),
                    "training_eligible":False}
    v=validate_proposal(p,packet)
    ids=native_identity(p["architecture"],args.lsa_root)
    control=native_identity(baseline_arch(p["architecture"]),args.lsa_root)
    if ids["algebra_hash"]==control["algebra_hash"]:
        raise ValueError("candidate collapses to baseline under native LSA identity")
    record={"schema":SCHEMA,"request_sha256":request["request_sha256"],"host_sha256":host["host_sha256"],
            "target_family":packet["target_family"],"data_seed":host["data_seed"],
            "protocol":host["protocol"],"data_sha256":host["data_sha256"],"proposal":p,
            "validation":v,"identity":ids,"baseline_identity":control,
            "provenance":provenance,"custody":"research_only","training_eligible":False}
    record["frozen_sha256"]=digest(record)
    out=local(args.out);out.mkdir(parents=True,exist_ok=False)
    write(out/"frozen.json",record)
    # Exact task scoring happens after proposal is frozen. No provider answer used as a label.
    scored=[]
    for x in packet["probes"]:
        truth=solve(x["family"],x["input"])[0]
        if truth!=host["gold"][x["id"]] or truth!=independent(x["family"],x["input"]):
            raise AssertionError("probe oracle mismatch")
        scored.append({"id":x["id"],"family":x["family"],"correct":p["probe_answers"][x["id"]]==truth})
    write(out/"probe_score.json",{"frozen_sha256":record["frozen_sha256"],"correct":sum(r["correct"] for r in scored),
                                  "count":len(scored),"rows":scored})
    print(json.dumps({"frozen_sha256":record["frozen_sha256"],"correct_probes":sum(r["correct"] for r in scored),
                      "total_probes":len(scored),"algebra_hash":ids["algebra_hash"]}))


def train(args):
    from datagoblin.training_gym.lsa_wr01_model import tournament
    frozen=read(local(args.frozen));check_hash(frozen,"frozen_sha256")
    if frozen["training_eligible"] is not False:
        raise PermissionError("invalid custody")
    p=frozen["protocol"]
    r=tournament(frozen,args.lsa_root,local(args.out),**p,data_seed=frozen["data_seed"])
    print(json.dumps({k:v for k,v in r.items() if k!="results"},indent=2))


def export(args):
    out=local(args.out);out.mkdir(parents=True,exist_ok=False)
    rows=build(args.split,args.count,args.seed)
    for name,values in (("public.jsonl",[public(r) for r in rows]),
                        ("gold.jsonl",[{"id":r["id"],"answer":r["answer"],"trace":r["trace"]} for r in rows])):
        with (out/name).open("x",encoding="utf-8") as h:
            for r in values:h.write(canonical(r)+"\n")
    write(out/"manifest.json",{"schema":SCHEMA,"split":args.split,"count":len(rows),"data_seed":args.seed,
                              "depths":DEPTHS[args.split],"teacher_data_included":False,
                              "training_admission":"pending_independent_review" if args.split=="train" else "evaluation_only",
                              "sha256":{n:sha256((out/n).read_bytes()).hexdigest() for n in ("public.jsonl","gold.jsonl")}})
    print(json.dumps({"rows":len(rows),"split":args.split}))


def main():
    ap=argparse.ArgumentParser(description=__doc__);sp=ap.add_subparsers(dest="command",required=True)
    a=sp.add_parser("prepare");a.set_defaults(fn=prepare)
    a.add_argument("--family",choices=FAMILIES,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--source-context",type=Path,default=SOURCE_CONTEXT)
    a.add_argument("--probe-seed",type=int,default=20261129);a.add_argument("--data-seed",type=int,default=13701)
    a.add_argument("--steps",type=int,default=100);a.add_argument("--count",type=int,default=32)
    a.add_argument("--eval-count",type=int,default=16);a.add_argument("--batch-size",type=int,default=8)
    a.add_argument("--seeds",nargs="+",type=int,default=[137,163])
    a.add_argument("--wall-seconds",type=int,default=1200)
    a.add_argument("--scale-target",type=int,choices=[1000000,10000000,20000000,100000000],default=20000000)
    a.add_argument("--effort",choices=["low","medium","high"],default="medium")
    a.add_argument("--max-tokens",type=int,choices=[8192,12288,16384,24576,36000],default=16384)
    a.add_argument("--prior-report",type=Path);a.add_argument("--prior-frozen",type=Path)
    a=sp.add_parser("submit");a.set_defaults(fn=submit)
    a.add_argument("--request",type=Path,required=True);a.add_argument("--approved-sha",required=True)
    a.add_argument("--ledger",type=Path,required=True);a.add_argument("--max-new-usd",type=Decimal,required=True)
    a.add_argument("--confirm-paid",action="store_true");a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("submit-wave");a.set_defaults(fn=submit_wave)
    a.add_argument("--requests",type=Path,nargs="+",required=True)
    a.add_argument("--approved-shas",nargs="+",required=True)
    a.add_argument("--ledger",type=Path,required=True);a.add_argument("--max-new-usd",type=Decimal,required=True)
    a.add_argument("--confirm-paid",action="store_true");a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("collect");a.set_defaults(fn=collect)
    a.add_argument("--ledger",type=Path,required=True);a.add_argument("--batch-id",required=True)
    a.add_argument("--max-wait",type=int,default=0)
    a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("freeze");a.set_defaults(fn=freeze)
    a.add_argument("--request",type=Path,required=True);a.add_argument("--host",type=Path,required=True)
    a.add_argument("--results",type=Path);a.add_argument("--mock",action="store_true")
    a.add_argument("--lsa-root",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("train");a.set_defaults(fn=train)
    a.add_argument("--frozen",type=Path,required=True);a.add_argument("--lsa-root",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("export");a.set_defaults(fn=export)
    a.add_argument("--split",choices=list(DEPTHS),required=True);a.add_argument("--count",type=int,default=32)
    a.add_argument("--seed",type=int,default=13701);a.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.command=="prepare" and bool(args.prior_report)!=bool(args.prior_frozen):
        raise ValueError("both prior artifacts required")
    args.fn(args)


if __name__=="__main__":
    main()
