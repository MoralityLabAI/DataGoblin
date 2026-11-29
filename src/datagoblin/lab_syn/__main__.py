"""Prepare and verify source-pinned mathematical synthesis dockets.

Live generation is exclusively through the shared Fable master transport.
Finite answers are graded independently; general proofs remain unverified.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from fractions import Fraction
from pathlib import Path

from datagoblin.fable_master import packets as mp

from .work import QUESTIONS, RULES, SOURCES, TRACKS, build, solve

ROOT=Path(__file__).resolve().parents[3]
CID="LAB-SYN-01"
SCHEMA="dg.lab_syn01.v1"
SYSTEM=(
    "Act as a mathematical research collaborator studying recurrent computation. Develop a precise "
    "connection between the source contracts; do not assert unexecuted experiments, proofs, or novelty. "
    "State assumptions, distinguish proved results, finite evidence and conjectures, derive a theorem "
    "or counterexample, and propose a decisive native experiment and Lean formalization target. "
    "Use the public finite work problem to constrain the theory. Provider output is research-only."
)
ANSWER_CONTRACT={
    "packet_sha256":"COPY_PACKET_SHA",
    "exact_answers":"Object mapping every requested answer key to an exact rational string.",
    "claims":[{"id":"C1","statement":"Precise mathematical claim","hypotheses":["Explicit assumptions"],
               "status":"proof_candidate|counterexample_candidate|conjecture",
               "falsifier":"Concrete scope failure or discriminating witness","lean_target":"Formal statement or required definitions"}],
    "experiment":{"hypothesis":"Mechanism-level prediction","control":"Matched no-op/random/sham or symbolic control",
                  "metric":"Declared utility or measurement","independent_unit":"Root/lineage",
                  "cost_accounting":"Actual work and memory, not just nominal depth",
                  "falsifier":"Preregistered rejection criterion"},
    "data_recipe":{"generator":"Independent task generator","labels":"Independent exact or kernel-checked targets",
                   "supervision":"Intermediate/terminal and gradient visibility","holdout":"Reserved structure groups",
                   "admission":"No provider material; measure unique and loss-bearing tokens"},
}


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def reviewed_extra(path):
    if path is None:
        return []
    doc=mp.read(path)
    check(doc.get("schema")=="dg.lab_syn01.reviewed_context.v1" and doc.get("approved_for_actor") is True
          and doc.get("no_gold_or_sealed") is True and isinstance(doc.get("reviewer"),str)
          and bool(doc["reviewer"].strip()),"reviewed source context attestation required")
    rows=doc["sources"]
    check(isinstance(rows,list) and len(rows)<=24,"bounded context")
    for row in rows:
        check(set(row)=={"track","repository","commit","path","blob","note","rights_basis"},"reviewed source fields")
        check(row["track"] in TRACKS or row["track"]=="all","source track")
        check(re.fullmatch(r"[0-9a-f]{40}",row["commit"]) and re.fullmatch(r"[0-9a-f]{40}",row["blob"]),
              "source commit/blob identity")
        check(all(isinstance(row[k],str) and bool(row[k].strip()) for k in row),"nonempty source fields")
        check(len(row["note"])<=6000,"bounded source note")
    check(sum(len(r["note"]) for r in rows)<=48000,"total source note cap")
    return rows


def packet_for(track,seed,*,round_index=1,prior=None,extra=()):
    check(track in TRACKS and type(seed) is int and 0<=seed<2**63,"registered track and seed")
    check(round_index in (1,2) and (round_index==1)==(prior is None),"round contract")
    context=mp.read(ROOT/"configs"/"lab_syn_01"/"source_context.json")
    source=[x for x in context["sources"] if x["id"] in SOURCES[track]]
    fixture=build(track,seed)
    # Keys only, never exact values. Values are independently regenerated
    # by the host after freezing the response.
    keys=list(solve(track,fixture))
    p={"schema":SCHEMA,"track":track,"seed":seed,"round":round_index,
       "source_contracts":source,"reviewed_new_evidence":[x for x in extra if x["track"] in (track,"all")],
       "research_question":QUESTIONS[track],"work_problem":fixture,"work_contract":RULES[track],
       "answer_keys":keys,"previous_observation":prior,"response_contract":ANSWER_CONTRACT,
       "format":"===DECISION_JSON=== followed by a single JSON object, then ===SCIENTIFIC_PRINT=== "
                "followed by 1000–3000 words of mathematical derivations, limitations and testable propositions. "
                "Do not present a conjecture as a verified theorem.",
       "scope":"finite synthetic discovery fixture and prospective research; no sealed evaluation, no native performance claim",
       "custody":"research_only","training_eligible":False}
    p["packet_sha256"]=mp.digest(p)
    return p


def request(p):
    return {"custom_id":f"labsyn-r{p['round']}-"+p["packet_sha256"][:48],
            "root_id":p["track"]+":"+str(p["seed"]),"system":SYSTEM,"user":mp.canonical(p)}


def plan_for(out,packets,effort,max_tokens):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    bundle=mp.make_bundle(CID,[request(p) for p in packets],effort=effort,max_tokens=max_tokens)
    plan=mp.make_plan([bundle])
    for p in packets:
        mp.write(out/"public"/(p["track"]+".json"),p)
    mp.write(out/"bundle.json",bundle)
    mp.write(out/"plan.json",plan)
    return {"tracks":[p["track"] for p in packets],"requests":len(packets),
            "plan_sha256":plan["plan_sha256"],"paid_calls":0,"training_eligible":False}


def prepare(out,seed,tracks,effort,max_tokens,extra_context=None):
    check(bool(tracks) and len(set(tracks))==len(tracks) and set(tracks)<=set(TRACKS),"unique track selection")
    extra=reviewed_extra(extra_context)
    packets=[packet_for(track,seed+TRACKS.index(track),extra=extra) for track in tracks]
    return plan_for(out,packets,effort,max_tokens)


def check_packet(p):
    check(p.get("packet_sha256")==mp.digest({k:v for k,v in p.items() if k!="packet_sha256"}),"packet digest")
    check(p["schema"]==SCHEMA and p["custody"]=="research_only" and p["training_eligible"] is False,"packet custody")
    check(packet_for(p["track"],p["seed"],round_index=p["round"],prior=p["previous_observation"],
                     extra=p["reviewed_new_evidence"])==p,"packet regeneration mismatch")


def check_response(p,decision,printout,*,mock=False):
    check(set(decision)==set(ANSWER_CONTRACT),"exact response keys")
    check(decision["packet_sha256"]==p["packet_sha256"],"response packet ID")
    answers=decision["exact_answers"]
    check(isinstance(answers,dict) and set(answers)==set(p["answer_keys"]),"all answer keys required")
    for val in answers.values():
        check(isinstance(val,str) and len(val)<=100,"rational strings required")
        Fraction(val)
    claims=decision["claims"]
    check(isinstance(claims,list) and 1<=len(claims)<=8,"bounded claims")
    seen=set()
    for claim in claims:
        check(isinstance(claim,dict) and set(claim)==set(ANSWER_CONTRACT["claims"][0]),"claim schema")
        check(isinstance(claim["id"],str) and bool(claim["id"]) and claim["id"] not in seen,"unique claim ID")
        seen.add(claim["id"])
        check(claim["status"] in {"proof_candidate","counterexample_candidate","conjecture"},"candidate evidence class")
        check(isinstance(claim["hypotheses"],list) and bool(claim["hypotheses"])
              and all(isinstance(x,str) and 0<len(x)<=2000 for x in claim["hypotheses"]),"hypotheses")
        for k in ("statement","falsifier","lean_target"):
            check(isinstance(claim[k],str) and 0<len(claim[k])<=4000,"claim field")
    for k in ("experiment","data_recipe"):
        row=decision[k]
        check(isinstance(row,dict) and set(row)==set(ANSWER_CONTRACT[k]),"structured research proposal")
        check(all(isinstance(v,str) and 0<len(v)<=4000 for v in row.values()),"research proposal fields")
    check(isinstance(printout,str) and (mock or 1000<=len(printout.split())<=3000),"scientific print word count")


def parse(p,text):
    prefix="===DECISION_JSON===";marker="===SCIENTIFIC_PRINT==="
    check(text.lstrip().startswith(prefix) and text.count(marker)==1,"required delimiters")
    decision,prose=text.lstrip()[len(prefix):].split(marker)
    d=json.loads(decision.strip())
    check(isinstance(d,dict),"decision object")
    check_response(p,d,prose.strip())
    return d,prose.strip()


def read_provider(ledger_path,submission,p):
    from datagoblin.fable_master.transport import Ledger,normalize_result,sha_bytes
    ledger=Ledger(ledger_path)
    try:
        info=ledger.submission(submission)
        directory=Path(info["archive_dir"])
        plan=mp.read(directory/"plan.json")
        check(plan["plan_sha256"]==submission
              and mp.digest({k:v for k,v in plan.items() if k!="plan_sha256"})==submission,"archived plan digest")
        row=request(p)
        jobs=[j for j in plan["jobs"] if j["campaign"]==CID and j["native_id"]==row["custom_id"]]
        check(len(jobs)==1 and all(jobs[0][k]==row[k] for k in ("root_id","system","user")),"native request binding")
        job=jobs[0]
        report=mp.read(directory/"results.json")
        raw=gzip.decompress((directory/"provider_results.jsonl.gz").read_bytes())
        check(report["submission"]==submission and sha_bytes(raw)==report["raw_sha256"],"raw provider archive digest")
        matches=[r for r in report["records"] if r["id"]==job["id"]]
        reservations=[r for r in ledger.requests(submission) if r["id"]==job["id"]]
        raw_rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
        raw_matches=[r for r in raw_rows if r["custom_id"]==job["id"]]
        check(len(matches)==len(reservations)==len(raw_matches)==1,"unique provider result join")
        result=matches[0]
        check(result==normalize_result(raw_matches[0],job,ledger.meta["rates"],info["mode"]),"raw row normalization mismatch")
        check(reservations[0]["result_sha"]==mp.digest(result)
              and reservations[0]["actual"] is not None and result["status"]=="succeeded"
              and result["stop_reason"]=="end_turn","incomplete or unsettled response")
        return result["visible_text"],{"kind":"reconciled_fable","submission":submission,
              "message_id":result["message_id"],"raw_sha256":report["raw_sha256"],
              "result_sha256":mp.digest(result),"usage":result["usage"],"training_eligible":False}
    finally:
        ledger.close()


def mock_decision(p):
    return {"packet_sha256":p["packet_sha256"],"exact_answers":solve(p["track"],p["work_problem"]),
            "claims":[{"id":"mock","statement":"Fixture only.","hypotheses":["finite fixture"],
                       "status":"conjecture","falsifier":"fixture mismatch","lean_target":"fixture only"}],
            "experiment":dict.fromkeys(ANSWER_CONTRACT["experiment"],"offline fixture"),
            "data_recipe":dict.fromkeys(ANSWER_CONTRACT["data_recipe"],"offline fixture")}


def freeze(out,p,decision,prose,provenance):
    check_packet(p)
    check_response(p,decision,prose,mock=provenance["kind"]=="offline_mock")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    f={"schema":SCHEMA,"packet":p,"decision":decision,"scientific_print":prose,
       "provenance":provenance,"custody":"research_only","training_eligible":False}
    f["frozen_sha256"]=mp.digest(f)
    mp.write(out/"frozen.json",f)
    return f


def checked_frozen(path):
    f=mp.read(path)
    check(f["frozen_sha256"]==mp.digest({k:v for k,v in f.items() if k!="frozen_sha256"}),"frozen digest")
    check_packet(f["packet"])
    check_response(f["packet"],f["decision"],f["scientific_print"],mock=f["provenance"]["kind"]=="offline_mock")
    return f


def observation(f):
    p=f["packet"]
    gold=solve(p["track"],p["work_problem"])
    answers=f["decision"]["exact_answers"]
    scores={k:{"predicted":answers[k],"verified":v,"correct":Fraction(answers[k])==Fraction(v)}
            for k,v in gold.items()}
    obs={"schema":SCHEMA,"track":p["track"],"round":p["round"],"frozen_sha256":f["frozen_sha256"],
         "scores":scores,"correct":sum(v["correct"] for v in scores.values()),"total":len(scores),
         "theorem_status":"independent_proof_review_pending",
         "experiment_status":"native_experiment_not_executed",
         "evidence_class":"independently_recomputed_finite_fixture_only","training_eligible":False}
    obs["observation_sha256"]=mp.digest(obs)
    return obs


def observe(frozen,out):
    obs=observation(checked_frozen(frozen))
    mp.write(out,obs)
    return obs


def revise(frozen,obs_path,out,effort,max_tokens):
    f=checked_frozen(frozen)
    obs=mp.read(obs_path)
    check(f["packet"]["round"]==1 and obs==observation(f),"prior exact observation mismatch")
    p=f["packet"]
    prior={"decision":f["decision"],"finite_observation":obs,
           "scope":"prior discovery result; claims and native experiment remain unverified"}
    new=packet_for(p["track"],p["seed"]+1_000_003,round_index=2,prior=prior,extra=p["reviewed_new_evidence"])
    return plan_for(out,[new],effort,max_tokens)


def qualify(out,count=12):
    check(type(count) is int and 1<=count<=128,"bounded qualification")
    rows=[]
    for track in TRACKS:
        for i in range(count):
            p=build(track,20261129+i)
            result=solve(track,p)
            rows.append({"track":track,"seed":20261129+i,"fixture_sha256":mp.digest(p),"answers":result})
    doc={"schema":SCHEMA,"cases":len(rows),"track_count":len(TRACKS),"independent_checks_passed":True,
         "records":rows,"teacher_data_included":False,"training_ready":False}
    mp.write(out,doc)
    return {k:v for k,v in doc.items() if k!="records"}


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare");a.add_argument("--out",type=Path,required=True)
    a.add_argument("--seed",type=int,default=20261129);a.add_argument("--tracks",nargs="+",choices=TRACKS,default=list(TRACKS))
    a.add_argument("--extra-context",type=Path)
    a=sub.add_parser("qualify");a.add_argument("--out",type=Path,required=True);a.add_argument("--count",type=int,default=12)
    a=sub.add_parser("freeze");a.add_argument("--packet",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--ledger",type=Path);a.add_argument("--submission");a.add_argument("--mock",action="store_true")
    a=sub.add_parser("observe");a.add_argument("--frozen",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=sub.add_parser("revise");a.add_argument("--frozen",type=Path,required=True)
    a.add_argument("--observation",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    for name in ("prepare","revise"):
        a=sub.choices[name];a.add_argument("--effort",choices=("low","medium","high"),default="medium")
        a.add_argument("--max-tokens",type=int,choices=(16384,24576,36000,64000),default=24576)
    args=ap.parse_args()
    if args.command=="prepare":
        result=prepare(args.out,args.seed,args.tracks,args.effort,args.max_tokens,args.extra_context)
    elif args.command=="qualify":
        result=qualify(args.out,args.count)
    elif args.command=="freeze":
        p=mp.read(args.packet);check_packet(p)
        if args.mock:
            check(not args.ledger and not args.submission,"mock has no paid receipt")
            d=mock_decision(p);prose="Offline plumbing fixture only."
            prov={"kind":"offline_mock","training_eligible":False}
        else:
            check(args.ledger and args.submission,"reconciled master receipt required")
            text,prov=read_provider(args.ledger,args.submission,p);d,prose=parse(p,text)
        f=freeze(args.out,p,d,prose,prov);result={"frozen_sha256":f["frozen_sha256"],"provenance":prov}
    elif args.command=="observe":
        result=observe(args.frozen,args.out)
    else:
        result=revise(args.frozen,args.observation,args.out,args.effort,args.max_tokens)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
