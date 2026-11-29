"""One durable spend ledger and provider transport for every Fable master lane.

Only explicit reviewed plans can trigger generation. Historical committed
spend is carried into a new ledger from an operator-reconciled receipt.
No provider response is training eligible. No automatic retries.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import urllib.error
import urllib.request
from contextlib import contextmanager
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from .allocation import enforce as enforce_allocation
from .allocation import report as allocation_report
from .packets import MODEL, SCHEMA, canonical, digest, read, require, verify_plan, write

API = "https://api.anthropic.com"
KINDS = ("batch", "standard")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def dollars(value):
    d = Decimal(str(value)) * 1_000_000
    require(d.is_finite() and d >= 0 and d == d.to_integral_value(), "invalid micro-dollar amount")
    return int(d)


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as h:
        h.write(data)
        h.flush()
        os.fsync(h.fileno())


def validate_rates(rates):
    require(isinstance(rates, dict) and rates.get("model") == MODEL, "reviewed Fable rates required")
    require(bool(rates.get("rate_evidence")) and bool(rates.get("api_version")), "rate/API evidence")
    for mode in KINDS:
        keys = {"input", "output", "cache_creation", "cache_read"}
        require(set(rates[mode]) == keys, "four explicit rates required")
        for value in rates[mode].values():
            d = Decimal(str(value))
            require(d.is_finite() and 0 <= d <= 10000, "invalid USD per million tokens")
        require(Decimal(str(rates[mode]["output"])) > 0, "output rate must be positive")
    return rates


def amount(rates, mode, usage):
    fields = {"input": "input_tokens", "output": "output_tokens",
              "cache_creation": "cache_creation_input_tokens", "cache_read": "cache_read_input_tokens"}
    total = Decimal(0)
    for k, field in fields.items():
        n = usage.get(field, 0)
        require(type(n) is int and n >= 0, "invalid provider token usage")
        total += Decimal(str(rates[mode][k])) * n
    return int(total.to_integral_value(rounding=ROUND_CEILING))


def reservation(rates, mode, count, max_tokens):
    require(type(count) is int and count >= 0, "invalid token count")
    padded = math.ceil(count * 1.25) + 256
    # No cache is requested; conservatively charge the highest input-class rate.
    inp = max(Decimal(str(rates[mode][k])) for k in ("input", "cache_creation", "cache_read"))
    total = padded * inp + max_tokens * Decimal(str(rates[mode]["output"]))
    return int(total.to_integral_value(rounding=ROUND_CEILING))


class Ledger:
    def __init__(self, path):
        self.path = Path(path).resolve()
        require(self.path.is_file(), "initialize one reconciled master ledger first")
        self.db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA synchronous=FULL")
        self.meta = self.configuration()
        require(self.meta["schema"] == SCHEMA, "ledger schema")
        validate_rates(self.meta["rates"])

    def configuration(self):
        return json.loads(self.db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])

    @classmethod
    def create(cls, path, *, cap, reserve, historical, evidence, rates):
        rates = validate_rates(rates)
        require(0 <= historical < cap and 0 < reserve < cap-historical, "invalid reconciled budget")
        raw = Path(evidence).read_bytes()
        note = json.loads(raw)
        require(note.get("all_prior_usage_reconciled") is True
                and note.get("legacy_runners_stopped") is True
                and note.get("historical_committed_micro_usd") == historical
                and note.get("provider_limit_confirmed") is True, "reconciliation attestation required")
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        db = sqlite3.connect(path)
        try:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE submissions(id TEXT PRIMARY KEY, mode TEXT NOT NULL,
                status TEXT NOT NULL, batch_id TEXT UNIQUE, archive_dir TEXT NOT NULL);
            CREATE TABLE requests(id TEXT PRIMARY KEY, submission_id TEXT NOT NULL REFERENCES submissions(id),
                campaign TEXT NOT NULL, native_id TEXT NOT NULL, payload_hash TEXT NOT NULL UNIQUE,
                mode TEXT NOT NULL, status TEXT NOT NULL, reserved INTEGER NOT NULL, actual INTEGER,
                message_id TEXT UNIQUE, result_sha TEXT);
            """)
            meta = {"schema": SCHEMA, "cap": cap, "reserve": reserve, "historical": historical,
                    "reconciliation_sha256": sha_bytes(raw), "rates": rates}
            db.execute("INSERT INTO metadata VALUES(?,?)", ("config", canonical(meta)))
            db.commit()
        finally:
            db.close()
        return cls(path)

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")

    def status(self):
        config = self.configuration()
        cap = config["cap"]
        reserve = config["reserve"]
        historical = config["historical"]
        spent, held = self.db.execute(
            "SELECT COALESCE(SUM(actual),0),COALESCE(SUM(CASE WHEN actual IS NULL THEN reserved ELSE 0 END),0) "
            "FROM requests"
        ).fetchone()
        total = historical + spent + held
        return {"historical_micro_usd": historical, "reconciled_new_micro_usd": spent,
                "held_micro_usd": held, "committed_micro_usd": total, "cap_micro_usd": cap,
                "reserve_micro_usd": reserve,
                "available_micro_usd": max(0, cap - reserve - total),
                "over_cap": total > cap - reserve,
                "requests": dict(self.db.execute("SELECT status,COUNT(*) FROM requests GROUP BY status")),
                "submissions": [dict(r) for r in self.db.execute(
                    "SELECT id,mode,status,batch_id FROM submissions ORDER BY rowid")],
                "training_eligible": False, "protected_allocation": allocation_report(self)}

    def reserve(self, submission, mode, jobs, costs, directory, local_cap):
        require(mode in KINDS and len(jobs) == len(costs), "reservation shape")
        require(0 < sum(costs) <= local_cap, "per-submission authorization exceeded")
        with self.transaction():
            s = self.status()
            require(not s["over_cap"] and sum(costs) <= s["available_micro_usd"], "master budget exhausted")
            enforce_allocation(self, jobs, costs, s["committed_micro_usd"])
            self.db.execute("INSERT INTO submissions VALUES(?,?,?,?,?)",
                            (submission, mode, "reserved_uncertain", None, str(directory)))
            for job, cost in zip(jobs, costs, strict=True):
                # Cross-campaign duplicate prompt bodies are held too; a new
                # experimental repeat must explicitly change the native packet.
                self.db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (job["id"], submission, job["campaign"], job["native_id"],
                     digest([job["system"], job["user"]]), mode, "reserved", cost, None, None, None))

    def bind_batch(self, submission, batch_id):
        require(re.fullmatch(r"msgbatch_[A-Za-z0-9_-]+", batch_id) is not None, "batch identity")
        with self.transaction():
            row = self.submission(submission)
            require(row["mode"] == "batch" and row["batch_id"] in (None, batch_id), "batch binding conflict")
            self.db.execute("UPDATE submissions SET status='submitted',batch_id=? WHERE id=?",
                            (batch_id, submission))

    def submission(self, submission):
        row = self.db.execute("SELECT * FROM submissions WHERE id=?", (submission,)).fetchone()
        require(row is not None, "unknown submission")
        return dict(row)

    def requests(self, submission):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM requests WHERE submission_id=? ORDER BY rowid", (submission,))]

    def settle(self, submission, normalized):
        with self.transaction():
            existing = {r["id"]: r for r in self.requests(submission)}
            require(set(existing) == {r["id"] for r in normalized} and len(existing) == len(normalized),
                    "response IDs do not match reservations")
            for row in normalized:
                old = existing[row["id"]]
                status = row["status"]
                cost = row["cost_micro_usd"]
                h = digest(row)
                if old["result_sha"] is not None:
                    require(old["result_sha"] == h, "result changed after settlement")
                    continue
                if cost is not None:
                    require(type(cost) is int and cost >= 0, "invalid charge")
                self.db.execute("UPDATE requests SET status=?,actual=?,message_id=?,result_sha=? WHERE id=?",
                                (status, cost, row.get("message_id"), h, row["id"]))
            self.db.execute("UPDATE submissions SET status=? WHERE id=?",
                            ("collected_held" if any(r["cost_micro_usd"] is None for r in normalized)
                             else "collected", submission))

    def close(self):
        self.db.close()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Provider:
    def __init__(self, api_version):
        self.key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        require(bool(self.key), "set ANTHROPIC_API_KEY in the operator environment")
        self.version = api_version
        self.opener = urllib.request.build_opener(NoRedirect())

    def call(self, method, path, body=None):
        require(path.startswith("/v1/messages"), "fixed Anthropic endpoint")
        payload = None if body is None else canonical(body).encode()
        request = urllib.request.Request(API+path, data=payload, method=method, headers={
            "x-api-key": self.key, "anthropic-version": self.version, "content-type": "application/json"})
        # No retry and no cross-origin redirect with credentials.
        try:
            with self.opener.open(request, timeout=180) as response:
                return response.status, response.read(128*1024*1024+1)
        except urllib.error.HTTPError as e:
            return e.code, e.read(128*1024*1024+1)


def params(job):
    return {"model": MODEL, "system": job["system"], "messages": [{"role":"user","content":job["user"]}],
            "max_tokens": job["max_tokens"], "output_config": {"effort":job["effort"]}}


def count_tokens(provider, job):
    p = params(job)
    p.pop("max_tokens")
    status, raw = provider.call("POST", "/v1/messages/count_tokens", p)
    require(status == 200, "provider count_tokens failed")
    result = json.loads(raw)
    n = result["input_tokens"]
    require(type(n) is int and n >= 0, "invalid count result")
    return n


def require_approval(plan, approved, public_review, execute):
    verify_plan(plan)
    require(execute and approved == plan["plan_sha256"], "exact reviewed plan approval and --execute required")
    require(public_review.get("plan_sha256") == approved
            and public_review.get("public_inputs_reviewed") is True
            and public_review.get("no_gold_or_sealed") is True
            and public_review.get("provider_use_authorized") is True
            and bool(public_review.get("reviewer")), "public-prompt review attestation required")


def submit(ledger, plan, *, archive, approved, public_review, execute, local_cap,
           mode="batch", provider=None):
    require_approval(plan, approved, public_review, execute)
    require(mode in KINDS, "transport mode")
    jobs = plan["jobs"]
    require(mode != "standard" or len(jobs) == 1, "standard transport handles one dependent turn")
    provider = provider or Provider(ledger.meta["rates"]["api_version"])
    rates = ledger.meta["rates"]
    directory = Path(archive).resolve() / plan["plan_sha256"]
    directory.mkdir(parents=True, exist_ok=False)
    counts = [count_tokens(provider, j) for j in jobs]
    costs = [reservation(rates, mode, n, j["max_tokens"]) for j,n in zip(jobs, counts, strict=True)]
    write(directory/"plan.json", plan)
    write(directory/"public_review.json", public_review)
    write(directory/"reservation.json", {"counts": counts, "costs_micro_usd": costs, "mode": mode})
    payload = ({"requests":[{"custom_id":j["id"],"params":params(j)} for j in jobs]}
               if mode=="batch" else params(jobs[0]))
    write(directory/"provider_request.json", payload)
    ledger.reserve(plan["plan_sha256"],mode,jobs,costs,directory,local_cap)
    # A timeout or ambiguous error leaves the full reservation in place.
    status, raw = provider.call("POST","/v1/messages/batches" if mode=="batch" else "/v1/messages",payload)
    write_bytes(directory/"submission_response.raw",raw)
    write(directory/"submission_status.json",{"status":status,"raw_sha256":sha_bytes(raw)})
    require(status in (200,201) and len(raw)<=128*1024*1024,"provider submission not confirmed; reservation held")
    if mode=="batch":
        batch_id = json.loads(raw)["id"]
        ledger.bind_batch(plan["plan_sha256"],batch_id)
        return {"submission":plan["plan_sha256"],"batch_id":batch_id,"status":"submitted"}
    row={"custom_id":jobs[0]["id"],"result":{"type":"succeeded","message":json.loads(raw)}}
    return settle_raw(ledger,plan["plan_sha256"],canonical(row).encode()+b"\n")


def normalize_result(row, job, rates, mode):
    require(row["custom_id"]==job["id"],"raw request identity")
    r=row["result"]
    typ=r["type"]
    msg=r.get("message",{})
    usage=msg.get("usage",{})
    content=msg.get("content",[])
    require(isinstance(content,list),"provider content block list")
    charge=None
    if typ=="succeeded":
        require(msg.get("model")==MODEL,"provider model mismatch; reservation held")
        require(isinstance(msg.get("id"),str) and bool(msg["id"]),"provider message ID")
        require("input_tokens" in usage and "output_tokens" in usage,"usage missing; reservation held")
        charge=amount(rates,mode,usage)
    thinking=usage.get("output_tokens_details") or {}
    return {"id":job["id"],"custom_id":job["native_id"],"campaign":job["campaign"],
            "root_id":job["root_id"],"status":typ,"message_id":msg.get("id"),"model":msg.get("model"),
            "stop_reason":msg.get("stop_reason"),"usage":usage,"cost_micro_usd":charge,
            "billed_thinking_tokens":thinking.get("thinking_tokens"),
            "visible_text":"\n".join(b.get("text","") for b in content if b.get("type")=="text"),
            "returned_block_types":[b.get("type") for b in content],
            "returned_thinking_chars":sum(len(b.get("thinking") or "") for b in content if b.get("type")=="thinking"),
            "raw_row_sha256":digest(row),"custody":"research_only","training_eligible":False}


def settle_raw(ledger, submission, raw):
    info=ledger.submission(submission)
    directory=Path(info["archive_dir"])
    plan=read(directory/"plan.json")
    require(plan["plan_sha256"]==submission and digest({k:v for k,v in plan.items() if k!="plan_sha256"})==submission,
            "archived plan changed")
    # Exact bytes are persisted before any decoding or normalization.
    raw_path=directory/"provider_results.jsonl.gz"
    if raw_path.exists():
        require(gzip.decompress(raw_path.read_bytes())==raw,"raw archive conflict")
    else:
        write_bytes(raw_path,gzip.compress(raw,mtime=0))
    rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    jobs={j["id"]:j for j in plan["jobs"]}
    require(len(rows)==len(jobs) and {r["custom_id"] for r in rows}==set(jobs),"provider result ID mismatch")
    results=[normalize_result(r,jobs[r["custom_id"]],ledger.meta["rates"],info["mode"]) for r in rows]
    ledger.settle(submission,results)
    report={"submission":submission,"batch_id":info["batch_id"],"raw_sha256":sha_bytes(raw),
            "records":results,"custody":"research_only","training_eligible":False}
    target=directory/"results.json"
    if target.exists():
        require(read(target)==report,"normalized archive conflict")
    else:
        write(target,report)
    return {"submission":submission,"status":ledger.submission(submission)["status"],"records":len(results),
            "raw_sha256":report["raw_sha256"],"ledger":ledger.status()}


def collect(ledger, submission, provider=None):
    info=ledger.submission(submission)
    directory=Path(info["archive_dir"])
    raw_path=directory/"provider_results.jsonl.gz"
    if raw_path.exists():
        return settle_raw(ledger,submission,gzip.decompress(raw_path.read_bytes()))
    if info["mode"]=="standard":
        status=read(directory/"submission_status.json")
        require(status["status"] in (200,201),"standard result unconfirmed")
        raw=(directory/"submission_response.raw").read_bytes()
        require(sha_bytes(raw)==status["raw_sha256"],"standard response digest")
        job=read(directory/"plan.json")["jobs"][0]
        return settle_raw(ledger,submission,canonical({"custom_id":job["id"],
            "result":{"type":"succeeded","message":json.loads(raw)}}).encode()+b"\n")
    if info["batch_id"] is None:
        # Only a durably archived successful submission can restore a missing binding.
        status=read(directory/"submission_status.json")
        raw=(directory/"submission_response.raw").read_bytes()
        require(status["status"] in (200,201) and sha_bytes(raw)==status["raw_sha256"],"unconfirmed submission")
        ledger.bind_batch(submission,json.loads(raw)["id"])
        info=ledger.submission(submission)
    provider=provider or Provider(ledger.meta["rates"]["api_version"])
    path="/v1/messages/batches/"+info["batch_id"]
    status, raw=provider.call("GET",path)
    require(status==200,"batch status failed")
    state=json.loads(raw)
    if state["processing_status"]!="ended":
        return {"submission":submission,"status":state["processing_status"],"batch_id":info["batch_id"]}
    status, raw=provider.call("GET",path+"/results")
    require(status==200 and len(raw)<=128*1024*1024,"batch results unavailable")
    return settle_raw(ledger,submission,raw)


def export_native(ledger, submission, out):
    """Return native IDs and untouched visible responses for independent graders.

    These are research receipts, not a training export or automatically
    accepted scientific decisions. Original raw bytes remain in the archive.
    """
    info=ledger.submission(submission)
    directory=Path(info["archive_dir"])
    report=read(directory/"results.json")
    raw=gzip.decompress((directory/"provider_results.jsonl.gz").read_bytes())
    require(sha_bytes(raw)==report["raw_sha256"],"archive digest")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    groups={}
    for row in report["records"]:
        groups.setdefault(row["campaign"],{})[row["custom_id"]]=row
    for name, rows in groups.items():
        dest=out/name
        dest.mkdir()
        write(dest/"native_results.json",rows)
        for row in rows.values():
            write_bytes(dest/(row["id"]+".visible.txt"),row["visible_text"].encode())
        if info["batch_id"]:
            write_bytes(dest/("raw_"+info["batch_id"]+".jsonl.gz"),gzip.compress(raw,mtime=0))
            write(dest/"lsa_results.json",{"batch_id":info["batch_id"],"raw_sha256":report["raw_sha256"],
                "records":rows,"custody":"research_only","training_eligible":False})
    return {"campaigns":{k:len(v) for k,v in groups.items()},"training_eligible":False}
