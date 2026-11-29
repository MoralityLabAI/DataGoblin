"""Bounded loopback adapter for native GoblinBench/Research Verifiers clients.

A separately reviewed session grant authorizes only its public observation
stream. Every generation passes the shared durable master reservation path.
A session is single-use; an ambiguous generation stops it without retry.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from . import packets as p
from . import transport as t


def grant_check(grant, approved, execute):
    p.require(execute and p.digest(grant) == approved, "reviewed bridge grant and --execute required")
    e = p.campaign(grant["campaign"])
    p.require(e["adapter"] == "interactive" and e["commit"] == grant["native_commit"], "native harness pin")
    p.require(grant.get("public_inputs_reviewed") is True and grant.get("no_gold_or_sealed") is True
              and grant.get("provider_use_authorized") is True and bool(grant.get("reviewer")), "public session review")
    p.require(type(grant["max_calls"]) is int and 1 <= grant["max_calls"] <= 512, "session call cap")
    p.require(type(grant["max_new_micro_usd"]) is int and grant["max_new_micro_usd"] > 0, "session cost cap")
    p.require(type(grant["max_output_tokens"]) is int and 128 <= grant["max_output_tokens"] <= 64000, "output cap")
    p.require(type(grant["max_input_tokens"]) is int and 1 <= grant["max_input_tokens"] <= 100000, "input cap")
    p.require(grant["effort"] in {"low", "medium", "high"}, "effort")
    return e


def job_from_body(body, grant, sequence):
    messages = body.get("messages")
    if not messages and "prompt" in body:
        messages = [{"role": "user", "content": body["prompt"]}]
    p.require(isinstance(messages, list) and len(messages) in (1, 2), "single public observation required")
    roles = [m.get("role") for m in messages]
    p.require(roles in (["user"], ["system", "user"]), "one user observation and optional system")
    p.require(all(isinstance(m.get("content"), str) for m in messages), "text-only observation")
    user = messages[-1]["content"]
    system = messages[0]["content"] if roles[0] == "system" else ""
    n = body.get("max_tokens", grant["max_output_tokens"])
    p.require(type(n) is int and 128 <= n <= grant["max_output_tokens"], "turn output cap")
    native_id = "turn-" + str(sequence) + "-" + p.digest([system, user])[:24]
    return p.make_bundle(grant["campaign"], [{"custom_id": native_id, "root_id": native_id,
                                                "system": system, "user": user}],
                         effort=grant["effort"], max_tokens=n)


def serve(ledger, archive, grant, approved, port, execute):
    grant_check(grant, approved, execute)
    p.require(1024 <= port <= 65535, "loopback port")
    session = Path(archive).resolve() / ("bridge-" + approved)
    session.mkdir(parents=True, exist_ok=False)
    p.write(session / "grant.json", grant)
    provider = t.Provider(ledger.meta["rates"]["api_version"])
    calls = 0
    committed = 0
    stopped = False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def respond(self, code, obj):
            raw = p.canonical(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"ok": not stopped, "model": p.MODEL, "calls": calls})
            else:
                self.respond(404, {"error": "not_found"})

        def do_POST(self):
            nonlocal calls, committed, stopped
            if stopped:
                self.respond(503, {"error": "session_stopped_no_retry"})
                return
            if self.path not in ("/tokenize", "/v1/chat/completions"):
                self.respond(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                p.require(0 < length <= 512000, "bounded request body")
                body = json.loads(self.rfile.read(length))
                p.require(body.get("stream", False) is False, "streaming not supported")
                bundle = job_from_body(body, grant, calls)
                job = bundle["jobs"][0]
                count = t.count_tokens(provider, job)
                p.require(count <= grant["max_input_tokens"], "input cap")
                if self.path == "/tokenize":
                    self.respond(200, {"count": count, "model": p.MODEL})
                    return
                p.require(calls < grant["max_calls"], "session call cap")
                reserved = t.reservation(ledger.meta["rates"], "standard", count, job["max_tokens"])
                remaining = grant["max_new_micro_usd"] - committed
                p.require(reserved <= remaining, "session cost cap")
                plan = p.make_plan([bundle])
                review = {k: grant[k] for k in ("reviewer", "public_inputs_reviewed", "no_gold_or_sealed",
                                                "provider_use_authorized")}
                review.update(plan_sha256=plan["plan_sha256"], session_grant_sha256=approved)
                calls += 1
                result = t.submit(ledger, plan, archive=session, approved=plan["plan_sha256"],
                                  public_review=review, execute=True, local_cap=remaining, mode="standard",
                                  provider=provider)
                directory = Path(ledger.submission(result["submission"])["archive_dir"])
                row = p.read(directory / "results.json")["records"][0]
                p.require(row["cost_micro_usd"] is not None, "unsettled turn")
                committed += row["cost_micro_usd"]
                p.require(committed <= grant["max_new_micro_usd"], "actual cost exceeded session cap")
                usage = row["usage"]
                self.respond(200, {"id": row["message_id"], "object": "chat.completion", "model": p.MODEL,
                                   "choices": [{"index": 0, "message": {"role": "assistant",
                                                                        "content": row["visible_text"]},
                                                "finish_reason": "length" if row["stop_reason"] == "max_tokens"
                                                else "stop"}],
                                   "usage": {"prompt_tokens": usage["input_tokens"],
                                             "completion_tokens": usage["output_tokens"],
                                             "total_tokens": usage["input_tokens"] + usage["output_tokens"]}})
            except Exception:
                # Do not echo provider errors, request text or keys to the client.
                stopped = True
                self.respond(502, {"error": "master_session_stopped_check_ledger"})

    # HTTPServer is serial; no concurrent reservations inside one bridge session.
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return {"calls": calls, "committed_micro_usd": committed, "grant_sha256": approved,
            "stopped": stopped, "training_eligible": False}
