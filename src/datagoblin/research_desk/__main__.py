"""Launch the local Research Methods view or run the evaluator."""

import argparse
import ipaddress
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .custody import register_ci13
from .desk import (
    CURRICULUM,
    GYMS,
    HERE,
    Desk,
    PinnedNative,
    isolated_goose,
    localize,
    paired_interventions,
    save_new,
    select_curriculum,
    wrong_decision,
)
from .native import canonical, digest


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def provider_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or not parsed.hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") != "/v1"):
        raise ValueError("Inky requires an explicit loopback http://127.0.0.1:PORT/v1 endpoint")
    if parsed.hostname != "localhost" and not ipaddress.ip_address(parsed.hostname).is_loopback:
        raise ValueError("Inky endpoint must be loopback")
    return url.rstrip("/") + "/chat/completions"


def public_prompt(row):
    prompt = ("Use the supplied public gym observation. Reply with one JSON action. "
              'For a named purchase use {"kind":"buy","name":"..."}. For a named terminal decision '
              'use {"kind":"submit","name":"..."}. For answer-based submission use '
              '{"kind":"submit","answer":{...}}. Do not request evaluator files.')
    if row["gym"] == "rta-03":
        prompt += (
            " Each row contains a claim, early and late observation likelihood numerators, and a belief weight. "
            "Purchases switch to the late likelihoods and each cost unit subtracts six payoff units. "
            "Optimize the expected value with optimal continuation. Optional flags are factor_valid when "
            "the claim fixes every remaining likelihood in each applicable round, and certified_stop when "
            "free full likelihood signatures minus the cheapest eligible purchase cannot improve stopping."
        )
    visible = {k: row[k] for k in ("observation", "legal", "remaining")}
    if row.get("aid") is not None:
        visible["intervention_aid"] = row["aid"]
    return prompt + "\n" + canonical(visible)


def propose(row, provider, config):
    prompt = public_prompt(row)
    if provider == "tinker":
        from .hosted import proposal

        if not config.inky_tinker:
            raise ValueError("start the Desk with --inky-tinker to enable hosted Inky proposals")
        return proposal(prompt)
    if provider == "inky":
        if not config.inky_url or not config.inky_model:
            raise ValueError("Inky endpoint and model require operator configuration")
        payload = {"model": config.inky_model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": 768, "temperature": 0, "stream": False}
        request = Request(provider_url(config.inky_url), data=canonical(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=45) as response:
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("provider response is too large")
        envelope = json.loads(raw)
        choice = envelope["choices"][0]
        result = {"model": config.inky_model, "source": "live_loopback", "usage": envelope.get("usage")}
        if choice.get("finish_reason") == "length":
            return {**result, "status": "completion_cap", "action": None}
        try:
            return {**result, "status": "proposed", "action": json.loads(choice["message"]["content"])}
        except (ValueError, TypeError):
            return {**result, "status": "invalid_output", "action": None}
    if provider == "goose":
        if not (config.goose_image and config.goose_provider and config.goose_model):
            raise ValueError("Goose requires an operator-configured offline container and model")
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch)
            (path / "prompt.txt").write_text(prompt, encoding="utf-8")
            (path / "observation.json").write_text(canonical(row["observation"]), encoding="utf-8")
            result = isolated_goose(config.goose_image, path, provider=config.goose_provider, model=config.goose_model,
                                    network=config.goose_network, extensions=config.goose_extension)
        try:
            action = json.loads(result)
        except ValueError:
            action = None
        return {"model": config.goose_model, "source": "live_isolated_goose",
                "status": "proposed" if action is not None else "invalid_output", "action": action}
    raise ValueError("unknown provider")



def probe(desk, identity, provider, config, arm="control"):
    """Record one bounded provider attempt and independently verify its action."""
    row = desk.public(desk.load(identity))
    if row["done"]:
        raise ValueError("episode has ended")
    if arm != "control":
        row["aid"] = desk.intervention(identity, arm)["aid"]
    result = propose(row, provider, config)
    metadata = {k: v for k, v in result.items() if k != "action"}
    checked = None
    if result.get("action") is not None:
        try:
            checked = desk.act(identity, result["action"], {**metadata, "intervention": arm})
        except ValueError:
            metadata["status"] = "illegal_action"
    summary = {"root": identity, "model": result["model"], "budget": row["remaining"],
               "evidence_class": "live", "arm": arm, "provider": metadata,
               "decision_receipt": checked["id"] if checked else None,
               "passed": bool(checked and not wrong_decision(checked["events"][-1]))}
    attempts = desk.state / "provider-attempts"
    attempts.mkdir(exist_ok=True)
    save_new(attempts / f"{token_urlsafe()}.json", {**summary, "action": result.get("action")})
    return summary


def deterministic(desk):
    """A scripted intervention control. It makes no claim about a live model."""
    rows = []
    for index in range(4):
        episode = desk.reset("rta-03", index=index)
        spec = desk.load(episode["id"])["spec"]
        native = desk.adapter.replay(spec, [])
        for arm, action in (("control", {"kind": "submit", "name": "abstain"}),
                            ("partial_plan", native["reference"])):
            result = desk.act(episode["id"], action)
            rows.append({"root": episode["id"], "model": "scripted", "budget": 1,
                         "evidence_class": "synthetic_control", "arm": arm,
                         "passed": result["events"][0]["optimal"]})
    return {"trials": rows, "comparisons": paired_interventions(rows)}


def serve(desk, config):
    assets = {"/": ("index.html", "text/html"), "/desk.js": ("desk.js", "text/javascript"),
              "/desk.css": ("desk.css", "text/css")}
    proposals = {}
    proposal_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else canonical(body).encode())

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send(403, {"error": "local application host required"})
                return
            if self.path in assets:
                filename, mime = assets[self.path]
                self.send(200, (HERE / "ui" / filename).read_bytes(), mime)
            elif self.path == "/api/registry":
                gyms = {name: {**row, "configured": row.get("revision") in desk.adapter.roots
                               if row.get("revision") else row["status"] == "available"}
                        for name, row in GYMS.items()}
                self.send(200, {**CURRICULUM, "gyms": gyms, "providers": {
                    "inky": bool(config.inky_url and config.inky_model),
                    "tinker": bool(config.inky_tinker and os.getenv("TINKER_API_KEY")),
                    "goose": bool(config.goose_image and config.goose_provider and config.goose_model),
                }, "history": json.loads((HERE / "evidence.json").read_bytes())})
            elif self.path == "/api/episodes":
                self.send(200, desk.inventory())
            elif self.path == "/api/inventory":
                exports = desk.state / "exports"
                self.send(200, [json.loads(path.read_bytes()) for path in sorted(exports.glob("*/manifest.json"))])
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            expected = f"http://127.0.0.1:{self.server.server_port}"
            if self.headers.get("Origin") != expected or self.headers.get("Host") != expected[7:]:
                self.send(403, {"error": "local application origin required"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 128 * 1024:
                    raise ValueError("invalid request size")
                data = json.loads(self.rfile.read(size))
                if self.path == "/api/reset":
                    result = desk.reset(data["gym"], index=data.get("index", 0))
                elif self.path == "/api/action":
                    proposer = None
                    if data.get("proposal"):
                        with proposal_lock:
                            proposal = proposals.pop(data["proposal"], None)
                        if (proposal is None or proposal["episode"] != data["id"]
                                or proposal["action"] != data["action"]):
                            raise ValueError("proposal does not match this decision")
                        proposer = {k: v for k, v in proposal.items() if k not in ("action", "episode")}
                    result = desk.act(data["id"], data["action"], proposer)
                elif self.path == "/api/inspect":
                    result = desk.replay(data["id"])
                    result["localization"] = localize(result)
                elif self.path == "/api/export":
                    result = desk.remediate(data["id"], config.state / "exports" / digest(data["id"]))
                elif self.path == "/api/propose":
                    result = propose(desk.public(desk.load(data["id"])), data["provider"], config)
                    token = token_urlsafe()
                    with proposal_lock:
                        if result["action"] is not None:
                            if len(proposals) >= 128:
                                proposals.pop(next(iter(proposals)))
                            proposals[token] = {"episode": data["id"], **result}
                    attempts = desk.state / "provider-attempts"
                    attempts.mkdir(exist_ok=True)
                    save_new(attempts / f"{token}.json", {"episode": data["id"], **result})
                    result["proposal"] = token if result["action"] is not None else None
                elif self.path == "/api/intervention":
                    result = desk.intervention(data["id"], data["arm"])
                elif self.path == "/api/synthetic":
                    result = deterministic(desk)
                else:
                    self.send(404, {"error": "not found"})
                    return
                self.send(200, result)
            except (ValueError, KeyError, TypeError, OSError, IndexError, HTTPError) as error:
                self.send(400, {"error": str(error)})
            except Exception as error:
                self.send(502, {"error": type(error).__name__})

    with ThreadingHTTPServer(("127.0.0.1", config.port), Handler) as server:
        print(f"Research Desk http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("runs/research-desk"))
    parser.add_argument("--rta", type=Path)
    parser.add_argument("--creative", type=Path)
    parser.add_argument("--inky-url")
    parser.add_argument("--inky-model")
    parser.add_argument("--inky-tinker", action="store_true", help="Enable hosted Inky Mini on Tinker's free tier")
    parser.add_argument("--goose-image")
    parser.add_argument("--goose-provider")
    parser.add_argument("--goose-model")
    parser.add_argument("--goose-network", default="none")
    parser.add_argument("--goose-extension", action="append", default=[])
    parser.add_argument("--port", type=int, default=8764)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    commands.add_parser("experiment")
    curation = commands.add_parser("curate")
    curation.add_argument("--receipt", action="append", required=True)
    curation.add_argument("--out", type=Path, required=True)
    frontier = commands.add_parser("register-frontier")
    frontier.add_argument("suite", type=Path)
    frontier.add_argument("freeze", type=Path)
    trial = commands.add_parser("probe")
    trial.add_argument("id")
    trial.add_argument("--provider", choices=("inky", "tinker", "goose"), required=True)
    trial.add_argument("--arm", choices=("representation", "partial_plan", "verified_observation", "hypotheses"))
    transfer = commands.add_parser("transfer")
    transfer.add_argument("plan", type=Path, help="Operator-owned matched receipt plan")
    reset = commands.add_parser("reset")
    reset.add_argument("gym", choices=GYMS)
    reset.add_argument("--split", choices=("train", "frontier"), default="train")
    reset.add_argument("--seed", type=int)
    reset.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    roots = {GYMS[gym]["revision"]: val for gym, val in (
        ("rta-03", args.rta), ("ci13-frontier", args.creative),
    ) if val is not None}
    desk = Desk(args.state, PinnedNative(HERE.parents[1], roots))
    if args.command == "serve":
        serve(desk, args)
    elif args.command == "experiment":
        print(canonical(deterministic(desk)))
    elif args.command == "curate":
        print(canonical(desk.curate(args.receipt, args.out)))
    elif args.command == "register-frontier":
        print(canonical(register_ci13(desk.state, args.suite, args.freeze)))
    elif args.command == "probe":
        if args.arm:
            desk.intervention(args.id, args.arm)  # Reject an inadmissible arm before any provider calls.
        rows = [probe(desk, args.id, args.provider, args, arm)
                for arm in (("control", args.arm) if args.arm else ("control",))]
        print(canonical({"trials": rows, "comparisons": paired_interventions(rows),
                         "endpoint": "optimal_first_decision"}))
    elif args.command == "transfer":
        records = [desk.transfer(p) for p in json.loads(args.plan.read_bytes())]
        print(canonical({"records": records, "selection": select_curriculum(records)}))
    else:
        if args.split == "frontier" and args.seed is None:
            raise ValueError("supply a private operator seed")
        print(canonical(desk.reset(args.gym, args.split, args.seed, args.index, private=True)))


if __name__ == "__main__":
    main()
