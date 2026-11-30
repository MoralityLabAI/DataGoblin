"""Dedicated MCP stdio profile for the LDT Goose GDK app (no shell tools)."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from .service import MAX_BATCH, MAX_SUFFIXES, Investigation, load_config

PROTOCOL = "2025-06-18"
INSTRUCTIONS = (
    "LDT semantic investigation. The operator selected one private deterministic task. Begin with ldt_status. "
    "Use ldt_query in bounded batches; ldt_portfolio_plan, ldt_learn_plan, ldt_plan and "
    "ldt_cover_plan use public evidence only. "
    "Submit a checked cover or conformance proof. Partial contracts may issue unanimous outputs only. "
    "Reuse requires private replay against the same contract. If evidence is insufficient, abstain. "
    "Only a worker outcome with verified=true establishes conditional task equivalence. "
    "No hill-climb promotions, training, shell, file-reading or network tools are provided."
)
MAX_FRAME = 256 * 1024
WORD = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 7}, "maxItems": 128}
WORDS = {"type": "array", "items": WORD, "minItems": 1, "maxItems": MAX_BATCH}
HYP = {"type": "object", "properties": {
    "T": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
          "minItems": 1, "maxItems": 8},
    "Y": {"type": "array", "items": {"type": "integer", "enum": [0, 1]}, "minItems": 1, "maxItems": 8},
    "start": {"type": "integer", "minimum": 0, "maximum": 7}},
    "required": ["T", "Y", "start"], "additionalProperties": False}
COVER = {"representatives": {**WORDS, "maxItems": 8}, "suffixes": {**WORDS, "maxItems": MAX_SUFFIXES}}


def spec(name, description, method, properties=None, required=(), read=False):
    return {"name": name, "description": description, "method": method,
            "inputSchema": {"type": "object", "properties": properties or {}, "required": list(required),
                            "additionalProperties": False},
            "annotations": {"readOnlyHint": read, "destructiveHint": False, "openWorldHint": False}}


TOOLS = [
    spec("ldt_status", "Public task contract, budget, evidence counts and checked outcome.", "status", read=True),
    spec("ldt_evidence", "Page through already observed membership evidence.", "evidence", {
        "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 64}},
         read=True),
    spec("ldt_query", "Acquire up to 32 membership replies; charges unique words and symbols atomically.",
         "query", {"words": WORDS}, ("words",)),
    spec("ldt_plan", "Plan missing bounded conformance queries for a reachable minimal hypothesis.",
         "plan", {"hyp": HYP, "limit": {"type": "integer", "minimum": 1, "maximum": 32}}, ("hyp",)),
    spec("ldt_learn_plan", "Propose the next cold observation-table learning step using only observed replies.",
         "learn_plan", {"limit": {"type": "integer", "minimum": 1, "maximum": 32}}),
    spec("ldt_portfolio_plan", "Choose a budgeted evidence-only repair or cold-learning plan; adaptive and local_edit are opt-in.",
         "portfolio_plan", {"strategy": {"type": "string", "enum": ["auto", "cold", "proposal", "repair", "local_edit", "adaptive"]},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 32}}),
    spec("ldt_cover_plan", "Inspect access-word signatures and suggest discriminating transition queries.",
         "cover_plan", COVER, tuple(COVER)),
    spec("ldt_certify_partial", "Verify an exhaustive state cover; keep all compatible unknown successors.",
         "certify_partial", COVER, tuple(COVER)),
    spec("ldt_submit_cover", "Check complete state cover, independently audit equivalence and store skill.",
         "submit_cover", COVER, tuple(COVER)),
    spec("ldt_submit_conformance", "Check complete bounded conformance evidence for the supplied hypothesis.",
         "submit_conformance", {"hyp": HYP}, ("hyp",)),
    spec("ldt_reuse", "Replay a previously certified skill for the exact task identity and version.", "reuse"),
    spec("ldt_execute", "Execute a checked full or partial contract; unresolved outputs return null.",
         "execute", {"words": WORDS}, ("words",)),
    spec("ldt_abstain", "Close the current investigation without promotion.", "abstain"),
]


class Service:
    def __init__(self, investigation: Investigation):
        self.inv = investigation
        self.specs = {s["name"]: s for s in TOOLS}

    def tools(self) -> list[dict]:
        return [{k: v for k, v in s.items() if k != "method"} for s in TOOLS
                if not self.inv.read_only or s["annotations"]["readOnlyHint"]]

    def call(self, name: str, arguments: Any) -> dict:
        s = self.specs.get(name)
        if s is None:
            raise ValueError("unknown tool")
        if self.inv.read_only and not s["annotations"]["readOnlyHint"]:
            raise ValueError("read-only profile")
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        schema = s["inputSchema"]
        if set(arguments) - set(schema["properties"]) or set(schema["required"]) - set(arguments):
            raise ValueError("invalid argument keys")
        if not s["annotations"]["readOnlyHint"]:
            if self.inv.calls >= self.inv.max_calls:
                raise ValueError("tool budget exhausted")
            self.inv.calls += 1
        return getattr(self.inv, s["method"])(**arguments)


def result(payload: dict, error=False) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
            "structuredContent": payload, "isError": error}


def handle(service: Service, message: dict) -> dict | None:
    if "id" not in message:
        return None
    response = {"jsonrpc": "2.0", "id": message["id"]}
    method = message.get("method")
    params = message.get("params") or {}
    if method == "initialize":
        response["result"] = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {"listChanged": False}},
                              "serverInfo": {"name": "datagoblin-ldt", "version": "0.1.0"},
                              "instructions": INSTRUCTIONS}
    elif method == "ping":
        response["result"] = {}
    elif method == "tools/list":
        response["result"] = {"tools": service.tools()}
    elif method == "tools/call":
        try:
            response["result"] = result(service.call(params["name"], params.get("arguments", {})))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, sqlite3.Error):
            # Avoid leaking private teacher data, paths or internal tracebacks.
            response["result"] = result({"error": "refused", "detail": "invalid, unavailable or over budget; "
                                         "inspect ldt_status and the tool schema"}, True)
    else:
        response["error"] = {"code": -32601, "message": "method not found"}
    return response


def serve(service: Service, reader, writer) -> None:
    while raw := reader.readline(MAX_FRAME + 1):
        if len(raw) > MAX_FRAME:
            # Close on an oversized frame instead of allocating the remainder.
            break
        try:
            message = json.loads(raw)
            if not isinstance(message, dict):
                raise ValueError("not an object")
            response = handle(service, message)
        except (ValueError, TypeError, AttributeError, KeyError):
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "invalid frame"}}
        if response is not None:
            writer.write((json.dumps(response) + "\n").encode())
            writer.flush()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Trusted LDT MCP worker")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--read-only", action="store_true")
    args = p.parse_args(argv)
    try:
        inv = Investigation(load_config(args.config), args.state_dir, args.read_only)
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error):
        print("LDT configuration or state directory refused", file=sys.stderr)
        return 2
    serve(Service(inv), sys.stdin.buffer, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
