"""Bounded proposals from the existing OpenAI-compatible Inkling route."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit

from datagoblin.hillclimb.agonist_worker import _post, first_json_object
from datagoblin.serialization import canonical_json

from .actions import Action, validate_action
from .archive import Proposal, make_operator
from .language import DOMAINS, VALUES, parse


@dataclass(frozen=True)
class Teacher:
    url: str
    model: str
    api_key: str | None = field(repr=False)
    context: int = 12_288
    concurrent: int = 1
    output_tokens: int = 256

    @classmethod
    def env(cls):
        url = os.getenv("INKY_BASE_URL")
        model = os.getenv("INKY_MODEL")
        if not url or not model:
            return None
        config = cls(url, model, os.getenv("INKY_API_KEY"), int(os.getenv("INKY_CONTEXT_LENGTH", "12288")),
                     int(os.getenv("INKY_MAX_CONCURRENT", "1")), int(os.getenv("INKY_MAX_TOKENS", "256")))
        parsed = urlsplit(config.url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or not parsed.path.rstrip("/").endswith("/v1")
                or (parsed.scheme != "https" and not (local and parsed.scheme == "http"))):
            raise ValueError("Inky needs a credential-free HTTPS /v1 URL or a loopback HTTP /v1 URL")
        if not 1 <= config.concurrent <= 16 or not 1 <= config.output_tokens < config.context <= 131_072:
            raise ValueError("invalid Inky context, concurrency or token limits")
        return config


def proposal(value, domain):
    if validate_action(value) != Action.INDUCE_ABSTRACTION:
        raise ValueError("teacher action is outside the abstraction smoke grammar")
    fields = value["parameters"]
    if set(fields) != {"types", "definition_ast"} or not isinstance(fields["types"], list):
        raise ValueError("teacher abstraction schema")
    types = tuple(fields["types"])
    domain_types = {t for op in DOMAINS[domain].values() for t in (*op.signature.inputs, op.signature.output)}
    if len(types) > 3 or any(not isinstance(t, str) or t not in domain_types for t in types):
        raise ValueError("teacher abstraction types")
    tree = parse(fields["definition_ast"], limit=32)
    if tree.size < 3:
        raise ValueError("teacher abstraction must compose primitives")
    return Proposal(tree, types, 0, ("teacher:" + domain,), 0)


def _prompt(domain):
    primitives = {name: op.signature.json() for name, op in DOMAINS[domain].items()}
    return canonical_json({
        "instruction": "Propose one new executable abstraction composed of primitives. Use exact types. "
        "Reply with only the JSON action. Definition variables are zero-indexed, e.g. {\"var\":0}. "
        "Do not claim utility or correctness beyond the executable proposal.",
        "domain": domain, "primitive_signatures": primitives,
        "value_sets": {t: list(VALUES[t]) for t in sorted({x for op in DOMAINS[domain].values()
                                                           for x in (*op.signature.inputs, op.signature.output)})},
        "action_format": {"type": "INDUCE_ABSTRACTION", "parameters": {
            "types": ["argument_type"], "definition_ast": {"op": "primitive", "args": [{"var": 0}]}}},
    })


def _request(config, domain, timeout):
    start = monotonic()
    prompt = _prompt(domain)
    parsed = urlsplit(config.url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    receipt = {"domain": domain, "status": "unknown", "prompt_tokens": None, "completion_tokens": None}
    record = None
    # Bound raw prompt bytes with headroom for the provider's chat template.
    if len(prompt.encode("utf-8")) + 256 + config.output_tokens > config.context:
        return {**receipt, "status": "context_budget", "wall_seconds": 0}, record
    try:
        response = _post(config.url.rstrip("/") + "/chat/completions",
                             {"model": config.model, "messages": [{"role": "user", "content": prompt}],
                              "temperature": 0, "max_tokens": config.output_tokens},
                             timeout, api_key=config.api_key, use_proxy=not local)
        usage = response.get("usage") or {}
        for field in ("prompt_tokens", "completion_tokens"):
            count = usage.get(field)
            receipt[field] = count if type(count) is int and count >= 0 else None
        content = response["choices"][0]["message"]["content"]
        value = first_json_object(content)
        receipt["proposal"] = value
        candidate = proposal(value, domain)
        record = make_operator(domain, candidate)
        receipt["status"] = "finite_exhaustive"
    except HTTPError as exc:
        receipt.update(status="http_error", http_status=exc.code)
    except OSError:
        receipt["status"] = "connection_error"
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, RecursionError):
        receipt["status"] = "invalid_proposal"
    return {**receipt, "wall_seconds": round(monotonic() - start, 6)}, record


def collect(domains, *, timeout=15.0, calls=1, completion_cap=2048):
    config = Teacher.env()
    if config is None:
        return {"status": "unconfigured", "requests": 0, "model": None, "prompt_tokens": 0,
                "completion_tokens": 0, "verified": 0, "receipts": []}, []
    begun = monotonic()
    selected = list(domains)[:min(calls, completion_cap // config.output_tokens)]
    with ThreadPoolExecutor(max_workers=config.concurrent) as workers:
        results = list(workers.map(lambda domain: _request(config, domain, timeout), selected))
    records = [r for _, r in results if r is not None]
    receipts = [r for r, _ in results]
    counts = {name: sum(r[name] or 0 for r in receipts) for name in ("prompt_tokens", "completion_tokens")}
    elapsed = monotonic() - begun
    total = sum(counts.values())
    return {"status": "attempted" if receipts else "token_budget", "model": config.model, "requests": len(receipts),
            **counts, "usage_missing": sum(any(r[x] is None for x in counts) for r in receipts),
            "wall_seconds": round(elapsed, 6), "tokens_per_second": total / elapsed,
            "malformed_rate": sum(r["status"] == "invalid_proposal" for r in receipts) / len(receipts)
            if receipts else None, "verified": len(records),
            "verified_per_1000_tokens": len(records) * 1000 / total if total else None,
            "receipts": receipts}, records
