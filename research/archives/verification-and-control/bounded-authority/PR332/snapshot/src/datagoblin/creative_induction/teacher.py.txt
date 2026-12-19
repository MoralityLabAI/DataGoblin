"""Bounded proposals from the existing OpenAI-compatible Inkling route."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit

from datagoblin.hashing import sha256_text
from datagoblin.hillclimb.agonist_worker import _post, first_json_object
from datagoblin.serialization import canonical_json

from .actions import Action, validate_action
from .archive import Proposal, make_operator
from .language import DOMAINS, parse

TINKER_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
TINKER_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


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
        tinker_key = os.getenv("TINKER_API_KEY")
        url = os.getenv("INKY_BASE_URL") or (TINKER_URL if tinker_key else None)
        tinker = url is not None and url.rstrip("/") == TINKER_URL
        model = os.getenv("INKY_MODEL") or (TINKER_MODEL if tinker else None)
        if not url or not model:
            return None
        api_key = os.getenv("INKY_API_KEY") or (tinker_key if tinker else None)
        if tinker and not api_key:
            return None
        default_tokens = "4096" if tinker else "256"
        config = cls(url, model, api_key, int(os.getenv("INKY_CONTEXT_LENGTH", "12288")),
                     int(os.getenv("INKY_MAX_CONCURRENT", "1")), int(os.getenv("INKY_MAX_TOKENS", default_tokens)))
        parsed = urlsplit(config.url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or not parsed.path.rstrip("/").endswith("/v1")
                or (parsed.scheme != "https" and not (local and parsed.scheme == "http"))):
            raise ValueError("Inky needs a credential-free HTTPS /v1 URL or a loopback HTTP /v1 URL")
        if not 1 <= config.concurrent <= 16 or not 1 <= config.output_tokens < config.context <= 131_072:
            raise ValueError("invalid Inky context, concurrency or token limits")
        return config

    @property
    def provider(self):
        return "tinker" if self.url.rstrip("/") == TINKER_URL else "openai_compatible"

    def public_settings(self):
        return {"provider": self.provider, "model": self.model, "endpoint_sha256": sha256_text(self.url.rstrip("/")),
                "authenticated": bool(self.api_key), "context_length": self.context, "concurrency": self.concurrent,
                "max_output_tokens": self.output_tokens,
                "reasoning_effort": "none" if self.provider == "tinker" else None,
                "temperature": 0.2 if self.provider == "tinker" else 0}


def _tinker_post(config, body, timeout):
    from openai import APIConnectionError, APIStatusError, DefaultHttpxClient, OpenAI

    try:
        with OpenAI(base_url=config.url, api_key=config.api_key, timeout=timeout, max_retries=0,
                    http_client=DefaultHttpxClient(follow_redirects=False, timeout=timeout)) as client:
            args = {key: value for key, value in body.items() if key not in {"max_tokens", "temperature"}}
            response = client.chat.completions.create(
                **args, temperature=0.2, max_completion_tokens=config.output_tokens, reasoning_effort="none",
            )
            return response.model_dump(mode="json")
    except APIStatusError as exc:
        raise HTTPError(config.url, exc.status_code, "teacher request failed", {}, None) from None
    except APIConnectionError:
        raise OSError("teacher connection failed") from None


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
    action_format = {"type": "INDUCE_ABSTRACTION", "parameters": {
        "types": ["argument_type"], "definition_ast": {"op": "primitive_name", "args": [{"var": 0}]}}}
    return (
        f"Invent one small {domain} operator by composing two or three listed primitive calls. "
        "Return one compact JSON object, with no explanation. "
        "The types array gives the argument types. Use zero-indexed variables like {\"var\":0}. "
        f"Primitives: {canonical_json(primitives)}. "
        f"JSON shape: {canonical_json(action_format)}. Replace the placeholder names."
    )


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
        body = {"model": config.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": config.output_tokens}
        if config.provider == "tinker":
            response = _tinker_post(config, body, timeout)
        else:
            response = _post(config.url.rstrip("/") + "/chat/completions", body,
                             timeout, api_key=config.api_key, use_proxy=not local)
        receipt["returned_model"] = response.get("model")
        choice = response["choices"][0]
        receipt["finish_reason"] = choice.get("finish_reason")
        usage = response.get("usage") or {}
        for usage_field in ("prompt_tokens", "completion_tokens"):
            count = usage.get(usage_field)
            receipt[usage_field] = count if type(count) is int and count >= 0 else None
        content = choice["message"]["content"]
        receipt["response_sha256"] = sha256_text(content)
        value = first_json_object(content)
        receipt["proposal"] = value
        candidate = proposal(value, domain)
        candidate = replace(candidate, provenance=(*candidate.provenance, receipt["response_sha256"]))
        record = make_operator(domain, candidate)
        receipt["status"] = "finite_exhaustive"
    except ImportError:
        receipt["status"] = "provider_dependency_missing"
    except HTTPError as exc:
        receipt.update(status="http_error", http_status=exc.code)
    except OSError:
        receipt["status"] = "connection_error"
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, RecursionError):
        receipt["status"] = "truncated_proposal" if receipt.get("finish_reason") == "length" else "invalid_proposal"
    return {**receipt, "wall_seconds": round(monotonic() - start, 6)}, record


def collect(domains, *, timeout=None, calls=1, completion_cap=4096):
    config = Teacher.env()
    if config is None:
        return {"status": "unconfigured", "requests": 0, "model": None, "prompt_tokens": 0,
                "completion_tokens": 0, "verified": 0, "receipts": []}, []
    if timeout is None:
        timeout = 50.0 if config.provider == "tinker" else 15.0
    begun = monotonic()
    selected = list(domains)[:min(calls, completion_cap // config.output_tokens)]
    with ThreadPoolExecutor(max_workers=config.concurrent) as workers:
        results = list(workers.map(lambda domain: _request(config, domain, timeout), selected))
    records = [r for _, r in results if r is not None]
    receipts = [r for r, _ in results]
    counts = {name: sum(r[name] or 0 for r in receipts) for name in ("prompt_tokens", "completion_tokens")}
    elapsed = monotonic() - begun
    total = sum(counts.values())
    valid_responses = [r for r in receipts if "finish_reason" in r]
    return {"status": "attempted" if receipts else "token_budget", "model": config.model,
            "provider": config.provider, "requests": len(receipts), "responses": len(valid_responses),
            **counts, "usage_missing": sum(any(r[x] is None for x in counts) for r in receipts),
            "wall_seconds": round(elapsed, 6), "tokens_per_second": total / elapsed,
            "malformed_rate": sum(r["status"] in {"invalid_proposal", "truncated_proposal"} for r in valid_responses)
            / len(valid_responses) if valid_responses else None, "verified": len(records),
            "verified_per_1000_tokens": len(records) * 1000 / total if total else None,
            "receipts": receipts}, records
