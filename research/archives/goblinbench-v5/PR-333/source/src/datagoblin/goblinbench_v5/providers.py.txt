"""Bounded OpenAI-compatible transport and native-tool readiness checks.

Transport success is wiring evidence. The independent gym evaluator owns task
scores. This module never executes a model's proposed tool call.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

PROVIDER_SCHEMA = "dg.goblinbench.providers.v1"
GOOSE_SOURCE_COMMIT = "1e8021b9d08d997240476e260dbf1ffa71e63626"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def message_digest(message: dict[str, Any]) -> str:
    """Bind the received assistant turn to its separately stored transcript."""
    return _digest(message)


class ProviderError(RuntimeError):
    """A fixed error code without credentials, provider bodies, or raw URLs."""

    def __init__(self, code: str, *, http_status: int | None = None):
        self.code = code
        self.http_status = http_status
        super().__init__(code)


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _base_url(value: str) -> str:
    parts = urlsplit(value)
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or any(c.isspace() for c in value)
        or not parts.path.rstrip("/").endswith("/v1")
        or parts.scheme not in {"http", "https"}
        or (parts.scheme == "http" and not _loopback(parts.hostname))
    ):
        raise ValueError("provider requires credential-free HTTPS /v1 or loopback HTTP /v1")
    try:
        _ = parts.port
    except ValueError:
        raise ValueError("invalid provider port") from None
    return value.rstrip("/")


def _positive_int(value: Any, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ProviderConfig:
    """Public configuration; credentials remain in the named environment variable."""

    name: str
    base_url: str
    model: str
    model_revision: str
    api_key_env: str | None = None
    checkpoint_sha256: str | None = None
    context_tokens: int = 16_384
    max_output_tokens: int = 2_048
    max_requests: int = 32
    max_total_output_tokens: int = 65_536
    max_input_bytes: int = 131_072
    max_response_bytes: int = 2_097_152
    timeout_seconds: float = 60.0
    temperature: float = 0.2
    reasoning_effort: str | float | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", _base_url(self.base_url))
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.name):
            raise ValueError("invalid provider name")
        if not self.model or self.model != self.model.strip() or not self.model_revision:
            raise ValueError("model and model_revision are required")
        if not isinstance(self.model_revision, str):
            raise ValueError("model_revision must be text")
        if self.api_key_env is not None and not re.fullmatch(r"[A-Z][A-Z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must name an environment variable")
        if self.checkpoint_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must contain 64 lowercase hex digits")
        for name in (
            "context_tokens",
            "max_output_tokens",
            "max_requests",
            "max_total_output_tokens",
            "max_input_bytes",
            "max_response_bytes",
        ):
            _positive_int(getattr(self, name), name)
        if self.max_output_tokens >= self.context_tokens:
            raise ValueError("output budget must leave context for the prompt")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be finite and within (0, 300]")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be finite and within [0, 2]")
        if self.reasoning_effort is not None and not isinstance(self.reasoning_effort, (str, float, int)):
            raise ValueError("reasoning_effort must be text or a finite number")
        _canonical(self.reasoning_effort)
        if set(self.extra_body) - {"chat_template_kwargs"}:
            raise ValueError("extra_body permits chat_template_kwargs only")
        if "chat_template_kwargs" in self.extra_body and not isinstance(self.extra_body["chat_template_kwargs"], dict):
            raise ValueError("chat_template_kwargs must be an object")
        _canonical(self.extra_body)

    @classmethod
    def load(cls, path: str | Path, profile_name: str) -> ProviderConfig:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document.get("schema_version") != PROVIDER_SCHEMA:
            raise ValueError("unsupported provider configuration schema")
        data = dict(document["profiles"][profile_name])
        # Template notes are inert. They cannot alter request fields.
        data.pop("notes", None)
        data.pop("sources", None)
        for key in ("base_url", "model", "model_revision", "checkpoint_sha256"):
            env_name = data.pop(key + "_env", None)
            if env_name is not None:
                if not re.fullmatch(r"[A-Z][A-Z0-9_]*", env_name):
                    raise ValueError("invalid provider environment variable name")
                replacement = os.environ.get(env_name)
                if replacement:
                    data[key] = replacement
            if key in {"base_url", "model", "model_revision"} and not data.get(key):
                raise ValueError(f"profile requires configured {key}")
        return cls(name=profile_name, **data)

    def public_identity(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("base_url")
        values["endpoint_sha256"] = hashlib.sha256(self.base_url.encode()).hexdigest()
        values["identity_status"] = "operator_declared"
        values["config_sha256"] = _digest(values)
        return values


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError("redirect_refused", http_status=code)


class OpenAICompatibleClient:
    """One bounded, non-streaming HTTP request per turn, with zero automatic retries.

    The total output budget reserves each request's entire output allowance before
    sending it. This cap holds even if the server omits usage or returns an error.
    Use the operator's process-cap wrapper for a hard end-to-end wall/RAM limit.
    """

    def __init__(self, config: ProviderConfig):
        self.config = config
        self.requests = 0
        self.reserved_output_tokens = 0
        self.receipts: list[dict[str, Any]] = []
        self.deadline: float | None = None

    def complete(self, messages, tools=None, max_tokens=None) -> dict[str, Any]:
        config = self.config
        timeout = config.timeout_seconds
        if self.deadline is not None:
            timeout = min(timeout, self.deadline - time.monotonic())
            if timeout <= 0:
                raise ProviderError("wall_budget")
        limit = config.max_output_tokens if max_tokens is None else max_tokens
        _positive_int(limit, "max_tokens")
        if limit > config.max_output_tokens:
            raise ProviderError("output_budget")
        if self.requests >= config.max_requests:
            raise ProviderError("request_budget")
        if self.reserved_output_tokens + limit > config.max_total_output_tokens:
            raise ProviderError("total_output_budget")
        body = {
            "model": config.model,
            "messages": messages,
            "max_tokens": limit,
            "temperature": config.temperature,
            "stream": False,
            **config.extra_body,
        }
        if tools is not None:
            body["tools"] = tools
        if config.reasoning_effort is not None:
            body["reasoning_effort"] = config.reasoning_effort
        try:
            json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
            encoded = _canonical(body)
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ProviderError("invalid_request_json") from None
        if len(encoded) > config.max_input_bytes:
            raise ProviderError("input_byte_budget")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "DataGoblin-GoblinBench/5.0",
        }
        api_key = None
        if config.api_key_env:
            api_key = os.environ.get(config.api_key_env)
            if not api_key:
                raise ProviderError("credential_missing")
            if "\n" in api_key or "\r" in api_key:
                raise ProviderError("credential_invalid")
            headers["Authorization"] = "Bearer " + api_key
        self.requests += 1
        self.reserved_output_tokens += limit
        begun = time.monotonic()
        receipt = {
            "schema_version": "dg.goblinbench.provider_receipt.v1",
            "identity": config.public_identity(),
            "request_index": self.requests,
            "request_sha256": hashlib.sha256(encoded).hexdigest(),
            "reserved_output_tokens": limit,
            "context_preflight": "input_bytes_only",
            "request_timeout_seconds": timeout,
            "status": "attempted",
        }
        try:
            handlers = [_NoRedirect()]
            if _loopback(urlsplit(config.base_url).hostname or ""):
                handlers.append(ProxyHandler({}))
            request = Request(config.base_url + "/chat/completions", data=encoded, headers=headers, method="POST")
            with build_opener(*handlers).open(request, timeout=timeout) as response:
                raw = response.read(config.max_response_bytes + 1)
            if len(raw) > config.max_response_bytes:
                raise ProviderError("response_byte_budget")
            receipt["response_sha256"] = hashlib.sha256(raw).hexdigest()
            try:
                result = json.loads(raw)
                # Reject non-finite numbers and unpaired Unicode before a transcript can be written.
                clean_text = json.dumps(result, ensure_ascii=False, allow_nan=False)
                clean_text.encode("utf-8")
                if api_key and api_key in clean_text:
                    raise ProviderError("credential_echo")
                choice = result["choices"][0]
                message = choice["message"]
                if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
                    raise ValueError("invalid assistant message")
                if message.get("content") is None and not message.get("tool_calls"):
                    raise ValueError("empty assistant response")
                if not isinstance(message.get("content"), (str, type(None))):
                    raise ValueError("invalid assistant content")
                calls = message.get("tool_calls")
                if calls is not None and not isinstance(calls, list):
                    raise ValueError("invalid tool calls")
                usage = result.get("usage") or {}
                if not isinstance(usage, dict):
                    raise ValueError("invalid usage")
                counts = {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
                for value in counts.values():
                    if value is not None and (type(value) is not int or value < 0):
                        raise ValueError("invalid usage count")
                if result.get("model") is not None and not isinstance(result["model"], str):
                    raise ValueError("invalid returned model")
            except (ValueError, TypeError, KeyError, IndexError, UnicodeError, RecursionError):
                raise ProviderError("invalid_response") from None
            if counts["completion_tokens"] is not None and counts["completion_tokens"] > limit:
                raise ProviderError("provider_exceeded_output_budget")
            receipt.update(
                status="response",
                returned_model=result.get("model"),
                usage_missing=any(v is None for v in counts.values()),
                usage=counts,
                finish_reason=choice.get("finish_reason"),
                message_sha256=message_digest(message),
            )
            return {
                "message": message,
                "usage": usage,
                "receipt": receipt,
                "finish_reason": choice.get("finish_reason"),
            }
        except HTTPError as exc:
            receipt.update(status="http_error", http_status=exc.code)
            raise ProviderError("http_error", http_status=exc.code) from None
        except (URLError, TimeoutError, OSError):
            receipt["status"] = "transport_error"
            raise ProviderError("transport_error") from None
        except ProviderError as exc:
            receipt["status"] = exc.code
            raise
        finally:
            receipt["wall_seconds"] = round(time.monotonic() - begun, 6)
            self.receipts.append(receipt)


def probe_native_tools(client: OpenAICompatibleClient) -> dict[str, Any]:
    """Check a native function call and a result round trip without executing code."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "gb_echo",
                "description": "Echo the supplied nonce for a provider wiring check.",
                "parameters": {
                    "type": "object",
                    "properties": {"nonce": {"type": "string"}},
                    "required": ["nonce"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    messages = [{"role": "user", "content": "Call gb_echo with nonce goblinbench-v5-probe. Use the function call."}]
    start = len(client.receipts)
    report: dict[str, Any] = {
        "schema_version": "dg.goblinbench.provider_probe.v1",
        "evidence_kind": "transport_readiness",
        "benchmark_score": None,
        "native_tool_call": False,
        "tool_result_roundtrip": False,
    }
    try:
        first = client.complete(messages, tools)
        calls = first["message"].get("tool_calls", [])
        if len(calls) != 1:
            raise ProviderError("native_tool_call_missing")
        call = calls[0]
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("id"), str)
            or not call["id"]
            or call.get("type") != "function"
            or not isinstance(call.get("function"), dict)
            or call["function"].get("name") != "gb_echo"
        ):
            raise ProviderError("native_tool_call_invalid")
        try:
            args = json.loads(call["function"]["arguments"])
        except (ValueError, KeyError, TypeError):
            raise ProviderError("native_tool_arguments_invalid") from None
        if args != {"nonce": "goblinbench-v5-probe"}:
            raise ProviderError("native_tool_arguments_invalid")
        report["native_tool_call"] = True
        # Unpredictable result prevents a prewritten probe answer from passing.
        import secrets

        result_nonce = "echo-" + secrets.token_hex(8)
        messages.extend(
            [
                first["message"],
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"result": result_nonce})},
                {"role": "user", "content": "Reply with exactly the tool result string. Use plain text."},
            ]
        )
        second = client.complete(messages, tools)
        report["tool_result_roundtrip"] = (
            second["message"].get("content") or ""
        ).strip() == result_nonce and not second["message"].get("tool_calls")
        report["status"] = "ready" if report["tool_result_roundtrip"] else "tool_result_roundtrip_failed"
    except ProviderError as exc:
        report["status"] = exc.code
    report["receipts"] = client.receipts[start:]
    return report


def goose_custom_provider(config: ProviderConfig) -> dict[str, Any]:
    """Render the upstream Goose custom-provider schema, without credentials."""
    return {
        "name": "custom_gb_" + config.name,
        "engine": "openai",
        "display_name": "GoblinBench " + config.name,
        "description": "GoblinBench v5 operator-configured model; readiness must be measured.",
        "base_url": config.base_url + "/chat/completions",
        "api_key_env": config.api_key_env or "",
        "models": [{"name": config.model, "context_limit": config.context_tokens}],
        "headers": {},
        "supports_streaming": False,
        "requires_auth": config.api_key_env is not None,
    }
