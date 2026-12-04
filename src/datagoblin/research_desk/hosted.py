"""Explicit hosted Inky Mini proposals at the registered free-tier endpoint."""

import json
import os
from hashlib import sha256

BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def proposal(prompt):
    from openai import APIConnectionError, APIStatusError, DefaultHttpxClient, OpenAI

    key = os.getenv("TINKER_API_KEY")
    if not key:
        raise ValueError("TINKER_API_KEY is required for the hosted Inky route")
    metadata = {"model": MODEL, "source": "live_tinker_free", "completion_token_cap": 4096,
                "usage": None, "action": None}
    try:
        with OpenAI(base_url=BASE_URL, api_key=key, timeout=50.0, max_retries=0,
                    http_client=DefaultHttpxClient(follow_redirects=False, timeout=50.0)) as client:
            result = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=4096, temperature=0.2, reasoning_effort="none",
            )
    except APIStatusError as error:
        return {**metadata, "status": "http_error", "http_status": error.status_code}
    except APIConnectionError:
        return {**metadata, "status": "connection_error"}
    if result.usage is not None:
        metadata["usage"] = {key: getattr(result.usage, key)
                             for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    if result.model != MODEL or not result.choices:
        return {**metadata, "status": "unexpected_provider_response"}
    choice = result.choices[0]
    if choice.finish_reason == "length":
        return {**metadata, "status": "completion_cap"}
    content = choice.message.content or ""
    metadata["response_sha256"] = sha256(content.encode()).hexdigest()
    try:
        action = json.loads(content)
    except ValueError:
        action = None
    if not isinstance(action, dict):
        return {**metadata, "status": "invalid_output"}
    return {**metadata, "status": "proposed", "action": action}
