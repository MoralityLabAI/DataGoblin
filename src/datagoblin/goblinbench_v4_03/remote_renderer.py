"""Inkling-2-Mini (``tml_v0``) native HuggingFace/tiktoken renderer & loopback HTTP bridge.

Provides two drop-in ``TmlV0Renderer`` implementations:
1. ``HfInkling2Renderer``: Pure cross-platform (Windows/Linux/macOS) renderer backed directly
   by Thinking Machines Lab's official ``thinkingmachines/Inkling-2-Mini``
   ``tiktoken/tokenizer.model``, ``tokenizer.json`` pre-tokenizer regex, and
   ``chat_template.jinja`` special-token framing. Matches ``tml_renderers.renderers.Inkling2``
   token-for-token with zero Linux-only wheel dependency.
2. ``RemoteTmlV0Renderer`` / ``serve_tml_renderer``: Optional loopback HTTP bridge when
   delegating rendering to an external ``tml_renderers`` process.
"""

from __future__ import annotations

import base64
import json
import math
import threading
import urllib.request
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HF_INKLING2_REPO = "thinkingmachines/Inkling-2-Mini"

# Exact special token IDs from thinkingmachines/Inkling-2-Mini tokenizer_config.json
TOK_MESSAGE_USER = 200000
TOK_MESSAGE_MODEL = 200001
TOK_MESSAGE_SYSTEM = 200002
TOK_MESSAGE_TOOL = 200003
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_IMAGE = 200005
TOK_MODEL_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010
TOK_FIRST_SPECIAL = 199998

_ROLE_TO_TOKEN: dict[str, int] = {
    "user": TOK_MESSAGE_USER,
    "assistant": TOK_MESSAGE_MODEL,
    "system": TOK_MESSAGE_SYSTEM,
    "tool": TOK_MESSAGE_TOOL,
}


def _train_on_what_name(train_on_what: Any) -> str:
    if isinstance(train_on_what, str):
        return train_on_what.lower()
    val = getattr(train_on_what, "value", None)
    if isinstance(val, str):
        return val.lower()
    name = getattr(train_on_what, "name", None)
    return str(name or train_on_what).lower()


def _format_effort_str(effort: float) -> str:
    if not math.isfinite(effort) or not 0.0 <= effort < 1.0:
        raise ValueError(f"thinking effort must be in [0.0, 1.0), got {effort}")
    milli = round(effort * 1000)
    if milli == 0:
        return "0"
    return f"{milli / 1000.0:g}"


@cache
def _load_h200k_tiktoken(repo_id: str = HF_INKLING2_REPO) -> Any:
    """Load official Inkling-2-Mini ``h200k_base_chat`` tiktoken Encoding from HuggingFace cache."""
    import tiktoken
    from huggingface_hub import hf_hub_download

    tmodel_p = hf_hub_download(repo_id, "tiktoken/tokenizer.model")
    tjson_p = hf_hub_download(repo_id, "tokenizer.json")
    tcfg_p = hf_hub_download(repo_id, "tokenizer_config.json")

    mergeable_ranks: dict[bytes, int] = {}
    with open(tmodel_p, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            b64, r_str = s.split()
            r_int = int(r_str)
            if r_int < TOK_FIRST_SPECIAL:
                mergeable_ranks[base64.b64decode(b64)] = r_int

    with open(tcfg_p, encoding="utf-8") as fh:
        tcfg = json.load(fh)
    special_tokens = {str(info["content"]): int(tid) for tid, info in tcfg["added_tokens_decoder"].items()}

    with open(tjson_p, encoding="utf-8") as fh:
        tjson = json.load(fh)
    pre_tok = tjson["pre_tokenizer"]
    if pre_tok.get("type") == "Sequence":
        pat_str = str(pre_tok["pretokenizers"][0]["pattern"]["Regex"])
    else:
        pat_str = str(pre_tok["pattern"]["Regex"])

    return tiktoken.Encoding(
        name="h200k_base_chat",
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )


class HfInkling2Renderer:
    """Cross-platform Inkling-2-Mini ``tml_v0`` renderer backed by official HF ``h200k_base_chat``."""

    def __init__(self, repo_id: str = HF_INKLING2_REPO) -> None:
        self.repo_id = repo_id
        self._enc = _load_h200k_tiktoken(repo_id)

    def encode_ordinary(self, text: str) -> list[int]:
        return list(self._enc.encode_ordinary(text))

    def decode_ordinary(self, tokens: list[int]) -> str:
        clean = [int(t) for t in tokens if 0 <= int(t) < TOK_FIRST_SPECIAL]
        return self._enc.decode(clean) if clean else ""

    def get_stop_sequences(self) -> list[int]:
        return [TOK_MODEL_END_SAMPLING]

    def _encode_message_tokens(self, msg: dict[str, Any]) -> list[int]:
        role = str(msg["role"])
        if role not in _ROLE_TO_TOKEN:
            raise ValueError(f"Unknown message role: {role!r}")
        rtok = _ROLE_TO_TOKEN[role]
        toks: list[int] = []

        if role == "assistant" and msg.get("reasoning_content"):
            toks.append(rtok)
            toks.append(TOK_CONTENT_THINKING)
            toks.extend(self.encode_ordinary(str(msg["reasoning_content"])))
            toks.append(TOK_END_MESSAGE)

        content = msg.get("content", "")
        if isinstance(content, str):
            if content or not (role == "assistant" and msg.get("reasoning_content")):
                toks.append(rtok)
                toks.append(TOK_CONTENT_TEXT)
                toks.extend(self.encode_ordinary(content))
                toks.append(TOK_END_MESSAGE)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    toks.append(rtok)
                    toks.append(TOK_CONTENT_TEXT)
                    toks.extend(self.encode_ordinary(part))
                    toks.append(TOK_END_MESSAGE)
                elif isinstance(part, dict):
                    ptype = str(part.get("type", "text"))
                    if ptype == "thinking":
                        toks.append(rtok)
                        toks.append(TOK_CONTENT_THINKING)
                        toks.extend(self.encode_ordinary(str(part.get("thinking", ""))))
                        toks.append(TOK_END_MESSAGE)
                    elif ptype in ("text", "input_text"):
                        toks.append(rtok)
                        toks.append(TOK_CONTENT_TEXT)
                        toks.extend(self.encode_ordinary(str(part.get("text", ""))))
                        toks.append(TOK_END_MESSAGE)
                    else:
                        raise ValueError(f"Unsupported content part type: {ptype!r}")
        if role == "assistant":
            toks.append(TOK_MODEL_END_SAMPLING)
        return toks

    def _effort_tokens(self, effort: float) -> list[int]:
        eff_str = _format_effort_str(effort)
        return [
            TOK_MESSAGE_SYSTEM,
            TOK_CONTENT_TEXT,
            *self.encode_ordinary(f"Thinking effort level: {eff_str}"),
            TOK_END_MESSAGE,
        ]

    def render_tokens_and_weights(
        self,
        messages: list[dict[str, Any]],
        *,
        effort: float = 0.9,
        train_on_what: Any = "all_assistant_messages",
    ) -> tuple[list[int], list[float]]:
        tow = _train_on_what_name(train_on_what)
        asst_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
        if tow == "all_assistant_messages":
            target_set = set(asst_indices)
        elif tow == "last_assistant_message":
            target_set = {asst_indices[-1]} if asst_indices else set()
        elif tow == "customized":
            target_set = {i for i in asst_indices if messages[i].get("trainable", True)}
        else:
            target_set = set(asst_indices)

        tokens: list[int] = []
        weights: list[float] = []
        effort_emitted = False

        for idx, msg in enumerate(messages):
            role = str(msg["role"])
            if not effort_emitted and role != "system":
                et = self._effort_tokens(effort)
                tokens.extend(et)
                weights.extend([0.0] * len(et))
                effort_emitted = True
            mt = self._encode_message_tokens(msg)
            w_val = 1.0 if (role == "assistant" and idx in target_set) else 0.0
            tokens.extend(mt)
            weights.extend([w_val] * len(mt))

        if not effort_emitted:
            et = self._effort_tokens(effort)
            tokens.extend(et)
            weights.extend([0.0] * len(et))

        return tokens, weights

    def build_generation_prompt(
        self,
        messages: list[dict[str, Any]],
        role: str = "assistant",
        prefill: str | None = None,
        effort: float = 0.9,
    ) -> Any:
        import tinker

        if role != "assistant":
            raise NotImplementedError("tml_v0 only supports assistant generation")
        if prefill is not None:
            raise NotImplementedError("tml_v0 does not support assistant prefill")
        tokens, _ = self.render_tokens_and_weights(messages, effort=effort)
        return tinker.ModelInput.from_ints(tokens)

    def build_supervised_example(
        self,
        messages: list[dict[str, Any]],
        train_on_what: Any = "all_assistant_messages",
        effort: float = 0.9,
    ) -> tuple[Any, Any]:
        import tinker
        import torch

        tokens, weights = self.render_tokens_and_weights(messages, effort=effort, train_on_what=train_on_what)
        return tinker.ModelInput.from_ints(tokens), torch.tensor(weights, dtype=torch.float32)

    def parse_response(self, response: list[int]) -> tuple[dict[str, Any], Any]:
        from tinker_cookbook.renderers.base import ParseTermination

        toks = [int(t) for t in response]
        saw_end = TOK_MODEL_END_SAMPLING in toks
        if saw_end:
            toks = toks[: toks.index(TOK_MODEL_END_SAMPLING)]

        parts: list[dict[str, Any]] = []
        i = 0
        n = len(toks)
        valid_struct = True
        while i < n:
            if toks[i] != TOK_MESSAGE_MODEL:
                valid_struct = False
                break
            i += 1
            if i >= n:
                valid_struct = False
                break
            ctype = toks[i]
            if ctype not in (TOK_CONTENT_THINKING, TOK_CONTENT_TEXT):
                valid_struct = False
                break
            i += 1
            body_start = i
            while i < n and toks[i] != TOK_END_MESSAGE:
                i += 1
            body_toks = toks[body_start:i]
            if i >= n:
                # Truncated mid-block before <|end_message|>
                valid_struct = False
                text_body = self.decode_ordinary(body_toks)
                if ctype == TOK_CONTENT_THINKING:
                    parts.append({"type": "thinking", "thinking": text_body})
                else:
                    parts.append({"type": "text", "text": text_body})
                break
            i += 1  # consume <|end_message|>
            text_body = self.decode_ordinary(body_toks)
            if ctype == TOK_CONTENT_THINKING:
                parts.append({"type": "thinking", "thinking": text_body})
            else:
                parts.append({"type": "text", "text": text_body})

        if not parts:
            msg: dict[str, Any] = {"role": "assistant", "content": self.decode_ordinary(toks)}
            return msg, ParseTermination.MALFORMED

        term = ParseTermination.STOP_SEQUENCE if (saw_end and valid_struct) else ParseTermination.MALFORMED
        if len(parts) == 1 and parts[0]["type"] == "text":
            return {"role": "assistant", "content": parts[0]["text"]}, term
        return {"role": "assistant", "content": parts}, term


class RemoteTmlV0Renderer:
    """Drop-in ``TmlV0Renderer`` client talking to a local ``serve_tml_renderer`` HTTP bridge."""

    def __init__(self, base_url: str = "http://127.0.0.1:18743", *, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._stop_cache: list[int] | None = None
        self._lock = threading.Lock()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_stop_sequences(self) -> list[int]:
        if self._stop_cache is None:
            with self._lock:
                if self._stop_cache is None:
                    data = self._post("/stop_sequences", {})
                    self._stop_cache = [int(x) for x in data["stop"]]
        return list(self._stop_cache)

    def build_generation_prompt(
        self,
        messages: list[dict[str, Any]],
        role: str = "assistant",
        prefill: str | None = None,
        effort: float = 0.9,
    ) -> Any:
        import tinker

        data = self._post(
            "/build_generation_prompt",
            {"messages": messages, "role": role, "prefill": prefill, "effort": float(effort)},
        )
        return tinker.ModelInput.from_ints([int(t) for t in data["tokens"]])

    def parse_response(self, response: list[int]) -> tuple[dict[str, Any], Any]:
        from tinker_cookbook.renderers.base import ParseTermination

        data = self._post("/parse_response", {"tokens": [int(t) for t in response]})
        term_str = str(data["termination"])
        term = ParseTermination.STOP_SEQUENCE if term_str == "stop_sequence" else ParseTermination.MALFORMED
        return dict(data["message"]), term

    def build_supervised_example(
        self,
        messages: list[dict[str, Any]],
        train_on_what: Any = "all_assistant_messages",
        effort: float = 0.9,
    ) -> tuple[Any, Any]:
        import tinker
        import torch

        data = self._post(
            "/build_supervised_example",
            {
                "messages": messages,
                "train_on_what": _train_on_what_name(train_on_what),
                "effort": float(effort),
            },
        )
        mi = tinker.ModelInput.from_ints([int(t) for t in data["tokens"]])
        weights = torch.tensor([float(w) for w in data["weights"]], dtype=torch.float32)
        return mi, weights


def _flatten_model_input_ints(model_input: Any) -> list[int]:
    if hasattr(model_input, "to_ints"):
        return [int(x) for x in model_input.to_ints()]
    out: list[int] = []
    for ch in getattr(model_input, "chunks", ()):
        toks = getattr(ch, "tokens", None)
        if toks is not None:
            out.extend(int(x) for x in toks)
    return out


def serve_tml_renderer(host: str = "127.0.0.1", port: int = 18743) -> None:
    """Run a threaded loopback HTTP server backed by real ``TmlV0Renderer`` (Inkling-2-Mini)."""
    from tinker_cookbook import renderers, tokenizer_utils
    from tinker_cookbook.renderers.base import TrainOnWhat

    from datagoblin.goblinbench_v3.tinker_runner import MODEL

    tok = tokenizer_utils.get_tokenizer(MODEL)
    rend = renderers.get_renderer("tml_v0", tok, model_name=MODEL)
    stop_seq = [int(x) for x in rend.get_stop_sequences()]
    render_lock = threading.Lock()

    tow_map = {
        "all_assistant_messages": TrainOnWhat.ALL_ASSISTANT_MESSAGES,
        "last_assistant_message": TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        "customized": TrainOnWhat.CUSTOMIZED,
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _reply(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, {"ok": True, "model": MODEL, "stop_len": len(stop_seq)})
            else:
                self._reply(404, {"error": "not_found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            try:
                if self.path == "/stop_sequences":
                    self._reply(200, {"stop": stop_seq})
                elif self.path == "/build_generation_prompt":
                    with render_lock:
                        mi = rend.build_generation_prompt(
                            req["messages"],
                            role=req.get("role", "assistant"),
                            prefill=req.get("prefill"),
                            effort=float(req.get("effort", 0.9)),
                        )
                    self._reply(200, {"tokens": _flatten_model_input_ints(mi)})
                elif self.path == "/parse_response":
                    with render_lock:
                        msg, term = rend.parse_response([int(t) for t in req["tokens"]])
                    term_val = getattr(term, "value", str(term))
                    self._reply(200, {"message": dict(msg), "termination": str(term_val)})
                elif self.path == "/build_supervised_example":
                    tow_key = str(req.get("train_on_what", "all_assistant_messages")).lower()
                    tow = tow_map.get(tow_key, TrainOnWhat.ALL_ASSISTANT_MESSAGES)
                    with render_lock:
                        mi, weights = rend.build_supervised_example(
                            req["messages"],
                            train_on_what=tow,
                            effort=float(req.get("effort", 0.9)),
                        )
                    w_list = [float(x) for x in weights.tolist()]
                    self._reply(200, {"tokens": _flatten_model_input_ints(mi), "weights": w_list})
                else:
                    self._reply(404, {"error": "unknown_endpoint"})
            except Exception as exc:
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((host, port), _Handler)
    print(f"TML_RENDERER_READY http://{host}:{port}", flush=True)
    srv.serve_forever()
