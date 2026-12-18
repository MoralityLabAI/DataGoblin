"""Loopback-only completion service for the native direct-A Aleph checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import struct
import time
import uuid
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore, Lock

import psutil
import torch
from tokenizers import Tokenizer

from . import native_backend as nb
from .engine import Config, schedule

LOG = logging.getLogger("aleph.serve")
MODEL_SHA = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
MAX_BODY = 256 * 1024


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_native(path: Path, expected: str, cfg: Config) -> None:
    """Check complete file identity and tensor geometry before the native FFI reads it."""
    if digest(path) != expected:
        raise ValueError("source checkpoint SHA-256 mismatch")
    d, k = cfg.width, cfg.width // cfg.heads * cfg.kv
    shapes = {"embed.weight": [cfg.vocab, d], "norm.weight": [d]}
    for i in range(cfg.num_physical_blocks):
        ff = cfg.block_ff(i)
        for name, shape in {
            "n1.weight": [d], "n2.weight": [d], "q.weight": [d, d],
            "kp.weight": [k, d], "v.weight": [k, d], "o.weight": [d, d],
            "gate.weight": [ff, d], "up.weight": [ff, d], "down.weight": [d, ff],
        }.items():
            shapes[f"blocks.{i}.{name}"] = shape
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if not 1 <= size <= 1 << 20:
            raise ValueError("unexpected safetensors header length")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    if set(header) != set(shapes):
        raise ValueError("unexpected native tensor keys")
    spans = []
    for key, shape in shapes.items():
        meta = header[key]
        lo, hi = meta["data_offsets"]
        if meta["dtype"] != "F32" or meta["shape"] != shape or hi - lo != 4 * math.prod(shape):
            raise ValueError(f"unexpected native tensor: {key}")
        spans.append((lo, hi))
    end = 0
    for lo, hi in sorted(spans):
        if lo != end:
            raise ValueError("noncontiguous or overlapping tensor data")
        end = hi
    if path.stat().st_size != 8 + size + end:
        raise ValueError("unexpected safetensors payload size")


def check_packed_header(path: Path, source_sha: str, cfg: Config, dtype: str, packing: str) -> None:
    with path.open("rb") as f:
        h = f.read(256)
    if len(h) != 256 or h[:8] != b"ALEPHP03" or h[28:60] != bytes.fromhex(source_sha):
        raise ValueError("packed artifact identity mismatch")
    expected = (
        cfg.width, cfg.vocab, cfg.heads, cfg.kv, cfg.context,
        cfg.num_physical_blocks, nb.DTYPE_MAP[dtype], nb.PACK_MAP[packing],
    )
    if struct.unpack_from("<8I", h, 60) != expected:
        raise ValueError("packed artifact geometry, precision or layout mismatch")
    if path.stat().st_size != 256 + struct.unpack_from("<Q", h, 96)[0]:
        raise ValueError("packed artifact length mismatch")


def load_model(source, source_sha, cache, cfg, dtype, packing):
    """Only pack a verified source; publish the local trusted cache atomically."""
    if cache.exists():
        check_packed_header(cache, source_sha, cfg, dtype, packing)
        return nb.NativeModelHandle.load_packed(
            cache, cfg, expected_source_sha256=source_sha, dtype=dtype, pack_mode=packing, strict_isa=True,
        )
    if source is None:
        raise ValueError("provide --checkpoint for the first pack")
    verify_native(source, source_sha, cfg)
    nm = nb.NativeModelHandle.from_safetensors_streaming(source, cfg, dtype=dtype, pack_mode=packing)
    tmp = cache.with_name(f".{cache.name}.{uuid.uuid4().hex}.partial")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        nm.save_packed(tmp, source_sha)
        check_packed_header(tmp, source_sha, cfg, dtype, packing)
        os.replace(tmp, cache)
    except BaseException:
        nm.close()
        raise
    finally:
        tmp.unlink(missing_ok=True)
    return nm


class Busy(RuntimeError):
    """Host resource guard rejected the request."""


class Runtime:
    def __init__(self, model, pool, tokenizer, model_id, *, dtype, threads, packing,
                 max_batch=16, max_tokens=512, kv_mib=2048, prefill_positions=2048,
                 min_free_mib=2048, eos_ids=(), isa="auto"):
        self.model, self.pool, self.tokenizer, self.model_id = model, pool, tokenizer, model_id
        self.cfg = model.cfg
        self.word = schedule(2, 1)
        self.dtype, self.threads, self.packing, self.isa = dtype, threads, packing, isa
        self.max_batch, self.max_tokens = max_batch, max_tokens
        self.kv_cap = kv_mib << 20
        self.prefill_positions = prefill_positions
        self.min_free = min_free_mib << 20
        self.eos = frozenset(eos_ids)
        self.lock = Lock()

    def health(self):
        return {
            "status": "ok", "model": self.model_id, "device": "cpu", "precision": self.dtype,
            "threads": self.threads, "pack_mode": self.packing, "context": self.cfg.context,
            "logical_visits": len(self.word), "max_batch": self.max_batch, "kv_cache_dtype": "fp32",
            "pid": os.getpid(), "vocab": self.cfg.vocab, "max_tokens": self.max_tokens,
            "prefill_positions": self.prefill_positions, "kv_cache_bytes_limit": self.kv_cap,
        }

    def _prompt_ids(self, p):
        if isinstance(p, str):
            ids = self.tokenizer.encode(p, add_special_tokens=False).ids
        elif isinstance(p, list):
            ids = p
        else:
            raise ValueError("prompt must be text or token IDs")
        if not ids or any(type(t) is not int or not 0 <= t < self.cfg.vocab for t in ids):
            raise ValueError("invalid or empty prompt")
        return ids

    def request(self, body, legacy=False):
        if not isinstance(body, dict):
            raise ValueError("expected JSON object")
        # Raw base-model completions; never silently discard generation options.
        allowed = {"model", "prompt", "max_tokens", "temperature", "top_p", "seed", "stream", "n"}
        if legacy:
            allowed |= {"n_predict", "cache_prompt"}
        if set(body) - allowed:
            raise ValueError("unsupported request option")
        if body.get("model", self.model_id) != self.model_id:
            raise ValueError("unknown model")
        if body.get("stream", False) is not False or body.get("n", 1) != 1:
            raise ValueError("only non-streaming n=1 completions are supported")
        if legacy and body.get("cache_prompt", False) is not False:
            raise ValueError("cross-request cache_prompt is unsupported")
        if legacy and "max_tokens" in body and "n_predict" in body:
            raise ValueError("choose max_tokens or n_predict")
        n = body.get("max_tokens", body.get("n_predict", 64))
        if type(n) is not int or not 1 <= n <= self.max_tokens:
            raise ValueError("max_tokens outside configured bounds")
        temp, top_p = body.get("temperature", 0), body.get("top_p", 1)
        if type(temp) not in (int, float) or not math.isfinite(temp) or not 0 <= temp <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0,1]")
        if temp == 0 and top_p != 1:
            raise ValueError("top_p requires nonzero temperature")
        seed = body.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("seed outside supported range")
        p = body.get("prompt")
        if isinstance(p, str) or (isinstance(p, list) and p and all(type(t) is int for t in p)):
            prompts = [p]
        elif isinstance(p, list) and 1 <= len(p) <= self.max_batch and not legacy:
            prompts = p
        else:
            raise ValueError("invalid prompt or batch size")
        if len(prompts) > self.max_batch:
            raise ValueError("too many prompts")
        ids = [self._prompt_ids(x) for x in prompts]
        if any(len(x) + n > self.cfg.context or len(x) > self.prefill_positions for x in ids):
            raise ValueError("prompt plus generation exceeds context or prefill cap")
        # Group only equal-length prefixes; no padding or shared logical KV.
        groups = {}
        for i, row in enumerate(ids):
            groups.setdefault(len(row), []).append(i)
        result = [None] * len(ids)
        with self.lock:
            for length, indices in groups.items():
                per_row = 2 * len(self.word) * self.cfg.kv * (self.cfg.width // self.cfg.heads)
                per_row *= (length + n - 1) * 4
                cap = min(self.max_batch, self.kv_cap // per_row, self.prefill_positions // length)
                if cap < 1:
                    raise ValueError("single sequence exceeds KV budget")
                for j in range(0, len(indices), cap):
                    selected = indices[j:j + cap]
                    # Conservative scratch allowance; use OS limits for hard process-wide bounds.
                    need = self.min_free + len(selected) * (per_row + length * (256 << 10))
                    if psutil.virtual_memory().available < need:
                        raise Busy("insufficient free system memory")
                    rows = [ids[i] for i in selected]
                    seeds = [None if seed is None else (seed + i) % (2**63) for i in selected]
                    out = self._generate(rows, n, temp, top_p, seeds)
                    for idx, item in zip(selected, out, strict=True):
                        result[idx] = item
        choices = [
            {"index": i, "text": self.tokenizer.decode(tokens, skip_special_tokens=True),
             "finish_reason": reason, "logprobs": None}
            for i, (tokens, reason) in enumerate(result)
        ]
        usage = {"prompt_tokens": sum(map(len, ids)), "completion_tokens": sum(len(x[0]) for x in result)}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        if legacy:
            return {"content": choices[0]["text"], "tokens_evaluated": usage["prompt_tokens"],
                    "tokens_predicted": usage["completion_tokens"], "stop": True,
                    "stopped_eos": choices[0]["finish_reason"] == "stop",
                    "stopped_limit": choices[0]["finish_reason"] == "length",
                    "model": self.model_id}
        return {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion",
                "created": int(time.time()), "model": self.model_id, "choices": choices, "usage": usage}

    @torch.inference_mode()
    def _generate(self, rows, n, temp, top_p, seeds):
        batch = len(rows)
        ids = torch.tensor(rows, dtype=torch.long, device="cpu")
        sess = nb.NativeSessionHandle(
            self.model, batch, len(rows[0]) + n - 1, self.word, pool=self.pool,
            kv_dtype="fp32", shared_kv_by_block=False, adaptive_kv_mode="fixed", isa=self.isa,
        )
        try:
            logits = sess.advance(ids)
            if temp == 0:
                first = logits.argmax(-1)
                if n > 1:
                    tail, _ = sess.decode_loop(first, n - 1)
                    generated = torch.cat((first[:, None], tail), dim=1).tolist()
                else:
                    generated = first[:, None].tolist()
            else:
                rngs = []
                for seed in seeds:
                    g = torch.Generator(device="cpu")
                    g.seed() if seed is None else g.manual_seed(seed)
                    rngs.append(g)
                generated = [[] for _ in rows]
                finished = [False] * batch
                for step in range(n):
                    nxt = []
                    for i, g in enumerate(rngs):
                        if finished[i]:
                            nxt.append(generated[i][-1])
                            continue
                        probs = torch.softmax(logits[i].float() / temp, dim=-1)
                        if top_p < 1:
                            p, ix = probs.sort(descending=True)
                            p = p.masked_fill(p.cumsum(0) - p >= top_p, 0)
                            token = int(ix[torch.multinomial(p, 1, generator=g)].item())
                        else:
                            token = int(torch.multinomial(probs, 1, generator=g).item())
                        generated[i].append(token)
                        nxt.append(token)
                        finished[i] = token in self.eos
                    if step + 1 == n or all(finished):
                        break
                    logits = sess.advance(torch.tensor(nxt, dtype=torch.long, device="cpu")[:, None])
            out = []
            for row in generated:
                stop = next((i for i, t in enumerate(row) if t in self.eos), None)
                # Greedy fused decode may compute beyond EOS; only returned prefix counts as completion.
                out.append((row[:stop] if stop is not None else row, "stop" if stop is not None else "length"))
            return out
        finally:
            sess.close()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def log_message(self, *_):
        # No prompts, request paths or generated text in logs.
        pass

    def send_json(self, status, body):
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def do_GET(self):
        rt = self.server.runtime
        if self.path == "/health":
            self.send_json(200, rt.health())
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [
                {"id": rt.model_id, "object": "model", "owned_by": "local"},
            ]})
        else:
            self.send_json(404, {"error": {"message": "unknown endpoint"}})

    def do_POST(self):
        if self.path not in ("/v1/completions", "/completion"):
            self.send_json(404, {"error": {"message": "unknown endpoint"}})
            return
        try:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("chunked requests unsupported")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("expected application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= MAX_BODY:
                raise ValueError("request body outside allowed bounds")
            body = json.loads(self.rfile.read(length))
            reply = self.server.runtime.request(body, legacy=self.path == "/completion")
        except (ValueError, UnicodeError, TimeoutError) as e:
            self.send_json(400, {"error": {"message": str(e)}})
        except Busy as e:
            self.send_json(503, {"error": {"message": str(e)}})
        except Exception:
            LOG.error("inference failed")
            self.send_json(500, {"error": {"message": "local inference failed"}})
        else:
            self.send_json(200, reply)


class Server(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 16

    def __init__(self, port, runtime, slots=4):
        self.runtime = runtime
        self.slots = BoundedSemaphore(slots)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sha256", default=MODEL_SHA)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--tokenizer-sha256", default=TOKENIZER_SHA)
    p.add_argument("--packed-cache", type=Path, required=True)
    p.add_argument("--dtype", choices=("q4", "q8", "bf16", "fp32"), default="q4")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--kv-mib", type=int, default=2048)
    p.add_argument("--prefill-positions", type=int, default=2048)
    p.add_argument("--min-free-mib", type=int, default=2048)
    p.add_argument("--eos-id", type=int, action="append")
    a = p.parse_args()
    if not 1 <= a.port <= 65535 or not 0 <= a.threads <= 256 or not 1 <= a.max_batch <= 64:
        p.error("invalid port, thread count or batch limit")
    if not 1 <= a.max_tokens <= 2047 or min(a.kv_mib, a.prefill_positions, a.min_free_mib) < 1:
        p.error("invalid resource limits")
    for x in (a.sha256, a.tokenizer_sha256):
        if len(x) != 64 or any(c not in "0123456789abcdef" for c in x):
            p.error("expected lowercase SHA-256")
    if digest(a.tokenizer) != a.tokenizer_sha256:
        p.error("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(a.tokenizer))
    cfg = Config.aleph_1b()
    if tok.get_vocab_size(with_added_tokens=True) != cfg.vocab:
        p.error("tokenizer vocabulary size mismatch")
    eos = a.eos_id
    if eos is None:
        eos = [t for s in ("<|endoftext|>", "<|im_end|>") if (t := tok.token_to_id(s)) is not None]
    if any(not 0 <= t < cfg.vocab for t in eos):
        p.error("invalid EOS token")
    torch.set_num_threads(1)
    auto = nb.auto_cpu_config(dtype=a.dtype, batch=a.max_batch)
    threads = a.threads or int(auto["threads"])
    packing = str(auto["pack_mode"])
    # Keep a precision/layout-specific path; a mismatched file fails closed.
    nm = load_model(a.checkpoint, a.sha256, a.packed_cache, cfg, a.dtype, packing)
    try:
        with nb.NativePool(threads, str(auto["affinity"])) as pool:
            runtime = Runtime(
                nm, pool, tok, f"aleph-{a.sha256}", dtype=a.dtype, threads=threads, packing=packing,
                max_batch=a.max_batch, max_tokens=a.max_tokens, kv_mib=a.kv_mib,
                prefill_positions=a.prefill_positions, min_free_mib=a.min_free_mib, eos_ids=eos,
            )
            with Server(a.port, runtime) as server:
                print(json.dumps({"url": f"http://127.0.0.1:{a.port}", **runtime.health()}), flush=True)
                with suppress(KeyboardInterrupt):
                    server.serve_forever()
    finally:
        nm.close()


if __name__ == "__main__":
    main()
