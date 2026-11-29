"""CPU dyad runtime: resident DG (native Aleph 1B Q4) + resident Liquid (llama.cpp server), RSS-tree guard.

Scoring protocol: both models score the next-token distribution over the option letters after "Answer:". Calls are
deterministic (argmax/greedy, temperature 0, fixed thread counts) and logged with process CPU seconds.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil

LABELS = "ABCDE"
RSS_CAP = 6 << 30


class RssGuard:
    """Samples combined process-tree RSS; records peak and flags a cap violation (checked by callers)."""

    def __init__(self, cap: int = RSS_CAP, period: float = 0.1):
        self.cap, self.period = cap, period
        self.peak = 0
        self.violated = False
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self.timeline: list[tuple[float, int]] = []
        self._t0 = time.monotonic()

    def _tree(self) -> int:
        me = psutil.Process()
        total = 0
        for p in [me, *me.children(recursive=True)]:
            with contextlib.suppress(psutil.Error):
                total += p.memory_info().rss
        return total

    def _run(self):
        n = 0
        while not self._stop.is_set():
            rss = self._tree()
            self.peak = max(self.peak, rss)
            if rss > self.cap:
                self.violated = True
            n += 1
            if n % 10 == 0:
                self.timeline.append((round(time.monotonic() - self._t0, 1), rss))
            time.sleep(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._t.join()

    def check(self):
        if self.violated:
            raise MemoryError(f"combined RSS cap exceeded: peak {self.peak / 2**30:.2f} GiB")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for c in iter(lambda: f.read(8 << 20), b""):
            h.update(c)
    return h.hexdigest()


def log_softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    z = m + math.log(sum(math.exp(x - m) for x in xs))
    return [x - z for x in xs]


class ModelAdapter:
    """Extensible model interface (third-model hook: Ternary Bonsai / Inkling 2 Mini)."""
    name = "abstract"

    def load(self) -> dict:  # returns load receipt incl. cold-load seconds
        raise NotImplementedError

    def score(self, prompt: str, n_labels: int, depth: int | None = None) -> dict:
        """Return {'lp': log-probs over labels (len n_labels), 'mass': prob mass on labels pre-renorm,
        'cpu': process CPU s, 'wall': s, 'tokens': prompt tokens}."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class LiquidAdapter(ModelAdapter):
    name = "liquid"

    def __init__(self, server: Path, gguf: Path, threads: int = 2, ctx: int = 1024, port: int = 18081,
                 logdir: Path = Path(".")):
        self.server, self.gguf, self.threads, self.ctx, self.port = server, gguf, threads, ctx, port
        self.logdir = logdir
        self.proc: subprocess.Popen | None = None
        self.ps: psutil.Process | None = None

    def _req(self, path: str, body: dict | None = None, timeout: int = 300):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def load(self) -> dict:
        env = dict(os.environ, LD_LIBRARY_PATH=f"{self.server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}",
                   CUDA_VISIBLE_DEVICES="")
        cmd = [str(self.server), "-m", str(self.gguf), "--host", "127.0.0.1", "--port", str(self.port), "-c",
               str(self.ctx), "-t", str(self.threads), "-ngl", "0", "--parallel", "1", "--seed", "1234", "--no-warmup"]
        t0 = time.monotonic()
        self.log = (self.logdir / "llama.log").open("w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self.ps = psutil.Process(self.proc.pid)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited early")
            try:
                if self._req("health", timeout=2).get("status") == "ok":
                    break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("llama-server health")
        cpu = sum(self.ps.cpu_times()[:2])
        # tokens for letters
        self.letter_tokens = {}
        for lab in LABELS:
            ids = self._req("tokenize", {"content": " " + lab, "add_special": False})["tokens"]
            self.letter_tokens[lab] = ids
        return {
            "cold_load_wall_s": time.monotonic() - t0,
            "cold_load_cpu_s": cpu,
            "rss_after_load": self.ps.memory_info().rss,
        }

    def score(self, prompt: str, n_labels: int, depth: int | None = None) -> dict:
        cpu0 = sum(self.ps.cpu_times()[:2])
        t0 = time.monotonic()
        out = self._req("completion", {"prompt": prompt, "n_predict": 1, "temperature": 0.0, "n_probs": 64,
                                       "cache_prompt": True, "seed": 1234})
        wall = time.monotonic() - t0
        cpu = sum(self.ps.cpu_times()[:2]) - cpu0
        entry = out["completion_probabilities"][0]
        top = entry.get("top_logprobs") or entry.get("top_probs") or []
        scores = {}
        for t in top:
            tok = t["token"].strip()
            lp = t.get("logprob", math.log(max(t.get("prob", 1e-12), 1e-12)))
            if tok in LABELS[:n_labels]:
                scores[tok] = max(scores.get(tok, -1e9), lp)
        raw = [scores.get(lab, -30.0) for lab in LABELS[:n_labels]]
        mass = sum(math.exp(x) for x in raw)
        return {"lp": log_softmax(raw), "mass": mass, "cpu": cpu, "wall": wall,
                "tokens": out.get("tokens_evaluated", -1), "cached": out.get("tokens_cached", 0)}

    def generate(self, prompt: str, n: int) -> dict:
        cpu0 = sum(self.ps.cpu_times()[:2])
        t0 = time.monotonic()
        out = self._req("completion", {"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False,
                                       "seed": 1234})
        return {"text": out["content"], "wall": time.monotonic() - t0, "cpu": sum(self.ps.cpu_times()[:2]) - cpu0,
                "timings": out.get("timings", {})}

    def close(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.log.close()


class DGAdapter(ModelAdapter):
    name = "dg"

    def __init__(self, weights: Path, tokenizer: Path, engine_root: Path, threads: int = 2, capacity: int = 512,
                 depths=(1, 2, 4)):
        self.weights, self.tokenizer, self.engine_root = weights, tokenizer, engine_root
        self.threads, self.capacity, self.depths = threads, capacity, tuple(depths)
        self.sessions: dict[int, object] = {}

    def load(self) -> dict:
        sys.path.insert(0, str(self.engine_root))
        import torch
        from Agonist.cpu_runner import native_backend as nb
        from Agonist.cpu_runner.engine import Config, schedule
        from tokenizers import Tokenizer
        self.torch, self.nb = torch, nb
        torch.set_num_threads(self.threads)
        cpu0, t0 = time.process_time(), time.monotonic()
        self.tok = Tokenizer.from_file(str(self.tokenizer))
        self.cfg = Config.aleph_1b()
        self.model = nb.NativeModelHandle.from_safetensors_streaming(self.weights, self.cfg, dtype="q4")
        self.pool = nb.NativePool(threads=self.threads, affinity="os_default")
        for r in self.depths:
            self.sessions[r] = nb.NativeSessionHandle(
                self.model, 1, self.capacity, schedule(r, 1), pool=self.pool, isa="auto"
            )
        self.letter_ids = {}
        for lab in LABELS:
            ids = self.tok.encode(" " + lab, add_special_tokens=False).ids
            if len(ids) != 1:
                raise ValueError("letter not a single token")
            self.letter_ids[lab] = ids[0]
        if len(set(self.letter_ids.values())) != len(LABELS):
            raise ValueError("letter token collision")
        return {"cold_load_wall_s": time.monotonic() - t0, "cold_load_cpu_s": time.process_time() - cpu0,
                "sessions": sorted(self.sessions), "capacity": self.capacity}

    def score(self, prompt: str, n_labels: int, depth: int | None = None) -> dict:
        r = depth or 2
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + 1 > self.capacity:
            raise ValueError("prompt exceeds bounded context")
        s = self.sessions[r]
        s.reset()
        cpu0, t0 = time.process_time(), time.monotonic()
        logits = s.advance(self.torch.tensor([ids], dtype=self.torch.long))
        wall, cpu = time.monotonic() - t0, time.process_time() - cpu0
        full = self.torch.log_softmax(logits[0].float(), dim=-1)
        raw = [float(full[self.letter_ids[lab]]) for lab in LABELS[:n_labels]]
        return {"lp": log_softmax(raw), "mass": sum(math.exp(x) for x in raw), "cpu": cpu, "wall": wall,
                "tokens": len(ids), "visits": s.last_executed_visits}

    def decode(self, prompt: str, steps: int, depth: int = 2) -> dict:
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        s = self.sessions[depth]
        s.reset()
        logits = s.advance(self.torch.tensor([ids], dtype=self.torch.long))
        first = logits.argmax(dim=-1)
        cpu0, t0 = time.process_time(), time.monotonic()
        _out, _visits = s.decode_loop(first, steps)
        return {"wall": time.monotonic() - t0, "cpu": time.process_time() - cpu0, "tokens": steps}

    def close(self):
        for s in self.sessions.values():
            s.close()
        self.pool.close()
        self.model.close()
