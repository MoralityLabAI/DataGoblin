"""Deterministic call table: every model call is cached by key so arms are pure functions of logged calls."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from menu_envs import LABELS, Task, perm_for


class Missing(KeyError):
    pass


def key_of(model: str, task: Task, k: int, depth: int | None, prop: int | None, variant: str = "") -> str:
    return f"{model}|{depth}|{k}|{prop}|{task.family}|{task.root}|{variant}"


class Table:
    def __init__(self, path: Path, adapters: dict | None = None, guard=None):
        self.path, self.adapters, self.guard = Path(path), adapters or {}, guard
        self.rows: dict[str, dict] = {}
        self.locks = {m: threading.Lock() for m in self.adapters}
        self.io = threading.Lock()
        self.live_calls = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[r["key"]] = r

    def call(self, model: str, task: Task, k: int = 0, depth: int | None = None, prop: int | None = None,
             variant: str = "") -> dict:
        key = key_of(model, task, k, depth, prop, variant)
        r = self.rows.get(key)
        if r is not None:
            return r
        if model not in self.adapters:
            raise Missing(key)
        perm = perm_for(task, k)
        note = ""
        if prop is not None:
            note = f"A colleague proposed {LABELS[perm.index(prop)]}. Check it and give your final answer. "
        prompt = task.render(perm, note)
        with self.locks[model]:
            r = self.rows.get(key)
            if r is not None:
                return r
            s = self.adapters[model].score(prompt, task.n, depth)
            if self.guard:
                self.guard.check()
        canon = [0.0] * task.n
        for j, c in enumerate(perm):
            canon[c] = s["lp"][j]
        r = {"key": key, "model": model, "depth": depth, "perm": k, "prop": prop, "family": task.family,
             "root": task.root, "split": task.split, "lp": canon, "mass": s["mass"], "cpu": s["cpu"],
             "wall": s["wall"], "tokens": s["tokens"]}
        with self.io:
            self.rows[key] = r
            self.live_calls += 1
            with self.path.open("a") as f:
                f.write(json.dumps(r) + "\n")
        return r
