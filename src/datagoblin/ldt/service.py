"""Bounded LDT35 investigation session; the operator owns all private data.

The only public semantic evidence is a paid membership ledger or a checked
certificate. The worker is a trust boundary relative to MCP tools, not to an
arbitrary local shell or process running with the same OS permissions.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import Any

from training.rlt_gym.ldt35.gym import Machine, Session, suite, word

from .dispatch import dispatch_plan
from .planner import next_plan

MAX_BATCH = 32
MAX_SUFFIXES = 32
MAX_MEMORY = 64
MAX_FILE = 4 * 1024 * 1024
SCHEMA = "ldt.semantic-contract.v1"


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def table(machine: Machine) -> dict:
    return {"T": [list(row) for row in machine.transitions], "Y": list(machine.outputs), "start": machine.start}


def equivalent(a: Machine, b: Machine) -> bool:
    """Independent product BFS, using the private reference only inside the verifier."""
    todo = deque([(a.start, b.start)])
    seen = set()
    while todo:
        i, j = todo.popleft()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if a.outputs[i] != b.outputs[j]:
            return False
        todo.extend(zip(a.transitions[i], b.transitions[j], strict=True))
    return True


def integer(value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("invalid integer or limit")
    return value


def identity(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", value):
        raise ValueError("invalid task identity")
    return value


def load_config(path: Path) -> dict:
    if path.stat().st_size > MAX_FILE:
        raise ValueError("configuration too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("configuration must be an object")
    return data


class Investigation:
    def __init__(self, config: dict, state_dir: Path, read_only: bool = False):
        self.task_id = identity(config["task_id"])
        self.version = identity(config["version"])
        self.split = config.get("split", "dev")
        if self.split not in {"train", "dev"}:
            raise ValueError("sealed test tasks are not available to the agent")
        self.bound = integer(config["state_bound"], 1, 8)
        self.alphabet = integer(config.get("alphabet", 4), 1, 8)
        self.budget = integer(config.get("query_budget", 512), 1, 4096)
        self.max_length = integer(config.get("max_word_length", 64), 1, 128)
        self.symbol_budget = integer(config.get("symbol_budget", 32768), 1, 524288)
        self.max_calls = integer(config.get("tool_budget", 512), 1, 4096)
        self.read_only = read_only
        self.query_price_us = integer(config.get("query_price_us", 10), 0, 1000000)
        self.replay_attempted = False
        self.teacher = Machine.parse(config["teacher"], self.alphabet, self.bound)
        self.proposal = None
        if config.get("proposal") is not None:
            self.proposal = table(Machine.parse(config["proposal"], self.alphabet, self.bound))
        self.session = self._session()
        self.ledger: dict[tuple[int, ...], int] = {}
        self.symbols = 0
        self.calls = 0
        self.state = "open"
        self.partial: dict | None = None
        self.compiled: Machine | None = None
        self.outcome: dict | None = None
        self.metrics = {"membership_ns": 0, "verification_ns": 0, "replay_ns": 0,
                        "execution_ns": 0, "replay_queries": 0, "issued": 0, "unresolved": 0,
                        "rejected_submissions": 0, "planner_ns": 0, "planner_calls": 0,
                        "replay_symbols": 0, "portfolio_ns": 0, "portfolio_calls": 0, "local_probe_recommendations": 0}
        self.binding = digest({"schema": SCHEMA, "task": self.task_id, "version": self.version,
                               "split": self.split, "bound": self.bound, "alphabet": self.alphabet,
                               "teacher": table(self.teacher)})
        self.db = state_dir / "skills.sqlite3"
        # Read-only sessions never create a directory/database or mutate the ledger.
        if not read_only:
            state_dir.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS skills (task TEXT, version TEXT, binding TEXT, "
                           "packet TEXT NOT NULL, PRIMARY KEY(task, version))")

    def _connect(self):
        # Callers control the state directory, never the agent. The URI is only
        # used in read-only mode, to prevent an accidental creation on lookup.
        if self.read_only:
            return sqlite3.connect(self.db.resolve().as_uri() + "?mode=ro", uri=True)
        return sqlite3.connect(self.db)

    def _session(self) -> Session:
        return Session(table(self.teacher), self.bound, self.alphabet, self.budget, self.max_length)

    def _open(self) -> None:
        if self.read_only or self.state != "open":
            raise ValueError("investigation is read-only or terminal")

    def _remaining(self) -> tuple[int, int]:
        return (self.budget - len(self.ledger) - self.metrics["replay_queries"],
                self.symbol_budget - self.symbols - self.metrics["replay_symbols"])

    def status(self) -> dict:
        return {"schema": SCHEMA, "task_id": self.task_id, "version": self.version, "split": self.split,
                "state": self.state, "read_only": self.read_only, "state_bound": self.bound,
                "alphabet": list(range(self.alphabet)), "query_budget": self.budget,
                "symbol_budget": self.symbol_budget, "max_word_length": self.max_length,
                "queries": len(self.ledger), "symbols": self.symbols,
                "remaining_queries": self._remaining()[0],
                "remaining_symbols": self._remaining()[1],
                "query_price_us": self.query_price_us, "replay_attempted": self.replay_attempted,
                "remaining_tool_calls": self.max_calls - self.calls,
                "proposal": self.proposal, "partial_available": self.partial is not None,
                "outcome": self.outcome, "metrics": dict(self.metrics),
                "contract": "stationary correct deterministic membership; valid finite state bound"}

    def evidence(self, offset: int = 0, limit: int = 32) -> dict:
        offset = integer(offset, 0, self.budget)
        limit = integer(limit, 1, 64)
        rows = list(self.ledger.items())[offset:offset + limit]
        return {"total": len(self.ledger), "offset": offset,
                "rows": [{"word": list(w), "reply": r} for w, r in rows]}

    def _word(self, value: Any) -> tuple[int, ...]:
        return word(value, self.alphabet, self.max_length)

    def _words(self, values: Any, limit: int = MAX_BATCH) -> list[tuple[int, ...]]:
        if not isinstance(values, list) or not 1 <= len(values) <= limit:
            raise ValueError("invalid batch size")
        return [self._word(v) for v in values]

    def query(self, words: list) -> dict:
        self._open()
        ws = self._words(words)
        new = set(ws) - self.ledger.keys()
        if len(new) > self._remaining()[0] or sum(map(len, new)) > self._remaining()[1]:
            raise ValueError("membership budget exhausted; batch was not executed")
        start = time.perf_counter_ns()
        rows = []
        for w in ws:
            if w not in self.ledger:
                self.ledger[w] = self.session.query(w)
                self.symbols += len(w)
            rows.append({"word": list(w), "reply": self.ledger[w]})
        self.metrics["membership_ns"] += time.perf_counter_ns() - start
        return {"rows": rows, "queries": len(self.ledger), "symbols": self.symbols}

    def plan(self, hyp: dict, limit: int = MAX_BATCH) -> dict:
        """A conformance query plan from public hypothesis syntax, never teacher labels."""
        self._open()
        limit = integer(limit, 1, MAX_BATCH)
        m = Machine.parse(hyp, self.alphabet, self.bound)
        missing = []
        for checked, w in enumerate(suite(m, self.bound, self.alphabet), start=1):
            if len(w) > self.max_length:
                return {"status": "word_limit", "words": []}
            if w in self.ledger and self.ledger[w] != m.reply(w):
                return {"status": "counterexample", "word": list(w), "reply": self.ledger[w]}
            if w not in self.ledger:
                missing.append(list(w))
                if len(missing) == limit:
                    return {"status": "needs_evidence", "words": missing, "complete": False}
            if checked > self.budget + MAX_BATCH:
                raise ValueError("conformance scan limit")
        return {"status": "needs_evidence" if missing else "ready", "words": missing, "complete": True}

    def learn_plan(self, limit: int = MAX_BATCH) -> dict:
        """Propose a bounded cold-learning step from already observed evidence."""
        self._open()
        limit = integer(limit, 1, MAX_BATCH)
        started = time.perf_counter_ns()
        self.metrics["planner_calls"] += 1
        try:
            return next_plan(self.ledger, alphabet=self.alphabet, bound=self.bound,
                             max_length=self.max_length, remaining_queries=self._remaining()[0],
                             remaining_symbols=self._remaining()[1], limit=limit)
        finally:
            self.metrics["planner_ns"] += time.perf_counter_ns() - started

    def portfolio_plan(self, strategy: str = "auto", limit: int = MAX_BATCH) -> dict:
        self._open()
        if strategy not in {"auto", "cold", "proposal", "repair", "local_edit", "adaptive"}:
            raise ValueError("invalid portfolio strategy")
        limit = integer(limit, 1, MAX_BATCH)
        start = time.perf_counter_ns()
        self.metrics["portfolio_calls"] += 1
        try:
            plan = dispatch_plan(self.ledger, self.proposal, strategy=strategy, query_price_us=self.query_price_us,
                                 alphabet=self.alphabet, bound=self.bound, max_length=self.max_length,
                                 remaining_queries=self._remaining()[0], remaining_symbols=self._remaining()[1],
                                 initial_budget=self.budget, limit=limit,
                                 local_queries=self.metrics["local_probe_recommendations"])
            if plan.get("phase") == "distinguish":
                self.metrics["local_probe_recommendations"] += len(plan["words"])
            return plan
        finally:
            self.metrics["portfolio_ns"] += time.perf_counter_ns() - start

    def _cover_shape(self, representatives: list, suffixes: list):
        p = self._words(representatives, self.bound)
        w = self._words(suffixes, MAX_SUFFIXES)
        if len(p) != self.bound or len(set(p)) != self.bound or () not in p or () not in w or len(set(w)) != len(w):
            raise ValueError("cover requires distinct representatives and empty access/suffix")
        if max(map(len, p)) + 1 + max(map(len, w)) > self.max_length:
            raise ValueError("cover words exceed maximum length")
        return p, w

    def _cover_info(self, representatives: list, suffixes: list):
        p, w = self._cover_shape(representatives, suffixes)
        missing = list(dict.fromkeys((*a, *b) for a in p for b in w if (*a, *b) not in self.ledger))
        if missing:
            return {"status": "needs_signatures", "words": [list(x) for x in missing[:MAX_BATCH]]}
        sig = [tuple(self.ledger[(*a, *b)] for b in w) for a in p]
        if len(set(sig)) != self.bound:
            return {"status": "indistinct_signatures", "signatures": [list(x) for x in sig]}
        trans = []
        suggestions = []
        for a in p:
            row = []
            for symbol in range(self.alphabet):
                possible = [j for j, v in enumerate(sig) if all(
                    self.ledger.get((*a, symbol, *b), v[k]) == v[k] for k, b in enumerate(w))]
                if not possible:
                    raise ValueError("inconsistent state cover")
                row.append(possible)
                if len(possible) > 1:
                    options = [(min(sum(sig[j][k] for j in possible),
                                    sum(1 - sig[j][k] for j in possible)), k)
                               for k, b in enumerate(w) if (*a, symbol, *b) not in self.ledger]
                    if options:
                        _, k = max(options)
                        suggestions.append(list((*a, symbol, *w[k])))
            trans.append(row)
        return {"status": "cover", "start": p.index(()), "outputs": [s[w.index(())] for s in sig],
                "successors": trans, "words": suggestions[:MAX_BATCH],
                "known_cells": sum(len(x) == 1 for row in trans for x in row)}

    def cover_plan(self, representatives: list, suffixes: list) -> dict:
        self._open()
        return self._cover_info(representatives, suffixes)

    def _audit_partial(self, partial: dict) -> None:
        # Independent exhaustive product audit of every reachable true-state /
        # belief-state pair, not just tested words. Inconsistent claims fail closed.
        todo = deque([(self.teacher.start, frozenset([partial["start"]]))])
        seen = set()
        while todo:
            t, belief = todo.popleft()
            if (t, belief) in seen:
                continue
            seen.add((t, belief))
            outputs = {partial["outputs"][i] for i in belief}
            if len(outputs) == 1 and self.teacher.outputs[t] not in outputs:
                raise ValueError("independent partial certificate audit failed")
            for a in range(self.alphabet):
                next_belief = frozenset(j for i in belief for j in partial["successors"][i][a])
                todo.append((self.teacher.transitions[t][a], next_belief))

    def certify_partial(self, representatives: list, suffixes: list) -> dict:
        self._open()
        start = time.perf_counter_ns()
        result = self._cover_info(representatives, suffixes)
        if result["status"] != "cover":
            return {"verified": False, **result}
        self._audit_partial(result)
        self.partial = result
        self.metrics["verification_ns"] += time.perf_counter_ns() - start
        return {"verified": True, "scope": "partial output only", **result}

    def _record(self, proof: dict, compiled: Machine) -> dict:
        packet = {"schema": SCHEMA, "binding": self.binding, "proof": proof, "compiled": table(compiled),
                  "ledger": [[list(w), r] for w, r in self.ledger.items()]}
        raw = json.dumps(packet, separators=(",", ":"))
        if len(raw.encode()) > MAX_FILE:
            return {"saved": False, "reason": "packet_limit"}
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT binding FROM skills WHERE task=? AND version=?",
                                  (self.task_id, self.version)).fetchone()
            if existing:
                reason = "already_stored" if existing[0] == self.binding else "version_conflict"
                return {"saved": False, "reason": reason}
            if db.execute("SELECT COUNT(*) FROM skills").fetchone()[0] >= MAX_MEMORY:
                return {"saved": False, "reason": "memory_full"}
            db.execute("INSERT INTO skills VALUES (?,?,?,?)", (self.task_id, self.version, self.binding, raw))
        return {"saved": True}

    def _submit(self, proof: dict) -> dict:
        self._open()
        start = time.perf_counter_ns()
        result = self.session.submit(proof)
        if not result.verified or result.compiled is None:
            self.metrics["rejected_submissions"] += 1
            self.metrics["verification_ns"] += time.perf_counter_ns() - start
            return {"verified": False, "reason": "certificate rejected; acquire more evidence"}
        if not equivalent(result.compiled, self.teacher):
            self.state = "fault"
            raise ValueError("independent equivalence audit failed")
        self.compiled = result.compiled
        self.state = "verified"
        self.outcome = {"verified": True, "proof_type": proof["type"], "compiled": table(self.compiled),
                        "queries": len(self.ledger), "symbols": self.symbols, "reused": False}
        try:
            self.outcome["memory"] = self._record(proof, self.compiled)
        except (OSError, sqlite3.Error):
            self.outcome["memory"] = {"saved": False, "reason": "storage_error"}
        self.metrics["verification_ns"] += time.perf_counter_ns() - start
        return dict(self.outcome)

    def submit_cover(self, representatives: list, suffixes: list) -> dict:
        self._cover_shape(representatives, suffixes)
        return self._submit({"type": "cover", "representatives": representatives, "suffixes": suffixes})

    def submit_conformance(self, hyp: dict) -> dict:
        # Canonicalize the submitted machine. No caller-supplied labels/ledger.
        m = Machine.parse(hyp, self.alphabet, self.bound)
        return self._submit({"type": "conformance", "hyp": table(m)})

    def reuse(self) -> dict:
        self._open()
        if self.replay_attempted:
            raise ValueError("replay already attempted")
        self.replay_attempted = True
        start = time.perf_counter_ns()
        try:
            with closing(self._connect()) as db, db:
                row = db.execute("SELECT binding, packet FROM skills WHERE task=? AND version=?",
                                 (self.task_id, self.version)).fetchone()
            if not row or row[0] != self.binding:
                return {"verified": False, "reason": "no_exact_contract"}
            if len(row[1].encode()) > MAX_FILE:
                raise ValueError("stored packet too large")
            packet = json.loads(row[1])
            if packet.get("schema") != SCHEMA or packet.get("binding") != self.binding:
                raise ValueError("stored packet contract mismatch")
            entries = packet["ledger"]
            if not isinstance(entries, list) or len(entries) > self._remaining()[0]:
                raise ValueError("stored evidence exceeds current replay limit")
            # Validate all shape and budget claims before consulting the oracle.
            checked = []
            seen = set()
            for raw, reply in entries:
                w = self._word(raw)
                if w in seen or type(reply) is not int or reply not in (0, 1):
                    raise ValueError("stored evidence failed replay validation")
                checked.append((w, reply))
                seen.add(w)
            if sum(len(w) for w, _ in checked) > self._remaining()[1]:
                raise ValueError("stored evidence exceeds current replay symbol limit")
            replay = self._session()
            for w, reply in checked:
                # Count each attempted private membership evaluation, even on
                # failure. A fresh ledger query has a separate charge.
                self.metrics["replay_queries"] += 1
                self.metrics["replay_symbols"] += len(w)
                if replay.query(w) != reply:
                    raise ValueError("stored evidence failed replay")
            result = replay.submit(packet["proof"])
            if (not result.verified or result.compiled is None or table(result.compiled) != packet["compiled"]
                    or not equivalent(result.compiled, self.teacher)):
                raise ValueError("stored proof failed independent replay")
            self.compiled = result.compiled
            self.state = "verified"
            self.outcome = {"verified": True, "proof_type": packet["proof"]["type"], "compiled": table(self.compiled),
                            "queries": len(self.ledger), "symbols": self.symbols, "reused": True}
            return dict(self.outcome)
        finally:
            self.metrics["replay_ns"] += time.perf_counter_ns() - start

    def execute(self, words: list) -> dict:
        if self.state in {"abstained", "fault"} or (self.compiled is None and self.partial is None):
            raise ValueError("no checked executable contract")
        start = time.perf_counter_ns()
        rows = []
        for w in self._words(words):
            if self.compiled is not None:
                value = self.compiled.reply(w)
            else:
                belief = {self.partial["start"]}
                for a in w:
                    belief = {j for i in belief for j in self.partial["successors"][i][a]}
                outputs = {self.partial["outputs"][i] for i in belief}
                value = next(iter(outputs)) if len(outputs) == 1 else None
            self.metrics["issued" if value is not None else "unresolved"] += 1
            rows.append({"word": list(w), "certified": value is not None, "output": value})
        self.metrics["execution_ns"] += time.perf_counter_ns() - start
        return {"rows": rows, "version": self.version, "scope": "exact task contract"}

    def abstain(self) -> dict:
        self._open()
        self.session.abstain()
        self.state = "abstained"
        self.outcome = {"verified": False, "reason": "abstained", "queries": len(self.ledger), "symbols": self.symbols}
        return dict(self.outcome)
