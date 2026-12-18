"""CIM-23: factorial persistent planner (P0/P1) and reusable CUDA stream (S0/S1) on CIM-22 arm B."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import fast_reference as fr
import inventory_dispatch as idisp
import native_transfer as nt
import persistent_planner as pp
import torch

MIB = 1 << 20
MODES = ("all", "loads")
POLICIES = ("lru", "zero_debt")
SEEDS = (20001, 20002)
ARMS = ("P0S0", "P1S0", "P0S1", "P1S1")
DIAGNOSTIC_CELLS = (
    ("single", 20001, 64),
    ("single", 20001, 256),
    ("mixed", 20001, 128),
    ("mixed", 20001, 256),
)
DIAGNOSTIC_REPEATS = 2

SEMANTIC_ROW_KEYS = ("regime", "seed", "budget_kib", "steps")
SEMANTIC_ARM_KEYS = (
    "demand_bytes",
    "reference_bytes",
    "readback_bytes",
    "decisions",
    "boundaries",
    "peak_weight",
    "demand_attempted",
    "demand_completed",
    "demand_submissions",
    "readback_attempted",
    "readback_completed",
    "readback_submissions",
    "copy_chunks",
    "allocation_count",
)


def arm_factors(arm):
    if arm not in ARMS:
        raise ValueError(f"unknown CIM-23 arm: {arm}")
    return arm[:2], arm[2:]


def project_semantic_rows(rows):
    return [
        {
            **{k: r[k] for k in SEMANTIC_ROW_KEYS},
            "arms": {a: {k: z[k] for k in SEMANTIC_ARM_KEYS} for a, z in r["arms"].items()},
        }
        for r in rows
    ]


def semantic_digest(rows):
    raw = project_semantic_rows(rows)
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def deterministic_digest(rows):
    raw = [
        {
            **{k: v for k, v in r.items() if k != "arms"},
            "arms": {a: {k: v for k, v in z.items() if not k.endswith("_ns")} for a, z in r["arms"].items()},
        }
        for r in rows
    ]
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Allowance:
    """Shared single-owner hard bound on submitted logical copy bytes."""

    limit: int
    submitted: int = 0

    def __post_init__(self):
        if type(self.limit) is not int or self.limit < 0 or self.submitted != 0:
            raise ValueError("invalid I/O allowance")

    def check(self, n):
        if type(n) is not int or n < 0 or self.submitted + n > self.limit:
            raise ValueError("copy allowance exceeded")

    def spend(self, n):
        self.check(n)
        self.submitted += n


@dataclass(frozen=True)
class Target:
    device: torch.device
    allocator_limit: int = 0

    @classmethod
    def cpu(cls):
        return cls(torch.device("cpu"))

    @classmethod
    def authorized_cuda(cls, device, allocator_mib):
        dev = torch.device(device)
        if dev.type != "cuda" or dev.index is None:
            raise ValueError("explicit cuda:index required")
        if not torch.cuda.is_available() or dev.index >= torch.cuda.device_count():
            raise RuntimeError("CUDA device unavailable")
        if type(allocator_mib) is not int or allocator_mib < 32:
            raise ValueError("explicit CUDA allocator cap >=32 MiB required")
        if torch.cuda.memory_reserved(dev) or torch.cuda.memory_allocated(dev):
            raise RuntimeError("use a fresh CUDA process")
        free, total = torch.cuda.mem_get_info(dev)
        limit = allocator_mib * MIB
        if limit > free or limit > total:
            raise ValueError("CUDA allocator cap exceeds available memory")
        torch.cuda.set_per_process_memory_fraction(limit / total, dev)
        return cls(dev, limit)

    def check_allocator(self):
        if self.device.type == "cuda" and torch.cuda.memory_reserved(self.device) > self.allocator_limit:
            raise RuntimeError("CUDA caching allocator reservation exceeds cap")


class CUDAStreamFactory:
    """Real CUDA stream and blocking-event factory for a pinned device."""

    def __init__(self, device):
        self.device = device

    def create_stream(self):
        return torch.cuda.Stream(device=self.device)

    def create_event(self):
        return torch.cuda.Event(enable_timing=False, blocking=True)

    def stream_context(self, stream):
        return torch.cuda.stream(stream)

    def record_and_wait(self, stream, event):
        event.record(stream)
        event.synchronize()

    def drain_and_verify(self, stream, event):
        event.record(stream)
        event.synchronize()
        return bool(stream.query() and event.query())


class FakeStream:
    """Instrumented fake stream for CPU-only ownership and handoff tests."""

    def __init__(self, stream_id):
        self.stream_id = stream_id
        self.pending_ops = 0
        self.drains = 0
        self.queries = 0


class FakeEvent:
    """Instrumented fake blocking event for CPU-only ownership and handoff tests."""

    def __init__(self, event_id):
        self.event_id = event_id
        self.records = 0
        self.waits = 0


class FakeStreamFactory:
    """Deterministic fake stream/event factory with optional lifecycle fault injection."""

    def __init__(self, fail_on=None):
        self.fail_on = fail_on  # None or (kind, count) where kind in create/wait/drain/query_incomplete
        self._stream_seq = 0
        self._event_seq = 0
        self._counts = Counter()

    def _maybe_fail(self, kind):
        self._counts[kind] += 1
        if self.fail_on is not None and self.fail_on == (kind, self._counts[kind]):
            raise OSError(f"injected fake stream failure: {kind}")

    def create_stream(self):
        self._maybe_fail("create")
        self._stream_seq += 1
        return FakeStream(self._stream_seq)

    def create_event(self):
        self._event_seq += 1
        return FakeEvent(self._event_seq)

    def stream_context(self, stream):
        return nullcontext(stream)

    def record_and_wait(self, stream, event):
        event.records += 1
        self._maybe_fail("wait")
        event.waits += 1
        stream.pending_ops = 0

    def drain_and_verify(self, stream, event):
        event.records += 1
        self._maybe_fail("drain")
        event.waits += 1
        stream.drains += 1
        stream.pending_ops = 0
        stream.queries += 1
        self._counts["query_incomplete"] += 1
        if self.fail_on is not None and self.fail_on == ("query_incomplete", self._counts["query_incomplete"]):
            return False
        return stream.pending_ops == 0


class StreamOwner:
    """Sequential single-owner stream lifecycle controller (S0 per-backend or S1 process-owned)."""

    def __init__(self, reusable, factory=None):
        self.reusable = bool(reusable)
        self.factory = factory
        self.poisoned = False
        self.active_holder = None
        self.outstanding_work = False
        self._stream = None
        self._event = None
        self.streams_created = 0
        self.events_created = 0
        self.stream_create_ns = 0
        self.acquires = 0
        self.releases = 0
        self.close_drains = 0
        self.close_drain_ns = 0

    def acquire(self, holder):
        if self.poisoned:
            raise RuntimeError("stream owner poisoned")
        if self.active_holder is not None:
            raise RuntimeError("concurrent stream ownership forbidden")
        if self.outstanding_work:
            self.poisoned = True
            raise RuntimeError("outstanding work before acquire")
        create_ns = 0
        if self.factory is not None and (not self.reusable or self._stream is None):
            t = perf_counter_ns()
            try:
                self._stream = self.factory.create_stream()
                self._event = self.factory.create_event()
            except BaseException:
                self.poisoned = True
                self._stream = None
                self._event = None
                raise
            create_ns = perf_counter_ns() - t
            self.streams_created += 1
            self.events_created += 1
            self.stream_create_ns += create_ns
        self.active_holder = holder
        self.acquires += 1
        return self._stream, self._event, create_ns

    def mark_submitted(self, holder):
        if self.poisoned or self.active_holder is not holder:
            self.poisoned = True
            raise RuntimeError("unowned stream submission")
        self.outstanding_work = True
        if isinstance(self._stream, FakeStream):
            self._stream.pending_ops += 1

    def wait_transfer(self, holder):
        if self.poisoned or self.active_holder is not holder:
            self.poisoned = True
            raise RuntimeError("unowned stream wait")
        if self.factory is not None:
            try:
                self.factory.record_and_wait(self._stream, self._event)
            except BaseException:
                self.poisoned = True
                raise
        self.outstanding_work = False

    def poison(self):
        self.poisoned = True
        self._stream = None
        self._event = None

    def release(self, holder, failed=False):
        if self.active_holder is not holder:
            self.poisoned = True
            raise RuntimeError("mismatched stream release")
        if failed or self.poisoned or self.outstanding_work:
            self.poisoned = True
            self.active_holder = None
            self._stream = None
            self._event = None
            return 0
        drain_ns = 0
        if self.factory is not None:
            t = perf_counter_ns()
            try:
                complete = self.factory.drain_and_verify(self._stream, self._event)
            except BaseException:
                self.poisoned = True
                self.active_holder = None
                self._stream = None
                self._event = None
                raise
            drain_ns = perf_counter_ns() - t
            self.close_drains += 1
            self.close_drain_ns += drain_ns
            if not complete:
                self.poisoned = True
                self.active_holder = None
                self._stream = None
                self._event = None
                raise RuntimeError("outstanding stream work at close")
            if not self.reusable:
                self._stream = None
                self._event = None
        self.active_holder = None
        self.releases += 1
        return drain_ns

    def snapshot(self):
        return {
            "reusable": self.reusable,
            "has_factory": self.factory is not None,
            "poisoned": self.poisoned,
            "outstanding_work": self.outstanding_work,
            "active_holder": self.active_holder is not None,
            "streams_created": self.streams_created,
            "events_created": self.events_created,
            "stream_create_ns": self.stream_create_ns,
            "acquires": self.acquires,
            "releases": self.releases,
            "close_drains": self.close_drains,
            "close_drain_ns": self.close_drain_ns,
        }


def make_stream_owner(target, stream_factor, fake_factory=None):
    reusable = stream_factor == "S1"
    factory = CUDAStreamFactory(target.device) if target.device.type == "cuda" else fake_factory
    return StreamOwner(reusable=reusable, factory=factory)


class CIM23Backend(nt.CPUBackend):
    """CIM-22 arm B transfer backend with explicit StreamOwner lifecycle enforcement."""

    def __init__(self, backing, sizes, cap, scratch, target, allowance, stream_owner, verify="all"):
        if verify not in MODES:
            raise ValueError("invalid verification mode")
        if type(cap) is not int or type(scratch) is not int or cap < 0 or scratch <= 0:
            raise ValueError("invalid payload envelope")
        if target.device.type not in ("cpu", "cuda"):
            raise ValueError("unsupported device")
        if target.device.type == "cuda" and not target.allocator_limit:
            raise ValueError("CUDA allocator authorization required")
        if target.allocator_limit and cap + scratch > target.allocator_limit:
            raise ValueError("payload exceeds allocator cap")
        super().__init__(backing, sizes, cap, scratch)
        self.target = target
        self.allowance = allowance
        self.stream_owner = stream_owner
        self.verify = verify
        self.max_cap, self.chunk = cap, scratch
        self.readback = 0
        self._closed = False
        self._is_cuda = target.device.type == "cuda"
        self._host = {}
        self._stream = None
        self._event = None
        self.stream_create_ns = 0
        self.close_drain_ns = 0
        self._acquired = False
        try:
            self._stream, self._event, self.stream_create_ns = self.stream_owner.acquire(self)
            self._acquired = True
            for k, value in self._backing.items():
                data = torch.frombuffer(bytearray(value), dtype=torch.uint8)
                self._host[k] = data.pin_memory() if self._is_cuda else data
            self._read = torch.empty(scratch, dtype=torch.uint8, device="cpu", pin_memory=self._is_cuda)
            self.scratch = self._allocate(scratch)
            self.stats.clear()  # Setup is outside replay timing; scratch allocation is fixed.
        except BaseException:
            self.poisoned = True
            self.close(failed=True)
            raise

    def close(self, failed=None):
        if self._closed:
            return
        is_failed = self.poisoned if failed is None else (bool(failed) or self.poisoned)
        # Drop all device/host payload and scratch references BEFORE stream drain/handoff.
        self._resident.clear()
        self._host.clear()
        self._backing.clear()
        self.scratch = None
        self._read = None
        self.used = 0
        self.poisoned = True
        self._closed = True
        self._stream = None
        self._event = None
        if self._acquired:
            self._acquired = False
            self.close_drain_ns = self.stream_owner.release(self, failed=is_failed)

    def _stream_ctx(self):
        if self.stream_owner.factory is not None and self._stream is not None:
            return self.stream_owner.factory.stream_context(self._stream)
        return nullcontext()

    def _check_allocator(self):
        self.stats["allocator_check_calls"] += 1
        self.target.check_allocator()

    def _allocate(self, n):
        t = perf_counter_ns()
        with self._stream_ctx():
            result = torch.empty(n, dtype=torch.uint8, device=self.target.device)
        self.stats["allocate_ns"] += perf_counter_ns() - t
        self.stats["allocation_count"] += 1
        self._check_allocator()
        return result

    def _copy_fenced(self, source, dest, direction, fault):
        n = source.numel()
        if dest.numel() != n:
            raise RuntimeError("copy shape mismatch")
        if source.dtype != torch.uint8 or dest.dtype != torch.uint8:
            raise RuntimeError("uint8 tensor required")
        if not (source.is_contiguous() and dest.is_contiguous()):
            raise RuntimeError("contiguous tensor required")
        next_sub = self.stats[direction + "_submissions"] + 1
        if fault is not None and fault == ("before_" + direction, next_sub):
            raise OSError(f"injected failure before {direction} submission")
        self.allowance.spend(n)
        self.stats[direction + "_attempted"] += n
        self.stats[direction + "_submissions"] += 1
        self.stream_owner.mark_submitted(self)
        t = perf_counter_ns()
        with self._stream_ctx():
            dest.copy_(source, non_blocking=self._is_cuda)
        self.stats[direction + "_copy_ns"] += perf_counter_ns() - t
        t = perf_counter_ns()
        if fault is not None and fault == (direction, next_sub):
            raise OSError("injected uncertain completion")
        self.stream_owner.wait_transfer(self)
        dt_wait = perf_counter_ns() - t
        self.stats[direction + "_fence_ns"] += dt_wait
        self.stats["wait_ns"] += dt_wait
        self.stats["physical_waits"] += 1
        self.stats[direction + "_completed"] += n
        self.stats[direction + "_fences"] += 1
        if direction == "demand":
            self.transferred += n
            self.stats["copy_chunks"] += 1
        else:
            self.readback += n

    def _verify_chunk(self, value, source, fault):
        view = self._read[: source.numel()]
        self._copy_fenced(value, view, "readback", fault)
        t = perf_counter_ns()
        equal = torch.equal(view, source)
        self.stats["verify_ns"] += perf_counter_ns() - t
        if not equal:
            raise RuntimeError("payload mismatch")

    def _demand(self, key, value, bypass, hit, fault):
        data = self._host[key]
        for start in range(0, data.numel(), self.chunk):
            source = data[start : start + self.chunk]
            dest = value[: source.numel()] if bypass else value[start : start + source.numel()]
            if not hit:
                self._copy_fenced(source, dest, "demand", fault)
            if not hit or self.verify == "all":
                self._verify_chunk(dest, source, fault)

    def execute(self, plan, fault=None):
        t = perf_counter_ns()
        if self._closed:
            raise RuntimeError("backend closed")
        if self.stream_owner.poisoned:
            raise RuntimeError("stream owner poisoned")
        if type(plan.cap) is not int or not 0 <= plan.cap <= self.max_cap:
            raise ValueError("capacity exceeds admitted envelope")
        self.preflight(plan)
        read = sum(self.sizes[k] for k in plan.requests) if self.verify == "all" else plan.cost
        self.allowance.check(plan.cost + read)
        self.stats["preflight_ns"] += perf_counter_ns() - t
        before, before_read = self.transferred, self.readback
        has_load = any(kind == "load" for kind, _ in plan.ops)
        pre_alloc = torch.cuda.memory_allocated(self.target.device) if (self._is_cuda and not has_load) else None
        t_exec = perf_counter_ns()
        try:
            for kind, k in plan.ops:
                if kind == "drop":
                    self.used -= self.sizes[k]
                    del self._resident[k]
                elif kind == "order":
                    self._resident = {j: self._resident[j] for j in k}
                elif kind == "cap":
                    self.cap = k
                elif kind == "hit":
                    self._demand(k, self._resident[k], False, True, fault)
                    self._resident[k] = self._resident.pop(k)
                elif kind == "load":
                    n = self.sizes[k]
                    if self.used + n > self.cap:
                        raise RuntimeError("resident allocation cap")
                    value = self._allocate(n)
                    self.peak = max(self.peak, self.used + n)
                    self._demand(k, value, False, False, fault)
                    self._resident[k] = value
                    self.used += n
                    del value
                elif kind == "bypass":
                    self._demand(k, self.scratch, True, False, fault)
                if self.used > self.cap:
                    raise RuntimeError("capacity violation")
            if (
                self.order != plan.end
                or self.transferred - before != plan.cost
                or self.readback - before_read != read
            ):
                raise RuntimeError("execution receipt mismatch")
            # Arm B: check allocator at successful plan boundary (and on every _allocate).
            self._check_allocator()
            if pre_alloc is not None and torch.cuda.memory_allocated(self.target.device) > pre_alloc:
                self.stats["hidden_allocation_events"] += 1
                raise RuntimeError("hidden CUDA allocation detected on load-free boundary")
        except BaseException:
            self.poisoned = True
            self.stream_owner.poison()
            raise
        finally:
            self.stats["execute_ns"] += perf_counter_ns() - t_exec
        self.generation += 1


class CIM23Session:
    """Single-owner replay session integrating P0/P1 planner stack on CIM-22 arm B."""

    def __init__(
        self,
        backing,
        sizes,
        budget,
        scratch,
        policy,
        target,
        allowance,
        stream_owner,
        verify="all",
        planner_factor="P1",
        library=None,
        legal=None,
        max_kv=None,
    ):
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        if planner_factor not in ("P0", "P1"):
            raise ValueError("unknown planner factor")
        self.policy = policy
        self.planner_factor = planner_factor
        self.sizes = dict(sizes)
        self.budget = budget
        self.scratch = scratch
        self.envelope = None
        self.direct = False
        self.planner = None
        self.registered = {}
        self.timers = Counter()
        self.decisions = Counter()
        self.boundaries = []
        self.history = []
        self.reference = 0
        self.failed = False
        self.closed = False

        t_setup = perf_counter_ns()
        t_pinit = perf_counter_ns()
        if planner_factor == "P1":
            self.shadow = fr.RunningLRU(self.sizes)
            if policy == "zero_debt":
                if legal is None or max_kv is None:
                    raise ValueError("P1 zero_debt requires static declaration (legal, max_kv)")
                self.envelope = idisp.Envelope(self.sizes, legal, budget, scratch, max_kv)
                self.direct = self.envelope.certified
                if not self.direct:
                    if library is None:
                        raise ValueError("P1 non-certified zero_debt requires compiled native library")
                    self.planner = pp.PersistentPlanner(library, self.sizes)
        else:
            self.shadow = fr.SlowLRU(self.sizes)
        self.planner_init_ns = perf_counter_ns() - t_pinit
        try:
            self.backend = CIM23Backend(
                backing, self.sizes, budget - scratch, scratch, target, allowance, stream_owner, verify=verify
            )
        except BaseException:
            if self.planner is not None:
                self.planner.close()
                self.planner = None
            self.failed = True
            self.closed = True
            raise
        self.setup_ns = perf_counter_ns() - t_setup

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(failed=exc_type is not None)

    def close(self, failed=None):
        if self.closed:
            return
        is_failed = self.failed if failed is None else (bool(failed) or self.failed)
        if self.planner is not None:
            if self.planner.pending is not None:
                self.planner.finish(self.planner.pending, False)
            self.planner.close()
            self.planner = None
        self.backend.close(failed=is_failed)
        self.closed = True

    def step(self, requests, kv, audit=False, oracle=None, fault=None):
        if self.closed or self.failed or self.backend.poisoned or self.backend.stream_owner.poisoned:
            raise RuntimeError("session unavailable")
        t_gate = perf_counter_ns()
        if self.envelope is not None:
            self.envelope.check(requests, kv)
        if type(kv) is not int or not 0 <= kv <= self.budget - self.scratch:
            raise ValueError("invalid live KV")
        cap = self.budget - self.scratch - kv
        gate_ns = perf_counter_ns() - t_gate
        ticket = None
        b = self.backend
        try:
            t_ref = perf_counter_ns()
            old = self.shadow.order
            end, increment = self.shadow.step(requests, cap)
            self.reference += increment
            ref_ns = perf_counter_ns() - t_ref

            t_choose = perf_counter_ns()
            args = (
                b.order,
                b.cap,
                cap,
                requests,
                self.sizes,
                b.generation,
                old,
                end,
                self.reference - b.transferred,
                self.history,
            )
            if self.policy == "lru":
                plan = nt.make_plan(*args[:6], "lru")
            elif self.planner_factor == "P0":
                plan = nt.choose_plan(*args)
            elif self.direct:
                plan = nt.make_plan(*args[:6], "actual_lru")
            else:
                key = id(requests)
                if key not in self.registered:
                    if len(self.registered) >= 64:
                        self.registered.clear()
                    self.registered[key] = (requests, self.planner.register(requests))
                ticket, plan = self.planner.prepare(
                    self.registered[key][1],
                    args[0],
                    args[1],
                    cap,
                    b.generation,
                    old,
                    end,
                    args[8],
                )
            choose_ns = perf_counter_ns() - t_choose + gate_ns

            if audit:
                if (end, increment) != nt.lru_reference(old, requests, self.sizes, cap):
                    raise RuntimeError("slow LRU reference mismatch")
                if isinstance(self.shadow, fr.RunningLRU) and self.shadow.used != sum(self.sizes[k] for k in end):
                    raise RuntimeError("running LRU occupancy mismatch")
                if self.policy == "zero_debt":
                    expected_plan = nt.choose_plan(*args)
                    if plan != expected_plan:
                        raise RuntimeError("full original Plan parity mismatch")
                if self.direct and not all(op in ("cap", "hit", "load") for op, _ in plan.ops):
                    raise RuntimeError("certified direct path emitted unexpected op")

            b.execute(plan, fault=fault)

            if (
                not set(end) <= set(b.order)
                or b.transferred > self.reference
                or b.used + self.scratch + kv > self.budget
            ):
                raise RuntimeError("zero-debt or capacity boundary")
            if (self.policy == "lru" or self.direct) and (b.order != end or b.transferred != self.reference):
                raise RuntimeError("independent LRU parity mismatch")
            if oracle is not None:
                oracle.execute(plan)
                if (oracle.order, oracle.transferred, oracle.used) != (b.order, b.transferred, b.used):
                    raise RuntimeError("bytearray oracle parity failure")

            commit_ns = 0
            if self.planner is not None:
                t_commit = perf_counter_ns()
                self.planner.finish(ticket, True)
                commit_ns = perf_counter_ns() - t_commit
                choose_ns += commit_ns
                self.timers["commit_ns"] += commit_ns

            self.history.append(requests)
            if audit and self.planner is not None:
                state, counts = self.planner.snapshot()
                want = Counter(k for req in self.history[-8:] for k in req)
                if counts != tuple(want.get(k, 0) for k in range(len(self.sizes))):
                    raise RuntimeError("native history snapshot counts mismatch")
                if state[0] != len(self.history) or state[2] != 0 or state[3] != min(8, len(self.history)):
                    raise RuntimeError("native history snapshot state mismatch")

            self.timers["gate_ns"] += gate_ns
            self.timers["ref_ns"] += ref_ns
            self.timers["choose_ns"] += choose_ns
            self.timers["plan_ns"] += ref_ns + choose_ns
            self.decisions[plan.name] += 1
            self.boundaries.append([b.transferred, self.reference, b.used, cap, plan.name, list(b.order)])
            return plan
        except BaseException:
            self.failed = True
            b.poisoned = True
            b.stream_owner.poison()
            if self.planner is not None and self.planner.pending is not None:
                self.planner.finish(ticket, False)
            raise


def replay(
    events,
    backing,
    sizes,
    budget,
    scratch,
    policy,
    target,
    allowance,
    stream_owner,
    verify="all",
    planner_factor="P1",
    library=None,
    legal=None,
    max_kv=None,
    audit=False,
):
    if any(type(kv) is not int or not 0 <= kv <= budget - scratch for _, kv in events):
        raise ValueError("invalid replay envelope")
    oracle = nt.CPUBackend(backing, sizes, budget - scratch, scratch) if audit else None
    with CIM23Session(
        backing,
        sizes,
        budget,
        scratch,
        policy,
        target,
        allowance,
        stream_owner,
        verify=verify,
        planner_factor=planner_factor,
        library=library,
        legal=legal,
        max_kv=max_kv,
    ) as session:
        start = perf_counter_ns()
        for req, kv in events:
            session.step(req, kv, audit=audit, oracle=oracle)
        wall = perf_counter_ns() - start
        b = session.backend
        stats = b.stats
        planner_extra = {
            "direct": session.direct,
            "shortcut": session.planner.shortcut if session.planner is not None else 0,
            "fallback": session.planner.fallback if session.planner is not None else 0,
            "descriptors": len(session.planner._descriptors) if session.planner is not None else 0,
        }
        record = {
            "demand_bytes": b.transferred,
            "readback_bytes": b.readback,
            "reference_bytes": session.reference,
            "decisions": dict(session.decisions),
            "boundaries": session.boundaries,
            "peak_weight": b.peak,
            "demand_attempted": stats["demand_attempted"],
            "demand_completed": stats["demand_completed"],
            "demand_submissions": stats["demand_submissions"],
            "demand_fences": stats["demand_fences"],
            "readback_attempted": stats["readback_attempted"],
            "readback_completed": stats["readback_completed"],
            "readback_submissions": stats["readback_submissions"],
            "readback_fences": stats["readback_fences"],
            "copy_chunks": stats["copy_chunks"],
            "allocation_count": stats["allocation_count"],
            "setup_ns": session.setup_ns,
            "plan_ns": session.timers["plan_ns"],
            "preflight_ns": stats["preflight_ns"],
            "allocate_ns": stats["allocate_ns"],
            "demand_copy_ns": stats["demand_copy_ns"],
            "demand_fence_ns": stats["demand_fence_ns"],
            "readback_copy_ns": stats["readback_copy_ns"],
            "readback_fence_ns": stats["readback_fence_ns"],
            "verify_ns": stats["verify_ns"],
            "execute_ns": stats["execute_ns"],
            "wall_ns": wall,
        }
        telemetry = {
            "gate_ns": session.timers["gate_ns"],
            "ref_ns": session.timers["ref_ns"],
            "choose_ns": session.timers["choose_ns"],
            "commit_ns": session.timers["commit_ns"],
            "planner_init_ns": session.planner_init_ns,
            "stream_create_ns": b.stream_create_ns,
            "wait_ns": stats["wait_ns"],
            "physical_waits": stats["physical_waits"],
            "allocator_check_calls": stats["allocator_check_calls"],
            "hidden_allocation_events": stats["hidden_allocation_events"],
            **planner_extra,
        }
    telemetry["close_drain_ns"] = session.backend.close_drain_ns
    return record, telemetry


def ledger(row):
    return {k: row[k] for k in ("demand_bytes", "reference_bytes", "decisions", "boundaries", "peak_weight")}


def _merge_repeats(records):
    first_det = {k: v for k, v in records[0].items() if not k.endswith("_ns")}
    if any({k: v for k, v in r.items() if not k.endswith("_ns")} != first_det for r in records[1:]):
        raise RuntimeError("repeat receipt mismatch")
    return {
        k: statistics.median(r[k] for r in records) if k.endswith("_ns") else records[0][k]
        for k in records[0]
    }


def preflight_cell_submitted_bytes(wl_regime, seed, budget_kib, repeats):
    """Compute exact submitted logical bytes (audit + repeats) before GPU execution."""
    sizes, seq = nt.geometry()
    events = nt.workload(wl_regime, seed, seq)
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    scratch = 4096
    budget = budget_kib * 1024
    demand = {}
    full_read = sum(sizes[k] for req, _ in events for k in req)
    for policy in POLICIES:
        b = nt.CPUBackend(backing, sizes, budget - scratch, scratch)
        ref, ref_cost, history = (), 0, []
        for req, kv in events:
            cap = budget - scratch - kv
            end, inc = nt.lru_reference(ref, req, sizes, cap)
            ref_cost += inc
            args = (b.order, b.cap, cap, req, sizes, b.generation)
            p = nt.make_plan(*args, "lru") if policy == "lru" else nt.choose_plan(
                *args, ref, end, ref_cost - b.transferred, history
            )
            b.execute(p)
            ref = end
            history.append(req)
        demand[policy] = b.transferred
    audit_bytes = (demand["lru"] + full_read) + (demand["zero_debt"] + full_read)
    one_repeat = (
        (demand["lru"] + full_read)
        + (demand["zero_debt"] + full_read)
        + (2 * demand["lru"])
        + (2 * demand["zero_debt"])
    )
    return audit_bytes + repeats * one_repeat


def benchmark(
    target,
    allowance,
    regime,
    arm,
    library=None,
    repeats=3,
    diag_regime=None,
    diag_seed=None,
    diag_budget_kib=None,
    fake_factory=None,
):
    planner_factor, stream_factor = arm_factors(arm)
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    if regime == "diag_cell":
        if (diag_regime, diag_seed, diag_budget_kib) not in DIAGNOSTIC_CELLS:
            raise ValueError("diagnostic cell not in predeclared roster")
        wl_regime = diag_regime
        cells = [(diag_seed, diag_budget_kib)]
        repeats = DIAGNOSTIC_REPEATS
        expected_submitted = preflight_cell_submitted_bytes(wl_regime, diag_seed, diag_budget_kib, repeats)
        allowance.check(expected_submitted)
    else:
        wl_regime = regime
        cells = [(seed, kib) for seed in SEEDS for kib in (64, 128, 256)]
        expected_submitted = None

    legal, max_kv = idisp.declaration(wl_regime, seq)
    stream_owner = make_stream_owner(target, stream_factor, fake_factory=fake_factory)
    rows = []
    telemetry_rows = []
    hidden_detected = False
    events_cache = {}

    for seed, kib in cells:
        if seed not in events_cache:
            events_cache[seed] = nt.workload(wl_regime, seed, seq)
        events = events_cache[seed]
        args = (events, backing, sizes, kib * 1024, 4096)
        audit = {}
        for p in POLICIES:
            rec, tel = replay(
                *args,
                p,
                target,
                allowance,
                stream_owner,
                verify="all",
                planner_factor=planner_factor,
                library=library,
                legal=legal,
                max_kv=max_kv,
                audit=True,
            )
            if tel["hidden_allocation_events"] > 0:
                hidden_detected = True
            audit[p] = rec
        measures = {(p, v): [] for p in POLICIES for v in MODES}
        tel_measures = {(p, v): [] for p in POLICIES for v in MODES}
        for repeat in range(repeats):
            order = tuple(measures)
            offset = (seed + repeat) % len(order)
            order = (*order[offset:], *order[:offset])
            if repeat % 2:
                order = tuple(reversed(order))
            for p, v in order:
                rec, tel = replay(
                    *args,
                    p,
                    target,
                    allowance,
                    stream_owner,
                    verify=v,
                    planner_factor=planner_factor,
                    library=library,
                    legal=legal,
                    max_kv=max_kv,
                    audit=False,
                )
                if ledger(rec) != ledger(audit[p]):
                    raise RuntimeError("timed ledger mismatch")
                if tel["hidden_allocation_events"] > 0:
                    hidden_detected = True
                measures[p, v].append(rec)
                tel_measures[p, v].append(tel)
        arms = {p + "_" + v: _merge_repeats(rs) for (p, v), rs in measures.items()}
        tel_arms = {p + "_" + v: _merge_repeats(ts) for (p, v), ts in tel_measures.items()}
        rows.append({"seed": seed, "regime": wl_regime, "budget_kib": kib, "steps": len(events), "arms": arms})
        telemetry_rows.append({"seed": seed, "regime": wl_regime, "budget_kib": kib, "arms": tel_arms})

    schema = "CIM23-diag-v1" if regime == "diag_cell" else "CIM20-v1"
    result = {
        "schema": schema,
        "cim23_arm": arm,
        "planner_factor": planner_factor,
        "stream_factor": stream_factor,
        "regime": regime,
        "device": str(target.device),
        "rows": rows,
        "deterministic_sha256": deterministic_digest(rows),
        "semantic_sha256": semantic_digest(rows),
        "submitted_total": allowance.submitted,
        "repeats": repeats,
        "hidden_allocation_detected": hidden_detected,
        "stream_lifecycle": stream_owner.snapshot(),
        "cim23_telemetry": telemetry_rows,
    }
    if expected_submitted is not None:
        result["preflight_expected_submitted"] = expected_submitted
    return result


def microbenchmark(target, allowance, arm, fake_factory=None):
    planner_factor, stream_factor = arm_factors(arm)
    stream_owner = make_stream_owner(target, stream_factor, fake_factory=fake_factory)
    rows = []
    telemetry_rows = []
    hidden_detected = False
    for n in (4096, 65536, MIB, 8 * MIB):
        records = []
        close_drains_ns = []
        for i in range(6):
            b = CIM23Backend({0: bytes([91]) * n}, {0: n}, n, n, target, allowance, stream_owner, verify="loads")
            try:
                p = nt.make_plan((), n, n, (0,), {0: n}, 0, "lru")
                b.execute(p)
                if b.transferred != n or b.readback != n:
                    raise RuntimeError("microbenchmark parity")
                if b.stats["hidden_allocation_events"] > 0:
                    hidden_detected = True
                if i:
                    records.append(Counter(b.stats))
            finally:
                b.close()
                if i:
                    close_drains_ns.append(b.close_drain_ns)
        rows.append(
            {
                "bytes": n,
                "repeats": 5,
                **{
                    k: statistics.median(r[k] for r in records)
                    for k in (
                        "allocate_ns",
                        "demand_copy_ns",
                        "demand_fence_ns",
                        "readback_copy_ns",
                        "readback_fence_ns",
                        "verify_ns",
                        "execute_ns",
                    )
                },
            }
        )
        telemetry_rows.append(
            {
                "bytes": n,
                "physical_waits": records[0]["physical_waits"],
                "allocator_check_calls": records[0]["allocator_check_calls"],
                "hidden_allocation_events": records[0]["hidden_allocation_events"],
                "wait_ns": statistics.median(r["wait_ns"] for r in records),
                "close_drain_ns": statistics.median(close_drains_ns),
            }
        )
    return {
        "schema": "CIM20-micro-v1",
        "cim23_arm": arm,
        "planner_factor": planner_factor,
        "stream_factor": stream_factor,
        "device": str(target.device),
        "rows": rows,
        "submitted_total": allowance.submitted,
        "hidden_allocation_detected": hidden_detected,
        "stream_lifecycle": stream_owner.snapshot(),
        "cim23_telemetry": telemetry_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-cuda", action="store_true")
    parser.add_argument("--cuda-allocator-mib", type=int)
    parser.add_argument("--max-io-mib", type=int, required=True)
    parser.add_argument("--cpu-seconds", type=int)
    parser.add_argument("--wall-seconds", type=int)
    parser.add_argument("--regime", choices=("micro", "diag_cell", "single", "mixed"), required=True)
    parser.add_argument("--diag-regime", choices=("single", "mixed"))
    parser.add_argument("--diag-seed", type=int)
    parser.add_argument("--diag-budget-kib", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_io_mib <= 0:
        parser.error("positive copy allowance required")
    planner_factor, _ = arm_factors(args.arm)
    if planner_factor == "P1" and args.regime != "micro" and args.library is None:
        parser.error("P1 workload execution requires --library path to compiled persistent_placement.c")
    rusage_mod = None
    if args.device != "cpu":
        if not (
            args.allow_cuda
            and args.cuda_allocator_mib
            and args.cpu_seconds
            and args.wall_seconds
            and args.cpu_seconds > 0
            and args.wall_seconds > 0
        ):
            parser.error("CUDA requires explicit authorization, allocator, CPU and wall limits")
        import resource
        import signal

        rusage_mod = resource
        resource.setrlimit(resource.RLIMIT_CPU, (args.cpu_seconds, args.cpu_seconds + 1))
        signal.alarm(args.wall_seconds)
        target = Target.authorized_cuda(args.device, args.cuda_allocator_mib)
    else:
        target = Target.cpu()
        try:
            import resource

            rusage_mod = resource
        except ImportError:
            rusage_mod = None
    torch.set_num_threads(1)
    allowance = Allowance(args.max_io_mib * MIB)
    with args.out.open("x", encoding="utf-8") as f:
        if args.regime == "micro":
            result = microbenchmark(target, allowance, arm=args.arm)
        else:
            result = benchmark(
                target,
                allowance,
                args.regime,
                arm=args.arm,
                library=args.library,
                diag_regime=args.diag_regime,
                diag_seed=args.diag_seed,
                diag_budget_kib=args.diag_budget_kib,
            )
        if target.device.type == "cuda":
            result["allocator_reserved_peak"] = torch.cuda.max_memory_reserved(target.device)
            result["allocator_allocated_peak"] = torch.cuda.max_memory_allocated(target.device)
            result["device_name"] = torch.cuda.get_device_name(target.device)
        if rusage_mod is not None:
            ru = rusage_mod.getrusage(rusage_mod.RUSAGE_SELF)
            result["process_cpu_user_s"] = round(ru.ru_utime, 6)
            result["process_cpu_sys_s"] = round(ru.ru_stime, 6)
            result["process_cpu_total_s"] = round(ru.ru_utime + ru.ru_stime, 6)
        result["torch_version"] = str(torch.__version__)
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
