"""CPU-capped worker with atomic complete-certificate checkpoints."""
import argparse
import heapq
import json
import os
import resource
import signal
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from research.spectral_algebra_03.gauge import REPS
from research.spectral_algebra_03.learn import table
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_05.structural import conditioned, incumbent, problem, score
from research.spectral_algebra_06.acquire import audit
from research.spectral_algebra_07.compiled import StructuralCache

POLICIES = ('direct', 'threshold', 'portfolio', 'direct_uncached')
CASES = (('grid', 6), ('grid', 8), ('grid', 9), ('grid', 10), ('dense', 10), ('dense', 14), ('sparse', 16))


def atomic_write(path, obj):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, separators=(',', ':'))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def solve(p, policy, max_nodes=32, publish=None):
    if policy not in POLICIES or max_nodes < 0:
        raise ValueError('invalid policy or branch cap')
    start = time.process_time()
    factors = Relaxation(p).factors
    upper, path = incumbent(factors, p.n)
    cache = StructuralCache(0 if policy == 'direct_uncached' else 128)
    proof, heap = {}, []
    expanded = calls = entries = strong = 0

    def acquire(fixed, inherited):
        nonlocal upper, path, calls, entries, strong
        residual = conditioned(factors, dict(fixed))
        remaining = tuple(v for v in range(p.n) if v not in dict(fixed))
        _, _, order = cache.order(residual, remaining)
        evidence = []
        best = None

        def run(cap, selected):
            nonlocal calls, entries, strong, best
            row = cache.get(residual, selected, cap)
            calls += 1
            entries += row[3]
            strong += int(cap == 7)
            evidence.append((cap, selected, row[0]))
            if best is None or row[0] > best[0] or row[1] is not None:
                best = row

        run(5 if policy == 'threshold' else 7, order)
        if policy == 'threshold' and best[2] and 0 < upper - best[0] <= 8:
            run(7, order)
        if policy == 'portfolio' and best[2] and 0 < upper - best[0] <= 8:
            run(7, order[::-1])
        lb, exact, splits, _ = best
        lb = max(lb, inherited, *(e[2] for e in evidence))
        proof[fixed] = dict(fixed=fixed, evidence=evidence, lower=lb, branch=None)
        if exact is not None:
            full = {**dict(fixed), **exact}
            candidate = tuple(full[v] for v in range(p.n))
            value = score(factors, candidate)
            if value != lb:
                raise AssertionError('exact reconstruction mismatch')
            upper, path = min((upper, path), (value, candidate))
        elif lb < upper:
            heapq.heappush(heap, (lb, fixed, splits[0]))

    def checkpoint():
        lower = min(upper, heap[0][0]) if heap else upper
        result = dict(lower=lower, upper=upper, gap=upper-lower, path=tuple(REPS[x] for x in path),
                      proof=list(proof.values()), expanded=expanded, calls=calls, entries=entries,
                      strong_calls=strong, order_hits=cache.order_hits, program_hits=cache.program_hits,
                      cpu=time.process_time()-start)
        # Charge complete certificate replay using the original uncompiled mini-bucket implementation.
        if not audit(p, result):
            raise AssertionError('certificate replay failed')
        result['cpu'] = time.process_time()-start
        if publish is not None:
            publish(result)
        return result

    acquire((), 0)
    result = checkpoint()
    while heap and heap[0][0] < upper and expanded < max_nodes:
        lb, fixed, v = heapq.heappop(heap)
        proof[fixed]['branch'] = v
        for x in range(3):
            acquire(tuple(sorted((*fixed, (v, x)))), lb)
        expanded += 1
        result = checkpoint()
    return result


def worker(args):
    # ITIMER_PROF counts process CPU (including system time); the kernel CPU cap
    # is a coarse integer-second backstop. SIGPROF terminates mid-transaction.
    resource.setrlimit(resource.RLIMIT_AS, (args.memory_mib * 2**20,) * 2)
    hard = max(1, int(args.budget) + 1)
    resource.setrlimit(resource.RLIMIT_CPU, (hard, hard))
    signal.signal(signal.SIGPROF, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_PROF, args.budget)
    start = time.process_time()
    p = problem(args.family, args.size, args.root)

    def publish(row):
        row['worker_cpu'] = time.process_time()-start
        row['rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        atomic_write(args.out, row)

    solve(p, args.policy, args.max_nodes, publish)
    signal.setitimer(signal.ITIMER_PROF, 0)


def isolated(family, size, root, policy, budget, max_nodes=32):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'result.json'
        args = SimpleNamespace(family=family, size=size, root=root, policy=policy, budget=budget,
                               max_nodes=max_nodes, memory_mib=1024, out=str(path))
        start = time.monotonic()
        pid = os.fork()
        if pid == 0:
            try:
                worker(args)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        while True:
            done, status, usage = os.wait4(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic()-start > max(5, budget*10):
                os.kill(pid, signal.SIGKILL)
                _, status, usage = os.wait4(pid, 0)
                break
            time.sleep(0.002)
        meta = dict(family=family, size=size, root=root, policy=policy, budget=budget,
                    exit_code=os.waitstatus_to_exitcode(status), child_cpu=usage.ru_utime+usage.ru_stime,
                    peak_rss_kib=usage.ru_maxrss, wall=time.monotonic()-start)
        if not path.exists():
            return dict(**meta, status='unresolved')
        row = json.loads(path.read_text(encoding='utf-8'))
        p = problem(family, size, root)
        start = time.process_time()
        if not audit(p, row):
            raise AssertionError('published checkpoint failed parent replay')
        return dict(**meta, status='verified', parent_audit_cpu=time.process_time()-start, **row)


def run(budget):
    # Identical immutable arithmetic index inherited by every worker; exclude warmup from per-root budgets.
    for weight in (1, 4, 16):
        table(weight)
    rows = []
    for i, (family, size) in enumerate(CASES):
        for j in range(2):
            root = 98000 + 2*i + j
            for policy in (POLICIES if j == 0 else POLICIES[::-1]):
                rows.append(isolated(family, size, root, policy, budget))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--family', default='grid')
    parser.add_argument('--size', type=int, default=8)
    parser.add_argument('--root', type=int, default=98000)
    parser.add_argument('--policy', choices=POLICIES, default='direct')
    parser.add_argument('--budget', type=float, default=0.35)
    parser.add_argument('--max-nodes', type=int, default=32)
    parser.add_argument('--memory-mib', type=int, default=1024)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.budget <= 0 or args.memory_mib <= 0:
        parser.error('positive budget and memory required')
    if args.worker:
        worker(args)
    else:
        atomic_write(args.out, run(args.budget))
