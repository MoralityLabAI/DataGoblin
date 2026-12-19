"""Output-only semantic contract gym. Environment-owned teacher and query log.
Run the CLI in a separate trusted worker; never expose teacher files to agents.
"""
import argparse
import json
import sys
from collections import deque
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path


@dataclass(frozen=True)
class Machine:
    transitions: tuple
    outputs: tuple
    start: int

    @classmethod
    def parse(cls, data, alphabet, bound):
        t, y, s = data['T'], data['Y'], data['start']
        n = len(y)
        if not (0 < n <= bound and len(t) == n and type(s) is int and 0 <= s < n):
            raise ValueError('state shape')
        if any(type(v) is not int or v not in (0, 1) for v in y):
            raise ValueError('output shape')
        if any(len(row) != alphabet or any(type(v) is not int or not 0 <= v < n for v in row) for row in t):
            raise ValueError('transition shape')
        return cls(tuple(tuple(row) for row in t), tuple(y), s)

    def reply(self, word):
        state = self.start
        for symbol in word:
            state = self.transitions[state][symbol]
        return self.outputs[state]


def word(value, alphabet, max_length):
    if not isinstance(value, (list, tuple)) or len(value) > max_length:
        raise ValueError('word length')
    if any(type(a) is not int or not 0 <= a < alphabet for a in value):
        raise ValueError('word symbols')
    return tuple(value)


def distinct_suffix(machine, i, j):
    queue = deque([(i, j, ())])
    seen = set()
    while queue:
        a, b, w = queue.popleft()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        if machine.outputs[a] != machine.outputs[b]:
            return w
        for k, (x, y) in enumerate(zip(machine.transitions[a], machine.transitions[b], strict=True)):
            queue.append((x, y, (*w, k)))
    return None


def suite(machine, bound, alphabet):
    """Check reachable minimal hypotheses; use constant-output shortcut."""
    p = {machine.start: ()}
    queue = deque([machine.start])
    while queue:
        s = queue.popleft()
        for a, t in enumerate(machine.transitions[s]):
            if t not in p:
                p[t] = p[s] + (a,)
                queue.append(t)
    if len(p) != len(machine.outputs):
        raise ValueError('submit reachable machine')
    if len(p) == 1:
        for d in range(bound):
            yield from product(range(alphabet), repeat=d)
        return
    suffixes = {()}
    for i, j in combinations(p, 2):
        w = distinct_suffix(machine, i, j)
        if w is None:
            raise ValueError('submit minimal machine')
        suffixes.add(w)
    seen = set()
    for d in range(bound - len(p) + 2):
        for mid in product(range(alphabet), repeat=d):
            for prefix in p.values():
                for suffix in sorted(suffixes, key=lambda x: (len(x), x)):
                    w = prefix + mid + suffix
                    if w not in seen:
                        seen.add(w)
                        yield w


@dataclass(frozen=True)
class Outcome:
    verified: bool
    reason: str
    queries: int
    symbols: int
    compiled: Machine | None = None


class Session:
    """All membership evidence is from the trusted worker's own ledger."""

    def __init__(self, teacher, state_bound, alphabet=8, budget=1024, max_length=128):
        if not (1 <= state_bound <= 8 and 1 <= alphabet <= 8 and 1 <= budget <= 20000 and 1 <= max_length <= 1024):
            raise ValueError('limits')
        self._teacher = Machine.parse(teacher, alphabet, state_bound)
        self.bound = state_bound
        self.alphabet = alphabet
        self.budget = budget
        self.max_length = max_length
        self._ledger = {}
        self._terminal = None

    def public(self):
        return {
            'state_bound': self.bound, 'alphabet': list(range(self.alphabet)),
            'query_budget': self.budget, 'max_word_length': self.max_length,
        }

    def query(self, value):
        if self._terminal is not None:
            raise ValueError('closed')
        w = word(value, self.alphabet, self.max_length)
        if w not in self._ledger:
            if len(self._ledger) >= self.budget:
                raise ValueError('budget exhausted')
            self._ledger[w] = self._teacher.reply(w)
        return self._ledger[w]

    def _cover(self, proof):
        p = [word(w, self.alphabet, self.max_length) for w in proof['representatives']]
        w = [word(x, self.alphabet, self.max_length) for x in proof['suffixes']]
        n = self.bound
        if (len(p) != n or len(set(p)) != n or () not in p or () not in w
                or len(set(w)) != len(w) or len(w) > self.budget):
            raise ValueError('cover shape')
        sig = [tuple(self._ledger[a + b] for b in w) for a in p]
        if len(set(sig)) != n:
            raise ValueError('state signatures not distinct')
        trans = []
        for a in p:
            row = []
            for symbol in range(self.alphabet):
                consistent = [
                    j for j in range(n)
                    if all((*a, symbol, *suffix) not in self._ledger
                           or self._ledger[(*a, symbol, *suffix)] == sig[j][k]
                           for k, suffix in enumerate(w))
                ]
                if len(consistent) != 1:
                    raise ValueError('successor not certified')
                row.append(consistent[0])
            trans.append(row)
        return Machine.parse(
            {'T': trans, 'Y': [s[w.index(())] for s in sig], 'start': p.index(())}, self.alphabet, n,
        )

    def submit(self, proof):
        """Promotion is terminal; rejected submissions leave no verified result."""
        if self._terminal is not None:
            raise ValueError('closed')
        try:
            if proof['type'] == 'cover':
                hyp = self._cover(proof)
            elif proof['type'] == 'conformance':
                hyp = Machine.parse(proof['hyp'], self.alphabet, self.bound)
                for w in suite(hyp, self.bound, self.alphabet):
                    if w not in self._ledger or self._ledger[w] != hyp.reply(w):
                        raise ValueError('missing or contradictory conformance evidence')
            else:
                raise ValueError('unknown proof type')
        except (ValueError, KeyError, TypeError, IndexError):
            return Outcome(False, 'certificate rejected', len(self._ledger), sum(map(len, self._ledger)))
        self._terminal = Outcome(
            True, 'conditional exact task equivalence', len(self._ledger), sum(map(len, self._ledger)), hyp,
        )
        return self._terminal

    def abstain(self):
        if self._terminal is not None:
            raise ValueError('closed')
        self._terminal = Outcome(False, 'abstained', len(self._ledger), sum(map(len, self._ledger)))
        return self._terminal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--state-bound', type=int, required=True)
    parser.add_argument('--alphabet', type=int, default=8)
    parser.add_argument('--budget', type=int, default=1024)
    args = parser.parse_args()
    session = Session(json.loads(args.teacher.read_text()), args.state_bound, args.alphabet, args.budget)
    print(json.dumps(session.public()), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            action = request['action']
            if action == 'query':
                result = {'reply': session.query(request['word'])}
            elif action == 'submit':
                result = asdict(session.submit(request['proof']))
            elif action == 'abstain':
                result = asdict(session.abstain())
            else:
                raise ValueError('unknown action')
        except (ValueError, KeyError, TypeError):
            result = {'error': 'invalid or unavailable action'}
        print(json.dumps(result), flush=True)
        if session._terminal is not None:
            break


if __name__ == '__main__':
    main()
