"""SYNVAL-13: non-group transition systems with checked reference semantics."""
import random
from itertools import product

import torch

# Rows are action maps; columns are encoded states. Check against structured transitions.
TABLES = {
    'register': ((2, 3, 2, 3), (0, 1, 0, 1), (0, 1, 3, 2), (0, 2, 1, 3)),
    'stack': ((1, 3, 5, 7, 7, 7, 7, 7), (2, 4, 6, 7, 7, 7, 7, 7),
              (7, 0, 0, 1, 1, 2, 2, 7), (0, 0, 0, 0, 0, 0, 0, 0)),
    'pointer': ((2, 5, 6, 1, 0, 7, 4, 3), (4, 3, 0, 7, 6, 1, 2, 5),
                (1, 0, 3, 2, 5, 4, 7, 6), (0, 7, 0, 7, 0, 7, 0, 7)),
    'game': ((2, 3, 4, 5, 7, 7, 6, 7), (0, 1, 0, 1, 2, 3, 6, 7),
             (0, 1, 3, 3, 4, 5, 6, 7), (0, 1, 2, 3, 7, 6, 6, 7)),
}
FAMILIES = tuple(TABLES)
LENGTHS = (8, 12, 16, 24)
SCHEDULES = {'uniform': (1, 2, 3, 4, 5, 6), 'primitive': (1, 1, 1, 2, 2, 3, 4, 5, 6)}


def reference(family, state, op):
    if family == 'register':
        a, b = divmod(state, 2)
        a, b = ((1, b), (0, b), (a, a ^ b), (b, a))[op]
        return 2 * a + b
    if family == 'stack':
        stacks = ((), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1))
        if op == 3:
            return 0
        if state == 7:
            return 7
        stack = stacks[state]
        if op == 2:
            return stacks.index(stack[:-1]) if stack else 7
        return stacks.index((*stack, op)) if len(stack) < 2 else 7
    if family == 'pointer':
        node, flag = divmod(state, 2)
        left, right = (1, 3, 0, 2), (2, 0, 3, 1)
        if op == 0:
            node = (right if flag else left)[node]
        elif op == 1:
            node = (left if flag else right)[node]
        elif op == 2:
            flag ^= 1
        else:
            node = 3 if flag else 0
        return 2 * node + flag
    assert family == 'game'
    if state >= 6:
        return state
    pos, key = divmod(state, 2)
    if op == 0:
        return 7 if pos == 2 else 2 * (pos + 1) + key
    if op == 1:
        return 2 * max(pos - 1, 0) + key
    if op == 2:
        key = 1 if pos == 1 else key
        return 2 * pos + key
    return (6 if key else 7) if pos == 2 else state


class Machine:
    def __init__(self, family):
        self.family = family
        self.maps = TABLES[family]
        self.n = len(self.maps[0])
        self.direct, self.eos, self.bos = self.n + 4, self.n + 5, self.n + 6
        self.vocab = self.n + 7
        assert all(reference(family, s, op) == self.maps[op][s] for op in range(4) for s in range(self.n))

    def encode(self, words, starts=None):
        prompts, traces = [], []
        for word in words:
            mapping = tuple(range(self.n))
            prefixes = []
            for op in word:
                mapping = tuple(self.maps[op][s] for s in mapping)
                prefixes.append(mapping)
            for initial in range(self.n) if starts is None else starts:
                state, trace = initial, []
                for op in word:
                    state = reference(self.family, state, op)
                    trace.append(state)
                assert trace == [m[initial] for m in prefixes]
                prompts.append([self.bos, initial, *(op + self.n for op in word)])
                traces.append(trace)
        return torch.tensor(prompts), torch.tensor(traces)

    def datasets(self):
        train, cal, test = {}, {}, {}
        for length in range(1, 25):
            if length <= 2:
                words = list(product(range(4), repeat=length))
                train[length] = self.encode(words)
                cal[length] = train[length]  # exhaustive primitives; label this reuse
                continue
            rng = random.Random(f'synval13-v1:{self.family}:{length}')
            nums = rng.sample(range(4**length), min(4**length, 256 if length <= 6 else 128))
            words = [tuple((w >> (2 * j)) & 3 for j in range(length)) for w in nums]
            if length <= 6:
                a, b = 3 * len(words) // 4, 7 * len(words) // 8
                tr, sc, te = words[:a], words[a:b], words[b:]
                train[length] = self.encode(tr)
            else:
                sc, te = words[:len(words) // 2], words[len(words) // 2:]
                tr = []
            assert not (set(tr) & set(sc) or set(tr) & set(te) or set(sc) & set(te))
            cal[length] = self.encode(sc)
            if length in (6, *LENGTHS):
                # Exclude already-terminal game starts; still permit terminal outcomes.
                starts = range(6) if self.family == 'game' else range(self.n)
                test[length] = self.encode(te, starts)
        return train, cal, test
