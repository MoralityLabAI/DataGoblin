"""FILT-LDT-14: exact interval-screened acquisition with a finite-machine verifier."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

Word = tuple[int, ...]
ARMS = ('exhaustive', 'static_bound', 'interval_bound')


@dataclass(frozen=True, order=True)
class Machine:
    transitions: tuple[tuple[int, int], ...]
    outputs: tuple[int, ...]

    def reply(self, word: Word) -> int:
        state = 0
        for symbol in word:
            state = self.transitions[state][symbol]
        return self.outputs[state]


def canonical(machine: Machine) -> Machine:
    """Minimize by partition refinement, then number reachable quotient states by BFS."""
    blocks = machine.outputs
    while True:
        signatures = [(blocks[i], blocks[t[0]], blocks[t[1]]) for i, t in enumerate(machine.transitions)]
        ids = {signature: i for i, signature in enumerate(sorted(set(signatures)))}
        refined = tuple(ids[s] for s in signatures)
        if len(set(refined)) == len(set(blocks)):
            blocks = refined
            break
        blocks = refined
    representatives = {block: i for i, block in enumerate(blocks)}
    queue = [blocks[0]]
    index = {blocks[0]: 0}
    transitions = []
    outputs = []
    for block in queue:
        state = representatives[block]
        targets = tuple(blocks[t] for t in machine.transitions[state])
        for target in targets:
            if target not in index:
                index[target] = len(queue)
                queue.append(target)
        transitions.append((index[targets[0]], index[targets[1]]))
        outputs.append(machine.outputs[state])
    return Machine(tuple(transitions), tuple(outputs))


def equivalent(left: Machine, right: Machine) -> bool:
    """Independent full-language equivalence check by reachable product exploration."""
    queue = deque([(0, 0)])
    seen = {(0, 0)}
    while queue:
        a, b = queue.popleft()
        if left.outputs[a] != right.outputs[b]:
            return False
        for symbol in (0, 1):
            target = (left.transitions[a][symbol], right.transitions[b][symbol])
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return True


def pool(states: int = 3) -> tuple[Machine, ...]:
    if not 1 <= states <= 3:
        raise ValueError('enumeration supports one to three states')
    unique = set()
    for transitions in itertools.product(range(states), repeat=2*states):
        rows = tuple(zip(transitions[::2], transitions[1::2], strict=True))
        for outputs in itertools.product((0, 1), repeat=states):
            unique.add(canonical(Machine(rows, outputs)))
    return tuple(sorted(unique))


def words(max_length: int = 5) -> tuple[Word, ...]:
    return tuple(w for n in range(max_length+1) for w in itertools.product((0, 1), repeat=n))


def upper(n: int, ones: int, remaining: int) -> int:
    """Exact max of k(N-k) over integer k in [ones, ones+remaining]."""
    k = min(max(n//2, ones), ones+remaining)
    return k*(n-k)


def choose(candidates: tuple[Machine, ...], queries: tuple[Word, ...], arm: str, chunk: int = 8):
    """Shortlex tie rule; prove upper-bound dominance with integer cross-products."""
    if arm not in ARMS or chunk < 1:
        raise ValueError('invalid selector')
    n = len(candidates)
    best, best_num, best_den = None, 0, 1
    calls = symbols = static_skips = partial_skips = fully_scored = 0
    # Ensure tie rule is independent of input order.
    for word in sorted(set(queries), key=lambda w: (len(w), w)):
        den = 1+len(word)
        if arm != 'exhaustive' and upper(n, 0, n)*best_den <= best_num*den:
            static_skips += 1
            continue
        ones = done = 0
        for machine in candidates:
            ones += machine.reply(word)
            done += 1
            calls += 1
            symbols += len(word)
            if (arm == 'interval_bound' and done < n and done % chunk == 0
                    and upper(n, ones, n-done)*best_den <= best_num*den):
                partial_skips += 1
                break
        else:
            fully_scored += 1
            num = ones*(n-ones)
            if num*best_den > best_num*den:
                best, best_num, best_den = word, num, den
    return best, {'score_num': best_num, 'score_den': best_den, 'reply_calls': calls,
                  'symbol_steps': symbols, 'static_skips': static_skips, 'partial_skips': partial_skips,
                  'fully_scored': fully_scored}


def episode(candidates: tuple[Machine, ...], teacher: Machine, arm: str, root: int, regime: str,
            query_budget: int = 24, symbol_budget: int = 96) -> dict:
    active = candidates
    ledger = []
    used = set()
    counters = {k: 0 for k in ('reply_calls', 'symbol_steps', 'static_skips', 'partial_skips', 'fully_scored')}
    acquired_symbols = 0
    start = time.process_time()
    for _ in range(query_budget):
        if len(active) <= 1:
            break
        legal = tuple(w for w in words() if w not in used and len(w) <= symbol_budget-acquired_symbols)
        word, metrics = choose(active, legal, arm)
        for key in counters:
            counters[key] += metrics[key]
        if word is None:
            break
        # Only the environment can reveal a teacher response.
        answer = teacher.reply(word)
        counters['reply_calls'] += len(active)
        counters['symbol_steps'] += len(active)*len(word)
        active = tuple(m for m in active if m.reply(word) == answer)
        ledger.append({'word': list(word), 'answer': answer, 'remaining': len(active)})
        used.add(word)
        acquired_symbols += len(word)
    proposed = len(active) == 1
    verified = proposed and equivalent(active[0], teacher)
    return {'root': root, 'regime': regime, 'arm': arm, 'queries': len(ledger), 'symbols': acquired_symbols,
            'proposed': proposed, 'verified': verified, 'rejected_proof': proposed and not verified,
            'remaining': len(active), 'ledger': ledger, **counters, 'cpu_seconds': time.process_time()-start}


def outside_pool(root: int) -> Machine:
    rng = random.Random(root)
    while True:
        m = canonical(Machine(tuple((rng.randrange(4), rng.randrange(4)) for _ in range(4)),
                              tuple(rng.randrange(2) for _ in range(4))))
        if len(m.outputs) == 4:
            return m


def fingerprint(machine: Machine) -> str:
    m = canonical(machine)
    return hashlib.sha256(json.dumps([m.transitions, m.outputs], separators=(',', ':')).encode()).hexdigest()


def split_pool(candidates: tuple[Machine, ...], split: str) -> tuple[Machine, ...]:
    if split not in ('train', 'test'):
        raise ValueError('unknown split')
    return tuple(m for m in candidates if (int(fingerprint(m), 16) % 5 == 0) == (split == 'test'))


def export_train(candidates: tuple[Machine, ...], roots: int) -> list[dict]:
    teachers = random.Random(52000).sample(split_pool(candidates, 'train'), roots)
    rows = []
    for teacher in teachers:
        root = fingerprint(teacher)
        result = episode(candidates, teacher, 'interval_bound', 0, 'closed')
        if not result['verified']:
            continue
        history = []
        for event in result['ledger']:
            # The target is the exact one-step query objective, not an optimal long-horizon policy.
            context = {'state_bound': 3, 'alphabet': [0, 1], 'max_word_length': 5,
                       'remaining_queries': 24-len(history),
                       'remaining_symbols': 96-sum(len(e['word']) for e in history),
                       'history': history.copy(),
                       'objective': 'maximize expected elimination per 1+word length; shortlex ties'}
            action = {'word': event['word']}
            messages = [
                {'role': 'system', 'content': 'Select an unqueried binary word. Return JSON.'},
                {'role': 'user', 'content': json.dumps(context, sort_keys=True)},
                {'role': 'assistant', 'content': json.dumps(action, sort_keys=True)},
            ]
            identity = hashlib.sha256(json.dumps([root, messages], sort_keys=True).encode()).hexdigest()
            rows.append({'id': identity, 'root': root, 'split': 'train', 'family_id': 'filt.moore.closed.v1',
                         'source': 'filt.exact_interval_acquisition',
                         'evidence_class': 'exact_one_step_query_objective',
                         'training_ready': False, 'messages': messages})
            history.append({'word': event['word'], 'answer': event['answer']})
    return rows


def benchmark(roots: int) -> tuple[dict, list[dict]]:
    candidates = pool()
    teachers = random.Random(51000).sample(split_pool(candidates, 'test'), roots)
    rows = []
    for root, closed in enumerate(teachers, 51000):
        for regime, teacher in [('closed', closed), ('outside', outside_pool(root))]:
            paired = [episode(candidates, teacher, arm, root, regime) for arm in ARMS]
            assert all(r['ledger'] == paired[0]['ledger'] and r['verified'] == paired[0]['verified'] for r in paired)
            rows.extend(paired)
    summary = {'hypotheses': len(candidates), 'trials': len(rows), 'roots': roots, 'regimes': {}}
    for regime in ('closed', 'outside'):
        summary['regimes'][regime] = {}
        for arm in ARMS:
            subset = [r for r in rows if (r['regime'], r['arm']) == (regime, arm)]
            summary['regimes'][regime][arm] = {k: sum(r[k] for r in subset) for k in
                ('verified', 'proposed', 'rejected_proof', 'queries', 'symbols', 'reply_calls', 'symbol_steps',
                 'static_skips', 'partial_skips', 'fully_scored', 'cpu_seconds')}
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, choices=range(1, 65), default=24)
    parser.add_argument('--train-roots', type=int, choices=range(0, 65), default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary, rows = benchmark(args.roots)
    if args.train_roots:
        train = export_train(pool(), args.train_roots)
        (args.out/'train_candidates.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in train), encoding='utf-8')
        summary['train_candidates'] = len(train)
        summary['train_roots'] = len({r['root'] for r in train})
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    (args.out/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
