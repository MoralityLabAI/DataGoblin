"""P2RL finite readout repair with exact ray bounds and matched exploration draws."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from training.p2rl_tail import modular

ARMS = ('uniform', 'entropy', 'alignment', 'intervention', 'shuffled', 'priced')


def margins(logits, y):
    diff = logits[np.arange(len(y)), y, None] - logits
    diff[np.arange(len(y)), y] = np.inf
    return diff


def proposal(i, h, logits, p, y, protected):
    """Head-only ascent on verified log p(y_i), including the intercept."""
    direction = -p[i].copy()
    direction[y[i]] += 1
    effect = (h @ h[i])[:, None] * direction
    before = margins(logits, y)
    after = margins(logits + effect, y)
    finite = np.isfinite(before)
    slope = np.zeros_like(before)
    slope[finite] = after[finite] - before[finite]
    falling = protected[:, None] & (slope < 0)
    ceiling = np.min(before[falling]/-slope[falling]) if np.any(falling) else np.inf
    behind = before[i] <= 0
    if np.any(slope[i, behind] <= 0):
        return effect, np.inf, ceiling
    floor = np.max(-before[i, behind]/slope[i, behind], initial=0)
    return effect, floor, ceiling


def mechanism(h, w, logits, y):
    """Signed margin response to ablation minus an equal-dose alternate-coordinate intervention."""
    rows = np.arange(len(h))
    amplitudes = h[:, :-1]
    coordinate = np.argmax(abs(amplitudes), axis=1)
    dose = amplitudes[rows, coordinate]
    control = (coordinate + 1) % amplitudes.shape[1]
    treated = logits - dose[:, None] * w[coordinate]
    matched = logits - dose[:, None] * w[control]
    return margins(treated, y).min(1) - margins(matched, y).min(1)


def lazy_choice(h, logits, p, y, ok, failed, tie, witnesses):
    """Visit high-probability candidates first and stop at each first violated obligation."""
    checked = 0
    protected = np.flatnonzero(ok)
    for i in failed[np.lexsort((tie[failed], -p[failed, y[failed]]))]:
        direction = -p[i].copy()
        direction[y[i]] += 1
        difference = direction[y[i]] - direction
        gaps = logits[i, y[i]] - logits[i]
        behind = (gaps <= 0) & (np.arange(len(direction)) != y[i])
        own = (h[i] @ h[i]) * difference[behind]
        checked += 1
        if np.any(own <= 0):
            continue
        step = 1.01 * max(0., float(np.max(-gaps[behind]/own))) + 1e-8
        if step >= 8:
            continue
        for j in dict.fromkeys([*witnesses, *protected]):
            checked += 1
            z = logits[j] + (step * (h[j] @ h[i])) * direction
            if z[y[j]] <= np.delete(z, y[j]).max():
                witnesses[:] = [j, *(k for k in witnesses if k != j)][:4]
                break
        else:
            return i, checked
    return None, checked


def run_arm(h, logits, w, y, arm, seed, rounds=12):
    rng = np.random.default_rng(seed)
    logits = logits.copy()
    w = w.copy()
    initial = margins(logits, y).min(1) > 0
    ok = initial.copy()
    witnesses = []
    attempted = []
    ledger = dict(queries=0, verified_hits=0, rejected=0, accepted=0, abstained=0,
                  verified_states=0, screen_rows=0, interventions=0)
    for _ in range(rounds):
        if ok.all():
            break
        failed = np.flatnonzero(~ok)
        probabilities = np.exp(logits - logits.max(1, keepdims=True))
        probabilities /= probabilities.sum(1, keepdims=True)
        # Common random numbers are generated for all states, independent of arm.
        tie = rng.permutation(len(y))
        uniforms = rng.random((len(y), 16))
        shuffle = rng.permutation(len(failed))
        if arm == 'lazy':
            target, cost = lazy_choice(h, logits, probabilities, y, ok, failed, tie, witnesses)
            ledger['screen_rows'] += cost
            if target is None:
                ledger['abstained'] += 1
                break
        elif arm == 'uniform':
            score = -tie[failed].astype(float)
        elif arm == 'entropy':
            pf = probabilities[failed]
            score = -(pf * np.log(pf)).sum(1)
        elif arm in ('intervention', 'shuffled'):
            score = mechanism(h[failed], w, logits[failed], y[failed])
            ledger['interventions'] += 2*len(failed)
            if arm == 'shuffled':
                score = score[shuffle]
        else:
            bounds = [proposal(i, h, logits, probabilities, y, ok) for i in failed]
            ledger['screen_rows'] += len(y)*len(failed)
            if arm == 'alignment':
                # Worst retained post-step margin under the target gradient at unit step.
                score = np.array([margins(logits+d, y)[ok].min(1).min() for d, _, _ in bounds])
            else:
                chance = 0.2/len(probabilities[0]) + 0.8*probabilities[failed, y[failed]]
                score = np.array([(1-(1-q)**16) * (1.01*lo+1e-8 < min(hi, 8))
                                  for q, (_, lo, hi) in zip(chance, bounds, strict=True)])
                if not score.any():
                    ledger['abstained'] += 1
                    break
        if arm != 'lazy':
            target = failed[np.lexsort((tie[failed], -score))[0]]
        attempted.append(int(target))
        q = .8*probabilities[target] + .2/probabilities.shape[1]
        acts = np.searchsorted(q.cumsum(), uniforms[target]).clip(max=len(q)-1)
        hits = int(np.sum(acts == y[target]))
        ledger['queries'] += len(acts)
        ledger['verified_hits'] += hits
        if not hits:
            ledger['rejected'] += 1
            continue
        d, lo, hi = proposal(target, h, logits, probabilities, y, ok)
        ledger['screen_rows'] += len(y)
        step = 1.01*lo+1e-8
        if step >= min(hi, 8):
            ledger['rejected'] += 1
            continue
        candidate = logits + step*d
        new = margins(candidate, y).min(1) > 0
        ledger['verified_states'] += len(y)
        if not new[target] or not new[ok].all():
            raise AssertionError('ray certificate disagrees with exhaustive verifier')
        # The retained weight matrix must track the accepted logit update for future interventions.
        delta = -probabilities[target].copy()
        delta[y[target]] += 1
        w += step * h[target, :, None] * delta
        np.testing.assert_allclose(h @ w, candidate, atol=1e-8)
        logits, ok = candidate, new
        ledger['accepted'] += 1
    return dict(seed=seed, arm=arm, initial=int(initial.sum()), final=int(ok.sum()),
                retained=int(np.sum(initial & ok)), attempts=attempted, **ledger)


def run(first_seed, replication):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = []
    for seed in range(first_seed, first_seed+8):
        model, _ = modular.pretrain(seed)
        x, labels = modular.table(torch.arange(modular.N))
        # Independently decode the 75 wire labels with the three integer operations.
        y = np.array([op(a, b) % 5 for a in range(5) for b in range(5)
                      for op in (int.__add__, int.__mul__, int.__sub__)])
        np.testing.assert_array_equal(y, labels.numpy())
        with torch.no_grad():
            h = model.init(x).tanh()
            for _ in range(2):
                h = model.cell(x, h)
        h = np.column_stack((h.numpy(), np.ones(len(h))))
        w = np.vstack((model.head.weight.detach().numpy().T, model.head.bias.detach().numpy())).astype(float)
        for arm in (('priced', 'lazy') if replication else ARMS):
            start = time.perf_counter()
            row = run_arm(h, h @ w, w, y, arm, seed)
            output.append(dict(**row, wall_s=time.perf_counter()-start))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--replication', action='store_true', help='Fresh seeds 88-95, eager versus lazy verification')
    args = parser.parse_args()
    started = time.perf_counter()
    records = run(88 if args.replication else 80, args.replication)
    with args.out.open('x') as dest:
        json.dump(dict(rows=records, wall_s=time.perf_counter()-started, torch=str(torch.__version__),
                       numpy=np.__version__, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                  dest, allow_nan=False)
        dest.write('\n')
