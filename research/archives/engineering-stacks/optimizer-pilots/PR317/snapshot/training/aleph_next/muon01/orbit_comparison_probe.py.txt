"""DG-MUON-02G: equal tuning, frozen orbit holdout, same-input RMS control."""
import argparse
import copy
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import torch

from learnability_probe import BATCH, LR, audit, batches, evaluate, orbit_split, sequence
from shared_core_probe import TinyAleph, direction, loss

TASK = 'lag2_shift'
DEV = (3407, 3511, 3613)
CONFIRM = (3701, 3803, 3907, 4001, 4111, 4201)
GRID = (2., 4., 6., 8., 12., 16., 24.)
ARMS = ('native', 'default_fp16')
MATCH = 'default_native_rms'
HORIZON = 128
POINTS = (0, 16, 32, 40, 48, 64, 80, 96, 112, 128)
TARGET = .2
LABELS = BATCH*11


def match_rms(g):
    u = direction(g, 'default_fp16')
    target = direction(g, 'native').square().mean().sqrt()
    rms = u.square().mean().sqrt()
    if float(rms) == 0:
        if float(target) != 0:
            raise FloatingPointError('zero candidate with nonzero reference')
        return u
    z = u*(target/rms)
    torch.testing.assert_close(z.square().mean().sqrt(), target, rtol=2e-6, atol=1e-10)
    return z


def fit(base, train, panel, arm, mult):
    model = copy.deepcopy(base)
    hidden, other = [], []
    for name, p in model.named_parameters():
        (hidden if name.startswith('blocks.') and p.ndim == 2 else other).append(p)
    assert len(hidden) == 21 and len({p.data_ptr() for p in hidden+other}) == len(hidden+other)
    moms = [torch.zeros_like(p) for p in hidden]
    opt = torch.optim.AdamW([
        {'params': [p for p in other if p.ndim == 2], 'weight_decay': .1},
        {'params': [p for p in other if p.ndim == 1], 'weight_decay': 0.},
    ], lr=LR, betas=(.9, .95), eps=1e-8, foreach=False)
    curve = {'0': evaluate(model, panel)}
    update_rms = 0.
    start = time.monotonic()
    for step, (x, y) in enumerate(zip(*train, strict=True), 1):
        model.zero_grad(set_to_none=True)
        loss(model, x, y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        with torch.no_grad():
            for p, m in zip(hidden, moms, strict=True):
                m.lerp_(p.grad, .05)
                g = p.grad.lerp(m, .95)
                u = match_rms(g) if arm == MATCH else direction(g, arm)
                factor = LR*mult*.2*math.sqrt(max(p.shape))
                p.mul_(1-LR*.1).add_(u, alpha=-factor)
                assert torch.isfinite(p).all()
                update_rms += factor*float(u.square().mean().sqrt())
            opt.step()
        if step in POINTS:
            curve[str(step)] = evaluate(model, panel)
            assert all(math.isfinite(v) for v in curve[str(step)].values())
        if step == HORIZON:
            break
    assert step == HORIZON and set(curve) == set(map(str, POINTS))
    first = next((s for s in POINTS if curve[str(s)]['loss'] <= TARGET), None)
    return dict(curve=curve, first_target=first, restricted_labels=(first if first is not None else HORIZON)*LABELS,
                mean_update_rms=update_rms/(21*HORIZON), wall_s=time.monotonic()-start)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def selection(rows):
    expected = set(itertools.product(DEV, ARMS, GRID))
    keyed = {(r['seed'], r['arm'], r['mult']): r['curve'][str(HORIZON)]['loss'] for r in rows}
    if len(rows) != len(expected) or set(keyed) != expected or not all(math.isfinite(v) for v in keyed.values()):
        raise ValueError('invalid development inventory')
    scores = {a: {m: statistics.mean(keyed[s, a, m] for s in DEV) for m in GRID} for a in ARMS}
    picked = {a: min(GRID, key=lambda m: (scores[a][m], m)) for a in ARMS}
    return dict(picked=picked, scores=scores, interior=all(m not in (GRID[0], GRID[-1]) for m in picked.values()))


def compare(rows, frozen):
    picked = frozen['picked']
    configs = dict(picked) | {MATCH: picked['native']}
    expected = {(s, a, m) for s in CONFIRM for a, m in configs.items()}
    keyed = {(r['seed'], r['arm'], r['mult']): r for r in rows}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError('invalid confirmation inventory')
    summary = {}
    for a, m in configs.items():
        rr = [keyed[s, a, m] for s in CONFIRM]
        summary[a] = dict(mult=m, loss=statistics.mean(r['curve']['128']['loss'] for r in rr),
                          accuracy=statistics.mean(r['curve']['128']['accuracy'] for r in rr),
                          target_hits=sum(r['first_target'] is not None for r in rr),
                          restricted_labels=statistics.mean(r['restricted_labels'] for r in rr),
                          mean_update_rms=statistics.mean(r['mean_update_rms'] for r in rr),
                          curve={str(h): statistics.mean(r['curve'][str(h)]['loss'] for r in rr) for h in POINTS})
    def paired(a):
        d = [keyed[s, 'native', picked['native']]['curve']['128']['loss']-
             keyed[s, a, configs[a]]['curve']['128']['loss'] for s in CONFIRM]
        p = sum(sum(x*y for x, y in zip(signs, d, strict=True)) >= sum(d)-1e-12
                for signs in itertools.product((-1, 1), repeat=len(d)))/2**len(d)
        return dict(diffs=d, mean_gain=statistics.mean(d), wins=sum(x>0 for x in d),
                    relative_gain=statistics.mean(d)/summary['native']['loss'], sign_flip_p=p)
    tuned, matched = paired('default_fp16'), paired(MATCH)
    gate = frozen['interior'] and tuned['relative_gain'] >= .05 and tuned['wins'] >= 5 and matched['mean_gain'] > 0
    return dict(summary=summary, tuned=tuned, matched=matched, gate=gate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('dev', 'confirm', 'select', 'summarize'), required=True)
    p.add_argument('--seed', type=int)
    p.add_argument('--dev-rows', type=Path)
    p.add_argument('--confirm-rows', type=Path)
    args = p.parse_args()
    if args.phase in ('select', 'summarize', 'confirm') and args.dev_rows is None:
        p.error('complete development receipts required')
    frozen = selection(read_rows(args.dev_rows)) if args.dev_rows else None
    if args.phase == 'select':
        print(json.dumps(frozen, allow_nan=False)); return
    if args.phase == 'summarize':
        print(json.dumps(compare(read_rows(args.confirm_rows), frozen), allow_nan=False)); return
    if args.seed not in (DEV if args.phase == 'dev' else CONFIRM):
        p.error('seed outside phase')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    audit()
    torch.manual_seed(args.seed)
    base = TinyAleph()
    train, dev = batches(TASK, args.seed)
    if args.phase == 'dev':
        panel, configs = dev, list(itertools.product(ARMS, GRID))
    else:
        panel = sequence(TASK, orbit_split(TASK)[2])
        configs = list(frozen['picked'].items())+[(MATCH, frozen['picked']['native'])]
    for arm, mult in configs:
        result = fit(base, train, panel, arm, mult)
        print(json.dumps(dict(seed=args.seed, arm=arm, mult=mult, **result), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
