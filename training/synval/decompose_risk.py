"""SYNVAL-12: calibrated chunk risk and disjoint public evaluation pools."""
import random

import numpy as np
import torch
from prefix import Task

LENGTHS = (8, 12, 16, 24)
MAX_LEN = max(LENGTHS)
FAMILIES = ('s3', 'd5', 'd7')


def task_for(family):
    task = Task('s3' if family == 's3' else 'd5')
    if family == 'd7':
        task.family = family
        task.n = 7
        task.maps = (tuple((s + 1) % 7 for s in range(7)), tuple((-s) % 7 for s in range(7)))
        task.direct, task.eos, task.bos, task.vocab = 9, 12, 13, 14
        task.salt = b'synval12-d7-v1'
    return task


def root_pool(family, length):
    rng = random.Random(f'synval12-v1:{family}:{length}')
    words = rng.sample(range(1 << length), min(1 << length, 256))
    return [tuple((w >> j) & 1 for j in range(length)) for w in words]


def pools(task, train, dev):
    fit, cal, test = {}, {}, {}
    for length in range(1, MAX_LEN + 1):
        if length <= 6:
            fit[length] = train[length] if length <= 2 else tuple(
                torch.cat((a, b)) for a, b in zip(train[length], dev[length], strict=True))
            continue
        words = root_pool(task.family, length)
        a, b = len(words) // 4, len(words) // 2
        tr, sc, te = words[:a], words[a:b], words[b:]
        assert not (set(tr) & set(sc) or set(tr) & set(te) or set(sc) & set(te))
        fit[length] = task.encode(tr)
        if length in LENGTHS:
            cal[length], test[length] = task.encode(sc), task.encode(te)
    return fit, cal, test


@torch.no_grad()
def query(task, model, x):
    predictions, formats, confidence = [], [], []
    for xx in x.split(256):
        marker = torch.full((len(xx), 1), task.direct, dtype=torch.long)
        logits, hidden = model(torch.cat((xx, marker), dim=1))
        prob, pred = logits[:, -1].softmax(-1).max(-1)
        logits, _ = model(pred[:, None], hidden)
        probs = logits[:, -1].softmax(-1)
        valid = (pred < task.n) & (probs.argmax(-1) == task.eos)
        predictions.append(pred)
        formats.append(valid)
        confidence.append(prob * probs[:, task.eos])
    return torch.cat(predictions), torch.cat(formats), torch.cat(confidence)


def features(words, state, n):
    length = words.shape[1]
    one = np.eye(MAX_LEN)[np.full(len(words), length - 1)]
    start = np.eye(n)[np.asarray(state).clip(0, n - 1)]
    first, last = words[:, 0], words[:, -1]
    ratio = words.mean(1)
    switches = (words[:, 1:] != words[:, :-1]).mean(1) if length > 1 else np.zeros(len(words))
    extra = np.column_stack((ratio, switches, first, last, ratio**2, switches**2,
                             ratio * switches, np.full(len(words), length / MAX_LEN), first * last,
                             ratio * length / MAX_LEN, switches * length / MAX_LEN))
    return np.column_stack((np.ones(len(words)), one, start, extra, start * first[:, None], start * last[:, None]))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -25, 25)))


def fit_risk(task, model, fit):
    design, labels, rates = [], [], {}
    positions = queries = 0
    for length, (x, y) in fit.items():
        pred, valid, _ = query(task, model, x)
        correct = ((pred == y[:, -1]) & valid).numpy().astype(float)
        design.append(features(x[:, 2:].numpy() - task.n, x[:, 1].numpy(), task.n))
        labels.append(correct)
        rates[length] = (correct.sum() + 1) / (len(correct) + 2)
        positions += len(x) * (length + 4)
        queries += len(x)
    x, y = np.concatenate(design), np.concatenate(labels)
    w = np.zeros(x.shape[1])
    reg = np.eye(len(w)) * 4
    reg[0, 0] = .01
    for _ in range(16):
        p = sigmoid(x @ w)
        delta = np.linalg.solve((x.T * (p * (1 - p))) @ x + reg, x.T @ (p - y) + reg @ w)
        w -= delta * min(1., 2. / max(2., float(np.linalg.norm(delta))))
    assert np.isfinite(w).all()
    return w, rates, positions, queries


def predict(task, w, x):
    return sigmoid(features(x[:, 2:].numpy() - task.n, x[:, 1].numpy(), task.n) @ w)


def threshold(score, valid, correct, goal=.95, minimum=20):
    order = np.flatnonzero(valid)
    order = order[np.argsort(-score[order], kind='stable')]
    if len(order) < minimum:
        return 2., 0
    good = np.cumsum(correct[order])
    boundary = np.r_[score[order][:-1] != score[order][1:], True]
    counts = np.arange(1, len(order) + 1)
    passed = np.flatnonzero(boundary & (counts >= minimum) & (good >= goal * counts))
    if len(passed) == 0:
        return 2., 0
    j = passed[-1]
    return float(score[order[j]]), int(j + 1)


def calibration_rules(task, model, w, data):
    rules = {}
    positions = queries = 0
    for length, (x, y) in data.items():
        pred, valid, conf = query(task, model, x)
        correct = ((pred == y[:, -1]) & valid).numpy()
        a, ac = threshold(predict(task, w, x), np.ones(len(x), dtype=bool), correct)
        b, bc = threshold(conf.numpy(), valid.numpy(), correct)
        rules[length] = {'risk': a, 'confidence': b, 'risk_accept': ac / len(x),
                         'conf_accept': bc / len(x), 'n': len(x)}
        positions += len(x) * (length + 4)
        queries += len(x)
    return rules, positions, queries
