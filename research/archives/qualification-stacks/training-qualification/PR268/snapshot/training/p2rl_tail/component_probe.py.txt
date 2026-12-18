"""Signed parameter interventions on the tied GRU matrix of the P2RL-08 machine."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from training.p2rl_tail import modular
from training.p2rl_tail.repair_geometry import margins, proposal


def paired_sham(g, v, rand):
    norm = g.norm()
    if norm < 1e-12:
        return rand / rand.norm()
    unit = g/norm
    parallel = (v@unit)*unit
    tangent = rand - (rand@unit)*unit
    if tangent.norm() < 1e-10:
        raise ValueError('degenerate sham draw')
    return parallel + (v-parallel).norm()*tangent/tangent.norm()


def score_seed(seed):
    model, omitted = modular.pretrain(seed)
    model.double()
    x, y = modular.table(torch.arange(modular.N))
    x = x.double()
    with torch.no_grad():
        u, _, vt = torch.linalg.svd(model.cell.weight_hh, full_matrices=False)
        basis = u[:, :8].T[:, :, None] * vt[:8, None, :]
        np.testing.assert_allclose(basis.flatten(1)@basis.flatten(1).T, np.eye(8), atol=1e-9)
    trial = torch.zeros(8, dtype=torch.double)

    def forward(ix, coeff):
        perturbation = torch.einsum('r,rij->ij', coeff, basis)
        w = model.cell.weight_hh + perturbation
        data = x[ix]
        h = model.init(data).tanh()
        # Match the reset-after GRUCell used by PyTorch. One physical perturbation per shared matrix.
        for _ in range(2):
            ir, iz, inn = F.linear(data, model.cell.weight_ih, model.cell.bias_ih).chunk(3, 1)
            hr, hz, hn = F.linear(h, w, model.cell.bias_hh).chunk(3, 1)
            z = (iz+hz).sigmoid()
            h = (1-z)*(inn+(ir+hr).sigmoid()*hn).tanh() + z*h
        return model.head(h), h

    all_ids = list(range(len(x)))
    base, h = forward(all_ids, trial)
    torch.testing.assert_close(base, model(x), rtol=1e-10, atol=1e-10)
    gaps = base - base.gather(1, y[:, None])
    bad = gaps.masked_fill(F.one_hot(y, 5).bool(), -torch.inf).argmax(1)
    def margin(ix, coeff):
        z, _ = forward(ix, coeff)
        return (z.gather(1, y[ix, None])-z.gather(1, bad[ix, None])).flatten()

    calibration = [i for i in all_ids if i not in omitted]
    assess = [i for i in omitted if base[i, y[i]] <= base[i, bad[i]]]
    eye = torch.eye(8, dtype=torch.double)
    dose = 0.25
    with torch.no_grad():
        delta = torch.stack([margin(calibration, dose*v)-margin(calibration, trial) for v in eye])
        chosen = eye[delta.square().mean(1).argmax()]
    rng = torch.Generator().manual_seed(seed+30000)
    probs = base.softmax(1).detach().numpy()
    h = np.column_stack((h.detach().numpy(), np.ones(len(x))))
    logits = base.detach().numpy()
    labels = y.numpy()
    retained = margins(logits, labels).min(1) > 0
    rows = []
    for i in assess:
        jac = torch.autograd.functional.jacobian(lambda a, idx=i: margin([idx], a).sum(), trial)
        random = torch.randn(8, dtype=torch.double, generator=rng)
        random /= random.norm()
        sham = paired_sham(jac, chosen, random)
        torch.testing.assert_close(sham.norm(), chosen.norm())
        torch.testing.assert_close(jac@sham, jac@chosen)
        with torch.no_grad():
            original = margin([i], trial).item()
            intervention = margin([i], dose*chosen).item()-original
            alternate = margin([i], dose*random).item()-original
            matched = margin([i], dose*sham).item()-original
        d, lo, hi = proposal(i, h, logits, probs, labels, retained)
        rows.append(dict(i=i, feasible=bool(1.01*lo+1e-8 < min(8, hi)),
                         component=intervention, random=alternate, signed_sham=matched,
                         residual=intervention-matched, tangent=float(dose*(jac@chosen)),
                         entropy=float(-np.sum(probs[i]*np.log(probs[i]))),
                         alignment=float(margins(logits+d, labels)[retained].min())))
    shuffled = torch.randperm(len(rows), generator=rng).tolist()
    for j, row in enumerate(rows):
        row['shuffled'] = rows[shuffled[j]]['component']
    return dict(seed=seed, calibrated_states=len(calibration), component=int(chosen.argmax()), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    runs = [score_seed(s) for s in range(112, 120)]
    with args.out.open('x') as dest:
        json.dump(dict(runs=runs, dose=.25, wall_s=time.monotonic()-started,
                       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), dest, allow_nan=False)
