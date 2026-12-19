"""PKM-39/40: causal synthetic language model and frozen residual adapter."""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from Agonist.pkm01 import Memory

SEEDS = (307, 311, 313)


class Sequence(nn.Module):
    def __init__(self, arm, width, keys, passes):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.pos = nn.Embedding(16, width)
        self.qkv = nn.Linear(width, 3*width)
        self.proj = nn.Linear(width, width)
        self.memory = Memory(arm, width, keys, min(4, keys))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.head = nn.Linear(width, 32)
        self.passes = passes

    def hidden(self, x):
        h = self.embed(x)+self.pos(torch.arange(x.shape[1], device=x.device))
        for _ in range(self.passes):
            q, k, v = self.qkv(h).chunk(3, -1)
            att = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=True)[:, 0]
            h = self.norm1(h+self.proj(att))
            flat = h.reshape(-1, h.shape[-1])
            z = self.memory(flat, x.flatten(), x.flatten()%8)[0].reshape_as(h)
            h = self.norm2(h+z)
        return h

    def forward(self, x):
        return self.head(self.hidden(x))


def sequences(seed, n, variant=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(32, (n, 17), generator=g)
    # Copy or transform a token from four steps earlier, conditioned on the first token.
    for t in range(4, 17):
        x[:, t] = (x[:, t-4]+(1+variant)*(x[:, 0]%4))%32
    return x


def fit(seed, arm, width, keys, passes, steps=180):
    torch.manual_seed(seed)
    model = Sequence(arm, width, keys, passes)
    train, test = sequences(seed+10000, 1024), sequences(seed+20000, 256)
    train_roots = {tuple(row) for row in train[:, :4].tolist()}
    test = test[torch.tensor([tuple(row) not in train_roots for row in test[:, :4].tolist()])]
    g = torch.Generator().manual_seed(seed+5)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    t = time.process_time()
    for _ in range(steps):
        b = train[torch.randint(len(train), (16,), generator=g)]
        loss = F.cross_entropy(model(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    cpu = time.process_time()-t
    with torch.no_grad():
        logits = model(test[:, :-1])[:, 3:]
        ce = F.cross_entropy(logits.flatten(0, 1), test[:, 4:].flatten())
        acc = (logits.argmax(-1)==test[:, 4:]).float().mean()
        # Free running; teacher forced metrics alone cannot establish multi-token success.
        generated = test[:, :4]
        for _ in range(13):
            generated = torch.cat((generated, model(generated)[:, -1].argmax(-1, keepdim=True)), 1)
        rollout = (generated[:, 4:]==test[:, 4:]).float().mean()
        exact = (generated==test).all(1).float().mean()
    return model, dict(seed=seed, arm=arm, width=width, keys=keys, passes=passes, steps=steps,
                       tokens=steps*16*16, params=sum(p.numel() for p in model.parameters()), cpu=cpu,
                       test_roots=len(test), ce=float(ce), accuracy=float(acc),
                       rollout=float(rollout), exact=float(exact))


class Adapter(nn.Module):
    def __init__(self, backbone, arm):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.memory = Memory(arm, backbone.embed.embedding_dim, 8, 4)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        with torch.no_grad():
            h = self.backbone.hidden(x)
        z = self.memory(h.flatten(0, 1), x.flatten(), x.flatten()%8)[0].reshape_as(h)
        return self.backbone.head(h+self.gate*z)


def adapter_fit(seed, base, arm):
    torch.manual_seed(seed+12)
    before = {k:v.clone() for k,v in base.state_dict().items()}
    model = Adapter(base, arm)
    train, test = sequences(seed+30000, 512, 1), sequences(seed+40000, 128, 1)
    roots = {tuple(row) for row in train[:, :4].tolist()}
    test = test[torch.tensor([tuple(row) not in roots for row in test[:, :4].tolist()])]
    x = test[:, :-1]
    with torch.no_grad():
        assert torch.equal(model(x), base(x))
        initial = float(F.cross_entropy(base(x)[:, 3:].flatten(0, 1), test[:, 4:].flatten()))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    g = torch.Generator().manual_seed(seed+9)
    for _ in range(120):
        b = train[torch.randint(len(train), (16,), generator=g)]
        loss = F.cross_entropy(model(b[:, :-1])[:, 3:].flatten(0, 1), b[:, 4:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert all(torch.equal(v, before[k]) for k,v in base.state_dict().items())
    with torch.no_grad():
        final = F.cross_entropy(model(x)[:, 3:].flatten(0, 1), test[:, 4:].flatten())
        acc = (model(x)[:, 3:].argmax(-1)==test[:, 4:]).float().mean()
    return dict(seed=seed, arm=arm, baseline=initial, ce=float(final), accuracy=float(acc),
                gate=float(model.gate.detach()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), frozen=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output exists')
    torch.set_num_threads(1)
    t = time.process_time()
    rows, adapters = [], []
    for s,w,r in itertools.product(SEEDS, (16,32), (1,2)):
        for arm,k in [('dense',4), ('pkm',4), ('pkm',8)]:
            model,receipt = fit(s,arm,w,k,r)
            rows.append(receipt)
            if (arm,w,r)==('dense',32,1):
                adapters.extend(adapter_fit(s,model,a) for a in ('dense','pkm'))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:
        json.dump(dict(scope='synthetic causal LM only', rows=rows, adapters=adapters,
                       cpu_seconds=time.process_time()-t),f,indent=2)


if __name__=='__main__':
    main()
