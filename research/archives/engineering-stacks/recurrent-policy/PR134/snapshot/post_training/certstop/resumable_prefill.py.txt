#!/usr/bin/env python3
"""DG-CERTSTOP-03: exact shared prompt core, depth-specific answer branches.
Torch CPU reference; sequential attempts, no native Rust cache mutation.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

DEPTHS = (1, 2, 4, 8, 10)
CORE = tuple(range(1, 11))
TAIL = (11, 12, 13)


def load_engine(path):
    path = Path(path).resolve()
    # Checkout engine may import its adjacent native_backend.py.
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('certstop03_engine', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class SharedPrompt:
    """One immutable prompt, monotonically increasing core depths.

    Logical visits have distinct KV slots. Branch decoding can write only
    suffix positions; moving to a deeper depth reuses the original prompt
    frontier and overwrites old suffix positions as they become visible.
    Tail (answer/coda) is recomputed from the new core frontier each time.
    """
    @torch.inference_mode()
    def __init__(self, model, engine, ids, capacity, max_depth=10, memory_cap=2 << 30):
        model.check_ids(ids)
        if getattr(model, 'backend', 'torch') != 'torch' or len(model.blocks) != 14:
            raise ValueError('requires 14 physical blocks and torch backend')
        if ids.shape[0] != 1 or not ids.shape[1] <= capacity <= model.cfg.context:
            raise ValueError('single prompt, valid capacity required')
        if type(max_depth) is not int or not 1 <= max_depth <= 10:
            raise ValueError('unsupported maximum depth')
        cfg = model.cfg
        self.model, self.engine, self.capacity = model, engine, capacity
        self.ids = ids.clone()
        self.p = ids.shape[1]
        self.depth = 0
        self.max_depth = max_depth
        self.length = self.p
        self.failed = False
        self.opened = False
        self.visits = 0
        self.prefill_visits = 0
        self.decode_visits = 0
        self.cache = []
        self.tail_cache = []
        self.shape = (1, cfg.kv, capacity, cfg.width // cfg.heads)
        self.dtype = model.embed.weight.dtype
        self.kv_per_visit = 2 * cfg.kv * capacity * (cfg.width // cfg.heads) * model.embed.weight.element_size()
        self.kv_cap = self.kv_per_visit * (1 + 10 * max_depth + 3)
        self.frontier_bytes = capacity * cfg.width * 4
        self.suffix_states = []
        self.suffix_ids = []
        # This bound covers persistent KV + one FP32 prompt frontier; it is
        # not a process RSS cap and excludes attention/kernel temporaries.
        if self.kv_cap + self.frontier_bytes > memory_cap:
            raise MemoryError('persistent cache + frontier budget exceeded')
        self.table = engine.rotary_table(cfg.width // cfg.heads, 0, self.p)
        self.frontier = model.embed(self.ids).float()
        self._extend_prompt((0,))

    def _slot(self):
        return tuple(torch.empty(self.shape, dtype=self.dtype, device='cpu') for _ in range(2))

    def _charge(self, n, prefill):
        self.visits += n
        if prefill:
            self.prefill_visits += n
        else:
            self.decode_visits += n

    def _extend_prompt(self, word):
        for physical in word:
            slot = self._slot()
            self.frontier = self.model.blocks[physical](self.frontier, 0, self.table, slot)
            self.cache.append(slot)
            self._charge(self.p, True)

    def _logits(self, x):
        return F.linear(self.engine.rms(x[:, -1], self.model.norm).to(self.dtype), self.model.embed.weight).float()

    @torch.inference_mode()
    def open(self, depth):
        if self.failed or type(depth) is not int or not max(1, self.depth) <= depth <= self.max_depth:
            raise ValueError('failed session or nonmonotonic/out-of-range depth')
        self.opened = False
        try:
            self._extend_prompt(CORE * (depth - self.depth))
            self.depth = depth
            self.length = self.p
            self.tail_cache.clear()
            self.suffix_states.clear()
            self.suffix_ids.clear()
            # Preserve the core frontier even if a downstream implementation
            # happens to mutate its input tensor.
            x = self.frontier.clone()
            for physical in TAIL:
                slot = self._slot()
                x = self.model.blocks[physical](x, 0, self.table, slot)
                self.tail_cache.append(slot)
                self._charge(self.p, True)
            z = self._logits(x)
            self.opened = True
            return z
        except BaseException:
            self.failed = True
            raise

    @torch.inference_mode()
    def advance(self, ids):
        self.model.check_ids(ids)
        if self.failed or not self.opened or tuple(ids.shape) != (1, 1) or self.length >= self.capacity:
            raise ValueError('attempt not open, invalid token shape or capacity exceeded')
        try:
            x = self.model.embed(ids).float()
            table = self.engine.rotary_table(self.model.cfg.width // self.model.cfg.heads, self.length, 1)
            word = (0,) + CORE * self.depth
            for physical, slot in zip(word, self.cache, strict=True):
                x = self.model.blocks[physical](x, self.length, table, slot)
                self._charge(1, False)
            self.suffix_states.append(x.clone())
            self.suffix_ids.append(ids.clone())
            for physical, slot in zip(TAIL, self.tail_cache, strict=True):
                x = self.model.blocks[physical](x, self.length, table, slot)
                self._charge(1, False)
            z = self._logits(x)
            self.length += 1
            return z
        except BaseException:
            self.failed = True
            raise

    @torch.inference_mode()
    def promote(self, depth):
        """Commit the already-fed token prefix, then extend the core in place.

        The resulting distribution is conditioned on this fixed history. It
        need not match an unconstrained deeper model's earlier greedy choices.
        """
        if self.failed or not self.opened or type(depth) is not int or not self.depth < depth <= self.max_depth:
            raise ValueError('promotion requires an open attempt and strictly greater depth')
        try:
            if self.suffix_states:
                self.frontier = torch.cat([self.frontier, *self.suffix_states], dim=1)
                self.ids = torch.cat([self.ids, *self.suffix_ids], dim=1)
                self.p = self.length
                self.table = self.engine.rotary_table(self.model.cfg.width // self.model.cfg.heads, 0, self.p)
                self.suffix_states.clear()
                self.suffix_ids.clear()
            return self.open(depth)
        except BaseException:
            self.failed = True
            raise

    @property
    def persistent_bytes(self):
        return self.kv_per_visit * (len(self.cache) + len(self.tail_cache)) + self.frontier_bytes


def sweep(model, engine, ids, depths, new_tokens, memory_cap=2 << 30):
    """Same greedy branches in both arms, charge every actually fed token."""
    capacity = ids.shape[1] + new_tokens - 1
    if new_tokens < 1 or not depths or sorted(set(depths)) != list(depths):
        raise ValueError('strictly increasing depths, positive generation length required')
    start = time.perf_counter()
    shared = SharedPrompt(model, engine, ids, capacity, max(depths), memory_cap)
    setup_s = time.perf_counter() - start
    out = []
    for d in depths:
        start = time.perf_counter()
        cold = model.session(1, capacity, reasoning=d, answer=1, cache_limit_bytes=memory_cap)
        z = cold.advance(ids)
        cold_logits, cold_tokens = [z], []
        for j in range(new_tokens):
            token = z.argmax(-1)
            cold_tokens.append(int(token.item()))
            if j + 1 < new_tokens:
                z = cold.advance(token[:, None]); cold_logits.append(z)
        cold_s = time.perf_counter() - start
        del cold
        prior = shared.visits
        start = time.perf_counter(); z = shared.open(d)
        warm_logits, warm_tokens = [z], []
        for j in range(new_tokens):
            token = z.argmax(-1); warm_tokens.append(int(token.item()))
            if j + 1 < new_tokens:
                z = shared.advance(token[:, None]); warm_logits.append(z)
        warm_s = time.perf_counter() - start
        err = max(float((a-b).abs().max()) for a,b in zip(cold_logits,warm_logits))
        out.append({'depth':d, 'cold_visits':capacity*(10*d+4), 'warm_visits':shared.visits-prior,
                    'max_logit_abs_error':err, 'token_agreement':cold_tokens==warm_tokens,
                    'cold_s':cold_s, 'warm_s':warm_s, 'persistent_bytes':shared.persistent_bytes})
    # Constructor executed prelude before the first measured attempt.
    out[0]['warm_visits'] += ids.shape[1]
    out[0]['warm_s'] += setup_s
    assert sum(r['warm_visits'] for r in out) == shared.visits
    return out


def fixture(engine, seed=2911):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = engine.Config(width=32,vocab=97,heads=4,kv=2,core_ff=64,context=128)
    model = engine.AlephCPU(cfg).eval().requires_grad_(False)
    results=[]
    for p in (8, 32, 96):
        for n in (1, 5, 12):
            ids=torch.randint(0,cfg.vocab,(1,p))
            rows=sweep(model,engine,ids,DEPTHS,n)
            assert all(r['max_logit_abs_error'] <= 2e-5 and r['token_agreement'] for r in rows)
            cold=sum(r['cold_visits'] for r in rows);warm=sum(r['warm_visits'] for r in rows)
            assert cold-warm==154*p
            results.append({'prompt_tokens':p,'generated_tokens':n,'cold_visits':cold,'warm_visits':warm,'saving_fraction':(cold-warm)/cold,'rows':rows})
    # Divergent suffixes: deliberately force arbitrary tokens in first branch,
    # then switch depth and compare a fresh unrelated forced suffix.
    ids=torch.randint(0,cfg.vocab,(1,13)); sh=SharedPrompt(model,engine,ids,24,4)
    sh.open(1)
    for _ in range(9):sh.advance(torch.randint(0,cfg.vocab,(1,1)))
    for d in (2,4):
        z=sh.open(d); fresh=model.session(1,24,reasoning=d,answer=1); ref=fresh.advance(ids)
        assert torch.allclose(z,ref,atol=2e-5,rtol=1e-6)
        for _ in range(8):
            forced=torch.randint(0,cfg.vocab,(1,1));z=sh.advance(forced);ref=fresh.advance(forced)
            assert torch.allclose(z,ref,atol=2e-5,rtol=1e-6)
    # Conditional in-place promotion on an expanding, committed token history.
    promotion_errors=[]; promotion_visits=[]
    ids=torch.randint(0,cfg.vocab,(1,16)); sh=SharedPrompt(model,engine,ids,64,10)
    z=sh.open(1); hist=ids.clone(); prev=1
    for d in (2,4,8,10):
        for _ in range(5):
            tok=torch.randint(0,cfg.vocab,(1,1)); sh.advance(tok); hist=torch.cat([hist,tok],dim=1)
        before=sh.visits; z=sh.promote(d)
        fresh=model.session(1,64,reasoning=d,answer=1); ref=fresh.advance(hist)
        err=float((z-ref).abs().max()); promotion_errors.append(err)
        assert err <= 2e-4 and z.argmax(-1).equal(ref.argmax(-1))
        used=sh.visits-before; cold=hist.shape[1]*(10*d+4)
        assert used==hist.shape[1]*(10*(d-prev)+3)
        promotion_visits.append({'from':prev,'to':d,'committed_tokens':hist.shape[1],'cold_visits':cold,'promotion_visits':used,'max_logit_abs_error':err})
        prev=d
    # Decode after the final promotion against a freshly prefetched history.
    post_promotion_errors=[]
    for _ in range(4):
        tok=torch.randint(0,cfg.vocab,(1,1)); z=sh.advance(tok); ref=fresh.advance(tok)
        err=float((z-ref).abs().max());post_promotion_errors.append(err)
        assert err <= 2e-4 and z.argmax(-1).equal(ref.argmax(-1))
    rejected=0
    for fn in (lambda:sh.open(3),lambda:sh.open(11),lambda:SharedPrompt(model,engine,ids,24,4,1)):
        try:fn()
        except (ValueError,MemoryError):rejected+=1
    assert rejected==3
    return {'schema':'dg-certstop-03-fixture-v1','mode':'random_weight_cpu_reference','seed':seed,'cases':results,'depth_branches':45,'logit_comparisons':sum(r['generated_tokens']*len(DEPTHS) for r in results)+18,'forced_divergence_pass':True,'promotion_checks':promotion_visits,'promotion_max_error':max(promotion_errors+post_promotion_errors),'post_promotion_decode_checks':len(post_promotion_errors),'negative_controls':rejected,'max_logit_abs_error':max(r['max_logit_abs_error'] for c in results for r in c['rows']),'checkpoint_run':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=fixture(load_engine(a.engine));
    with a.out.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps({k:v for k,v in r.items() if k!='cases'},indent=2))
