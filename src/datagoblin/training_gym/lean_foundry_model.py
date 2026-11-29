"""CPU-first recurrent proof-action transformer tournament and novel architectures.

Real PyTorch optimization on reviewed LCGrt / Mathlib / BPD-LG-02 / checked
candidate rows. Supports:
  - The 9 canonical tournament arms (flat, tied, untied, reread, coprime,
    value_aux, shuffled_aux, answer_rlt, answer_damp),
  - 8 independently implemented novel architectures (typed_workspace,
    dual_clock_hrm, plastic_memory, bpd_aux, cont_sufficient, learned_halt,
    hier_trm_ldt, adaptive_alloc),
  - Nonrecurrent bag-of-tokens MLP baseline (mlp_bag).

Records unique parameters, executed block visits, lexical positions, estimated
FLOPs, RAM (RSS MB), wall time, conditional ranking regret, candidate-pool
coverage, and correct-to-wrong transitions across recurrent visits.
No Fable outputs enter the learner.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .lean_foundry_corpus import SCHEMA, check_file, digest, read, rows, sha_file, write

CANONICAL_NINE_ARMS = [
    "flat",
    "tied",
    "untied",
    "reread",
    "coprime",
    "value_aux",
    "shuffled_aux",
    "answer_rlt",
    "answer_damp",
]

NOVEL_ARCHITECTURE_ARMS = [
    "typed_workspace",
    "dual_clock_hrm",
    "plastic_memory",
    "bpd_aux",
    "cont_sufficient",
    "learned_halt",
    "hier_trm_ldt",
    "adaptive_alloc",
]

RECIPES = {
    # Nine canonical tournament arms
    "flat": {"loops": 1, "untied": False, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0, "arch": "slot"},
    "tied": {"loops": 4, "untied": False, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0, "arch": "slot"},
    "untied": {"loops": 4, "untied": True, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0, "arch": "slot"},
    "reread": {"loops": 4, "untied": False, "reread": True, "mixed": False, "feedback": "direct", "aux": 0.0, "arch": "slot"},
    "coprime": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.0, "arch": "slot"},
    "value_aux": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.25, "arch": "slot"},
    "shuffled_aux": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.25, "arch": "slot"},
    "answer_rlt": {"loops": 4, "untied": False, "reread": True, "mixed": False, "feedback": "rlt", "aux": 0.0, "arch": "slot"},
    "answer_damp": {"loops": 4, "untied": False, "reread": True, "mixed": False, "feedback": "damp", "aux": 0.0, "arch": "slot"},
    # Strong nonrecurrent neural baseline
    "mlp_bag": {"loops": 1, "untied": False, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0, "arch": "mlp_bag"},
    # Eight novel independently implemented architectures
    "typed_workspace": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.0, "arch": "typed_workspace"},
    "dual_clock_hrm": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.0, "arch": "dual_clock_hrm", "inner_loops": 2},
    "plastic_memory": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.0, "arch": "plastic_memory"},
    "bpd_aux": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.25, "arch": "bpd_aux"},
    "cont_sufficient": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.20, "arch": "cont_sufficient"},
    "learned_halt": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.15, "arch": "learned_halt"},
    "hier_trm_ldt": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.0, "arch": "hier_trm_ldt"},
    "adaptive_alloc": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.15, "arch": "adaptive_alloc"},
}

VOCAB = 8192
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def current_rss_mb() -> float:
    """Measure current process working set / RSS in MiB without extra dependencies."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            return 0.0
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return 0.0


def encode(text):
    """Deterministic hashed lexical tokens, zero reserved for padding.

    Hash collisions are possible; this is an explicit compact pilot tokenizer,
    not Aleph's tokenizer or a claim of matching its token budgets.
    """
    return [1 + int.from_bytes(hashlib.blake2s(t.encode(), digest_size=4).digest(), "big") % (VOCAB - 1)
            for t in TOKEN.findall(text)]


def admit_row(row, max_tokens, max_actions):
    if len(row["candidates"]) != len(row["targets"]) or not row["candidates"]:
        raise ValueError("candidate/label shape")
    if any(x not in (0, 1) for x in row["targets"]):
        raise ValueError("unknown labels must stay outside the target set")
    ids = encode("STATEMENT " + row["statement"] + " GOAL " + row["goal"])
    tactics = [encode(c) for c in row["candidates"]]
    if (not ids or len(ids) > max_tokens or len(tactics) > max_actions
            or any(not t or len(t) > 24 for t in tactics)):
        return None
    return {"ids": ids, "tactics": tactics, "labels": row["targets"],
            "cost": row["remaining_costs"], "id": row["example_id"],
            "lineage": row["lineage"], "source": row["source"], "family": row["family"],
            "objective": row["objective"], "depth": row["depth"]}


def load_pack(pack, split, max_examples, max_tokens, max_actions, seed):
    m = read(pack / "manifest.json")
    if m.get("teacher_data_included") is not False or not m.get("training_ready"):
        raise PermissionError("unadmitted corpus")
    f = m["files"][split]
    path = check_file(pack, f["path"], f["sha256"])
    result = []
    counts = {"total": 0, "oversize": 0, "no_positive": 0, "retained": 0}
    rng = random.Random(seed)
    # Bounded uniform reservoir over admitted rows. Never silently clip a goal.
    for row in rows(path):
        counts["total"] += 1
        if row["split"] != split:
            raise ValueError("split drift")
        x = admit_row(row, max_tokens, max_actions)
        if x is None:
            counts["oversize"] += 1
            continue
        if not any(x["labels"]):
            counts["no_positive"] += 1
        counts["retained"] += 1
        if len(result) < max_examples:
            result.append(x)
        else:
            j = rng.randrange(counts["retained"])
            if j < max_examples:
                result[j] = x
    counts["sampled"] = len(result)
    return result, counts


def batch(items, device="cpu"):
    b = len(items)
    n = max(len(x["ids"]) for x in items)
    a = max(len(x["tactics"]) for x in items)
    t = max(len(y) for x in items for y in x["tactics"])
    src = torch.zeros((b, n), dtype=torch.long)
    cand = torch.zeros((b, a, t), dtype=torch.long)
    mask = torch.zeros((b, a), dtype=torch.bool)
    y = torch.zeros((b, a))
    cost = torch.zeros((b, a))
    known = torch.zeros((b, a), dtype=torch.bool)
    for i, x in enumerate(items):
        src[i, :len(x["ids"])] = torch.tensor(x["ids"])
        for j, tac in enumerate(x["tactics"]):
            cand[i, j, :len(tac)] = torch.tensor(tac)
            mask[i, j] = True
            y[i, j] = x["labels"][j]
            if x["cost"][j] is not None:
                cost[i, j] = math.log1p(x["cost"][j])
                known[i, j] = True
    return tuple(z.to(device) for z in (src, cand, mask, y, cost, known))


def estimate_step_flops(recipe: dict, b: int, n: int, a: int, width: int, slots: int, loops: int) -> int:
    """Analytic forward+backward FLOP estimate (~3x forward MACs*2) for matched resource accounting."""
    arch = recipe.get("arch", "slot")
    d = width
    s = slots
    if arch == "mlp_bag":
        fwd = b * (2 * n * d + 4 * d * d + 2 * a * d)
        return int(3 * fwd)
    # Input cross-attention: slots attend to n source tokens
    fwd_input = b * (2 * s * d * d + 4 * n * d * d + 4 * s * n * d)
    # Per block visit: self-attn on s slots + FFN (d -> 2d -> d) + optional reread cross-attn
    per_visit = b * (8 * s * d * d + 4 * s * s * d + 8 * s * d * d)
    if recipe.get("reread"):
        per_visit += b * (2 * s * d * d + 4 * n * d * d + 4 * s * n * d)
    if arch == "dual_clock_hrm":
        per_visit *= (1 + int(recipe.get("inner_loops", 2)))
    elif arch == "plastic_memory":
        # Fast-weight outer product + matrix-vector read per visit
        per_visit += b * (4 * s * d * d + 2 * d * d)
    elif arch == "hier_trm_ldt":
        per_visit += b * (6 * d * d)
    elif arch == "cont_sufficient":
        per_visit += b * (4 * s * d * (d // 2))
    fwd_head = b * (2 * d * d + 2 * a * d + 4 * a * d * d)
    return int(3 * (fwd_input + loops * per_visit + fwd_head))


class SlotBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.n3 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, z, context, padding, reread):
        u = self.n1(z)
        z = z + self.self_attention(u, u, u, need_weights=False)[0]
        if reread:
            z = z + self.cross_attention(self.n2(z), context, context,
                                         key_padding_mask=padding, need_weights=False)[0]
        return z + self.ff(self.n3(z))


class ProofTransformer(nn.Module):
    """Unified proof-action transformer supporting canonical slot arms and 8 novel architectures."""

    def __init__(self, recipe, width=64, slots=8, max_tokens=768):
        super().__init__()
        self.recipe = dict(recipe)
        self.arch = self.recipe.get("arch", "slot")
        self.width = width
        self.num_slots = slots
        self.embedding = nn.Embedding(VOCAB, width, padding_idx=0)
        self.pos = nn.Embedding(max_tokens, width)
        self.slots = nn.Parameter(torch.randn(slots, width) * 0.02)
        self.input_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        n_blocks = recipe["loops"] if recipe.get("untied") else 1
        self.blocks = nn.ModuleList([SlotBlock(width, 4) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(width)
        self.action = nn.Linear(width, width)
        self.cost = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        self.closure = nn.Linear(width, 1)

        # Optional architecture-specific modules (kept lightweight & CPU-friendly)
        if self.arch == "mlp_bag":
            self.bag_mlp = nn.Sequential(
                nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width), nn.LayerNorm(width)
            )
        elif self.arch == "typed_workspace":
            # 8 explicit semantic workspace roles: GOAL, CONTEXT, RULE, FRONTIER, PLAN, VALUE, MEMORY, HALT
            self.role_embed = nn.Embedding(max(8, slots), width)
            self.role_gate = nn.Linear(width, 1)
        elif self.arch == "dual_clock_hrm":
            # Fast algorithm workspace block + slow answer state integrator
            self.algo_block = SlotBlock(width, 4)
            self.answer_gate = nn.Sequential(nn.Linear(width * 2, width), nn.Sigmoid())
        elif self.arch == "plastic_memory":
            # DRAM-resident fast-weight Hebbian / delta-rule associative memory M in R^{d x d}
            self.mem_key = nn.Linear(width, width, bias=False)
            self.mem_val = nn.Linear(width, width, bias=False)
            self.mem_query = nn.Linear(width, width, bias=False)
            self.mem_out = nn.Linear(width, width)
            self.mem_eta = nn.Parameter(torch.tensor(0.15))
            self.mem_decay = nn.Parameter(torch.tensor(0.85))
        elif self.arch == "bpd_aux":
            # Structural factorization bottleneck for BPD-guided orthogonality + dependency prediction
            self.bpd_proj = nn.Linear(width, width)
        elif self.arch == "cont_sufficient":
            # Low-rank continuation-sufficient bottleneck (GW-04 Theorems A-C)
            rank = max(8, width // 2)
            self.cs_down = nn.Linear(width, rank)
            self.cs_up = nn.Linear(rank, width)
            self.cs_prov_gate = nn.Linear(width, width)
        elif self.arch == "learned_halt":
            # ACT / expected proof-progress halting gate
            self.halt_head = nn.Linear(width, 1)
        elif self.arch == "hier_trm_ldt":
            # Coarse LDT tactical controller modulating fine tied TRM via FiLM (gamma, beta)
            self.ldt_gru = nn.GRUCell(width, width)
            self.ldt_film = nn.Linear(width, width * 2)
        elif self.arch == "adaptive_alloc":
            # Epistemic value-of-computation gate balancing recurrent refinement vs symbolic search
            self.voc_gate = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 1))

        self._last_aux_stats: dict[str, torch.Tensor] = {}

    def _encode_candidates(self, candidates):
        emb = self.embedding(candidates)
        valid = (candidates != 0).unsqueeze(-1)
        return (emb * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1)

    def forward(self, src, candidates, mask, loops):
        self._last_aux_stats = {}
        b, n = src.shape
        c = self._encode_candidates(candidates)

        if self.arch == "mlp_bag":
            emb = self.embedding(src)
            valid = (src != 0).unsqueeze(-1)
            pooled = (emb * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
            h = self.bag_mlp(pooled)
            scores = (self.action(h)[:, None, :] * c).sum(dim=-1) / math.sqrt(self.width)
            scores = scores.masked_fill(~mask, -1e4)
            costs = self.cost(torch.cat((h[:, None, :].expand_as(c), c), dim=-1)).squeeze(-1)
            return scores, costs, self.closure(h).squeeze(-1)

        ctx = self.embedding(src) + self.pos(torch.arange(n, device=src.device))[None, :, :]
        pad = src == 0
        z = self.slots[None, :, :].expand(b, -1, -1)
        if self.arch == "typed_workspace":
            role_ids = torch.arange(self.num_slots, device=src.device)
            z = z + self.role_embed(role_ids)[None, :, :]
        z = z + self.input_attention(z, ctx, ctx, key_padding_mask=pad, need_weights=False)[0]

        if self.arch == "dual_clock_hrm":
            z_algo = z
            z_ans = z.clone()
            inner = int(self.recipe.get("inner_loops", 2))
            for k in range(loops):
                for _ in range(inner):
                    z_algo = self.algo_block(z_algo, ctx, pad, self.recipe["reread"])
                proposal = self.blocks[0](z_ans + 0.5 * z_algo, ctx, pad, self.recipe["reread"])
                gate = self.answer_gate(torch.cat((z_ans, proposal), dim=-1))
                z_ans = z_ans + gate * (proposal - z_ans)
            h = self.norm(z_ans).mean(dim=1)

        elif self.arch == "plastic_memory":
            # Initialize per-example DRAM-resident fast weight matrix M from source context
            M = torch.zeros((b, self.width, self.width), device=src.device, dtype=z.dtype)
            eta = torch.sigmoid(self.mem_eta) * 0.5
            decay = torch.sigmoid(self.mem_decay)
            # Prime fast memory from slot-projected source summary
            k0 = F.normalize(self.mem_key(z), dim=-1)
            v0 = self.mem_val(z)
            M = decay * M + eta * torch.bmm(k0.transpose(1, 2), v0) / max(1, self.num_slots)
            for k in range(loops):
                proposal = self.blocks[0](z, ctx, pad, self.recipe["reread"])
                q = F.normalize(self.mem_query(proposal), dim=-1)
                mem_read = torch.bmm(q, M)
                z = proposal + self.mem_out(mem_read)
                # Delta-rule update: write prediction error back into fast weight matrix M
                kk = F.normalize(self.mem_key(z), dim=-1)
                vv = self.mem_val(z) - torch.bmm(kk, M)
                M = decay * M + eta * torch.bmm(kk.transpose(1, 2), vv) / max(1, self.num_slots)
            self._last_aux_stats["plastic_mem_norm"] = M.norm(dim=(1, 2)).mean()
            h = self.norm(z).mean(dim=1)

        elif self.arch == "learned_halt":
            rem = torch.ones((b, 1), device=src.device, dtype=z.dtype)
            h_acc = torch.zeros((b, self.width), device=src.device, dtype=z.dtype)
            expected_steps = torch.zeros((b,), device=src.device, dtype=z.dtype)
            for k in range(loops):
                z = self.blocks[0](z, ctx, pad, self.recipe["reread"])
                hk = self.norm(z).mean(dim=1)
                if k == loops - 1:
                    p_halt = rem
                else:
                    p_halt = rem * torch.sigmoid(self.halt_head(hk))
                h_acc = h_acc + p_halt * hk
                expected_steps = expected_steps + p_halt.squeeze(-1) * float(k + 1)
                rem = (rem - p_halt).clamp_min(0.0)
            self._last_aux_stats["expected_halt_steps"] = expected_steps.mean()
            h = h_acc

        elif self.arch == "hier_trm_ldt":
            ctrl = self.norm(z).mean(dim=1)
            for k in range(loops):
                ctrl = self.ldt_gru(self.norm(z).mean(dim=1), ctrl)
                film = self.ldt_film(ctrl)
                gamma, beta = film.chunk(2, dim=-1)
                z_mod = z * (1.0 + 0.25 * torch.tanh(gamma)[:, None, :]) + 0.25 * beta[:, None, :]
                z = self.blocks[0](z_mod, ctx, pad, self.recipe["reread"])
            h = self.norm(z).mean(dim=1)

        elif self.arch == "adaptive_alloc":
            voc_probs = []
            h_prev = self.norm(z).mean(dim=1)
            for k in range(loops):
                proposal = self.blocks[0](z, ctx, pad, self.recipe["reread"])
                alpha = torch.sigmoid(self.voc_gate(h_prev))  # probability of spending extra refinement visit
                voc_probs.append(alpha.squeeze(-1))
                z = z + alpha[:, :, None] * (proposal - z)
                h_prev = self.norm(z).mean(dim=1)
            self._last_aux_stats["mean_voc_alloc"] = torch.stack(voc_probs, dim=0).mean()
            h = h_prev

        else:
            for k in range(loops):
                index = min(k, len(self.blocks) - 1) if self.recipe["untied"] else 0
                proposal = self.blocks[index](z, ctx, pad, self.recipe["reread"])
                mode = self.recipe["feedback"]
                eta = 1.0
                if mode == "rlt":
                    eta = 1.0 / (loops - k)
                elif mode == "damp" and k < loops - 1:
                    eta = sum(1.0 / (loops - j) for j in range(loops - 1)) / (loops - 1)
                z = z + eta * (proposal - z)
                if self.arch == "cont_sufficient":
                    # Continuation-sufficient bottleneck + provenance-preserving residual gate
                    compressed = self.cs_up(F.gelu(self.cs_down(z)))
                    pgate = torch.sigmoid(self.cs_prov_gate(z))
                    z = pgate * compressed + (1.0 - pgate) * z

            if self.arch == "typed_workspace":
                zn = self.norm(z)
                w = F.softmax(self.role_gate(zn), dim=1)
                h = (w * zn).sum(dim=1)
            else:
                zn = self.norm(z)
                if self.arch == "bpd_aux":
                    zp = F.normalize(self.bpd_proj(zn), dim=-1)
                    gram = torch.bmm(zp, zp.transpose(1, 2))
                    eye = torch.eye(self.num_slots, device=src.device)[None, :, :]
                    self._last_aux_stats["bpd_ortho"] = ((gram - eye) ** 2).mean()
                h = zn.mean(dim=1)

        scores = (self.action(h)[:, None, :] * c).sum(dim=-1) / math.sqrt(self.width)
        scores = scores.masked_fill(~mask, -1e4)
        costs = self.cost(torch.cat((h[:, None, :].expand_as(c), c), dim=-1)).squeeze(-1)
        return scores, costs, self.closure(h).squeeze(-1)


def losses(model, data, loops, arm):
    src, cand, mask, y, cost, known = data
    logits, pred, closure = model(src, cand, mask, loops)
    has = (y * mask).sum(dim=1) > 0
    logp = F.log_softmax(logits, dim=-1)
    positive = logp.masked_fill(~(y.bool() & mask), -1e4)
    rank = -torch.logsumexp(positive, dim=-1)
    rank = (rank * has).sum() / has.sum().clamp_min(1)
    # All-negative menus teach abstention/pool-miss separately, not false positives.
    avail = F.binary_cross_entropy_with_logits(closure, has.float())
    loss = rank + 0.25 * avail

    if arm in {"value_aux", "shuffled_aux", "bpd_aux", "cont_sufficient"}:
        target = cost
        kmask = known & mask
        if arm == "shuffled_aux":
            # Roll known targets only, within batch; no target leaks across splits.
            flat = cost[kmask]
            target = cost.clone()
            if len(flat) > 1:
                target[kmask] = torch.roll(flat, 1)
        if kmask.any():
            aux = ((pred - target) ** 2 * kmask).sum() / kmask.sum().clamp_min(1)
            loss = loss + model.recipe["aux"] * aux

    if arm == "bpd_aux" and "bpd_ortho" in model._last_aux_stats:
        loss = loss + 0.05 * model._last_aux_stats["bpd_ortho"]
    elif arm == "cont_sufficient":
        # Margin-preserving continuation sufficiency regularizer between best and worst candidates
        if mask.sum(dim=1).min() >= 2:
            pos_logits = logits.masked_fill(~(y.bool() & mask), -1e4).max(dim=-1).values
            neg_mask = (~y.bool()) & mask
            has_both = has & neg_mask.any(dim=-1)
            if has_both.any():
                neg_logits = logits.masked_fill(~neg_mask, -1e4).max(dim=-1).values
                margin = F.relu(1.0 - (pos_logits - neg_logits))
                loss = loss + 0.15 * (margin * has_both).sum() / has_both.sum().clamp_min(1)
    elif arm == "learned_halt" and "expected_halt_steps" in model._last_aux_stats:
        # Gentle ponder cost encouraging early halting only when proof progress saturates
        loss = loss + 0.02 * model._last_aux_stats["expected_halt_steps"]
    elif arm == "adaptive_alloc" and "mean_voc_alloc" in model._last_aux_stats:
        loss = loss + 0.02 * model._last_aux_stats["mean_voc_alloc"]

    return loss


@torch.no_grad()
def evaluate(model, items, loops, batch_size=16):
    model.eval()
    correct = positive_menus = misses = abstain_correct = 0
    regret_sum = 0.0
    regret_count = 0
    root_hits = {}
    source_hits = {}
    family_hits = {}
    depth_hits = {}
    per_item_hit = []

    for i in range(0, len(items), batch_size):
        subset = items[i:i + batch_size]
        src, cand, mask, y, cost, known = batch(subset)
        logits, _, closure = model(src, cand, mask, loops)
        best = logits.argmax(-1)
        for j, x in enumerate(subset):
            has = bool(y[j].any())
            chosen_idx = int(best[j])
            hit = bool(y[j, chosen_idx]) if has else False
            per_item_hit.append((has, hit))
            positive_menus += has
            correct += hit
            misses += not has
            abstain_correct += bool(closure[j] >= 0) == has
            root_hits.setdefault(x["lineage"], []).append(int(hit))
            source_hits.setdefault(x["source"], []).append(int(hit))
            family_hits.setdefault(str(x.get("family") or "unknown"), []).append(int(hit))
            if x.get("depth") is not None:
                depth_hits.setdefault(str(x["depth"]), []).append(int(hit))
            # Conditional ranking regret in exact remaining steps when costs are known
            costs_row = x["cost"]
            known_costs = [c for c in costs_row if c is not None]
            if has and known_costs:
                opt_cost = min(known_costs)
                chosen_cost = costs_row[chosen_idx]
                if chosen_cost is not None:
                    regret_sum += float(chosen_cost - opt_cost)
                    regret_count += 1
                else:
                    # Dead-end tactic penalty: max known cost + 1
                    regret_sum += float((max(known_costs) + 1) - opt_cost)
                    regret_count += 1

    n = len(items)
    res = {
        "rows": n,
        "positive_menus": positive_menus,
        "pool_misses": misses,
        "candidate_pool_coverage": positive_menus / n if n else None,
        "top1_all": correct / n if n else None,
        "top1_given_positive": correct / positive_menus if positive_menus else None,
        "conditional_ranking_regret": regret_sum / regret_count if regret_count else None,
        "regret_rows": regret_count,
        "pool_availability_accuracy": abstain_correct / n if n else None,
        "root_macro_top1": sum(sum(v) / len(v) for v in root_hits.values()) / len(root_hits) if root_hits else None,
        "independent_lineages": len(root_hits),
        "by_source": {k: {"rows": len(v), "top1_all": sum(v) / len(v)} for k, v in source_hits.items()},
        "by_family": {k: {"rows": len(v), "top1_all": sum(v) / len(v)} for k, v in sorted(family_hits.items())},
        "by_depth": {k: {"rows": len(v), "top1_all": sum(v) / len(v)} for k, v in sorted(depth_hits.items())},
    }
    return res, per_item_hit


def compute_visit_transitions(hits_by_depth: dict[int, list[tuple[bool, bool]]]) -> dict[str, dict]:
    """Measure correct-to-wrong and wrong-to-correct transitions across consecutive recurrent depths."""
    depths = sorted(hits_by_depth)
    transitions = {}
    for d1, d2 in zip(depths, depths[1:]):
        h1 = hits_by_depth[d1]
        h2 = hits_by_depth[d2]
        c2w = w2c = sc = sw = pos = 0
        for (has1, ok1), (has2, ok2) in zip(h1, h2):
            if not has1:
                continue
            pos += 1
            if ok1 and not ok2:
                c2w += 1
            elif (not ok1) and ok2:
                w2c += 1
            elif ok1 and ok2:
                sc += 1
            else:
                sw += 1
        transitions[f"{d1}->{d2}"] = {
            "positive_rows": pos,
            "correct_to_wrong": c2w,
            "wrong_to_correct": w2c,
            "stay_correct": sc,
            "stay_wrong": sw,
            "c2w_rate": c2w / pos if pos else None,
            "w2c_rate": w2c / pos if pos else None,
            "net_gain_rate": (w2c - c2w) / pos if pos else None,
        }
    return transitions


def train_tournament(pack: Path, out: Path, *, arms, seeds, steps=160, batch_size=8,
                     width=64, slots=8, max_tokens=768, max_actions=96,
                     train_cap=4096, eval_cap=512, wall_seconds=900):
    if (not 1 <= steps <= 2000 or not 1 <= batch_size <= 32 or width not in {32, 64, 96, 128}
            or not 1 <= slots <= 16 or not 32 <= max_tokens <= 2048 or not 2 <= max_actions <= 256
            or not 1 <= train_cap <= 20000 or not 1 <= eval_cap <= 4096 or not 1 <= wall_seconds <= 7200):
        raise ValueError("bounded pilot resource envelope exceeded")
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= RECIPES.keys():
        raise ValueError("invalid arm list")
    if not seeds or len(seeds) > 8 or len(set(seeds)) != len(seeds):
        raise ValueError("bounded distinct seeds required")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    train, train_counts = load_pack(pack, "train", train_cap, max_tokens, max_actions, 137)
    m = read(pack / "manifest.json")
    # Only public development used for actor-facing research. Never open test splits here.
    if "development" not in m["files"]:
        raise ValueError("independent development split required")
    dev, dev_counts = load_pack(pack, "development", eval_cap, max_tokens, max_actions, 271)
    if not train or not dev or not any(any(r["labels"]) for r in train):
        raise ValueError("insufficient admitted examples")
    if {r["lineage"] for r in train} & {r["lineage"] for r in dev}:
        raise ValueError("lineage leakage")
    protocol = {"schema": SCHEMA, "pack_manifest_sha256": sha_file(pack / "manifest.json"),
                "arms": arms, "seeds": seeds, "steps": steps, "batch_size": batch_size,
                "width": width, "slots": slots, "max_tokens": max_tokens, "max_actions": max_actions,
                "train_counts": train_counts, "development_counts": dev_counts,
                "train_sample_sha256": digest([x["id"] for x in train]),
                "dev_sample_sha256": digest([x["id"] for x in dev]),
                "scope": "offline candidate ranking; no live proof closure, no production promotion"}
    write(out / "protocol.json", protocol)
    deadline = time.monotonic() + wall_seconds
    results = []
    for seed in seeds:
        schedule = random.Random(seed)
        indices = [[schedule.randrange(len(train)) for _ in range(batch_size)] for _ in range(steps)]
        # Exact common visit schedule within the mixed-depth arms, independent of arm order.
        # The cycle {3,4,5} averages 4; record actual visits and token counts.
        depths = [3 + i % 3 for i in range(steps)]
        for arm in arms:
            if time.monotonic() >= deadline:
                break
            torch.manual_seed(seed)
            recipe = RECIPES[arm]
            model = ProofTransformer(recipe, width, slots, max_tokens)
            # All common named weights originate from the same tied initialization.
            torch.manual_seed(seed)
            anchor = ProofTransformer(RECIPES["tied"], width, slots, max_tokens)
            base = anchor.state_dict()
            state = model.state_dict()
            for k in state:
                alias = re.sub(r"^blocks\.\d+\.", "blocks.0.", k)
                if alias in base and base[alias].shape == state[k].shape:
                    state[k] = base[alias].detach().clone()
            model.load_state_dict(state)
            del anchor, base, state
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
            model.train()
            start = time.monotonic()
            peak_rss = current_rss_mb()
            done = visits = positions = est_flops = 0
            history = []
            for step, idx in enumerate(indices):
                if time.monotonic() >= deadline:
                    break
                subset = [train[j] for j in idx]
                loops = depths[step] if recipe["mixed"] else recipe["loops"]
                d = batch(subset)
                loss = losses(model, d, loops, arm)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                done += 1
                visits += loops * len(subset)
                positions += sum(len(x["ids"]) + sum(len(t) for t in x["tactics"]) for x in subset)
                est_flops += estimate_step_flops(
                    recipe, d[0].shape[0], d[0].shape[1], d[1].shape[1], width, slots, loops
                )
                if done == 1 or done % 40 == 0 or done == steps:
                    rss_now = current_rss_mb()
                    if rss_now > peak_rss:
                        peak_rss = rss_now
                    history.append({
                        "step": done,
                        "loss": float(loss.detach()),
                        "lexical_positions_cum": positions,
                    })
            curves = {}
            hits_by_depth = {}
            if done == steps:
                for depth in (1, 2, 3, 4, 5, 6, 8):
                    if time.monotonic() >= deadline:
                        break
                    ev, hit_list = evaluate(model, dev, depth, batch_size)
                    curves[str(depth)] = ev
                    hits_by_depth[depth] = hit_list
            transitions = compute_visit_transitions(hits_by_depth) if len(hits_by_depth) == 7 else {}
            d4_top1 = (curves.get("4") or {}).get("top1_all")
            eff_per_100k = (d4_top1 / (positions / 100_000.0)) if (d4_top1 is not None and positions > 0) else None
            result = {
                "arm": arm,
                "seed": seed,
                "recipe": recipe,
                "unique_parameters": sum(p.numel() for p in model.parameters()),
                "updates_completed": done,
                "updates_requested": steps,
                "visit_examples": visits,
                "lexical_input_positions": positions,
                "estimated_train_flops": est_flops,
                "peak_rss_mb": peak_rss,
                "wall_seconds": round(time.monotonic() - start, 3),
                "learning_efficiency_top1_per_100k_pos": round(eff_per_100k, 6) if eff_per_100k is not None else None,
                "loss_history": history,
                "depth_curve": curves,
                "visit_transitions": transitions,
                "status": "completed" if done == steps and len(curves) == 7 else "censored",
                "scope": "public development; untied repeats its last block beyond 4, a declared extrapolation control",
            }
            write(out / f"{arm}-{seed}.json", result)
            results.append(result)
            if result["status"] == "completed":
                torch.save({"state_dict": model.state_dict(), "protocol_sha256": digest(protocol),
                            "recipe": recipe, "arm": arm, "seed": seed}, out / f"{arm}-{seed}.pt")
            del model, opt
    report = {"schema": SCHEMA, "protocol_sha256": digest(protocol), "results": results,
              "planned_cells": len(arms) * len(seeds), "completed_cells": sum(r["status"] == "completed" for r in results),
              "teacher_data_included": False,
              "scope": "matched examples/updates; report actual visits, parameters, FLOPs, RAM and wall time separately; no kernel closure or empirical FLOP parity claimed"}
    write(out / "report.json", report)
    return report
