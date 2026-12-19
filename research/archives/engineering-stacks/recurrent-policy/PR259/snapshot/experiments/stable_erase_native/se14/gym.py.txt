"""SE14 associative-memory qualification. CPU-only; no checkpoint downloads."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

ARMS = (("input_only", 64), ("state_gate", 64), ("regularized", 64), ("asym_stress", 64), ("equal_byte", 128))
N_KEYS, V, OLD = 64, 16, 12
ALEPH_SHA = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def synthetic_bank(width: int = 128) -> np.ndarray:
    rng = np.random.default_rng(271421)
    base = rng.normal(size=(16, N_KEYS, width)).astype(np.float32)
    return np.stack([base + rng.normal(0, noise, base.shape).astype(np.float32) for noise in (.55, .3, .15, 0)], 1)


class Cell(nn.Module):
    def __init__(self, width: int, rank: int, arm: str):
        super().__init__()
        self.arm = arm
        self.key = nn.Linear(width, rank, bias=False)
        self.base = nn.Linear(width, 1)
        self.norm_weights = nn.Parameter(torch.tensor([0.2, -0.2]))
        self.register_buffer("offsets", torch.linspace(-1.5, 1.5, rank))
        nn.init.zeros_(self.base.weight)
        nn.init.constant_(self.base.bias, 1.0)

    def keys(self, x):
        return F.normalize(self.key(x), dim=-1, eps=1e-8)

    def update(self, state, k, base, value):
        read = torch.einsum("br,brv->bv", k, state)
        residual = value - read
        norms = torch.stack((read.norm(dim=-1), residual.norm(dim=-1)), -1)
        u = self.norm_weights if self.arm != "input_only" else self.norm_weights * 0
        logit = base + (norms * u).sum(-1, keepdim=True)
        if self.arm == "asym_stress":
            b = torch.sigmoid(logit + self.offsets)
            c = (b * k.square()).sum(-1, keepdim=True)
            erase = torch.einsum("br,brv->bv", b * k, state)
            return state + k.unsqueeze(-1) * (c * value - erase).unsqueeze(1), state.new_zeros(())
        c = torch.sigmoid(logit)
        # Conservative read-block bound, for unit keys in exact arithmetic.
        upper = 1 - c.squeeze(-1) + residual.norm(dim=-1) * u.abs().sum() / 4
        penalty = F.relu(upper - 1).square().mean()
        return state + k.unsqueeze(-1) * (c * residual).unsqueeze(1), penalty


def train(bank, rank, arm, steps, seed):
    torch.manual_seed(seed)
    cell = Cell(bank.shape[-1], rank, arm)
    init = digest(b"".join(p.detach().numpy().tobytes() for p in cell.parameters()))
    opt = torch.optim.AdamW(cell.parameters(), lr=0.002)
    rng = np.random.default_rng(seed + 17)
    losses = []
    for _ in range(steps):
        roots = rng.integers(0, 8, 4)
        ids = rng.integers(0, N_KEYS, (4, 12))
        labels = rng.integers(0, V, (4, 12))
        # Last-write-wins target at the last four distinct query keys.
        for i in range(len(ids)):
            if len(set(ids[i])) < 4:
                ids[i, :4] = rng.choice(N_KEYS, 4, replace=False)
        query = np.array([list(dict.fromkeys(row[::-1]))[:4] for row in ids])
        target = np.array([[labels[i, np.where(ids[i] == q)[0][-1]] for q in row] for i, row in enumerate(query)])
        x = bank[roots[:, None], 3, ids]
        qx = bank[roots[:, None], rng.integers(0, 4, (4, 4)), query]
        k, b = cell.keys(x), cell.base(x)
        values = F.one_hot(torch.from_numpy(labels), V).float()
        state = torch.zeros((4, rank, V))
        reg = state.new_zeros(())
        for t in range(12):
            state, pen = cell.update(state, k[:, t], b[:, t], values[:, t])
            reg = reg + pen
        logits = 8 * torch.einsum("bqr,brv->bqv", cell.keys(qx), state)
        loss = F.cross_entropy(logits.flatten(0, 1), torch.from_numpy(target).flatten())
        objective = loss + (0.2 * reg / 12 if arm == "regularized" else 0)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(cell.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite fit")
        losses.append(float(loss.detach()))
    opt_bytes = sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values() if torch.is_tensor(v))
    return cell, dict(init_sha256=init, steps=steps, initial_loss=losses[0], final_loss=losses[-1],
                      parameter_bytes=sum(p.numel() * p.element_size() for p in cell.parameters()),
                      optimizer_bytes=opt_bytes)


# Fixed 4,096-byte record buffer. ID, key, value, two float32 scales, receipt digest.
SLOT = np.dtype([("id", "<i4"), ("key", "i1", (64,)), ("value", "i1", (16,)),
                 ("ks", "<f4"), ("vs", "<f4"), ("receipt", "u1", (32,))], align=False)


def membrane_receipt(before: bytes, payload: bytes, key_id: int) -> bytes:
    """Exercise the repository's membrane with an oracle-verified synthetic payload."""
    from datagoblin.domain.evidence import EvidenceClaim, EvidenceType
    from datagoblin.domain.experiments import LifecycleStatus
    from datagoblin.research.membrane import (
        EvidenceVerification,
        ProposalAction,
        ResearchMembrane,
        ResearchProposal,
    )
    from datagoblin.research.state import ResearchState, TransitionAuthority

    verifier = "se14_exact_payload_verifier"
    ref = f"se14://packed/{digest(payload)}"
    state = ResearchState("se14_packed", LifecycleStatus.DRAFT, (), None, {"buffer": digest(before)})
    claim = EvidenceClaim(EvidenceType.INDEPENDENT_HARNESS, "se14", (ref,), "se14_proposer")
    proposal = ResearchProposal(ProposalAction.PROPOSE_HYPOTHESIS,
                                {"record_id": key_id, "payload_sha256": digest(payload)}, claim)
    proof = EvidenceVerification.issue(state, proposal, evidence_type=EvidenceType.INDEPENDENT_HARNESS,
                                       verifier_id=verifier, artifact_refs=(ref,))
    gate = ResearchMembrane({verifier: frozenset({EvidenceType.INDEPENDENT_HARNESS})})
    decision = gate.apply(state, proposal, verification=proof, authority=TransitionAuthority.ENVIRONMENT)
    if not decision.accepted or not decision.verification_receipt_hash:
        raise RuntimeError("synthetic membrane receipt rejected")
    return bytes.fromhex(decision.verification_receipt_hash)


class PackedCache:
    def __init__(self, use_membrane=False):
        self.use_membrane = use_membrane
        self.buffer = np.zeros(4096, dtype=np.uint8)
        self.records = np.frombuffer(self.buffer, dtype=SLOT, count=4096 // SLOT.itemsize)
        self.records["id"] = -1

    @staticmethod
    def quant(v):
        scale = max(float(np.max(np.abs(v))) / 127, 1e-12)
        return np.clip(np.rint(v / scale), -127, 127).astype(np.int8), scale

    def put(self, key_id, key, proposed, expected):
        # The independent synthetic event oracle must approve the proposed value first.
        if (not 0 <= key_id < 2**31 or np.shape(key) != (64,) or np.shape(proposed) != (16,) or
                not np.isfinite(key).all() or not np.isfinite(proposed).all() or
                not np.array_equal(proposed, expected)):
            return False
        matches = np.flatnonzero(self.records["id"] == key_id)
        free = np.flatnonzero(self.records["id"] == -1)
        slots = matches if len(matches) else free
        if not len(slots):
            return False
        qk, ks = self.quant(key)
        qv, vs = self.quant(proposed)
        i = int(slots[0])
        row = np.zeros(1, dtype=SLOT)
        before = self.buffer.tobytes()
        row["id"], row["key"], row["value"], row["ks"], row["vs"] = key_id, qk, qv, ks, vs
        payload = row.tobytes()[:-32]
        receipt = (membrane_receipt(before, payload, key_id) if self.use_membrane else
                   hashlib.sha256(before + payload).digest())
        row["receipt"] = np.frombuffer(receipt, dtype=np.uint8)
        self.records[i] = row[0]
        return True

    def get(self, key_id):
        hits = self.records[self.records["id"] == key_id]
        return None if not len(hits) else hits[0]["value"].astype(np.float32) * hits[0]["vs"]


def complete_gain(read, residual, c, u):
    """Full fixed-input Jacobian for the sampled unit-key aligned write."""
    y, r = read.astype(np.float64), residual.astype(np.float64)
    ny, nr = np.linalg.norm(y), np.linalg.norm(r)
    if (u[0] != 0 and ny < 1e-10) or (u[1] != 0 and nr < 1e-10):
        return None
    g = np.zeros_like(y)
    if u[0] != 0:
        g += u[0] * y / ny
    if u[1] != 0:
        g -= u[1] * r / nr
    g *= float(c) * (1 - float(c))
    return max(1.0, float(np.linalg.norm((1 - c) * np.eye(V) + np.outer(r, g), ord=2)))


def evaluate(cell, bank, horizons, seed, hybrid=False, use_membrane=False):
    rank = cell.key.out_features
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        keys = cell.keys(bank).numpy()
        if not np.allclose(np.linalg.norm(keys, axis=-1), 1.0, rtol=0.0, atol=1e-5):
            raise RuntimeError("unit-key qualification failed")
        base = cell.base(bank).numpy()[:, 3, :, 0]
    u = cell.norm_weights.detach().numpy() if cell.arm != "input_only" else np.zeros(2)
    offsets = cell.offsets.numpy()
    state = np.zeros((16, rank, V), np.float32)
    oracle = np.full((16, N_KEYS), -1, dtype=np.int64)
    cache = [PackedCache(use_membrane) for _ in range(16)] if hybrid else []
    rows = np.arange(16)
    history = {}
    admitted = rejected = 0
    recent = np.zeros((16, 8), dtype=np.int64)
    for t in range(max(horizons)):
        ids = np.full(16, t) if t < OLD else rng.integers(OLD, N_KEYS, 16)
        labels = rng.integers(0, V, 16)
        oracle[rows, ids] = labels
        recent[:, t % 8] = ids
        k = keys[rows, 3, ids]
        value = np.eye(V, dtype=np.float32)[labels]
        read = np.einsum("br,brv->bv", k, state)
        res = value - read
        logit = base[rows, ids] + u[0] * np.linalg.norm(read, axis=-1) + u[1] * np.linalg.norm(res, axis=-1)
        if cell.arm == "asym_stress":
            b = 1 / (1 + np.exp(-np.clip(logit[:, None] + offsets, -40, 40)))
            c = (b * k * k).sum(-1, keepdims=True)
            erase = np.einsum("br,brv->bv", b * k, state)
            state += k[:, :, None] * (c * value - erase)[:, None, :]
        else:
            c = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
            state += k[:, :, None] * (c[:, None] * res)[:, None, :]
        if hybrid and t < OLD:
            for i in range(16):
                admitted += cache[i].put(t, k[i], value[i], np.eye(V, dtype=np.float32)[oracle[i, t]])
                before = cache[i].buffer.copy()
                rejected += not cache[i].put(t, k[i], np.roll(value[i], 1), value[i])
                assert np.array_equal(before, cache[i].buffer)
        if not np.isfinite(state).all():
            raise RuntimeError(f"nonfinite recurrent state in {cell.arm} at update {t + 1}")
        if t + 1 not in horizons:
            continue
        pred = np.einsum("bpkr,brv->bpkv", keys, state)
        if hybrid:
            for i in range(16):
                for j in range(OLD):
                    v = cache[i].get(j)
                    assert v is not None
                    pred[i, :, j] = v
        actual = pred.argmax(-1)
        margin = np.sort(pred, axis=-1)[..., -1] - np.sort(pred, axis=-1)[..., -2]
        metrics = []
        for cohort, sl in (("fit", slice(0, 8)), ("confirmation", slice(8, 16))):
            old_hits = int((actual[sl, 3, :OLD] == oracle[sl, :OLD]).sum())
            recent_hits = int((np.take_along_axis(actual[sl, 3], recent[sl], -1) ==
                               np.take_along_axis(oracle[sl], recent[sl], -1)).sum())
            finite = bool(np.isfinite(state[sl]).all())
            metrics.append(dict(cohort=cohort, old_correct=old_hits, old_total=8 * OLD,
                                recent_correct=recent_hits, recent_total=64, finite=finite))
        # Calibrate margin using fit roots, then evaluate on held-out roots.
        # Pass 4 features are already extracted: logical exits, no latency claim.
        valid = oracle >= 0
        agree = actual[:, 2] == actual[:, 1]
        wrong = (actual[:, 2] != actual[:, 3]) | (actual[:, 2] != oracle)
        candidates = valid[:8] & agree[:8]
        bad = margin[:8, 2][candidates & wrong[:8]]
        threshold = float(max(0.0, bad.max() + 1e-6)) if bad.size else 0.0
        accept = valid[8:] & agree[8:] & (margin[8:, 2] > threshold)
        gains = ([] if cell.arm == "asym_stress" else
                 [complete_gain(read[i], res[i], c[i], u) for i in range(8, 16)])
        measured = [g for g in gains if g is not None]
        history[str(t + 1)] = dict(metrics=metrics, finite=bool(np.isfinite(state).all()),
                                  complete_jacobian_samples=dict(qualified=len(measured),
                                                                 expansive=sum(g > 1 + 1e-7 for g in measured),
                                                                 max_gain=max(measured, default=None)),
                                  empirical_halt=dict(threshold=threshold, accepted=int(accept.sum()),
                                                      eligible=int(valid[8:].sum()),
                                                      wrong_label=int((accept & (actual[8:, 2] != oracle[8:])).sum()),
                                                      disagree_full=int(
                                                          (accept & (actual[8:, 2] != actual[8:, 3])).sum())))
    return dict(persistent_payload_bytes=rank * V * 4 + (4096 if hybrid else 0),
                oracle_verified_cache_admissions=admitted, corrupted_payload_rejections=rejected,
                horizons=history)


def run(raw, steps, horizons, seed, source, use_membrane=False):
    if raw.ndim != 4 or raw.shape[:3] != (16, 4, N_KEYS) or not np.isfinite(raw).all():
        raise ValueError("expected finite [16 roots, 4 passes, 64 keys, width] feature bank")
    if not horizons or any(h < OLD + 8 for h in horizons) or steps < 1:
        raise ValueError("invalid horizons or training steps")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    bank = torch.from_numpy(raw.astype(np.float32))
    bank = F.normalize(bank, dim=-1) * raw.shape[-1] ** 0.5
    results = {}
    start = time.perf_counter()
    for arm, rank in ARMS:
        cell, fit = train(bank, rank, arm, steps, seed)
        results[arm] = dict(training=fit, evaluation=evaluate(cell, bank, horizons, seed + 999))
        if arm == "state_gate":
            results["hybrid"] = dict(training="shared_state_gate_fit", evaluation=evaluate(cell, bank, horizons,
                                                                                           seed + 999, True,
                                                                                           use_membrane))
    assert len({results[a]["training"]["init_sha256"] for a, r in ARMS if r == 64}) == 1
    assert SLOT.itemsize == 124
    return dict(schema="se14-gym/v1", source=source, bank_sha256=digest(raw.tobytes()), width=raw.shape[-1],
                fit_roots=8, confirmation_roots=8, horizons=horizons, steps=steps, arms=results,
                wall_seconds=time.perf_counter() - start, cache_slot_bytes=SLOT.itemsize,
                cache_slots=4096 // SLOT.itemsize, cache_verifier="exact_synthetic_payload_oracle",
                actual_research_membrane="synthetic verified promotions" if use_membrane else "not exercised",
                actual_aleph_early_exit="not exercised")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path)
    p.add_argument("--feature-receipt", type=Path)
    p.add_argument("--synthetic-width", type=int, default=128)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--horizons", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--membrane", action="store_true")
    a = p.parse_args()
    if a.features:
        with np.load(a.features, allow_pickle=False) as f:
            raw = f["features"]
        source = "external_feature_bank_unqualified"
        if a.feature_receipt:
            receipt = json.loads(a.feature_receipt.read_text(encoding="utf-8"))
            if (receipt.get("schema") != "se14-native-features/v1" or
                    receipt.get("checkpoint_sha256") != ALEPH_SHA or receipt.get("parity_matches") != 4 or
                    receipt.get("features_sha256") != digest(raw.tobytes()) or raw.shape != (16, 4, 64, 2048)):
                raise ValueError("native feature receipt mismatch")
            if not a.membrane:
                raise ValueError("native feature campaign requires --membrane")
            source = "frozen_aleph_features_receipt_checked"
    else:
        raw = synthetic_bank(a.synthetic_width)
        source = "synthetic_public"
    result = run(raw, 20 if a.smoke else a.steps, [64, 256] if a.smoke else a.horizons, 20271, source, a.membrane)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"schema": result["schema"], "source": source, "wall_seconds": result["wall_seconds"],
                      "arms": list(result["arms"])}))


if __name__ == "__main__":
    main()
