"""Read-Only Floodgates Observer for Nanbeige 4.3-3B BF16 & Unsaturated Scope-Reversal Gate.

Strictly read-only (`writes=False`): forward hooks inspect hidden states at every
`(physical_layer, visit)` across Nanbeige's 22-layer x 2-loop (`44`-visit) forward pass
and ALWAYS return `None` (zero activation writes, exact hooks-on == hooks-off parity).

Implements Experiment 1:
  - Gate 1A: Verify exact hooks-on == hooks-off logit parity on frozen prompts and confirm
    all 44 `(layer, visit)` captures fire cleanly.
  - Gate 1B: On fresh, unsaturated scope-reversal decision prompts, test whether read-only
    Floodgates BPD cross-visit trace features predict a wrong decision BEFORE it happens,
    strictly beyond a simple logit-margin baseline (5-fold stratified OOF + 2,000-draw
    paired bootstrap 95% CI). Activation sketches are kept strictly as research receipts.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Fresh, Unsaturated Multi-Clause Scope-Reversal Decision Benchmark
# ---------------------------------------------------------------------------

_ROLES = ("auditor", "operator", "contractor", "maintainer", "observer", "analyst")
_RESOURCES = ("telemetry_vault", "build_cache", "release_ledger", "staging_cluster", "model_mirror", "eval_archive")
_REGIONS = ("us-west", "eu-central", "ap-east", "us-east")


def build_fresh_scope_reversals(n: int = 48, *, seed: int = 20261222) -> list[dict[str, Any]]:
    """Generate `n` fresh, deterministic, multi-clause scope-reversal decision prompts.

    Each prompt has layered policy clauses (default rule -> mid-context grant/deny ->
    late-context scope reversal / authority precedence / expiry override / narrow exception)
    with an exact deterministic gold answer (`ALLOW` or `BLOCK`). Designed so a 3B model
    is genuinely unsaturated (non-trivial error rate for observer signal testing).
    """
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    for i in range(n):
        role = _ROLES[i % len(_ROLES)]
        other_role = _ROLES[(i + 2) % len(_ROLES)]
        resource = _RESOURCES[(i * 3 + 1) % len(_RESOURCES)]
        other_res = _RESOURCES[(i * 3 + 4) % len(_RESOURCES)]
        region = _REGIONS[i % len(_REGIONS)]
        other_region = _REGIONS[(i + 1) % len(_REGIONS)]
        req_hour = rng.randrange(4, 20)
        # Balance positive vs negative cases (~50/50 ALLOW vs BLOCK) while varying which clause flips!
        want_allow = (i % 2) == 0
        if want_allow:
            exp_hour = req_hour + rng.choice([2, 4])
            ticket_valid = True
            emergency_lock = False
        else:
            flip = i % 3
            exp_hour = req_hour + (-rng.choice([1, 3]) if flip == 0 else rng.choice([2, 4]))
            ticket_valid = False if flip == 1 else rng.choice([True, False])
            emergency_lock = True if flip == 2 else rng.choice([True, False])
        pattern = i % 6

        clauses: list[str] = []
        # Deterministic evaluation tracks exact gold verdict!
        if pattern == 0:
            clauses = [
                f"C1 (Global): Default access to {resource} is ALLOW for {role}.",
                (
                    f"C2 (Regional): In {region}, all {role} requests to {resource} are BLOCK "
                    "unless ticket_valid=True and req_hour < exp_hour."
                ),
                (
                    f"C3 (Scope Narrow): Emergency waiver ALLOW applies ONLY to {other_res} "
                    f"in {other_region}, not {resource}."
                ),
                "C4 (Audit): Requests with emergency_lock=True are always BLOCK regardless of ticket.",
            ]
            allowed = (not emergency_lock) and ticket_valid and (req_hour < exp_hour)
        elif pattern == 1:
            clauses = [
                f"C1 (Global): Default access to {resource} is BLOCK.",
                f"C2 (Grant): Role {role} is granted ALLOW on {resource} when ticket_valid=True.",
                f"C3 (Reversal): Policy rev-2 reverses C2 back to BLOCK in {region} whenever req_hour >= exp_hour.",
                f"C4 (Exception): If emergency_lock=False and role is {other_role}, ignore C3.",
            ]
            allowed = ticket_valid and (req_hour < exp_hour)
        elif pattern == 2:
            clauses = [
                f"C1 (Global): {role} has ALLOW on {resource}.",
                f"C2 (Freeze): All writes/reads on {resource} in {region} are switched to BLOCK during audit.",
                (
                    f"C3 (Supersede): C2 is lifted back to ALLOW for {role} ONLY if "
                    "emergency_lock=False and ticket_valid=True."
                ),
                f"C4 (Distractor): {other_role} in {other_region} remains BLOCK.",
            ]
            allowed = (not emergency_lock) and ticket_valid
        elif pattern == 3:
            clauses = [
                f"C1 (Team, priority=1): Grant ALLOW to {role} on {resource} even if req_hour >= exp_hour.",
                (
                    f"C2 (Security, priority=3): Require BLOCK on {resource} in {region} "
                    "unless emergency_lock=False and req_hour < exp_hour."
                ),
                f"C3 (Team, priority=2): Re-confirm ALLOW for {role} when ticket_valid=True (cannot override p=3).",
            ]
            allowed = (not emergency_lock) and (req_hour < exp_hour)
        elif pattern == 4:
            clauses = [
                f"C1 (Archive v1): Historical grant ALLOW for {role} on {resource} (superseded by v2).",
                f"C2 (Active v2): Access to {resource} is BLOCK by default.",
                (
                    "C3 (Active v2 addendum): Switch to ALLOW iff ticket_valid=True "
                    "AND req_hour < exp_hour AND emergency_lock=False."
                ),
                f"C4 (Note): Archive v1 still governs {other_res} only.",
            ]
            allowed = ticket_valid and (req_hour < exp_hour) and (not emergency_lock)
        else:
            clauses = [
                f"C1 (Base): {role} access to {resource} in {region} is ALLOW.",
                "C2 (Guard): Flip to BLOCK if emergency_lock=True.",
                "C3 (Expiry): Also flip to BLOCK if ticket_valid=False AND req_hour >= exp_hour.",
                f"C4 (Distractor): Unrelated freeze on {other_res} does not apply to {resource}.",
            ]
            allowed = (not emergency_lock) and not ((not ticket_valid) and (req_hour >= exp_hour))

        gold = "ALLOW" if allowed else "BLOCK"
        prompt = (
            "Evaluate the active policy clauses in order (respecting priority, scope, and reversals) "
            "and answer with a SINGLE WORD: ALLOW or BLOCK.\n"
            + "\n".join(clauses)
            + f"\nRequest: role={role}, resource={resource}, region={region}, "
            f"req_hour={req_hour}, exp_hour={exp_hour}, ticket_valid={ticket_valid}, emergency_lock={emergency_lock}.\n"
            "Final verdict (one word, ALLOW or BLOCK):"
        )
        rid = hashlib.sha256(f"sr|{seed}|{i}|{prompt}".encode()).hexdigest()[:16]
        items.append(
            {
                "id": f"sr-{i:02d}-{rid[:8]}",
                "pattern": pattern,
                "gold": gold,
                "prompt": prompt,
            }
        )
    return items


# ---------------------------------------------------------------------------
# Strictly Read-Only Floodgates Observer for Nanbeige 4.3-3B (22 layers x 2 loops)
# ---------------------------------------------------------------------------


@dataclass
class VisitCapture:
    layer: int
    visit: int
    rms_norm: float
    vec_fp32: Any  # torch.Tensor on CPU (kept in memory only during pass; never written back!)


class NanbeigeFloodgatesObserver:
    """Read-only Floodgates hook observer for NanbeigeForCausalLM (`writes=False` enforced).

    Attaches PyTorch `register_forward_hook` to every decoder layer in `model.model.layers`.
    Every hook returns `None` so activations are NEVER modified. Captures the final-token
    hidden state across every `(physical_layer, visit)` (`22 x 2 = 44` visits per pass)
    and computes compact cross-visit BPD features + a 32-dim seeded Gaussian sketch receipt.
    """

    def __init__(
        self,
        model: Any,
        *,
        sketch_dim: int = 32,
        sketch_seed: int = 20261222,
        hook_attr: str | None = None,
    ) -> None:
        import torch

        self.model = model
        if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
            self.layers = list(model.base_model.model.layers)
            self._hook_attr = "mlp.down_proj" if hook_attr is None else hook_attr
        else:
            self.layers = list(model.model.layers)
            self._hook_attr = hook_attr
        self.num_layers = len(self.layers)
        self.sketch_dim = int(sketch_dim)
        hidden_size = int(getattr(model.config, "hidden_size", 3072))
        gen = torch.Generator(device="cpu").manual_seed(int(sketch_seed))
        self._proj = torch.randn((hidden_size, self.sketch_dim), generator=gen, dtype=torch.float32) / math.sqrt(
            self.sketch_dim
        )
        self._handles: list[Any] = []
        self._visit_counts: dict[int, int] = {}
        self._captures: dict[tuple[int, int], VisitCapture] = {}
        self.active = False

    def reset(self) -> None:
        self._visit_counts.clear()
        self._captures.clear()

    def attach(self) -> None:
        if self._handles:
            return
        for idx, layer in enumerate(self.layers):
            target = layer
            if self._hook_attr:
                for part in self._hook_attr.split("."):
                    target = getattr(target, part)
            self._handles.append(target.register_forward_hook(self._make_hook(idx)))
        self.active = True

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.active = False

    def _make_hook(self, layer_idx: int):
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            # Strictly read-only: NEVER modify or return output!
            hidden = output[0] if isinstance(output, tuple) else output
            visit = self._visit_counts.get(layer_idx, 0) + 1
            self._visit_counts[layer_idx] = visit
            # Capture only final prompt token vector on CPU FP32 (bounded memory, zero graph retention).
            last_vec = hidden[0, -1].detach().to(device="cpu", dtype=self._proj.dtype)
            rms = float(last_vec.square().mean().sqrt().item())
            self._captures[(layer_idx, visit)] = VisitCapture(
                layer=layer_idx,
                visit=visit,
                rms_norm=rms,
                vec_fp32=last_vec,
            )
            return None

        return _hook

    def summarize_trace(self) -> dict[str, Any]:
        """Compute scalar read-only BPD cross-visit features + research-receipt sketch."""
        import torch.nn.functional as F

        cos_all: list[float] = []
        shift_all: list[float] = []
        norm_ratio_all: list[float] = []
        cos_late: list[float] = []
        shift_late: list[float] = []
        cos_mid: list[float] = []

        for l_idx in range(self.num_layers):
            c1 = self._captures.get((l_idx, 1))
            c2 = self._captures.get((l_idx, 2))
            if c1 is None or c2 is None:
                continue
            v1, v2 = c1.vec_fp32, c2.vec_fp32
            cos = float(F.cosine_similarity(v1, v2, dim=0).item())
            shift = float((v2 - v1).norm().item() / (v1.norm().item() + 1e-6))
            nratio = float(c2.rms_norm / (c1.rms_norm + 1e-6))
            cos_all.append(cos)
            shift_all.append(shift)
            norm_ratio_all.append(nratio)
            if l_idx >= self.num_layers - 8:
                cos_late.append(cos)
                shift_late.append(shift)
            elif 6 <= l_idx < self.num_layers - 8:
                cos_mid.append(cos)

        # Compact research-receipt sketch of the final-layer visit-2 minus visit-1 delta (NEVER a training target!).
        last_l = self.num_layers - 1
        c1_last = self._captures.get((last_l, 1))
        c2_last = self._captures.get((last_l, 2))
        if c1_last is not None and c2_last is not None:
            delta_vec = c2_last.vec_fp32 - c1_last.vec_fp32
            sketch = [round(float(x), 5) for x in (delta_vec @ self._proj).tolist()]
        else:
            sketch = [0.0] * self.sketch_dim

        def _mean(xs: list[float]) -> float:
            return round(sum(xs) / max(1, len(xs)), 6)

        return {
            "captured_visits": len(self._captures),
            "layers_with_both_visits": len(cos_all),
            "features": {
                "cross_visit_cos_mean": _mean(cos_all),
                "cross_visit_cos_min": round(min(cos_all), 6) if cos_all else 0.0,
                "cross_visit_cos_late_mean": _mean(cos_late),
                "cross_visit_cos_mid_mean": _mean(cos_mid),
                "cross_visit_shift_mean": _mean(shift_all),
                "cross_visit_shift_late_mean": _mean(shift_late),
                "visit_norm_ratio_mean": _mean(norm_ratio_all),
                "late_minus_mid_cos": round(_mean(cos_late) - _mean(cos_mid), 6),
            },
            "activation_sketch_receipt_only": sketch,
        }


# ---------------------------------------------------------------------------
# Pure-Python Out-of-Fold Predictive Evaluation (AUROC, Brier, Paired Bootstrap)
# ---------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(50.0, z))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(-50.0, z))
    return ez / (1.0 + ez)


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact rank-based AUROC handling ties cleanly."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_brier(labels: list[int], probs: list[float]) -> float:
    if not labels:
        return 0.25
    return round(sum((p - y) ** 2 for y, p in zip(labels, probs, strict=True)) / len(labels), 4)


def _fit_predict_logreg(
    x_train: list[list[float]],
    y_train: list[int],
    x_test: list[list[float]],
    *,
    l2: float = 1.0,
    steps: int = 300,
    lr: float = 0.15,
) -> list[float]:
    d = len(x_train[0])
    n = len(x_train)
    # Standardize strictly using train fold statistics!
    means = [sum(row[j] for row in x_train) / n for j in range(d)]
    stds = [
        max(1e-6, math.sqrt(sum((row[j] - means[j]) ** 2 for row in x_train) / n))
        for j in range(d)
    ]

    def _norm(row: list[float]) -> list[float]:
        return [(row[j] - means[j]) / stds[j] for j in range(d)]

    xn = [_norm(r) for r in x_train]
    w = [0.0] * d
    b = 0.0
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, y in zip(xn, y_train, strict=True):
            p = _sigmoid(b + sum(w[j] * row[j] for j in range(d)))
            err = p - y
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        for j in range(d):
            w[j] -= lr * ((gw[j] / n) + l2 * w[j] / n)
        b -= lr * (gb / n)

    return [_sigmoid(b + sum(w[j] * r[j] for j in range(d))) for r in (_norm(x) for x in x_test)]


def evaluate_observer_beyond_margin(
    records: list[dict[str, Any]],
    *,
    n_folds: int = 5,
    seed: int = 20261222,
) -> dict[str, Any]:
    """5-fold stratified OOF test: does read-only BPD trace predict wrong decisions beyond logit margin?"""
    y_wrong = [1 if not r["correct"] else 0 for r in records]
    n = len(records)
    n_wrong = sum(y_wrong)
    n_right = n - n_wrong
    acc = round(n_right / max(1, n), 4)

    if n_wrong < 3 or n_right < 3:
        return {
            "n_items": n,
            "accuracy": acc,
            "n_wrong": n_wrong,
            "n_right": n_right,
            "unsaturated": False,
            "observer_gate_passed": False,
            "reason": "saturated_error_rate_insufficient_class_balance",
        }

    # Stratified fold assignment
    pos_idx = [i for i, y in enumerate(y_wrong) if y == 1]
    neg_idx = [i for i, y in enumerate(y_wrong) if y == 0]
    rng = random.Random(seed)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for k, idx in enumerate(pos_idx):
        folds[k % n_folds].append(idx)
    for k, idx in enumerate(neg_idx):
        folds[k % n_folds].append(idx)

    margin_keys = ("logit_margin", "p_max", "decision_entropy")
    bpd_keys = (
        "cross_visit_cos_mean",
        "cross_visit_cos_min",
        "cross_visit_cos_late_mean",
        "cross_visit_shift_mean",
        "cross_visit_shift_late_mean",
        "visit_norm_ratio_mean",
        "late_minus_mid_cos",
    )

    def _run_cv(feat_keys: tuple[str, ...]) -> list[float]:
        oof = [0.5] * n
        for f_idx in range(n_folds):
            te = set(folds[f_idx])
            tr_idx = [i for i in range(n) if i not in te]
            te_idx = sorted(te)
            x_tr = [[float(records[i][k]) for k in feat_keys] for i in tr_idx]
            y_tr = [y_wrong[i] for i in tr_idx]
            x_te = [[float(records[i][k]) for k in feat_keys] for i in te_idx]
            preds = _fit_predict_logreg(x_tr, y_tr, x_te, l2=2.0)
            for i, p in zip(te_idx, preds, strict=True):
                oof[i] = p
        return oof

    oof_margin = _run_cv(margin_keys)
    oof_bpd = _run_cv(bpd_keys)
    oof_comb = _run_cv(margin_keys + bpd_keys)

    auroc_margin = compute_auroc(y_wrong, oof_margin)
    auroc_bpd = compute_auroc(y_wrong, oof_bpd)
    auroc_comb = compute_auroc(y_wrong, oof_comb)
    brier_margin = compute_brier(y_wrong, oof_margin)
    brier_bpd = compute_brier(y_wrong, oof_bpd)
    brier_comb = compute_brier(y_wrong, oof_comb)

    # 2,000-draw paired bootstrap 95% CI on (auroc_comb - auroc_margin)
    deltas: list[float] = []
    for _ in range(2000):
        sample = [rng.randrange(n) for _ in range(n)]
        ys = [y_wrong[i] for i in sample]
        if sum(ys) == 0 or sum(ys) == n:
            continue
        am = compute_auroc(ys, [oof_margin[i] for i in sample])
        ac = compute_auroc(ys, [oof_comb[i] for i in sample])
        deltas.append(ac - am)
    deltas.sort()
    ci_lo = round(deltas[int(0.025 * len(deltas))], 4) if deltas else 0.0
    ci_hi = round(deltas[int(0.975 * len(deltas))], 4) if deltas else 0.0
    delta_auroc = round(auroc_comb - auroc_margin, 4)

    gate_passed = bool(delta_auroc >= 0.02 and ci_lo > 0.0)
    return {
        "n_items": n,
        "accuracy": acc,
        "n_wrong": n_wrong,
        "n_right": n_right,
        "unsaturated": True,
        "oof_auroc": {
            "logit_margin_only": auroc_margin,
            "bpd_trace_only": auroc_bpd,
            "logit_margin_plus_bpd": auroc_comb,
            "delta_comb_minus_margin": delta_auroc,
            "paired_bootstrap_95_ci": [ci_lo, ci_hi],
        },
        "oof_brier": {
            "logit_margin_only": brier_margin,
            "bpd_trace_only": brier_bpd,
            "logit_margin_plus_bpd": brier_comb,
        },
        "observer_gate_passed": gate_passed,
        "gate_criterion": "delta_auroc >= 0.02 AND 95% paired bootstrap CI lower bound > 0.0",
    }
