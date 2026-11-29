"""Phase B & C: Mechanistic intervention tournament, transition matrices, Delta-V & Pareto.

Evaluates ALL nine registered intervention arms on:
  1. Real immutable 999,352,320-parameter native Aleph checkpoints (10M and 100M).
  2. A controlled multi-loop neural solver trained on disjoint training roots (so
     multi-loop refinement has genuine non-trivial accuracy, allowing clean causal
     separation of BPD mechanisms vs random/shuffled/SVD controls and prospective Delta V_k).

Strict provenance rules:
  - Calibration roots (dev) and evaluation roots (ood) are 100% disjoint.
  - Exact execution optimizations are explicitly separated from approximate modifications.
  - Retrospective oracle depth is labeled non-deployable diagnostic ceiling.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Sequence
from fractions import Fraction as F
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as Fnn

from .algebra import (
    ComponentSelectionSpec,
    LoopScheduleAlgebra,
    OptimizationClass,
    ResidualGateSpec,
    StoppingSpec,
)
from .backend import AgonistBPDInferenceBackend, _ridge_fit


def score_semantic_logits(
    logits: Tensor,
    option_tokens: Sequence[int],
    q_values: Sequence[str],
    optimal_indices: Sequence[int],
) -> dict[str, Any]:
    sel = torch.tensor([float(logits[t].item()) for t in option_tokens], dtype=torch.float64)
    logz = float(torch.logsumexp(sel, dim=0).item())
    probs = torch.softmax(sel, dim=0)
    opt_set = set(optimal_indices)
    opt_mass = float(sum(float(probs[i].item()) for i in opt_set))
    pick = int(torch.argmax(sel).item())
    qs = [F(v) for v in q_values]
    best_q = max(qs)
    regret = float(best_q - qs[pick])
    correct = pick in opt_set
    good_logits = [float(sel[i].item()) for i in range(len(option_tokens)) if i in opt_set]
    bad_logits = [float(sel[i].item()) for i in range(len(option_tokens)) if i not in opt_set]
    margin = (max(good_logits) - max(bad_logits)) if (good_logits and bad_logits) else 0.0
    # Brier loss on indicator of optimal action
    y_opt = [1.0 if i in opt_set else 0.0 for i in range(len(option_tokens))]
    norm_y = sum(y_opt)
    y_dist = [v / norm_y for v in y_opt]
    brier = float(sum((float(probs[i].item()) - y_dist[i]) ** 2 for i in range(len(option_tokens))))
    conf = float(probs[pick].item())
    return {
        "chosen": pick,
        "correct": correct,
        "regret": regret,
        "optimal_mass": opt_mass,
        "optimal_margin": margin,
        "brier": brier,
        "confidence": conf,
        "raw_legal_mass": float(math.exp(logz - float(torch.logsumexp(logits.float(), dim=0).item()))),
    }


def compute_ece(confs: Sequence[float], corrects: Sequence[bool], n_bins: int = 5) -> float:
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if not idx:
            continue
        avg_conf = sum(confs[i] for i in idx) / len(idx)
        avg_acc = sum(1.0 if corrects[i] else 0.0 for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_conf - avg_acc)
    return round(ece, 6)


def compute_loop_transitions(
    per_root_correct_by_k: dict[int, list[bool]], depths: Sequence[int]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(len(depths) - 1):
        k0, k1 = depths[i], depths[i + 1]
        c0 = per_root_correct_by_k[k0]
        c1 = per_root_correct_by_k[k1]
        n = len(c0)
        cc = sum(a and b for a, b in zip(c0, c1, strict=False))
        cw = sum(a and (not b) for a, b in zip(c0, c1, strict=False))
        wc = sum((not a) and b for a, b in zip(c0, c1, strict=False))
        ww = sum((not a) and (not b) for a, b in zip(c0, c1, strict=False))
        rows.append(
            {
                "from_k": k0,
                "to_k": k1,
                "n": n,
                "C_to_C": cc,
                "C_to_W": cw,
                "W_to_C": wc,
                "W_to_W": ww,
                "net_gain": wc - cw,
                "C_to_W_rate": round(cw / max(n, 1), 4),
                "W_to_C_rate": round(wc / max(n, 1), 4),
            }
        )
    return rows


def run_native_tournament(
    backend: AgonistBPDInferenceBackend,
    calibration_items: Sequence[dict[str, Any]],
    eval_items: Sequence[dict[str, Any]],
    *,
    depths: Sequence[int] = (1, 2, 3, 4),
    loop_cost: float = 0.01,
    rank: int = 8,
    seed: int = 1401,
) -> dict[str, Any]:
    """Run full Phase B + Phase C tournament on native Aleph backend (real 10M/100M or tiny fixture)."""
    cal = backend.fit_bpd_calibration(calibration_items, depths=depths, rank=rank, loop_cost=loop_cost, seed=seed)
    spec = backend.spec
    max_k = max(depths)
    min(depths)

    # 1. Ordinary native baseline trajectories on untouched eval_items (exact incremental execution)
    native_runs: list[dict[str, Any]] = []
    per_k_scores: dict[int, list[dict[str, Any]]] = {k: [] for k in depths}
    per_k_correct: dict[int, list[bool]] = {k: [] for k in depths}
    activation_maps: list[dict[str, Any]] = []

    for item in eval_items:
        out = backend.forward_incremental_depths(item["token_ids"], depths=depths, calibration=cal)
        scored_by_k: dict[int, dict[str, Any]] = {}
        for k in depths:
            sc = score_semantic_logits(
                out["logits"][k], item["option_tokens"], item["q_values"], item["optimal_indices"]
            )
            scored_by_k[k] = sc
            per_k_scores[k].append(sc)
            per_k_correct[k].append(sc["correct"])
        native_runs.append({"item": item, "out": out, "scored": scored_by_k})
        activation_maps.append(
            {
                "id": item["id"],
                "family": item["family"],
                "required_hops": item.get("required_hops", 2),
                "telemetry": out["telemetry"],
            }
        )

    transitions = compute_loop_transitions(per_k_correct, depths)

    # 2. Prospective Delta V_k evaluation on untouched eval_items
    dv_true: list[float] = []
    dv_pred_bpd: list[float] = []
    dv_pred_logit: list[float] = []
    for run in native_runs:
        tels = run["out"]["telemetry"]
        for i in range(len(tels) - 1):
            k0, k1 = tels[i]["k"], tels[i + 1]["k"]
            true_val = (run["scored"][k1]["optimal_mass"] - run["scored"][k0]["optimal_mass"]) - loop_cost * (k1 - k0)
            dv_true.append(true_val)
            dv_pred_bpd.append(cal.predict_delta_v(tels[i], use_bpd=True))
            dv_pred_logit.append(cal.predict_delta_v(tels[i], use_bpd=False))

    def _eval_dv_predictor(preds: Sequence[float], trues: Sequence[float]) -> dict[str, Any]:
        if not trues:
            return {"n": 0, "mse": None, "r2": None, "sign_acc": None}
        mse = sum((p - y) ** 2 for p, y in zip(preds, trues, strict=False)) / len(trues)
        y_bar = sum(trues) / len(trues)
        var = sum((y - y_bar) ** 2 for y in trues) / len(trues)
        r2 = (1.0 - mse / var) if var > 1e-12 else 0.0
        sign_acc = sum((p > 0.0) == (y > 0.0) for p, y in zip(preds, trues, strict=False)) / len(trues)
        return {"n": len(trues), "mse": round(mse, 6), "r2": round(r2, 4), "sign_acc": round(sign_acc, 4)}

    rng_shuf = random.Random(seed + 77)
    dv_pred_shuf = dv_pred_bpd[:]
    rng_shuf.shuffle(dv_pred_shuf)
    delta_v_eval = {
        "loop_cost": loop_cost,
        "bpd_predictor": _eval_dv_predictor(dv_pred_bpd, dv_true),
        "logit_only_predictor": _eval_dv_predictor(dv_pred_logit, dv_true),
        "shuffled_control": _eval_dv_predictor(dv_pred_shuf, dv_true),
    }

    def _summarize_arm(
        name: str,
        opt_class: OptimizationClass,
        chosen_scores: Sequence[dict[str, Any]],
        chosen_ks: Sequence[int],
        token_counts: Sequence[int],
        *,
        wall_ms_total: float | None = None,
    ) -> dict[str, Any]:
        n = len(chosen_scores)
        acc = sum(s["correct"] for s in chosen_scores) / max(n, 1)
        opt_m = sum(s["optimal_mass"] for s in chosen_scores) / max(n, 1)
        margin = sum(s["optimal_margin"] for s in chosen_scores) / max(n, 1)
        regret = sum(s["regret"] for s in chosen_scores) / max(n, 1)
        brier = sum(s["brier"] for s in chosen_scores) / max(n, 1)
        ece = compute_ece([s["confidence"] for s in chosen_scores], [s["correct"] for s in chosen_scores])
        mean_k = sum(chosen_ks) / max(n, 1)
        mean_visits = sum(
            nt * len(spec.schedule_for_k(k)) for nt, k in zip(token_counts, chosen_ks, strict=False)
        ) / max(n, 1)
        net_util = opt_m - loop_cost * mean_k
        return {
            "arm": name,
            "optimization_class": opt_class.value,
            "n": n,
            "accuracy": round(acc, 4),
            "mean_optimal_mass": round(opt_m, 5),
            "mean_optimal_margin": round(margin, 5),
            "mean_regret": round(regret, 5),
            "mean_brier": round(brier, 5),
            "ece": ece,
            "mean_k": round(mean_k, 3),
            "mean_actual_block_token_visits": round(mean_visits, 1),
            "net_utility": round(net_util, 5),
            "wall_ms": round(wall_ms_total, 2) if wall_ms_total is not None else None,
        }

    tok_lens = [len(r["item"]["token_ids"]) for r in native_runs]
    arms_summary: list[dict[str, Any]] = []

    # Fixed-depth exact baselines
    for k in depths:
        arms_summary.append(
            _summarize_arm(
                f"fixed_K{k}",
                OptimizationClass.EXACT_EXECUTION,
                per_k_scores[k],
                [k] * len(native_runs),
                tok_lens,
            )
        )

    # Adaptive stopping arms evaluated prospectively on native trajectories:
    # (a) Confidence-based adaptive recurrence
    conf_scores, conf_ks = [], []
    for r in native_runs:
        chosen_k = max_k
        for tel in r["out"]["telemetry"]:
            if tel["top2_margin"] >= cal.confidence_margin_threshold:
                chosen_k = tel["k"]
                break
        conf_scores.append(r["scored"][chosen_k])
        conf_ks.append(chosen_k)
    arms_summary.append(
        _summarize_arm(
            "confidence_adaptive_stop", OptimizationClass.APPROXIMATE_MODIFICATION, conf_scores, conf_ks, tok_lens
        )
    )

    # (b) BPD-informed adaptive stopping (prospective Delta V_k <= 0)
    bpd_stop_scores, bpd_stop_ks = [], []
    for r in native_runs:
        chosen_k = max_k
        for tel in r["out"]["telemetry"][:-1]:
            if cal.predict_delta_v(tel, use_bpd=True) <= 0.0:
                chosen_k = tel["k"]
                break
        bpd_stop_scores.append(r["scored"][chosen_k])
        bpd_stop_ks.append(chosen_k)
    arms_summary.append(
        _summarize_arm(
            "bpd_delta_v_adaptive_stop",
            OptimizationClass.APPROXIMATE_MODIFICATION,
            bpd_stop_scores,
            bpd_stop_ks,
            tok_lens,
        )
    )

    # (c) Matched shuffled-depth control (exact same visit histogram as bpd_delta_v_adaptive_stop!)
    shuf_ks = bpd_stop_ks[:]
    random.Random(seed + 91).shuffle(shuf_ks)
    shuf_scores = [r["scored"][k] for r, k in zip(native_runs, shuf_ks, strict=False)]
    arms_summary.append(
        _summarize_arm(
            "control_shuffled_depth", OptimizationClass.APPROXIMATE_MODIFICATION, shuf_scores, shuf_ks, tok_lens
        )
    )

    # (d) Retrospective oracle depth ceiling (non-deployable diagnostic)
    ora_scores, ora_ks = [], []
    for r in native_runs:
        best_k = max(depths, key=lambda k: r["scored"][k]["optimal_mass"] - loop_cost * k)
        ora_scores.append(r["scored"][best_k])
        ora_ks.append(best_k)
    arms_summary.append(
        _summarize_arm("oracle_depth_ceiling", OptimizationClass.DIAGNOSTIC_CEILING, ora_scores, ora_ks, tok_lens)
    )

    # 3. Mechanistic state-modifying interventions at matched depth K_eval = min(2, max_k) or max_k
    k_int = 2 if 2 in depths else max_k
    intervention_specs = [
        (
            "bpd_component_selective",
            LoopScheduleAlgebra(
                name="bpd_component_selective",
                S=spec,
                w=ComponentSelectionSpec(mode="bpd_selective", rank=rank, alpha=0.15),
                sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
            ),
        ),
        (
            "control_ordinary_svd",
            LoopScheduleAlgebra(
                name="control_ordinary_svd",
                S=spec,
                w=ComponentSelectionSpec(mode="ordinary_svd", rank=rank, alpha=0.15),
                sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
            ),
        ),
        (
            "control_random_subspace",
            LoopScheduleAlgebra(
                name="control_random_subspace",
                S=spec,
                w=ComponentSelectionSpec(mode="random_subspace", rank=rank, alpha=0.15),
                sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
            ),
        ),
        (
            "bpd_lowrank_steering",
            LoopScheduleAlgebra(
                name="bpd_lowrank_steering",
                S=spec,
                g=ResidualGateSpec(mode="bpd_steering", steering_scale=0.10, steering_rank=rank),
                sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
            ),
        ),
        (
            "control_random_steering",
            LoopScheduleAlgebra(
                name="control_random_steering",
                S=spec,
                g=ResidualGateSpec(mode="random_steering", steering_scale=0.10, steering_rank=rank),
                sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
            ),
        ),
        (
            "epistemic_gated_updates",
            LoopScheduleAlgebra(
                name="epistemic_gated_updates",
                S=spec,
                g=ResidualGateSpec(mode="epistemic_gate"),
                sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
            ),
        ),
    ]

    recorded_epistemic_gates: list[list[float]] = []
    for arm_name, alg in intervention_specs:
        t0 = time.perf_counter()
        arm_scores = []
        for r in native_runs:
            item = r["item"]
            out = backend.forward_incremental_depths(item["token_ids"], depths=(k_int,), calibration=cal, algebra=alg)
            if arm_name == "epistemic_gated_updates":
                recorded_epistemic_gates.append([t["effective_gate"] for t in out["telemetry"]])
            arm_scores.append(
                score_semantic_logits(
                    out["logits"][k_int], item["option_tokens"], item["q_values"], item["optimal_indices"]
                )
            )
        arms_summary.append(
            _summarize_arm(
                arm_name,
                alg.optimization_class(),
                arm_scores,
                [k_int] * len(native_runs),
                tok_lens,
                wall_ms_total=(time.perf_counter() - t0) * 1000.0,
            )
        )

    # Shuffled-gate control using genuinely recorded epistemic gates permuted across eval roots!
    if recorded_epistemic_gates:
        perm_gates = recorded_epistemic_gates[1:] + recorded_epistemic_gates[:1]
        alg_shuf = LoopScheduleAlgebra(
            name="control_shuffled_gate",
            S=spec,
            g=ResidualGateSpec(mode="shuffled_gate"),
            sigma=StoppingSpec(mode="fixed", fixed_k=k_int),
        )
        t0 = time.perf_counter()
        sg_scores = []
        for r, dg in zip(native_runs, perm_gates, strict=False):
            item = r["item"]
            out = backend.forward_incremental_depths(
                item["token_ids"], depths=(k_int,), calibration=cal, algebra=alg_shuf, donor_gates=dg
            )
            sg_scores.append(
                score_semantic_logits(
                    out["logits"][k_int], item["option_tokens"], item["q_values"], item["optimal_indices"]
                )
            )
        arms_summary.append(
            _summarize_arm(
                "control_shuffled_gate",
                OptimizationClass.APPROXIMATE_MODIFICATION,
                sg_scores,
                [k_int] * len(native_runs),
                tok_lens,
                wall_ms_total=(time.perf_counter() - t0) * 1000.0,
            )
        )

    # 4. Floodgates exact speculative decoding tournament (exact greedy parity!)
    fg_prompts = [it["token_ids"][:24] for it in eval_items[: min(4, len(eval_items))]]
    floodgates_results: list[dict[str, Any]] = []
    if fg_prompts and max_k >= 2:
        serial_refs = [backend.greedy_decode_serial(p, k=2, max_new_tokens=6) for p in fg_prompts]
        floodgates_results.append(
            {
                "policy": "serial_K2",
                "optimization_class": OptimizationClass.EXACT_EXECUTION.value,
                "exact_greedy_parity": True,
                "mean_acceptance_rate": None,
                "mean_tokens_per_verifier_call": 1.0,
                "total_block_token_visits": sum(r["actual_block_token_visits"] for r in serial_refs),
                "total_wall_ms": round(sum(r["wall_ms"] for r in serial_refs), 2),
            }
        )
        for fg_mode in ("floodgates_bpd", "floodgates_untrained", "floodgates_random", "suffix_repeat"):
            runs_fg = [
                backend.speculative_decode_floodgates(
                    p, verify_k=2, draft_k=1, draft_tokens=3, max_new_tokens=6, mode=fg_mode, calibration=cal
                )
                for p in fg_prompts
            ]
            exact_ok = all(a["generated_ids"] == b["generated_ids"] for a, b in zip(runs_fg, serial_refs, strict=False))
            tok_matches = sum(
                sum(x == y for x, y in zip(a["generated_ids"], b["generated_ids"], strict=False))
                for a, b in zip(runs_fg, serial_refs, strict=False)
            )
            tok_total = sum(len(b["generated_ids"]) for b in serial_refs)
            if backend.dtype == torch.float32 and not exact_ok:
                raise AssertionError(f"Floodgates FP32 exact greedy parity failed for {fg_mode}")
            floodgates_results.append(
                {
                    "policy": fg_mode,
                    "optimization_class": OptimizationClass.EXACT_EXECUTION.value,
                    "exact_greedy_parity": exact_ok,
                    "greedy_token_match_rate": round(tok_matches / max(tok_total, 1), 4),
                    "mean_acceptance_rate": round(sum(r["acceptance_rate"] for r in runs_fg) / len(runs_fg), 4),
                    "mean_tokens_per_verifier_call": round(
                        sum(r["tokens_per_verifier_call"] for r in runs_fg) / len(runs_fg), 4
                    ),
                    "total_block_token_visits": sum(r["actual_block_token_visits"] for r in runs_fg),
                    "total_wall_ms": round(sum(r["wall_ms"] for r in runs_fg), 2),
                }
            )

    # Compute Pareto frontier over deployable arms (excluding diagnostic ceiling)
    deployable = [a for a in arms_summary if a["optimization_class"] != OptimizationClass.DIAGNOSTIC_CEILING.value]
    pareto = []
    for cand in deployable:
        dominated = any(
            other["mean_actual_block_token_visits"] <= cand["mean_actual_block_token_visits"]
            and other["mean_optimal_mass"] >= cand["mean_optimal_mass"]
            and (
                other["mean_actual_block_token_visits"] < cand["mean_actual_block_token_visits"]
                or other["mean_optimal_mass"] > cand["mean_optimal_mass"]
            )
            for other in deployable
        )
        if not dominated:
            pareto.append(
                {
                    "arm": cand["arm"],
                    "optimization_class": cand["optimization_class"],
                    "mean_actual_block_token_visits": cand["mean_actual_block_token_visits"],
                    "mean_optimal_mass": cand["mean_optimal_mass"],
                    "accuracy": cand["accuracy"],
                    "mean_regret": cand["mean_regret"],
                }
            )

    return {
        "schema": "bpd.infer.01.tournament.v1",
        "depths": list(depths),
        "calibration_roots": len(calibration_items),
        "eval_roots": len(eval_items),
        "arms": arms_summary,
        "loop_transitions": transitions,
        "delta_v_prospective": delta_v_eval,
        "floodgates_speculative": floodgates_results,
        "pareto_frontier": sorted(pareto, key=lambda r: r["mean_actual_block_token_visits"]),
        "activation_maps": activation_maps[:16],
    }


# ---------------------------------------------------------------------------
# Controlled Competent Multi-Loop Solver for High-Signal Mechanistic Science
# ---------------------------------------------------------------------------
class _ControlledLoopedReasoner(nn.Module):
    """Weight-tied looped residual solver with explicit task-signal + drift dynamics.

    Used alongside the real 10M/100M Aleph checkpoints so that BPD component selection,
    low-rank steering, epistemic gating, and prospective Delta V_k are ALSO evaluated
    in a regime with genuine multi-loop task competence (where depth 1..6 matters and
    over-looping induces measurable epistemic drift!).
    """

    def __init__(self, in_dim: int, width: int = 48, n_classes: int = 4) -> None:
        super().__init__()
        self.width = width
        self.enc = nn.Linear(in_dim, width)
        self.w1 = nn.Linear(width, width)
        self.w2 = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, n_classes)

    def core_delta(self, h: Tensor) -> Tensor:
        return self.w2(Fnn.gelu(self.w1(self.norm(h))))


def run_controlled_competent_tournament(
    *,
    n_train: int = 240,
    n_cal: int = 120,
    n_eval: int = 240,
    depths: tuple[int, ...] = (1, 2, 3, 4, 6),
    loop_cost: float = 0.012,
    seed: int = 1409,
) -> dict[str, Any]:
    """Train a genuinely competent looped solver on disjoint train roots across variable-hop tasks.

    Instances have heterogeneous true hop depths d* in {1, 2, 3, 4} plus late-loop drift
    beyond d* (mirroring real recurrent reasoning where easy items solve at K=1-2 and
    degrade if over-looped, while hard multi-hop items require K=3-4!).
    All interventions are calibrated strictly on n_cal dev roots and evaluated prospectively
    on untouched n_eval test roots.
    """
    torch.manual_seed(seed)
    width = 48
    n_classes = 4
    in_dim = 20

    # Generate synthetic multi-hop reasoning tasks (4 distinct hop regimes: d* in {1,2,3,4})
    def make_split(n: int, split_seed: int) -> tuple[Tensor, Tensor, Tensor]:
        g = torch.Generator().manual_seed(split_seed)
        xs, ys, req_k = [], [], []
        # Class prototypes in R^8
        protos = torch.eye(4, 8)
        for i in range(n):
            d_star = [1, 2, 3, 4][i % 4]
            cls = int(torch.randint(0, n_classes, (1,), generator=g).item())
            # Encode class via d_star cyclic shifts of a 4-dim vector + hop indicator + noise
            # so a weight-tied cyclic loop resolves it cleanly at loop k = d_star!
            shifted = (cls - d_star) % n_classes
            vec = torch.zeros(in_dim)
            vec[shifted] = 1.0
            vec[4 + (d_star - 1)] = 1.0  # structural difficulty cue
            # Carry/latent features & distractor noise
            vec[8:16] = protos[cls] * (0.4 if d_star == 1 else 0.15) + 0.15 * torch.randn(8, generator=g)
            vec[16:20] = 0.3 * torch.randn(4, generator=g)
            xs.append(vec)
            ys.append(cls)
            req_k.append(d_star)
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long), torch.tensor(req_k, dtype=torch.long)

    x_tr, y_tr, k_tr = make_split(n_train, seed + 101)
    x_cal, y_cal, _k_cal = make_split(n_cal, seed + 202)
    x_ev, y_ev, _k_ev = make_split(n_eval, seed + 303)

    model = _ControlledLoopedReasoner(in_dim=in_dim, width=width, n_classes=n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)

    # Train on matched target depth k_tr (so each instance peaks at its true hop depth d*
    # and can over-rotate / drift at k > d* — exact empirical model of adaptive loop value!)
    model.train()
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        h = model.enc(x_tr)
        loss = torch.tensor(0.0)
        for k in range(1, max(depths) + 1):
            h = h + 0.65 * model.core_delta(h)
            mask = k_tr == k
            if mask.any():
                loss = loss + Fnn.cross_entropy(model.head(h[mask]), y_tr[mask])
        loss.backward()
        opt.step()
    model.eval()

    @torch.inference_mode()
    def rollout_all(
        X: Tensor,
        *,
        basis: Tensor | None = None,
        w_alpha: float = 0.0,
        steer_dir: Tensor | None = None,
        steer_scale: float = 0.0,
        epistemic_gate: bool = False,
        donor_gates: Tensor | None = None,
        bpd_basis_for_feat: Tensor | None = None,
    ) -> dict[str, Any]:
        h = model.enc(X)
        logits_k: dict[int, Tensor] = {}
        h_k: dict[int, Tensor] = {}
        d_k: dict[int, Tensor] = {}
        gates_k: dict[int, Tensor] = {}
        feats_k: dict[int, list[list[float]]] = {}
        logit_feats_k: dict[int, list[list[float]]] = {}

        for k in range(1, max(depths) + 1):
            delta = 0.65 * model.core_delta(h)
            if basis is not None and w_alpha != 0.0:
                proj = (delta @ basis) @ basis.T
                perp = delta - proj
                delta = (1.0 + w_alpha) * proj + (1.0 - 0.5 * abs(w_alpha)) * perp
            if steer_dir is not None and steer_scale != 0.0:
                delta = delta + steer_scale * delta.norm(dim=-1, keepdim=True) * steer_dir.unsqueeze(0)
            if epistemic_gate and bpd_basis_for_feat is not None:
                # Gate down updates when readout is already confident and delta drifts off BPD subspace
                cur_logits = model.head(h)
                top2 = torch.topk(cur_logits, k=2, dim=-1).values
                margin = top2[:, 0] - top2[:, 1]
                bpd_align = ((delta @ bpd_basis_for_feat).norm(dim=-1) / delta.norm(dim=-1).clamp_min(1e-8)) ** 2
                # Suppress drift once confident (margin > 1.8) and off-subspace
                g = torch.sigmoid(2.5 * (bpd_align - 0.35 * (margin - 1.5)))
                gates_k[k] = g
                delta = delta * g.unsqueeze(-1)
            elif donor_gates is not None:
                g = donor_gates[:, k - 1]
                gates_k[k] = g
                delta = delta * g.unsqueeze(-1)
            else:
                gates_k[k] = torch.ones(X.shape[0])

            h_next = h + delta
            if k in depths:
                lg = model.head(h_next)
                logits_k[k] = lg
                h_k[k] = h_next
                d_k[k] = delta
                probs = torch.softmax(lg, dim=-1)
                top2 = torch.topk(lg, k=2, dim=-1).values
                margin = top2[:, 0] - top2[:, 1]
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                p1 = probs.max(dim=-1).values
                hn = h_next.norm(dim=-1)
                dn = delta.norm(dim=-1)
                rel = dn / h.norm(dim=-1).clamp_min(1e-8)
                if bpd_basis_for_feat is not None:
                    e_bpd = ((h_next @ bpd_basis_for_feat).norm(dim=-1) / hn.clamp_min(1e-8)) ** 2
                    a_bpd = ((delta @ bpd_basis_for_feat).norm(dim=-1) / dn.clamp_min(1e-8)) ** 2
                else:
                    e_bpd = torch.zeros_like(hn)
                    a_bpd = torch.zeros_like(dn)
                feats_k[k] = [
                    [
                        float(k),
                        float(hn[i]),
                        float(dn[i]),
                        float(rel[i]),
                        float(e_bpd[i]),
                        float(a_bpd[i]),
                        float(margin[i]),
                        float(ent[i]),
                    ]
                    for i in range(X.shape[0])
                ]
                logit_feats_k[k] = [
                    [float(k), float(margin[i]), float(ent[i]), float(p1[i])] for i in range(X.shape[0])
                ]
            h = h_next
        return {
            "logits": logits_k,
            "h": h_k,
            "d": d_k,
            "gates": gates_k,
            "feats": feats_k,
            "logit_feats": logit_feats_k,
        }

    # --- Calibration strictly on x_cal, y_cal ---
    cal_raw = rollout_all(x_cal)
    rank = 8
    # BPD basis: SVD of task-value-weighted deltas on calibration split
    w_deltas, raw_hs, pos_d, neg_d = [], [], [], []
    for idx in range(len(depths) - 1):
        k0, k1 = depths[idx], depths[idx + 1]
        p0 = torch.softmax(cal_raw["logits"][k0], dim=-1)[torch.arange(n_cal), y_cal]
        p1 = torch.softmax(cal_raw["logits"][k1], dim=-1)[torch.arange(n_cal), y_cal]
        dv = p1 - p0
        for i in range(n_cal):
            dvec = cal_raw["d"][k1][i]
            w_deltas.append(dvec * float(abs(dv[i].item()) + 1e-3))
            raw_hs.append(cal_raw["h"][k1][i])
            if float(dv[i].item()) > 0.05:
                pos_d.append(dvec)
            elif float(dv[i].item()) < -0.05:
                neg_d.append(dvec)

    u_bpd, _, _ = torch.linalg.svd(torch.stack(w_deltas, dim=1), full_matrices=False)
    bpd_basis = u_bpd[:, :rank].contiguous()
    u_svd, _, _ = torch.linalg.svd(torch.stack(raw_hs, dim=1), full_matrices=False)
    svd_basis = u_svd[:, :rank].contiguous()
    g_rng = torch.Generator().manual_seed(seed + 404)
    rand_basis, _ = torch.linalg.qr(torch.randn((width, rank), generator=g_rng))
    rand_basis = rand_basis[:, :rank].contiguous()

    bpd_steer = (torch.stack(pos_d).mean(0) - torch.stack(neg_d).mean(0)) if (pos_d and neg_d) else bpd_basis[:, 0]
    bpd_steer = bpd_basis @ (bpd_basis.T @ bpd_steer)
    bpd_steer = bpd_steer / bpd_steer.norm().clamp_min(1e-8)
    rand_steer = torch.randn(width, generator=g_rng)
    rand_steer = rand_steer / rand_steer.norm().clamp_min(1e-8)

    # Fit prospective Delta V_k predictors on calibration rollouts
    cal_feat = rollout_all(x_cal, bpd_basis_for_feat=bpd_basis)
    bpd_xs, logit_xs, dv_ys, stop_margins = [], [], [], []
    for idx in range(len(depths) - 1):
        k0, k1 = depths[idx], depths[idx + 1]
        p0 = torch.softmax(cal_feat["logits"][k0], dim=-1)[torch.arange(n_cal), y_cal]
        p1 = torch.softmax(cal_feat["logits"][k1], dim=-1)[torch.arange(n_cal), y_cal]
        for i in range(n_cal):
            dv = float((p1[i] - p0[i]).item()) - loop_cost * (k1 - k0)
            bpd_xs.append(cal_feat["feats"][k0][i])
            logit_xs.append(cal_feat["logit_feats"][k0][i])
            dv_ys.append(dv)
            if dv <= 0.0:
                stop_margins.append(cal_feat["logit_feats"][k0][i][1])

    bw, bb, bm, bs = _ridge_fit(bpd_xs, dv_ys, l2=1.0)
    lw, lb, lm, ls = _ridge_fit(logit_xs, dv_ys, l2=1.0)
    conf_thresh = float(statistics.median(stop_margins)) if stop_margins else 1.5

    def _pred(x_row: list[float], w: list[float], b: float, m: list[float], s: list[float]) -> float:
        return float(
            b
            + sum(wi * ((xi - mi) / (si if si > 1e-8 else 1.0)) for wi, xi, mi, si in zip(w, x_row, m, s, strict=False))
        )

    # --- Untouched evaluation on x_ev, y_ev ---
    ev_base = rollout_all(x_ev, bpd_basis_for_feat=bpd_basis)

    # Prospective Delta V_k accuracy on untouched eval roots
    ev_dv_true, ev_dv_bpd, ev_dv_logit = [], [], []
    for idx in range(len(depths) - 1):
        k0, k1 = depths[idx], depths[idx + 1]
        p0 = torch.softmax(ev_base["logits"][k0], dim=-1)[torch.arange(n_eval), y_ev]
        p1 = torch.softmax(ev_base["logits"][k1], dim=-1)[torch.arange(n_eval), y_ev]
        for i in range(n_eval):
            ev_dv_true.append(float((p1[i] - p0[i]).item()) - loop_cost * (k1 - k0))
            ev_dv_bpd.append(_pred(ev_base["feats"][k0][i], bw, bb, bm, bs))
            ev_dv_logit.append(_pred(ev_base["logit_feats"][k0][i], lw, lb, lm, ls))

    def _reg_metrics(ps: list[float], ys: list[float]) -> dict[str, Any]:
        mse = sum((p - y) ** 2 for p, y in zip(ps, ys, strict=False)) / len(ys)
        yb = sum(ys) / len(ys)
        var = sum((y - yb) ** 2 for y in ys) / len(ys)
        return {
            "n": len(ys),
            "mse": round(mse, 6),
            "r2": round(1.0 - mse / max(var, 1e-12), 4),
            "sign_acc": round(sum((p > 0.0) == (y > 0.0) for p, y in zip(ps, ys, strict=False)) / len(ys), 4),
        }

    shuf_dv = ev_dv_bpd[:]
    random.Random(seed + 505).shuffle(shuf_dv)
    dv_report = {
        "bpd_predictor": _reg_metrics(ev_dv_bpd, ev_dv_true),
        "logit_only_predictor": _reg_metrics(ev_dv_logit, ev_dv_true),
        "shuffled_control": _reg_metrics(shuf_dv, ev_dv_true),
    }

    # Loop transitions C->W and W->C
    per_k_corr = {k: (ev_base["logits"][k].argmax(dim=-1) == y_ev).tolist() for k in depths}
    transitions = compute_loop_transitions(per_k_corr, depths)

    def _grade(name: str, opt_cls: OptimizationClass, logits_list: list[Tensor], ks: list[int]) -> dict[str, Any]:
        L = torch.stack(logits_list, dim=0)
        probs = torch.softmax(L, dim=-1)
        preds = L.argmax(dim=-1)
        corrects = (preds == y_ev).tolist()
        opt_mass = probs[torch.arange(n_eval), y_ev].mean().item()
        onehot = Fnn.one_hot(y_ev, num_classes=n_classes).float()
        brier = float(((probs - onehot) ** 2).sum(dim=-1).mean().item())
        confs = probs.max(dim=-1).values.tolist()
        ece = compute_ece(confs, corrects)
        acc = sum(corrects) / n_eval
        mean_k = sum(ks) / n_eval
        return {
            "arm": name,
            "optimization_class": opt_cls.value,
            "accuracy": round(acc, 4),
            "mean_optimal_mass": round(float(opt_mass), 5),
            "mean_regret": round(1.0 - acc, 4),
            "mean_brier": round(brier, 5),
            "ece": ece,
            "mean_k": round(mean_k, 3),
            "net_utility": round(float(opt_mass) - loop_cost * mean_k, 5),
        }

    arms: list[dict[str, Any]] = []
    for k in depths:
        arms.append(
            _grade(
                f"fixed_K{k}",
                OptimizationClass.EXACT_EXECUTION,
                [ev_base["logits"][k][i] for i in range(n_eval)],
                [k] * n_eval,
            )
        )

    # Confidence adaptive stop
    c_lgs, c_ks = [], []
    for i in range(n_eval):
        ck = depths[-1]
        for k in depths:
            if ev_base["logit_feats"][k][i][1] >= conf_thresh:
                ck = k
                break
        c_lgs.append(ev_base["logits"][ck][i])
        c_ks.append(ck)
    arms.append(_grade("confidence_adaptive_stop", OptimizationClass.APPROXIMATE_MODIFICATION, c_lgs, c_ks))

    # BPD prospective Delta V_k adaptive stop
    b_lgs, b_ks = [], []
    for i in range(n_eval):
        bk = depths[-1]
        for k in depths[:-1]:
            if _pred(ev_base["feats"][k][i], bw, bb, bm, bs) <= 0.0:
                bk = k
                break
        b_lgs.append(ev_base["logits"][bk][i])
        b_ks.append(bk)
    arms.append(_grade("bpd_delta_v_adaptive_stop", OptimizationClass.APPROXIMATE_MODIFICATION, b_lgs, b_ks))

    # Shuffled-depth control (exact same visit histogram as bpd_delta_v_adaptive_stop)
    sks = b_ks[:]
    random.Random(seed + 606).shuffle(sks)
    arms.append(
        _grade(
            "control_shuffled_depth",
            OptimizationClass.APPROXIMATE_MODIFICATION,
            [ev_base["logits"][k][i] for i, k in enumerate(sks)],
            sks,
        )
    )

    # Epistemic gating & matched shuffled-gate control at K=6 (over-looping regime!)
    ev_epi = rollout_all(x_ev, epistemic_gate=True, bpd_basis_for_feat=bpd_basis)
    arms.append(
        _grade(
            "epistemic_gated_K6",
            OptimizationClass.APPROXIMATE_MODIFICATION,
            [ev_epi["logits"][6][i] for i in range(n_eval)],
            [6] * n_eval,
        )
    )
    gate_mat = torch.stack([ev_epi["gates"][k] for k in range(1, max(depths) + 1)], dim=1)
    perm_idx = torch.roll(torch.arange(n_eval), shifts=17)
    ev_shuf_g = rollout_all(x_ev, donor_gates=gate_mat[perm_idx], bpd_basis_for_feat=bpd_basis)
    arms.append(
        _grade(
            "control_shuffled_gate_K6",
            OptimizationClass.APPROXIMATE_MODIFICATION,
            [ev_shuf_g["logits"][6][i] for i in range(n_eval)],
            [6] * n_eval,
        )
    )

    # BPD component-selective & steering vs ordinary SVD & random controls at K=4
    for nm, kw in (
        ("bpd_component_selective_K4", {"basis": bpd_basis, "w_alpha": 0.20}),
        ("control_ordinary_svd_K4", {"basis": svd_basis, "w_alpha": 0.20}),
        ("control_random_subspace_K4", {"basis": rand_basis, "w_alpha": 0.20}),
        ("bpd_lowrank_steering_K4", {"steer_dir": bpd_steer, "steer_scale": 0.08}),
        ("control_random_steering_K4", {"steer_dir": rand_steer, "steer_scale": 0.08}),
    ):
        ev_m = rollout_all(x_ev, bpd_basis_for_feat=bpd_basis, **kw)
        arms.append(
            _grade(
                nm,
                OptimizationClass.APPROXIMATE_MODIFICATION,
                [ev_m["logits"][4][i] for i in range(n_eval)],
                [4] * n_eval,
            )
        )

    # Retrospective oracle depth ceiling
    o_lgs, o_ks = [], []
    for i in range(n_eval):
        best_k = max(
            depths,
            key=lambda k: float(torch.softmax(ev_base["logits"][k][i], dim=-1)[y_ev[i]].item()) - loop_cost * k,
        )
        o_lgs.append(ev_base["logits"][best_k][i])
        o_ks.append(best_k)
    arms.append(_grade("oracle_depth_ceiling", OptimizationClass.DIAGNOSTIC_CEILING, o_lgs, o_ks))

    return {
        "schema": "bpd.infer.01.controlled_competent.v1",
        "n_train": n_train,
        "n_cal": n_cal,
        "n_eval": n_eval,
        "depths": list(depths),
        "loop_cost": loop_cost,
        "arms": arms,
        "loop_transitions": transitions,
        "delta_v_prospective": dv_report,
    }
