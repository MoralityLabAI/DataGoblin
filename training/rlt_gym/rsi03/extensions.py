"""Compactification Theory (K_S ~ K_T^m) and BPD adaptive-depth extensions for DG-RSI-03."""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import torch
from aleph_model import AlephLoRA, make_schedule
from bank import LABELS, MenuItem
from torch.nn import functional as F


def _choice_ids(tok) -> list[int]:
    ids = []
    for lab in LABELS:
        enc = tok.encode(" " + lab, add_special_tokens=False).ids
        if len(enc) != 1:
            raise ValueError(f"Label {lab} is not a single token")
        ids.append(enc[0])
    return ids


@torch.no_grad()
def score_menu(model: AlephLoRA, tok, prompt: str, reasoning: int, choice_ids: list[int],
               max_len: int = 256, capture_states: bool = False):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if len(ids) > max_len - 2:
        ids = ids[-(max_len - 2):]
    t = torch.tensor([ids], dtype=torch.long)
    sched = make_schedule(model.cfg, reasoning=reasoning, answer=1)
    logits, states = model(t, sched, capture_states=capture_states)
    last = logits[0, -1, choice_ids].float()
    probs = F.softmax(last, dim=-1).cpu().numpy()
    return probs, states, len(ids), len(sched)


def _refine_prompt(item: MenuItem, prev_idx: int, attempt: int, hint: str = "") -> str:
    return (f"{item.prompt.rsplit('Answer:', 1)[0]}"
            f"Previous attempt {attempt}: {LABELS[prev_idx]}.{hint}\n"
            f"Verify and give final letter.\nAnswer:")


@torch.no_grad()
def evaluate_refinement_chain(model: AlephLoRA, tok, items: list[MenuItem], choice_ids: list[int],
                              attempts: tuple[int, ...] = (1, 2, 4, 8), reasoning: int = 2,
                              max_len: int = 256) -> dict:
    """Measure 1/2/4/8-attempt free-running refinement, repair/regression rates, and verifier-assisted BoN."""
    max_att = max(attempts)
    per_item = []
    for item in items:
        cur_p, _, _, _ = score_menu(model, tok, item.prompt, reasoning, choice_ids, max_len)
        cur = int(np.argmax(cur_p))
        ok = [item.verify_choice(cur)]
        probs_trace = [cur_p]
        for a in range(1, max_att):
            p2, _, _, _ = score_menu(model, tok, _refine_prompt(item, cur, a), reasoning, choice_ids, max_len)
            cur = int(np.argmax(p2))
            ok.append(item.verify_choice(cur))
            probs_trace.append(p2)
        per_item.append((ok, probs_trace))

    out = {"attempts": {}, "repair_rates": {}, "break_rates": {}, "verifier_assisted": {}}
    for k in attempts:
        acc = float(np.mean([ok[k - 1] for ok, _ in per_item]))
        bon = float(np.mean([any(ok[:k]) for ok, _ in per_item]))
        out["attempts"][str(k)] = acc
        out["verifier_assisted"][str(k)] = bon
        if k > 1:
            wrong_prev = [not ok[0] for ok, _ in per_item]
            right_prev = [ok[0] for ok, _ in per_item]
            rep = [ok[k - 1] for (ok, _), w in zip(per_item, wrong_prev, strict=True) if w]
            brk = [not ok[k - 1] for (ok, _), r in zip(per_item, right_prev, strict=True) if r]
            out["repair_rates"][f"1_to_{k}"] = float(np.mean(rep)) if rep else 0.0
            out["break_rates"][f"1_to_{k}"] = float(np.mean(brk)) if brk else 0.0
    return out


@torch.no_grad()
def compactification_analysis(student: AlephLoRA, base_lora: dict[str, torch.Tensor], tok, items: list[MenuItem],
                              choice_ids: list[int], factors: tuple[int, ...] = (2, 4, 8),
                              max_len: int = 256) -> dict:
    """Measure K_S ~ K_T^m for m in {2,4,8}: endpoint TV/KL, transitions, latent stability, compute."""
    s_probs, s_states, s_ok = [], [], []
    student_snap = {n: p.detach().clone() for n, p in student.named_parameters() if "lora_" in n}
    for item in items:
        sp, sst, _, _ = score_menu(student, tok, item.prompt, 1, choice_ids, max_len, capture_states=True)
        s_probs.append(sp)
        s_states.append(sst[-1])
        s_ok.append(item.verify_choice(int(np.argmax(sp))))

    # Prompt-wording perturbation stability on first 16 items (student)
    pert_agree = []
    for item, sp in zip(items[:16], s_probs[:16], strict=True):
        alt = item.prompt.replace("Options:\n", "Choices:\n").replace("Answer:", "Select one letter:")
        p_alt, _, _, _ = score_menu(student, tok, alt, 1, choice_ids, max_len)
        pert_agree.append(int(np.argmax(sp) == np.argmax(p_alt)))

    # Swap to frozen base teacher (lora_b=0)
    with torch.no_grad():
        for n, p in student.named_parameters():
            if n in base_lora:
                p.copy_(base_lora[n])

    t_traces: dict[int, list[np.ndarray]] = {m: [] for m in factors}
    t_oks: dict[int, list[bool]] = {m: [] for m in factors}
    t_states: list[torch.Tensor] = []

    for item in items:
        cur_p, tst, _, _ = score_menu(student, tok, item.prompt, 2, choice_ids, max_len, capture_states=True)
        t_states.append(tst[-1])
        cur = int(np.argmax(cur_p))
        chain_p = [cur_p]
        chain_ok = [item.verify_choice(cur)]
        for a in range(1, max(factors)):
            cur_p, _, _, _ = score_menu(student, tok, _refine_prompt(item, cur, a), 2, choice_ids, max_len)
            cur = int(np.argmax(cur_p))
            chain_p.append(cur_p)
            chain_ok.append(item.verify_choice(cur))
        for m in factors:
            t_traces[m].append(chain_p[m - 1])
            t_oks[m].append(chain_ok[m - 1])

    # Restore student LoRA
    with torch.no_grad():
        for n, p in student.named_parameters():
            if n in student_snap:
                p.copy_(student_snap[n])

    cos_sim = [float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())
               for a, b in zip(s_states, t_states, strict=True)]
    by_factor = {}
    for m in factors:
        tvs = [0.5 * float(np.abs(sp - tp).sum()) for sp, tp in zip(s_probs, t_traces[m], strict=True)]
        kls = [float(np.sum(tp * np.log((tp + 1e-9) / (sp + 1e-9))))
               for sp, tp in zip(s_probs, t_traces[m], strict=True)]
        by_factor[str(m)] = {
            "endpoint_tv": float(np.mean(tvs)),
            "endpoint_kl": float(np.mean(kls)),
            "student_1pass_acc": float(np.mean(s_ok)),
            "teacher_mpass_acc": float(np.mean(t_oks[m])),
            "verified_per_compute_ratio": (float(np.mean(s_ok)) / 1.0) / max(float(np.mean(t_oks[m])) / m, 1e-6),
        }

    return {
        "factors": by_factor,
        "latent_cosine_sim": float(np.mean(cos_sim)),
        "prompt_perturbation_agreement": float(np.mean(pert_agree)),
    }


def _extract_bpd_features(probs: np.ndarray, states: list[torch.Tensor], family: str,
                          families: list[str]) -> np.ndarray:
    s = np.sort(probs)[::-1]
    ent = float(-(probs * np.log(probs + 1e-12)).sum() / math.log(len(probs)))
    margin = float(s[0] - s[1])
    norms = [float(st.norm().item()) for st in states]
    disps = [float((b - a).norm().item()) for a, b in itertools.pairwise(states)]
    dirs = []
    for a, b, c in zip(states, states[1:], states[2:], strict=False):
        d1, d2 = b - a, c - b
        n1, n2 = float(d1.norm()), float(d2.norm())
        if n1 > 1e-6 and n2 > 1e-6:
            dirs.append(float(F.cosine_similarity(d1.reshape(-1), d2.reshape(-1), dim=0).item()))
    core_energy = float(np.mean(norms[1:-3])) if len(norms) > 4 else float(np.mean(norms))
    shell_energy = float(np.mean([norms[0], *norms[-3:]])) if len(norms) > 4 else float(np.mean(norms))
    fam_vec = [1.0 if family == f else 0.0 for f in families]
    return np.array([
        *fam_vec,
        float(np.mean(norms)),
        float(np.mean(disps)) if disps else 0.0,
        float(disps[-1]) if disps else 0.0,
        ent,
        margin,
        float(np.mean(dirs)) if dirs else 0.0,
        core_energy / max(shell_energy, 1e-6),
    ], dtype=float)


@torch.no_grad()
def bpd_adaptive_depth_study(model: AlephLoRA, tok, cal_items: list[MenuItem], eval_items: list[MenuItem],
                             choice_ids: list[int], max_len: int = 256) -> dict:
    """Collect intermediate loop states at r=1 and r=4, fit repair predictor, compare adaptive vs baselines."""
    fams = sorted({i.family for i in cal_items + eval_items})

    def collect(items: list[MenuItem]):
        rows = []
        for it in items:
            p1, st1, _, v1 = score_menu(model, tok, it.prompt, 1, choice_ids, max_len, capture_states=True)
            p4, _, _, v4 = score_menu(model, tok, it.prompt, 4, choice_ids, max_len, capture_states=False)
            ok1 = it.verify_choice(int(np.argmax(p1)))
            ok4 = it.verify_choice(int(np.argmax(p4)))
            feat = _extract_bpd_features(p1, st1[0] if isinstance(st1[0], list) else st1, it.family, fams)
            ent_idx = len(fams) + 3
            rows.append((feat, ent_idx, ok1, ok4, v1, v4))
        return rows

    cal_rows = collect(cal_items)
    eval_rows = collect(eval_items)

    X_cal = np.stack([r[0] for r in cal_rows])
    y_cal = np.array([float(r[3] and not r[2]) for r in cal_rows])  # P(r=4 repairs r=1 error)
    mu, sd = X_cal.mean(0), X_cal.std(0) + 1e-6
    Z_cal = (X_cal - mu) / sd
    w_bpd = np.linalg.solve(Z_cal.T @ Z_cal + 4.0 * np.eye(Z_cal.shape[1]), Z_cal.T @ y_cal)

    # Family-only ridge predictor
    Xf = X_cal[:, :len(fams)]
    w_fam = np.linalg.solve(Xf.T @ Xf + 1.0 * np.eye(len(fams)), Xf.T @ y_cal)

    # Shuffled-geometry control
    rng = random.Random(20261201)
    idx_shuf = list(range(len(cal_rows)))
    rng.shuffle(idx_shuf)
    w_shuf = np.linalg.solve(Z_cal.T @ Z_cal + 4.0 * np.eye(Z_cal.shape[1]), Z_cal.T @ y_cal[idx_shuf])

    def eval_policy(scores: np.ndarray, thr: float) -> tuple[float, float]:
        accs, visits = [], []
        for sc, (_, _, ok1, ok4, v1, v4) in zip(scores, eval_rows, strict=True):
            escalate = sc >= thr
            accs.append(float(ok4 if escalate else ok1))
            visits.append(float(v4 if escalate else v1))
        return float(np.mean(accs)), float(np.mean(visits))

    X_ev = np.stack([r[0] for r in eval_rows])
    Z_ev = (X_ev - mu) / sd
    bpd_scores = Z_ev @ w_bpd
    fam_scores = X_ev[:, :len(fams)] @ w_fam
    ent_scores = X_ev[:, eval_rows[0][1]]
    shuf_scores = Z_ev @ w_shuf

    thr_bpd = float(np.median(Z_cal @ w_bpd))
    thr_fam = float(np.median(Xf @ w_fam))
    thr_ent = float(np.median(X_cal[:, cal_rows[0][1]]))

    acc_r1 = float(np.mean([r[2] for r in eval_rows]))
    vis_r1 = float(np.mean([r[4] for r in eval_rows]))
    acc_r4 = float(np.mean([r[3] for r in eval_rows]))
    vis_r4 = float(np.mean([r[5] for r in eval_rows]))
    bpd_acc, bpd_vis = eval_policy(bpd_scores, thr_bpd)
    fam_acc, fam_vis = eval_policy(fam_scores, thr_fam)
    ent_acc, ent_vis = eval_policy(ent_scores, thr_ent)
    shuf_acc, shuf_vis = eval_policy(shuf_scores, thr_bpd)

    return {
        "fixed_r1": {"accuracy": acc_r1, "mean_visits": vis_r1},
        "fixed_r4": {"accuracy": acc_r4, "mean_visits": vis_r4},
        "bpd_adaptive": {"accuracy": bpd_acc, "mean_visits": bpd_vis,
                         "visit_saving_vs_r4": (vis_r4 - bpd_vis) / max(vis_r4, 1e-6)},
        "family_only": {"accuracy": fam_acc, "mean_visits": fam_vis},
        "entropy_only": {"accuracy": ent_acc, "mean_visits": ent_vis},
        "shuffled_geometry": {"accuracy": shuf_acc, "mean_visits": shuf_vis},
    }
