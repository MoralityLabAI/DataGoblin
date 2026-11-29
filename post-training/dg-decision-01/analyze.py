"""Offline analysis, tournament A-K, recursive generations, compactification synergy, and JSONL export."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import arms as A
import controller as C
import menu_envs as M
import numpy as np
from calls import Table
from quotient import ROW_FAMILIES, Store, twin
from runtime import LABELS

ROOT = Path(__file__).resolve().parent


def build_splits(train_n: int, dev_n: int, confirm_n: int, twin_n: int):
    g0 = M.make_split("train", train_n, 0, gen=0)
    g1 = M.make_split("train", train_n, train_n, gen=1)
    g2 = M.make_split("train", train_n, 2 * train_n, gen=2)
    dev = M.make_split("dev", dev_n, 0)
    confirm = M.make_split("confirm", confirm_n, 0)
    assert M.split_disjoint(g0, g1, g2, dev, confirm)
    twins = []
    for t in M.make_split("confirm", twin_n, 0, families=ROW_FAMILIES):
        w = twin(t, random.Random(t.root))
        if w is not None:
            twins.append(w)
    return g0, g1, g2, dev, confirm, twins


def joint_and_repair(T: Table, tasks: list[M.Task]) -> dict:
    both_ok = dg_only = liq_only = both_bad = 0
    l_fix = l_brk = d_fix = d_brk = dg_err = dg_ok = l_err = l_ok = 0
    for t in tasks:
        da = A.argmax(T.call("dg", t, 0, 2)["lp"])
        la = A.argmax(T.call("liquid", t, 0)["lp"])
        dok, lok = t.regret(da) < 1e-9, t.regret(la) < 1e-9
        both_ok += int(dok and lok)
        dg_only += int(dok and not lok)
        liq_only += int(lok and not dok)
        both_bad += int((not dok) and (not lok))
        lc = A.argmax(T.call("liquid", t, 0, None, prop=da, variant="crit")["lp"])
        dc = A.argmax(T.call("dg", t, 0, 2, prop=la, variant="crit")["lp"])
        lcok, dcok = t.regret(lc) < 1e-9, t.regret(dc) < 1e-9
        if dok:
            dg_ok += 1
            l_brk += int(not lcok)
        else:
            dg_err += 1
            l_fix += int(lcok)
        if lok:
            l_ok += 1
            d_brk += int(not dcok)
        else:
            l_err += 1
            d_fix += int(dcok)
    n = len(tasks)
    return {
        "n": n,
        "joint_matrix": {"both_correct": both_ok / n, "dg_only": dg_only / n, "liquid_only": liq_only / n,
                         "both_wrong": both_bad / n, "exclusive_correctness": (dg_only + liq_only) / n,
                         "disagreement_decisions": sum(
                             A.argmax(T.call("dg", t, 0, 2)["lp"]) != A.argmax(T.call("liquid", t, 0)["lp"])
                             for t in tasks) / n},
        "conditional_repair": {
            "p_liquid_fixes_dg_wrong": l_fix / max(1, dg_err),
            "p_liquid_breaks_dg_right": l_brk / max(1, dg_ok),
            "p_dg_fixes_liquid_wrong": d_fix / max(1, l_err),
            "p_dg_breaks_liquid_right": d_brk / max(1, l_ok),
            "counts": {"dg_wrong": dg_err, "l_fix": l_fix, "dg_right": dg_ok, "l_brk": l_brk,
                       "liq_wrong": l_err, "d_fix": d_fix, "liq_right": l_ok, "d_brk": d_brk},
        },
    }


def calibration_curve(router: C.Router, T: Table, tasks: list[M.Task], hist: dict, n_bins: int = 5) -> dict:
    """Calibration of predicted regret on N0 actions against empirical regret on confirmation tasks."""
    preds, obs = [], []
    for t in tasks:
        dgs, liq = C.node_state(T, t, "N0")
        x = C.features(t, dgs, liq, hist, "N0")
        for a in ("STOP", "DG2", "LIQ", "CRIT"):
            if ("N0", a) not in router.models:
                continue
            pr = router.predict("N0", a, x)
            dec, *_ = C.apply_action(T, t, "N0", a, dgs, liq)
            preds.append(pr)
            obs.append(A.regret_of(t, dec))
    p_arr, o_arr = np.array(preds), np.array(obs)
    edges = np.quantile(p_arr, np.linspace(0, 1, n_bins + 1))
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_arr >= lo) & (p_arr <= hi if i == n_bins - 1 else p_arr < hi)
        if mask.any():
            mp, mo = float(p_arr[mask].mean()), float(o_arr[mask].mean())
            ece += (mask.sum() / len(p_arr)) * abs(mp - mo)
            bins.append({"bin": i, "n": int(mask.sum()), "pred_regret": mp, "empirical_regret": mo})
    return {"ece": float(ece), "brier_mse": float(((p_arr - o_arr) ** 2).mean()), "bins": bins}


def compactification_study(T: Table, train_tasks: list[M.Task], confirm: list[M.Task], twins: list[M.Task]) -> dict:
    row_confirm = [t for t in confirm if t.family in ROW_FAMILIES]
    stores = {
        "quotient_observable": Store(train_tasks, key=lambda t: t.signature),
        "quotient_verified_ceiling": Store(train_tasks, key=lambda t: __import__("quotient").vq_key(t)),
        "shuffled_equivalence_ctrl": Store(train_tasks, key=lambda t: t.signature, shuffle_seed=42),
        "similarity_knn_ctrl": Store(train_tasks, knn=True),
    }

    def eval_store(st: Store, target: list[M.Task]) -> dict:
        hits = ok = 0
        cpu_saved = 0.0
        regrets = []
        for t in target:
            c = st.lookup(t)
            if c is not None:
                hits += 1
                ok += int(t.regret(c) < 1e-9)
                regrets.append(t.regret(c))
                cpu_saved += T.call("dg", t, 0, 2)["cpu"]
            else:
                d = A.argmax(T.call("dg", t, 0, 2)["lp"])
                regrets.append(t.regret(d))
        n = max(1, len(target))
        return {
            "n": len(target),
            "coverage": hits / n,
            "hit_accuracy": ok / max(1, hits),
            "overall_accuracy": sum(r < 1e-9 for r in regrets) / n,
            "overall_regret": float(np.mean(regrets)),
            "cpu_saved_per_task_s": cpu_saved / n,
        }

    twin_stores = {
        "quotient_observable": Store(row_confirm, key=lambda t: t.signature),
        "quotient_verified_ceiling": Store(row_confirm, key=lambda t: __import__("quotient").vq_key(t)),
        "shuffled_equivalence_ctrl": Store(row_confirm, key=lambda t: t.signature, shuffle_seed=42),
        "similarity_knn_ctrl": Store(row_confirm, knn=True),
    }

    return {
        "on_unseen_twins_from_train": {name: eval_store(st, twins) for name, st in stores.items()},
        "on_unseen_twins": {name: eval_store(st, twins) for name, st in twin_stores.items()},
        "on_confirm_row_families": {name: eval_store(st, row_confirm) for name, st in stores.items()},
    }


def export_jsonl(T: Table, router: C.Router, tasks: list[M.Task], out: Path,
                 dg_sha: str, liq_sha: str, lam: float) -> dict:
    """Export DataGoblin-compatible verified post-training JSONL (provenance, costs, receipts; no local paths)."""
    records = []
    for t in tasks:
        perm = M.perm_for(t, 0)
        prompt = t.render(perm)
        T.call("dg", t, 0, 1)
        dg2 = T.call("dg", t, 0, 2)
        T.call("dg", t, 0, 4)
        liq = T.call("liquid", t, 0)
        d_dg2 = A.argmax(dg2["lp"])
        crit = T.call("liquid", t, 0, None, prop=d_dg2, variant="crit")
        stages, trace = router.run(T, t, lam)
        final_dec = stages[-1].decision

        def slot(canon: int, p=perm) -> str:
            return "ABSTAIN" if canon == -1 else LABELS[p.index(canon)]

        # 1) Model decision records (DG r=2, Liquid) + 2) Cross-model repair record + 3) Routed dyad decision
        for model_name, call, depth, kind in (
            ("aleph-1b-q4", dg2, 2, "standalone_decision"),
            ("liquid-lfm3-1.7b-q4km", liq, None, "standalone_decision"),
            ("liquid-lfm3-1.7b-q4km", crit, None, "cross_model_repair"),
        ):
            dec = A.argmax(call["lp"])
            reg = t.regret(dec)
            records.append({
                "schema": "dg-mesh01.posttrain.v1",
                "record_type": kind,
                "split": t.split,
                "generation": t.gen,
                "family": t.family,
                "root": t.root,
                "model_id": model_name,
                "checkpoint_sha256": dg_sha if "aleph" in model_name else liq_sha,
                "recurrence_depth": depth,
                "prompt": prompt,
                "proposed_label": slot(d_dg2) if kind == "cross_model_repair" else None,
                "chosen_label": slot(dec),
                "optimal_label": slot(t.best()),
                "verified_correct": reg < 1e-9,
                "regret": reg,
                "repaired_dg_error": (kind == "cross_model_repair" and t.regret(d_dg2) > 1e-9 and reg < 1e-9),
                "cpu_seconds": call["cpu"],
                "tokens": call["tokens"],
                "verifier_receipt": t.receipt(),
                "explanation": t.explanation,
            })
        records.append({
            "schema": "dg-mesh01.posttrain.v1",
            "record_type": "dyad_routed_decision",
            "split": t.split,
            "generation": t.gen,
            "family": t.family,
            "root": t.root,
            "model_id": "dg-mesh01-dyad-router",
            "checkpoint_sha256": f"{dg_sha[:12]}+{liq_sha[:12]}",
            "recurrence_depth": [s.tag for s in stages],
            "prompt": prompt,
            "chosen_label": slot(final_dec),
            "optimal_label": slot(t.best()),
            "verified_correct": A.regret_of(t, final_dec) < 1e-9,
            "regret": A.regret_of(t, final_dec),
            "cpu_seconds": stages[-1].cpu,
            "tokens": stages[-1].tokens,
            "verifier_receipt": t.receipt(),
            "route_trace": trace,
            "explanation": t.explanation,
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return {
        "path": out.name,
        "records": len(records),
        "verified_correct": sum(r["verified_correct"] for r in records),
        "repaired_errors": sum(r.get("repaired_dg_error", False) for r in records),
    }


def run_analysis(calls_path: Path, out_json: Path, out_jsonl: Path, train_n: int, dev_n: int,
                 confirm_n: int, twin_n: int, dg_sha: str, liq_sha: str) -> dict:
    T = Table(calls_path)
    g0, g1, g2, dev, confirm, twins = build_splits(train_n, dev_n, confirm_n, twin_n)
    all_train = g0 + g1 + g2
    rand_reg = {t.root: A.random_regret_of(t) for t in dev + confirm}

    # Tune Arm B adaptive tau and Arm H selector on dev using all_train
    train_hist = C.history(T, all_train)
    best_tau = min((0.15, 0.30, 0.50, 0.70, 0.90),
                   key=lambda tau: A.evaluate({t.root: A.arm_B(T, t, tau) for t in dev}, dev)["regret"])
    sel = A.Selector()
    sel.fit(T, all_train, hist=train_hist)

    # Fit Arm J (BPD-assisted Router) on all_train with LOO history, sweep lambda for Pareto frontier
    loo = C.loo_history(T, all_train)
    router_full = C.Router()
    router_full.fit(T, all_train, hist_loo=loo)

    lams = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    pareto = []
    for lam in lams:
        st_dev = {t.root: router_full.run(T, t, lam)[0] for t in dev}
        st_con = {t.root: router_full.run(T, t, lam)[0] for t in confirm}
        pareto.append({"lam": lam, "dev": A.evaluate(st_dev, dev), "confirm": A.evaluate(st_con, confirm)})
    best_lam = min(pareto, key=lambda r: r["dev"]["regret"])["lam"]

    # Arms A-K on confirmation set
    arm_stages = {
        "A_dg_fixed": {t.root: A.arm_A(T, t) for t in confirm},
        "B_dg_adaptive": {t.root: A.arm_B(T, t, best_tau) for t in confirm},
        "C_liquid": {t.root: A.arm_C(T, t) for t in confirm},
        "D_dg_dg": {t.root: A.arm_D(T, t) for t in confirm},
        "E_liq_liq": {t.root: A.arm_E(T, t) for t in confirm},
        "F_dg_prop_liq_crit": {t.root: A.arm_F(T, t) for t in confirm},
        "G_liq_prop_dg_crit": {t.root: A.arm_G(T, t) for t in confirm},
        "H_learned_select": {t.root: A.arm_H(T, t, sel, train_hist) for t in confirm},
        "I_iterative_repair": {t.root: A.arm_I(T, t) for t in confirm},
        "J_bpd_router": {t.root: router_full.run(T, t, best_lam)[0] for t in confirm},
    }
    # Arm K: Oracle selector (diagnostic upper bound)
    oracle_stages = {}
    for t in confirm:
        sa, sc = arm_stages["A_dg_fixed"][t.root][-1], arm_stages["C_liquid"][t.root][-1]
        pick = sa if t.regret(sa.decision) <= t.regret(sc.decision) else sc
        oracle_stages[t.root] = [pick]
    arm_stages["K_oracle_bound"] = oracle_stages

    arm_summary = {name: A.evaluate(st, confirm) for name, st in arm_stages.items()}
    per_family = {}
    for fam in M.FAMILIES:
        sub = [t for t in confirm if t.family == fam]
        per_family[fam] = {name: A.evaluate(st, sub) for name, st in arm_stages.items()}

    # Matched-budget comparisons (CPU seconds, tokens, calls)
    cpu_budgets = (2.5, 4.5, 6.5, 9.0, 12.0)
    tok_budgets = (120, 220, 320, 450)
    call_budgets = (1, 2, 3, 4)
    matched = {
        "cpu_seconds": {str(b): {n: A.evaluate_at(st, confirm, b, "cpu", rand_reg) for n, st in arm_stages.items()}
                        for b in cpu_budgets},
        "tokens": {str(b): {n: A.evaluate_at(st, confirm, b, "tokens", rand_reg) for n, st in arm_stages.items()}
                   for b in tok_budgets},
        "calls": {str(b): {n: A.evaluate_at(st, confirm, b, "calls", rand_reg) for n, st in arm_stages.items()}
                  for b in call_budgets},
    }

    # Recursive improvement: 3 bounded generations (Gen 0 -> Gen 1 -> Gen 2), error-targeted vs uniform replay
    r0 = C.Router()
    r0.fit(T, g0, hist_loo=C.loo_history(T, g0))
    ev0 = A.evaluate({t.root: r0.run(T, t, best_lam)[0] for t in confirm}, confirm)

    def gen_step(prev_router: C.Router, pool: list[M.Task], new_batch: list[M.Task], lam: float) -> dict:
        # Error-targeted weights: upweight tasks where prev_router erred or Liquid repaired DG.
        w_err = []
        for t in pool:
            st, _ = prev_router.run(T, t, lam)
            err = A.regret_of(t, st[-1].decision) > 1e-9
            d2 = A.argmax(T.call("dg", t, 0, 2)["lp"])
            crit_lp = T.call("liquid", t, 0, None, prop=d2, variant="crit")["lp"]
            rep = t.regret(d2) > 1e-9 and t.regret(A.argmax(crit_lp)) < 1e-9
            w_err.append(3.0 if (err or rep) else 1.0)
        # Matched training sample count for uniform vs error-targeted replay.
        rng = np.random.default_rng(100 + len(pool))
        n_samp = len(pool)
        u_idx = rng.choice(len(pool), size=n_samp, replace=True)
        p_err = np.array(w_err) / sum(w_err)
        e_idx = rng.choice(len(pool), size=n_samp, replace=True, p=p_err)
        u_tasks = [pool[i] for i in u_idx] + new_batch
        e_tasks = [pool[i] for i in e_idx] + new_batch
        ru, re = C.Router(), C.Router()
        ru.fit(T, u_tasks)
        re.fit(T, e_tasks)
        return {
            "uniform_replay": A.evaluate({t.root: ru.run(T, t, lam)[0] for t in confirm}, confirm),
            "error_targeted_replay": A.evaluate({t.root: re.run(T, t, lam)[0] for t in confirm}, confirm),
            "router_err": re,
        }

    g1_res = gen_step(r0, g0, g1, best_lam)
    g2_res = gen_step(g1_res["router_err"], g0 + g1, g2, best_lam)
    recursive = {
        "gen0": ev0,
        "gen1": {k: v for k, v in g1_res.items() if k != "router_err"},
        "gen2": {k: v for k, v in g2_res.items() if k != "router_err"},
    }

    dataset_meta = export_jsonl(T, router_full, all_train + dev + confirm, out_jsonl, dg_sha, liq_sha, best_lam)
    report = {
        "evidence": "real_weight_cpu_dyad_qualification",
        "splits": {"train_per_gen": len(g0), "dev": len(dev), "confirm": len(confirm), "twins": len(twins)},
        "dev_tuned": {"arm_B_tau": best_tau, "arm_J_lambda": best_lam},
        "arms_confirm": arm_summary,
        "per_family_confirm": per_family,
        "matched_budgets": matched,
        "joint_and_repair_confirm": joint_and_repair(T, confirm),
        "pareto_frontier": pareto,
        "calibration_confirm": calibration_curve(router_full, T, confirm, train_hist),
        "recursive_generations": recursive,
        "compactification_synergy": compactification_study(T, all_train, confirm, twins),
        "dataset_export": dataset_meta,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, default=ROOT / "verified_dyad_dataset.jsonl")
    ap.add_argument("--train-n", type=int, default=2)
    ap.add_argument("--dev-n", type=int, default=2)
    ap.add_argument("--confirm-n", type=int, default=4)
    ap.add_argument("--twin-n", type=int, default=4)
    ap.add_argument("--dg-sha", default="unknown")
    ap.add_argument("--liq-sha", default="3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4")
    a = ap.parse_args()
    rep = run_analysis(a.calls, a.out_json, a.out_jsonl, a.train_n, a.dev_n, a.confirm_n, a.twin_n, a.dg_sha, a.liq_sha)
    print(json.dumps(rep["arms_confirm"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
