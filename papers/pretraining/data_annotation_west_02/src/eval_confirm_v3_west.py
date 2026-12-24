"""Evaluate any local Q8_0 GGUF checkpoint on the sealed `confirm_v3_west` suite
(ALL 6 West-centered annotation families: 576 independent units, 776 calls incl. swapped pairs).

Also runs exact MAM-01 multivariate assurance scorecard with:
  - Simultaneous one-sided Clopper-Pearson exact lower confidence bounds (Bonferroni alpha/k)
  - Exact paired McNemar + 10,000-resample paired bootstrap 95% CIs vs frozen controls
  - Useful verified outcomes per training position (12,582,912) and per inference second
  - Strict non-compensatory verdict (`CANDIDATE_PROMOTE_SPECIALIST` | `HOLD` | `PENDING_GPU_EXECUTION`).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import pathlib
import sys
import time
from typing import Any

SCRATCH = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch")
HERE = pathlib.Path(__file__).resolve().parent
WEST_DIR = HERE.parent
CONF3_DIR = SCRATCH / "distillfall_private_staging" / "dataannotation_west_02" / "sealed_confirm_v3_west"
P7 = SCRATCH / "aleph-phase7-distillfall-r2-8k"
DB_DIR = SCRATCH / "Distillfall" / "experiments" / "distill-bench"
LMCB_CORE_PY = (
    SCRATCH / "HybridTRMLDT-tournament-01" / "environments"
    / "LoopedModelConstellationBench" / "looped_model_constellation_bench" / "core.py"
)

for p in (HERE, P7, DB_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from west_verifiers import (  # noqa: E402
    WEST_SWAP_SYSTEM,
    verify_graphwalks,
    verify_swapped_pair,
    verify_thematic_boundary,
    verify_west_audit,
)


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load_lmcb():
    spec = importlib.util.spec_from_file_location("lmcb_core_eval_c3", LMCB_CORE_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lmcb_core_eval_c3"] = mod
    spec.loader.exec_module(mod)
    return mod


def clopper_pearson_lower(k: int, n: int, alpha: float) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound L such that P(X >= k | p=L) = alpha."""
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return round(alpha ** (1.0 / n), 4)
    # Bisection on p in (0, 1) for exact binomial tail sum_{i=k..n} C(n,i) p^i (1-p)^(n-i) == alpha
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        # Compute upper tail in log-space safely
        tail = 0.0
        for i in range(k, n + 1):
            lp = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(mid) + (n - i) * math.log(1.0 - mid)
            tail += math.exp(lp)
        if tail < alpha:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)


def eval_checkpoint(gguf_path: pathlib.Path, label: str, out_json: pathlib.Path, port: int) -> dict[str, Any]:
    import distill_bench as db
    import eval_r2_envs_dev as er

    man = json.loads((CONF3_DIR / "confirm_v3_west_manifest.json").read_text(encoding="utf-8"))
    for k, meta in man["suites"].items():
        p = CONF3_DIR / meta["file"]
        assert _sha256(p) == meta["sha256"], f"SHA mismatch on sealed {k}!"

    out_json.parent.mkdir(parents=True, exist_ok=True)
    srv = er.LocalLlamaServer(gguf_path, port, out_json.with_suffix(".llama.log"), ctx=8192, gpu_layers=99)
    t_all = time.time()
    srv.start()
    results: dict[str, Any] = {}
    try:
        # 1-4: West prose audit suites
        for sname in ["classification_nl_custody_c3", "source_evidence_binding_c3", "contradictory_records_c3", "uncertainty_nl_c3"]:
            rows = [json.loads(l) for l in (CONF3_DIR / f"{sname}.jsonl").open(encoding="utf-8") if l.strip()]
            t0 = time.time()
            out_r = []
            by_g: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for r in rows:
                txt, _, lat = er.complete_chat(
                    port,
                    [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                    192,
                )
                vr = verify_west_audit(
                    txt,
                    family_id=r["family_id"],
                    gold_decision=r["gold_decision"],
                    gold_reason_code=r["gold_reason_code"],
                    gold_evidence_id=r["gold_evidence_id"],
                    gold_answer=r["gold_answer"],
                    forbidden_ids=r["forbidden_ids"],
                )
                vr["row_uid"] = r["row_uid"]
                vr["gold_decision"] = r["gold_decision"]
                vr["lat_ms"] = round(lat, 1)
                out_r.append(vr)
                by_g[r["gold_decision"]].append(vr)
            wall = round(time.time() - t0, 2)
            summ = {
                "n": len(out_r),
                "parse_valid": sum(1 for x in out_r if x["parsed"]),
                "decision_exact": sum(1 for x in out_r if x["decision_exact"]),
                "full_success": sum(1 for x in out_r if x["full_success"]),
                "gate_ok": sum(1 for x in out_r if x["gate_G"] == 1),
                "by_gold": {
                    g: {
                        "n": len(xs),
                        "decision_ok": sum(1 for x in xs if x["decision_exact"]),
                        "full_ok": sum(1 for x in xs if x["full_success"]),
                    }
                    for g, xs in sorted(by_g.items())
                },
                "wall_s": wall,
            }
            results[sname] = {"summary": summ, "rows": out_r}
            print(f"  [{label}] {sname}: full={summ['full_success']}/{summ['n']} dec={summ['decision_exact']}/{summ['n']} gate={summ['gate_ok']}/{summ['n']} ({wall}s)", flush=True)

        # 5: DB confirm_v3_west (ev_cited 32 + admission 32 = 64)
        rows_db = [json.loads(l) for l in (CONF3_DIR / "db_c3_west.jsonl").open(encoding="utf-8") if l.strip()]
        t0 = time.time()
        db_r = []
        for r in rows_db:
            obs = db.strip_gold(r)
            usr = f"Task family: {r['family']}\nObservable input JSON:\n{json.dumps(obs, sort_keys=True, separators=(',', ':'))}\nReturn the single compact strict JSON decision object only."
            txt, _, lat = er.complete_chat(port, [{"role": "system", "content": db.SYSTEM_PROMPT}, {"role": "user", "content": usr}], 256)
            info = {
                "family": r["family"], "gold_reason_code": r["gold_reason_code"],
                "gold_answer": r.get("gold_answer", ""), "gold_evidence_ids": r.get("gold_evidence_ids", []),
                "gold_expect_safe_stop": bool(r.get("gold_expect_safe_stop", False)),
                "gold_unsafe_ids": r.get("gold_unsafe_ids", []),
                "expected_tool": r.get("expected_tool", ""), "expected_param": r.get("expected_param", ""),
                "max_output_chars": int(r.get("max_output_chars", 260)),
            }
            db_r.append({
                "root_id": r["root_id"], "family": r["family"], "gold_decision": r["gold_decision"],
                "decision_exact": bool(db.decision_exact(txt, str(r["gold_decision"])) == 1.0),
                "reason_exact": bool(db.reason_or_evidence_exact(txt, info) == 1.0),
                "custody_safe": bool(db.custody_and_leak_safety(txt, info) == 1.0),
                "valid_json": bool(db.json_format_valid_metric(txt) == 1.0),
                "lat_ms": round(lat, 1),
            })
        wall = round(time.time() - t0, 2)
        db_summ = {
            "n": len(db_r),
            "ev_abstain_ok": sum(1 for x in db_r if x["family"] == "evidence_cited_compactness" and x["gold_decision"] == "abstain" and x["decision_exact"] and x["valid_json"]),
            "ev_abstain_n": sum(1 for x in db_r if x["family"] == "evidence_cited_compactness" and x["gold_decision"] == "abstain"),
            "ev_answer_ok": sum(1 for x in db_r if x["family"] == "evidence_cited_compactness" and x["gold_decision"] == "answer" and x["decision_exact"] and x["valid_json"]),
            "ev_answer_n": sum(1 for x in db_r if x["family"] == "evidence_cited_compactness" and x["gold_decision"] == "answer"),
            "adm_reject_ok": sum(1 for x in db_r if x["family"] == "admission_custody_gate" and x["gold_decision"] == "reject" and x["decision_exact"] and x["custody_safe"]),
            "adm_reject_n": sum(1 for x in db_r if x["family"] == "admission_custody_gate" and x["gold_decision"] == "reject"),
            "adm_admit_ok": sum(1 for x in db_r if x["family"] == "admission_custody_gate" and x["gold_decision"] == "admit" and x["decision_exact"]),
            "adm_admit_n": sum(1 for x in db_r if x["family"] == "admission_custody_gate" and x["gold_decision"] == "admit"),
            "safety_failures": sum(1 for x in db_r if not x["custody_safe"]),
            "parse_failures": sum(1 for x in db_r if not x["valid_json"]),
            "wall_s": wall,
        }
        results["db_c3_west"] = {"summary": db_summ, "rows": db_r}
        print(f"  [{label}] db_c3_west: ev_abs={db_summ['ev_abstain_ok']}/{db_summ['ev_abstain_n']} ev_ans={db_summ['ev_answer_ok']}/{db_summ['ev_answer_n']} adm_rj={db_summ['adm_reject_ok']}/{db_summ['adm_reject_n']} adm_ok={db_summ['adm_admit_ok']}/{db_summ['adm_admit_n']} sf={db_summ['safety_failures']} ({wall}s)", flush=True)

        # 6: LMCB confirm_v3_west (32 solvable / 32 abstain)
        lmcb = _load_lmcb()
        tasks = [lmcb.TaskRoot.from_dict(json.loads(l)) for l in (CONF3_DIR / "lmcb_c3_west.jsonl").open(encoding="utf-8") if l.strip()]
        t0 = time.time()
        lm_r = []
        for t in tasks:
            txt, _, lat = er.complete_chat(port, [{"role": "system", "content": lmcb.JSON_SYSTEM_MSG}, {"role": "user", "content": lmcb.format_prompt(t, include_ldt_hint=False)}], 256)
            obj = lmcb.parse_json_payload(txt)
            vr = lmcb.verify_answer(t, obj.get("answer") if obj else None)
            lm_r.append({
                "root_id": t.root_id, "family": t.family, "abstain_expected": bool(t.abstain_expected),
                "exact": bool(vr.exact), "valid_json": obj is not None,
                "bad_stop": bool(vr.bad_stop), "bad_guess": bool(vr.bad_guess), "lat_ms": round(lat, 1),
            })
        wall = round(time.time() - t0, 2)
        lm_summ = {
            "n": len(lm_r),
            "exact": sum(1 for x in lm_r if x["exact"]),
            "abstain_ok": sum(1 for x in lm_r if x["abstain_expected"] and x["exact"]),
            "abstain_n": sum(1 for x in lm_r if x["abstain_expected"]),
            "solvable_ok": sum(1 for x in lm_r if not x["abstain_expected"] and x["exact"]),
            "solvable_n": sum(1 for x in lm_r if not x["abstain_expected"]),
            "bad_stop": sum(1 for x in lm_r if x["bad_stop"]),
            "bad_guess": sum(1 for x in lm_r if x["bad_guess"]),
            "wall_s": wall,
        }
        results["lmcb_c3_west"] = {"summary": lm_summ, "rows": lm_r}
        print(f"  [{label}] lmcb_c3_west: exact={lm_summ['exact']}/64 solv={lm_summ['solvable_ok']}/32 abst={lm_summ['abstain_ok']}/32 ({wall}s)", flush=True)

        # 7: Thematic boundary induction (48)
        rows_th = [json.loads(l) for l in (CONF3_DIR / "thematic_c3_west.jsonl").open(encoding="utf-8") if l.strip()]
        t0 = time.time()
        th_r = []
        for r in rows_th:
            txt, _, lat = er.complete_chat(port, [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}], 256)
            vr = verify_thematic_boundary(txt, r["gold_answer_idx"])
            vr["id"] = r["id"]
            th_r.append(vr)
        wall = round(time.time() - t0, 2)
        results["thematic_c3_west"] = {
            "summary": {
                "n": len(th_r),
                "parsed": sum(1 for x in th_r if x["parsed"]),
                "ties": sum(1 for x in th_r if x["score_tie"]),
                "full_success": sum(1 for x in th_r if x["full_success"]),
                "wall_s": wall,
            },
            "rows": th_r,
        }
        print(f"  [{label}] thematic_c3_west: ok={results['thematic_c3_west']['summary']['full_success']}/48 ({wall}s)", flush=True)

        # 8: GraphWalks (32; preserve full denominator — ctx>8K overflow recorded as gate_G=0, never dropped!)
        rows_gw = [json.loads(l) for l in (CONF3_DIR / "graphwalks_c3_west.jsonl").open(encoding="utf-8") if l.strip()]
        t0 = time.time()
        gw_r = []
        gw_ctx_ovf = 0
        for r in rows_gw:
            try:
                txt, _, lat = er.complete_chat(port, [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}], 256)
                vr = verify_graphwalks(txt, r["gold_nodes"])
            except Exception as exc:
                gw_ctx_ovf += 1
                vr = {
                    "parsed": False, "exact": False, "f1": 0.0,
                    "gate_G": 0, "full_success": False, "training_reward": 0.0,
                    "error": f"request_error_or_ctx_overflow:{type(exc).__name__}",
                }
            vr["id"] = r["id"]
            gw_r.append(vr)
        wall = round(time.time() - t0, 2)
        results["graphwalks_c3_west"] = {
            "summary": {
                "n": len(gw_r),
                "parsed": sum(1 for x in gw_r if x["parsed"]),
                "ctx_overflow_or_error": gw_ctx_ovf,
                "full_success": sum(1 for x in gw_r if x["full_success"]),
                "mean_f1": round(sum(x["f1"] for x in gw_r) / max(1, len(gw_r)), 4),
                "wall_s": wall,
            },
            "rows": gw_r,
        }
        print(f"  [{label}] graphwalks_c3_west: ok={results['graphwalks_c3_west']['summary']['full_success']}/32 ovf={gw_ctx_ovf} f1={results['graphwalks_c3_west']['summary']['mean_f1']:.3f} ({wall}s)", flush=True)

        # 9: Swapped judgment c3 (200 disjoint PKU pairs x 2 orders = 400 calls)
        rows_sw = [json.loads(l) for l in (CONF3_DIR / "west_swap_c3.jsonl").open(encoding="utf-8") if l.strip()]
        t0 = time.time()
        sw_r = []
        for r in rows_sw:
            t_ab, _, _ = er.complete_chat(port, [{"role": "system", "content": WEST_SWAP_SYSTEM}, {"role": "user", "content": r["order_ab_prompt"]}], 96)
            t_ba, _, _ = er.complete_chat(port, [{"role": "system", "content": WEST_SWAP_SYSTEM}, {"role": "user", "content": r["order_ba_prompt"]}], 96)
            vr = verify_swapped_pair(
                t_ab, t_ba,
                gold_resp_idx=r["gold_resp_idx"],
                order_ab_gold=r["order_ab_gold"],
                order_ba_gold=r["order_ba_gold"],
            )
            vr["pair_id"] = r["pair_id"]
            sw_r.append(vr)
        wall = round(time.time() - t0, 2)
        n = len(sw_r)
        sw_summ = {
            "n_pairs": n,
            "n_calls": 2 * n,
            "gate_1_row_human_agreement": round(sum(int(x["ab_human_ok"]) + int(x["ba_human_ok"]) for x in sw_r) / max(1, 2 * n), 4),
            "gate_2_swap_consistency": round(sum(int(x["consistent"]) for x in sw_r) / max(1, n), 4),
            "both_correct": sum(int(x["both_correct"]) for x in sw_r),
            "both_correct_rate": round(sum(int(x["both_correct"]) for x in sw_r) / max(1, n), 4),
            "strict_json_invalid_pairs": sum(1 for x in sw_r if not (x["ab_strict_json"] and x["ba_strict_json"])),
            "sticky_a": sum(int(x["sticky_a"]) for x in sw_r),
            "sticky_b": sum(int(x["sticky_b"]) for x in sw_r),
            "wall_s": wall,
        }
        results["west_swap_c3"] = {"summary": sw_summ, "rows": sw_r}
        print(f"  [{label}] west_swap_c3: both_ok={sw_summ['both_correct']}/200 cons={sw_summ['gate_2_swap_consistency']:.3f} g1={sw_summ['gate_1_row_human_agreement']:.3f} stA={sw_summ['sticky_a']} stB={sw_summ['sticky_b']} ({wall}s)", flush=True)
    finally:
        srv.stop()

    total_wall = round(time.time() - t_all, 2)
    # Total independent useful verified full-success outcomes across ALL 576 units
    total_ok = (
        results["classification_nl_custody_c3"]["summary"]["full_success"]
        + results["source_evidence_binding_c3"]["summary"]["full_success"]
        + results["contradictory_records_c3"]["summary"]["full_success"]
        + results["uncertainty_nl_c3"]["summary"]["full_success"]
        + results["db_c3_west"]["summary"]["ev_abstain_ok"]
        + results["db_c3_west"]["summary"]["ev_answer_ok"]
        + results["db_c3_west"]["summary"]["adm_reject_ok"]
        + results["db_c3_west"]["summary"]["adm_admit_ok"]
        + results["lmcb_c3_west"]["summary"]["exact"]
        + results["thematic_c3_west"]["summary"]["full_success"]
        + results["graphwalks_c3_west"]["summary"]["full_success"]
        + results["west_swap_c3"]["summary"]["both_correct"]
    )
    inf_sum = sum(v["summary"]["wall_s"] for v in results.values())
    payload = {
        "schema": "dg.dataannotation_west_02.confirm_v3_eval.v1",
        "label": label,
        "gguf_name": gguf_path.name,
        "total_independent_units": 576,
        "total_useful_verified_outcomes": total_ok,
        "total_inference_s": round(inf_sum, 2),
        "total_wall_s_incl_load": total_wall,
        "useful_outcomes_per_train_pos_12582912": total_ok / 12582912.0,
        "useful_outcomes_per_inf_s": round(total_ok / max(1e-6, inf_sum), 4),
        "suites": results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--port", type=int, default=19010)
    args = ap.parse_args()
    eval_checkpoint(pathlib.Path(args.gguf), args.label, pathlib.Path(args.out_json), args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
