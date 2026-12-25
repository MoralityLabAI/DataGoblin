"""Run AGONIST-04 36-root (6-project) confirmation with dev-calibrated budget & shared pass-1 pairing.

Amendments learned strictly from the 12-root dev pilot (no confirmation data touched):
  1. Raised `target_max_tokens` from 3,072 -> 4,096 (and `combined_token_budget` 10,240 -> 12,288,
     `repair_budget_reserve` 2,800 -> 4,300) uniformly across ALL 4 arms after dev showed 3/12
     (`dataogre_v4_catalyst`) and 6/12 (`agonist_v2_catalyst`) `stop=length` truncations at 3,072.
  2. Shared the exact pass-1 `INTELLECT-4-free` generation between `fixed_prompt` and `generic_critique`
     (which have byte-identical pass-1 prompts!) to eliminate free-API `temp=0.0` MoE non-determinism
     (`7/12` vs `10/12` observed on dev), while charging the full pass-1 tokens to BOTH arms honestly.
  3. Runs `dataogre_v4_catalyst` and `agonist_v2_catalyst` concurrently with the `fixed`/`generic`
     pair (disjoint Tinker clients, per-arm AST dedup ledgers, checkpointed `--resume`, $0.00 billing check).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import tinker
from transformers import AutoTokenizer

PKG_ROOT = Path(__file__).resolve().parents[1]
FREE_HELPERS_DIR = Path(os.environ.get("AGONIST_FREE_HELPERS_DIR", "."))
INKY_TOK_SNAPSHOT = Path(os.environ.get("INKY_TOK_DIR", "."))
for p in (str(PKG_ROOT), str(FREE_HELPERS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import free_api_clients as fc  # noqa: E402

from agonist_bench.agonist04_south import (  # noqa: E402
    AGONIST04_ARMS,
    AGONIST04_RECEIPT_SCHEMA,
    CATALYST_MAX_TOKENS,
    GENERIC_CRITIQUE_CHECKLIST,
    build_agonist04_panel,
    build_catalyst_prompts,
    build_competent_target_prompt,
    build_repair_prompt,
    make_agonist04_preregistration,
    record_to_arch03_episode,
    summarize_agonist04_arm,
    verify_agonist04_candidate,
)
from agonist_bench.arch03_env import DeterministicReplayAdapter  # noqa: E402
from agonist_bench.arch03_frontier import (  # noqa: E402
    analyze_arch03_frontier,
    render_frontier_svg,
)
from agonist_bench.live_portfolio import extract_json_artifact  # noqa: E402
from agonist_bench.uce02_curation_panel import (  # noqa: E402
    holm_bonferroni_adjust,
    project_clustered_paired_bootstrap,
)

CONFIRM_COMBINED_BUDGET = 12_288
CONFIRM_TARGET_MAX_TOKENS = 4_096
CONFIRM_REPAIR_RESERVE = 4_300


def _bounded(res: dict[str, Any]) -> str:
    return str(res.get("text") or "").strip()[:800]


def _run_pass2(
    root: dict[str, Any],
    arm_id: str,
    sys1: str,
    tr1: dict[str, Any],
    ver1: dict[str, Any],
    a1_comb_tok: int,
    *,
    cat_client: Any | None,
    inky_tok: Any | None,
    existing_sigs: set[str],
    existing_vsets: list[frozenset[str]],
) -> tuple[bool, int, float, int, float, dict[str, Any], float]:
    if ver1["valid"] or (a1_comb_tok + CONFIRM_REPAIR_RESERVE > CONFIRM_COMBINED_BUDGET):
        return False, 0, 0.0, 0, 0.0, ver1, 0.0
    cat2_tok = 0
    cat2_ms = 0.0
    crit = ""
    if arm_id == "generic_critique":
        crit = GENERIC_CRITIQUE_CHECKLIST
    elif arm_id in ("dataogre_v4_catalyst", "agonist_v2_catalyst"):
        assert cat_client is not None and inky_tok is not None
        cs2, cu2 = build_catalyst_prompts(
            root, phase="pass2", prev_text=tr1["text"], verifier_reasons=ver1["reasons"]
        )
        cr2 = fc.call_tinker_inky(
            cat_client, inky_tok, cs2, cu2, max_tokens=CATALYST_MAX_TOKENS, effort=0.2, temperature=0.0
        )
        cat2_tok = int(cr2["total_tokens"])
        cat2_ms = float(cr2["wall_ms"])
        crit = _bounded(cr2)
    usr2 = build_repair_prompt(root, ver1["reasons"], tr1["text"], critique_text=crit)
    tr2 = fc.call_intellect4_free(
        sys1, usr2, max_tokens=CONFIRM_TARGET_MAX_TOKENS, reasoning_effort="low", temperature=0.0, max_attempts=6
    )
    obj2 = extract_json_artifact(tr2["text"])
    ver2 = verify_agonist04_candidate(
        obj2 if isinstance(obj2, dict) else None,
        root,
        existing_signatures=existing_sigs,
        existing_var_sets=existing_vsets,
    )
    return (
        True,
        cat2_tok,
        cat2_ms,
        int(tr2["total_tokens"]),
        float(tr2["wall_ms"]),
        ver2,
        float(tr2.get("reported_cost_usd") or 0.0),
    )


def _pack_row(
    root: dict[str, Any],
    arm_id: str,
    tr1: dict[str, Any],
    ver1: dict[str, Any],
    cat1_tok: int,
    cat1_ms: float,
    cat1_txt: str,
    rep_tuple: tuple[bool, int, float, int, float, dict[str, Any], float],
) -> dict[str, Any]:
    rep_att, cat2_tok, cat2_ms, tgt2_tok, tgt2_ms, ver_fin, usd2 = rep_tuple
    a1_comb = cat1_tok + int(tr1["total_tokens"])
    a1_ms = cat1_ms + float(tr1["wall_ms"])
    rep_comb = cat2_tok + tgt2_tok
    rep_ms = cat2_ms + tgt2_ms
    cat_tot = cat1_tok + cat2_tok
    tgt_tot = int(tr1["total_tokens"]) + tgt2_tok
    return {
        "arm_id": arm_id,
        "root_id": root["root_id"],
        "project_id": root["project_id"],
        "split": root["split"],
        "source_suite": root["source_suite"],
        "operator_family": root["operator_family"],
        "attempt1_valid": bool(ver1["valid"]),
        "attempt1_reasons": ver1["reasons"][:8],
        "attempt1_stop_reason": tr1.get("stop_reason"),
        "attempt1_api_error": tr1.get("error"),
        "attempt1_catalyst_note_len": len(cat1_txt),
        "attempt1_combined_tokens": a1_comb,
        "attempt1_wall_ms": round(a1_ms, 1),
        "repair_attempted": rep_att,
        "repair_combined_tokens": rep_comb,
        "repair_wall_ms": round(rep_ms, 1),
        "final_valid": bool(ver_fin["valid"]),
        "final_reasons": ver_fin["reasons"][:8],
        "ast_signature": ver_fin["ast_signature"],
        "effective_value": ver_fin["effective_value"],
        "baseline_spread": ver_fin["baseline_spread"],
        "structural_novelty": ver_fin["structural_novelty"],
        "catalyst_tokens_total": cat_tot,
        "target_tokens_total": tgt_tot,
        "total_combined_tokens": cat_tot + tgt_tot,
        "total_wall_ms": round(a1_ms + rep_ms, 1),
        "reported_cost_usd_i4": round(float(tr1.get("reported_cost_usd") or 0.0) + usd2, 6),
        "over_budget": (cat_tot + tgt_tot) > CONFIRM_COMBINED_BUDGET,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = PKG_ROOT / "reports"
    prereg = make_agonist04_preregistration(
        combined_token_budget=CONFIRM_COMBINED_BUDGET,
        target_max_tokens=CONFIRM_TARGET_MAX_TOKENS,
        catalyst_max_tokens=CATALYST_MAX_TOKENS,
        repair_budget_reserve=CONFIRM_REPAIR_RESERVE,
        share_pass1_fixed_and_generic=True,
    )
    prereg_path = reports_dir / "agonist_04_preregistration_confirm.json"
    prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    panel = build_agonist04_panel()
    roots = [r for r in panel["roots"] if r["split"] == "confirmation"]

    os.environ["TINKER_API_KEY"] = fc._read_key(fc.TINKER_KEY_FILE)
    inky_tok = AutoTokenizer.from_pretrained(str(INKY_TOK_SNAPSHOT), local_files_only=True)
    sc, admin = tinker.ServiceClient(), tinker.AdminClient()
    b0 = fc.get_tinker_billing(admin)
    print(f"[ag04-confirm] Tinker billing before: {b0}", flush=True)

    cat_clients = {
        "dataogre_v4_catalyst": sc.create_sampling_client(
            model_path=prereg["catalyst_uris"]["dataogre_v4_catalyst"]
        ),
        "agonist_v2_catalyst": sc.create_sampling_client(
            model_path=prereg["catalyst_uris"]["agonist_v2_catalyst"]
        ),
    }

    ckpt_path = args.ckpt_dir / "agonist04_confirm_ckpt.json"
    lock = threading.Lock()
    state: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (args.resume and ckpt_path.exists())
        else {"rows_by_arm": {a: [] for a in AGONIST04_ARMS}}
    )

    def _save() -> None:
        with lock:
            ckpt_path.write_text(json.dumps(state), encoding="utf-8")

    def _run_fixed_and_generic_pair() -> None:
        df = state["rows_by_arm"]["fixed_prompt"]
        dg = state["rows_by_arm"]["generic_critique"]
        done_f = {r["root_id"] for r in df}
        done_g = {r["root_id"] for r in dg}
        sigs_f = {r["ast_signature"] for r in df if r["final_valid"] and r.get("ast_signature")}
        sigs_g = {r["ast_signature"] for r in dg if r["final_valid"] and r.get("ast_signature")}
        tp = time.perf_counter()
        for idx, root in enumerate(roots, 1):
            rid = root["root_id"]
            if rid in done_f and rid in done_g:
                continue
            sys1, usr1 = build_competent_target_prompt(root)
            tr1 = fc.call_intellect4_free(
                sys1,
                usr1,
                max_tokens=CONFIRM_TARGET_MAX_TOKENS,
                reasoning_effort="low",
                temperature=0.0,
                max_attempts=6,
            )
            obj1 = extract_json_artifact(tr1["text"])
            if rid not in done_f:
                v1f = verify_agonist04_candidate(
                    obj1 if isinstance(obj1, dict) else None, root, existing_signatures=sigs_f, existing_var_sets=[]
                )
                r2f = _run_pass2(
                    root, "fixed_prompt", sys1, tr1, v1f, int(tr1["total_tokens"]),
                    cat_client=None, inky_tok=None, existing_sigs=sigs_f, existing_vsets=[],
                )
                if r2f[5]["valid"] and r2f[5]["ast_signature"]:
                    sigs_f.add(r2f[5]["ast_signature"])
                row_f = _pack_row(root, "fixed_prompt", tr1, v1f, 0, 0.0, "", r2f)
                with lock:
                    df.append(row_f)
            if rid not in done_g:
                v1g = verify_agonist04_candidate(
                    obj1 if isinstance(obj1, dict) else None, root, existing_signatures=sigs_g, existing_var_sets=[]
                )
                r2g = _run_pass2(
                    root, "generic_critique", sys1, tr1, v1g, int(tr1["total_tokens"]),
                    cat_client=None, inky_tok=None, existing_sigs=sigs_g, existing_vsets=[],
                )
                if r2g[5]["valid"] and r2g[5]["ast_signature"]:
                    sigs_g.add(r2g[5]["ast_signature"])
                row_g = _pack_row(root, "generic_critique", tr1, v1g, 0, 0.0, "", r2g)
                with lock:
                    dg.append(row_g)
            _save()
            if idx % 6 == 0 or idx == len(roots):
                print(
                    f"  [fixed/generic] {idx}/{len(roots)} "
                    f"fix={sum(1 for r in df if r['final_valid'])}/{len(df)} "
                    f"gen={sum(1 for r in dg if r['final_valid'])}/{len(dg)} "
                    f"elapsed={time.perf_counter() - tp:.1f}s",
                    flush=True,
                )

    def _run_catalyst_arm(arm_id: str) -> None:
        rows = state["rows_by_arm"][arm_id]
        done = {r["root_id"] for r in rows}
        sigs = {r["ast_signature"] for r in rows if r["final_valid"] and r.get("ast_signature")}
        ccl = cat_clients[arm_id]
        ta = time.perf_counter()
        for idx, root in enumerate(roots, 1):
            if root["root_id"] in done:
                continue
            cs1, cu1 = build_catalyst_prompts(root, phase="pass1")
            cr1 = fc.call_tinker_inky(
                ccl, inky_tok, cs1, cu1, max_tokens=CATALYST_MAX_TOKENS, effort=0.2, temperature=0.0
            )
            cat1_tok, cat1_ms, cat1_txt = int(cr1["total_tokens"]), float(cr1["wall_ms"]), _bounded(cr1)
            sys1, usr1 = build_competent_target_prompt(root, catalyst_note=cat1_txt)
            tr1 = fc.call_intellect4_free(
                sys1,
                usr1,
                max_tokens=CONFIRM_TARGET_MAX_TOKENS,
                reasoning_effort="low",
                temperature=0.0,
                max_attempts=6,
            )
            obj1 = extract_json_artifact(tr1["text"])
            ver1 = verify_agonist04_candidate(
                obj1 if isinstance(obj1, dict) else None, root, existing_signatures=sigs, existing_var_sets=[]
            )
            r2 = _run_pass2(
                root, arm_id, sys1, tr1, ver1, cat1_tok + int(tr1["total_tokens"]),
                cat_client=ccl, inky_tok=inky_tok, existing_sigs=sigs, existing_vsets=[],
            )
            if r2[5]["valid"] and r2[5]["ast_signature"]:
                sigs.add(r2[5]["ast_signature"])
            row = _pack_row(root, arm_id, tr1, ver1, cat1_tok, cat1_ms, cat1_txt, r2)
            with lock:
                rows.append(row)
            _save()
            if idx % 6 == 0 or idx == len(roots):
                print(
                    f"  [{arm_id}] {idx}/{len(roots)} "
                    f"a1={sum(1 for r in rows if r['attempt1_valid'])}/{len(rows)} "
                    f"fin={sum(1 for r in rows if r['final_valid'])}/{len(rows)} "
                    f"elapsed={time.perf_counter() - ta:.1f}s",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(_run_fixed_and_generic_pair),
            ex.submit(_run_catalyst_arm, "dataogre_v4_catalyst"),
            ex.submit(_run_catalyst_arm, "agonist_v2_catalyst"),
        ]
        for f in futs:
            f.result()

    b1 = fc.get_tinker_billing(admin)
    delta_usd = round(b1["estimated_cost_usd"] - b0["estimated_cost_usd"], 6)
    print(f"[ag04-confirm] Tinker billing after: {b1} delta_usd={delta_usd}", flush=True)

    summaries = {
        arm: summarize_agonist04_arm(sorted(state["rows_by_arm"][arm], key=lambda x: x["root_id"]))
        for arm in AGONIST04_ARMS
    }

    def _cf(arm: str) -> list[dict[str, Any]]:
        return sorted(
            [
                {**r, "task_id": r["root_id"], "project": r["project_id"],
                 "complete_num": 1.0 if r["final_valid"] else 0.0,
                 "a1_num": 1.0 if r["attempt1_valid"] else 0.0}
                for r in state["rows_by_arm"][arm]
            ],
            key=lambda x: x["root_id"],
        )

    cf = {a: _cf(a) for a in AGONIST04_ARMS}
    contrasts_fin = {
        "agonist_v2_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
            cf["agonist_v2_catalyst"], cf["fixed_prompt"], metric_key="complete_num", n_boot=10_000, seed=20261225
        ),
        "agonist_v2_catalyst_vs_generic_critique": project_clustered_paired_bootstrap(
            cf["agonist_v2_catalyst"], cf["generic_critique"], metric_key="complete_num", n_boot=10_000, seed=20261225
        ),
        "dataogre_v4_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
            cf["dataogre_v4_catalyst"], cf["fixed_prompt"], metric_key="complete_num", n_boot=10_000, seed=20261225
        ),
        "dataogre_v4_catalyst_vs_generic_critique": project_clustered_paired_bootstrap(
            cf["dataogre_v4_catalyst"], cf["generic_critique"], metric_key="complete_num", n_boot=10_000, seed=20261225
        ),
    }
    holm_fin = holm_bonferroni_adjust({k: v["p_two_sided_boot"] for k, v in contrasts_fin.items()}, alpha=0.05)
    contrasts_a1 = {
        "agonist_v2_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
            cf["agonist_v2_catalyst"], cf["fixed_prompt"], metric_key="a1_num", n_boot=10_000, seed=20261225
        ),
        "dataogre_v4_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
            cf["dataogre_v4_catalyst"], cf["fixed_prompt"], metric_key="a1_num", n_boot=10_000, seed=20261225
        ),
    }
    contrasts_gen_vs_fix = project_clustered_paired_bootstrap(
        cf["generic_critique"], cf["fixed_prompt"], metric_key="complete_num", n_boot=10_000, seed=20261225
    )

    base_by = {r["root_id"]: r for r in cf["fixed_prompt"]}
    eps_by_arm = {
        arm: [
            record_to_arch03_episode(
                r,
                baseline_row=base_by[r["root_id"]],
                target_pin="PrimeIntellect/INTELLECT-4-free",
                catalyst_pin=prereg["catalyst_uris"].get(arm, arm),
            )
            for r in cf[arm]
        ]
        for arm in AGONIST04_ARMS
    }
    rep_audit = DeterministicReplayAdapter().replay_stream([e for es in eps_by_arm.values() for e in es])
    assert rep_audit["all_valid"] and rep_audit["model_calls_made"] == 0
    nbr = {a: [b for b in AGONIST04_ARMS if b != a] for a in AGONIST04_ARMS}
    frontier = analyze_arch03_frontier(
        eps_by_arm,
        nbr,
        cost_coord="total_tokens",
        alpha=0.05,
        n_boot=10_000,
        seed=20261225,
        stated_budget_note=(
            "AGONIST-04 South confirmation (n=36, 6 disjoint projects, target=INTELLECT-4-free, "
            "all catalyst+target+failed tokens charged, ceiling=12,288, shared pass-1 fixed/generic)."
        ),
    )

    out = {
        "schema": AGONIST04_RECEIPT_SCHEMA,
        "captured_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prereg_hashes": prereg["hashes"],
        "budget": prereg["budget"],
        "gpu_compute_used": 0,
        "tinker_delta_usd": delta_usd,
        "i4_cost_usd_total": round(
            sum(r["reported_cost_usd_i4"] for arm in AGONIST04_ARMS for r in state["rows_by_arm"][arm]), 6
        ),
        "summaries": {"confirmation": summaries},
        "confirmation_contrasts_after_repair": {k: {**v, "holm": holm_fin[k]} for k, v in contrasts_fin.items()},
        "confirmation_contrasts_first_pass": contrasts_a1,
        "generic_critique_vs_fixed_prompt_repair_only": contrasts_gen_vs_fix,
        "arch03_replay_integrity": {
            "n_episodes": rep_audit["n_episodes"],
            "n_valid": rep_audit["n_valid"],
            "all_valid": rep_audit["all_valid"],
            "model_calls_made": rep_audit["model_calls_made"],
        },
        "arch03_mam02_frontier": frontier,
        "wall_s": round(time.perf_counter() - t0, 2),
        "rows_by_arm": {a: sorted(state["rows_by_arm"][a], key=lambda x: x["root_id"]) for a in AGONIST04_ARMS},
    }
    (reports_dir / "agonist_04_eval_receipt.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    render_frontier_svg(
        frontier,
        reports_dir / "agonist_04_frontier.svg",
        title="AGONIST-04: South Catalyst vs Fixed & Generic Critique (n=36, 6 Projects)",
    )
    print(f"[ag04-confirm DONE] wall={out['wall_s']}s delta_usd={delta_usd}", flush=True)


if __name__ == "__main__":
    main()
