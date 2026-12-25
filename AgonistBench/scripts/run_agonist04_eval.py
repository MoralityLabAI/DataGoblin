"""Run AGONIST-04 South-bench evaluation ($0.00 free tier, 0 MiB GPU VRAM, resumable & audited).

Compares 4 arms on identical stronger target `PrimeIntellect/INTELLECT-4-free`, identical fresh
project-disjoint roots (`dev=12`, `confirmation=36`), identical combined token budget (`10,240`),
and identical correction opportunities (`max_corrections=1`):
  1. `fixed_prompt`          — competent declarative-IR baseline
  2. `generic_critique`      — rule-independent fixed checklist on failure (tokens charged)
  3. `dataogre_v4_catalyst`  — compact `data-ogre-04-west-r32-final` (tokens charged)
  4. `agonist_v2_catalyst`   — compact `agonist-v2-raw-inky-r16-s20261223` (tokens charged)

Separates first-pass (`attempt 1`) gain, repair recovery (`attempt 2 | failed 1`), and total
post-repair gain; projects all confirmation episodes into `ARCH-03` `EpisodeRecord`s, verifies
model-free replay, and computes `MAM-02` 3D frontier `(U, R, -C)` with 6-project cluster CIs
and exact sign-flip permutation p-values.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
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
    COMBINED_TOKEN_BUDGET,
    GENERIC_CRITIQUE_CHECKLIST,
    REPAIR_BUDGET_RESERVE,
    TARGET_MAX_TOKENS,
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


def _cat_text_bounded(res: dict[str, Any]) -> str:
    txt = str(res.get("text") or "").strip()
    if not txt:
        return ""
    return txt[:800]


def _run_one_episode(
    root: dict[str, Any],
    arm_id: str,
    *,
    cat_client: Any | None,
    inky_tok: Any | None,
    existing_sigs: set[str],
    existing_vsets: list[frozenset[str]],
) -> dict[str, Any]:
    # --- PASS 1 (catalyst optional + target) ---
    cat1_tok = 0
    cat1_ms = 0.0
    cat1_note = ""
    if arm_id in ("dataogre_v4_catalyst", "agonist_v2_catalyst"):
        assert cat_client is not None and inky_tok is not None
        cs1, cu1 = build_catalyst_prompts(root, phase="pass1")
        cr1 = fc.call_tinker_inky(
            cat_client, inky_tok, cs1, cu1, max_tokens=CATALYST_MAX_TOKENS, effort=0.2, temperature=0.0
        )
        cat1_tok = int(cr1["total_tokens"])
        cat1_ms = float(cr1["wall_ms"])
        cat1_note = _cat_text_bounded(cr1)

    sys1, usr1 = build_competent_target_prompt(root, catalyst_note=cat1_note)
    tr1 = fc.call_intellect4_free(
        sys1, usr1, max_tokens=TARGET_MAX_TOKENS, reasoning_effort="low", temperature=0.0, max_attempts=5
    )
    tgt1_tok = int(tr1["total_tokens"])
    tgt1_ms = float(tr1["wall_ms"])
    a1_comb_tok = cat1_tok + tgt1_tok
    a1_wall_ms = cat1_ms + tgt1_ms

    obj1 = extract_json_artifact(tr1["text"])
    ver1 = verify_agonist04_candidate(
        obj1 if isinstance(obj1, dict) else None,
        root,
        existing_signatures=existing_sigs,
        existing_var_sets=existing_vsets,
    )

    # --- PASS 2 (strictly conditional on failure AND remaining combined budget) ---
    rep_att = False
    cat2_tok = 0
    cat2_ms = 0.0
    tgt2_tok = 0
    tgt2_ms = 0.0
    ver_fin = ver1
    if (not ver1["valid"]) and (a1_comb_tok + REPAIR_BUDGET_RESERVE <= COMBINED_TOKEN_BUDGET):
        rep_att = True
        crit_txt = ""
        if arm_id == "generic_critique":
            crit_txt = GENERIC_CRITIQUE_CHECKLIST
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
            crit_txt = _cat_text_bounded(cr2)

        usr2 = build_repair_prompt(root, ver1["reasons"], tr1["text"], critique_text=crit_txt)
        tr2 = fc.call_intellect4_free(
            sys1, usr2, max_tokens=TARGET_MAX_TOKENS, reasoning_effort="low", temperature=0.0, max_attempts=5
        )
        tgt2_tok = int(tr2["total_tokens"])
        tgt2_ms = float(tr2["wall_ms"])
        obj2 = extract_json_artifact(tr2["text"])
        ver_fin = verify_agonist04_candidate(
            obj2 if isinstance(obj2, dict) else None,
            root,
            existing_signatures=existing_sigs,
            existing_var_sets=existing_vsets,
        )

    rep_comb_tok = cat2_tok + tgt2_tok
    rep_wall_ms = cat2_ms + tgt2_ms
    cat_tot = cat1_tok + cat2_tok
    tgt_tot = tgt1_tok + tgt2_tok
    if ver_fin["valid"] and ver_fin["ast_signature"]:
        existing_sigs.add(ver_fin["ast_signature"])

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
        "attempt1_combined_tokens": a1_comb_tok,
        "attempt1_wall_ms": round(a1_wall_ms, 1),
        "repair_attempted": rep_att,
        "repair_combined_tokens": rep_comb_tok,
        "repair_wall_ms": round(rep_wall_ms, 1),
        "final_valid": bool(ver_fin["valid"]),
        "final_reasons": ver_fin["reasons"][:8],
        "ast_signature": ver_fin["ast_signature"],
        "effective_value": ver_fin["effective_value"],
        "baseline_spread": ver_fin["baseline_spread"],
        "structural_novelty": ver_fin["structural_novelty"],
        "catalyst_tokens_total": cat_tot,
        "target_tokens_total": tgt_tot,
        "total_combined_tokens": cat_tot + tgt_tot,
        "total_wall_ms": round(a1_wall_ms + rep_wall_ms, 1),
        "reported_cost_usd_i4": round(float(tr1.get("reported_cost_usd") or 0.0), 6),
        "over_budget": (cat_tot + tgt_tot) > COMBINED_TOKEN_BUDGET,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "confirmation", "both"), default="both")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    prereg = make_agonist04_preregistration()
    panel = build_agonist04_panel()
    reports_dir = PKG_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save frozen preregistration once.
    prereg_path = reports_dir / "agonist_04_preregistration.json"
    if not prereg_path.exists():
        prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    os.environ["TINKER_API_KEY"] = fc._read_key(fc.TINKER_KEY_FILE)
    inky_tok = AutoTokenizer.from_pretrained(str(INKY_TOK_SNAPSHOT), local_files_only=True)
    sc, admin = tinker.ServiceClient(), tinker.AdminClient()
    b0 = fc.get_tinker_billing(admin)
    print(f"[ag04] Tinker billing before: {b0}", flush=True)

    cat_clients = {
        "dataogre_v4_catalyst": sc.create_sampling_client(
            model_path=prereg["catalyst_uris"]["dataogre_v4_catalyst"]
        ),
        "agonist_v2_catalyst": sc.create_sampling_client(
            model_path=prereg["catalyst_uris"]["agonist_v2_catalyst"]
        ),
    }

    target_splits = ("dev", "confirmation") if args.split == "both" else (args.split,)
    roots_sel = [r for r in panel["roots"] if r["split"] in target_splits]

    ckpt_path = args.ckpt_dir / "agonist04_ckpt.json"
    state: dict[str, Any] = (
        json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (args.resume and ckpt_path.exists())
        else {"rows_by_arm": {}}
    )

    for arm_id in AGONIST04_ARMS:
        done_rows: list[dict[str, Any]] = state["rows_by_arm"].get(arm_id, [])
        done_keys = {(r["root_id"], r["split"]) for r in done_rows}
        # Anti-clone AST signature dedup ledger maintained independently per arm!
        sigs_seen = {r["ast_signature"] for r in done_rows if r["final_valid"] and r.get("ast_signature")}
        vsets_seen: list[frozenset[str]] = []
        ta0 = time.perf_counter()
        for idx, root in enumerate(roots_sel, 1):
            if (root["root_id"], root["split"]) in done_keys:
                continue
            res = _run_one_episode(
                root,
                arm_id,
                cat_client=cat_clients.get(arm_id),
                inky_tok=inky_tok if arm_id in cat_clients else None,
                existing_sigs=sigs_seen,
                existing_vsets=vsets_seen,
            )
            done_rows.append(res)
            state["rows_by_arm"][arm_id] = done_rows
            ckpt_path.write_text(json.dumps(state), encoding="utf-8")
            if idx % 6 == 0 or idx == len(roots_sel):
                a1_n = sum(1 for r in done_rows if r["attempt1_valid"])
                fin_n = sum(1 for r in done_rows if r["final_valid"])
                print(
                    f"  [{arm_id}] {len(done_rows)}/{len(roots_sel)} "
                    f"a1={a1_n} fin={fin_n} elapsed={time.perf_counter() - ta0:.1f}s",
                    flush=True,
                )

    b1 = fc.get_tinker_billing(admin)
    delta_usd = round(b1["estimated_cost_usd"] - b0["estimated_cost_usd"], 6)
    print(f"[ag04] Tinker billing after: {b1} delta_usd={delta_usd}", flush=True)

    # Summarize per split and compute primary Holm-Bonferroni + exact sign-flip + ARCH-03 MAM-02 frontier!
    summaries = {
        sp: {
            arm: summarize_agonist04_arm([r for r in state["rows_by_arm"][arm] if r["split"] == sp])
            for arm in AGONIST04_ARMS
        }
        for sp in target_splits
    }

    out: dict[str, Any] = {
        "schema": AGONIST04_RECEIPT_SCHEMA,
        "captured_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prereg_hashes": prereg["hashes"],
        "gpu_compute_used": 0,
        "tinker_delta_usd": delta_usd,
        "i4_cost_usd_total": round(
            sum(r["reported_cost_usd_i4"] for arm in AGONIST04_ARMS for r in state["rows_by_arm"][arm]), 6
        ),
        "summaries": summaries,
        "wall_s": round(time.perf_counter() - t0, 2),
        "rows_by_arm": state["rows_by_arm"],
    }

    if "confirmation" in target_splits:
        def _cf(arm: str) -> list[dict[str, Any]]:
            return sorted(
                [
                    {**r, "project": r["project_id"], "complete_num": 1.0 if r["final_valid"] else 0.0,
                     "a1_num": 1.0 if r["attempt1_valid"] else 0.0}
                    for r in state["rows_by_arm"][arm]
                    if r["split"] == "confirmation"
                ],
                key=lambda x: x["root_id"],
            )

        cf = {a: _cf(a) for a in AGONIST04_ARMS}
        contrasts_final = {
            "agonist_v2_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
                cf["agonist_v2_catalyst"], cf["fixed_prompt"], metric_key="complete_num", n_boot=10_000, seed=20261225
            ),
            "agonist_v2_catalyst_vs_generic_critique": project_clustered_paired_bootstrap(
                cf["agonist_v2_catalyst"], cf["generic_critique"],
                metric_key="complete_num", n_boot=10_000, seed=20261225,
            ),
            "dataogre_v4_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
                cf["dataogre_v4_catalyst"], cf["fixed_prompt"], metric_key="complete_num", n_boot=10_000, seed=20261225
            ),
            "dataogre_v4_catalyst_vs_generic_critique": project_clustered_paired_bootstrap(
                cf["dataogre_v4_catalyst"], cf["generic_critique"],
                metric_key="complete_num", n_boot=10_000, seed=20261225,
            ),
        }
        holm_fin = holm_bonferroni_adjust({k: v["p_two_sided_boot"] for k, v in contrasts_final.items()}, alpha=0.05)
        contrasts_a1 = {
            "agonist_v2_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
                cf["agonist_v2_catalyst"], cf["fixed_prompt"], metric_key="a1_num", n_boot=10_000, seed=20261225
            ),
            "dataogre_v4_catalyst_vs_fixed_prompt": project_clustered_paired_bootstrap(
                cf["dataogre_v4_catalyst"], cf["fixed_prompt"], metric_key="a1_num", n_boot=10_000, seed=20261225
            ),
        }
        out["confirmation_contrasts_after_repair"] = {k: {**v, "holm": holm_fin[k]} for k, v in contrasts_final.items()}
        out["confirmation_contrasts_first_pass"] = contrasts_a1

        # Build ARCH-03 EpisodeRecords + model-free replay + MAM-02 3D frontier!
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
                "AGONIST-04 South-bench confirmation (n=36, 6 disjoint projects, target=INTELLECT-4-free, "
                "all catalyst + target + failed tokens charged, baseline=fixed_prompt)."
            ),
        )
        out["arch03_replay_integrity"] = {
            "n_episodes": rep_audit["n_episodes"],
            "n_valid": rep_audit["n_valid"],
            "all_valid": rep_audit["all_valid"],
            "model_calls_made": rep_audit["model_calls_made"],
        }
        out["arch03_mam02_frontier"] = frontier
        render_frontier_svg(
            frontier,
            reports_dir / "agonist_04_frontier.svg",
            title="AGONIST-04: South Catalyst Evaluation (MAM-02 3D Frontier, n=36, 6 Projects)",
        )

    out_name = (
        "agonist_04_eval_receipt.json"
        if "confirmation" in target_splits
        else "agonist_04_dev_pilot_receipt.json"
    )
    (reports_dir / out_name).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[ag04 DONE] wrote {out_name} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
