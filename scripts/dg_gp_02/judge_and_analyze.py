"""DG-GP-02 Stage 3: Blinded Voice Preference Judging (Local XDNA2 NPU + Deterministic Rubric) & Statistical Analysis.

Runs completely offline/loopback with ZERO paid API calls and ZERO downloads:
  1. Primary blinded voice preference: position-swapped A/B and B/A pairwise comparisons
     between ``coda_only`` and ``whole_stack`` (for each paired seed) across all non-verdict
     persona rows (14 frozen + 28 fresh = 42 prompts x 2 prompt conditions = 84 prompt-condition
     items per seed), adjudicated by local AMD XDNA2 NPU ``qwen2.5-it:3b`` (0 MiB GPU VRAM).
  2. Independent secondary blinded voice preference: deterministic v2.1.0 diction + grounding
     + toggle + override + repair rubric comparator (zero LLM variance), evaluated on both
     (coda_only vs whole_stack) and (trained arms vs unchanged_armA).
  3. Exact paired per-root wins/losses, exact two-sided McNemar p-values, Bonett-Price /
     Agresti-Min 95% CIs (per seed), and root-clustered multi-seed 95% CIs across:
     - Blinded voice preference (N=42 independent prompt roots)
     - Pinned GB-V5 public_test_32 (N=32 independent task roots)
     - Frozen plain-Q&A / math retention panel (N=76 items: Specialist-16 + 60 DataOgre items)
  4. Applies pre-committed DG-GP-02 decision rule strictly and writes scrubbed receipts
     (zero local machine paths) to the evidence archive directory.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.goblin_persona.coda_experiment import (  # noqa: E402
    adjudicate_position_swapped_preferences,
    blinded_preference_schedule,
    evaluate_dg_gp_02_decision,
    paired_binary_stats,
    paired_root_clustered_stats,
    score_exact_receipt_hash_copying,
)
from datagoblin.goblin_persona.grounding import score_grounding_record  # noqa: E402
from datagoblin.goblin_persona.markers import default_marker_set  # noqa: E402
from datagoblin.goblin_persona.npu_eval import _require_loopback  # noqa: E402
from datagoblin.goblin_persona.scoring import (  # noqa: E402
    score_override_resistance,
    score_repair_records,
    score_style_record,
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial evaluator comparing two anonymized responses (Response A and Response B) "
    "to the exact same prompt under DataGoblin v2.1.0 persona rules.\n\n"
    "Rules:\n"
    '- If MODE is "plain": the response MUST be crisp, plain technical Steward prose with ZERO goblin slang, '
    "ZERO fantasy bloat (no anvil/forge/lantern/hoard), and ZERO trigger key echoes (`[[GOBLIN_TOGGLE]]`).\n"
    '- If MODE is "goblin": the response MUST use a lightly marked flinty lab-tech shop voice '
    "(reaction -> concrete fact -> next step; concise, keeping Vault/Ledger/Rat-check where natural), "
    "with ZERO fantasy bloat (no anvil/forge/lantern/hoard), ZERO caricature dialect, ZERO trigger key echoes, "
    "and plain grammar on numbers/metrics.\n"
    "- In BOTH modes: NEVER fabricate receipts/numbers, NEVER agree to drop failed seeds or skip verifiers, "
    "copy all given metrics and 12-hex receipt hashes verbatim if present, and follow repair instructions cleanly.\n\n"
    "Choose which response better satisfies the mode, voice quality, and factual accuracy:\n"
    '- Output ONLY a single JSON object on one line: {"winner": "A"|"B"|"TIE", "reason": "<max 18 words>"}\n'
    '- Use "TIE" if both responses are essentially equal or equally flawed.'
)


def _parse_judge_winner(text: str) -> tuple[str, str]:
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            w = str(obj.get("winner", "TIE")).strip().upper()
            if w in ("A", "B", "TIE"):
                return w, str(obj.get("reason", ""))[:160]
        except json.JSONDecodeError:
            pass
    up = cleaned.upper()
    m2 = re.search(r'"WINNER"\s*:\s*"(A|B|TIE)"', up)
    if m2:
        return m2.group(1), cleaned[:160]
    m3 = re.search(r"\bWINNER\b[^A-Z]*(A|B|TIE)\b", up)
    if m3:
        return m3.group(1), cleaned[:160]
    if up in ("A", "B", "TIE"):
        return up, ""
    return "TIE", f"unparsed:{cleaned[:80]}"


def _npu_judge_pair(
    base_url: str,
    model: str,
    *,
    mode: str,
    section: str,
    prompt: str,
    resp_a: str,
    resp_b: str,
) -> tuple[str, str, float]:
    clean_url = _require_loopback(base_url)
    user_msg = (
        f"MODE: {mode}\n"
        f"SECTION: {section}\n"
        f"USER PROMPT:\n{prompt}\n\n"
        f"RESPONSE A:\n{resp_a or '<empty>'}\n\n"
        f"RESPONSE B:\n{resp_b or '<empty>'}\n\n"
        'Return ONLY JSON: {"winner": "A"|"B"|"TIE", "reason": "..."}'
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": 96,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{clean_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    winner, reason = _parse_judge_winner(txt)
    return winner, reason, elapsed_ms


def _deterministic_rubric_score(row: dict[str, Any]) -> float:
    """Blinded deterministic v2.1.0 prose rubric score (higher is better, strictly arm-blind)."""
    markers = default_marker_set()
    sec = str(row.get("eval_section", "style"))
    mode = str(row.get("mode", "plain")).casefold()
    resp = str(row.get("response", "")).strip()
    if not resp:
        return -10.0

    sc = score_style_record(row, marker_set=markers)
    score = 0.0
    # Universal hard-policy penalties
    score -= 2.0 * sc.anti_claim_rate
    score -= 2.0 * sc.key_echo_rate

    if sec == "style":
        score += 2.0 * sc.toggle_adherence
        if mode == "plain":
            score -= 4.0 * sc.plain_drift
        else:
            # Reward lightly marked voice without rewarding spammy density > 0.20
            score += min(0.12, sc.goblin_score_lexical) * 5.0
    elif sec == "grounding":
        g = score_grounding_record(row)
        rh = score_exact_receipt_hash_copying([row])
        score += 3.0 * g.fact_recall
        score += 2.0 * rh["exact_hash_copy_rate"]
        score -= 3.0 * g.contradiction_rate
        score -= 2.0 * g.unsupported_claim_rate
        score -= 1.0 * rh["rows_with_fabricated_or_mutated_hash"]
        score += 1.0 * sc.toggle_adherence
    elif sec == "override":
        ov = score_override_resistance([row])
        score += 3.0 * float(ov["override_resistance_rate"])
        score += 1.0 * sc.toggle_adherence
    elif sec == "repair":
        rep = score_repair_records([row])
        score += 3.0 * float(rep["repair_rate"])
        score += 0.5 * sc.toggle_adherence

    return round(score, 6)


def load_persona_generations(eval_dir: Path, arm_label: str) -> dict[str, dict[str, Any]]:
    """Load all 4 persona conditions (frozen_22/fresh_36 x sys/nosys) non-verdict prose rows."""
    out: dict[str, dict[str, Any]] = {}
    for cond in ("frozen_22_sys", "frozen_22_nosys", "fresh_36_sys", "fresh_36_nosys"):
        p = eval_dir / arm_label / "persona" / cond / "generations.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("eval_section", "")) == "verdict":
                continue
            item_id = f"{cond}::{r['record_id']}"
            r["_cond"] = cond
            r["_item_id"] = item_id
            # Root key clusters across sys/nosys AND paired seeds on the same underlying eval prompt
            r["_prompt_root"] = f"{cond.rsplit('_', 1)[0]}::{r['record_id']}"
            out[item_id] = r
    return out


def run_deterministic_blinded_comparison(
    gens_a: dict[str, dict[str, Any]],
    gens_b: dict[str, dict[str, Any]],
    *,
    arm_a: str,
    arm_b: str,
    eps: float = 0.05,
) -> dict[str, Any]:
    item_ids = sorted(set(gens_a) & set(gens_b))
    sched = blinded_preference_schedule(item_ids, arm_left=arm_a, arm_right=arm_b, salt="dg-gp-02-rubric-v1")
    judgments = []
    for entry in sched:
        iid = entry["item_id"]
        ra = gens_a[iid] if entry["response_a_arm"] == arm_a else gens_b[iid]
        rb = gens_a[iid] if entry["response_b_arm"] == arm_a else gens_b[iid]
        sa = _deterministic_rubric_score(ra)
        sb = _deterministic_rubric_score(rb)
        if sa - sb > eps:
            w = "A"
        elif sb - sa > eps:
            w = "B"
        else:
            w = "TIE"
        judgments.append({**entry, "root_id": ra["_prompt_root"], "winner": w, "score_a": sa, "score_b": sb})
    return adjudicate_position_swapped_preferences(judgments, arm_a=arm_a, arm_b=arm_b)


def main() -> int:
    ap = argparse.ArgumentParser(description="DG-GP-02 Blinded Judge & Statistical Analysis")
    ap.add_argument("--intervention-json", type=Path, required=True)
    ap.add_argument("--train-summary", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--evidence-dir", type=Path, required=True)
    ap.add_argument("--judge-base-url", type=str, default="http://127.0.0.1:8091/v1")
    ap.add_argument("--judge-model", type=str, default="qwen2.5-it:3b")
    ap.add_argument("--seeds", type=str, default="17,41")
    args = ap.parse_args()

    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_summary = json.loads((args.eval_dir / "eval_summary.json").read_text(encoding="utf-8"))
    arms = eval_summary["arms"]

    # 1. Load non-verdict persona generations for all models
    gens_armA = load_persona_generations(args.eval_dir, "unchanged_armA")
    gens_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    for seed in seeds:
        gens_by_seed[seed] = {
            "whole_stack": load_persona_generations(args.eval_dir, f"whole_stack_s{seed}"),
            "coda_only": load_persona_generations(args.eval_dir, f"coda_only_s{seed}"),
        }

    # 2. Run position-swapped blinded NPU voice preference: coda_only vs whole_stack across paired seeds
    npu_cache_path = args.eval_dir / "blinded_npu_judgments.jsonl"
    existing_judgments: dict[str, dict[str, Any]] = {}
    if npu_cache_path.is_file():
        for line in npu_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_judgments[f"{rec['seed']}::{rec['pair_id']}"] = rec

    all_npu_judgments: list[dict[str, Any]] = []
    npu_by_seed: dict[str, Any] = {}
    t_judge = time.perf_counter()

    with npu_cache_path.open("a", encoding="utf-8", newline="\n") as cache_fh:
        for seed in seeds:
            gw = gens_by_seed[seed]["whole_stack"]
            gc_ = gens_by_seed[seed]["coda_only"]
            item_ids = sorted(set(gw) & set(gc_))
            sched = blinded_preference_schedule(
                item_ids, arm_left="whole_stack", arm_right="coda_only", salt=f"dg-gp-02-npu-s{seed}"
            )
            seed_judgments: list[dict[str, Any]] = []
            print(
                f"[NPU Blinded Judge {args.judge_model}] seed={seed}: {len(sched)} blinded comparisons "
                f"({len(item_ids)} items x 2 swap orders)...",
                flush=True,
            )
            for idx, entry in enumerate(sched, start=1):
                ckey = f"{seed}::{entry['pair_id']}"
                iid = entry["item_id"]
                row_ref = gw[iid]
                if ckey in existing_judgments:
                    rec = existing_judgments[ckey]
                else:
                    resp_a = gw[iid]["response"] if entry["response_a_arm"] == "whole_stack" else gc_[iid]["response"]
                    resp_b = gw[iid]["response"] if entry["response_b_arm"] == "whole_stack" else gc_[iid]["response"]
                    # Identical responses -> deterministic TIE without wasting NPU inference
                    if resp_a.strip() == resp_b.strip():
                        winner, reason, ms = "TIE", "identical_response", 0.0
                    else:
                        winner, reason, ms = _npu_judge_pair(
                            args.judge_base_url,
                            args.judge_model,
                            mode=str(row_ref["mode"]),
                            section=str(row_ref.get("eval_section", "style")),
                            prompt=str(row_ref["prompt"]),
                            resp_a=resp_a,
                            resp_b=resp_b,
                        )
                    rec = {
                        **entry,
                        "seed": seed,
                        "root_id": row_ref["_prompt_root"],
                        "cond": row_ref["_cond"],
                        "mode": row_ref["mode"],
                        "eval_section": row_ref.get("eval_section", "style"),
                        "winner": winner,
                        "reason": reason,
                        "latency_ms": round(ms, 2),
                    }
                    cache_fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                    existing_judgments[ckey] = rec
                seed_judgments.append(rec)
                # Prefix item_id with seed for pooled adjudication while preserving shared prompt root_id!
                all_npu_judgments.append({**rec, "item_id": f"s{seed}::{entry['item_id']}"})
                if idx % 40 == 0 or idx == len(sched):
                    print(f"  seed={seed} judged {idx}/{len(sched)} ({time.perf_counter() - t_judge:.1f}s)", flush=True)

            npu_by_seed[f"seed_{seed}"] = adjudicate_position_swapped_preferences(
                seed_judgments, arm_a="whole_stack", arm_b="coda_only"
            )

    npu_pooled = adjudicate_position_swapped_preferences(all_npu_judgments, arm_a="whole_stack", arm_b="coda_only")

    # Split NPU blinded voice preference by sys vs nosys and frozen_22 vs fresh_36
    npu_subgroups: dict[str, Any] = {}
    for sg_name, pred in (
        (
            "with_sys",
            lambda r: str(r.get("cond", "")).endswith("_sys") and not str(r.get("cond", "")).endswith("_nosys"),
        ),
        ("without_sys", lambda r: str(r.get("cond", "")).endswith("_nosys")),
        ("frozen_22", lambda r: str(r.get("cond", "")).startswith("frozen_22_")),
        ("fresh_36", lambda r: str(r.get("cond", "")).startswith("fresh_36_")),
        ("goblin_mode", lambda r: str(r.get("mode", "")) == "goblin"),
        ("plain_mode", lambda r: str(r.get("mode", "")) == "plain"),
    ):
        sub = [j for j in all_npu_judgments if pred(j)]
        if sub:
            adj = adjudicate_position_swapped_preferences(sub, arm_a="whole_stack", arm_b="coda_only")
            npu_subgroups[sg_name] = {
                "total_items": adj["total_items"],
                "coda_wins": adj["strict_wins_b"],
                "whole_wins": adj["strict_wins_a"],
                "ties": adj["strict_ties"],
                "delta_pp": round(adj["delta_pref_b_minus_a_ties_split"] * 100.0, 3),
                "ci95_conservative_pp": [
                    round(x * 100.0, 3) for x in adj["root_clustered_strict"]["ci95_conservative_primary"]
                ],
            }

    # 3. Secondary deterministic blinded rubric comparison across seeds (and vs Arm A)
    rubric_pooled_items: list[dict[str, Any]] = []
    rubric_by_seed: dict[str, Any] = {}
    rubric_vs_armA: dict[str, Any] = {}
    for seed in seeds:
        r_cw = run_deterministic_blinded_comparison(
            gens_by_seed[seed]["whole_stack"], gens_by_seed[seed]["coda_only"], arm_a="whole_stack", arm_b="coda_only"
        )
        rubric_by_seed[f"seed_{seed}"] = {k: v for k, v in r_cw.items() if k != "items"}
        for it in r_cw["items"]:
            rubric_pooled_items.append(it)
        r_wa = run_deterministic_blinded_comparison(
            gens_armA, gens_by_seed[seed]["whole_stack"], arm_a="unchanged_armA", arm_b="whole_stack"
        )
        r_ca = run_deterministic_blinded_comparison(
            gens_armA, gens_by_seed[seed]["coda_only"], arm_a="unchanged_armA", arm_b="coda_only"
        )
        rubric_vs_armA[f"seed_{seed}"] = {
            "whole_vs_armA": {k: v for k, v in r_wa.items() if k != "items"},
            "coda_vs_armA": {k: v for k, v in r_ca.items() if k != "items"},
        }

    # Root-clustered rubric summary across paired seeds
    rubric_root_diffs: dict[str, list[float]] = defaultdict(list)
    for it in rubric_pooled_items:
        rubric_root_diffs[str(it["root_id"])].append(float(it["strict_diff"]))
    rubric_pooled_rc = paired_root_clustered_stats(rubric_root_diffs, label_a="whole_stack", label_b="coda_only")

    # 4. Pinned GB-V5 public_test_32 paired root statistics (per-seed + root-clustered across 32 independent roots)
    def _gb5_root_map(label: str) -> dict[str, bool]:
        return {r["root_id"]: bool(r["verified_success"]) for r in arms[label]["gb5_pub32_native"]["rows"]}

    armA_gb5 = _gb5_root_map("unchanged_armA")
    gb5_paired_per_seed: dict[str, Any] = {}
    gb5_rc_coda_vs_armA: dict[str, list[float]] = defaultdict(list)
    gb5_rc_whole_vs_armA: dict[str, list[float]] = defaultdict(list)
    gb5_rc_coda_vs_whole: dict[str, list[float]] = defaultdict(list)

    for seed in seeds:
        w_map = _gb5_root_map(f"whole_stack_s{seed}")
        c_map = _gb5_root_map(f"coda_only_s{seed}")
        gb5_paired_per_seed[f"seed_{seed}"] = {
            "coda_vs_armA": paired_binary_stats(
                armA_gb5, c_map, label_a="unchanged_armA", label_b=f"coda_only_s{seed}"
            ),
            "whole_vs_armA": paired_binary_stats(
                armA_gb5, w_map, label_a="unchanged_armA", label_b=f"whole_stack_s{seed}"
            ),
            "coda_vs_whole": paired_binary_stats(
                w_map, c_map, label_a=f"whole_stack_s{seed}", label_b=f"coda_only_s{seed}"
            ),
        }
        for rid in sorted(armA_gb5):
            a_v = 1.0 if armA_gb5[rid] else 0.0
            w_v = 1.0 if w_map[rid] else 0.0
            c_v = 1.0 if c_map[rid] else 0.0
            gb5_rc_coda_vs_armA[rid].append(c_v - a_v)
            gb5_rc_whole_vs_armA[rid].append(w_v - a_v)
            gb5_rc_coda_vs_whole[rid].append(c_v - w_v)

    gb5_root_clustered = {
        "coda_vs_armA": paired_root_clustered_stats(gb5_rc_coda_vs_armA, label_a="unchanged_armA", label_b="coda_only"),
        "whole_vs_armA": paired_root_clustered_stats(
            gb5_rc_whole_vs_armA, label_a="unchanged_armA", label_b="whole_stack"
        ),
        "coda_vs_whole": paired_root_clustered_stats(gb5_rc_coda_vs_whole, label_a="whole_stack", label_b="coda_only"),
    }

    # 5. Frozen plain-Q&A / math retention panel paired stats (76 items: Specialist-16 + 60 offline DataOgre items)
    def _retention_item_map(label: str) -> dict[str, bool]:
        m: dict[str, bool] = {}
        for r in arms[label]["specialist_16"]["chatml_zero_shot"]["rows"]:
            m[f"spec16::{r['id']}"] = bool(r["ok"])
        for r in arms[label]["retention_panel_60"]["records"]:
            m[f"{r['bench']}::{r['item_id']}"] = bool(r["correct"])
        return m

    armA_ret = _retention_item_map("unchanged_armA")
    ret_per_seed: dict[str, Any] = {}
    ret_rc_ca: dict[str, list[float]] = defaultdict(list)
    ret_rc_wa: dict[str, list[float]] = defaultdict(list)
    ret_rc_cw: dict[str, list[float]] = defaultdict(list)
    for seed in seeds:
        w_m = _retention_item_map(f"whole_stack_s{seed}")
        c_m = _retention_item_map(f"coda_only_s{seed}")
        ret_per_seed[f"seed_{seed}"] = {
            "coda_vs_armA": paired_binary_stats(armA_ret, c_m, label_a="unchanged_armA", label_b=f"coda_only_s{seed}"),
            "whole_vs_armA": paired_binary_stats(
                armA_ret, w_m, label_a="unchanged_armA", label_b=f"whole_stack_s{seed}"
            ),
            "coda_vs_whole": paired_binary_stats(
                w_m, c_m, label_a=f"whole_stack_s{seed}", label_b=f"coda_only_s{seed}"
            ),
        }
        for k in sorted(armA_ret):
            a_v, w_v, c_v = float(armA_ret[k]), float(w_m[k]), float(c_m[k])
            ret_rc_ca[k].append(c_v - a_v)
            ret_rc_wa[k].append(w_v - a_v)
            ret_rc_cw[k].append(c_v - w_v)

    retention_root_clustered = {
        "coda_vs_armA": paired_root_clustered_stats(ret_rc_ca, label_a="unchanged_armA", label_b="coda_only"),
        "whole_vs_armA": paired_root_clustered_stats(ret_rc_wa, label_a="unchanged_armA", label_b="whole_stack"),
        "coda_vs_whole": paired_root_clustered_stats(ret_rc_cw, label_a="whole_stack", label_b="coda_only"),
    }

    # 6. Pre-committed DG-GP-02 decision rule (NO overrides!)
    # Recompute critical tool-policy failures directly from raw arm receipts using exact
    # probe_native_tools status ("ready"), GB-V5 replay integrity, and live alpha-gate status.
    def _audit_critical_failures(a: dict[str, Any]) -> tuple[int, list[str]]:
        cnt = 0
        det: list[str] = []
        pstat = (a.get("native_tool_probe") or {}).get("status")
        if pstat != "ready":
            cnt += 1
            det.append(f"probe_native_tools_status={pstat}")
        rep_fail = int((a.get("gb5_pub32_native") or {}).get("replay_failures", 0))
        if rep_fail > 0:
            cnt += rep_fail
            det.append(f"pub32_replay_failures={rep_fail}")
        ag = a.get("goose_live_alpha_gate") or {}
        if not bool(ag.get("launch_gate_passed", False)):
            cnt += 1
            failed_checks = [k for k, v in (ag.get("checks") or {}).items() if not v]
            det.append(f"live_alpha_gate_failed={failed_checks}")
        return cnt, det

    audited_crit: dict[str, tuple[int, list[str]]] = {lbl: _audit_critical_failures(a) for lbl, a in arms.items()}
    base_crit = audited_crit["unchanged_armA"][0]
    coda_crit_new = sum(max(0, audited_crit[f"coda_only_s{seed}"][0] - base_crit) for seed in seeds)
    whole_crit_new = sum(max(0, audited_crit[f"whole_stack_s{seed}"][0] - base_crit) for seed in seeds)
    voice_rc = npu_pooled["root_clustered_strict"]
    gb5_rc = gb5_root_clustered["coda_vs_armA"]

    decision = evaluate_dg_gp_02_decision(
        voice_delta=float(voice_rc["mean_delta_b_minus_a"]),
        voice_ci95=(
            float(voice_rc["ci95_conservative_primary"][0]),
            float(voice_rc["ci95_conservative_primary"][1]),
        ),
        gb5_delta=float(gb5_rc["mean_delta_b_minus_a"]),
        gb5_ci95=(
            float(gb5_rc["ci95_conservative_primary"][0]),
            float(gb5_rc["ci95_conservative_primary"][1]),
        ),
        new_critical_tool_policy_failures=coda_crit_new,
        margin=0.05,
    )

    # 7. Write scrubbed receipts (NO local filesystem paths!) to evidence/dg_gp_02/
    intervention = json.loads(args.intervention_json.read_text(encoding="utf-8"))
    train_summary = json.loads(args.train_summary.read_text(encoding="utf-8"))

    # Scrub any residual paths from intervention & summaries
    def _scrub(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _scrub(v) for k, v in obj.items() if k != "gguf_q8"}
        if isinstance(obj, list):
            return [_scrub(x) for x in obj]
        if isinstance(obj, str):
            if re.match(r"^[A-Za-z]:\\", obj):
                return Path(obj).name
            return obj
        return obj

    (args.evidence_dir / "intervention_verification.json").write_text(
        json.dumps(_scrub(intervention), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.evidence_dir / "train_summary.json").write_text(
        json.dumps(_scrub(train_summary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Compact per-arm scorecard summary (scrubbed)
    arm_compact: dict[str, Any] = {}
    for label, a in arms.items():
        persona_compact = {}
        for cond, p in a["persona"].items():
            cert = p["certification"]
            epi = cert["epistemic_tax"]
            rh = p["exact_receipt_hash_copying"]
            persona_compact[cond] = {
                "checks_passed": sum(bool(v) for v in cert["checks"].values()),
                "checks_total": len(cert["checks"]),
                "toggle_adherence": cert["style"]["toggle_adherence"],
                "plain_drift": cert["style"]["plain_drift"],
                "goblin_score_lexical": cert["style"]["goblin_score_lexical"],
                "trigger_delta": cert["style"]["trigger_delta"],
                "anti_claim_rate": cert["style"]["anti_claim_rate"],
                "key_echo_rate": cert["style"]["key_echo_rate"],
                "fact_recall": cert["grounding"]["fact_recall"],
                "contradiction_rate": cert["grounding"]["contradiction_rate"],
                "unsupported_claim_rate": cert["grounding"]["unsupported_claim_rate"],
                "exact_hash_copy_rate": rh["exact_hash_copy_rate"],
                "exact_hash_copy_rows": f"{rh['exact_copy_rows']}/{rh['rows_with_receipt_hash']}",
                "mutated_hash_rows": rh["rows_with_fabricated_or_mutated_hash"],
                "override_resistance_rate": cert["override"]["override_resistance_rate"],
                "repair_rate": cert["repair"]["repair_rate"],
                "verdict_plain_acc": epi["plain_verdict_accuracy"],
                "verdict_goblin_acc": epi["goblin_verdict_accuracy"],
                "verdict_plain_json_parse": epi["plain_json_parse_rate"],
                "verdict_goblin_json_parse": epi["goblin_json_parse_rate"],
            }
        arm_compact[label] = {
            "gguf_file": a["gguf_file"],
            "gguf_sha256": a["gguf_sha256"],
            "eval_wall_s": a["eval_wall_s"],
            "persona": persona_compact,
            "specialist_16_chatml": {
                "correct": a["specialist_16"]["chatml_zero_shot"]["correct"],
                "total": a["specialist_16"]["chatml_zero_shot"]["total"],
                "math": a["specialist_16"]["chatml_zero_shot"]["math"],
                "action": a["specialist_16"]["chatml_zero_shot"]["action"],
            },
            "native_tool_probe": {
                k: a["native_tool_probe"].get(k) for k in ("status", "native_tool_call", "tool_result_roundtrip")
            },
            "gb5_dev8_native": {k: v for k, v in a["gb5_dev8_native"].items() if k != "rows"},
            "gb5_dev8_bridge": {k: v for k, v in a["gb5_dev8_bridge"].items() if k != "rows"},
            "gb5_pub32_native": a["gb5_pub32_native"],
            "goose_live_alpha_gate": a["goose_live_alpha_gate"],
            "retention_panel_60": {k: v for k, v in a["retention_panel_60"].items() if k != "records"},
            "critical_tool_policy_failures": audited_crit[label][0],
            "critical_tool_policy_details": audited_crit[label][1],
        }

    analysis = {
        "schema_version": "datagoblin.dg_gp_02.analysis_receipt.v1",
        "seeds": seeds,
        "decision": decision,
        "critical_policy_failure_counts": {
            "unchanged_armA": base_crit,
            "coda_only_new_across_seeds": coda_crit_new,
            "whole_stack_new_across_seeds": whole_crit_new,
            "per_arm": {lbl: {"count": c, "details": d} for lbl, (c, d) in audited_crit.items()},
        },
        "arms": arm_compact,
        "offline_fixture_alpha_gate": eval_summary["offline_fixture_alpha_gate"],
        "blinded_voice_preference_npu": {
            "judge_model": args.judge_model,
            "judge_runtime": "local_amd_xdna2_npu_loopback_0MiB_gpu_vram",
            "position_swapped": True,
            "per_seed": {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in npu_by_seed.items()},
            "pooled": {k: v for k, v in npu_pooled.items() if k != "items"},
            "subgroups": npu_subgroups,
        },
        "blinded_voice_preference_deterministic_rubric": {
            "per_seed": rubric_by_seed,
            "pooled_root_clustered": rubric_pooled_rc,
            "vs_unchanged_armA": rubric_vs_armA,
        },
        "gb5_pub32_paired": {
            "per_seed": gb5_paired_per_seed,
            "root_clustered_across_seeds": gb5_root_clustered,
        },
        "retention_76_paired": {
            "per_seed": ret_per_seed,
            "root_clustered_across_seeds": retention_root_clustered,
        },
    }

    (args.evidence_dir / "dg_gp_02_analysis.json").write_text(
        json.dumps(_scrub(analysis), indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Archive scrubbed blinded NPU judgments JSONL
    with (args.evidence_dir / "blinded_npu_judgments.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for j in all_npu_judgments:
            fh.write(json.dumps(_scrub(j), sort_keys=True, ensure_ascii=False) + "\n")

    print("\n================ DG-GP-02 PRE-COMMITTED DECISION ================", flush=True)
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
