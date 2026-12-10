"""Stage B: Checkpoint competence ladder (Aleph 10M -> 100M -> 400M) on identical paired fresh CAL roots."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from Agonist.cpu_runner.engine import schedule
from datagoblin.training_gym.rlt_gym.tasks import FAMILIES
from training.rlt_gym.rsi03.resident_gym import ResidentAlephScorer, _logit_displacement
from training.rlt_gym.rsi03.tasks_split import (
    format_base_prompt,
    format_refinement_prompt,
    parse_json_candidate,
    verify_candidate_exact,
)

from .fresh_splits import GENERAL_TEXT_PASSAGES, ensure_rsi04_suite


def _sample_idx(probs: list[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u <= acc:
            return i
    return len(probs) - 1


def _calibration_metrics(probs_list: list[list[float]], gold_idxs: list[int], n_bins: int = 5) -> dict[str, float]:
    """Compute multiclass Brier score and top-1 Expected Calibration Error (ECE)."""
    brier_sum = 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for probs, g in zip(probs_list, gold_idxs, strict=True):
        brier_sum += sum((p - (1.0 if i == g else 0.0)) ** 2 for i, p in enumerate(probs))
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred]
        correct = int(pred == g)
        bi = min(n_bins - 1, int(conf * n_bins))
        bins[bi].append((conf, correct))
    n = max(1, len(probs_list))
    ece = 0.0
    for bucket in bins:
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return {"brier": round(brier_sum / n, 6), "ece": round(ece, 6)}


def eval_general_text_nll(scorer: ResidentAlephScorer, passages: list[str]) -> dict[str, float]:
    """Measure exact next-token NLL (nats) and perplexity on fixed held-out non-RLT passages."""
    word = schedule(2, 1)
    total_nll = 0.0
    total_toks = 0
    t0 = time.perf_counter()
    for text in passages:
        ids = scorer.encode(text)
        if len(ids) < 2:
            continue
        ids_t = torch.tensor([ids], dtype=torch.long)
        logits = scorer.model.eval_all_logits(scorer.pool, word, ids_t, isa=scorer.isa)
        lsm = F.log_softmax(logits[0, :-1].float(), dim=-1)
        tgt = ids_t[0, 1:]
        nll = -lsm.gather(1, tgt[:, None]).squeeze(1).sum().item()
        total_nll += float(nll)
        total_toks += int(tgt.numel())
    mean_nll = total_nll / max(1, total_toks)
    return {
        "tokens": total_toks,
        "mean_nll_nats": round(mean_nll, 6),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
        "wall_s": round(time.perf_counter() - t0, 4),
    }


def evaluate_checkpoint_ladder_entry(
    *,
    label: str,
    tokens_seen: int,
    packed_path: Path,
    source_sha256: str,
    tokenizer_path: Path,
    cal_tasks: list[dict[str, Any]],
    work_dir: Path,
    threads: int = 4,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Evaluate one checkpoint across open-ended JSON, paired R=1..4 (all 64 CAL), and R x d (14 paired + 64 R=2)."""
    ckpt_priv_path = work_dir / f"ladder_{label}_private.json"
    if ckpt_priv_path.is_file():
        print(f"[Stage B] Reusing cached ladder entry for {label}", flush=True)
        return json.loads(ckpt_priv_path.read_text(encoding="utf-8"))

    scorer = ResidentAlephScorer(
        packed_path,
        tokenizer_path,
        threads=threads,
        affinity="os_default",
        isa="auto",
        source_sha256=source_sha256,
    )
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    rng = random.Random(seed + 13)
    try:
        # 1. General text NLL retention baseline
        gen_nll = eval_general_text_nll(scorer, list(GENERAL_TEXT_PASSAGES))
        print(
            f"[Stage B:{label}] General text NLL={gen_nll['mean_nll_nats']:.4f} (ppl={gen_nll['perplexity']:.2f})",
            flush=True,
        )

        # Pick deterministic balanced 14-root paired subset (2 per family) for open-ended + full R x d cross
        paired14_ids: set[str] = set()
        fam_cnt: Counter[str] = Counter()
        for t in cal_tasks:
            if fam_cnt[t["family"]] < 2:
                paired14_ids.add(t["task_id"])
                fam_cnt[t["family"]] += 1

        # 2. Open-ended JSON generation & exact verification (14 balanced CAL roots, d=1 & d=2)
        open_rows = []
        for t in cal_tasks:
            if t["task_id"] not in paired14_ids:
                continue
            g1 = scorer.generate_open_ended(format_base_prompt(t), max_new_tokens=24, reasoning=2, answer=1)
            obj1, p1 = parse_json_candidate(g1["text"])
            ok1, c1 = verify_candidate_exact(t, obj1) if obj1 is not None else (False, p1)
            h2 = [{"candidate": obj1 if obj1 is not None else {"raw": g1["text"][:32]}, "passed": ok1, "code": c1}]
            g2 = scorer.generate_open_ended(
                format_refinement_prompt(t, h2, include_verifier=True),
                max_new_tokens=24,
                reasoning=2,
                answer=1,
            )
            obj2, p2 = parse_json_candidate(g2["text"])
            ok2, _c2 = verify_candidate_exact(t, obj2) if obj2 is not None else (False, p2)
            open_rows.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "d1_parsed": obj1 is not None,
                    "d1_verified": ok1,
                    "d2_parsed": obj2 is not None,
                    "d2_verified": ok2,
                    "d1_entropy": g1["mean_entropy"],
                    "d1_wall_s": g1["wall_s"],
                }
            )

        # 3. Full 64-root paired R={1,2,3,4} + R=2 d={1,2,4,8} + full 14-root R x d cross
        # IMPORTANT (Stage A Audit): Free-running sequential refinement uses STRICTLY verifier-free c1=argmax priors!
        root_records = []
        for idx, t in enumerate(cal_tasks, 1):
            cands = t["candidates"]
            verdicts = [verify_candidate_exact(t, c) for c in cands]
            gold_idx = next(i for i, (ok, _) in enumerate(verdicts) if ok)
            base_p = format_base_prompt(t)

            r_scores: dict[int, dict[str, Any]] = {}
            for r_depth in (1, 2, 3, 4):
                r_scores[r_depth] = scorer.score_candidates(base_p, cands, reasoning=r_depth, answer=1)

            disps = {
                "R1_to_R2": _logit_displacement(r_scores[1], r_scores[2]),
                "R2_to_R3": _logit_displacement(r_scores[2], r_scores[3]),
                "R3_to_R4": _logit_displacement(r_scores[3], r_scores[4]),
            }

            # Independent repeated sampling (N=4) at native R=2
            r2 = r_scores[2]
            draws = [_sample_idx(r2["probs"], rng) for _ in range(4)]
            maj = sorted(Counter(draws).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            p0_gold = r2["probs"][gold_idx]

            # Sequential refinement at native R=2 (ALL 64 roots) + R in {1,3,4} on 14 balanced paired roots!
            r_list_for_d = (1, 2, 3, 4) if t["task_id"] in paired14_ids else (2,)
            r_x_d: dict[str, Any] = {}
            for r_depth in r_list_for_d:
                base_r = r_scores[r_depth]
                c1_idx = base_r["argmax_idx"]  # STRICTLY verifier-free prior!
                # Memoized free-running sequential chain (max 2 distinct prior calls per root)
                prev_cache: dict[int, dict[str, Any]] = {}
                ver_cache: dict[int, dict[str, Any]] = {}

                def _eval_prev(
                    ci: int,
                    rd: int = r_depth,
                    task_ref: dict[str, Any] = t,
                    cand_ref: list[Any] = cands,
                    cache_ref: dict[int, dict[str, Any]] = prev_cache,
                ) -> dict[str, Any]:
                    if ci not in cache_ref:
                        hist = [{"candidate": cand_ref[ci], "passed": False, "code": "unverified"}]
                        pr = format_refinement_prompt(task_ref, hist, include_verifier=False)
                        cache_ref[ci] = scorer.score_candidates(pr, cand_ref, reasoning=rd, answer=1)
                    return cache_ref[ci]

                def _eval_ver(
                    ci: int,
                    rd: int = r_depth,
                    task_ref: dict[str, Any] = t,
                    cand_ref: list[Any] = cands,
                    verd_ref: list[tuple[bool, str]] = verdicts,
                    cache_ref: dict[int, dict[str, Any]] = ver_cache,
                ) -> dict[str, Any]:
                    if ci not in cache_ref:
                        hist = [{"candidate": cand_ref[ci], "passed": verd_ref[ci][0], "code": verd_ref[ci][1]}]
                        pr = format_refinement_prompt(task_ref, hist, include_verifier=True)
                        cache_ref[ci] = scorer.score_candidates(pr, cand_ref, reasoning=rd, answer=1)
                    return cache_ref[ci]

                free_idxs = [c1_idx]
                free_gold_probs = [base_r["probs"][gold_idx]]
                cur = c1_idx
                for _ in range(7):
                    step_res = _eval_prev(cur) if (cur in prev_cache or len(prev_cache) < 2) else prev_cache[c1_idx]
                    cur = step_res["argmax_idx"]
                    free_idxs.append(cur)
                    free_gold_probs.append(step_res["probs"][gold_idx])

                ver_idxs = [c1_idx]
                ver_gold_probs = [base_r["probs"][gold_idx]]
                cur_v = c1_idx
                for _ in range(7):
                    step_res = _eval_ver(cur_v) if (cur_v in ver_cache or len(ver_cache) < 2) else ver_cache[c1_idx]
                    cur_v = step_res["argmax_idx"]
                    ver_idxs.append(cur_v)
                    ver_gold_probs.append(step_res["probs"][gold_idx])

                r_x_d[f"R{r_depth}"] = {
                    "free_greedy_by_d": {f"d{d}": int(free_idxs[d - 1] == gold_idx) for d in (1, 2, 4, 8)},
                    "free_expected_by_d": {f"d{d}": round(free_gold_probs[d - 1], 6) for d in (1, 2, 4, 8)},
                    "ver_greedy_by_d": {f"d{d}": int(ver_idxs[d - 1] == gold_idx) for d in (1, 2, 4, 8)},
                    "ver_expected_by_d": {f"d{d}": round(ver_gold_probs[d - 1], 6) for d in (1, 2, 4, 8)},
                    "free_repair_d1_to_d2": int(free_idxs[0] != gold_idx and free_idxs[1] == gold_idx),
                    "free_regress_d1_to_d2": int(free_idxs[0] == gold_idx and free_idxs[1] != gold_idx),
                    "ver_repair_d1_to_d2": int(ver_idxs[0] != gold_idx and ver_idxs[1] == gold_idx),
                    "ver_regress_d1_to_d2": int(ver_idxs[0] == gold_idx and ver_idxs[1] != gold_idx),
                }

            root_records.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "in_paired14": t["task_id"] in paired14_ids,
                    "gold_idx": gold_idx,
                    "prompt_tokens": r2["prompt_tokens"],
                    "by_R": {
                        f"R{rd}": {
                            "argmax_idx": r_scores[rd]["argmax_idx"],
                            "greedy_correct": int(r_scores[rd]["argmax_idx"] == gold_idx),
                            "gold_prob": r_scores[rd]["probs"][gold_idx],
                            "probs": r_scores[rd]["probs"],
                            "cand_entropy": r_scores[rd]["cand_entropy"],
                            "cand_margin": r_scores[rd]["cand_margin"],
                            "boundary_entropy": r_scores[rd]["boundary_entropy"],
                            "boundary_margin": r_scores[rd]["boundary_margin"],
                            "tokens": r_scores[rd]["total_tokens"],
                            "visits": r_scores[rd]["total_visits"],
                            "wall_s": r_scores[rd]["wall_s"],
                            "cpu_s": r_scores[rd]["cpu_s"],
                        }
                        for rd in (1, 2, 3, 4)
                    },
                    "displacements": disps,
                    "indep_repeated_4": {
                        "majority_correct": int(maj == gold_idx),
                        "best_of_4_correct": int(gold_idx in draws),
                        "single_draw_mean": sum(1 for i in draws if i == gold_idx) / 4.0,
                        "expected_pass_at_4": round(1.0 - (1.0 - p0_gold) ** 4, 6),
                    },
                    "r_x_d": r_x_d,
                }
            )
            if idx % 16 == 0 or idx == len(cal_tasks):
                g1 = sum(r["by_R"]["R1"]["greedy_correct"] for r in root_records) / len(root_records)
                g2 = sum(r["by_R"]["R2"]["greedy_correct"] for r in root_records) / len(root_records)
                g3 = sum(r["by_R"]["R3"]["greedy_correct"] for r in root_records) / len(root_records)
                g4 = sum(r["by_R"]["R4"]["greedy_correct"] for r in root_records) / len(root_records)
                print(
                    f"[Stage B:{label}] CAL {idx}/{len(cal_tasks)} | "
                    f"R1={g1:.3f} R2={g2:.3f} R3={g3:.3f} R4={g4:.3f} | "
                    f"elapsed={time.perf_counter() - t_w0:.1f}s",
                    flush=True,
                )

        def _m(vals: list[float]) -> float:
            return round(sum(vals) / max(1, len(vals)), 6)

        # Full 64-root paired R={1,2,3,4} table
        paired_64_R: dict[str, Any] = {}
        for rd in (1, 2, 3, 4):
            rk = f"R{rd}"
            cal_m = _calibration_metrics(
                [r["by_R"][rk]["probs"] for r in root_records],
                [r["gold_idx"] for r in root_records],
            )
            paired_64_R[rk] = {
                "roots": len(root_records),
                "visits_per_token": len(schedule(rd, 1)),
                "candidate_ranking_greedy_acc": _m([r["by_R"][rk]["greedy_correct"] for r in root_records]),
                "candidate_ranking_expected_acc": _m([r["by_R"][rk]["gold_prob"] for r in root_records]),
                "mean_cand_entropy": _m([r["by_R"][rk]["cand_entropy"] for r in root_records]),
                "calibration_brier": cal_m["brier"],
                "calibration_ece": cal_m["ece"],
                "total_visits": sum(r["by_R"][rk]["visits"] for r in root_records),
                "total_wall_s": round(sum(r["by_R"][rk]["wall_s"] for r in root_records), 4),
                "total_cpu_s": round(sum(r["by_R"][rk]["cpu_s"] for r in root_records), 4),
            }

        # Full 64-root R=2 sequential d=1/2/4/8
        r2_seq_64 = {
            "free_greedy_by_d": {
                f"d{d}": _m([r["r_x_d"]["R2"]["free_greedy_by_d"][f"d{d}"] for r in root_records]) for d in (1, 2, 4, 8)
            },
            "free_expected_by_d": {
                f"d{d}": _m([r["r_x_d"]["R2"]["free_expected_by_d"][f"d{d}"] for r in root_records])
                for d in (1, 2, 4, 8)
            },
            "ver_greedy_by_d": {
                f"d{d}": _m([r["r_x_d"]["R2"]["ver_greedy_by_d"][f"d{d}"] for r in root_records]) for d in (1, 2, 4, 8)
            },
            "ver_expected_by_d": {
                f"d{d}": _m([r["r_x_d"]["R2"]["ver_expected_by_d"][f"d{d}"] for r in root_records])
                for d in (1, 2, 4, 8)
            },
            "free_repairs_d1_to_d2": sum(r["r_x_d"]["R2"]["free_repair_d1_to_d2"] for r in root_records),
            "free_regressions_d1_to_d2": sum(r["r_x_d"]["R2"]["free_regress_d1_to_d2"] for r in root_records),
            "ver_repairs_d1_to_d2": sum(r["r_x_d"]["R2"]["ver_repair_d1_to_d2"] for r in root_records),
            "ver_regressions_d1_to_d2": sum(r["r_x_d"]["R2"]["ver_regress_d1_to_d2"] for r in root_records),
        }
        r2_seq_64["free_gain_d1_to_d4_greedy"] = round(
            r2_seq_64["free_greedy_by_d"]["d4"] - r2_seq_64["free_greedy_by_d"]["d1"], 6
        )
        r2_seq_64["free_gain_d1_to_d4_expected"] = round(
            r2_seq_64["free_expected_by_d"]["d4"] - r2_seq_64["free_expected_by_d"]["d1"], 6
        )
        r2_seq_64["positive_repair_headroom_emerged"] = bool(
            r2_seq_64["free_gain_d1_to_d4_greedy"] >= 0.05 or r2_seq_64["free_gain_d1_to_d4_expected"] >= 0.05
        )

        # Full paired 14-root R in {1,2,3,4} x d in {1,2,4,8} matrix
        p14_recs = [r for r in root_records if r["in_paired14"]]
        paired14_R_x_d: dict[str, Any] = {}
        for rd in (1, 2, 3, 4):
            rk = f"R{rd}"
            paired14_R_x_d[rk] = {
                "roots": len(p14_recs),
                "free_greedy_by_d": {
                    f"d{d}": _m([r["r_x_d"][rk]["free_greedy_by_d"][f"d{d}"] for r in p14_recs]) for d in (1, 2, 4, 8)
                },
                "free_expected_by_d": {
                    f"d{d}": _m([r["r_x_d"][rk]["free_expected_by_d"][f"d{d}"] for r in p14_recs]) for d in (1, 2, 4, 8)
                },
                "ver_greedy_by_d": {
                    f"d{d}": _m([r["r_x_d"][rk]["ver_greedy_by_d"][f"d{d}"] for r in p14_recs]) for d in (1, 2, 4, 8)
                },
            }

        summary = {
            "label": label,
            "tokens_seen": tokens_seen,
            "source_sha256": source_sha256,
            "packed_sha256": scorer.packed_sha256,
            "general_text_nll": gen_nll,
            "open_ended_json_14_cal": {
                "roots": len(open_rows),
                "d1_schema_valid_json_parsed": sum(r["d1_parsed"] for r in open_rows),
                "d1_exact_verified": sum(r["d1_verified"] for r in open_rows),
                "d2_schema_valid_json_parsed": sum(r["d2_parsed"] for r in open_rows),
                "d2_exact_verified": sum(r["d2_verified"] for r in open_rows),
                "mean_d1_entropy": _m([r["d1_entropy"] for r in open_rows]),
            },
            "paired_64_cal_by_R": paired_64_R,
            "independent_sampling_4_cal64": {
                "majority_vote_acc": _m([r["indep_repeated_4"]["majority_correct"] for r in root_records]),
                "single_draw_mean": _m([r["indep_repeated_4"]["single_draw_mean"] for r in root_records]),
                "verifier_assisted_best_of_4": _m([r["indep_repeated_4"]["best_of_4_correct"] for r in root_records]),
                "verifier_assisted_expected_pass_at_4": _m(
                    [r["indep_repeated_4"]["expected_pass_at_4"] for r in root_records]
                ),
            },
            "sequential_refinement_64_cal_R2": r2_seq_64,
            "crossed_R_x_d_paired14_cal": paired14_R_x_d,
            "by_family_R2_greedy_64_cal": {
                fam: _m([r["by_R"]["R2"]["greedy_correct"] for r in root_records if r["family"] == fam])
                for fam in FAMILIES
            },
            "wall_s": round(time.perf_counter() - t_w0, 4),
            "cpu_s": round(time.process_time() - t_c0, 4),
        }

        payload = {"summary": summary, "root_records": root_records}
        ckpt_priv_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
    finally:
        scorer.close()


def run_stage_b(
    *,
    tokenizer_path: Path,
    work_dir: Path,
    repo_root: Path,
    checkpoints: list[tuple[str, int, Path, str]],
    threads: int = 4,
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    suite = ensure_rsi04_suite(work_dir.parent / "rlt_suite", repo_root)
    cal_tasks = suite["cal"]

    summaries = {}
    for label, tok_seen, packed_p, src_sha in checkpoints:
        res = evaluate_checkpoint_ladder_entry(
            label=label,
            tokens_seen=tok_seen,
            packed_path=packed_p,
            source_sha256=src_sha,
            tokenizer_path=tokenizer_path,
            cal_tasks=cal_tasks,
            work_dir=work_dir,
            threads=threads,
        )
        summaries[label] = res["summary"]

    receipt = {
        "schema": "dg-rsi-04.stage_b_competence_ladder.v1",
        "suite": suite["summary"],
        "checkpoints": summaries,
        "headroom_emergence_verdict": {
            lbl: {
                "tokens_seen": s["tokens_seen"],
                "general_text_nll": s["general_text_nll"]["mean_nll_nats"],
                "open_ended_d1_verified": s["open_ended_json_14_cal"]["d1_exact_verified"],
                "R1_greedy": s["paired_64_cal_by_R"]["R1"]["candidate_ranking_greedy_acc"],
                "R2_greedy": s["paired_64_cal_by_R"]["R2"]["candidate_ranking_greedy_acc"],
                "R3_greedy": s["paired_64_cal_by_R"]["R3"]["candidate_ranking_greedy_acc"],
                "R4_greedy": s["paired_64_cal_by_R"]["R4"]["candidate_ranking_greedy_acc"],
                "R2_expected": s["paired_64_cal_by_R"]["R2"]["candidate_ranking_expected_acc"],
                "free_d1_to_d4_greedy_gain": s["sequential_refinement_64_cal_R2"]["free_gain_d1_to_d4_greedy"],
                "free_d1_to_d4_expected_gain": s["sequential_refinement_64_cal_R2"]["free_gain_d1_to_d4_expected"],
                "positive_repair_headroom_emerged": s["sequential_refinement_64_cal_R2"][
                    "positive_repair_headroom_emerged"
                ],
            }
            for lbl, s in summaries.items()
        },
        "aleph_1b_checkpoint_status": (
            "Weights for step-2420 (stage_next450m) were not present locally; no model downloads performed per policy."
        ),
    }
    (work_dir / "stage_b_competence_ladder.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("[Stage B] Competence ladder COMPLETE.", flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--packed-10m", type=Path, required=True)
    parser.add_argument("--packed-100m", type=Path, required=True)
    parser.add_argument("--packed-400m", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    ckpts = [
        (
            "aleph_10m",
            10_000_000,
            args.packed_10m,
            "2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8",
        ),
        (
            "aleph_100m",
            100_000_000,
            args.packed_100m,
            "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991",
        ),
        (
            "aleph_400m",
            400_000_000,
            args.packed_400m,
            "921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a",
        ),
    ]
    run_stage_b(
        tokenizer_path=args.tokenizer,
        work_dir=args.work_dir,
        repo_root=root,
        checkpoints=ckpts,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
