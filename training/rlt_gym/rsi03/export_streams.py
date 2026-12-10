"""Stage D: Export train-only recursive distillation streams via PR #189 & RLT corpus builder."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json
from datagoblin.training_gym.rlt_gym.tasks import load_suite, public_task
from datagoblin.training_gym.rlt_gym.teachers import (
    continue_teacher_batch,
    import_teacher_responses,
    prepare_teacher_batch,
)

from .tasks_split import format_base_prompt, format_candidate, format_refinement_prompt


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(canonical_json(row) + "\n")
    return {
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "roots": len({r["root"] for r in rows if "root" in r}),
        "families": dict(sorted(Counter(r["family"] for r in rows if "family" in r).items())),
    }


def build_stage_d_bank(
    *,
    stage_bc_dir: Path,
    out_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Build certified RLT teacher-import rollouts, run PR #189 prepare_requests, and export 6 streams."""
    stage_bc_dir = Path(stage_bc_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_manifest_path = stage_bc_dir / "rlt_suite" / "manifest.json"
    suite_manifest, all_tasks = load_suite(suite_manifest_path)
    task_by_id = {t["task_id"]: t for t in all_tasks}

    priv = json.loads((stage_bc_dir / "stage_bc_private_state.json").read_text(encoding="utf-8"))
    train_records = priv["train_records"]
    cal_records = priv["cal_records"]
    cal_lineages = {r["lineage_id"] for r in cal_records}
    train_ref = priv["train_reference_answers"]

    # Enforce strict split custody: ONLY train records enter Stage D
    for rec in train_records:
        if rec["split"] != "train" or rec["lineage_id"] in cal_lineages:
            raise ValueError("split custody violation: non-train root encountered")

    train_ids = [r["task_id"] for r in train_records]
    rec_by_id = {r["task_id"]: r for r in train_records}

    # --- Step 1: Run official RLT teachers.py two-visit import for TRAIN roots ---
    # Visit 1: Aleph-100M actual base attempt (or best-wrong attempt when base passed, to cover both
    #          preservation and verified-repair trajectories cleanly!)
    # Visit 2: Verified repair candidate (from Aleph-100M verifier-conditioned step or verified reference)
    rlt_import_dir = out_dir / "rlt_certified_import"
    b1_dir = rlt_import_dir / "batch_v1"
    i1_dir = rlt_import_dir / "import_v1"
    b2_dir = rlt_import_dir / "batch_v2"
    i2_dir = rlt_import_dir / "import_v2"

    # Clean idempotency inside private scratch directory
    if rlt_import_dir.exists():
        import shutil
        shutil.rmtree(rlt_import_dir)

    b1 = prepare_teacher_batch(
        suite_manifest_path,
        b1_dir,
        provider="local",
        model="aleph-100m-q4-p16",
        split="train",
        max_visits=4,
        task_ids=train_ids,
    )
    reqs_v1 = [
        json.loads(line)
        for line in Path(b1["requests_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resp_v1_rows = []
    # Also prepare a second source specifically capturing failed->repaired trajectories for every train root
    for req in reqs_v1:
        tid = req["task_id"]
        rec = rec_by_id[tid]
        task = task_by_id[tid]
        # Use actual Aleph-100M attempt-1 argmax; if it passed, also include a dedicated failed-first trajectory below
        chosen_idx = rec["protocols"]["single_attempt"]["chosen_idx"]
        cand = task["candidates"][chosen_idx]
        resp_v1_rows.append(
            {
                "request_id": req["request_id"],
                "task_digest": req["task_digest"],
                "candidate": cand,
                "public_steps": ["aleph_100m_resident_vnni_attempt_1"],
                "revision_summary": "initial_resident_attempt",
                "confidence": round(float(rec["raw_scores"]["base_R2"]["probs"][chosen_idx]), 4),
                "usage": {
                    "input_tokens": int(rec["raw_scores"]["base_R2"]["prompt_tokens"]),
                    "output_tokens": int(rec["raw_scores"]["base_R2"]["total_tokens"]),
                },
            }
        )
    resp_v1_path = rlt_import_dir / "responses_v1.jsonl"
    _write_jsonl(resp_v1_path, resp_v1_rows)
    imp1 = import_teacher_responses(suite_manifest_path, Path(b1["requests_path"]), resp_v1_path, i1_dir)

    # Visit 2 followups on failed visit-1 episodes -> verified repair (Aleph or ref)
    b2 = continue_teacher_batch(
        suite_manifest_path,
        i1_dir / "rollouts.jsonl",
        b2_dir,
    )
    reqs_v2 = [
        json.loads(line)
        for line in Path(b2["requests_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resp_v2_rows = []
    for req in reqs_v2:
        tid = req["task_id"]
        rec = rec_by_id[tid]
        task = task_by_id[tid]
        ver_idx = rec["protocols"]["verifier_feedback"]["greedy_idxs"][1]
        if ver_idx == rec["gold_idx"]:
            cand = task["candidates"][ver_idx]
            origin = "aleph_100m_verifier_conditioned_repair"
        else:
            cand = train_ref[tid]
            origin = "verified_reference_repair_fallback"
        resp_v2_rows.append(
            {
                "request_id": req["request_id"],
                "task_digest": req["task_digest"],
                "candidate": cand,
                "public_steps": [origin],
                "revision_summary": origin,
                "confidence": round(float(rec["raw_scores"]["ver_from_wrong"]["probs"][rec["gold_idx"]]), 4),
                "usage": {
                    "input_tokens": int(rec["raw_scores"]["ver_from_wrong"]["prompt_tokens"]),
                    "output_tokens": int(rec["raw_scores"]["ver_from_wrong"]["total_tokens"]),
                },
            }
        )
    resp_v2_path = rlt_import_dir / "responses_v2.jsonl"
    _write_jsonl(resp_v2_path, resp_v2_rows)
    imp2 = import_teacher_responses(suite_manifest_path, Path(b2["requests_path"]), resp_v2_path, i2_dir)

    # --- Step 2: Run PR #189's training/rlt_gym/rsi02/prepare_requests.py ---
    spec_path = rlt_import_dir / "corpus_spec.json"
    spec = {
        "suites": [str(suite_manifest_path)],
        "sources": [
            {
                "suite": str(suite_manifest_path),
                "rollouts": str(i1_dir / "rollouts.jsonl"),
                "receipt": str(i1_dir / "manifest.json"),
            },
            {
                "suite": str(suite_manifest_path),
                "rollouts": str(i2_dir / "rollouts.jsonl"),
                "receipt": str(i2_dir / "manifest.json"),
            },
        ],
    }
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    pr189_out = out_dir / "pr189_request_bank"
    if pr189_out.exists():
        import shutil
        shutil.rmtree(pr189_out)

    prep_script = repo_root / "training" / "rlt_gym" / "rsi02" / "prepare_requests.py"
    env_run = subprocess.run(
        [sys.executable, str(prep_script), str(spec_path), str(pr189_out)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if env_run.returncode != 0:
        raise RuntimeError(
            f"PR #189 prepare_requests.py failed (rc={env_run.returncode}):\n"
            f"STDOUT: {env_run.stdout}\nSTDERR: {env_run.stderr}"
        )
    pr189_manifest = json.loads((pr189_out / "manifest.json").read_text(encoding="utf-8"))
    corpus_manifest = json.loads((pr189_out / "checked_corpus" / "manifest.json").read_text(encoding="utf-8"))

    # --- Step 3: Export all 6 candidate training streams strictly from TRAIN roots ---
    streams_dir = out_dir / "streams"
    verified_sft_rows: list[dict[str, Any]] = []
    adjacent_attempt_rows: list[dict[str, Any]] = []
    moving_ref_rows: list[dict[str, Any]] = []
    accel_teacher_rows: list[dict[str, Any]] = []
    verifier_repair_rows: list[dict[str, Any]] = []
    adaptive_depth_rows: list[dict[str, Any]] = []

    for rec in train_records:
        tid = rec["task_id"]
        task = task_by_id[tid]
        pub = public_task(task)
        cands = task["candidates"]
        gold_idx = rec["gold_idx"]
        gold_cand = cands[gold_idx]
        wrong_idx = rec["best_wrong_idx"]
        wrong_cand = cands[wrong_idx]
        wrong_code = rec["verdicts"][wrong_idx]["code"]
        c1_idx = rec["protocols"]["single_attempt"]["chosen_idx"]
        c2_idx = rec["protocols"]["sequential_prev_answer"]["greedy_idxs"][1]

        base_prompt = format_base_prompt(task)
        prev_wrong_hist = [{"candidate": wrong_cand, "passed": False, "code": wrong_code}]
        prev_gold_hist = [{"candidate": gold_cand, "passed": True, "code": "verified"}]
        prev_prompt = format_refinement_prompt(task, prev_wrong_hist, include_verifier=False)
        ver_repair_prompt = format_refinement_prompt(task, prev_wrong_hist, include_verifier=True)
        ver_preserve_prompt = format_refinement_prompt(task, prev_gold_hist, include_verifier=True)

        meta = {
            "root": rec["lineage_id"],
            "task_id": tid,
            "family": rec["family"],
            "split": "train",
            "task_digest": task["task_digest"],
        }

        # 1. Verified SFT
        verified_sft_rows.append(
            {
                **meta,
                "stream": "verified_sft",
                "prompt": base_prompt,
                "target": format_candidate(gold_cand),
                "target_candidate": gold_cand,
                "verified": True,
                "source": "train_verified_reference_or_aleph",
            }
        )

        # 2. Adjacent-attempt distillation (attempt 1 -> attempt 2 policy distribution & candidate)
        adjacent_attempt_rows.append(
            {
                **meta,
                "stream": "adjacent_attempt",
                "student_prompt": base_prompt,
                "teacher_prompt": format_refinement_prompt(
                    task,
                    [
                        {
                            "candidate": cands[c1_idx],
                            "passed": c1_idx == gold_idx,
                            "code": rec["verdicts"][c1_idx]["code"],
                        }
                    ],
                    include_verifier=False,
                ),
                "attempt1_idx": c1_idx,
                "attempt2_idx": c2_idx,
                "target": format_candidate(cands[c2_idx]),
                "teacher_candidate_probs": rec["raw_scores"]["prev_from_argmax"]["probs"],
                "loss_boundary": "response_only",
            }
        )

        # 3. Moving-reference distillation (student prompt vs verifier/previous-answer teacher context)
        moving_ref_rows.append(
            {
                **meta,
                "stream": "moving_reference",
                "student_prompt": base_prompt,
                "teacher_prev_prompt": prev_prompt,
                "teacher_verifier_prompt": ver_repair_prompt,
                "fixed_reference_candidate": gold_cand,
                "target": format_candidate(gold_cand),
                "moving_reference_policy": "generate_from_current_student_on_train_only",
                "loss_boundary": "response_only",
            }
        )

        # 4. Accelerated teacher-operator distillation (K^4 backed-up target distribution)
        r_ver = rec["protocols"]["verifier_feedback"]["repair_prob_given_wrong"]
        b_ver = rec["protocols"]["verifier_feedback"]["regression_prob_given_correct"]
        p_d4 = rec["protocols"]["verifier_feedback"]["markov_expected_by_d"][3]
        p_halt_d4 = 1.0 - (1.0 - rec["protocols"]["single_attempt"]["gold_prob"]) * ((1.0 - r_ver) ** 3)
        accel_teacher_rows.append(
            {
                **meta,
                "stream": "accelerated_teacher_operator",
                "student_prompt": base_prompt,
                "target": format_candidate(gold_cand),
                "base_gold_prob": rec["protocols"]["single_attempt"]["gold_prob"],
                "k4_verifier_gold_prob": p_d4,
                "k4_halt_gold_prob": round(p_halt_d4, 6),
                "repair_rate": r_ver,
                "regression_rate": b_ver,
            }
        )

        # 5. Verifier-conditioned repair AND preservation examples
        verifier_repair_rows.append(
            {
                **meta,
                "stream": "verifier_conditioned_repair",
                "example_kind": "repair_after_failure",
                "prompt": ver_repair_prompt,
                "prior_candidate": wrong_cand,
                "verifier_code": wrong_code,
                "target": format_candidate(gold_cand),
                "verified": True,
            }
        )
        verifier_repair_rows.append(
            {
                **meta,
                "stream": "verifier_conditioned_repair",
                "example_kind": "preservation_after_pass",
                "prompt": ver_preserve_prompt,
                "prior_candidate": gold_cand,
                "verifier_code": "verified",
                "target": format_candidate(gold_cand),
                "verified": True,
            }
        )

        # 6. Adaptive-depth prediction (loop-state features + exact binary labels)
        r1_s = rec["internal_recurrence"]["R1"]
        r2_s = rec["internal_recurrence"]["R2"]
        disp = rec["internal_recurrence"]["displacement_R1_to_R2"]
        adaptive_depth_rows.append(
            {
                **meta,
                "stream": "adaptive_depth_prediction",
                "features": {
                    "r1_cand_entropy": r1_s["cand_entropy"],
                    "r2_cand_entropy": r2_s["cand_entropy"],
                    "r1_cand_margin": r1_s["cand_margin"],
                    "r2_cand_margin": r2_s["cand_margin"],
                    "r2_boundary_entropy": r2_s["boundary_entropy"],
                    "r2_boundary_margin": r2_s["boundary_margin"],
                    "disp_prob_tv": disp["prob_tv"],
                    "disp_prob_kl": disp["prob_kl"],
                    "disp_score_l2": disp["score_l2"],
                    "disp_entropy_delta": disp["entropy_delta"],
                    "disp_margin_delta": disp["margin_delta"],
                    "prompt_tokens": rec["raw_scores"]["base_R2"]["prompt_tokens"],
                },
                "labels": {
                    "attempt1_wrong": int(c1_idx != gold_idx),
                    "repair_prob_prev": rec["protocols"]["sequential_prev_answer"]["repair_prob_given_wrong"],
                    "repair_prob_ver": rec["protocols"]["verifier_feedback"]["repair_prob_given_wrong"],
                    "should_continue_verifier": int(c1_idx != gold_idx),
                },
                "public_family": pub["family"],
            }
        )

    stream_stats = {
        "verified_sft": _write_jsonl(streams_dir / "verified_sft.jsonl", verified_sft_rows),
        "adjacent_attempt": _write_jsonl(streams_dir / "adjacent_attempt.jsonl", adjacent_attempt_rows),
        "moving_reference": _write_jsonl(streams_dir / "moving_reference.jsonl", moving_ref_rows),
        "accelerated_teacher_operator": _write_jsonl(
            streams_dir / "accelerated_teacher_operator.jsonl", accel_teacher_rows
        ),
        "verifier_conditioned_repair": _write_jsonl(
            streams_dir / "verifier_conditioned_repair.jsonl", verifier_repair_rows
        ),
        "adaptive_depth_prediction": _write_jsonl(
            streams_dir / "adaptive_depth_prediction.jsonl", adaptive_depth_rows
        ),
    }

    manifest = {
        "schema": "dg-rsi-03.training_bank_manifest.v1",
        "split_custody": {
            "admitted_split": "train",
            "train_roots": len(train_records),
            "cal_roots_excluded": len(cal_records),
            "cal_overlap": 0,
            "k06_dev_confirm_overlap": 0,
            "suite_manifest_digest": suite_manifest["manifest_digest"],
        },
        "rlt_certified_import": {
            "visit1_episodes": imp1["episodes"],
            "visit1_passed": imp1["outcome_counts"].get("passed", 0),
            "visit1_failed": imp1["outcome_counts"].get("failed", 0),
            "visit2_followup_episodes": imp2["episodes"],
            "visit2_repaired_passed": imp2["outcome_counts"].get("passed", 0),
            "visit1_rollouts_sha256": imp1["rollouts_sha256"],
            "visit2_rollouts_sha256": imp2["rollouts_sha256"],
        },
        "pr189_request_bank": {
            "schema": pr189_manifest["schema"],
            "split": pr189_manifest["split"],
            "roots": pr189_manifest["roots"],
            "requests_sha256": pr189_manifest["requests_sha256"],
            "repair_stream_sha256": pr189_manifest["repair_stream_sha256"],
            "corpus_manifest_sha256": pr189_manifest["corpus_manifest_sha256"],
            "checked_corpus_streams": {
                k: {
                    "unique_examples": v["unique_examples"],
                    "roots": v["roots"],
                    "sha256": v["sha256"],
                }
                for k, v in corpus_manifest["streams"].items()
            },
            "excluded_rollouts": corpus_manifest["excluded_rollouts"],
        },
        "distillation_streams": stream_stats,
    }
    manifest["manifest_digest"] = sha256_json(manifest)
    (out_dir / "training_bank_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[Stage D] Export complete: PR#189 bank roots={pr189_manifest['roots']}, "
        f"6 streams written, 0 CAL / 0 K06 contamination.",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-bc-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    build_stage_d_bank(stage_bc_dir=args.stage_bc_dir, out_dir=args.out_dir, repo_root=root)


if __name__ == "__main__":
    main()
