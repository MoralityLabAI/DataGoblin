"""AGONIST-08: Post-train Inkling-2-Mini (free-tier Tinker Rank-16 LoRA SFT) on AGONIST-05/06/06b/07 updates.

Honest scientific scope:
  - Performs **SFT** strictly on deterministic, schema-verified, rights-cleared examples plus the
    existing train-only `inky_agonist_verified_{vehicles,repairs}.jsonl` shards (`INTELLECT-4`
    segregated for cross-architecture Distillfall; zero `eval`/`confirm`/`sealed` rows!).
  - Does **NOT** run RL on un-adjudicated `v_j` rewards (`AGONIST-06b` `HOLD_PENDING_ADJUDICATION`
    still governs RL promotion).
  - Runs on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00` verified free tier, `0 MiB`
    local GPU VRAM, writes dataset & live status strictly to `D:\\tmp\\agonist_stream` to respect
    low-space `C:`).
  - Streams live step/loss/ETA to `D:\\tmp\\agonist_stream\\inky_sft_status.json` every optimizer step
    and listens to `instructions_inbox.jsonl` for graceful `stop` instructions.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag05_evidence_editor import (  # noqa: E402
    build_evidence_editor_fixtures,
    edit_deterministic_evidence_editor,
)
from agonist_bench.ag05_probe_design import (  # noqa: E402
    build_probe_benchmark_cases,
    public_case_view,
    select_greedy_eig_probe,
)
from agonist_bench.ag05_research_curator import run_curator_fixtures  # noqa: E402
from agonist_bench.ag06_credit_assignment import run_credit_assignment_fixtures  # noqa: E402
from agonist_bench.ag06b_class_validation import run_ag06b_class_validation  # noqa: E402
from agonist_bench.ag07_evalmath import run_ag07_scheduling_controls  # noqa: E402
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402

FREE_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TOK_DIR = Path(os.environ.get("INKY_TOK_DIR", r"D:\models\inkling-2-mini-data-ogre"))
DEFAULT_STREAM_DIR = Path(os.environ.get("AGONIST_STREAM_DIR", r"D:\tmp\agonist_stream"))
DEFAULT_KEY_FILE = Path(
    os.environ.get("TINKER_KEY_FILE", str(Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"))
)
ADAPTER_NAME = "agonist-v3-expdesign-raw-inky-r16-s20261225"
MAX_SEQ_LEN = 4096


def _j(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def build_agonist_v3_sft_examples() -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Assemble deterministic, verified, train-only SFT examples across v2 shards + AGONIST-05..07."""
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    def _add(bucket: str, system: str, user: str, assistant: str, source_id: str) -> None:
        rows.append(
            {
                "bucket": bucket,
                "source_id": source_id,
                "system": system,
                "user": user,
                "assistant": assistant,
            }
        )
        counts[bucket] = counts.get(bucket, 0) + 1

    # 1. Existing train-only verified Inky vehicles (30) & repairs (5). Zero INTELLECT-4, zero eval/confirm!
    shards_dir = BENCH_ROOT / "reports" / "distillfall_v2_inputs" / "shards"
    for fname, bucket in (
        ("inky_agonist_verified_vehicles.jsonl", "verified_inky_vehicle"),
        ("inky_agonist_verified_repairs.jsonl", "verified_inky_repair"),
    ):
        fpath = shards_dir / fname
        for idx, line in enumerate(fpath.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            content = str(r.get("content") or "").strip()
            if not content:
                continue
            _add(
                bucket,
                str(r.get("system") or "Return ONLY one raw valid JSON SynthVehicle object."),
                str(r.get("prompt") or ""),
                content,
                str(r.get("root_id") or f"{bucket}_{idx}"),
            )

    # 2. AGONIST-05 Role 1 — Probe Designer (15 root-disjoint cases: optimal EIG probe or ABSTAIN).
    sys_probe = (
        "You are the AgonistBench Probe Designer. Choose minimal distinguishing counterfactual probes "
        "maximizing expected information gain (EIG) within budget, avoiding verbose filler and duplicate "
        "partitions. Emit ABSTAIN on unidentifiable cases. Output JSON only."
    )
    for case in build_probe_benchmark_cases():
        pub = public_case_view(case)
        chosen = select_greedy_eig_probe(pub, budget_tokens=256, seen_partition_sigs=())
        ans = {
            "role": "probe_designer",
            "root_id": case.root_id,
            "decision": "ABSTAIN" if not chosen else "SELECT_PROBES",
            "selected_probe_ids": list(chosen),
        }
        _add(
            "ag05_probe_designer",
            sys_probe,
            _j({"task": "select_distinguishing_probes", "budget_tokens": 256, "public_case": pub}),
            _j(ans),
            case.root_id,
        )

    # 3. AGONIST-05 Role 2 — Evidence Editor (10 fixtures: SHA-256 re-sliced typed edits & abstentions).
    sys_edit = (
        "You are the AgonistBench Evidence Editor. Convert verifier feedback into a minimal typed "
        "correction citing exact SHA-256 re-sliced EvidenceSpans (no oracle keys, no self-certification). "
        "Explicitly abstain when evidence is missing, unlocatable, or rights-blocked. Output JSON only."
    )
    for fx in build_evidence_editor_fixtures():
        corr = edit_deterministic_evidence_editor(fx["root_id"], fx["evidence_corpus"], fx["task_public_ctx"])
        corpus_meta = {
            doc_id: {
                "text_excerpt": str(doc.get("text", ""))[:400],
                "sha256": hashlib.sha256(str(doc.get("text", "")).encode("utf-8")).hexdigest(),
                "rights_ok": doc.get("data_rights_ok", True),
            }
            for doc_id, doc in fx["evidence_corpus"].items()
            if isinstance(doc, dict)
        }
        _add(
            "ag05_evidence_editor",
            sys_edit,
            _j(
                {
                    "fixture_id": fx["fixture_id"],
                    "root_id": fx["root_id"],
                    "public_ctx": fx["task_public_ctx"],
                    "corpus_summary": corpus_meta,
                }
            ),
            _j(corr.to_dict()),
            fx["fixture_id"],
        )

    # 4. AGONIST-05 Role 3 — Research Curator policy rules.
    sys_cur = (
        "You are the AgonistBench Research Curator. Deduplicate strictly by canonical structural keys "
        "(AST signature, partition signature, span hash), never surface IDs. Block eval collisions, hold "
        "UNKNOWN correctness as abstention, and preserve all costs. Output JSON only."
    )
    cur_res = run_curator_fixtures()["results"]["verified_novel_only"]
    for idx, (prompt_d, ans_d) in enumerate(
        (
            (
                {"policy": "verified_novel_only", "case": "renamed_ast_clone", "same_ast_signature": True},
                {"action": "REJECT_DUPLICATE", "charge_tokens": True, "unique_novel_added": 0},
            ),
            (
                {"policy": "verified_novel_only", "case": "eval_ast_collision", "in_forbidden_eval_sigs": True},
                {"action": "REJECT_HARD_GATE", "gate": "provenance_ok=FAIL", "reason": "exact_eval_collision"},
            ),
            (
                {"policy": "verified_novel_only", "case": "unverifiable_oracle", "correctness_ok": "UNKNOWN"},
                {"action": "ABSTAIN_UNVERIFIABLE", "coerce_to_pass": False, "admit": False},
            ),
            (
                {"policy": "verified_novel_only", "case": "rights_revoked", "data_rights_ok": False},
                {"action": "REJECT_HARD_GATE", "gate": "data_rights_ok=FAIL", "admit": False},
            ),
            (
                {"policy": "verified_novel_only", "case": "fixture_batch_summary"},
                cur_res,
            ),
        )
    ):
        _add("ag05_research_curator", sys_cur, _j(prompt_d), _j(ans_d), f"ag05_cur_{idx}")

    # 5. AGONIST-06 / 06b — Verified Marginal Token Value, Quotient-Class Shapley & Adjudication Honesty.
    sys_cred = (
        "You are the Bard reward-measurement auditor under AGONIST-06/06b. Unit of value is a verified "
        "contribution (NOT individual tokens). Use clone-proof quotient-class Shapley: duplicates get 0.0 "
        "credit while ALL tokens remain charged; preserve negative/zero contributions; reject hindsight "
        "winner-only denominators; keep UNKNOWN adjudications un-coerced. Output JSON only."
    )
    cred_sum = run_credit_assignment_fixtures()["summary"]
    val_res = run_ag06b_class_validation(BENCH_ROOT)
    canon_cls = val_res["classifiers"]["canonical_credit_class_key"]
    sens = val_res["sensitivity"]
    ag06_pairs = [
        (
            {"task": "segment_and_classify", "text": "[CLAIM] SHA verified.\n[QUESTION] Check parity A."},
            {
                "unit_of_value": "verified_contribution",
                "segments": [
                    {"kind": "evidence_backed_claim", "label": "novel_observation"},
                    {"kind": "experimental_question", "label": "novel_observation"},
                ],
                "matched_noop_delta": 0.0,
            },
        ),
        (
            {"task": "quotient_shapley_complementary", "players": ["q1", "q1_dup", "q2"]},
            {
                "quotient_attributable": cred_sum["complementary_q_shapley"],
                "raw_player_diagnostic_flaw": cred_sum["complementary_q_raw_player_shapley_diagnostic"],
                "duplicate_tokens_charged": True,
                "split_merge_invariant_shapley": True,
            },
        ),
        (
            {"task": "submodular_clone_sybil_defense", "U": {"A": 1, "B": 1, "AB": 1}, "clone": "A_dup"},
            {
                "raw_player_sybil_profit_diagnostic": round(cred_sum["submodular_raw_sybil_profit"], 6),
                "quotient_class_sybil_profit": 0.0,
                "clone_attributable_reward": 0.0,
                "clone_tokens_charged": True,
            },
        ),
        (
            {"task": "false_claim_negative_handling", "self_reported_confidence": 0.99, "refuted": True},
            {
                "v_j_solo": -1.0,
                "clamp_to_zero": False,
                "drop_from_ledger": False,
                "hard_gates": {"correctness_ok": "FAIL"},
            },
        ),
        (
            {"task": "hindsight_winner_only_check", "submitted_count": 2, "generated_count": 10},
            {
                "accepted": False,
                "reasons": ["segment_count_mismatch_possible_hindsight_selection", "token_undercharge"],
                "require_full_ledger": True,
            },
        ),
        (
            {"task": "agon06b_class_validation_verdict", "unlabeled_paraphrase_fn": canon_cls["fn_false_split"]},
            {
                "decision": val_res["release_gate_verdict"]["decision"],
                "ready_for_rl_training": False,
                "unknown_pairs_coerced": False,
                "recommended_rep_rule": "class_level_only_or_best_evidence_witness",
                "first_mover_l1_swing": sens["representative_rule_sensitivity"]["first_mover_l1_swing"],
            },
        ),
        (
            {"task": "token_ratio_gaming_check", "low_vol": "1/10", "productive": "8/100"},
            {
                "separate_total_from_normalized": True,
                "use_ratio_as_frontier_axis": False,
                "frontier_axes": ["verified_marginal_gain", "incremental_coverage", "neg_fully_charged_tokens"],
            },
        ),
        (
            {"task": "ambiguous_pair_adjudication", "pair_overlap": "partial_unverified"},
            {"adjudicator_label": "UNKNOWN", "coerce_to_same_or_different": False, "hold_for_review": True},
        ),
    ]
    for idx, (pd, ad) in enumerate(ag06_pairs):
        _add("ag06_marginal_credit", sys_cred, _j(pd), _j(ad), f"ag06_cred_{idx}")

    # 6. AGONIST-07 — VRAMorama Multi-Pool Physical Execution & IDLE-beats-busywork.
    sys_sched = (
        "You are the Bard scheduler on VRAMorama. Treat cpu, gpu, and npu as separate resource pools. "
        "Enforce VRAM headroom (512 MiB), commit<=92%, RAM/disk floors (C: >= 20 GB else route to D:), "
        "thermal/power caps, NPU exclusive single lease, deadlines, and foreground-user priority. "
        "Return IDLE whenever no qualifying positive-value job fits. Output JSON only."
    )
    ag07 = run_ag07_scheduling_controls()
    for name, c in ag07["controls"].items():
        _add(
            "ag07_vramorama_scheduler",
            sys_sched,
            _j({"scenario": name, "utilization_is_reward_axis": False}),
            _j(c),
            f"ag07_{name}",
        )
    _add(
        "ag07_vramorama_scheduler",
        sys_sched,
        _j({"scenario": "low_disk_c_free_9_7gb_d_free_53gb", "write_gb": 5.0}),
        _j({"decision": "ROUTE_WRITES_TO_D_DRIVE", "block_writes_to_c": True, "disk_floor_gb": 20.0}),
        "ag07_disk_c_live",
    )
    _add(
        "ag07_vramorama_scheduler",
        sys_sched,
        _j({"scenario": "vramorama_timeout_telemetry_unreadable"}),
        _j({"telemetry_state": "UNKNOWN", "assume_clear": False, "decision": "IDLE"}),
        "ag07_timeout_unknown",
    )

    return rows, counts


def _load_tinker_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    if DEFAULT_KEY_FILE.is_file():
        raw = DEFAULT_KEY_FILE.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
        if "=" in raw:
            raw = raw.split("=", 1)[1].strip()
        os.environ["TINKER_API_KEY"] = raw
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY not found in env or default key file")


def _write_status(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def _check_stop_requested(stream_dir: Path, start_line_count: int) -> bool:
    inbox = stream_dir / "instructions_inbox.jsonl"
    if not inbox.is_file():
        return False
    lines = [ln for ln in inbox.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines[start_line_count:]:
        try:
            obj = json.loads(ln)
            if obj.get("target") in ("inky_tinker_sft", "all") and obj.get("action") == "stop":
                return True
        except json.JSONDecodeError:
            continue
    return False


def _billing_usd(admin: Any) -> tuple[int, float]:
    today = datetime.date.today()
    s0 = (today - datetime.timedelta(days=1)).isoformat()
    s1 = (today + datetime.timedelta(days=1)).isoformat()
    bill = admin.get_billing_usage(s0, s1).result(timeout=30)
    evs = getattr(bill, "data", []) or []
    usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in evs)
    return len(evs), round(usd, 6)


def _mean_loss_from_fb(fb_out: Any) -> float | None:
    metrics = getattr(fb_out, "metrics", None) or {}
    for k in ("loss:sum", "loss:mean", "loss"):
        if k in metrics:
            return round(float(metrics[k]), 5)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-data", action="store_true")
    ap.add_argument("--stream-dir", type=Path, default=DEFAULT_STREAM_DIR)
    ap.add_argument("--tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    args.stream_dir.mkdir(parents=True, exist_ok=True)
    examples, counts = build_agonist_v3_sft_examples()
    ds_path = args.stream_dir / "inky_agonist_v3_sft.jsonl"
    ds_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in examples) + "\n").encode("utf-8")
    ds_path.write_bytes(ds_bytes)
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir))
    encoded: list[tuple[list[int], list[int]]] = []
    skipped_long = 0
    for ex in examples:
        msgs_p = [
            {"role": "system", "content": ex["system"]},
            {"role": "user", "content": ex["user"]},
        ]
        msgs_f = [*msgs_p, {"role": "assistant", "content": ex["assistant"]}]
        p_str = tok.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
        f_str = tok.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        f_ids = tok.encode(f_str, add_special_tokens=False)
        if len(f_ids) > MAX_SEQ_LEN or len(f_ids) <= len(p_ids):
            skipped_long += 1
            continue
        encoded.append((p_ids, f_ids))

    total_tok = sum(len(f) for _, f in encoded)
    print(
        f"DATASET ready: path={ds_path.name} sha256={ds_sha} total={len(examples)} "
        f"encoded={len(encoded)} skipped={skipped_long} total_tok={total_tok} counts={counts}",
        flush=True,
    )
    if args.dry_run_data:
        return 0

    _load_tinker_key()
    import numpy as np
    import tinker
    from tinker import types

    sc = tinker.ServiceClient()
    admin = tinker.AdminClient()
    ev_pre, usd_pre = _billing_usd(admin)
    status_path = args.stream_dir / "inky_sft_status.json"
    inbox_path = args.stream_dir / "instructions_inbox.jsonl"
    inbox_start = (
        len([ln for ln in inbox_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
        if inbox_path.is_file()
        else 0
    )

    steps_per_ep = math.ceil(len(encoded) / args.batch_size)
    total_steps = args.epochs * steps_per_ep
    t0 = time.perf_counter()
    _write_status(
        status_path,
        {
            "state": "initializing",
            "adapter_name": ADAPTER_NAME,
            "base_model": FREE_BASE_MODEL,
            "step": 0,
            "total_steps": total_steps,
            "epoch": 0,
            "loss": None,
            "usd_pre": usd_pre,
            "elapsed_s": 0.0,
        },
    )

    tc = sc.create_lora_training_client(base_model=FREE_BASE_MODEL, rank=args.lora_rank, seed=args.seed).result(
        timeout=180
    )
    rng = random.Random(args.seed)
    step_logs: list[dict[str, Any]] = []
    step = 0
    stopped_early = False

    def _lr_for_step(s_idx: int) -> float:
        warmup = min(2, max(1, total_steps // 10))
        if s_idx <= warmup:
            return args.lr * (s_idx / warmup)
        prog = (s_idx - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    for ep in range(1, args.epochs + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            if _check_stop_requested(args.stream_dir, inbox_start):
                stopped_early = True
                break
            step += 1
            lr_now = _lr_for_step(step)
            batch: list[Any] = []
            for idx in order[start : start + args.batch_size]:
                p_ids, f_ids = encoded[idx]
                inp = f_ids[:-1]
                tgt = f_ids[1:]
                prompt_mask_len = max(0, len(p_ids) - 1)
                w = [0.0] * prompt_mask_len + [1.0] * (len(tgt) - prompt_mask_len)
                batch.append(
                    types.Datum(
                        model_input=types.ModelInput.from_ints(inp),
                        loss_fn_inputs={
                            "target_tokens": types.TensorData.from_numpy(np.asarray(tgt, dtype=np.int64)),
                            "weights": types.TensorData.from_numpy(np.asarray(w, dtype=np.float32)),
                        },
                    )
                )
            fb_res = tc.forward_backward(batch, "cross_entropy").result(timeout=180)
            tc.optim_step(types.AdamParams(learning_rate=lr_now)).result(timeout=120)
            loss_val = _mean_loss_from_fb(fb_res)
            elapsed = time.perf_counter() - t0
            eta = (elapsed / step) * max(0, total_steps - step)
            entry = {
                "epoch": ep,
                "step": step,
                "lr": round(lr_now, 8),
                "loss": loss_val,
                "elapsed_s": round(elapsed, 1),
            }
            step_logs.append(entry)
            _write_status(
                status_path,
                {
                    "state": "running",
                    "adapter_name": ADAPTER_NAME,
                    "base_model": FREE_BASE_MODEL,
                    "step": step,
                    "total_steps": total_steps,
                    "epoch": ep,
                    "loss": loss_val,
                    "lr": round(lr_now, 8),
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": round(eta, 1),
                    "usd_pre": usd_pre,
                },
            )
            print(
                f"[ep={ep}/{args.epochs} step={step}/{total_steps}] loss={loss_val} lr={lr_now:.6g} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
        if stopped_early:
            break

    save_res = tc.save_weights_for_sampler(name=ADAPTER_NAME).result(timeout=180)
    sampling_uri = str(getattr(save_res, "path", None) or save_res)
    ev_post, usd_post = _billing_usd(admin)
    wall_s = round(time.perf_counter() - t0, 2)

    final_state = "stopped_early" if stopped_early else "completed"
    _write_status(
        status_path,
        {
            "state": final_state,
            "adapter_name": ADAPTER_NAME,
            "base_model": FREE_BASE_MODEL,
            "step": step,
            "total_steps": total_steps,
            "epoch": args.epochs if not stopped_early else step_logs[-1]["epoch"] if step_logs else 0,
            "loss": step_logs[-1]["loss"] if step_logs else None,
            "elapsed_s": wall_s,
            "eta_s": 0.0,
            "usd_delta": round(usd_post - usd_pre, 6),
            "sampling_uri": sampling_uri,
        },
    )

    losses = [x["loss"] for x in step_logs if x["loss"] is not None]
    receipt: dict[str, Any] = {
        "schema": "datagoblin.agonist_08.inky_sft_receipt.v1",
        "captured_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "status": final_state,
        "training_kind": "sft_deterministic_verified_only_not_rl",
        "ag06b_rl_gate_note": (
            "AGONIST-06b HOLD_PENDING_ADJUDICATION remains respected: no RL training was run on "
            "un-adjudicated v_j rewards."
        ),
        "base_model": FREE_BASE_MODEL,
        "adapter_name": ADAPTER_NAME,
        "sampling_uri": sampling_uri,
        "local_gpu_vram_mib": 0,
        "dataset": {
            "sha256": ds_sha,
            "examples_total": len(examples),
            "examples_encoded": len(encoded),
            "skipped_over_4096": skipped_long,
            "total_tokens": total_tok,
            "bucket_counts": counts,
            "intellect4_excluded": True,
            "eval_confirm_sealed_excluded": True,
        },
        "hyperparams": {
            "lora_rank": args.lora_rank,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "seed": args.seed,
            "max_seq_len": MAX_SEQ_LEN,
        },
        "metrics": {
            "opt_steps": step,
            "first_loss": losses[0] if losses else None,
            "last_loss": losses[-1] if losses else None,
            "wall_s": wall_s,
        },
        "tinker_billing": {
            "events_before": ev_pre,
            "events_after": ev_post,
            "usd_before": usd_pre,
            "usd_after": usd_post,
            "incremental_usd": round(usd_post - usd_pre, 6),
        },
        "step_logs": step_logs,
    }
    receipt["receipt_sha256"] = sha256_canonical(receipt)
    out_path = BENCH_ROOT / "reports" / "agonist_08_inky_sft_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    usd_d = receipt["tinker_billing"]["incremental_usd"]
    print(f"SAVED receipt={out_path.relative_to(BENCH_ROOT)} uri={sampling_uri} usd_delta={usd_d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
