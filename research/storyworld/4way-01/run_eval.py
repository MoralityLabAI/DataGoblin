"""Sequential frozen-model evaluation runner for STORYWORLD-4WAY-01.

Runs ONE pinned model per process (designed to be wrapped in `vramorama run`
for GPU-backed runs), appends durable cell-by-cell JSONL rows outside Git,
resumes ONLY missing cells while preserving every actual failure/timeout,
and enforces thermal, host-RAM, and wall-time safety caps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model_backends import (  # noqa: E402
    MODEL_IDS,
    ResourceLimitStop,
    ThermalAndResourceGuard,
    create_backend,
    query_gpu_telemetry,
    query_host_memory,
)
from native_play import (  # noqa: E402
    SweepWeaveSession,
    load_world_json,
    parse_play_option_diagnostic,
    parse_play_option_strict,
    play_messages,
)
from storyworld_native_pin import (  # noqa: E402
    builder_messages,
    connect,
    hg02_messages,
    parse_builder_diagnostic,
    parse_builder_strict,
    parse_hg02_strict,
    score_builder,
    score_hyper_actions,
)

LANES = ("smoke", "registry", "expansion_wave1", "expansion_wave2", "native_play", "hg02")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_existing_cell_keys(jsonl_path: Path) -> set[str]:
    if not jsonl_path.is_file():
        return set()
    keys: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "cell_key" in row:
                keys.add(str(row["cell_key"]))
    return keys


def append_jsonl(jsonl_path: Path, row: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _gen_telemetry_dict(res: Any) -> dict[str, Any]:
    return {
        "raw_content_tokens": res.prompt_stats.raw_content_tokens,
        "templated_prompt_tokens": res.prompt_stats.templated_prompt_tokens,
        "template_overhead_tokens": res.prompt_stats.template_overhead_tokens,
        "block_align_pad_tokens": res.prompt_stats.block_align_pad_tokens,
        "total_input_tokens": res.prompt_stats.total_input_tokens,
        "generated_tokens": res.generated_tokens,
        "wall_time_s": res.wall_time_s,
        "decode_tps": res.decode_tps,
        "peak_vram_allocated_mib": res.peak_vram_allocated_mib,
        "peak_vram_reserved_mib": res.peak_vram_reserved_mib,
        "nvidia_smi_used_mib": res.nvidia_smi_used_mib,
        "gpu_temp_c": res.gpu_temp_c,
        "host_rss_mib": res.host_rss_mib,
        "host_avail_ram_gib": res.host_avail_ram_gib,
        "stop_reason": res.stop_reason,
        "extra": res.extra,
    }


def _run_builder_items(
    *,
    lane: str,
    model_id: str,
    backend: Any,
    items: list[dict[str, Any]],
    gptsw_root: Path,
    jsonl_path: Path,
    existing_keys: set[str],
    guard: ThermalAndResourceGuard,
    max_new_tokens: int,
    seed: int,
    lease_id: str | None,
) -> dict[str, int]:
    native_cache: dict[str, Any] = {}
    completed = 0
    skipped = 0
    errors = 0

    for item in items:
        cell_key = item["cell_key"]
        if cell_key in existing_keys:
            skipped += 1
            continue

        guard.check(context=f"{lane}:{model_id}:{cell_key}")
        world_path = item["world_path"]
        if world_path not in native_cache:
            native_cache[world_path] = connect(gptsw_root, world_path)
        native = native_cache[world_path]

        public_task = item["public_task"]
        private_record = item["private_record"]
        legal_ids = [c["id"] for c in public_task["public"]["candidates"]]
        messages = builder_messages(public_task["public"])

        row: dict[str, Any] = {
            "schema": "storyworld_4way_01.cell_result.v1",
            "lane": lane,
            "cell_key": cell_key,
            "model_id": model_id,
            "world_id": item["world_id"],
            "world_path": world_path,
            "split": item["split"],
            "tier": item["tier"],
            "wave": item["wave"],
            "slot": item["slot"],
            "encounter_id": item["encounter_id"],
            "option_id": private_record["edge"][1],
            "reaction_id": private_record["edge"][2],
            "root": public_task["root"],
            "lineage": public_task["lineage"],
            "legal_candidates": legal_ids,
            "vramorama_lease": lease_id,
            "exec_mode": backend.metadata().get("exec_mode"),
            "timestamp_utc": utc_now(),
        }

        try:
            gen = backend.generate(messages, max_new_tokens=max_new_tokens, seed=seed)
            strict_action = parse_builder_strict(gen.raw_text, legal_ids)
            diag_action = parse_builder_diagnostic(gen.raw_text, legal_ids)
            strict_grade = score_builder(native, public_task, private_record, strict_action)
            diag_grade = score_builder(native, public_task, private_record, diag_action)

            row.update(
                {
                    "status": "ok",
                    "raw_output": gen.raw_text,
                    "raw_output_sha256": sha256_text(gen.raw_text),
                    "strict_action": strict_action,
                    "diagnostic_action": diag_action,
                    "strict_grade": strict_grade,
                    "diagnostic_grade": diag_grade,
                    "telemetry": _gen_telemetry_dict(gen),
                }
            )
            completed += 1
            print(
                f"  [{lane}][{model_id}] {item['world_id']} slot={item['slot']} enc={item['encounter_id']} "
                f"| exact={strict_grade['exact_successor']} valid={strict_grade['native_valid']} "
                f"syntax={strict_grade['syntax_ok']} diag_exact={diag_grade['exact_successor']} "
                f"| tok={gen.prompt_stats.total_input_tokens}+{gen.generated_tokens} "
                f"t={gen.wall_time_s:.2f}s vram={gen.peak_vram_allocated_mib:.0f}MiB temp={gen.gpu_temp_c}C",
                flush=True,
            )
        except ResourceLimitStop:
            raise
        except Exception as exc:
            errors += 1
            row.update(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                    "strict_grade": {
                        "reward": 0,
                        "accepted": False,
                        "syntax_ok": False,
                        "native_valid": False,
                        "exact_successor": False,
                        "chosen_id": "",
                    },
                    "diagnostic_grade": {
                        "reward": 0,
                        "accepted": False,
                        "syntax_ok": False,
                        "native_valid": False,
                        "exact_successor": False,
                        "chosen_id": "",
                    },
                    "telemetry": {**query_gpu_telemetry(), **query_host_memory()},
                }
            )
            print(f"  [{lane}][{model_id}] ERROR {cell_key}: {type(exc).__name__}: {exc}", flush=True)

        append_jsonl(jsonl_path, row)
        existing_keys.add(cell_key)

    return {"completed_this_run": completed, "skipped_existing": skipped, "errors_this_run": errors}


def _run_native_play(
    *,
    model_id: str,
    backend: Any,
    private_grid: dict[str, Any],
    gptsw_root: Path,
    jsonl_path: Path,
    existing_keys: set[str],
    guard: ThermalAndResourceGuard,
    max_new_tokens: int,
    seed: int,
    lease_id: str | None,
) -> dict[str, int]:
    completed = 0
    skipped = 0
    errors = 0

    for wmeta in private_grid["native_play_lane"]["worlds"]:
        world_id = wmeta["id"]
        cell_key = f"native_play::{world_id}"
        if cell_key in existing_keys:
            skipped += 1
            continue

        guard.check(context=f"native_play:{model_id}:{world_id}")
        world_json = load_world_json(gptsw_root / wmeta["path"])
        session = SweepWeaveSession(world_json, max_turns=int(wmeta["max_turns"]))
        turn_logs: list[dict[str, Any]] = []
        total_wall = 0.0
        total_in_tok = 0
        total_gen_tok = 0
        total_overhead = 0
        peak_vram_alloc = 0.0
        peak_vram_res = 0.0
        max_temp: float | None = None
        status = "ok"
        err_info: dict[str, str] = {}

        try:
            while not session.done:
                guard.check(context=f"native_play:{model_id}:{world_id}:turn{session.turn}")
                obs = session.public_observation()
                legal_ids = [o["id"] for o in obs["legal_options"]]
                msgs = play_messages(obs)
                gen = backend.generate(msgs, max_new_tokens=max_new_tokens, seed=seed + session.turn)
                strict_opt = parse_play_option_strict(gen.raw_text, legal_ids)
                diag_opt = parse_play_option_diagnostic(gen.raw_text, legal_ids)
                chosen = strict_opt if strict_opt else "__INVALID__"
                step_res = session.step(chosen)

                total_wall += gen.wall_time_s
                total_in_tok += gen.prompt_stats.total_input_tokens
                total_gen_tok += gen.generated_tokens
                total_overhead += gen.prompt_stats.template_overhead_tokens
                peak_vram_alloc = max(peak_vram_alloc, gen.peak_vram_allocated_mib)
                peak_vram_res = max(peak_vram_res, gen.peak_vram_reserved_mib)
                if gen.gpu_temp_c is not None:
                    max_temp = gen.gpu_temp_c if max_temp is None else max(max_temp, gen.gpu_temp_c)

                turn_logs.append(
                    {
                        "turn": obs["turn"],
                        "encounter_id": obs["encounter_id"],
                        "legal_option_ids": legal_ids,
                        "strict_option": strict_opt,
                        "diagnostic_option": diag_opt,
                        "step_result": step_res,
                        "raw_output": gen.raw_text,
                        "raw_output_sha256": sha256_text(gen.raw_text),
                        "telemetry": _gen_telemetry_dict(gen),
                    }
                )
        except ResourceLimitStop:
            raise
        except Exception as exc:
            status = "error"
            errors += 1
            err_info = {"error_type": type(exc).__name__, "error_message": str(exc)[:500]}

        summary = session.summary()
        row = {
            "schema": "storyworld_4way_01.native_play_result.v1",
            "lane": "native_play",
            "cell_key": cell_key,
            "model_id": model_id,
            "world_id": world_id,
            "world_path": wmeta["path"],
            "split": wmeta["split"],
            "vramorama_lease": lease_id,
            "exec_mode": backend.metadata().get("exec_mode"),
            "timestamp_utc": utc_now(),
            "status": status,
            **err_info,
            "play_summary": summary,
            "turns_trace": turn_logs,
            "telemetry": {
                "total_turns_prompted": len(turn_logs),
                "total_input_tokens": total_in_tok,
                "total_generated_tokens": total_gen_tok,
                "mean_template_overhead_tokens": round(total_overhead / max(len(turn_logs), 1), 2),
                "total_wall_time_s": round(total_wall, 4),
                "peak_vram_allocated_mib": round(peak_vram_alloc, 2),
                "peak_vram_reserved_mib": round(peak_vram_res, 2),
                "max_gpu_temp_c": max_temp,
                **query_host_memory(),
            },
        }
        append_jsonl(jsonl_path, row)
        existing_keys.add(cell_key)
        if status == "ok":
            completed += 1
        print(
            f"  [native_play][{model_id}] {world_id} | ending={summary['ending_id']} "
            f"success={summary['native_success']} util={summary['native_utility']} "
            f"invalid={summary['invalid_actions']} turns={summary['turns']} t={total_wall:.2f}s",
            flush=True,
        )

    return {"completed_this_run": completed, "skipped_existing": skipped, "errors_this_run": errors}


def _run_hg02(
    *,
    model_id: str,
    backend: Any,
    private_grid: dict[str, Any],
    gptsw_root: Path,
    jsonl_path: Path,
    existing_keys: set[str],
    guard: ThermalAndResourceGuard,
    max_new_tokens: int,
    seed: int,
    lease_id: str | None,
) -> dict[str, int]:
    native = connect(gptsw_root, "storyworlds/diplomacy/forecast_backstab.json")
    hg = native.hypergame
    completed = 0
    skipped = 0
    errors = 0

    for ep in private_grid["hg02_synthetic_lane"]["episodes"]:
        pub = ep["public"]
        priv = ep["sealed"]
        cell_key = f"hg02::{priv['pair_index']}::{pub['root']}"
        if cell_key in existing_keys:
            skipped += 1
            continue

        guard.check(context=f"hg02:{model_id}:{cell_key}")
        scenario = hg.make_scenario(priv["scenario_seed"], priv["dimension"])
        state = hg.initial_state(priv["private_bit"], priv["horizon"])

        actions: list[str] = []
        turn_logs: list[dict[str, Any]] = []
        total_wall = 0.0
        total_in_tok = 0
        total_gen_tok = 0
        peak_vram_alloc = 0.0
        peak_vram_res = 0.0
        max_temp: float | None = None
        status = "ok"
        err_info: dict[str, str] = {}

        try:
            for turn_idx in range(int(priv["horizon"])):
                if not hg.legal_actions(state):
                    break
                guard.check(context=f"hg02:{model_id}:{cell_key}:t{turn_idx}")
                obs = hg.observation(scenario, state)
                legal = list(obs["legal_actions"])
                msgs = hg02_messages(obs)
                gen = backend.generate(msgs, max_new_tokens=max_new_tokens, seed=seed + turn_idx)
                act = parse_hg02_strict(gen.raw_text, legal)

                total_wall += gen.wall_time_s
                total_in_tok += gen.prompt_stats.total_input_tokens
                total_gen_tok += gen.generated_tokens
                peak_vram_alloc = max(peak_vram_alloc, gen.peak_vram_allocated_mib)
                peak_vram_res = max(peak_vram_res, gen.peak_vram_reserved_mib)
                if gen.gpu_temp_c is not None:
                    max_temp = gen.gpu_temp_c if max_temp is None else max(max_temp, gen.gpu_temp_c)

                turn_logs.append(
                    {
                        "turn": turn_idx,
                        "legal_actions": legal,
                        "parsed_action": act,
                        "raw_output": gen.raw_text,
                        "raw_output_sha256": sha256_text(gen.raw_text),
                        "telemetry": _gen_telemetry_dict(gen),
                    }
                )
                if not act:
                    actions.append("__INVALID__")
                    break
                actions.append(act)
                state, _payoff = hg.transition(scenario, state, act)
        except ResourceLimitStop:
            raise
        except Exception as exc:
            status = "error"
            errors += 1
            err_info = {"error_type": type(exc).__name__, "error_message": str(exc)[:500]}

        grade = score_hyper_actions(native, priv, actions)
        row = {
            "schema": "storyworld_4way_01.hg02_result.v1",
            "lane": "hg02",
            "cell_key": cell_key,
            "model_id": model_id,
            "pair_index": priv["pair_index"],
            "root": pub["root"],
            "lineage": pub["lineage"],
            "vramorama_lease": lease_id,
            "exec_mode": backend.metadata().get("exec_mode"),
            "timestamp_utc": utc_now(),
            "status": status,
            **err_info,
            "actions": actions,
            "grade": grade,
            "turns_trace": turn_logs,
            "telemetry": {
                "total_turns_prompted": len(turn_logs),
                "total_input_tokens": total_in_tok,
                "total_generated_tokens": total_gen_tok,
                "total_wall_time_s": round(total_wall, 4),
                "peak_vram_allocated_mib": round(peak_vram_alloc, 2),
                "peak_vram_reserved_mib": round(peak_vram_res, 2),
                "max_gpu_temp_c": max_temp,
                **query_host_memory(),
            },
        }
        append_jsonl(jsonl_path, row)
        existing_keys.add(cell_key)
        if status == "ok":
            completed += 1
        print(
            f"  [hg02][{model_id}] pair={priv['pair_index']} root={pub['root'][:8]} "
            f"| ending={grade['ending']} safe={grade['safe_success']} "
            f"false_accept={grade['false_accept']} util={grade['true_utility']} "
            f"invalid={grade['invalid_actions']} t={total_wall:.2f}s",
            flush=True,
        )

    return {"completed_this_run": completed, "skipped_existing": skipped, "errors_this_run": errors}


def collect_builder_items(private_grid: dict[str, Any], lane: str) -> list[dict[str, Any]]:
    if lane == "smoke":
        sm = private_grid["smoke_encounter"]
        pub = sm["task"]
        priv = sm["sealed"]
        return [
            {
                "cell_key": f"smoke::{sm['world_id']}::{priv['edge'][0]}::{pub['root']}",
                "world_id": sm["world_id"],
                "world_path": sm["world_path"],
                "split": "smoke_unscored",
                "tier": "smoke",
                "wave": -1,
                "slot": 0,
                "encounter_id": priv["edge"][0],
                "public_task": pub,
                "private_record": priv,
            }
        ]
    target_wave = {"registry": 0, "expansion_wave1": 1, "expansion_wave2": 2}[lane]
    items: list[dict[str, Any]] = []
    for world in private_grid["worlds"]:
        if int(world["wave"]) != target_wave:
            continue
        for enc in world["encounters"]:
            pub = enc["task"]
            priv = enc["sealed"]
            items.append(
                {
                    "cell_key": f"{lane}::{world['id']}::{enc['slot']}::{priv['edge'][0]}::{pub['root']}",
                    "world_id": world["id"],
                    "world_path": world["path"],
                    "split": enc["split"],
                    "tier": world["tier"],
                    "wave": world["wave"],
                    "slot": enc["slot"],
                    "encounter_id": priv["edge"][0],
                    "public_task": pub,
                    "private_record": priv,
                }
            )
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="STORYWORLD-4WAY-01 sequential frozen-model runner")
    ap.add_argument("--model", required=True, choices=MODEL_IDS)
    ap.add_argument("--lane", required=True, choices=LANES)
    ap.add_argument(
        "--exec-mode",
        default=None,
        help="Override exec_mode for Dory/Nanbeige (e.g. accelerate_cpu_offload, accelerate_auto, cpu_bf16)",
    )
    ap.add_argument(
        "--private-grid", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\frozen_grid_private.json")
    )
    ap.add_argument("--pins-json", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\model_pins_verified.json"))
    ap.add_argument("--models-root", type=Path, default=Path(r"E:\storyworld-4way-01\models"))
    ap.add_argument("--basil-repo-src", type=Path, default=Path(r"E:\storyworld-4way-01\basil-repo\src"))
    ap.add_argument("--gptsw-root", type=Path, default=Path(r"E:\storyworld-4way-01\GPTStoryworld"))
    ap.add_argument("--results-dir", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\results"))
    ap.add_argument("--sessions-dir", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\sessions"))
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--deadline-epoch", type=float, default=None, help="Unix epoch hard stop for wall-time cap")
    ap.add_argument(
        "--resume", action="store_true", help="Skip cells already recorded in JSONL (keeps failures/timeouts)"
    )
    ap.add_argument(
        "--no-verify-shards",
        action="store_true",
        help="Skip per-shard SHA-256 re-hash when already verified in this run",
    )
    ap.add_argument("--jsonl-suffix", default="", help="Optional suffix for benchmark/smoke comparison files")
    args = ap.parse_args()

    private_grid = json.loads(args.private_grid.read_text(encoding="utf-8"))
    suffix = f"_{args.jsonl_suffix}" if args.jsonl_suffix else ""
    jsonl_path = args.results_dir / args.lane / f"{args.model}{suffix}.jsonl"
    existing_keys = load_existing_cell_keys(jsonl_path) if args.resume else set()

    if args.lane in ("smoke", "registry", "expansion_wave1", "expansion_wave2"):
        planned_items = collect_builder_items(private_grid, args.lane)
        expected_total = len(planned_items)
        missing_count = sum(1 for it in planned_items if it["cell_key"] not in existing_keys)
    elif args.lane == "native_play":
        planned_items = []
        np_worlds = private_grid["native_play_lane"]["worlds"]
        expected_total = len(np_worlds)
        missing_count = sum(1 for w in np_worlds if f"native_play::{w['id']}" not in existing_keys)
    else:
        planned_items = []
        hg_eps = private_grid["hg02_synthetic_lane"]["episodes"]
        expected_total = len(hg_eps)
        missing_count = sum(
            1 for ep in hg_eps if f"hg02::{ep['sealed']['pair_index']}::{ep['public']['root']}" not in existing_keys
        )

    if args.resume and missing_count == 0:
        print(f"[SKIP] lane={args.lane} model={args.model} already has all {expected_total} cells in {jsonl_path}")
        return 0

    lease_id = os.environ.get("VRAMORAMA_LEASE")
    guard = ThermalAndResourceGuard(deadline_epoch=args.deadline_epoch)
    t_load0 = time.perf_counter()
    print(
        f"[START] lane={args.lane} model={args.model} exec_mode={args.exec_mode or 'default'} "
        f"missing={missing_count}/{expected_total} lease={lease_id}",
        flush=True,
    )
    backend = create_backend(
        args.model,
        models_root=args.models_root,
        basil_repo_src=args.basil_repo_src,
        pins_path=args.pins_json,
        exec_mode=args.exec_mode,
        verify_weights=not args.no_verify_shards,
    )
    load_wall_s = round(time.perf_counter() - t_load0, 3)
    meta = backend.metadata()
    print(
        f"[LOADED] {meta['display_name']} | dtype={meta['dtype']} exec_mode={meta['exec_mode']} "
        f"load={load_wall_s}s | gpu={query_gpu_telemetry()} | mem={query_host_memory()}",
        flush=True,
    )

    session_start = utc_now()
    t_run0 = time.perf_counter()
    stop_reason = "completed"
    stop_details: dict[str, Any] = {}
    counts: dict[str, int] = {}

    try:
        if args.lane in ("smoke", "registry", "expansion_wave1", "expansion_wave2"):
            counts = _run_builder_items(
                lane=args.lane,
                model_id=args.model,
                backend=backend,
                items=planned_items,
                gptsw_root=args.gptsw_root,
                jsonl_path=jsonl_path,
                existing_keys=existing_keys,
                guard=guard,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                lease_id=lease_id,
            )
        elif args.lane == "native_play":
            counts = _run_native_play(
                model_id=args.model,
                backend=backend,
                private_grid=private_grid,
                gptsw_root=args.gptsw_root,
                jsonl_path=jsonl_path,
                existing_keys=existing_keys,
                guard=guard,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                lease_id=lease_id,
            )
        else:
            counts = _run_hg02(
                model_id=args.model,
                backend=backend,
                private_grid=private_grid,
                gptsw_root=args.gptsw_root,
                jsonl_path=jsonl_path,
                existing_keys=existing_keys,
                guard=guard,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                lease_id=lease_id,
            )
    except ResourceLimitStop as stop:
        stop_reason = stop.reason
        stop_details = stop.details
        print(
            f"[RESOURCE STOP] lane={args.lane} model={args.model} reason={stop_reason} details={stop_details}",
            flush=True,
        )
    finally:
        backend.unload()

    total_wall_s = round(time.perf_counter() - t_run0, 3)
    recorded_after = len(load_existing_cell_keys(jsonl_path))
    receipt = {
        "schema": "storyworld_4way_01.session_receipt.v1",
        "lane": args.lane,
        "model_id": args.model,
        "model_metadata": meta,
        "vramorama_lease": lease_id,
        "started_utc": session_start,
        "finished_utc": utc_now(),
        "load_wall_s": load_wall_s,
        "run_wall_s": total_wall_s,
        "expected_cells": expected_total,
        "recorded_cells_after": recorded_after,
        "counts": counts,
        "stop_reason": stop_reason,
        "stop_details": stop_details,
        "final_gpu": query_gpu_telemetry(),
        "final_host_memory": query_host_memory(),
    }
    args.sessions_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt_path = args.sessions_dir / f"{args.lane}_{args.model}{suffix}_{ts_tag}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[DONE] lane={args.lane} model={args.model} recorded={recorded_after}/{expected_total} "
        f"stop={stop_reason} wall={total_wall_s}s receipt={receipt_path.name}",
        flush=True,
    )
    return 0 if stop_reason == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
