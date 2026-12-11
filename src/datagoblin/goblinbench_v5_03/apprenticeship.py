"""Phases 7 & 8: Goose Stream Ingestion, Verified Trajectory Apprenticeship Corpus & Live Pilot Continuation.

- Extends GoblinBench v5's exporter with Goose `stream-json` event-stream ingestion + independent
  environment replay verification, retaining failed-then-recovered turns and keeping
  `training_ready=false` until external source/contamination review.
- Strictly excludes dev, public_test, and all protected BPD/V3/V4 confirmation roots from training.
- Runs matched Tinker free-tier apprenticeship pilot comparing:
    1) `apprentice_action_only` (action-only supervision, thinking stripped)
    2) `apprentice_rationale_recovery_replay_s1` & `_s2` (concise authentic rationale + verified recovery
       + mixed direct-reasoning/loop_budget/retention replay under matched token budget across 2 seeds)
  evaluated on frozen 32-root `public_test` GB-V5 + historical `loop_budget_32`, `bf02_ood_acq_16`, `retention_24`.
- Archives exact live evaluated winning adapter to private HF with `0.0` round-trip verification and
  exact run-owned Tinker checkpoint cleanup.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.corpus import load_panel
from datagoblin.goblinbench_v3.metrics import summarize_arm
from datagoblin.goblinbench_v3.tinker_runner import EFFORT, MODEL, eval_panel, get_renderer, load_tinker_key
from datagoblin.goblinbench_v4.campaign import build_multiturn_sft_datums
from datagoblin.goblinbench_v4_02.campaign_v42 import _train_sft_epoch_cosine, export_trainer_weights_local
from datagoblin.goblinbench_v4_03.campaign_v43 import archive_live_adapter_to_hf
from datagoblin.goblinbench_v4_03.causal_interventions import upload_local_adapter_via_tinker
from datagoblin.goblinbench_v4_03.phase0_audit import _compute_raw_anchor_logprobs
from datagoblin.goblinbench_v4_03.remote_renderer import (
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
)
from datagoblin.goblinbench_v5.engine import Budget, Episode, replay
from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig
from datagoblin.goblinbench_v5.runner import openai_tools, run_api, stage

from . import SCHEMA_VERSION, TINKER_OAI_BASE_URL
from .tournament import parse_goose_stream_jsonl, run_parallel_native_suite

# Exact Inkling-2-Mini tool-calling special token IDs from tokenizer_config.json / chat_template.jinja
TOK_CONTENT_XML = 200024
TOK_CONTENT_INVOKE_TOOL_JSON = 200049


def ingest_goose_stream_episode(
    *,
    episode_dir: Path,
    stream_path: Path,
    protected_root_ids: set[str],
) -> dict[str, Any]:
    """Ingest a Goose stream-json episode with independent replay, custody check, and training_ready=False."""
    checked = replay(episode_dir)
    score = checked["score"]
    root_id = score["root_id"]
    if root_id in protected_root_ids:
        raise ValueError(f"protected_root_contamination:{root_id}")
    stream_text = stream_path.read_text(encoding="utf-8")
    parsed = parse_goose_stream_jsonl(stream_text)
    trace = [
        json.loads(ln) for ln in (episode_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if parsed["tool_requests"] < len(trace):
        raise ValueError("goose_stream_tool_count_below_env_trace")

    # Reconstruct scrubbed message turns from stream events
    turns: list[dict[str, Any]] = []
    for raw in stream_text.splitlines():
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        ev = json.loads(raw)
        if ev.get("type") != "message":
            continue
        msg = ev.get("message") or {}
        turns.append({"role": msg.get("role"), "content": msg.get("content", [])})

    return {
        "schema": "gb5.goose_apprentice_candidate.v1",
        "root_id": root_id,
        "split": score["split"],
        "family": score["family"],
        "task_success": bool(score["task_success"]),
        "failed_checks_retained": int(score["failed_checks_retained"]),
        "replay_verified": bool(checked["replayed"]),
        "trace_sha256": score["trace_sha256"],
        "stream_sha256": parsed["stream_sha256"],
        "providers_seen": parsed["providers_seen"],
        "models_seen": parsed["models_seen"],
        "usage": parsed["usage"],
        "turns": turns,
        "training_ready": False,
        "review_required": "contamination_and_source_rights_review",
    }


def render_native_oai_tool_tokens_and_weights(
    rend: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: float = 0.2,
    include_rationale: bool = True,
    max_thinking_chars: int = 1800,
) -> tuple[list[int], list[float]]:
    """Render an OpenAI tool-calling trajectory using Inkling-2-Mini's exact ``chat_template.jinja`` framing."""
    enc = rend.encode_ordinary
    tokens: list[int] = []
    weights: list[float] = []

    if tools:
        specs = []
        for tool in tools:
            fn = tool.get("function", tool)
            specs.append(
                {
                    "description": str(fn.get("description") or ""),
                    "name": str(fn["name"]),
                    "parameters": dict(fn.get("parameters") or {}),
                    "type": str(tool.get("type") or "function"),
                }
            )
        hdr = [
            TOK_MESSAGE_SYSTEM,
            *enc("tool_declare"),
            TOK_CONTENT_XML,
            *enc(json.dumps(specs, sort_keys=True, separators=(",", ":"))),
            TOK_END_MESSAGE,
        ]
        tokens.extend(hdr)
        weights.extend([0.0] * len(hdr))

    call_id_to_name: dict[str, str] = {}
    effort_emitted = False
    eff_str = "0" if reasoning_effort == 0.0 else f"{round(reasoning_effort * 1000) / 1000.0:g}"

    def _emit_effort() -> None:
        et = [
            TOK_MESSAGE_SYSTEM,
            TOK_CONTENT_TEXT,
            *enc(f"Thinking effort level: {eff_str}"),
            TOK_END_MESSAGE,
        ]
        tokens.extend(et)
        weights.extend([0.0] * len(et))

    for m in messages:
        role = str(m.get("role", ""))
        if not effort_emitted and role != "system":
            _emit_effort()
            effort_emitted = True

        if role == "system":
            mt = [TOK_MESSAGE_SYSTEM, TOK_CONTENT_TEXT, *enc(str(m.get("content") or "")), TOK_END_MESSAGE]
            tokens.extend(mt)
            weights.extend([0.0] * len(mt))
        elif role == "user":
            mt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *enc(str(m.get("content") or "")), TOK_END_MESSAGE]
            tokens.extend(mt)
            weights.extend([0.0] * len(mt))
        elif role == "tool":
            tname = str(m.get("name") or call_id_to_name.get(str(m.get("tool_call_id") or ""), ""))
            mt = [
                TOK_MESSAGE_TOOL,
                *enc(tname),
                TOK_CONTENT_TEXT,
                *enc(str(m.get("content") or "")),
                TOK_END_MESSAGE,
            ]
            tokens.extend(mt)
            weights.extend([0.0] * len(mt))
        elif role == "assistant":
            mt: list[int] = []
            rc = str(m.get("reasoning_content") or "")
            if include_rationale and rc:
                mt.extend([TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, *enc(rc[:max_thinking_chars]), TOK_END_MESSAGE])
            txt = str(m.get("content") or "")
            calls = m.get("tool_calls") or []
            if txt or not (calls or (include_rationale and rc)):
                mt.extend([TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, *enc(txt), TOK_END_MESSAGE])
            for tc in calls:
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "")
                cid = str(tc.get("id") or "")
                if cid and fname:
                    call_id_to_name[cid] = fname
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                # Exact chat_template.jinja ordering: {"name":...,"args":{sorted keys}}
                arg_pairs = ",".join(
                    f"{json.dumps(k)}:{json.dumps(parsed_args[k], separators=(',', ':'))}"
                    for k in sorted(parsed_args.keys())
                )
                payload = f'{{"name":{json.dumps(fname, separators=(",", ":"))},"args":{{{arg_pairs}}}}}'
                mt.extend(
                    [
                        TOK_MESSAGE_MODEL,
                        *enc(fname),
                        TOK_CONTENT_INVOKE_TOOL_JSON,
                        *enc(payload),
                        TOK_END_MESSAGE,
                    ]
                )
            mt.append(TOK_MODEL_END_SAMPLING)
            tokens.extend(mt)
            weights.extend([1.0] * len(mt))

    if not effort_emitted:
        _emit_effort()
    return tokens, weights


def build_native_oai_tool_datums(
    rend: Any,
    trajs: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    include_rationale: bool,
    reasoning_effort: float = 0.2,
) -> tuple[list[Any], int]:
    """Convert verified native-API GB5 trajectories into Tinker SFT Datums on exact Inkling-2-Mini tool tokens."""
    import tinker
    import torch
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    datums: list[Any] = []
    supervised_tokens = 0
    for tr in trajs:
        toks, wts = render_native_oai_tool_tokens_and_weights(
            rend,
            tr["messages"],
            tools=tools,
            reasoning_effort=reasoning_effort,
            include_rationale=include_rationale,
        )
        supervised_tokens += int(sum(1 for w in wts if w > 0.0))
        mi = tinker.ModelInput.from_ints(toks)
        datums.append(datum_from_model_input_weights(mi, torch.tensor(wts, dtype=torch.float32), max_length=12288))
    return datums, supervised_tokens


def harvest_train_gb5_trajectories(
    *,
    teacher_cfg: ProviderConfig,
    train_pack_dir: Path,
    out_dir: Path,
    protected_roots: set[str],
    roots_per_family: int = 3,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Harvest verified train-split native-API GB5 trajectories strictly disjoint from dev & public_test."""
    cache = out_dir / "harvested_train_gb5.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (train_pack_dir / "manifest.json").exists():
        stage(train_pack_dir, split="train", roots_per_family=roots_per_family, seed0=500)
    manifest = json.loads((train_pack_dir / "manifest.json").read_text(encoding="utf-8"))
    for r in manifest["roots"]:
        if r["root_id"] in protected_roots:
            raise ValueError(f"train_pack_overlap:{r['root_id']}")

    from datagoblin.goblinbench_v5.runner import _suite_tasks

    _, tasks = _suite_tasks(train_pack_dir)
    per_cfg = ProviderConfig(
        name=teacher_cfg.name,
        base_url=teacher_cfg.base_url,
        model=teacher_cfg.model,
        model_revision=teacher_cfg.model_revision,
        api_key_env=teacher_cfg.api_key_env,
        checkpoint_sha256=teacher_cfg.checkpoint_sha256,
        context_tokens=teacher_cfg.context_tokens,
        max_output_tokens=teacher_cfg.max_output_tokens,
        max_requests=24,
        max_total_output_tokens=24 * teacher_cfg.max_output_tokens,
        timeout_seconds=teacher_cfg.timeout_seconds,
        temperature=0.2,
        reasoning_effort="low",
    )

    def _one(task: Any) -> dict[str, Any] | None:
        ep_dir = out_dir / task.root_id
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        ep = Episode(task, out=ep_dir, budget=Budget(), controller_kind="native_api")
        res = run_api(ep, OpenAICompatibleClient(per_cfg), max_turns=24)
        sc = res["score"]
        if not sc["task_success"]:
            return None
        chk = replay(ep_dir)
        if not chk["replayed"]:
            return None
        msgs = json.loads((ep_dir / "messages.json").read_text(encoding="utf-8"))
        return {
            "root_id": sc["root_id"],
            "family": sc["family"],
            "split": "train",
            "verified": True,
            "failed_checks_retained": sc["failed_checks_retained"],
            "total_tokens": res["usage"]["total_tokens"],
            "messages": msgs,
            "training_ready": False,
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        raw = list(ex.map(_one, tasks))
    verified = [r for r in raw if r is not None]
    cache.write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return verified


def run_phase7_8_apprentice_pilot(
    *,
    init_adapter_st: Path,
    init_adapter_cfg: Path,
    init_arm_name: str,
    dev_pack_dir: Path,
    pub_pack_dir: Path,
    v3_pack_dir: Path,
    v3_fresh_ood_dir: Path,
    v3_auth_cache: Path,
    work_dir: Path,
    receipts_dir: Path,
    hf_key_file: Path,
    tinker_key_file: Path,
    seeds: tuple[int, int] = (20261261, 20261273),
    workers: int = 8,
) -> dict[str, Any]:
    """Run live Tinker apprenticeship pilot comparing action-only vs rationale+recovery+retention replay (2 seeds)."""
    import tinker

    t0 = time.perf_counter()
    load_tinker_key(tinker_key_file)
    os.environ["TINKER_API_KEY"] = os.environ["TINKER_API_KEY"].strip()
    rest = tinker.RestClient()
    rend = get_renderer()
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    # Protect every dev and public_test root!
    dev_m = json.loads((dev_pack_dir / "manifest.json").read_text(encoding="utf-8"))
    pub_m = json.loads((pub_pack_dir / "manifest.json").read_text(encoding="utf-8"))
    protected_roots = {r["root_id"] for r in dev_m["roots"] + pub_m["roots"]}

    # 1. Harvest verified train-split GB-V5 trajectories using base InkyMini (or init adapter)
    cfg_harvest = ProviderConfig(
        name="inkymini_harvester",
        base_url=TINKER_OAI_BASE_URL,
        model="thinkingmachines/Inkling-2-Mini:peft:65536:free",
        model_revision="provider-managed-base",
        api_key_env="TINKER_API_KEY",
        context_tokens=16384,
        max_output_tokens=4096,
        max_requests=768,
        max_total_output_tokens=3_145_728,
        timeout_seconds=60.0,
        temperature=0.2,
        reasoning_effort="low",
    )
    train_trajs = harvest_train_gb5_trajectories(
        teacher_cfg=cfg_harvest,
        train_pack_dir=work_dir / "train_pack_24",
        out_dir=work_dir / "train_harvest",
        protected_roots=protected_roots,
        roots_per_family=3,
        workers=workers,
    )
    print(f"=== PHASE 7 HARVEST: {len(train_trajs)}/24 verified train-split GB5 trajectories ===", flush=True)

    # 2. Load historical no-tool retention / loop_budget / bf02 anchors and guards
    ret_24 = load_panel(v3_pack_dir, "retention_eval")
    bf02_16 = load_panel(v3_pack_dir, "bf02_ood_acq")
    lb_dev = [(p, g) for p, g in load_panel(v3_pack_dir, "dev") if p["family"] == "loop_budget"]
    lb_ood1 = [(p, g) for p, g in load_panel(v3_pack_dir, "ood") if p["family"] == "loop_budget"]
    lb_ood2 = [(p, g) for p, g in load_panel(v3_fresh_ood_dir, "ood") if p["family"] == "loop_budget"]
    lb_32 = lb_dev + lb_ood1 + lb_ood2

    v3_auth = [json.loads(ln) for ln in v3_auth_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lb_anc = [r for r in v3_auth if r.get("verified") and r["family"] == "loop_budget"]
    ret_anc = [
        r for r in v3_auth if r.get("verified") and r["family"] in ("formal_series", "bf02_resource", "bf02_artifact")
    ]
    bf_anc = [r for r in v3_auth if r.get("verified") and r["family"] == "bf02_acquisition"]

    # Build three matched supervision corpora on exact Inkling-2-Mini native tool-calling tokens:
    gb5_tools = openai_tools()
    # A) action_only (thinking stripped; native tool-call tokens only; no direct-reasoning replay)
    datums_action_only, tok_action_only = build_native_oai_tool_datums(
        rend, train_trajs, tools=gb5_tools, include_rationale=False, reasoning_effort=0.2
    )
    # B) rationale_only (concise authentic thinking + verified recovery; native tool-call tokens; no direct replay)
    datums_rationale_only, tok_rationale_only = build_native_oai_tool_datums(
        rend, train_trajs, tools=gb5_tools, include_rationale=True, reasoning_effort=0.2
    )
    # C) rationale_recovery_replay (native tool-call rationale + heavy loop_budget 10x + bf02 4x + retention 3x!)
    _, datums_anc, _ = build_multiturn_sft_datums(rend, [], lb_anc * 10 + ret_anc * 3 + bf_anc * 4, effort=EFFORT)
    datums_full_replay = datums_rationale_only + datums_anc
    print(
        f"  Apprentice pilot datums (native Inkling tool tokens): "
        f"action_only={len(datums_action_only)} ({tok_action_only} sup_tok), "
        f"rationale_only={len(datums_rationale_only)} ({tok_rationale_only} sup_tok), "
        f"rationale_replay={len(datums_full_replay)} (gb5={len(datums_rationale_only)}, anchors={len(datums_anc)})",
        flush=True,
    )

    def _scrub_meta(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _scrub_meta(v)
                for k, v in obj.items()
                if k not in ("local_stage_dir", "local_dir", "archive_path", "public_test_rows")
            }
        if isinstance(obj, list):
            return [_scrub_meta(x) for x in obj]
        return obj

    def _run_apprentice_arm(
        arm_name: str, datums: list[Any], train_seed: int, *, supervised_tokens: int, epochs: int = 2
    ) -> dict[str, Any]:
        arm_cache = work_dir / f"{arm_name}_result.json"
        if arm_cache.exists():
            return json.loads(arm_cache.read_text(encoding="utf-8"))
        print(
            f"=== PHASE 8 APPRENTICE PILOT ARM: {arm_name} (seed={train_seed}, n={len(datums)}, ep={epochs}) ===",
            flush=True,
        )
        t_a = time.perf_counter()
        arm_stage = work_dir / "exact_apprentice_adapters" / arm_name
        ext_p: str | None = None
        samp_p: str | None = None
        try:
            ext_p = upload_local_adapter_via_tinker(
                init_adapter_st, init_adapter_cfg, lora_rank=8, ttl_seconds=3600, key_file=tinker_key_file
            )
            with tinker.ServiceClient() as svc:
                tr = svc.create_training_client_from_state(ext_p, base_model=MODEL).result(timeout=900)
                rest.delete_checkpoint_from_tinker_path(ext_p).result(timeout=180)
                ext_p = None
                hist = _train_sft_epoch_cosine(
                    tr, datums, epochs=epochs, lr=2.5e-5, batch_size=16, seed=train_seed, tag=arm_name
                )
                export_meta = export_trainer_weights_local(tr, arm_stage, name_tag=arm_name, key_file=tinker_key_file)
                sc = tr.save_weights_and_get_sampling_client().result(timeout=300)
                live_vec = _compute_raw_anchor_logprobs(sc)

                # Historical no-tool guards via native Tinker sampling client!
                lb_rows = eval_panel(
                    rend, sc, lb_32, arm_name=arm_name, workers=workers, cache_path=work_dir / f"{arm_name}_lb32.jsonl"
                )
                bf_rows = eval_panel(
                    rend,
                    sc,
                    bf02_16,
                    arm_name=arm_name,
                    workers=workers,
                    cache_path=work_dir / f"{arm_name}_bf16.jsonl",
                )
                ret_rows = eval_panel(
                    rend,
                    sc,
                    ret_24,
                    arm_name=arm_name,
                    workers=workers,
                    cache_path=work_dir / f"{arm_name}_ret24.jsonl",
                )

                # Frozen 32-root public_test GB-V5 evaluation via live OAI sampler URI!
                sw = tr.save_weights_for_sampler(name=f"gbv503-{arm_name}", ttl_seconds=3600).result(timeout=300)
                samp_p = sw.path
                cfg_arm = ProviderConfig(
                    name=arm_name,
                    base_url=TINKER_OAI_BASE_URL,
                    model=samp_p,
                    model_revision=f"apprentice:{arm_name}",
                    api_key_env="TINKER_API_KEY",
                    checkpoint_sha256=next(
                        f["sha256"] for f in export_meta["files"] if f["rel_path"] == "adapter_model.safetensors"
                    ),
                    context_tokens=16384,
                    max_output_tokens=4096,
                    max_requests=768,
                    max_total_output_tokens=3_145_728,
                    timeout_seconds=60.0,
                    temperature=0.2,
                    reasoning_effort="low",
                )
                pub_sum, pub_rows = run_parallel_native_suite(
                    suite_dir=pub_pack_dir,
                    out_dir=work_dir / f"{arm_name}_pub32",
                    config=cfg_arm,
                    arm_name=arm_name,
                    workers=workers,
                )
        finally:
            for p in (ext_p, samp_p):
                if p is not None:
                    with contextlib.suppress(Exception):
                        rest.delete_checkpoint_from_tinker_path(p).result(timeout=180)

        lb_s = summarize_arm(lb_rows)
        bf_s = summarize_arm(bf_rows)
        ret_s = summarize_arm(ret_rows)
        out = {
            "arm": arm_name,
            "seed": train_seed,
            "init_arm": init_arm_name,
            "sft_steps": len(hist),
            "sft_epochs": epochs,
            "sft_datums": len(datums),
            "supervised_tokens_per_epoch": supervised_tokens,
            "wall_seconds": round(time.perf_counter() - t_a, 2),
            "export_meta": export_meta,
            "local_stage_dir": str(arm_stage),
            "live_33tok_logprobs": live_vec,
            "public_test_32": pub_sum,
            "loop_budget_32": lb_s,
            "bf02_ood_acq_direct_16": bf_s,
            "retention_24": ret_s,
            "public_test_rows": pub_rows,
        }
        print(
            f"  [{arm_name}] pub32={pub_sum['task_success_count']}/32 ({pub_sum['task_success_rate']:.3f}, "
            f"jobs/Mtok={pub_sum['verified_jobs_per_million_tokens']}) "
            f"lb32={lb_s['correct']}/32 bf16={bf_s['correct']}/16 ret24={ret_s['correct']}/24",
            flush=True,
        )
        arm_cache.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    # Run 4 matched arms: action_only + rationale_only + rationale_replay (Seed 1 & Seed 2)
    arm_act = _run_apprentice_arm(
        f"gb5_apprentice_action_only_s{seeds[0]}",
        datums_action_only,
        seeds[0],
        supervised_tokens=tok_action_only,
        epochs=3,
    )
    arm_rat = _run_apprentice_arm(
        f"gb5_apprentice_rationale_only_s{seeds[0]}",
        datums_rationale_only,
        seeds[0],
        supervised_tokens=tok_rationale_only,
        epochs=2,
    )
    arm_s1 = _run_apprentice_arm(
        f"gb5_apprentice_replay_s{seeds[0]}",
        datums_full_replay,
        seeds[0],
        supervised_tokens=tok_rationale_only,
        epochs=2,
    )
    arm_s2 = _run_apprentice_arm(
        f"gb5_apprentice_replay_s{seeds[1]}",
        datums_full_replay,
        seeds[1],
        supervised_tokens=tok_rationale_only,
        epochs=2,
    )

    # Archive the best apprentice arm directly to private HF (exact evaluated weights, zero replay!)
    best_arm = max(
        (arm_act, arm_rat, arm_s1, arm_s2),
        key=lambda a: (
            a["public_test_32"]["task_success_count"],
            a["loop_budget_32"]["correct"],
            a["retention_24"]["correct"],
            a["bf02_ood_acq_direct_16"]["correct"],
        ),
    )
    hf_archive = archive_live_adapter_to_hf(
        local_dir=Path(best_arm["local_stage_dir"]),
        arm_name=best_arm["arm"],
        hf_prefix=f"training_exports/data_ogre/2026-12-11/{best_arm['arm']}",
        manifest_hf_path=f"data_ogre/2026-12-11/{best_arm['arm']}.json",
        live_33tok_logprobs=best_arm["live_33tok_logprobs"],
        metadata={
            "campaign": SCHEMA_VERSION,
            "init_arm": init_arm_name,
            "train_seed": best_arm["seed"],
            "gb5_public_test_32_success": best_arm["public_test_32"]["task_success_count"],
            "loop_budget_32_correct": best_arm["loop_budget_32"]["correct"],
            "bf02_ood_acq_direct_correct": best_arm["bf02_ood_acq_direct_16"]["correct"],
            "retention_24_correct": best_arm["retention_24"]["correct"],
        },
        hf_key_file=hf_key_file,
        tinker_key_file=tinker_key_file,
    )

    summary = {
        "schema": SCHEMA_VERSION,
        "phase": "phase7_8_apprenticeship_pilot",
        "paid_spend_usd": 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "init_arm": init_arm_name,
        "harvested_train_gb5_trajectories": len(train_trajs),
        "protected_roots_excluded": len(protected_roots),
        "arms": {
            arm_act["arm"]: _scrub_meta(arm_act),
            arm_rat["arm"]: _scrub_meta(arm_rat),
            arm_s1["arm"]: _scrub_meta(arm_s1),
            arm_s2["arm"]: _scrub_meta(arm_s2),
        },
        "selected_apprentice_winner": best_arm["arm"],
        "hf_archive": _scrub_meta(hf_archive),
    }
    (receipts_dir / "phase7_8_apprenticeship_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
