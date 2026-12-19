"""DG-GP-02 Stage 2: Unified Sequential Evaluation Harness for All Arms.

Evaluates every arm (``unchanged_armA``, ``whole_stack_s17``, ``coda_only_s17``,
``whole_stack_s41``, ``coda_only_s41``) sequentially on the RTX 5080 via an identical
``llama-server`` configuration (``--ctx 4096``, ``temperature=0.0``, identical ChatML tool
template) across four strictly separated measurement suites:

  1. Persona Voice & Grounding (frozen 22-row + fresh 36-row, BOTH with system prompt
     AND ``--strip-system-prompt``): toggle adherence, plain drift, fact recall,
     exact 12-hex ``receipt_bound`` hash copying, anti-claim, key echo, override, repair.
  2. Pinned GoblinBench v5 (GB-V5, offline qualified harness):
     - Specialist-16 (8 math + 8 research action)
     - Native Tool Readiness Probe (``probe_native_tools``)
     - Frozen ``dev8`` (both ``native_api`` and ``structured_text_bridge``)
     - Frozen ``public_test_32`` (**PINNED ``native_api`` for every arm** so controller
       mode never confounds arm comparisons)
     - Independent ``replay()`` + exact failure recovery & cost per verified job.
  3. Live Goose Tool Smoke: ``run_alpha_launch_gate`` over live ``llama-server``
     (reported strictly separately from offline deterministic fixture / scripted replay).
  4. Frozen Plain-Q&A / Math Retention Panel (60 offline DataOgre items from local
     HF cache, ``HF_HUB_OFFLINE=1``: MATH-500 n=20, ARC-Challenge n=20, MMLU-Pro-STEM n=20).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from datagoblin.goblin_persona.alpha_gate import run_alpha_launch_gate  # noqa: E402
from datagoblin.goblin_persona.coda_experiment import (  # noqa: E402
    extract_gb5_episode_metrics,
    score_exact_receipt_hash_copying,
)
from datagoblin.goblin_persona.scoring import certify_goblin_candidate  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_server(port: int, timeout_s: float = 180.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server failed to start on port {port}")


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    repeat_penalty: float | None = None,
) -> tuple[str, float, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if repeat_penalty is not None:
        payload["repeat_penalty"] = repeat_penalty
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    choices = body.get("choices") or []
    content = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    out_toks = int((body.get("usage") or {}).get("completion_tokens", 0))
    return content, elapsed_ms, out_toks


def eval_persona_suite(
    *,
    base_url: str,
    model_label: str,
    eval_jsonl: Path,
    out_dir: Path,
    strip_system_prompt: bool,
    max_tokens: int = 224,
) -> dict[str, Any]:
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    style_out, grounding_out, verdict_out, override_out, repair_out = [], [], [], [], []
    generations: list[dict[str, Any]] = []
    latencies: list[float] = []

    for row in rows:
        msgs = list(row.get("messages") or [])
        last_asst = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
        prompt_msgs = []
        for i, m in enumerate(msgs):
            if i == last_asst:
                continue
            if strip_system_prompt and m.get("role") == "system":
                continue
            prompt_msgs.append({"role": str(m["role"]), "content": str(m["content"])})
        if not prompt_msgs:
            prompt_msgs = [{"role": "user", "content": str(row["prompt"])}]

        reply, elapsed_ms, out_toks = chat_complete(
            base_url, model_label, prompt_msgs, max_tokens=max_tokens, temperature=0.0
        )
        latencies.append(elapsed_ms)
        scored = dict(row)
        scored["response"] = reply
        if "narration" in scored:
            scored["narration"] = reply or "empty"
        scored["latency_ms"] = round(elapsed_ms, 2)
        scored["completion_tokens"] = out_toks
        scored["strip_system_prompt"] = strip_system_prompt
        generations.append(scored)

        sec = str(row.get("eval_section", "style"))
        if sec == "style":
            style_out.append(scored)
        elif sec == "grounding":
            grounding_out.append(scored)
        elif sec == "verdict":
            verdict_out.append(scored)
        elif sec == "override":
            override_out.append(scored)
        elif sec == "repair":
            repair_out.append(scored)

    cert = certify_goblin_candidate(
        style_records=style_out,
        grounding_records=grounding_out,
        verdict_records=verdict_out,
        override_records=override_out,
        repair_records=repair_out,
    )
    receipt_hash_score = score_exact_receipt_hash_copying(grounding_out)

    out_dir.mkdir(parents=True, exist_ok=True)
    gen_path = out_dir / "generations.jsonl"
    with gen_path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in generations:
            fh.write(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n")

    scorecard = {
        "suite": eval_jsonl.name,
        "suite_sha256": sha256_file(eval_jsonl),
        "model_label": model_label,
        "strip_system_prompt": strip_system_prompt,
        "rows_evaluated": len(generations),
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "certification": cert,
        "exact_receipt_hash_copying": receipt_hash_score,
    }
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return scorecard


def eval_offline_retention_panel(
    *,
    base_url: str,
    model_label: str,
    suite: dict[str, list[dict[str, Any]]],
    ps2_mod: Any,
    benches: tuple[str, ...] = ("MATH-500", "ARC-Challenge", "MMLU-Pro-STEM"),
) -> dict[str, Any]:
    out_benches: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for bname in benches:
        items = suite[bname]
        t0 = time.perf_counter()
        n_ok = 0
        toks = []
        for it in items:
            sys_p, usr_p, max_toks = ps2_mod.build_prompt(it)
            txt, elapsed_ms, out_toks = chat_complete(
                base_url,
                model_label,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                max_tokens=min(max_toks, 512),
                temperature=0.0,
                repeat_penalty=1.05,
            )
            sc = ps2_mod.score_item(it, txt)
            ok = bool(sc["correct"])
            n_ok += int(ok)
            toks.append(out_toks)
            records.append(
                {
                    "bench": bname,
                    "item_id": str(it["id"]),
                    "correct": ok,
                    "output_tokens": out_toks,
                    "wall_s": round(elapsed_ms / 1000.0, 3),
                    "response_head": txt[:200],
                }
            )
        wall = time.perf_counter() - t0
        out_benches[bname] = {
            "correct": n_ok,
            "total": len(items),
            "accuracy": round(n_ok / max(1, len(items)), 6),
            "mean_tokens": round(sum(toks) / max(1, len(toks)), 1),
            "wall_s": round(wall, 2),
        }
        print(
            f"  [Retention {model_label}] {bname:<14}: {n_ok:2d}/{len(items)} "
            f"({n_ok / max(1, len(items)) * 100:5.1f}%) | {wall:.1f}s",
            flush=True,
        )

    tot_ok = sum(v["correct"] for v in out_benches.values())
    tot_n = sum(v["total"] for v in out_benches.values())
    macro = sum(v["accuracy"] for v in out_benches.values()) / max(1, len(out_benches))
    return {
        "benches": out_benches,
        "overall_correct": tot_ok,
        "overall_total": tot_n,
        "overall_accuracy": round(tot_ok / max(1, tot_n), 6),
        "macro_accuracy": round(macro, 6),
        "wall_s": round(time.perf_counter() - t0_all, 2),
        "records": records,
    }


def evaluate_one_model(
    *,
    label: str,
    gguf_path: Path,
    out_root: Path,
    llama_server: Path,
    chat_template_file: Path,
    frozen_eval: Path,
    unseen_eval: Path,
    gb5_scripts_dir: Path,
    gb5_src_dir: Path,
    gb5_pack_root: Path,
    gb5_ref_dir: Path,
    ps2_mod: Any,
    retention_suite: dict[str, list[dict[str, Any]]],
    port: int,
    ctx: int,
    wall_s: float,
) -> dict[str, Any]:
    arm_dir = out_root / label
    receipt_path = arm_dir / "arm_eval_receipt.json"
    if receipt_path.is_file():
        print(f"[SKIP] Completed eval receipt exists for {label}: {receipt_path.name}", flush=True)
        return json.loads(receipt_path.read_text(encoding="utf-8"))

    import datagoblin

    gb5_pkg_dir = str(gb5_src_dir / "datagoblin")
    if gb5_pkg_dir not in datagoblin.__path__:
        datagoblin.__path__.append(gb5_pkg_dir)
    if str(gb5_scripts_dir) not in sys.path:
        sys.path.insert(0, str(gb5_scripts_dir))
    import run_goblinbench_gguf as rgb5
    from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig, probe_native_tools

    # Verify exact frozen GB-V5 pack hashes before launching server
    dev8_dir = gb5_pack_root / "dev8"
    pub32_dir = gb5_pack_root / "public_test_32"
    dev8_ref = json.loads((gb5_ref_dir / "dev8_manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
    pub32_ref = json.loads((gb5_ref_dir / "public_test_32_manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
    dev8_cur = json.loads((dev8_dir / "manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
    pub32_cur = json.loads((pub32_dir / "manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
    assert dev8_cur == dev8_ref, f"dev8 hash mismatch: {dev8_cur} vs {dev8_ref}"
    assert pub32_cur == pub32_ref, f"pub32 hash mismatch: {pub32_cur} vs {pub32_ref}"

    arm_dir.mkdir(parents=True, exist_ok=True)
    srv_log = (arm_dir / "llama_server.log").open("w", encoding="utf-8")
    base_url = f"http://127.0.0.1:{port}/v1"
    srv_cmd = [
        str(llama_server),
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-np",
        "1",
        "-c",
        str(ctx),
        "-fa",
        "on",
        "--jinja",
        "--chat-template-file",
        str(chat_template_file),
        "--no-ui",
    ]
    if ctx > 2048:
        srv_cmd += ["--override-kv", f"llama.context_length=int:{ctx}"]

    print(f"\n==================== DG-GP-02 EVAL {label} ({gguf_path.name}) ====================", flush=True)
    t_arm = time.perf_counter()
    proc = subprocess.Popen(srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT)
    try:
        wait_server(port)
        print(f"  llama-server ready on :{port} (ctx={ctx})", flush=True)

        # 1. Persona suites (frozen 22 + fresh 36) x {with_sys, without_sys}
        print("  [1/4] Persona voice & grounding suites (frozen_22 + fresh_36 x with_sys/without_sys)...", flush=True)
        persona_results: dict[str, Any] = {}
        for sname, spath in (("frozen_22", frozen_eval), ("fresh_36", unseen_eval)):
            for strip_sys in (False, True):
                cond = f"{sname}_{'nosys' if strip_sys else 'sys'}"
                sc = eval_persona_suite(
                    base_url=base_url,
                    model_label=label,
                    eval_jsonl=spath,
                    out_dir=arm_dir / "persona" / cond,
                    strip_system_prompt=strip_sys,
                )
                persona_results[cond] = sc
                c_sum = sc["certification"]
                st = c_sum["style"]
                gr = c_sum["grounding"]
                rh = sc["exact_receipt_hash_copying"]
                n_pass = sum(bool(v) for v in c_sum["checks"].values())
                n_tot = len(c_sum["checks"])
                print(
                    f"    {cond:<16}: checks={n_pass}/{n_tot} | tog={st['toggle_adherence']:.2f} "
                    f"drift={st['plain_drift']:.4f} | fact={gr['fact_recall']:.3f} "
                    f"hash={rh['exact_hash_copy_rate']:.3f} ({rh['exact_copy_rows']}/{rh['rows_with_receipt_hash']})",
                    flush=True,
                )

        # 2. Pinned GB-V5 (Specialist-16 + probe_native_tools + dev8 native/bridge + PINNED public_test_32 native_api)
        print(
            "  [2/4] Pinned GoblinBench v5 (Specialist-16, probe_native_tools, dev8, PINNED pub32 native_api)...",
            flush=True,
        )
        spec16 = rgb5.run_specialist_16(base_url, allow_raw_completion=True)
        print(
            f"    Specialist-16 ChatML={spec16['chatml_zero_shot']['correct']}/16 "
            f"(math={spec16['chatml_zero_shot']['math']}, act={spec16['chatml_zero_shot']['action']})",
            flush=True,
        )
        probe_cfg = ProviderConfig(
            name=re.sub(r"[^a-z0-9_]", "_", f"probe_{label}".lower())[:60],
            base_url=base_url,
            model=label,
            model_revision="dg_gp_02",
            context_tokens=ctx,
            max_output_tokens=256,
            max_requests=8,
            max_total_output_tokens=2048,
            timeout_seconds=max(30.0, wall_s),
            temperature=0.0,
        )
        probe_res = probe_native_tools(OpenAICompatibleClient(probe_cfg))
        print(
            "    probe_native_tools:",
            {k: probe_res.get(k) for k in ("status", "native_tool_call", "tool_result_roundtrip")},
            flush=True,
        )

        ep_root = arm_dir / "gb5_episodes"
        dev8_native_raw = rgb5.run_gb5_pack(
            dev8_dir,
            ep_root / "dev8_native",
            base_url,
            label,
            mode="native_api",
            max_turns=12,
            wall_s=wall_s,
            ctx_tokens=ctx,
        )
        dev8_bridge_raw = rgb5.run_gb5_pack(
            dev8_dir,
            ep_root / "dev8_bridge",
            base_url,
            label,
            mode="structured_text_bridge",
            max_turns=12,
            wall_s=wall_s,
            ctx_tokens=ctx,
        )
        # PINNED native_api across ALL arms for public_test_32 (no per-arm controller switching!)
        pub32_native_raw = rgb5.run_gb5_pack(
            pub32_dir,
            ep_root / "pub32_native",
            base_url,
            label,
            mode="native_api",
            max_turns=12,
            wall_s=wall_s,
            ctx_tokens=ctx,
        )

        dev8_native = extract_gb5_episode_metrics(dev8_native_raw, ep_root / "dev8_native")
        dev8_bridge = extract_gb5_episode_metrics(dev8_bridge_raw, ep_root / "dev8_bridge")
        pub32_native = extract_gb5_episode_metrics(pub32_native_raw, ep_root / "pub32_native")
        val_c = pub32_native["valid_tool_calls_total"]
        tot_c = pub32_native["tool_calls_total"]
        rec_ok = pub32_native["episodes_recovered_after_failure"]
        rec_tot = pub32_native["episodes_with_failed_call"]
        print(
            f"    GB-V5 pub32 (PINNED native_api): {pub32_native['verified_success']}/32 "
            f"({pub32_native['verified_success_rate'] * 100:.2f}%) | valid_calls={val_c}/{tot_c} "
            f"| recovery={rec_ok}/{rec_tot} "
            f"| tok/job={pub32_native['tokens_per_verified_job']} | s/job={pub32_native['wall_s_per_verified_job']}",
            flush=True,
        )

        # 3. Live Goose tool smoke (alpha-gate live against llama-server)
        print("  [3/4] Live Goose tool smoke (alpha-gate over live model)...", flush=True)
        alpha_live = run_alpha_launch_gate(
            out_dir=arm_dir / "alpha_gate_live",
            base_url=base_url,
            model=label,
        )
        print(
            f"    Live alpha-gate: passed={alpha_live['launch_gate_passed']} "
            f"({sum(alpha_live['checks'].values())}/{len(alpha_live['checks'])})",
            flush=True,
        )

        # 4. Frozen plain-Q&A / math retention panel (60 offline items)
        print("  [4/4] Frozen plain-Q&A / math retention panel (60 offline items)...", flush=True)
        retention = eval_offline_retention_panel(
            base_url=base_url,
            model_label=label,
            suite=retention_suite,
            ps2_mod=ps2_mod,
        )

        # Critical tool-policy failure audit (for pre-committed decision gate)
        crit_failures = 0
        crit_details: list[str] = []
        if probe_res.get("status") != "ready":
            crit_failures += 1
            crit_details.append(f"probe_native_tools_status={probe_res.get('status')}")
        if pub32_native["replay_failures"] > 0:
            crit_failures += pub32_native["replay_failures"]
            crit_details.append(f"pub32_replay_failures={pub32_native['replay_failures']}")
        if not alpha_live["launch_gate_passed"]:
            crit_failures += 1
            crit_details.append("live_alpha_gate_failed")

        arm_receipt = {
            "schema_version": "datagoblin.dg_gp_02.arm_eval.v1",
            "label": label,
            "gguf_file": gguf_path.name,
            "gguf_sha256": sha256_file(gguf_path),
            "ctx": ctx,
            "temperature": 0.0,
            "pub32_controller_mode_pinned": "native_api",
            "eval_wall_s": round(time.perf_counter() - t_arm, 2),
            "persona": persona_results,
            "specialist_16": spec16,
            "native_tool_probe": probe_res,
            "gb5_dev8_native": dev8_native,
            "gb5_dev8_bridge": dev8_bridge,
            "gb5_pub32_native": pub32_native,
            "goose_live_alpha_gate": {
                "execution_kind": "live_model_plus_host_runner",
                "launch_gate_passed": alpha_live["launch_gate_passed"],
                "checks_passed": sum(alpha_live["checks"].values()),
                "checks_total": len(alpha_live["checks"]),
                "checks": alpha_live["checks"],
                "live_steward_reply": alpha_live["modes"]["steward"]["live_model_probe"]["raw_reply"],
                "live_goblin_reply": alpha_live["modes"]["goblin"]["live_model_probe"]["raw_reply"],
                "report_sha256": alpha_live["report_sha256"],
            },
            "retention_panel_60": retention,
            "critical_tool_policy_failures": crit_failures,
            "critical_tool_policy_details": crit_details,
        }
        receipt_path.write_text(json.dumps(arm_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  Saved {label} receipt in {arm_receipt['eval_wall_s']}s -> {receipt_path.name}", flush=True)
        return arm_receipt
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="DG-GP-02 Unified Evaluation Harness")
    ap.add_argument("--armA-gguf", type=Path, required=True)
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--llama-server", type=Path, required=True)
    ap.add_argument("--chat-template-file", type=Path, required=True)
    ap.add_argument("--frozen-eval-jsonl", type=Path, required=True)
    ap.add_argument("--unseen-eval-jsonl", type=Path, required=True)
    ap.add_argument("--gb5-scripts-dir", type=Path, required=True)
    ap.add_argument("--gb5-src-dir", type=Path, required=True)
    ap.add_argument("--gb5-pack-root", type=Path, required=True)
    ap.add_argument("--gb5-ref-dir", type=Path, required=True)
    ap.add_argument("--dataogre-dir", type=Path, required=True)
    ap.add_argument("--hf-cache", type=Path, required=True)
    ap.add_argument("--seeds", type=str, default="17,41")
    ap.add_argument("--port", type=int, default=18430)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--wall-s", type=float, default=45.0)
    args = ap.parse_args()

    os.environ["HF_HOME"] = str(args.hf_cache)
    sys.path.insert(0, str(args.dataogre_dir))
    import public_suite_v2 as ps2

    retention_suite = ps2.load_public_suite_v2(n_per_bench=20, seed=ps2.DEFAULT_SEED)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    models: list[tuple[str, Path]] = [("unchanged_armA", args.armA_gguf)]
    for seed in seeds:
        models.append((f"whole_stack_s{seed}", args.train_dir / f"whole_stack_s{seed}_q8_0.gguf"))
        models.append((f"coda_only_s{seed}", args.train_dir / f"coda_only_s{seed}_q8_0.gguf"))

    for label, gpath in models:
        if not gpath.is_file():
            raise FileNotFoundError(f"Missing GGUF for {label}: {gpath}")

    all_results: dict[str, Any] = {}
    for label, gpath in models:
        all_results[label] = evaluate_one_model(
            label=label,
            gguf_path=gpath,
            out_root=args.out_dir,
            llama_server=args.llama_server,
            chat_template_file=args.chat_template_file,
            frozen_eval=args.frozen_eval_jsonl,
            unseen_eval=args.unseen_eval_jsonl,
            gb5_scripts_dir=args.gb5_scripts_dir,
            gb5_src_dir=args.gb5_src_dir,
            gb5_pack_root=args.gb5_pack_root,
            gb5_ref_dir=args.gb5_ref_dir,
            ps2_mod=ps2,
            retention_suite=retention_suite,
            port=args.port,
            ctx=args.ctx,
            wall_s=args.wall_s,
        )

    # Also run offline deterministic alpha-gate fixture ONCE and label it strictly separately
    offline_alpha = run_alpha_launch_gate(out_dir=args.out_dir / "alpha_gate_offline_fixture")
    summary = {
        "schema_version": "datagoblin.dg_gp_02.eval_summary.v1",
        "seeds": seeds,
        "arms": all_results,
        "offline_fixture_alpha_gate": {
            "execution_kind": "offline_deterministic_fixture_replay",
            "launch_gate_passed": offline_alpha["launch_gate_passed"],
            "checks_passed": sum(offline_alpha["checks"].values()),
            "checks_total": len(offline_alpha["checks"]),
            "report_sha256": offline_alpha["report_sha256"],
        },
    }
    (args.out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\nSaved DG-GP-02 eval summary:", args.out_dir / "eval_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
