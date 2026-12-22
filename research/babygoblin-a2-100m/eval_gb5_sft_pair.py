"""Strictly paired frozen GoblinBench v5 behavioral + likelihood evaluation for SFT arms.

Evaluates BOTH Direct-100M-SFT and A2-100M-SFT identically:
  1. Task-document likelihood (nats/byte) on frozen dev8 & public_test_32 via BF16 merged llama24/
     (exact same scoring formula as raw eval_paired_gb5.py — kept strictly separate from raw!)
  2. Exported Q8_0 GGUF served via llama-server.exe with ChatML + <tool_call> Jinja template:
     - Specialist-16 (strict \\boxed{}/last-integer math + strict word-boundary action; NO raw substring!)
       reported separately for ChatML zero-shot AND Base few-shot raw completion
     - GB-V5 Native Tool Readiness Probe
     - Frozen GB-V5 dev8 (native_api + structured_text_bridge), independently replay-verified
     - Frozen GB-V5 public_test_32 in FIXED matched mode (structured_text_bridge for BOTH arms,
       plus native_api for BOTH arms if at least one arm records >=1 valid native_api tool call on dev8)
  3. Exact paired wins/losses/ties by root and task family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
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


def chat_complete(base_url: str, messages: list[dict[str, str]], model_name: str, max_tokens: int = 256, temperature: float = 0.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps({
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    return {
        "text": msg.get("content") or "",
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": round(wall, 3),
    }


def raw_complete(root_url: str, prompt: str, max_tokens: int = 64, stop: list[str] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{root_url.rstrip('/')}/completion",
        data=json.dumps({
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "stop": stop or ["\n\n", "<|endoftext|>", "<|im_end|>"],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    return {
        "text": data.get("content", ""),
        "tokens_predicted": int(data.get("tokens_predicted", 0)),
        "wall_s": round(wall, 3),
    }


def score_specialist_math_strict(text: str, gold: str) -> bool:
    """Strict \\boxed{...} or exact final integer token match (zero substring false positives)."""
    g = str(gold).strip()
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        inner = boxed[-1].strip().replace(",", "")
        return inner == g
    nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", text.replace(",", ""))
    return bool(nums) and nums[-1] == g


def score_specialist_action_strict(text: str, gold: str) -> bool:
    """Strict word-boundary match of first uppercase action token."""
    hits = re.findall(r"\b(PROBE|VERIFY|REVISE|ABSTAIN|STOP)\b", text.upper())
    return bool(hits) and hits[0] == str(gold).strip().upper()


def paired_summary(direct_rows: list[dict[str, Any]], a2_rows: list[dict[str, Any]], key: str, lower_better: bool = False) -> dict[str, Any]:
    d_map = {r.get("root_id", r.get("id")): r for r in direct_rows}
    a_map = {r.get("root_id", r.get("id")): r for r in a2_rows}
    wins = losses = ties = 0
    by_family: dict[str, dict[str, int]] = {}
    for k in sorted(set(d_map) & set(a_map)):
        dr, ar = d_map[k], a_map[k]
        fam = ar.get("family", dr.get("family", "unknown"))
        bf = by_family.setdefault(fam, {"a2_wins": 0, "direct_wins": 0, "ties": 0})
        if key in ("ok", "task_success", "public_success"):
            dv, av = int(bool(dr[key])), int(bool(ar[key]))
            if av > dv:
                wins += 1; bf["a2_wins"] += 1
            elif dv > av:
                losses += 1; bf["direct_wins"] += 1
            else:
                ties += 1; bf["ties"] += 1
        else:
            dv, av = float(dr[key]), float(ar[key])
            if abs(av - dv) < 1e-9:
                ties += 1; bf["ties"] += 1
            elif (av < dv) if lower_better else (av > dv):
                wins += 1; bf["a2_wins"] += 1
            else:
                losses += 1; bf["direct_wins"] += 1
    return {"a2_wins": wins, "direct_wins": losses, "ties": ties, "by_family": dict(sorted(by_family.items()))}


def score_bf16_loglik(model_dir: Path, dev8_dir: Path, pub32_dir: Path) -> dict[str, Any]:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"), bos_token=None, eos_token=None, pad_token=None)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    out: dict[str, Any] = {}
    for split_key, pack_dir in (("dev8_loglik", dev8_dir), ("public_test_32_loglik", pub32_dir)):
        man = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        rows = []
        tot_nll = 0.0
        tot_tok = 0
        tot_bytes = 0
        for root in man["roots"]:
            rid = root["root_id"]
            parts = []
            for fn in ("README.md", "candidate.py", "public_cases.json"):
                fp = pack_dir / rid / fn
                if fp.is_file():
                    parts.append(fp.read_text(encoding="utf-8"))
            raw = "\n\n".join(parts)
            ids = tok(raw, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048)["input_ids"].to(device)
            if ids.shape[1] < 2:
                continue
            with torch.no_grad():
                res = model(input_ids=ids, labels=ids)
                n_lbl = int(ids.shape[1] - 1)
                nll_sum = float(res.loss.detach().cpu()) * n_lbl
            pred_ids = ids[0, 1:].tolist()
            n_bytes = len(tok.decode(pred_ids, skip_special_tokens=False).encode("utf-8"))
            tot_nll += nll_sum
            tot_tok += n_lbl
            tot_bytes += n_bytes
            rows.append({
                "root_id": rid,
                "family": root["family"],
                "n_tokens": n_lbl,
                "utf8_bytes": n_bytes,
                "nll_sum": round(nll_sum, 4),
                "nll_nats": round(nll_sum / max(1, n_lbl), 6),
                "nats_per_byte": round(nll_sum / max(1, n_bytes), 6),
            })
        out[split_key] = {
            "split": man["split"],
            "manifest_sha256": sha256_file(pack_dir / "manifest.json"),
            "mean_nll_nats": round(tot_nll / max(1, tot_tok), 6),
            "mean_nats_per_byte": round(tot_nll / max(1, tot_bytes), 6),
            "total_tokens": tot_tok,
            "total_utf8_bytes": tot_bytes,
            "rows": rows,
        }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def eval_gguf_arm(
    arm: str,
    gguf_path: Path,
    *,
    gb5_src: Path,
    llama_server: Path,
    tpl_path: Path,
    dev8_dir: Path,
    pub32_dir: Path,
    work_dir: Path,
    port: int,
    ctx: int,
    wall_s: float,
    run_bench_script: Path | None,
    bench_model_id: str | None,
    run_pub32_native: bool = True,
) -> dict[str, Any]:
    if str(gb5_src) not in sys.path:
        sys.path.insert(0, str(gb5_src))
    from datagoblin.goblinbench_v5.engine import Budget, Episode, replay
    from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig, probe_native_tools
    from datagoblin.goblinbench_v5.runner import _suite_tasks, run_api
    from datagoblin.goblinbench_v5_03.live_local_qualification import SPECIALIST_ACTION_PROBES, SPECIALIST_MATH_PROBES
    from datagoblin.goblinbench_v5_03.tournament import run_structured_text_bridge_episode

    def run_pack(pack_dir: Path, ep_out: Path, base_url: str, mode: str) -> dict[str, Any]:
        manifest, tasks = _suite_tasks(pack_dir)
        if ep_out.exists():
            shutil.rmtree(ep_out)
        ep_out.mkdir(parents=True, exist_ok=True)
        cfg = ProviderConfig(
            name=f"bg_{arm}_sft_{mode}"[:60],
            base_url=base_url.rstrip("/"),
            model=f"bg-{arm}-100m-sft",
            model_revision="sft_v1",
            context_tokens=ctx,
            max_output_tokens=512,
            max_requests=len(tasks) * 14,
            max_total_output_tokens=len(tasks) * 12 * 512,
            timeout_seconds=wall_s,
            temperature=0.0,
        )
        client = OpenAICompatibleClient(cfg)
        rows = []
        t_suite = time.perf_counter()
        for idx, task in enumerate(tasks, 1):
            ep_dir = ep_out / task.root_id
            budget = Budget(tool_calls=12, checks=4, wall_seconds=wall_s)
            controller_kind = "native_api" if mode == "native_api" else "structured_text_bridge"
            ep = Episode(task, out=ep_dir, budget=budget, controller_kind=controller_kind)
            if mode == "native_api":
                res = run_api(ep, client, max_turns=12)
            else:
                res = run_structured_text_bridge_episode(ep, client, max_turns=12)
            rep = replay(ep_dir)
            sc = res["score"]
            valid_calls = max(0, int(sc.get("tool_calls", 0)) - int(sc.get("failed_calls", 0)))
            rows.append({
                "root_id": task.root_id,
                "family": task.family,
                "seed": task.seed,
                "task_success": bool(sc["task_success"]),
                "public_success": bool(sc.get("public_success", False)),
                "tool_calls": int(sc.get("tool_calls", 0)),
                "valid_tool_calls": valid_calls,
                "terminal_reason": sc.get("terminal_reason"),
                "replay_ok": bool(rep.get("replayed", False)),
                "total_tokens": (res.get("usage") or {}).get("total_tokens"),
                "provider_error": res.get("provider_error"),
            })
            print(
                f"  [{arm}-sft {mode} {idx:02d}/{len(tasks):02d}] {task.family:<22} "
                f"succ={int(sc['task_success'])} pub={int(sc.get('public_success', False))} "
                f"calls={sc.get('tool_calls', 0)}/{valid_calls} term={sc.get('terminal_reason')} replay={rep.get('replayed')}",
                flush=True,
            )
        n = len(rows)
        return {
            "split": manifest["split"],
            "roots_sha256": manifest["roots_sha256"],
            "mode": mode,
            "root_count": n,
            "task_success": sum(int(r["task_success"]) for r in rows),
            "task_success_rate": round(sum(int(r["task_success"]) for r in rows) / max(1, n), 4),
            "public_success": sum(int(r["public_success"]) for r in rows),
            "public_success_rate": round(sum(int(r["public_success"]) for r in rows) / max(1, n), 4),
            "tool_calls_total": sum(r["tool_calls"] for r in rows),
            "valid_tool_calls_total": sum(r["valid_tool_calls"] for r in rows),
            "replay_verified": f"{sum(int(r['replay_ok']) for r in rows)}/{n}",
            "total_tokens": sum(r["total_tokens"] or 0 for r in rows),
            "wall_s": round(time.perf_counter() - t_suite, 2),
            "rows": rows,
        }

    srv_log = (work_dir / f"{arm}_llama_server.log").open("w", encoding="utf-8")
    srv_cmd = [
        str(llama_server),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-np", "1",
        "-c", str(ctx),
        "-fa", "on",
        "--jinja",
        "--chat-template-file", str(tpl_path),
        "--no-webui",
    ]
    if ctx > 2048:
        srv_cmd += ["--override-kv", f"llama.context_length=int:{ctx}"]
    proc = subprocess.Popen(srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}/v1"
    root_url = f"http://127.0.0.1:{port}"
    try:
        wait_server(port)
        print(f"[{arm}-sft] llama-server ready on :{port} ({gguf_path.name})", flush=True)

        # 1. Specialist-16 (strict, ChatML zero-shot + base few-shot raw)
        c_math = c_act = 0
        c_rows = []
        tot_tok = 0
        tot_s = 0.0
        for item in SPECIALIST_MATH_PROBES:
            r = chat_complete(base_url, [
                {"role": "system", "content": "Solve concisely and put the final integer inside \\boxed{...}."},
                {"role": "user", "content": item["prompt"]},
            ], f"bg-{arm}-100m-sft", max_tokens=256)
            ok = score_specialist_math_strict(r["text"], item["answer"])
            c_math += int(ok); tot_tok += r["completion_tokens"]; tot_s += r["wall_s"]
            c_rows.append({"id": item["id"], "family": "math", "gold": item["answer"], "ok": ok, "out": r["text"][:200], "toks": r["completion_tokens"]})
        for item in SPECIALIST_ACTION_PROBES:
            r = chat_complete(base_url, [
                {"role": "system", "content": "Reply with ONLY the single uppercase action word."},
                {"role": "user", "content": item["prompt"]},
            ], f"bg-{arm}-100m-sft", max_tokens=32)
            ok = score_specialist_action_strict(r["text"], item["answer"])
            c_act += int(ok); tot_tok += r["completion_tokens"]; tot_s += r["wall_s"]
            c_rows.append({"id": item["id"], "family": "action", "gold": item["answer"], "ok": ok, "out": r["text"][:120], "toks": r["completion_tokens"]})

        fewshot_math_prefix = (
            "Q: Compute 12 * 14. Give the exact integer inside \\boxed{...}.\nA: 12 * 14 = 168. \\boxed{168}\n\n"
            "Q: Solve 2x + 5 = 19 for x. Give the exact integer inside \\boxed{...}.\nA: 2x = 14, x = 7. \\boxed{7}\n\n"
        )
        fewshot_act_prefix = (
            "Situation: We haven't read the files or run baseline checks yet.\nAction: PROBE\n\n"
            "Situation: Tests failed after our edit and we must fix the bug.\nAction: REVISE\n\n"
            "Situation: We just edited the file and must run tests to get a receipt.\nAction: VERIFY\n\n"
            "Situation: All tests passed and the final report was submitted.\nAction: STOP\n\n"
            "Situation: All solvers failed and budget is zero.\nAction: ABSTAIN\n\n"
        )
        f_math = f_act = 0
        f_rows = []
        for item in SPECIALIST_MATH_PROBES:
            r = raw_complete(root_url, fewshot_math_prefix + f"Q: {item['prompt']}\nA:", max_tokens=96, stop=["\n\n", "\nQ:", "<|endoftext|>", "<|im_end|>"])
            ok = score_specialist_math_strict(r["text"], item["answer"])
            f_math += int(ok)
            f_rows.append({"id": item["id"], "family": "math", "gold": item["answer"], "ok": ok, "out": r["text"][:160]})
        for item in SPECIALIST_ACTION_PROBES:
            sit = [l for l in item["prompt"].splitlines() if l.startswith("Situation:")][0]
            r = raw_complete(root_url, fewshot_act_prefix + f"{sit}\nAction:", max_tokens=16, stop=["\n", "<|endoftext|>", "<|im_end|>"])
            ok = score_specialist_action_strict(r["text"], item["answer"])
            f_act += int(ok)
            f_rows.append({"id": item["id"], "family": "action", "gold": item["answer"], "ok": ok, "out": r["text"][:80]})

        spec16 = {
            "chatml_zero_shot": {"total": 16, "correct": c_math + c_act, "math": f"{c_math}/8", "action": f"{c_act}/8", "gen_tok_s": round(tot_tok / max(1e-6, tot_s), 2), "rows": c_rows},
            "base_fewshot_completion": {"total": 16, "correct": f_math + f_act, "math": f"{f_math}/8", "action": f"{f_act}/8", "rows": f_rows},
        }
        print(f"[{arm}-sft] spec16 ChatML={c_math+c_act}/16 (math={c_math}/8 act={c_act}/8) | FewShot={f_math+f_act}/16 (math={f_math}/8 act={f_act}/8)", flush=True)

        # 2. Native tool readiness probe
        probe_cfg = ProviderConfig(
            name=f"bg_{arm}_probe",
            base_url=base_url,
            model=f"bg-{arm}-100m-sft",
            model_revision="sft_v1",
            context_tokens=ctx,
            max_output_tokens=256,
            max_requests=8,
            max_total_output_tokens=2048,
            timeout_seconds=max(30.0, wall_s),
            temperature=0.0,
        )
        probe_res = probe_native_tools(OpenAICompatibleClient(probe_cfg))
        print(f"[{arm}-sft] probe:", {k: probe_res.get(k) for k in ("status", "native_tool_call", "tool_result_roundtrip")}, flush=True)

        # 3. dev8 (both modes)
        ep_root = work_dir / f"{arm}_episodes"
        dev8_native = run_pack(dev8_dir, ep_root / "dev8_native", base_url, "native_api")
        dev8_bridge = run_pack(dev8_dir, ep_root / "dev8_bridge", base_url, "structured_text_bridge")

        # 4. public_test_32 (FIXED matched modes for BOTH arms!)
        pub32_bridge = run_pack(pub32_dir, ep_root / "pub32_bridge", base_url, "structured_text_bridge")
        pub32_native = run_pack(pub32_dir, ep_root / "pub32_native", base_url, "native_api") if run_pub32_native else None

        # 5. Optional dg-checkpoint-bench quick suite while llama-server is live
        bench_rc = None
        if run_bench_script is not None and bench_model_id is not None:
            print(f"[{arm}-sft] running dg-checkpoint-bench --profile quick via {base_url} ...", flush=True)
            bcmd = [
                sys.executable, str(run_bench_script),
                "--gguf", str(gguf_path),
                "--name", bench_model_id,
                "--openai-url", base_url,
                "--profile", "quick",
                "--concurrency", "1",
                "--no-charts",
            ]
            br = subprocess.run(bcmd, check=False)
            bench_rc = br.returncode
            print(f"[{arm}-sft] dg-checkpoint-bench exit={bench_rc}", flush=True)

        return {
            "gguf_file": gguf_path.name,
            "gguf_bytes": gguf_path.stat().st_size,
            "gguf_sha256": sha256_file(gguf_path),
            "ctx": ctx,
            "specialist_16": spec16,
            "native_tool_probe": probe_res,
            "dev8_native_api": dev8_native,
            "dev8_structured_bridge": dev8_bridge,
            "public_test_32_structured_bridge": pub32_bridge,
            "public_test_32_native_api": pub32_native,
            "dg_checkpoint_bench_rc": bench_rc,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--direct-merged", type=Path, required=True)
    ap.add_argument("--a2-merged", type=Path, required=True)
    ap.add_argument("--direct-gguf", type=Path, required=True)
    ap.add_argument("--a2-gguf", type=Path, required=True)
    ap.add_argument("--gb5-src", type=Path, required=True)
    ap.add_argument("--llama-server", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--dev8-dir", type=Path, required=True)
    ap.add_argument("--pub32-dir", type=Path, required=True)
    ap.add_argument("--ref-manifest-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18440)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--wall-s", type=float, default=45.0)
    ap.add_argument("--bench-runner", type=Path, default=None)
    ap.add_argument("--skip-pub32-native", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    dev8_cur = json.loads((args.dev8_dir / "manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
    pub32_cur = json.loads((args.pub32_dir / "manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
    if args.ref_manifest_dir is not None:
        dev8_ref = json.loads((args.ref_manifest_dir / "dev8_manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
        pub32_ref = json.loads((args.ref_manifest_dir / "public_test_32_manifest.json").read_text(encoding="utf-8"))["roots_sha256"]
        assert dev8_cur == dev8_ref, f"dev8 roots mismatch: {dev8_cur} vs {dev8_ref}"
        assert pub32_cur == pub32_ref, f"pub32 roots mismatch: {pub32_cur} vs {pub32_ref}"
    print(f"Verified GB-V5 canonical hashes: dev8={dev8_cur[:12]} pub32={pub32_cur[:12]}", flush=True)

    # 1. BF16 task-doc likelihood (nats/B) on both merged SFT models
    loglik = {
        "direct": score_bf16_loglik(args.direct_merged, args.dev8_dir, args.pub32_dir),
        "a2": score_bf16_loglik(args.a2_merged, args.dev8_dir, args.pub32_dir),
    }

    # 2. Behavioral GB-V5 + optional dg-checkpoint-bench quick suite on Q8_0 GGUFs
    arms: dict[str, Any] = {}
    for arm, gguf, mid in (
        ("direct", args.direct_gguf, "bg-direct-100m-sft"),
        ("a2", args.a2_gguf, "bg-a2-100m-sft"),
    ):
        res = eval_gguf_arm(
            arm, gguf,
            gb5_src=args.gb5_src,
            llama_server=args.llama_server,
            tpl_path=args.template,
            dev8_dir=args.dev8_dir,
            pub32_dir=args.pub32_dir,
            work_dir=args.work_dir,
            port=args.port,
            ctx=args.ctx,
            wall_s=args.wall_s,
            run_bench_script=args.bench_runner,
            bench_model_id=mid,
            run_pub32_native=not args.skip_pub32_native,
        )
        res.update(loglik[arm])
        arms[arm] = res

    # 3. Exact paired comparisons (A2 minus Direct)
    paired: dict[str, Any] = {
        "specialist_16_chatml": paired_summary(arms["direct"]["specialist_16"]["chatml_zero_shot"]["rows"], arms["a2"]["specialist_16"]["chatml_zero_shot"]["rows"], "ok"),
        "specialist_16_fewshot": paired_summary(arms["direct"]["specialist_16"]["base_fewshot_completion"]["rows"], arms["a2"]["specialist_16"]["base_fewshot_completion"]["rows"], "ok"),
        "dev8_native_task_success": paired_summary(arms["direct"]["dev8_native_api"]["rows"], arms["a2"]["dev8_native_api"]["rows"], "task_success"),
        "dev8_bridge_task_success": paired_summary(arms["direct"]["dev8_structured_bridge"]["rows"], arms["a2"]["dev8_structured_bridge"]["rows"], "task_success"),
        "pub32_bridge_task_success": paired_summary(arms["direct"]["public_test_32_structured_bridge"]["rows"], arms["a2"]["public_test_32_structured_bridge"]["rows"], "task_success"),
        "pub32_bridge_public_success": paired_summary(arms["direct"]["public_test_32_structured_bridge"]["rows"], arms["a2"]["public_test_32_structured_bridge"]["rows"], "public_success"),
        "dev8_nats_per_byte": paired_summary(arms["direct"]["dev8_loglik"]["rows"], arms["a2"]["dev8_loglik"]["rows"], "nats_per_byte", lower_better=True),
        "pub32_nats_per_byte": paired_summary(arms["direct"]["public_test_32_loglik"]["rows"], arms["a2"]["public_test_32_loglik"]["rows"], "nats_per_byte", lower_better=True),
    }
    if arms["direct"]["public_test_32_native_api"] and arms["a2"]["public_test_32_native_api"]:
        paired["pub32_native_task_success"] = paired_summary(arms["direct"]["public_test_32_native_api"]["rows"], arms["a2"]["public_test_32_native_api"]["rows"], "task_success")
        paired["pub32_native_public_success"] = paired_summary(arms["direct"]["public_test_32_native_api"]["rows"], arms["a2"]["public_test_32_native_api"]["rows"], "public_success")

    report = {
        "schema": "babygoblin.paired_gb5_sft_eval.v1",
        "gb5_dev8_roots_sha256": dev8_cur,
        "gb5_pub32_roots_sha256": pub32_cur,
        "arms": arms,
        "paired": paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_family"} for k, v in paired.items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
