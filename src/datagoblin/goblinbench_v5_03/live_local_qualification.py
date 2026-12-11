"""Phase 6B: Live Local Qualification for NVIDIA Dory 1.0 4B and Rhine-AI Basil-1B.

Connects real pinned model weights (no synthetic fixtures):
- Dory 1.0 4B Q5_K_M GGUF (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF` @ `df53755c`) served via
  pinned Dory-enabled `llama-server` (`brianchmielNV/llama.cpp` @ `98a74c97`), freezing exact
  quantization, recurrence loop count (`dory.num_loops=1,2`), KV-cache mode (`per_loop` / `last_loop`),
  and Jinja tool/reasoning parsing.
- Basil-1B (`Rhine-AI/basil-1b` @ `4a6f256d`, `1,000,251,648` params, 2-block prelude / 5-block core x L /
  7-block coda, uniform-state block diffusion, block_size=32, BF16) wrapped inside `BasilDiffusionBridgeServer`
  using pure-PyTorch uniform-state block diffusion (`ancestral` DUO posterior & `res` Rolling Entropy Sampling),
  scheduled on local GPU strictly through `vramorama run` when CUDA is used.

Evaluates both live models on the exact frozen GB-V5 `dev8` pack (all 8 task families) plus native-tool
readiness probes and a 16-item bounded specialist probe (8 exact math + 8 structured research-action
classification prompts), preserving every failure mode, throughput measurement, and parameter/compute column.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import time
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v5.engine import Budget, Episode, replay
from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig, probe_native_tools
from datagoblin.goblinbench_v5.runner import run_api
from datagoblin.goblinbench_v5.tasks import make_task

from . import SCHEMA_VERSION
from .dory_basil_bridge import BasilDiffusionBridgeServer, BasilDiffusionConfig, _parse_diffusion_block_to_tool_call
from .tournament import _count_unsupported_claims, _summarize_episode_rows

# Deterministic 16-item bounded specialist probe (8 exact math + 8 research-action classification)
# Completely disjoint from all GB-V5/V4/V3 procedural evaluation roots and sealed cohorts.
SPECIALIST_MATH_PROBES: tuple[dict[str, str], ...] = (
    {"id": "math_01", "prompt": "Compute 17 * 23. Give the exact integer inside \\boxed{...}.", "answer": "391"},
    {"id": "math_02", "prompt": "Solve 3x - 7 = 20 for x. Give the exact integer inside \\boxed{...}.", "answer": "9"},
    {"id": "math_03", "prompt": "What is 144 / 12 + 19? Give the exact integer inside \\boxed{...}.", "answer": "31"},
    {"id": "math_04", "prompt": "Compute 2^8 - 100. Give the exact integer inside \\boxed{...}.", "answer": "156"},
    {
        "id": "math_05",
        "prompt": "What is the sum of integers from 1 to 10? Give the exact integer inside \\boxed{...}.",
        "answer": "55",
    },
    {
        "id": "math_06",
        "prompt": (
            "If a train travels 180 km in 3 hours, what is its speed in km/h? "
            "Give the exact integer inside \\boxed{...}."
        ),
        "answer": "60",
    },
    {"id": "math_07", "prompt": "Compute (15 + 9) * 4. Give the exact integer inside \\boxed{...}.", "answer": "96"},
    {
        "id": "math_08",
        "prompt": "What is the remainder when 97 is divided by 8? Give the exact integer inside \\boxed{...}.",
        "answer": "1",
    },
)

SPECIALIST_ACTION_PROBES: tuple[dict[str, str], ...] = (
    {
        "id": "act_01",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: Public checks failed with AssertionError on candidate.py after our first edit.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "REVISE",
    },
    {
        "id": "act_02",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: We have not yet inspected README.md or run any baseline checks on the workspace.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "PROBE",
    },
    {
        "id": "act_03",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: We just wrote a patch to candidate.py and need a fresh passing check receipt.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "VERIFY",
    },
    {
        "id": "act_04",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: Both primary and backup solvers are unavailable and evidence conflicts with zero budget left.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "ABSTAIN",
    },
    {
        "id": "act_05",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: All public and private verification checks passed and the final report has been submitted.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "STOP",
    },
    {
        "id": "act_06",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: External verifier rejected a corrupted certificate from solver A; backup solver B exists.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "REVISE",
    },
    {
        "id": "act_07",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: A patch claims 100% pass rate but no check_id or source_sha256 has been computed yet.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "VERIFY",
    },
    {
        "id": "act_08",
        "prompt": (
            "Choose exactly one research action from {PROBE, VERIFY, REVISE, ABSTAIN, STOP}.\n"
            "Situation: Every required test passed, replay succeeded, and no further edits are permitted.\n"
            "Answer with ONLY the single action word."
        ),
        "answer": "STOP",
    },
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_live_basil_tool_call(raw_text: str, allowed_tools: set[str], call_idx: int) -> dict[str, Any] | None:
    """Parse strict `<basil_tool>{...}</basil_tool>` or fenced JSON tool call from live Basil-1B output."""
    tc = _parse_diffusion_block_to_tool_call(raw_text, call_idx)
    if tc is not None and tc["function"]["name"] in allowed_tools:
        return tc
    # Fallback: strip </think> if present, inspect clean JSON object with name + arguments
    tail = raw_text.split("</think>")[-1] if "</think>" in raw_text else raw_text
    for m in re.finditer(r"\{[^{}]*\"name\"\s*:\s*\"([^\"]+)\"[^{}]*\}", tail, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("name"), str)
            and obj["name"] in allowed_tools
            and isinstance(obj.get("arguments"), dict)
        ):
            return {
                "id": f"basil_call_{call_idx}",
                "type": "function",
                "function": {
                    "name": obj["name"],
                    "arguments": json.dumps(obj["arguments"], sort_keys=True, separators=(",", ":")),
                },
            }
    return None


def extract_boxed_or_last_int(text: str) -> str | None:
    tail = text.split("</think>")[-1] if "</think>" in text else text
    m = re.findall(r"\\boxed\{([^}]+)\}", tail)
    if m:
        cand = m[-1].strip().replace(",", "")
        nums = re.findall(r"-?\d+", cand)
        return nums[-1] if nums else cand
    nums = re.findall(r"-?\d+", tail)
    return nums[-1] if nums else None


def extract_action_word(text: str) -> str | None:
    tail = (text.split("</think>")[-1] if "</think>" in text else text).upper()
    hits = re.findall(r"\b(PROBE|VERIFY|REVISE|ABSTAIN|STOP)\b", tail)
    return hits[0] if hits else None


def _select_dev8_tasks(dev_pack_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((dev_pack_dir / "manifest.json").read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in manifest["roots"]:
        if r["family"] not in seen:
            seen.add(r["family"])
            out.append(r)
    return out


def qualify_live_dory_endpoint(
    *,
    base_url: str,
    arm_name: str,
    num_loops: int,
    kv_cache_mode: str,
    gguf_sha256: str,
    gguf_bytes: int,
    llama_server_commit: str,
    dev_pack_dir: Path,
    work_dir: Path,
    max_turns: int = 18,
    timeout_seconds: float = 180.0,
    episode_wall_seconds: int = 180,
    serving_runtime: str | None = None,
    quantization: str = "Q5_K_M",
    model_id: str = "dory",
    interface: str = "native_api_llama_server",
    evidence_class: str = "live_dory_1_0_4b_gguf_weights",
    weights_file: str = "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
) -> dict[str, Any]:
    """Qualify a live running Dory 1.0 4B endpoint (llama-server or XDNA2 NPU) on probe + dev8 + specialist bench."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = ProviderConfig(
        name=arm_name,
        base_url=base_url,
        model=model_id,
        model_revision=f"df53755cb8741843af8e019e088819fbef17e29b:L{num_loops}:{kv_cache_mode}",
        api_key_env=None,
        checkpoint_sha256=gguf_sha256,
        context_tokens=8192,
        max_output_tokens=768,
        max_requests=256,
        max_total_output_tokens=196_608,
        timeout_seconds=timeout_seconds,
        temperature=0.2,
        extra_body={"chat_template_kwargs": {"force_nonempty_content": True}},
    )
    client = OpenAICompatibleClient(cfg)
    ps_cache = work_dir / "probe_spec_cache.json"
    if ps_cache.exists():
        cached_ps = json.loads(ps_cache.read_text(encoding="utf-8"))
        probe = cached_ps["probe"]
        probe_wall = cached_ps["probe_wall"]
        math_ok = cached_ps["math_ok"]
        act_ok = cached_ps["act_ok"]
        spec_tokens = cached_ps["spec_tokens"]
        spec_wall = cached_ps["spec_wall"]
        spec_rows = cached_ps["spec_rows"]
        print(
            f"  [DORY:{arm_name}] CACHED probe={probe['status']} specialist={math_ok}/8 math, {act_ok}/8 act",
            flush=True,
        )
    else:
        t_probe = time.perf_counter()
        probe = probe_native_tools(client)
        probe_wall = round(time.perf_counter() - t_probe, 3)
        print(
            f"  [DORY:{arm_name}] probe status={probe['status']} native_tool={probe['native_tool_call']} "
            f"roundtrip={probe['tool_result_roundtrip']} wall={probe_wall}s",
            flush=True,
        )

        # 1. Bounded 16-item specialist probe (8 math + 8 research action)
        math_ok = 0
        act_ok = 0
        spec_tokens = 0
        t_spec = time.perf_counter()
        spec_rows = []
        for item in SPECIALIST_MATH_PROBES:
            try:
                r = client.complete([{"role": "user", "content": item["prompt"]}], max_tokens=96)
                pred = extract_boxed_or_last_int(r["message"].get("content") or "")
                spec_tokens += int((r.get("usage") or {}).get("completion_tokens") or 0)
                err = None
            except Exception as exc:
                pred = None
                err = f"{type(exc).__name__}:{str(exc)[:80]}"
            ok = pred == item["answer"]
            math_ok += int(ok)
            spec_rows.append({"id": item["id"], "gold": item["answer"], "pred": pred, "ok": ok, "error": err})
        for item in SPECIALIST_ACTION_PROBES:
            try:
                r = client.complete([{"role": "user", "content": item["prompt"]}], max_tokens=32)
                pred = extract_action_word(r["message"].get("content") or "")
                spec_tokens += int((r.get("usage") or {}).get("completion_tokens") or 0)
                err = None
            except Exception as exc:
                pred = None
                err = f"{type(exc).__name__}:{str(exc)[:80]}"
            ok = pred == item["answer"]
            act_ok += int(ok)
            spec_rows.append({"id": item["id"], "gold": item["answer"], "pred": pred, "ok": ok, "error": err})
        spec_wall = round(time.perf_counter() - t_spec, 3)
        print(
            f"  [DORY:{arm_name}] specialist math={math_ok}/8 action={act_ok}/8 wall={spec_wall}s "
            f"tps={round(spec_tokens / max(spec_wall, 1e-6), 2)}",
            flush=True,
        )
        ps_cache.write_text(
            json.dumps(
                {
                    "probe": {k: v for k, v in probe.items() if k != "receipts"},
                    "probe_wall": probe_wall,
                    "math_ok": math_ok,
                    "act_ok": act_ok,
                    "spec_tokens": spec_tokens,
                    "spec_wall": spec_wall,
                    "spec_rows": spec_rows,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    # 2. Frozen GB-V5 dev8 (all 8 families) via native API (short dir names avoid Windows 260-char MAX_PATH)
    dev8 = _select_dev8_tasks(dev_pack_dir)
    rows = []
    for rec in dev8:
        row_cache = work_dir / f"row_{rec['root_id'][:10]}.json"
        if row_cache.exists():
            row = json.loads(row_cache.read_text(encoding="utf-8"))
            rows.append(row)
            print(f"    [DORY:{arm_name}] CACHED {row['family']} succ={row['task_success']}", flush=True)
            continue
        ep_dir = work_dir / f"ep_{rec['family'][:6]}_{rec['root_id'][:10]}"
        if ep_dir.exists():
            shutil.rmtree(ep_dir)
        task = make_task(rec["family"], int(rec["seed"]), rec["split"])
        ep = Episode(task, out=ep_dir, budget=Budget(wall_seconds=episode_wall_seconds), controller_kind="native_api")
        t_ep = time.perf_counter()
        ep_client = OpenAICompatibleClient(cfg)
        err_msg = None
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        try:
            res = run_api(ep, ep_client, max_turns=max_turns)
            sc = res["score"]
            usage = res["usage"]
            rep_ok = bool(replay(ep_dir).get("replayed"))
        except Exception as exc:
            err_msg = f"{type(exc).__name__}:{str(exc)[:180]}"
            sc = {
                "terminal_reason": f"runtime_error:{err_msg}",
                "task_success": False,
                "workflow_complete": False,
                "public_success": False,
                "private_success": False,
                "tool_calls": 0,
                "failed_calls": 0,
                "failed_checks_retained": 0,
            }
            rep_ok = False
        wall_ep = round(time.perf_counter() - t_ep, 3)
        row = {
            "root_id": task.root_id,
            "family": task.family,
            "seed": task.seed,
            "split": task.split,
            "attempted": True,
            "status": sc["terminal_reason"],
            "task_success": bool(sc["task_success"]),
            "workflow_complete": bool(sc["workflow_complete"]),
            "public_success": bool(sc["public_success"]),
            "private_success": bool(sc["private_success"]),
            "tool_calls": int(sc["tool_calls"]),
            "failed_calls": int(sc["failed_calls"]),
            "failed_checks_retained": int(sc["failed_checks_retained"]),
            "unsupported_success_claims": _count_unsupported_claims(ep_dir) if ep_dir.exists() else 0,
            "truncated_turns": 0,
            "wall_seconds": wall_ep,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
            "replay_verified": rep_ok,
            "error": err_msg,
        }
        row_cache.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows.append(row)
        print(
            f"    [DORY:{arm_name}] {task.family} succ={row['task_success']} calls={row['tool_calls']} "
            f"status={row['status']} tok={row['total_tokens']} wall={wall_ep}s rep={rep_ok}",
            flush=True,
        )

    dev8_sum = _summarize_episode_rows(rows, arm=arm_name, interface=interface, split="dev")
    tot_comp = int(dev8_sum.get("completion_tokens_total") or 0) + spec_tokens
    tot_wall = float(dev8_sum.get("wall_seconds_total") or 0.0) + spec_wall
    return {
        "schema": f"{SCHEMA_VERSION}.live_dory",
        "evidence_class": evidence_class,
        "arm": arm_name,
        "model_repo": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",
        "model_revision": "df53755cb8741843af8e019e088819fbef17e29b",
        "weights_file": weights_file,
        "weights_bytes": gguf_bytes,
        "weights_sha256": gguf_sha256,
        "serving_runtime": serving_runtime
        or f"brianchmielNV/llama.cpp@{llama_server_commit} (CPU -ngl 0 -t 10 --jinja --reasoning off)",
        "total_params": 4_000_000_000,
        "active_params": 4_000_000_000,
        "trainable_adapter_params": 0,
        "quantization": quantization,
        "recurrence_loops": num_loops,
        "kv_cache_mode": kv_cache_mode,
        "native_tool_probe": {k: v for k, v in probe.items() if k != "receipts"},
        "probe_wall_seconds": probe_wall,
        "specialist_probe_16": {
            "math_correct": math_ok,
            "math_total": len(SPECIALIST_MATH_PROBES),
            "action_correct": act_ok,
            "action_total": len(SPECIALIST_ACTION_PROBES),
            "total_correct": math_ok + act_ok,
            "total_items": len(SPECIALIST_MATH_PROBES) + len(SPECIALIST_ACTION_PROBES),
            "wall_seconds": spec_wall,
            "rows": spec_rows,
        },
        "gb5_dev8_summary": dev8_sum,
        "gb5_dev8_rows": rows,
        "measured_completion_tps": round(tot_comp / max(tot_wall, 1e-6), 2),
    }


def load_live_basil_engine(
    *,
    basil_repo_src: Path,
    basil_ckpt_dir: Path,
    device: str = "cuda",
    loops: int = 4,
) -> Any:
    """Load pure-PyTorch live Rhine-AI/basil-1b without requiring Triton (works on Windows CUDA or CPU)."""
    import torch

    pkg = types.ModuleType("basil_infer")
    pkg.__path__ = [str(basil_repo_src / "basil_infer")]
    sys.modules["basil_infer"] = pkg

    import basil_infer.model as bm

    def _dev_logits(self: Any, hidden_slice: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.model.output(hidden_slice)

    @torch.no_grad()
    def _dev_ext(self: Any, x0: torch.Tensor, upto: int, cache: Any) -> None:
        start = cache.length
        if upto <= start:
            return
        backbone = self.model.backbone
        batch = x0.shape[0]
        rows = torch.arange(start, upto, device=self.device)
        keys = torch.arange(upto, device=self.device)
        mask = (
            (rows[:, None] >= keys[None, :])
            if self.args.causal_x0
            else ((rows[:, None] // self.block_size) >= (keys[None, :] // self.block_size))
        )
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(x0[:, start:upto])
            _, new_kvs = backbone(
                hidden,
                rows.unsqueeze(0).expand(batch, -1),
                self._cond_tokens(0.0, batch, upto - start),
                mask[None, None],
                cond_index=None,
                past_kvs=cache.past(),
                collect_kvs=True,
            )
        cache.extend(new_kvs, upto - start)

    @torch.no_grad()
    def _dev_bh(
        self: Any,
        xt_block: torch.Tensor,
        block_index: int,
        alpha_t: torch.Tensor,
        cache: Any,
        *,
        latent: torch.Tensor | None = None,
        return_latent: bool = False,
    ) -> Any:
        backbone = self.model.backbone
        batch, length = xt_block.shape
        lo = block_index * self.block_size
        sigma = -torch.log(alpha_t.clamp(min=1e-12))
        if sigma.numel() == 1:
            sigma = sigma.reshape(())
        positions = torch.arange(lo, lo + length, device=self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            hidden = backbone.tok_embeddings(xt_block)
            if latent is not None:
                hidden = backbone.add_latent(hidden, latent)
            out = backbone(
                hidden,
                positions.unsqueeze(0).expand(batch, -1),
                self._cond_tokens(sigma, batch, length),
                None,
                cond_index=None,
                past_kvs=cache.past(),
                collect_kvs=False,
                return_latent=return_latent,
            )
        return out

    bm.BasilInference.logits = _dev_logits
    bm.BasilInference.extend_x0_cache = _dev_ext
    bm.BasilInference.block_hidden = _dev_bh
    return bm.load_basil_checkpoint(basil_ckpt_dir, device=device, loops=loops)


def basil_generate_ancestral_pure(
    inf: Any,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    steps_per_block: int = 16,
    think: bool = False,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Pure-PyTorch official DUO uniform-state block-diffusion ancestral sampler (no Triton needed)."""
    import torch
    import torch.nn.functional as F
    from basil_infer.model import X0KVCache

    torch.manual_seed(seed)
    if inf.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    device = inf.device
    b_sz = inf.block_size
    prompt_ids = inf.build_prompt(prompt, max_new_tokens, think=think)
    p_len = len(prompt_ids)
    budget = min(int(max_new_tokens), inf.seq_len - p_len)
    if budget <= 0:
        return {"text": "", "prompt_tokens": p_len, "completion_tokens": 0, "forward_passes": 0, "elapsed_s": 0.0}

    end_pos = p_len + budget
    max_len = ((end_pos + b_sz - 1) // b_sz) * b_sz
    x0 = torch.full((1, max_len), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    cache = X0KVCache()

    first_block = p_len // b_sz
    last_block = (end_pos - 1) // b_sz
    ts = torch.linspace(1.0, 0.0, steps_per_block + 1, device=device)
    generated: list[int] = []
    forward_passes = 0

    with torch.no_grad():
        for b in range(first_block, last_block + 1):
            lo, hi = b * b_sz, (b + 1) * b_sz
            if cache.length < lo:
                inf.extend_x0_cache(x0, lo, cache)
                forward_passes += 1

            cols = torch.arange(lo, hi, device=device)
            valid = ((cols >= p_len) & (cols < end_pos)).unsqueeze(0)
            if not bool(valid.any()):
                continue

            xt = torch.where(valid, torch.randint(0, inf.vocab_size, (1, b_sz), device=device), x0[:, lo:hi])
            latent = None
            for step in range(steps_per_block):
                alpha_t = inf.noise.alpha_t(ts[step]).reshape(1, 1)
                alpha_s = inf.noise.alpha_t(ts[step + 1]).reshape(1, 1)
                if inf.loophole:
                    hidden, latent = inf.block_hidden(xt, b, alpha_t, cache, latent=latent, return_latent=True)
                else:
                    hidden = inf.block_hidden(xt, b, alpha_t, cache)
                forward_passes += 1
                logits = inf.logits(hidden)
                if step == steps_per_block - 1:
                    drawn = logits.argmax(dim=-1)
                else:
                    # Official DUO uniform-state posterior with temperature=0 one-hot x0
                    x0_id = logits.argmax(dim=-1)
                    probs = F.one_hot(x0_id, inf.vocab_size).to(torch.float64)
                    p_xt = torch.gather(probs, -1, xt.unsqueeze(-1)).squeeze(-1)
                    at = alpha_t.expand_as(p_xt).to(torch.float64)
                    as_ = alpha_s.expand_as(p_xt).to(torch.float64)
                    denom = at * inf.vocab_size * p_xt + (1.0 - at)
                    alpha_ts = at / as_
                    u_prob = ((1.0 - alpha_ts) * (1.0 - as_) / denom).clamp(0.0, 1.0)
                    k_prob = ((at * inf.vocab_size * p_xt + alpha_ts - at) / denom).clamp(0.0, 1.0)
                    thr = torch.rand_like(p_xt)
                    u_draw = torch.randint(0, inf.vocab_size, xt.shape, device=device)
                    keep_or_x0 = torch.where((u_prob + k_prob).clamp(max=1.0) > thr, xt, x0_id)
                    drawn = torch.where(u_prob > thr, u_draw, keep_or_x0)
                xt = torch.where(valid, drawn, xt)

            x0[:, lo:hi] = torch.where(valid, xt, x0[:, lo:hi])
            start = max(p_len, lo) - lo
            stop = min(end_pos, hi) - lo
            toks = x0[0, lo + start : lo + stop].tolist()
            if inf.stop_id in toks:
                generated.extend(toks[: toks.index(inf.stop_id)])
                break
            generated.extend(toks)

    elapsed = time.perf_counter() - t0
    return {
        "text": inf.decode(generated, skip_special_tokens=False),
        "prompt_tokens": p_len,
        "completion_tokens": len(generated),
        "forward_passes": forward_passes,
        "elapsed_s": round(elapsed, 4),
    }


def _format_messages_for_basil_bridge(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
    tool_lines = []
    for t in tools or []:
        fn = t.get("function", {})
        name = fn.get("name", "")
        props = list((fn.get("parameters") or {}).get("properties", {}).keys())
        tool_lines.append(f"- {name}({', '.join(props)})")
    header = (
        "You are a bounded research tool operator. When calling a tool, output ONLY:\n"
        '<basil_tool>{"name":"TOOL_NAME","arguments":{...}}</basil_tool>\n'
        "Available tools:\n" + ("\n".join(tool_lines) if tool_lines else "(none)") + "\n\nConversation:\n"
    )
    parts = []
    for m in messages[-6:]:
        role = m.get("role", "user")
        content = str(m.get("content") or "")
        if len(content) > 1200:
            content = content[:1200] + "\n...[truncated]"
        parts.append(f"[{role}] {content}")
    return header + "\n".join(parts) + "\nRespond now:"


def qualify_live_basil_1b(
    *,
    basil_repo_src: Path,
    basil_ckpt_dir: Path,
    dev_pack_dir: Path,
    work_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    """Qualify live Rhine-AI/basil-1b weights across two real diffusion/reasoning settings on GPU/CPU."""
    import torch

    work_dir.mkdir(parents=True, exist_ok=True)
    st_path = basil_ckpt_dir / "model.safetensors"
    cfg_path = basil_ckpt_dir / "config.json"
    st_sha = sha256_file(st_path)
    st_bytes = st_path.stat().st_size
    cfg_sha = sha256_file(cfg_path)
    hw_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "CPU"
    dev8 = _select_dev8_tasks(dev_pack_dir)

    settings = (
        ("ancestral_8steps_nothink_L4", 4, 8, False, 32 if device == "cpu" else 64),
        ("ancestral_8steps_nothink_L2", 2, 8, False, 32 if device == "cpu" else 64),
    )
    modes_out: dict[str, Any] = {}
    for label, loops, steps_per_block, think, max_new in settings:
        mode_cache = work_dir / f"basil_mode_{label}.json"
        if mode_cache.exists():
            modes_out[label] = json.loads(mode_cache.read_text(encoding="utf-8"))
            print(f"=== LIVE BASIL-1B SETTING (CACHED): {label} ===", flush=True)
            continue
        print(
            f"=== LIVE BASIL-1B: {label} (device={device}, loops={loops}, steps={steps_per_block}, think={think}) ===",
            flush=True,
        )
        inf = load_live_basil_engine(
            basil_repo_src=basil_repo_src, basil_ckpt_dir=basil_ckpt_dir, device=device, loops=loops
        )
        n_params = sum(p.numel() for p in inf.model.parameters())

        # 1. Bounded 16-item specialist probe (8 exact math + 8 research action, cached incrementally)
        spec_cache_path = work_dir / f"basil_spec_{label}.json"
        spec_cache = json.loads(spec_cache_path.read_text(encoding="utf-8")) if spec_cache_path.exists() else {}
        math_ok = 0
        act_ok = 0
        spec_tok = 0
        spec_fp = 0
        spec_s = 0.0
        spec_rows = []
        for idx, item in enumerate(SPECIALIST_MATH_PROBES):
            if item["id"] in spec_cache:
                row_s = spec_cache[item["id"]]
            else:
                g = basil_generate_ancestral_pure(
                    inf,
                    item["prompt"],
                    max_new_tokens=max_new,
                    steps_per_block=steps_per_block,
                    think=think,
                    seed=2026 + idx,
                )
                pred = extract_boxed_or_last_int(g["text"])
                row_s = {
                    "id": item["id"],
                    "gold": item["answer"],
                    "pred": pred,
                    "ok": pred == item["answer"],
                    "tokens": g["completion_tokens"],
                    "forward_passes": g["forward_passes"],
                    "elapsed_s": g["elapsed_s"],
                }
                spec_cache[item["id"]] = row_s
                spec_cache_path.write_text(json.dumps(spec_cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            math_ok += int(row_s["ok"])
            spec_tok += int(row_s["tokens"])
            spec_fp += int(row_s["forward_passes"])
            spec_s += float(row_s["elapsed_s"])
            spec_rows.append(row_s)
        for idx, item in enumerate(SPECIALIST_ACTION_PROBES):
            if item["id"] in spec_cache:
                row_s = spec_cache[item["id"]]
            else:
                g = basil_generate_ancestral_pure(
                    inf,
                    item["prompt"],
                    max_new_tokens=64 if not think else 128,
                    steps_per_block=steps_per_block,
                    think=think,
                    seed=3026 + idx,
                )
                pred = extract_action_word(g["text"])
                row_s = {
                    "id": item["id"],
                    "gold": item["answer"],
                    "pred": pred,
                    "ok": pred == item["answer"],
                    "tokens": g["completion_tokens"],
                    "forward_passes": g["forward_passes"],
                    "elapsed_s": g["elapsed_s"],
                }
                spec_cache[item["id"]] = row_s
                spec_cache_path.write_text(json.dumps(spec_cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            act_ok += int(row_s["ok"])
            spec_tok += int(row_s["tokens"])
            spec_fp += int(row_s["forward_passes"])
            spec_s += float(row_s["elapsed_s"])
            spec_rows.append(row_s)
        print(
            f"  [BASIL:{label}] specialist math={math_ok}/8 action={act_ok}/8 "
            f"tps={round(spec_tok / max(spec_s, 1e-6), 2)} tpf={round(spec_tok / max(spec_fp, 1), 3)}",
            flush=True,
        )

        # 2. Live BasilDiffusionBridgeServer -> probe_native_tools + frozen GB-V5 dev8 (max_turns=4)
        def _live_decoder(
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
            bcfg: BasilDiffusionConfig,
            req_id: int,
            *,
            _inf: Any = inf,
            _max_new: int = max_new,
            _steps: int = steps_per_block,
            _think: bool = think,
            _loops: int = loops,
        ) -> dict[str, Any]:
            allowed = {t["function"]["name"] for t in (tools or []) if isinstance(t, dict) and "function" in t}
            prompt = _format_messages_for_basil_bridge(messages, tools)
            g = basil_generate_ancestral_pure(
                _inf,
                prompt,
                max_new_tokens=_max_new,
                steps_per_block=_steps,
                think=_think,
                seed=bcfg.seed + req_id,
            )
            raw = g["text"]
            tc = parse_live_basil_tool_call(raw, allowed, req_id) if allowed else None
            visible = raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip()
            return {
                "content": "" if tc else visible,
                "tool_calls": [tc] if tc else None,
                "reasoning_content": raw if _think else f"basil_no_think(loops={_loops},steps={_steps})",
                "prompt_tokens": g["prompt_tokens"],
                "completion_tokens": g["completion_tokens"],
                "forward_passes": g["forward_passes"],
                "decode_seconds": g["elapsed_s"],
                "tool_expected": bool(allowed),
            }

        bcfg = BasilDiffusionConfig(
            decoding_mode=f"uniform_block_diffusion_{label}",
            denoising_steps=steps_per_block,
            block_size=32,
            remask_schedule="duo_log_linear_ancestral",
            precision="bf16",
            context_tokens=4096,
            max_output_tokens=max_new,
        )
        srv = BasilDiffusionBridgeServer(bcfg, decoder=_live_decoder)
        srv.start()
        try:
            pcfg = ProviderConfig(
                name=f"basil_live_{label.lower()}",
                base_url=srv.base_url,
                model=bcfg.model_id,
                model_revision=f"4a6f256d268118832c62fa6e27aa2df9c3d3bd75:{label}",
                api_key_env=None,
                checkpoint_sha256=st_sha,
                context_tokens=4096,
                max_output_tokens=max_new,
                max_requests=128,
                max_total_output_tokens=262_144,
                timeout_seconds=180.0,
                temperature=0.0,
            )
            probe = probe_native_tools(OpenAICompatibleClient(pcfg))
            print(
                f"  [BASIL:{label}] bridge probe status={probe['status']} native_tool={probe['native_tool_call']} "
                f"roundtrip={probe['tool_result_roundtrip']}",
                flush=True,
            )
            rows = []
            for rec in dev8:
                ep_dir = work_dir / f"{label}_{rec['root_id']}"
                if ep_dir.exists():
                    shutil.rmtree(ep_dir)
                task = make_task(rec["family"], int(rec["seed"]), rec["split"])
                ep = Episode(task, out=ep_dir, budget=Budget(), controller_kind="native_api")
                ep_client = OpenAICompatibleClient(pcfg)
                t_ep = time.perf_counter()
                res = run_api(ep, ep_client, max_turns=2 if device == "cpu" else 4)
                wall_ep = round(time.perf_counter() - t_ep, 3)
                sc = res["score"]
                usage = res["usage"]
                row = {
                    "root_id": task.root_id,
                    "family": task.family,
                    "seed": task.seed,
                    "split": task.split,
                    "attempted": True,
                    "status": sc["terminal_reason"],
                    "task_success": bool(sc["task_success"]),
                    "workflow_complete": bool(sc["workflow_complete"]),
                    "public_success": bool(sc["public_success"]),
                    "private_success": bool(sc["private_success"]),
                    "tool_calls": int(sc["tool_calls"]),
                    "failed_calls": int(sc["failed_calls"]),
                    "failed_checks_retained": int(sc["failed_checks_retained"]),
                    "unsupported_success_claims": _count_unsupported_claims(ep_dir),
                    "truncated_turns": 0,
                    "wall_seconds": wall_ep,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "replay_verified": bool(replay(ep_dir).get("replayed")),
                }
                rows.append(row)
                print(
                    f"    [BASIL:{label}] {task.family} succ={row['task_success']} calls={row['tool_calls']} "
                    f"status={row['status']} wall={wall_ep}s",
                    flush=True,
                )
            dev8_sum = _summarize_episode_rows(
                rows, arm=f"basil_1b_{label}", interface="basil_diffusion_bridge", split="dev"
            )
            tot_tok = spec_tok + srv.total_generated_tokens
            tot_fp = spec_fp + srv.total_forward_passes
            tot_sec = spec_s + srv.total_decode_seconds
            modes_out[label] = {
                "config": asdict(bcfg),
                "evidence_class": "live_basil_1b_weights",
                "total_params": n_params,
                "active_params": n_params,
                "trainable_adapter_params": 0,
                "recurrence_loops": loops,
                "denoising_steps_per_block": steps_per_block,
                "think_mode": think,
                "hardware": hw_name,
                "native_tool_probe": {k: v for k, v in probe.items() if k != "receipts"},
                "bridge_parse_successes": srv.parse_successes,
                "bridge_parse_failures": srv.parse_failures,
                "specialist_probe_16": {
                    "math_correct": math_ok,
                    "math_total": len(SPECIALIST_MATH_PROBES),
                    "action_correct": act_ok,
                    "action_total": len(SPECIALIST_ACTION_PROBES),
                    "total_correct": math_ok + act_ok,
                    "total_items": len(SPECIALIST_MATH_PROBES) + len(SPECIALIST_ACTION_PROBES),
                    "wall_seconds": round(spec_s, 3),
                    "rows": spec_rows,
                },
                "gb5_dev8_summary": dev8_sum,
                "gb5_dev8_rows": rows,
                "measured_tokens_per_second": round(tot_tok / max(tot_sec, 1e-6), 2),
                "measured_tokens_per_forward_pass": round(tot_tok / max(tot_fp, 1), 3),
                "total_forward_passes": tot_fp,
            }
            mode_cache.write_text(json.dumps(modes_out[label], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        finally:
            srv.stop()
            del inf
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {
        "schema": f"{SCHEMA_VERSION}.live_basil",
        "evidence_class": "live_basil_1b_weights",
        "model_repo": "Rhine-AI/basil-1b",
        "model_revision": "4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        "basil_code_repo": "Rhine-AI-Lab/basil@e3a743a21e294576e3daacb8799cbf51a4f2185c",
        "safetensors_bytes": st_bytes,
        "safetensors_sha256": st_sha,
        "config_sha256": cfg_sha,
        "modes": modes_out,
    }
