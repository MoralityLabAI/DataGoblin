"""Thinking Machines Tinker API runner for GoblinBench v3 & Data Ogre adapters.

Strict guardrails:
- Free-tier model ``thinkingmachines/Inkling-2-Mini:peft:65536:free`` only (paid spend $0.00).
- Never logs, echoes, or writes ``TINKER_API_KEY``.
- Verifies incumbent Data Ogre (``data-ogre-01-positive``) against its 33 frozen anchor
  logprobs before every run, and measures exact 33-token logprob drift after training.
- Uses zero-storage ephemeral snapshots (``save_weights_and_get_sampling_client()``) during
  training and evaluation so persistent Tinker checkpoint quotas are never exhausted.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from .corpus import grade_response, load_panel, render_prompt
from .metrics import paired_comparison, summarize_arm
from .mining import (
    build_clean_native_turn,
    build_opsd_teacher_prompt,
    expected_answer_line,
    greedy_mine_roots,
    select_best_native_trace,
    strip_final_answer_line,
)

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DATA_OGRE_STATE = "tinker://7aee9b38-0e59-5955-a8fc-898ab8f59ca0:train:0/weights/data-ogre-01-positive"
EFFORT = 0.2
DEFAULT_CAP = 4096

# Frozen 33-token Data Ogre anchor probe from capstone restore-reference.json.
DATA_OGRE_PROBE_IDS: list[int] = [
    3815,
    153268,
    150008,
    149916,
    154747,
    180988,
    13,
    175050,
    149922,
    150230,
    149876,
    184866,
    151457,
    149922,
    150154,
    150954,
    13,
    149897,
    152085,
    150914,
    164640,
    149876,
    150400,
    156365,
    154332,
    11,
    149880,
    172954,
    153736,
    149914,
    150141,
    1408,
    784,
    13,
]
DATA_OGRE_PROBE_LOGPROBS: list[float | None] = [
    None,
    -8.56307315826416,
    -3.811995267868042,
    -3.218900680541992,
    -6.069958686828613,
    -7.854621410369873,
    -2.8422467708587646,
    -6.749481201171875,
    -5.756279945373535,
    -3.879328966140747,
    -5.981509208679199,
    -10.781380653381348,
    -4.15676212310791,
    -5.703919410705566,
    -1.7653838396072388,
    -5.114527702331543,
    -1.653181552886963,
    -4.224007606506348,
    -6.351351261138916,
    -7.484270095825195,
    -5.9564337730407715,
    -1.0078380107879639,
    -6.7322187423706055,
    -8.08974552154541,
    -6.15537691116333,
    -2.635361671447754,
    -2.8368334770202637,
    -8.876705169677734,
    -3.670259475708008,
    -1.0225005149841309,
    -7.720241546630859,
    -0.2261456698179245,
    -0.0007657562382519245,
    -0.29448655247688293,
]


def load_tinker_key(key_file: Path | None = None) -> None:
    """Populate TINKER_API_KEY in environment from key_file without ever printing it."""
    if os.environ.get("TINKER_API_KEY"):
        return
    if key_file is None:
        env_path = os.environ.get("TINKER_API_KEY_FILE")
        if env_path:
            key_file = Path(env_path)
    if key_file is None or not key_file.exists():
        raise RuntimeError("TINKER_API_KEY not set and no valid key_file supplied")
    raw = key_file.read_text(encoding="utf-8").strip()
    if "TINKER_API_KEY" in raw and "=" in raw:
        val = raw.split("=", 1)[1].strip().strip('"').strip("'")
    else:
        val = raw.splitlines()[0].strip()
    if not val:
        raise RuntimeError("empty Tinker credential")
    os.environ["TINKER_API_KEY"] = val


def get_renderer() -> Any:
    remote_url = os.environ.get("TML_RENDERER_URL")
    if remote_url:
        from datagoblin.goblinbench_v4_03.remote_renderer import RemoteTmlV0Renderer

        return RemoteTmlV0Renderer(remote_url)
    import importlib.util

    if importlib.util.find_spec("tml_renderers") is None:
        from datagoblin.goblinbench_v4_03.remote_renderer import HfInkling2Renderer

        return HfInkling2Renderer()
    from tinker_cookbook import renderers, tokenizer_utils

    tok = tokenizer_utils.get_tokenizer(MODEL)
    return renderers.get_renderer("tml_v0", tok, model_name=MODEL)


def extract_visible_text(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
    return "\n".join(parts)


def extract_native_content(msg: dict[str, Any]) -> list[dict[str, Any]]:
    content = msg.get("content", "")
    if isinstance(content, list):
        return [dict(item) for item in content if isinstance(item, dict)]
    return [{"type": "text", "text": str(content)}]


def probe_logprob_drift(sampler: Any) -> dict[str, Any]:
    """Compute exact 33-token logprob drift relative to incumbent Data Ogre."""
    import tinker

    actual = sampler.compute_logprobs(tinker.ModelInput.from_ints(DATA_OGRE_PROBE_IDS)).result(timeout=180)
    diffs: list[float] = []
    signed: list[float] = []
    for a, b in zip(actual, DATA_OGRE_PROBE_LOGPROBS, strict=True):
        if a is not None and b is not None:
            diffs.append(abs(float(a) - float(b)))
            signed.append(float(a) - float(b))
    return {
        "tokens_compared": len(diffs),
        "max_abs_diff": max(diffs) if diffs else None,
        "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else None,
        "mean_signed_diff": (sum(signed) / len(signed)) if signed else None,
    }


def sample_one(
    rend: Any,
    sampler: Any,
    text: str,
    *,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    temperature: float = 0.0,
    seed: int | None = 0,
    num_samples: int = 1,
) -> list[dict[str, Any]]:
    import tinker

    prompt = rend.build_generation_prompt([{"role": "user", "content": text}], effort=effort)
    # Tinker clones identical sequences if a fixed seed is passed with num_samples > 1.
    eff_seed = None if (num_samples > 1 and temperature > 0.0) else seed
    params = tinker.SamplingParams(
        max_tokens=cap,
        temperature=temperature,
        seed=eff_seed,
        stop=rend.get_stop_sequences(),
    )
    res = sampler.sample(prompt=prompt, num_samples=num_samples, sampling_params=params).result(timeout=600)
    prompt_ids = list(prompt.to_ints())
    out: list[dict[str, Any]] = []
    for seq in res.sequences:
        toks = list(seq.tokens)
        lps = [float(x) for x in (seq.logprobs or [])]
        msg, status = rend.parse_response(toks)
        out.append(
            {
                "text": extract_visible_text(msg),
                "assistant_content": extract_native_content(msg),
                "prompt_ids": prompt_ids,
                "prompt_tokens": len(prompt_ids),
                "gen_tokens": toks,
                "gen_logprobs": lps,
                "generated_tokens": len(toks),
                "clean": bool(status.is_clean),
            }
        )
    return out


def _load_jsonl_cache(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.exists():
        return {}
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cache[(row["root"], int(row.get("order", 0)))] = row
    return cache


def eval_panel(
    rend: Any,
    sampler: Any,
    panel: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    arm_name: str,
    orders: tuple[int, ...] = (0, 1),
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate an arm on all (root, order) presentations with resumable JSONL caching."""
    cached = _load_jsonl_cache(cache_path) if cache_path is not None else {}
    jobs: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for pub, gld in panel:
        item_orders = (0,) if pub["family"] == "formal_series" else orders
        for order in item_orders:
            if (pub["id"], order) not in cached:
                jobs.append((pub, gld, order))

    def _run_job(job: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
        pub, gld, order = job
        prompt_text, perm = render_prompt(pub, order=order)
        res = sample_one(rend, sampler, prompt_text, cap=cap, effort=effort, temperature=0.0, seed=0)[0]
        grade = grade_response(pub, gld, perm, res["text"], clean=res["clean"])
        return {
            "arm": arm_name,
            "root": pub["id"],
            "family": pub["family"],
            "regime": gld.get("regime"),
            "order": order,
            "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            "prompt_tokens": res["prompt_tokens"],
            "generated_tokens": res["generated_tokens"],
            "clean": res["clean"],
            **grade,
        }

    if jobs:
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_run_job, jobs), 1):
                cached[(row["root"], int(row["order"]))] = row
                if cache_path is not None:
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 12 == 0 or done_n == len(jobs):
                    print(f"  [{arm_name}] eval {done_n}/{len(jobs)}", flush=True)

    ordered: list[dict[str, Any]] = []
    for pub, _ in panel:
        item_orders = (0,) if pub["family"] == "formal_series" else orders
        for order in item_orders:
            ordered.append(cached[(pub["id"], order)])
    return ordered


def distill_native_opsd(
    rend: Any,
    teacher_sampler: Any,
    selected_roots: list[tuple[dict[str, Any], dict[str, Any]]],
    retention_roots: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Harvest zero-leakage, exact-oracle-verified native ``tml_v0`` traces.

    Uses a two-tier leak-free protocol:
    - Tier 1 (unprivileged): sample directly from ``student_prompt`` with ZERO oracle hints
      at compact ``effort=0.10``; keep authentic ``thinking`` + single-line ``ANSWER: ...``.
    - Tier 2 (visible-to-thinking Clean OPSD): for roots unsolved or >1600 tok in Tier 1,
      ask the teacher (``effort=0.05``) to write a self-contained first-principles derivation
      in its visible response, strip ``ANSWER: ...``, pass it through the strict zero-leakage
      regex filter, and pack into native ``[thinking, text="ANSWER: ..."]``.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[tuple[str, int, str], dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[(r["root"], int(r["order"]), r["role"])] = r

    # Generate 2 orders for primary mined roots, 1 order for retention anchors.
    jobs: list[tuple[dict[str, Any], dict[str, Any], int, str]] = []
    for pub, gld in selected_roots:
        for order in (0, 1):
            if (pub["id"], order, "mined") not in cached:
                jobs.append((pub, gld, order, "mined"))
    for pub, gld in retention_roots:
        if (pub["id"], 0, "retention") not in cached:
            jobs.append((pub, gld, 0, "retention"))

    hard_two_step = {"correlated_evidence", "synergy_mining"}

    def _est_tokens(text: str) -> int:
        tok = getattr(rend, "tokenizer", None)
        if tok is not None and hasattr(tok, "encode"):
            return len(tok.encode(text, add_special_tokens=False))
        return max(1, len(text) // 3)

    def _distill_one(job: tuple[dict[str, Any], dict[str, Any], int, str]) -> dict[str, Any]:
        pub, gld, order, role = job
        s_prompt, t_prompt, perm = build_opsd_teacher_prompt(pub, gld, order=order)
        target_str = expected_answer_line(pub, gld, perm)
        candidates: list[dict[str, Any]] = []

        # Tier 1: Pure unprivileged native rollout (skip families with ~0% unprivileged pass rate).
        if pub["family"] not in hard_two_step:
            for u_idx, (u_eff, u_temp) in enumerate(((0.10, 0.25), (effort, 0.35))):
                res = sample_one(
                    rend,
                    teacher_sampler,
                    s_prompt,
                    cap=cap,
                    effort=u_eff,
                    temperature=u_temp,
                    seed=700 + 31 * order + u_idx,
                )[0]
                grade = grade_response(pub, gld, perm, res["text"], clean=res["clean"])
                th = "\n".join(
                    b.get("thinking", "")
                    for b in res["assistant_content"]
                    if isinstance(b, dict) and b.get("type") == "thinking"
                ).strip()
                clean_turn = build_clean_native_turn(th, target_str, min_thinking_chars=60)
                if clean_turn is not None and grade["correct"] and res["clean"]:
                    cand = {
                        "tier": "unprivileged",
                        "clean": True,
                        "correct": True,
                        "generated_tokens": _est_tokens(th) + 8,
                        "assistant_content": clean_turn,
                    }
                    candidates.append(cand)
                    if cand["generated_tokens"] <= 1600:
                        break
                # Retention anchors solved on attempt 1 don't need attempt 2.
                if role == "retention" and candidates:
                    break

        # Tier 2: Visible-to-Thinking Clean OPSD if no compact (<1600 tok) Tier-1 trace exists.
        has_compact_t1 = any(c["generated_tokens"] <= 1600 for c in candidates)
        if not has_compact_t1:
            for attempt, temp in enumerate((0.25, 0.55)):
                res = sample_one(
                    rend,
                    teacher_sampler,
                    t_prompt,
                    cap=cap,
                    effort=0.05,
                    temperature=temp,
                    seed=1000 + 37 * order + attempt,
                )[0]
                grade = grade_response(pub, gld, perm, res["text"], clean=res["clean"])
                deriv = strip_final_answer_line(res["text"])
                clean_turn = build_clean_native_turn(deriv, target_str, min_thinking_chars=120)
                if clean_turn is not None and grade["correct"] and res["clean"]:
                    cand = {
                        "tier": "clean_opsd_vis2think",
                        "clean": True,
                        "correct": True,
                        "generated_tokens": _est_tokens(deriv) + 8,
                        "assistant_content": clean_turn,
                    }
                    candidates.append(cand)
                    if cand["generated_tokens"] <= 1500:
                        break

        best = select_best_native_trace(candidates, max_preferred_tokens=1800)
        return {
            "root": pub["id"],
            "family": pub["family"],
            "regime": gld.get("regime"),
            "order": order,
            "role": role,
            "tier": best["tier"] if best else None,
            "verified": best is not None,
            "leak_checked": True,
            "student_prompt": s_prompt,
            "assistant_content": best["assistant_content"] if best else None,
            "generated_tokens": best["generated_tokens"] if best else None,
            "attempts": len(candidates),
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_distill_one, jobs), 1):
                cached[(row["root"], int(row["order"]), row["role"])] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 12 == 0 or done_n == len(jobs):
                    print(f"  [opsd-clean-distill] {done_n}/{len(jobs)}", flush=True)

    return [r for r in cached.values() if r["verified"]]


def harvest_authentic_native_traces(
    rend: Any,
    sampler: Any,
    selected_roots: list[tuple[dict[str, Any], dict[str, Any]]],
    retention_roots: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Pure authentic unprivileged Best-of-N native thinking harvester (STaR + LCD-12).

    NEVER uses oracle hints or visible-prose-in-thinking transplants (which degrade
    Inkling's internal stopping calibration). Samples diverse rollouts (seed=None)
    directly from ``student_prompt`` at low effort (0.10) with fallback to 0.20,
    retaining the shortest exact-verified authentic ``[thinking, text]`` trajectory.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[tuple[str, int, str], dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[(r["root"], int(r["order"]), r["role"])] = r

    jobs: list[tuple[dict[str, Any], dict[str, Any], int, str]] = []
    for pub, gld in selected_roots:
        for order in (0, 1):
            if (pub["id"], order, "mined") not in cached:
                jobs.append((pub, gld, order, "mined"))
    for pub, gld in retention_roots:
        if (pub["id"], 0, "retention") not in cached:
            jobs.append((pub, gld, 0, "retention"))

    def _harvest_one(job: tuple[dict[str, Any], dict[str, Any], int, str]) -> dict[str, Any]:
        pub, gld, order, role = job
        s_prompt, perm = render_prompt(pub, order=order)
        target_str = expected_answer_line(pub, gld, perm)
        candidates: list[dict[str, Any]] = []

        # Attempt 1: crisp low-effort Best-of-N (authentic internal stopping compression).
        schedule = ((0.15, 0.50, 2),) if role == "retention" else ((0.10, 0.65, 4), (effort, 0.70, 4))
        total_draws = 0
        for s_eff, s_temp, n_draw in schedule:
            # Skip redundant second pass on families where effort=0.10 already yielded a compact hit
            # or on correlated_evidence after testing 4 unprivileged draws cleanly.
            if candidates:
                break
            if total_draws > 0 and pub["family"] == "correlated_evidence":
                break
            draws = sample_one(
                rend,
                sampler,
                s_prompt,
                cap=cap,
                effort=s_eff,
                temperature=s_temp,
                seed=None,
                num_samples=n_draw,
            )
            total_draws += len(draws)
            for res in draws:
                if not res["clean"]:
                    continue
                grade = grade_response(pub, gld, perm, res["text"], clean=True)
                if not grade["correct"]:
                    continue
                th = "\n".join(
                    b.get("thinking", "")
                    for b in res["assistant_content"]
                    if isinstance(b, dict) and b.get("type") == "thinking"
                ).strip()
                if len(th) < 40:
                    continue
                # Preserve verbatim authentic thinking; prefer verbatim single-line ANSWER: X.
                vis_raw = res["text"].strip()
                is_exact_single = vis_raw == target_str
                turn = (
                    res["assistant_content"]
                    if is_exact_single
                    else [{"type": "thinking", "thinking": th}, {"type": "text", "text": target_str}]
                )
                candidates.append(
                    {
                        "tier": f"authentic_unpriv_e{s_eff}",
                        "exact_single_verbatim": is_exact_single,
                        "clean": True,
                        "correct": True,
                        "generated_tokens": res["generated_tokens"],
                        "assistant_content": turn,
                    }
                )

        best: dict[str, Any] | None = None
        if candidates:
            # Prefer verbatim single-line authentic traces; pick shortest (LCD-12 stopping).
            verbatim = [c for c in candidates if c["exact_single_verbatim"]]
            pool = verbatim if verbatim else candidates
            best = min(pool, key=lambda c: int(c["generated_tokens"]))

        return {
            "root": pub["id"],
            "family": pub["family"],
            "regime": gld.get("regime"),
            "order": order,
            "role": role,
            "tier": best["tier"] if best else None,
            "verified": best is not None,
            "leak_checked": True,
            "student_prompt": s_prompt,
            "assistant_content": best["assistant_content"] if best else None,
            "generated_tokens": best["generated_tokens"] if best else None,
            "draws": total_draws,
            "verified_hits": len(candidates),
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_n, row in enumerate(pool.map(_harvest_one, jobs), 1):
                cached[(row["root"], int(row["order"]), row["role"])] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_n % 12 == 0 or done_n == len(jobs):
                    print(f"  [authentic-star] {done_n}/{len(jobs)}", flush=True)

    return [r for r in cached.values() if r["verified"]]


def build_sft_datums(
    rend: Any,
    verified_examples: list[dict[str, Any]],
    *,
    effort: float = EFFORT,
    max_length: int = 8192,
) -> tuple[list[Any], dict[str, int]]:
    """Build native tml_v0 supervised datums preserving Inkling's thinking channel."""
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    datums: list[Any] = []
    tot_tokens = 0
    supervised_tokens = 0
    for ex in verified_examples:
        turns = [
            {"role": "user", "content": ex["student_prompt"]},
            {"role": "assistant", "content": ex["assistant_content"]},
        ]
        model_input, weights = rend.build_supervised_example(
            turns, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=effort
        )
        if not weights.any() or model_input.length > max_length:
            continue
        # Length-normalize weights per presentation so short retention anchors and long
        # reasoning traces contribute balanced gradient mass without suppressing thinking!
        w_sum = float(weights.sum())
        if w_sum > 0:
            weights = weights * (600.0 / w_sum)
        datums.append(datum_from_model_input_weights(model_input, weights, max_length=max_length))
        tot_tokens += int(model_input.length)
        supervised_tokens += round(w_sum)
    return datums, {"examples": len(datums), "total_tokens": tot_tokens, "raw_supervised_tokens": supervised_tokens}


def build_rlvr_datum(
    prompt_ids: list[int],
    gen_tokens: list[int],
    gen_logprobs: list[float],
    advantage: float,
) -> Any:
    """Build exact Tinker RLVR datum compatible with cispo / gspo / importance_sampling."""
    import tinker

    full = prompt_ids + gen_tokens
    n_prompt = len(prompt_ids)
    target = full[1:]
    lp = [0.0] * (n_prompt - 1) + list(gen_logprobs)
    adv = [0.0] * (n_prompt - 1) + [float(advantage)] * len(gen_tokens)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target, dtype="int64", shape=[len(target)]),
            "logprobs": tinker.TensorData(data=lp, dtype="float32", shape=[len(lp)]),
            "advantages": tinker.TensorData(data=adv, dtype="float32", shape=[len(adv)]),
        },
    )


def rlvr_reward(grade: dict[str, Any], generated_tokens: int) -> float:
    """Exact verifiable reward with precision-preserving stopping shaping (LCD-12)."""
    if not grade["truncated"] and grade["correct"]:
        # Strong positive reward for exactness; gentle preference for <= 1200 tokens.
        over = max(0.0, (generated_tokens - 1200.0) / 2896.0)
        return 1.0 - 0.25 * over
    if grade["truncated"]:
        return -0.6
    # Wrong completed answer: penalize by regret + base error penalty.
    reg = float(Fraction(grade["regret"])) if grade.get("regret") is not None else 0.5
    return -0.25 - 0.5 * min(1.0, reg)


def run_rlvr_stage(
    rend: Any,
    trainer: Any,
    hard_items: list[tuple[dict[str, Any], dict[str, Any]]],
    anchor_datums: list[Any],
    *,
    loss_fn: str = "cispo",
    rounds: int = 6,
    prompts_per_round: int = 8,
    group_size: int = 4,
    lr: float = 2.0e-5,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 8,
) -> dict[str, Any]:
    """Run live non-cloned on-policy RLVR (CISPO/GSPO) with exact oracle rewards and retention anchoring."""
    import tinker

    rng = random.Random(20261210)
    pool_items = list(hard_items)
    rng.shuffle(pool_items)
    history: list[dict[str, Any]] = []
    cursor = 0
    total_rollouts = 0
    total_rl_steps = 0

    for rnd in range(rounds):
        batch_items = [
            pool_items[(cursor + k) % len(pool_items)] for k in range(min(prompts_per_round, len(pool_items)))
        ]
        cursor += len(batch_items)
        sampler = trainer.save_weights_and_get_sampling_client().result(timeout=300)

        def _sample_group(
            item: tuple[dict[str, Any], dict[str, Any]],
            seed_offset: int,
            *,
            cur_rnd: int = rnd,
            cur_sampler: Any = sampler,
        ) -> tuple[list[Any], list[float], int, list[int]]:
            pub, gld = item
            order = (cur_rnd + seed_offset) % 2
            prompt_text, perm = render_prompt(pub, order=order)
            samples = sample_one(
                rend,
                cur_sampler,
                prompt_text,
                cap=cap,
                effort=effort,
                temperature=0.75,
                seed=None,
                num_samples=group_size,
            )
            rewards: list[float] = []
            gen_lens: list[int] = []
            valid_rollouts: list[tuple[dict[str, Any], float]] = []
            corr = 0
            for s in samples:
                grade = grade_response(pub, gld, perm, s["text"], clean=s["clean"])
                r = rlvr_reward(grade, s["generated_tokens"])
                rewards.append(r)
                gen_lens.append(int(s["generated_tokens"]))
                corr += int(grade["correct"])
                if len(s["gen_logprobs"]) == len(s["gen_tokens"]) and len(s["gen_tokens"]) > 0:
                    valid_rollouts.append((s, r))
            if len(valid_rollouts) < 2:
                return [], rewards, corr, gen_lens
            mean_r = sum(r for _, r in valid_rollouts) / len(valid_rollouts)
            var_r = sum((r - mean_r) ** 2 for _, r in valid_rollouts) / len(valid_rollouts)
            std_r = math.sqrt(var_r)
            if std_r < 0.01:
                # Constant or near-constant reward group contributes zero useful gradient.
                return [], rewards, corr, gen_lens
            denom = max(std_r, 0.15)
            group_datums = [
                build_rlvr_datum(
                    s["prompt_ids"],
                    s["gen_tokens"],
                    s["gen_logprobs"],
                    max(-2.5, min(2.5, (r - mean_r) / denom)),
                )
                for s, r in valid_rollouts
            ]
            return group_datums, rewards, corr, gen_lens

        rl_datums: list[Any] = []
        rnd_rewards: list[float] = []
        rnd_lens: list[int] = []
        rnd_corr = 0
        active_groups = 0
        with ThreadPoolExecutor(max_workers=min(workers, len(batch_items))) as pool:
            futs = [pool.submit(_sample_group, item, idx) for idx, item in enumerate(batch_items)]
            for fut in futs:
                gd, rews, corr, glens = fut.result()
                if gd:
                    active_groups += 1
                rl_datums.extend(gd)
                rnd_rewards.extend(rews)
                rnd_lens.extend(glens)
                rnd_corr += corr
        total_rollouts += len(rnd_rewards)

        step_metrics: dict[str, Any] = {}
        if rl_datums:
            fb = trainer.forward_backward(rl_datums, loss_fn=loss_fn)
            opt = trainer.optim_step(tinker.AdamParams(learning_rate=lr, grad_clip_norm=1.0))
            fb_res = fb.result(timeout=600)
            opt.result(timeout=600)
            step_metrics = dict(getattr(fb_res, "metrics", {}) or {})
            total_rl_steps += 1
            # Interleave 1 conservative authentic retention anchor step to prevent drift.
            if anchor_datums:
                anch_batch = rng.sample(anchor_datums, k=min(4, len(anchor_datums)))
                afb = trainer.forward_backward(anch_batch, loss_fn="cross_entropy")
                aopt = trainer.optim_step(tinker.AdamParams(learning_rate=lr * 0.4, grad_clip_norm=1.0))
                afb.result(timeout=600)
                aopt.result(timeout=600)

        mean_tok = (sum(rnd_lens) / len(rnd_lens)) if rnd_lens else 0.0
        entry = {
            "round": rnd + 1,
            "prompts": len(batch_items),
            "active_groups": active_groups,
            "rollouts": len(rnd_rewards),
            "correct_rollouts": rnd_corr,
            "mean_gen_tokens": round(mean_tok, 1),
            "mean_reward": (sum(rnd_rewards) / len(rnd_rewards)) if rnd_rewards else 0.0,
            "nonconstant_rl_datums": len(rl_datums),
            "updated": bool(rl_datums),
            "metrics": step_metrics,
        }
        history.append(entry)
        print(
            f"  [rlvr:{loss_fn}] round {rnd + 1}/{rounds}: corr={rnd_corr}/{len(rnd_rewards)} "
            f"active={active_groups}/{len(batch_items)} tok={mean_tok:.0f} "
            f"mean_r={entry['mean_reward']:.3f} datums={len(rl_datums)}",
            flush=True,
        )

    return {
        "loss_fn": loss_fn,
        "rounds": rounds,
        "total_rollouts": total_rollouts,
        "total_rl_steps": total_rl_steps,
        "history": history,
    }


def select_dev_winner(
    incumbent_dev: dict[str, Any],
    incumbent_ret: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Pre-registered development selection rule enforcing retention guardrails."""
    inc_alg = incumbent_ret["by_family"].get("formal_series", {}).get("correct", 0)
    inc_res = incumbent_ret["by_family"].get("bf02_resource", {}).get("correct", 0)
    inc_art = incumbent_ret["by_family"].get("bf02_artifact", {}).get("correct", 0)

    ranked: list[tuple[tuple[Any, ...], str, dict[str, Any]]] = []
    for name, bundle in candidates.items():
        dev = bundle["dev"]
        bf02 = bundle["bf02_dev_acq"]
        ret = bundle["retention"]
        alg_c = ret["by_family"].get("formal_series", {}).get("correct", 0)
        res_c = ret["by_family"].get("bf02_resource", {}).get("correct", 0)
        art_c = ret["by_family"].get("bf02_artifact", {}).get("correct", 0)
        ret_ok = (alg_c >= inc_alg - 1) and ((res_c + art_c) >= (inc_res + inc_art) - 1)
        beats_inc = dev["both_orders_correct"] > incumbent_dev["both_orders_correct"] or (
            dev["both_orders_correct"] == incumbent_dev["both_orders_correct"]
            and dev["correct"] > incumbent_dev["correct"]
        )
        key = (
            int(ret_ok),
            int(beats_inc),
            int(dev["both_orders_correct"]),
            int(dev["correct"]),
            int(bf02["correct"]),
            float(dev["exact_per_1k_comp_tokens"]),
        )
        ranked.append(
            (
                key,
                name,
                {
                    "retention_guard_passed": ret_ok,
                    "beats_incumbent_dev": beats_inc,
                    "dev_both_orders": dev["both_orders_correct"],
                    "dev_correct": dev["correct"],
                    "bf02_dev_acq_correct": bf02["correct"],
                    "retention_algebra_correct": alg_c,
                    "retention_bf02_correct": res_c + art_c,
                },
            )
        )
    ranked.sort(key=lambda item: item[0], reverse=True)
    winner_name = ranked[0][1]
    return {
        "selected_arm": winner_name,
        "candidates": {name: meta for _, name, meta in ranked},
    }


def run_full_campaign(
    pack_dir: Path,
    work_dir: Path,
    receipts_dir: Path,
    *,
    key_file: Path | None = None,
    fresh_ood_pack: Path | None = None,
    distill_mode: str = "authentic_star",
    mine_budget: int = 48,
    sft_epochs: int = 2,
    sft_lr: float = 2e-5,
    rlvr_rounds: int = 6,
    rlvr_loss: str = "cispo",
    rlvr_lr: float = 2e-5,
    workers: int = 8,
    try_export_hf: bool = False,
    stop_after: str = "all",
) -> dict[str, Any]:
    """Execute the end-to-end GoblinBench v3 + Data Ogre training & confirmation campaign."""
    import tinker

    load_tinker_key(key_file)
    work_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    dev_panel = load_panel(pack_dir, "dev")
    ood_panel = load_panel(pack_dir, "ood")
    train_panel = load_panel(pack_dir, "train")
    bf02_dev_acq = load_panel(pack_dir, "bf02_dev_acq")
    bf02_ood_acq = load_panel(pack_dir, "bf02_ood_acq")
    bf02_train_acq = load_panel(pack_dir, "bf02_train_acq")
    ret_eval = load_panel(pack_dir, "retention_eval")
    ret_train = load_panel(pack_dir, "retention_train")
    fresh_ood_panel = load_panel(fresh_ood_pack, "ood") if fresh_ood_pack is not None else None

    is_star = distill_mode == "authentic_star"
    stage1_arm = "data_ogre_authentic_star" if is_star else "data_ogre_opsd"
    stage2_arm = "data_ogre_star_rlvr" if is_star else "data_ogre_opsd_rlvr"
    pfx = "r2_" if is_star else ""

    rend = get_renderer()
    campaign_summary: dict[str, Any] = {
        "model": MODEL,
        "parent_data_ogre_state": DATA_OGRE_STATE,
        "distill_mode": distill_mode,
        "effort": EFFORT,
        "cap": DEFAULT_CAP,
        "paid_spend_usd": 0.0,
        "pack_manifest": json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8")),
    }
    if fresh_ood_pack is not None:
        campaign_summary["fresh_ood_manifest"] = json.loads(
            (fresh_ood_pack / "manifest.json").read_text(encoding="utf-8")
        )

    with tinker.ServiceClient() as svc:
        print("=== PHASE A: Baselines (Vanilla & Incumbent Data Ogre) ===", flush=True)
        vanilla_sampler = svc.create_sampling_client(base_model=MODEL).result(timeout=180)
        ogre_trainer = svc.create_training_client_from_state(DATA_OGRE_STATE, base_model=MODEL).result(timeout=300)
        ogre_sampler = ogre_trainer.save_weights_and_get_sampling_client().result(timeout=300)

        inc_drift = probe_logprob_drift(ogre_sampler)
        print(f"Incumbent Data Ogre 33-token verify: max_abs_diff={inc_drift['max_abs_diff']:.3e}", flush=True)
        if inc_drift["max_abs_diff"] is None or inc_drift["max_abs_diff"] > 1e-6:
            raise AssertionError(f"Incumbent Data Ogre restore failed logprob verification: {inc_drift}")
        van_drift = probe_logprob_drift(vanilla_sampler)

        van_dev = eval_panel(
            rend,
            vanilla_sampler,
            dev_panel,
            arm_name="vanilla",
            workers=workers,
            cache_path=work_dir / "vanilla_dev.jsonl",
        )
        van_bf02_dev = eval_panel(
            rend,
            vanilla_sampler,
            bf02_dev_acq,
            arm_name="vanilla",
            workers=workers,
            cache_path=work_dir / "vanilla_bf02_dev.jsonl",
        )
        van_ret = eval_panel(
            rend,
            vanilla_sampler,
            ret_eval,
            arm_name="vanilla",
            workers=workers,
            cache_path=work_dir / "vanilla_ret.jsonl",
        )

        ogre_dev = eval_panel(
            rend,
            ogre_sampler,
            dev_panel,
            arm_name="data_ogre_incumbent",
            workers=workers,
            cache_path=work_dir / "ogre_dev.jsonl",
        )
        ogre_bf02_dev = eval_panel(
            rend,
            ogre_sampler,
            bf02_dev_acq,
            arm_name="data_ogre_incumbent",
            workers=workers,
            cache_path=work_dir / "ogre_bf02_dev.jsonl",
        )
        ogre_ret = eval_panel(
            rend,
            ogre_sampler,
            ret_eval,
            arm_name="data_ogre_incumbent",
            workers=workers,
            cache_path=work_dir / "ogre_ret.jsonl",
        )

        if stop_after == "baselines":
            base_out = {
                "wall_seconds": round(time.perf_counter() - t_start, 2),
                "logprob_drift_33tok": {"vanilla": van_drift, "data_ogre_incumbent": inc_drift},
                "vanilla": {
                    "dev": summarize_arm(van_dev),
                    "bf02_dev_acq": summarize_arm(van_bf02_dev),
                    "retention": summarize_arm(van_ret),
                },
                "data_ogre_incumbent": {
                    "dev": summarize_arm(ogre_dev),
                    "bf02_dev_acq": summarize_arm(ogre_bf02_dev),
                    "retention": summarize_arm(ogre_ret),
                },
            }
            (receipts_dir / "baseline_dev_receipt.json").write_text(
                json.dumps(base_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            return base_out

        print("=== PHASE B: Active Greedy Failure Mining on Disjoint Train Split ===", flush=True)
        train_probe_pool = train_panel + bf02_train_acq
        probe_rows = eval_panel(
            rend,
            ogre_sampler,
            train_probe_pool,
            arm_name="data_ogre_train_probe",
            orders=(0,),
            workers=workers,
            cache_path=work_dir / "train_probe.jsonl",
        )
        pub_by_id = {p["id"]: p for p, _ in train_probe_pool}
        gold_by_id = {g["id"]: g for _, g in train_probe_pool}
        mined_records = greedy_mine_roots(probe_rows, gold_by_id, budget=mine_budget, min_per_family=4)
        mined_pairs = [(pub_by_id[m["root"]], gold_by_id[m["root"]]) for m in mined_records]
        print(
            f"Mined {len(mined_pairs)} high-VOI/failure roots from {len(train_probe_pool)} disjoint train roots.",
            flush=True,
        )

        if is_star:
            print("=== PHASE B2: Pure Authentic Unprivileged Best-of-N Harvesting (STaR + LCD-12) ===", flush=True)
            verified_traces = harvest_authentic_native_traces(
                rend,
                ogre_sampler,
                mined_pairs,
                ret_train,
                workers=workers,
                cache_path=work_dir / "authentic_star_traces.jsonl",
            )
        else:
            print("=== PHASE B2: Zero-Leakage Two-Tier Native OPSD Distillation ===", flush=True)
            verified_traces = distill_native_opsd(
                rend,
                ogre_sampler,
                mined_pairs,
                ret_train,
                workers=workers,
                cache_path=work_dir / "opsd_clean_traces_v2.jsonl",
            )
        mined_traces = [t for t in verified_traces if t["role"] == "mined"]
        anchor_traces = [t for t in verified_traces if t["role"] == "retention"]
        tier_counts: dict[str, int] = {}
        fam_distilled: dict[str, int] = {}
        for t in verified_traces:
            tk = str(t.get("tier") or "unknown")
            tier_counts[tk] = tier_counts.get(tk, 0) + 1
            fam_distilled[t["family"]] = fam_distilled.get(t["family"], 0) + 1
        print(
            f"Harvested {len(mined_traces)} mined + {len(anchor_traces)} retention verified traces "
            f"(tiers={tier_counts}, by_fam={fam_distilled}).",
            flush=True,
        )

        if stop_after == "distill":
            dist_out = {
                "wall_seconds": round(time.perf_counter() - t_start, 2),
                "distill_mode": distill_mode,
                "train_probe_summary": summarize_arm(probe_rows),
                "mined_roots_count": len(mined_records),
                "mined_roots": mined_records,
                "distilled_mined_traces": len(mined_traces),
                "distilled_anchor_traces": len(anchor_traces),
                "distilled_tier_counts": tier_counts,
                "distilled_by_family": fam_distilled,
            }
            (receipts_dir / "mining_distill_receipt.json").write_text(
                json.dumps(dist_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            return dist_out

        print(f"=== PHASE C: Stage 1 Tinker Training ({stage1_arm} Native SFT + Retention Anchors) ===", flush=True)
        all_train_examples = mined_traces + anchor_traces
        sft_datums, sft_stats = build_sft_datums(rend, all_train_examples, effort=EFFORT)
        anchor_datums, _ = build_sft_datums(rend, anchor_traces, effort=EFFORT)

        rng = random.Random(20261210)
        sft_steps = 0
        sft_losses: list[dict[str, Any]] = []
        batch_size = 8
        total_est_steps = max(1, sft_epochs * math.ceil(len(sft_datums) / batch_size))
        for epoch in range(sft_epochs):
            epoch_data = list(sft_datums)
            rng.shuffle(epoch_data)
            for i in range(0, len(epoch_data), batch_size):
                batch = epoch_data[i : i + batch_size]
                frac = sft_steps / max(1, total_est_steps - 1) if total_est_steps > 1 else 1.0
                cur_lr = sft_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                fb = ogre_trainer.forward_backward(batch, loss_fn="cross_entropy")
                opt = ogre_trainer.optim_step(tinker.AdamParams(learning_rate=cur_lr, grad_clip_norm=1.0))
                fb_res = fb.result(timeout=600)
                opt.result(timeout=600)
                sft_steps += 1
                m = dict(getattr(fb_res, "metrics", {}) or {})
                sft_losses.append({"epoch": epoch + 1, "step": sft_steps, "lr": round(cur_lr, 8), "metrics": m})
                loss_val = m.get("loss:sum", m.get("loss"))
                loss_str = f"{loss_val:.4f}" if isinstance(loss_val, (int, float)) else str(m)
                print(
                    f"  [stage1:{stage1_arm}] epoch {epoch + 1}/{sft_epochs} step {sft_steps}/{total_est_steps} "
                    f"lr={cur_lr:.2e} batch={len(batch)} loss={loss_str}",
                    flush=True,
                )

        stage1_sampler = ogre_trainer.save_weights_and_get_sampling_client().result(timeout=300)
        stage1_drift = probe_logprob_drift(stage1_sampler)
        print(
            f"Stage 1 ({stage1_arm}) 33-tok drift: mean={stage1_drift['mean_abs_diff']:.4f}, "
            f"max={stage1_drift['max_abs_diff']:.4f}",
            flush=True,
        )

        s1_dev = eval_panel(
            rend,
            stage1_sampler,
            dev_panel,
            arm_name=stage1_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}stage1_dev.jsonl",
        )
        s1_bf02_dev = eval_panel(
            rend,
            stage1_sampler,
            bf02_dev_acq,
            arm_name=stage1_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}stage1_bf02_dev.jsonl",
        )
        s1_ret = eval_panel(
            rend,
            stage1_sampler,
            ret_eval,
            arm_name=stage1_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}stage1_ret.jsonl",
        )

        print(
            f"=== PHASE D: Stage 2 Tinker Training (Live On-Policy RLVR `{rlvr_loss}` + Retention Anchoring) ===",
            flush=True,
        )
        # Active-variance stratified pool: prioritize families with active pass/fail or stopping variance
        # (bf02_acquisition, voi_acquisition, synergy_mining, loop_budget, mech_gate, molt_memory).
        by_fam_hard: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        # Include failing train roots first from full 168-root probe pool across target families.
        for row in sorted(probe_rows, key=lambda r: (int(r["correct"]), -int(r["generated_tokens"]), r["root"])):
            fam = row["family"]
            if fam == "correlated_evidence":
                continue  # 0/24 unprivileged pass rate -> zero RLVR group variance at cap=4096
            pair = (pub_by_id[row["root"]], gold_by_id[row["root"]])
            by_fam_hard.setdefault(fam, []).append(pair)
        rl_quotas = {
            "bf02_acquisition": 8,
            "voi_acquisition": 8,
            "synergy_mining": 8,
            "loop_budget": 4,
            "mech_gate": 2,
            "molt_memory": 2,
        }
        hard_for_rl: list[tuple[dict[str, Any], dict[str, Any]]] = []
        # Interleave round-robin so every RLVR round samples across ALL active families.
        max_q = max(rl_quotas.values())
        for slot in range(max_q):
            for fk, quota in rl_quotas.items():
                if slot < quota and slot < len(by_fam_hard.get(fk, [])):
                    hard_for_rl.append(by_fam_hard[fk][slot])

        rlvr_receipt = run_rlvr_stage(
            rend,
            ogre_trainer,
            hard_for_rl,
            anchor_datums,
            loss_fn=rlvr_loss,
            rounds=rlvr_rounds,
            prompts_per_round=8,
            group_size=4,
            lr=rlvr_lr,
            workers=workers,
        )
        stage2_sampler = ogre_trainer.save_weights_and_get_sampling_client().result(timeout=300)
        stage2_drift = probe_logprob_drift(stage2_sampler)
        print(
            f"Stage 2 ({stage2_arm}) 33-tok drift: mean={stage2_drift['mean_abs_diff']:.4f}, "
            f"max={stage2_drift['max_abs_diff']:.4f}",
            flush=True,
        )

        s2_dev = eval_panel(
            rend,
            stage2_sampler,
            dev_panel,
            arm_name=stage2_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}stage2_dev.jsonl",
        )
        s2_bf02_dev = eval_panel(
            rend,
            stage2_sampler,
            bf02_dev_acq,
            arm_name=stage2_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}stage2_bf02_dev.jsonl",
        )
        s2_ret = eval_panel(
            rend,
            stage2_sampler,
            ret_eval,
            arm_name=stage2_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}stage2_ret.jsonl",
        )

        print("=== PHASE E: Freeze Dev Winner & Open Sealed OOD Confirmation ===", flush=True)
        dev_summaries = {
            "vanilla": {
                "dev": summarize_arm(van_dev),
                "bf02_dev_acq": summarize_arm(van_bf02_dev),
                "retention": summarize_arm(van_ret),
            },
            "data_ogre_incumbent": {
                "dev": summarize_arm(ogre_dev),
                "bf02_dev_acq": summarize_arm(ogre_bf02_dev),
                "retention": summarize_arm(ogre_ret),
            },
            stage1_arm: {
                "dev": summarize_arm(s1_dev),
                "bf02_dev_acq": summarize_arm(s1_bf02_dev),
                "retention": summarize_arm(s1_ret),
            },
            stage2_arm: {
                "dev": summarize_arm(s2_dev),
                "bf02_dev_acq": summarize_arm(s2_bf02_dev),
                "retention": summarize_arm(s2_ret),
            },
        }
        selection = select_dev_winner(
            dev_summaries["data_ogre_incumbent"]["dev"],
            dev_summaries["data_ogre_incumbent"]["retention"],
            {
                stage1_arm: dev_summaries[stage1_arm],
                stage2_arm: dev_summaries[stage2_arm],
            },
        )
        winner_arm = selection["selected_arm"]
        (receipts_dir / "dev_selection_receipt.json").write_text(
            json.dumps({"selection": selection, "dev_summaries": dev_summaries}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"FROZEN DEV WINNER: {winner_arm} (selection saved before OOD evaluation)", flush=True)

        winner_sampler = stage1_sampler if winner_arm == stage1_arm else stage2_sampler

        van_ood = eval_panel(
            rend,
            vanilla_sampler,
            ood_panel,
            arm_name="vanilla",
            workers=workers,
            cache_path=work_dir / "vanilla_ood.jsonl",
        )
        van_bf02_ood = eval_panel(
            rend,
            vanilla_sampler,
            bf02_ood_acq,
            arm_name="vanilla",
            workers=workers,
            cache_path=work_dir / "vanilla_bf02_ood.jsonl",
        )

        ogre_ood = eval_panel(
            rend,
            ogre_sampler,
            ood_panel,
            arm_name="data_ogre_incumbent",
            workers=workers,
            cache_path=work_dir / "ogre_ood.jsonl",
        )
        ogre_bf02_ood = eval_panel(
            rend,
            ogre_sampler,
            bf02_ood_acq,
            arm_name="data_ogre_incumbent",
            workers=workers,
            cache_path=work_dir / "ogre_bf02_ood.jsonl",
        )

        win_ood = eval_panel(
            rend,
            winner_sampler,
            ood_panel,
            arm_name=winner_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}{winner_arm}_ood.jsonl",
        )
        win_bf02_ood = eval_panel(
            rend,
            winner_sampler,
            bf02_ood_acq,
            arm_name=winner_arm,
            workers=workers,
            cache_path=work_dir / f"{pfx}{winner_arm}_bf02_ood.jsonl",
        )

        van_fresh: list[dict[str, Any]] = []
        ogre_fresh: list[dict[str, Any]] = []
        win_fresh: list[dict[str, Any]] = []
        if fresh_ood_panel is not None:
            print("=== PHASE E2: Untouched Fresh Sealed OOD Confirmation (seed=20261211) ===", flush=True)
            van_fresh = eval_panel(
                rend,
                vanilla_sampler,
                fresh_ood_panel,
                arm_name="vanilla",
                workers=workers,
                cache_path=work_dir / "vanilla_fresh_ood.jsonl",
            )
            ogre_fresh = eval_panel(
                rend,
                ogre_sampler,
                fresh_ood_panel,
                arm_name="data_ogre_incumbent",
                workers=workers,
                cache_path=work_dir / "ogre_fresh_ood.jsonl",
            )
            win_fresh = eval_panel(
                rend,
                winner_sampler,
                fresh_ood_panel,
                arm_name=winner_arm,
                workers=workers,
                cache_path=work_dir / f"{pfx}{winner_arm}_fresh_ood.jsonl",
            )

        export_status: dict[str, Any] = {"attempted": try_export_hf, "status": "skipped"}
        if try_export_hf:
            if winner_arm != stage2_arm:
                export_status = {
                    "attempted": True,
                    "status": "skipped_stage1_ephemeral_snapshot",
                    "detail": (
                        f"Stage 1 ({stage1_arm}) won dev selection via immutable ephemeral snapshot after "
                        "ogre_trainer advanced to Stage 2; Stage 2 weights were NOT mislabeled as Stage 1."
                    ),
                }
            else:
                try:
                    ext = ogre_trainer.save_weights_external(f"data-ogre-gbv3-{winner_arm}", ttl_seconds=3600).result(
                        timeout=600
                    )
                    export_status = {"attempted": True, "status": "exported_tinker_external", "tinker_path": ext.path}
                except Exception as exc:
                    export_status = {
                        "attempted": True,
                        "status": f"blocked:{type(exc).__name__}",
                        "detail": str(exc)[:240],
                    }

    # Compute final summaries & paired root-clustered bootstrap CIs.
    ood_summaries = {
        "vanilla": {"ood": summarize_arm(van_ood), "bf02_ood_acq": summarize_arm(van_bf02_ood)},
        "data_ogre_incumbent": {"ood": summarize_arm(ogre_ood), "bf02_ood_acq": summarize_arm(ogre_bf02_ood)},
        winner_arm: {"ood": summarize_arm(win_ood), "bf02_ood_acq": summarize_arm(win_bf02_ood)},
    }
    paired_ood = {
        f"{winner_arm}_vs_incumbent_v3_ood": paired_comparison(win_ood, ogre_ood),
        f"{winner_arm}_vs_vanilla_v3_ood": paired_comparison(win_ood, van_ood),
        f"{winner_arm}_vs_incumbent_bf02_ood": paired_comparison(win_bf02_ood, ogre_bf02_ood),
        f"{winner_arm}_vs_vanilla_bf02_ood": paired_comparison(win_bf02_ood, van_bf02_ood),
    }
    fresh_ood_summaries: dict[str, Any] = {}
    paired_fresh_ood: dict[str, Any] = {}
    if fresh_ood_panel is not None:
        fresh_ood_summaries = {
            "vanilla": summarize_arm(van_fresh),
            "data_ogre_incumbent": summarize_arm(ogre_fresh),
            winner_arm: summarize_arm(win_fresh),
        }
        paired_fresh_ood = {
            f"{winner_arm}_vs_incumbent_fresh_ood": paired_comparison(win_fresh, ogre_fresh),
            f"{winner_arm}_vs_vanilla_fresh_ood": paired_comparison(win_fresh, van_fresh),
        }

    paired_dev = {
        f"{stage1_arm}_vs_incumbent_v3_dev": paired_comparison(s1_dev, ogre_dev),
        f"{stage2_arm}_vs_incumbent_v3_dev": paired_comparison(s2_dev, ogre_dev),
        f"{stage2_arm}_vs_{stage1_arm}_v3_dev": paired_comparison(s2_dev, s1_dev),
        f"{stage1_arm}_vs_incumbent_bf02_dev": paired_comparison(s1_bf02_dev, ogre_bf02_dev),
        f"{stage2_arm}_vs_incumbent_bf02_dev": paired_comparison(s2_bf02_dev, ogre_bf02_dev),
    }

    campaign_summary.update(
        {
            "wall_seconds": round(time.perf_counter() - t_start, 2),
            "logprob_drift_33tok": {
                "vanilla": van_drift,
                "data_ogre_incumbent": inc_drift,
                stage1_arm: stage1_drift,
                stage2_arm: stage2_drift,
            },
            "mining_summary": {
                "train_roots_probed": len(train_probe_pool),
                "train_probe_summary": summarize_arm(probe_rows),
                "mined_roots_count": len(mined_records),
                "mined_roots": mined_records,
                "distilled_mined_traces": len(mined_traces),
                "distilled_anchor_traces": len(anchor_traces),
                "distilled_tier_counts": tier_counts,
                "distilled_by_family": fam_distilled,
            },
            "training_stage1": {
                "arm": stage1_arm,
                "epochs": sft_epochs,
                "lr": sft_lr,
                "batch_size": batch_size,
                "steps": sft_steps,
                "dataset_stats": sft_stats,
                "step_metrics": sft_losses,
            },
            "training_stage2_rlvr": rlvr_receipt,
            "dev_selection": selection,
            "dev_summaries": dev_summaries,
            "paired_dev": paired_dev,
            "ood_summaries": ood_summaries,
            "paired_ood": paired_ood,
            "fresh_ood_summaries": fresh_ood_summaries,
            "paired_fresh_ood": paired_fresh_ood,
            "export_status": export_status,
        }
    )

    # Save scrubbed receipts (aggregate + per-root rows without private paths/secrets).
    (receipts_dir / "campaign_summary.json").write_text(
        json.dumps(campaign_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (receipts_dir / "dev_rows.json").write_text(
        json.dumps(
            {
                "vanilla": van_dev + van_bf02_dev + van_ret,
                "data_ogre_incumbent": ogre_dev + ogre_bf02_dev + ogre_ret,
                stage1_arm: s1_dev + s1_bf02_dev + s1_ret,
                stage2_arm: s2_dev + s2_bf02_dev + s2_ret,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (receipts_dir / "ood_rows.json").write_text(
        json.dumps(
            {
                "vanilla": van_ood + van_bf02_ood,
                "data_ogre_incumbent": ogre_ood + ogre_bf02_ood,
                winner_arm: win_ood + win_bf02_ood,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if fresh_ood_panel is not None:
        (receipts_dir / "fresh_ood_rows.json").write_text(
            json.dumps(
                {
                    "vanilla": van_fresh,
                    "data_ogre_incumbent": ogre_fresh,
                    winner_arm: win_fresh,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    return campaign_summary
