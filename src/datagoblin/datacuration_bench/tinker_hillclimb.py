"""Tinker free-tier InkyMini & standing Data Ogre adapter hill-climb on DataCuration-Bench.

Strict guardrails:
- Free-tier model ``thinkingmachines/Inkling-2-Mini:peft:65536:free`` only (paid spend $0.00).
- Never prints, logs, or writes TINKER_API_KEY or HF tokens.
- Uses zero-storage ephemeral snapshots (``save_weights_and_get_sampling_client()``) during
  evaluation and cleans up every run-owned temporary Tinker checkpoint in ``finally`` blocks
  without touching any pre-existing user checkpoints.
- Follows the Thinking-Channel Fidelity Law: trains exclusively on authentic unprivileged
  Best-of-N Inkling thinking traces and live seed=None CISPO RLVR rollouts.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datagoblin.hillclimb.curate import curate as run_curate

from .grading import grade_prediction, paired_comparison, summarize_rows
from .tasks import BenchTask, build_retention_tasks, load_pack, render_prompt

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DATA_OGRE_POSITIVE = "tinker://7aee9b38-0e59-5955-a8fc-898ab8f59ca0:train:0/weights/data-ogre-01-positive"
DATA_OGRE_NATIVE = "tinker://90378b98-cad7-5ae8-87e5-8b2e3d98ba3a:train:0/weights/data-ogre-01-native"

# Standing GB-V5-03 Phase 8B v2 Data Ogre Champion archived on private HF.
HF_ARCHIVE_REPO = "AlephFunk/Inky-Checkpoint-Archive"
GB5_CHAMPION_REV = "5fee39ebf46caeb942320a49ae3ddf7367587905"
GB5_CHAMPION_FILES = {
    "adapter_config.json": (
        "training_exports/data_ogre/2026-12-11/gb5_apprentice_balanced_v2_s20261281/adapter_config.json",
        "93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d",
    ),
    "adapter_model.safetensors": (
        "training_exports/data_ogre/2026-12-11/gb5_apprentice_balanced_v2_s20261281/adapter_model.safetensors",
        "bb7081d41dbb85e9935ea1635a303e40389fdcd6e2ed1228e2e72240cae8dcc9",
    ),
}

EFFORT = 0.2
DEFAULT_CAP = 2048

# Frozen 33-token Data Ogre anchor probe (same reference as GoblinBench v3-v5).
DATA_OGRE_PROBE_IDS: tuple[int, ...] = (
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
)
DATA_OGRE_PROBE_LOGPROBS: tuple[float | None, ...] = (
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
)


def _read_secret_file(path: Path) -> str:
    raw = path.read_text(encoding="utf-8").strip()
    first = raw.splitlines()[0].strip()
    if "=" in first:
        return first.split("=", 1)[1].strip().strip('"').strip("'")
    return first


def load_tinker_key(key_file: Path | None = None) -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    if key_file is None:
        env_p = os.environ.get("TINKER_API_KEY_FILE")
        if env_p:
            key_file = Path(env_p)
    if key_file is None or not key_file.exists():
        raise RuntimeError("TINKER_API_KEY not set and no valid key_file supplied")
    val = _read_secret_file(key_file)
    if not val:
        raise RuntimeError("Empty Tinker credential")
    os.environ["TINKER_API_KEY"] = val


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_renderer() -> Any:
    import importlib.util

    if importlib.util.find_spec("tml_renderers") is not None:
        from tinker_cookbook import renderers, tokenizer_utils

        tok = tokenizer_utils.get_tokenizer(MODEL)
        return renderers.get_renderer("tml_v0", tok, model_name=MODEL)
    from .inkling_renderer import HfInkling2Renderer

    return HfInkling2Renderer()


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


def probe_logprob_drift(
    sampler: Any,
    *,
    reference_logprobs: tuple[float | None, ...] | list[float | None] = DATA_OGRE_PROBE_LOGPROBS,
) -> tuple[dict[str, Any], list[float | None]]:
    import tinker

    actual = sampler.compute_logprobs(tinker.ModelInput.from_ints(list(DATA_OGRE_PROBE_IDS))).result(timeout=180)
    actual_list: list[float | None] = [float(a) if a is not None else None for a in actual]
    diffs: list[float] = []
    signed: list[float] = []
    for a, b in zip(actual_list, reference_logprobs, strict=True):
        if a is not None and b is not None:
            diffs.append(abs(float(a) - float(b)))
            signed.append(float(a) - float(b))
    return (
        {
            "tokens_compared": len(diffs),
            "max_abs_diff": round(max(diffs), 6) if diffs else None,
            "mean_abs_diff": round(sum(diffs) / len(diffs), 6) if diffs else None,
            "mean_signed_diff": round(sum(signed) / len(signed), 6) if signed else None,
        },
        actual_list,
    )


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
    eff_seed = None if (num_samples > 1 and temperature > 0.0) else seed
    params = tinker.SamplingParams(
        max_tokens=cap,
        temperature=temperature,
        seed=eff_seed,
        stop=rend.get_stop_sequences(),
    )
    t0 = time.perf_counter()
    res = sampler.sample(prompt=prompt, num_samples=num_samples, sampling_params=params).result(timeout=600)
    wall = time.perf_counter() - t0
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
                "wall_s": round(wall / max(1, len(res.sequences)), 3),
            }
        )
    return out


def evaluate_arm(
    arm_name: str,
    rend: Any,
    sampler: Any,
    tasks: list[BenchTask],
    *,
    cache_path: Path,
    cap: int = DEFAULT_CAP,
    effort: float = EFFORT,
    workers: int = 12,
    closed_book: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[str(rec["task_id"])] = rec

    pending = [t for t in tasks if t.task_id not in cached]

    def _run_one(task: BenchTask) -> dict[str, Any]:
        prompt = render_prompt(task, closed_book=closed_book)
        try:
            res = sample_one(rend, sampler, prompt, cap=cap, effort=effort, temperature=0.0, seed=0, num_samples=1)[0]
            grade = grade_prediction(task, res["text"])
            return {
                **grade,
                "arm": arm_name,
                "clean": res["clean"],
                "prompt_tokens": res["prompt_tokens"],
                "generated_tokens": res["generated_tokens"],
                "wall_s": res["wall_s"],
                "response_preview": res["text"][:400],
            }
        except Exception as exc:
            grade = grade_prediction(task, "")
            return {
                **grade,
                "arm": arm_name,
                "clean": False,
                "prompt_tokens": 0,
                "generated_tokens": 0,
                "wall_s": 0.0,
                "error": type(exc).__name__,
            }

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_i, row in enumerate(pool.map(_run_one, pending), 1):
                cached[str(row["task_id"])] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_i % 12 == 0 or done_i == len(pending):
                    print(f"  [eval:{arm_name}] {done_i}/{len(pending)}", flush=True)

    ordered = [cached[t.task_id] for t in tasks]
    return ordered, summarize_rows(ordered)


def restore_hf_gb5_champion(
    hf_key_file: Path,
    local_dir: Path,
    rest: Any,
    svc: Any,
    *,
    temp_paths_to_clean: list[str] | None = None,
    reference_logprobs: list[float | None] | tuple[float | None, ...] = DATA_OGRE_PROBE_LOGPROBS,
    ttl_seconds: int = 7200,
) -> tuple[str, Any, dict[str, Any]]:
    """Download, verify, and upload standing GB-V5-03 champion to Tinker with TTL."""
    import tinker
    from huggingface_hub import hf_hub_download

    token = _read_secret_file(hf_key_file)
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, (remote_path, expected_sha) in GB5_CHAMPION_FILES.items():
        fp = Path(
            hf_hub_download(
                repo_id=HF_ARCHIVE_REPO,
                filename=remote_path,
                revision=GB5_CHAMPION_REV,
                token=token,
                local_dir=str(local_dir),
            )
        )
        got = sha256_file(fp)
        if got != expected_sha:
            raise ValueError(f"SHA mismatch for {name}: {got} != {expected_sha}")
        paths[name] = fp

    cfg_raw = json.loads(paths["adapter_config.json"].read_text(encoding="utf-8"))
    rank = int(cfg_raw["r"])
    cfg = tinker.types.LoraConfig(rank=rank, seed=0, train_unembed=False)
    upload = rest.external_weights_upload_start(MODEL, cfg).result(timeout=300)
    for name, slot in upload.urls.items():
        slot.upload(str(paths[name]))
    fin = rest.external_weights_upload_finish(upload.upload_id).result(timeout=600)
    ext_path = fin.tinker_path
    if temp_paths_to_clean is not None:
        temp_paths_to_clean.append(ext_path)
    rest.set_checkpoint_ttl_from_tinker_path(ext_path, ttl_seconds).result(timeout=180)
    tr = svc.create_training_client_from_state(ext_path, base_model=MODEL).result(timeout=900)
    sampler = tr.save_weights_and_get_sampling_client().result(timeout=300)
    drift, _ = probe_logprob_drift(sampler, reference_logprobs=reference_logprobs)
    return ext_path, sampler, {"revision": GB5_CHAMPION_REV, "rank": rank, "drift_33tok": drift}


def harvest_authentic_star(
    rend: Any,
    sampler: Any,
    train_tasks: list[BenchTask],
    train_retention: list[BenchTask],
    *,
    cache_path: Path,
    cap: int = DEFAULT_CAP,
    workers: int = 12,
    num_samples: int = 4,
    closed_book_student: bool = True,
) -> list[dict[str, Any]]:
    """Harvest 100% authentic Inkling thinking traces via context distillation (OPSD / STaR).

    When ``closed_book_student=True``, rolls out the model WITH the `/data-curation` skill
    rulebook in context (authentic internal reasoning, zero oracle hints) and pairs the
    verified authentic ``[thinking, text]`` response with the compact closed-book student
    prompt — internalizing the skill directly into LoRA weights without violating the
    Thinking-Channel Fidelity Law.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[str(rec["task_id"])] = rec

    all_jobs: list[tuple[BenchTask, str]] = [
        *[(t, "train") for t in train_tasks],
        *[(t, "train_retention") for t in train_retention],
    ]
    pending = [(t, role) for t, role in all_jobs if t.task_id not in cached]

    def _mine_one(item: tuple[BenchTask, str]) -> dict[str, Any]:
        task, role = item
        teacher_prompt = render_prompt(task, closed_book=False)
        student_prompt = render_prompt(task, closed_book=closed_book_student)
        n_draws = 2 if role == "train_retention" else num_samples
        draws = sample_one(
            rend, sampler, teacher_prompt, cap=cap, effort=EFFORT, temperature=0.65, seed=None, num_samples=n_draws
        )
        hits: list[dict[str, Any]] = []
        for res in draws:
            if not res["clean"]:
                continue
            grade = grade_prediction(task, res["text"])
            if not grade["exact_match"] or grade["false_admit"]:
                continue
            th = "\n".join(
                b.get("thinking", "")
                for b in res["assistant_content"]
                if isinstance(b, dict) and b.get("type") == "thinking"
            ).strip()
            if len(th) < 20:
                continue
            target_vis = (
                f"ANSWER: {task.gold_answer_str}"
                if task.family == "retention_formal_series"
                else json.dumps({"disposition": task.gold_disposition, "reasons": list(task.gold_reasons)})
            )
            turn = (
                res["assistant_content"]
                if res["text"].strip() == target_vis
                else [{"type": "thinking", "thinking": th}, {"type": "text", "text": target_vis}]
            )
            hits.append(
                {
                    "generated_tokens": res["generated_tokens"],
                    "assistant_content": turn,
                    "verbatim": res["text"].strip() == target_vis,
                }
            )
        best = min(hits, key=lambda h: (not h["verbatim"], h["generated_tokens"])) if hits else None
        return {
            "task_id": task.task_id,
            "root": task.root,
            "split": "train",
            "family": task.family,
            "role": role,
            "verified": best is not None,
            "draws": len(draws),
            "hits": len(hits),
            "prompt": student_prompt,
            "assistant_content": best["assistant_content"] if best else None,
            "generated_tokens": best["generated_tokens"] if best else None,
        }

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done_i, row in enumerate(pool.map(_mine_one, pending), 1):
                cached[str(row["task_id"])] = row
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                if done_i % 16 == 0 or done_i == len(pending):
                    print(f"  [star-harvest] {done_i}/{len(pending)}", flush=True)

    return [cached[t.task_id] for t, _ in all_jobs if cached[t.task_id]["verified"]]


def build_sft_datums(
    rend: Any, rows: list[dict[str, Any]], *, max_length: int = 8192
) -> tuple[list[Any], dict[str, int]]:
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    datums: list[Any] = []
    tot_tokens = 0
    sup_tokens = 0
    for ex in rows:
        turns = [
            {"role": "user", "content": ex["prompt"]},
            {"role": "assistant", "content": ex["assistant_content"]},
        ]
        mi, weights = rend.build_supervised_example(
            turns, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=EFFORT
        )
        if not weights.any() or mi.length > max_length:
            continue
        w_sum = float(weights.sum())
        if w_sum > 0:
            weights = weights * (450.0 / w_sum)
        datums.append(datum_from_model_input_weights(mi, weights, max_length=max_length))
        tot_tokens += int(mi.length)
        sup_tokens += round(w_sum)
    return datums, {"examples": len(datums), "total_tokens": tot_tokens, "raw_supervised_tokens": sup_tokens}


def rlvr_reward(grade: dict[str, Any], generated_tokens: int, clean: bool) -> float:
    if not clean:
        return -0.6
    if grade["exact_match"]:
        over = max(0.0, (generated_tokens - 900.0) / 1500.0)
        return 1.0 - 0.15 * min(1.0, over)
    if not grade["format_valid"]:
        return -0.45
    r = 0.25 * float(grade["reason_f1"]) + (0.15 if grade["disposition_match"] else -0.20)
    if grade["false_admit"]:
        r -= 0.55
    return r


def build_rlvr_datum(prompt_ids: list[int], gen_tokens: list[int], gen_lps: list[float], adv: float) -> Any:
    import tinker

    full = prompt_ids + gen_tokens
    n_p = len(prompt_ids)
    target = full[1:]
    lp = [0.0] * (n_p - 1) + list(gen_lps)
    advantages = [0.0] * (n_p - 1) + [float(adv)] * len(gen_tokens)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=target, dtype="int64", shape=[len(target)]),
            "logprobs": tinker.TensorData(data=lp, dtype="float32", shape=[len(lp)]),
            "advantages": tinker.TensorData(data=advantages, dtype="float32", shape=[len(advantages)]),
        },
    )


def export_adapter_weights(rest: Any, trainer: Any, out_dir: Path, name: str) -> dict[str, Any]:
    """Save temporary external weights checkpoint, download PEFT files, and delete temp checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_path: str | None = None
    try:
        ext = trainer.save_weights_external(name, ttl_seconds=3600).result(timeout=600)
        ext_path = ext.path
        urls_resp = rest.get_external_weights_urls(ext_path).result(timeout=180)
        raw_files = getattr(urls_resp, "files", None) or getattr(urls_resp, "urls", None)
        if isinstance(raw_files, dict):
            items = [(str(k), str(getattr(v, "url", v))) for k, v in raw_files.items()]
        else:
            items = [
                (
                    str(getattr(e, "filename", None) or getattr(e, "name", None) or getattr(e, "rel_path", "")),
                    str(getattr(e, "url", None) or getattr(e, "download_url", "")),
                )
                for e in raw_files
            ]
        extract_dir = out_dir / name
        extract_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for rel_name, dl_url in items:
            clean_rel = Path(rel_name).name
            dest = extract_dir / clean_rel
            req = urllib.request.Request(dl_url, headers={"User-Agent": "DataGoblin-DataCurationBench/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            files.append(
                {
                    "rel_path": clean_rel,
                    "size_bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                }
            )
        return {"export_dir": extract_dir.as_posix(), "files": files, "temp_deleted": True}
    finally:
        if ext_path:
            with contextlib.suppress(Exception):
                rest.delete_checkpoint_from_tinker_path(ext_path).result(timeout=180)


def _load_complete_cache(
    cache_path: Path, tasks: list[BenchTask]
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    if not cache_path.exists():
        return None
    cached: dict[str, dict[str, Any]] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            cached[str(rec["task_id"])] = rec
    if all(t.task_id in cached for t in tasks):
        ordered = [cached[t.task_id] for t in tasks]
        return ordered, summarize_rows(ordered)
    return None


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    import tinker

    load_tinker_key(args.tinker_key_file)
    pack = load_pack(args.pack)
    train_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["train"]]
    dev_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["dev"]]
    ood_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["ood"]]
    ret_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["retention"]]
    train_ret = build_retention_tasks(seed=20261299, count=8)

    work = args.out
    work.mkdir(parents=True, exist_ok=True)
    rend = get_renderer()
    rest = tinker.RestClient()
    temp_paths_to_clean: list[str] = []
    closed_book = bool(args.closed_book)
    report: dict[str, Any] = {
        "schema": "dg.datacuration_bench.tinker_hillclimb.v1",
        "model": MODEL,
        "closed_book": closed_book,
        "paid_spend_usd": 0.0,
        "pack_sha256": pack["pack_sha256"],
        "arms": {},
        "hillclimb_rounds": [],
    }

    ood_rows_map: dict[str, list[dict[str, Any]]] = {}
    live_pos_lps: list[float | None] | tuple[float | None, ...] = DATA_OGRE_PROBE_LOGPROBS

    try:
        # --- Baseline 1: Vanilla Inkling-2-Mini ---
        c_dev = _load_complete_cache(work / "dev_inkymini_base.jsonl", dev_tasks)
        c_ret = _load_complete_cache(work / "ret_inkymini_base.jsonl", ret_tasks)
        c_ood = _load_complete_cache(work / "ood_inkymini_base.jsonl", ood_tasks)
        if c_dev and c_ret and c_ood:
            ood_rows_map["inkymini_base"] = c_ood[0]
            report["arms"]["inkymini_base"] = {"dev": c_dev[1], "retention": c_ret[1], "ood": c_ood[1]}
            print("  [cached] inkymini_base dev:", c_dev[1]["exact_match"], "ood:", c_ood[1]["exact_match"], flush=True)
        else:
            with tinker.ServiceClient() as svc:
                print(
                    f"=== [1/5] Evaluating inkymini_base (closed_book={closed_book}) on dev + ret + ood ===", flush=True
                )
                base_sampler = svc.create_sampling_client(base_model=MODEL).result(timeout=300)
                _, base_dev_sum = evaluate_arm(
                    "inkymini_base",
                    rend,
                    base_sampler,
                    dev_tasks,
                    cache_path=work / "dev_inkymini_base.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                _, base_ret_sum = evaluate_arm(
                    "inkymini_base",
                    rend,
                    base_sampler,
                    ret_tasks,
                    cache_path=work / "ret_inkymini_base.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                base_ood_rows, base_ood_sum = evaluate_arm(
                    "inkymini_base",
                    rend,
                    base_sampler,
                    ood_tasks,
                    cache_path=work / "ood_inkymini_base.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                ood_rows_map["inkymini_base"] = base_ood_rows
                report["arms"]["inkymini_base"] = {"dev": base_dev_sum, "retention": base_ret_sum, "ood": base_ood_sum}
                print(
                    "  inkymini_base dev:",
                    base_dev_sum["exact_match"],
                    "ood:",
                    base_ood_sum["exact_match"],
                    "ret:",
                    base_ret_sum["exact_match"],
                    flush=True,
                )

        # --- Baseline 2: Standing Data Ogre Native ---
        c_dev = _load_complete_cache(work / "dev_data_ogre_01_native.jsonl", dev_tasks)
        c_ret = _load_complete_cache(work / "ret_data_ogre_01_native.jsonl", ret_tasks)
        c_ood = _load_complete_cache(work / "ood_data_ogre_01_native.jsonl", ood_tasks)
        if c_dev and c_ret and c_ood:
            ood_rows_map["data_ogre_01_native"] = c_ood[0]
            report["arms"]["data_ogre_01_native"] = {
                "tinker_parent": DATA_OGRE_NATIVE,
                "dev": c_dev[1],
                "retention": c_ret[1],
                "ood": c_ood[1],
            }
            print(
                "  [cached] data_ogre_01_native dev:",
                c_dev[1]["exact_match"],
                "ood:",
                c_ood[1]["exact_match"],
                flush=True,
            )
        else:
            with tinker.ServiceClient() as svc:
                print("=== [2/5] Evaluating data_ogre_01_native (isolated session) ===", flush=True)
                tr_nat = svc.create_training_client_from_state(DATA_OGRE_NATIVE, base_model=MODEL).result(timeout=900)
                sam_nat = tr_nat.save_weights_and_get_sampling_client().result(timeout=300)
                nat_drift, _ = probe_logprob_drift(sam_nat)
                _, nat_dev_sum = evaluate_arm(
                    "data_ogre_01_native",
                    rend,
                    sam_nat,
                    dev_tasks,
                    cache_path=work / "dev_data_ogre_01_native.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                _, nat_ret_sum = evaluate_arm(
                    "data_ogre_01_native",
                    rend,
                    sam_nat,
                    ret_tasks,
                    cache_path=work / "ret_data_ogre_01_native.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                nat_ood_rows, nat_ood_sum = evaluate_arm(
                    "data_ogre_01_native",
                    rend,
                    sam_nat,
                    ood_tasks,
                    cache_path=work / "ood_data_ogre_01_native.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                ood_rows_map["data_ogre_01_native"] = nat_ood_rows
                report["arms"]["data_ogre_01_native"] = {
                    "tinker_parent": DATA_OGRE_NATIVE,
                    "anchor_drift_vs_historical_dec02": nat_drift,
                    "dev": nat_dev_sum,
                    "retention": nat_ret_sum,
                    "ood": nat_ood_sum,
                }
                print(
                    "  data_ogre_01_native dev:",
                    nat_dev_sum["exact_match"],
                    "ood:",
                    nat_ood_sum["exact_match"],
                    flush=True,
                )

        # --- Baseline 3: Standing GB-V5-03 Phase 8B v2 Champion ---
        if args.hf_key_file and args.hf_key_file.exists():
            c_dev = _load_complete_cache(work / "dev_data_ogre_gb5_champion.jsonl", dev_tasks)
            c_ret = _load_complete_cache(work / "ret_data_ogre_gb5_champion.jsonl", ret_tasks)
            c_ood = _load_complete_cache(work / "ood_data_ogre_gb5_champion.jsonl", ood_tasks)
            if c_dev and c_ret and c_ood:
                ood_rows_map["data_ogre_gb5_champion"] = c_ood[0]
                report["arms"]["data_ogre_gb5_champion"] = {
                    "revision": GB5_CHAMPION_REV,
                    "dev": c_dev[1],
                    "retention": c_ret[1],
                    "ood": c_ood[1],
                }
                print(
                    "  [cached] data_ogre_gb5_champion dev:",
                    c_dev[1]["exact_match"],
                    "ood:",
                    c_ood[1]["exact_match"],
                    flush=True,
                )
            else:
                with tinker.ServiceClient() as svc:
                    print(
                        "=== [3/5] Restoring & evaluating GB-V5-03 Champion (5fee39eb, isolated session) ===",
                        flush=True,
                    )
                    ext_path, sam_gb5, gb5_meta = restore_hf_gb5_champion(
                        args.hf_key_file,
                        work / "hf_gb5_cache",
                        rest,
                        svc,
                        temp_paths_to_clean=temp_paths_to_clean,
                    )
                    _, gb5_dev_sum = evaluate_arm(
                        "data_ogre_gb5_champion",
                        rend,
                        sam_gb5,
                        dev_tasks,
                        cache_path=work / "dev_data_ogre_gb5_champion.jsonl",
                        workers=args.workers,
                        closed_book=closed_book,
                    )
                    _, gb5_ret_sum = evaluate_arm(
                        "data_ogre_gb5_champion",
                        rend,
                        sam_gb5,
                        ret_tasks,
                        cache_path=work / "ret_data_ogre_gb5_champion.jsonl",
                        workers=args.workers,
                        closed_book=closed_book,
                    )
                    gb5_ood_rows, gb5_ood_sum = evaluate_arm(
                        "data_ogre_gb5_champion",
                        rend,
                        sam_gb5,
                        ood_tasks,
                        cache_path=work / "ood_data_ogre_gb5_champion.jsonl",
                        workers=args.workers,
                        closed_book=closed_book,
                    )
                    ood_rows_map["data_ogre_gb5_champion"] = gb5_ood_rows
                    report["arms"]["data_ogre_gb5_champion"] = {
                        **gb5_meta,
                        "dev": gb5_dev_sum,
                        "retention": gb5_ret_sum,
                        "ood": gb5_ood_sum,
                    }
                    print(
                        "  data_ogre_gb5_champion dev:",
                        gb5_dev_sum["exact_match"],
                        "ood:",
                        gb5_ood_sum["exact_match"],
                        flush=True,
                    )
                    try:
                        rest.delete_checkpoint_from_tinker_path(ext_path).result(timeout=180)
                        if ext_path in temp_paths_to_clean:
                            temp_paths_to_clean.remove(ext_path)
                    except Exception:
                        pass

        # --- Baseline 4 + Hill-Climb R1 & R2 in one reused TrainingClient (positive -> R1 -> R2) ---
        with tinker.ServiceClient() as svc:
            print(
                "=== [4/5] Loading data_ogre_01_positive (single reused TrainingClient for eval + R1 + R2) ===",
                flush=True,
            )
            tr_r1 = svc.create_training_client_from_state(DATA_OGRE_POSITIVE, base_model=MODEL).result(timeout=900)
            sam_pos = tr_r1.save_weights_and_get_sampling_client().result(timeout=300)
            pos_hist_drift, live_pos_lps = probe_logprob_drift(sam_pos)
            pos_live_drift, _ = probe_logprob_drift(sam_pos, reference_logprobs=live_pos_lps)
            _, pos_dev_sum = evaluate_arm(
                "data_ogre_01_positive",
                rend,
                sam_pos,
                dev_tasks,
                cache_path=work / "dev_data_ogre_01_positive.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            _, pos_ret_sum = evaluate_arm(
                "data_ogre_01_positive",
                rend,
                sam_pos,
                ret_tasks,
                cache_path=work / "ret_data_ogre_01_positive.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            pos_ood_rows, pos_ood_sum = evaluate_arm(
                "data_ogre_01_positive",
                rend,
                sam_pos,
                ood_tasks,
                cache_path=work / "ood_data_ogre_01_positive.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            ood_rows_map["data_ogre_01_positive"] = pos_ood_rows
            report["arms"]["data_ogre_01_positive"] = {
                "tinker_parent": DATA_OGRE_POSITIVE,
                "anchor_drift_vs_historical_dec02": pos_hist_drift,
                "anchor_drift_vs_live_parent": pos_live_drift,
                "dev": pos_dev_sum,
                "retention": pos_ret_sum,
                "ood": pos_ood_sum,
            }
            print(
                "  data_ogre_01_positive dev:",
                pos_dev_sum["exact_match"],
                "ood:",
                pos_ood_sum["exact_match"],
                "hist_drift:",
                pos_hist_drift["max_abs_diff"],
                flush=True,
            )

            # --- Round 1 Hill-Climb: Authentic Context-Distilled STaR continuing data-ogre-01-positive ---
            print("=== [5/5] Round 1 Hill-Climb: Authentic Context-Distilled Best-of-4 STaR ===", flush=True)
            verified_star = harvest_authentic_star(
                rend,
                sam_pos,
                train_tasks,
                train_ret,
                cache_path=work / "star_harvest_r1.jsonl",
                workers=args.workers,
                num_samples=4,
                closed_book_student=closed_book,
            )
            # Pass harvested rows through real DataGoblin `curate` split custody before training!
            with tempfile.TemporaryDirectory() as tmp:
                raw_p = Path(tmp) / "star_raw.jsonl"
                raw_p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in verified_star), encoding="utf-8")
                cur_manifest = run_curate([raw_p], Path(tmp) / "curated", max_per_root=2)
                admitted_star = [
                    json.loads(line)
                    for line in (Path(tmp) / "curated" / "admitted.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            assert cur_manifest["leakage_roots"] == 0

            # Filter out long rambling traces (>1100 tok) so closed-book student stays concise!
            concise_star = [r for r in admitted_star if int(r.get("generated_tokens") or 0) <= 1100]
            if len(concise_star) < 40:
                concise_star = admitted_star
            sft_datums, sft_stats = build_sft_datums(rend, concise_star)
            print(f"  Harvested & curated {len(sft_datums)} concise authentic STaR datums ({sft_stats})", flush=True)

            rng = random.Random(20261216)
            epochs = 6 if closed_book else 2
            peak_lr = 1.2e-4 if closed_book else 3.5e-5
            bs = 8
            total_steps = max(1, epochs * math.ceil(len(sft_datums) / bs))
            step_idx = 0
            r1_losses: list[float] = []
            for _ep in range(epochs):
                order = list(sft_datums)
                rng.shuffle(order)
                for start in range(0, len(order), bs):
                    batch = order[start : start + bs]
                    frac = step_idx / max(1, total_steps - 1)
                    lr = peak_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                    fb = tr_r1.forward_backward(batch, loss_fn="cross_entropy")
                    op = tr_r1.optim_step(tinker.AdamParams(learning_rate=lr))
                    fb_res = fb.result(timeout=300)
                    op.result(timeout=300)
                    loss_val = fb_res.metrics.get("loss:mean", fb_res.metrics.get("loss"))
                    if loss_val is not None:
                        r1_losses.append(round(float(loss_val), 5))
                    step_idx += 1
            l0 = r1_losses[0] if r1_losses else None
            l1 = r1_losses[-1] if r1_losses else None
            print(f"  R1 SFT complete: {step_idx} steps, loss {l0} -> {l1}", flush=True)

            sam_r1 = tr_r1.save_weights_and_get_sampling_client().result(timeout=300)
            r1_drift, _ = probe_logprob_drift(sam_r1, reference_logprobs=live_pos_lps)
            _, r1_dev_sum = evaluate_arm(
                "inky_curation_star_r1",
                rend,
                sam_r1,
                dev_tasks,
                cache_path=work / "dev_inky_curation_star_r1.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            _, r1_ret_sum = evaluate_arm(
                "inky_curation_star_r1",
                rend,
                sam_r1,
                ret_tasks,
                cache_path=work / "ret_inky_curation_star_r1.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            r1_export = None
            if args.export_winner:
                r1_export = export_adapter_weights(rest, tr_r1, work / "exported_adapter_r1", "dg-dc-inky-r1")
            report["arms"]["inky_curation_star_r1"] = {
                "parent": "data_ogre_01_positive",
                "sft_stats": sft_stats,
                "sft_steps": step_idx,
                "losses": r1_losses,
                "anchor_drift_vs_live_parent": r1_drift,
                "dev": r1_dev_sum,
                "retention": r1_ret_sum,
            }
            print(
                "  inky_curation_star_r1 dev:", r1_dev_sum["exact_match"], "ret:", r1_ret_sum["exact_match"], flush=True
            )

            # --- Round 2 Hill-Climb: Hard-Train Failure Mining + Live seed=None CISPO RLVR ---
            print("=== Round 2 Hill-Climb: Hard-Train CISPO RLVR (closed_book) ===", flush=True)
            tr_mine_rows, tr_mine_sum = evaluate_arm(
                "inky_r1_train_mine",
                rend,
                sam_r1,
                train_tasks[:48],
                cache_path=work / "train_mine_inky_r1.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            missed_train_ids = {str(r["task_id"]) for r in tr_mine_rows if not r["exact_match"]}
            hard_train = [t for t in train_tasks if t.task_id in missed_train_ids]
            if len(hard_train) < 12:
                hard_train = [
                    *hard_train,
                    *[t for t in train_tasks if t.task_id not in missed_train_ids][: 12 - len(hard_train)],
                ]
            print(f"  R1 train-mine exact={tr_mine_sum['exact_match']} hard_train={len(hard_train)}", flush=True)
            rng.shuffle(hard_train)
            rlvr_rounds = 6
            rlvr_group = 6
            rlvr_stats: list[dict[str, Any]] = []
            for r_idx in range(rlvr_rounds):
                slice_tasks = hard_train[(r_idx * rlvr_group) % len(hard_train) : ((r_idx + 1) * rlvr_group)]
                if len(slice_tasks) < rlvr_group:
                    slice_tasks = hard_train[:rlvr_group]
                cur_sam = tr_r1.save_weights_and_get_sampling_client().result(timeout=300)

                def _roll_group(task: BenchTask, _sam: Any = cur_sam) -> list[Any]:
                    draws = sample_one(
                        rend,
                        _sam,
                        render_prompt(task, closed_book=closed_book),
                        cap=DEFAULT_CAP,
                        effort=EFFORT,
                        temperature=0.80,
                        seed=None,
                        num_samples=4,
                    )
                    rewards = [
                        rlvr_reward(grade_prediction(task, d["text"]), d["generated_tokens"], d["clean"]) for d in draws
                    ]
                    mean_r = sum(rewards) / len(rewards)
                    advs = [r - mean_r for r in rewards]
                    if max(abs(a) for a in advs) < 1e-4:
                        return []
                    return [
                        build_rlvr_datum(d["prompt_ids"], d["gen_tokens"], d["gen_logprobs"], a)
                        for d, a in zip(draws, advs, strict=True)
                        if abs(a) > 1e-4 and d["gen_tokens"] and len(d["gen_logprobs"]) == len(d["gen_tokens"])
                    ]

                with ThreadPoolExecutor(max_workers=min(6, args.workers)) as pool:
                    group_lists = list(pool.map(_roll_group, slice_tasks))
                rlvr_datums = [d for sub in group_lists for d in sub]
                if rlvr_datums:
                    fb = tr_r1.forward_backward(rlvr_datums, loss_fn="cispo")
                    op = tr_r1.optim_step(tinker.AdamParams(learning_rate=3.0e-5))
                    fb.result(timeout=300)
                    op.result(timeout=300)
                rlvr_stats.append({"round": r_idx + 1, "tasks": len(slice_tasks), "active_datums": len(rlvr_datums)})
                print(f"  [rlvr r{r_idx + 1}] active_datums={len(rlvr_datums)}", flush=True)

            sam_r2 = tr_r1.save_weights_and_get_sampling_client().result(timeout=300)
            r2_drift, _ = probe_logprob_drift(sam_r2, reference_logprobs=live_pos_lps)
            _, r2_dev_sum = evaluate_arm(
                "inky_curation_rlvr_r2",
                rend,
                sam_r2,
                dev_tasks,
                cache_path=work / "dev_inky_curation_rlvr_r2.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            _, r2_ret_sum = evaluate_arm(
                "inky_curation_rlvr_r2",
                rend,
                sam_r2,
                ret_tasks,
                cache_path=work / "ret_inky_curation_rlvr_r2.jsonl",
                workers=args.workers,
                closed_book=closed_book,
            )
            report["arms"]["inky_curation_rlvr_r2"] = {
                "parent": "inky_curation_star_r1",
                "rlvr_stats": rlvr_stats,
                "anchor_drift_vs_live_parent": r2_drift,
                "dev": r2_dev_sum,
                "retention": r2_ret_sum,
            }
            print(
                "  inky_curation_rlvr_r2 dev:", r2_dev_sum["exact_match"], "ret:", r2_ret_sum["exact_match"], flush=True
            )

            # --- Frozen Dev Gate Selection (strictly dev + retention, NEVER OOD!) ---
            candidates = [
                ("inky_curation_star_r1", sam_r1, r1_dev_sum, r1_ret_sum, False),
                ("inky_curation_rlvr_r2", sam_r2, r2_dev_sum, r2_ret_sum, True),
            ]
            winner_name, _winner_sam, _winner_dev, _, winner_is_r2 = max(
                candidates,
                key=lambda c: (
                    c[2]["exact_match"],
                    -c[2]["false_admit_count"],
                    c[3]["exact_match"],
                    -c[2]["mean_tokens"],
                ),
            )
            report["dev_selected_winner"] = winner_name

            # --- Untouched OOD (36) Evaluation for R1 and R2 ---
            print(f"=== Opening Untouched OOD (36) for R1/R2 — dev winner={winner_name} ===", flush=True)
            for a_name, a_sam in (("inky_curation_star_r1", sam_r1), ("inky_curation_rlvr_r2", sam_r2)):
                rows, summ = evaluate_arm(
                    a_name,
                    rend,
                    a_sam,
                    ood_tasks,
                    cache_path=work / f"ood_{a_name}.jsonl",
                    workers=args.workers,
                    closed_book=closed_book,
                )
                ood_rows_map[a_name] = rows
                report["arms"][a_name]["ood"] = summ
                print(
                    f"  OOD {a_name}: exact={summ['exact_count']}/{summ['n']} ({summ['exact_match']}) "
                    f"disp={summ['disposition_acc']} f1={summ['reason_f1']} fa={summ['false_admit_count']}",
                    flush=True,
                )

            report["paired_ood_vs_baselines"] = {
                f"{winner_name}_vs_{b}": paired_comparison(ood_rows_map[winner_name], ood_rows_map[b])
                for b in ("inkymini_base", "data_ogre_01_positive", "data_ogre_01_native", "data_ogre_gb5_champion")
                if b in ood_rows_map
            }

            if args.export_winner:
                if winner_is_r2:
                    report["winner_export"] = export_adapter_weights(
                        rest, tr_r1, work / "exported_adapter_r2", "dg-dc-inky-r2"
                    )
                else:
                    report["winner_export"] = r1_export

    finally:
        for p in temp_paths_to_clean:
            with contextlib.suppress(Exception):
                rest.delete_checkpoint_from_tinker_path(p).result(timeout=180)
        report["temp_tinker_checkpoints_cleaned"] = len(temp_paths_to_clean)

    (work / "tinker_hillclimb_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Tinker InkyMini & Data Ogre hill-climb on DataCuration-Bench.")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tinker-key-file", type=Path, default=None)
    ap.add_argument("--hf-key-file", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--closed-book", action="store_true")
    ap.add_argument("--export-winner", action="store_true")
    args = ap.parse_args()
    rep = run_campaign(args)
    print(
        json.dumps(
            {
                "dev_selected_winner": rep.get("dev_selected_winner"),
                "arms": {
                    k: {
                        "dev": v.get("dev", {}).get("exact_match"),
                        "ood": v.get("ood", {}).get("exact_match"),
                        "ret": v.get("retention", {}).get("exact_match"),
                    }
                    for k, v in rep["arms"].items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
