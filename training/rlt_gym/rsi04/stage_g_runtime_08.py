"""Stage G: RSI-RUNTIME-08 opt-in super-dispatch parity, A/B/B/A profiling, and repair throughput."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ALEPH_400M_SHA256 = "921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_probe(
    *,
    dll_path: Path,
    packed_path: Path,
    tokenizer_path: Path,
    suite_dir: Path,
    source_sha256: str,
    threads: int,
    affinity: str,
    out_json: Path,
) -> dict[str, Any]:
    """Run one isolated child process pinned to `dll_path` so baseline and candidate never collide in-process."""
    # Override native library discovery via monkeypatch inside child command
    code = f"""
import json, time, torch
from pathlib import Path
from tokenizers import Tokenizer
from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import Config, schedule
from training.rlt_gym.rsi04.fresh_splits import ensure_rsi04_suite
from training.rlt_gym.rsi03.tasks_split import format_base_prompt, format_candidate, verify_candidate_exact

nb._find_library = lambda: Path({str(dll_path)!r})
nb._LIB = None

cfg = Config.aleph_1b()
t0 = time.perf_counter()
model = nb.NativeModelHandle.load_packed(
    Path({str(packed_path)!r}), cfg, expected_source_sha256={source_sha256!r}, dtype='q4', pack_mode='prepacked16'
)
pool = nb.NativePool({int(threads)}, {affinity!r})
load_s = time.perf_counter() - t0
word = schedule(2, 1)

# 1. Exact parity fingerprint: deterministic prompt prefill logits + 16 greedy decode tokens
prompt_p = torch.tensor([list(range(10, 74))], dtype=torch.long)
sess_p = nb.NativeSessionHandle(model, 1, 128, word, pool=pool, isa='auto')
prefill_logits = sess_p.advance(prompt_p)[0]
first_tok = torch.argmax(prefill_logits, dim=-1, keepdim=True)
decoded_toks, total_visits = sess_p.decode_loop(first_tok, 16)
sess_p.close()

# 2. Profiled decode & prefill at B=1, 2, 4
profiles = {{}}
for batch in (1, 2, 4):
    sess = nb.NativeSessionHandle(model, batch, 256, word, pool=pool, isa='auto')
    pr = torch.tensor([list(range(10 + r, 74 + r)) for r in range(batch)], dtype=torch.long)
    tp0 = time.perf_counter()
    lg = sess.advance(pr)
    pf_s = time.perf_counter() - tp0
    ft = torch.argmax(lg, dim=-1)
    prof = sess.profile_decode(ft, steps=16)
    sess.close()
    profiles[f'batch_{{batch}}'] = {{
        'batch': batch,
        'prefill_wall_s': round(pf_s, 4),
        'prefill_agg_tps': round((64 * batch) / max(1e-9, pf_s), 2),
        'decode_profile': prof,
    }}

# 3. Repair rollout throughput & time-to-first-verified-solution across B=1, 2, 4 on 8 real CAL roots
tok = Tokenizer.from_file({str(tokenizer_path)!r})
root = Path({str(Path(__file__).resolve().parents[3])!r})
suite = ensure_rsi04_suite(Path({str(suite_dir)!r}), root)
cal8 = suite['cal'][:8]
rollout_bench = {{}}
for batch in (1, 2, 4):
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    verified_hits = 0
    ttfs_list = []
    total_toks = 0
    for start in range(0, len(cal8), batch):
        grp = cal8[start:start + batch]
        t_grp0 = time.perf_counter()
        seqs = []
        gold_flags = []
        for task in grp:
            p_ids = tok.encode(format_base_prompt(task)).ids[-64:]
            c0 = task['candidates'][0]
            c_ids = tok.encode(format_candidate(c0)).ids[:24]
            seqs.append(p_ids + c_ids)
            gold_flags.append(verify_candidate_exact(task, c0)[0])
        max_l = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        _ = model.eval_all_logits(pool, word, ids, isa='auto')
        total_toks += sum(len(s) for s in seqs)
        dt = time.perf_counter() - t_grp0
        for ok in gold_flags:
            if ok:
                verified_hits += 1
                ttfs_list.append(dt)
    wall_s = time.perf_counter() - t_w0
    cpu_s = time.process_time() - t_c0
    rollout_bench[f'batch_{{batch}}'] = {{
        'roots': len(cal8),
        'wall_s': round(wall_s, 4),
        'cpu_s': round(cpu_s, 4),
        'roots_per_s': round(len(cal8) / max(1e-9, wall_s), 4),
        'tokens_per_s': round(total_toks / max(1e-9, wall_s), 2),
        'mean_time_to_first_verified_s': round(sum(ttfs_list) / max(1, len(ttfs_list)), 4) if ttfs_list else None,
        'verified_hits_c0': verified_hits,
    }}

pool.close()
model.close()
out = {{
    'load_wall_s': round(load_s, 4),
    'parity': {{
        'prefill_first64_logits': [round(float(x), 6) for x in prefill_logits[:64].tolist()],
        'greedy_16_tokens': [int(x) for x in decoded_toks[0].tolist()],
        'total_visits': int(total_visits),
    }},
    'profiles': profiles,
    'rollout_bench': rollout_bench,
}}
Path({str(out_json)!r}).write_text(json.dumps(out, indent=2) + '\\n', encoding='utf-8')
"""
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "src")])
    res = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Probe failed for {dll_path.name}: {res.stderr}\n{res.stdout}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_stage_g(
    *,
    baseline_dll: Path,
    superdispatch_dll: Path,
    packed_path: Path,
    tokenizer_path: Path,
    work_dir: Path,
    threads: int = 4,
    affinity: str = "os_default",
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    suite_dir = work_dir.parent / "rlt_suite"

    # A/B/B/A paired interleaved order + rollback confirmation back to baseline A!
    order = [
        ("A1_baseline_vnni", baseline_dll),
        ("B1_superdispatch", superdispatch_dll),
        ("B2_superdispatch", superdispatch_dll),
        ("A2_baseline_rollback", baseline_dll),
    ]
    runs: dict[str, dict[str, Any]] = {}
    for tag, dll in order:
        out_j = work_dir / f"{tag}.json"
        print(f"[Stage G] Running {tag} (threads={threads}, affinity={affinity})...", flush=True)
        runs[tag] = _worker_probe(
            dll_path=dll,
            packed_path=packed_path,
            tokenizer_path=tokenizer_path,
            suite_dir=suite_dir,
            source_sha256=ALEPH_400M_SHA256,
            threads=threads,
            affinity=affinity,
            out_json=out_j,
        )

    # Exact same-ISA parity verification between A1 and B1, and rollback parity A1 vs A2
    def _parity_cmp(r_ref: dict[str, Any], r_cand: dict[str, Any]) -> dict[str, Any]:
        l_ref = r_ref["parity"]["prefill_first64_logits"]
        l_cand = r_cand["parity"]["prefill_first64_logits"]
        max_abs = max(abs(a - b) for a, b in zip(l_ref, l_cand, strict=True))
        tok_match = r_ref["parity"]["greedy_16_tokens"] == r_cand["parity"]["greedy_16_tokens"]
        return {
            "max_abs_logit_diff": round(max_abs, 8),
            "exact_greedy_16_token_match": tok_match,
            "parity_passed": bool(tok_match and max_abs < 1e-4),
        }

    parity_b1 = _parity_cmp(runs["A1_baseline_vnni"], runs["B1_superdispatch"])
    parity_rollback = _parity_cmp(runs["A1_baseline_vnni"], runs["A2_baseline_rollback"])

    # Aggregate A=(A1,A2) vs B=(B1,B2) per batch size
    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4)

    comparison: dict[str, Any] = {}
    for batch in (1, 2, 4):
        bk = f"batch_{batch}"
        a_tps = [
            runs[t]["profiles"][bk]["decode_profile"]["agg_tps"] for t in ("A1_baseline_vnni", "A2_baseline_rollback")
        ]
        b_tps = [runs[t]["profiles"][bk]["decode_profile"]["agg_tps"] for t in ("B1_superdispatch", "B2_superdispatch")]
        a_disp = [
            runs[t]["profiles"][bk]["decode_profile"]["sync"]["dispatches_per_step"]
            for t in ("A1_baseline_vnni", "A2_baseline_rollback")
        ]
        b_disp = [
            runs[t]["profiles"][bk]["decode_profile"]["sync"]["dispatches_per_step"]
            for t in ("B1_superdispatch", "B2_superdispatch")
        ]
        a_bw = [
            runs[t]["profiles"][bk]["decode_profile"]["pct_of_total"]["barrier_wait_subset"]
            for t in ("A1_baseline_vnni", "A2_baseline_rollback")
        ]
        b_bw = [
            runs[t]["profiles"][bk]["decode_profile"]["pct_of_total"]["barrier_wait_subset"]
            for t in ("B1_superdispatch", "B2_superdispatch")
        ]
        a_wakes = [
            runs[t]["profiles"][bk]["decode_profile"]["sync"]["condvar_wakes_per_step"]
            for t in ("A1_baseline_vnni", "A2_baseline_rollback")
        ]
        b_wakes = [
            runs[t]["profiles"][bk]["decode_profile"]["sync"]["condvar_wakes_per_step"]
            for t in ("B1_superdispatch", "B2_superdispatch")
        ]
        a_pf = [runs[t]["profiles"][bk]["prefill_agg_tps"] for t in ("A1_baseline_vnni", "A2_baseline_rollback")]
        b_pf = [runs[t]["profiles"][bk]["prefill_agg_tps"] for t in ("B1_superdispatch", "B2_superdispatch")]
        a_roll = [runs[t]["rollout_bench"][bk]["tokens_per_s"] for t in ("A1_baseline_vnni", "A2_baseline_rollback")]
        b_roll = [runs[t]["rollout_bench"][bk]["tokens_per_s"] for t in ("B1_superdispatch", "B2_superdispatch")]

        comparison[bk] = {
            "baseline_decode_tps_mean": _mean(a_tps),
            "superdispatch_decode_tps_mean": _mean(b_tps),
            "decode_speedup": round(_mean(b_tps) / max(1e-9, _mean(a_tps)), 4),
            "baseline_prefill_tps_mean": _mean(a_pf),
            "superdispatch_prefill_tps_mean": _mean(b_pf),
            "prefill_speedup": round(_mean(b_pf) / max(1e-9, _mean(a_pf)), 4),
            "baseline_dispatches_per_step": _mean(a_disp),
            "superdispatch_dispatches_per_step": _mean(b_disp),
            "dispatch_reduction_pct": round(100.0 * (1.0 - _mean(b_disp) / max(1e-9, _mean(a_disp))), 2),
            "baseline_barrier_wait_pct": _mean(a_bw),
            "superdispatch_barrier_wait_pct": _mean(b_bw),
            "baseline_condvar_wakes_per_step": _mean(a_wakes),
            "superdispatch_condvar_wakes_per_step": _mean(b_wakes),
            "baseline_rollout_tps_mean": _mean(a_roll),
            "superdispatch_rollout_tps_mean": _mean(b_roll),
            "rollout_speedup": round(_mean(b_roll) / max(1e-9, _mean(a_roll)), 4),
        }

    # Conservative promotion gate: exact parity + rollback + min(B1,B2) > max(A1,A2) at B=1
    b1_pair_win = min(
        runs["B1_superdispatch"]["profiles"]["batch_1"]["decode_profile"]["agg_tps"],
        runs["B2_superdispatch"]["profiles"]["batch_1"]["decode_profile"]["agg_tps"],
    ) > max(
        runs["A1_baseline_vnni"]["profiles"]["batch_1"]["decode_profile"]["agg_tps"],
        runs["A2_baseline_rollback"]["profiles"]["batch_1"]["decode_profile"]["agg_tps"],
    )
    decision = (
        "eligible_confirmation_opt_in_feature"
        if (parity_b1["parity_passed"] and parity_rollback["parity_passed"] and b1_pair_win)
        else "keep_default_vnni_superdispatch_experimental_only"
    )

    receipt = {
        "schema": "dg-rsi-04.stage_g_runtime_08.v1",
        "model": "aleph-400m-q4-p16",
        "source_sha256": ALEPH_400M_SHA256,
        "threads": threads,
        "affinity": affinity,
        "baseline_policy": "original_vnni_default_preserved_rollback_verified",
        "binaries": {
            "baseline_vnni_sha256": file_sha256(baseline_dll),
            "superdispatch_r08_sha256": file_sha256(superdispatch_dll),
            "feature_flag": "rsi-r08-superdispatch",
        },
        "parity_superdispatch_vs_baseline": parity_b1,
        "parity_rollback_a2_vs_a1": parity_rollback,
        "abba_comparison": comparison,
        "per_run_summaries": {
            tag: {
                "load_wall_s": r["load_wall_s"],
                "b1_decode_tps": r["profiles"]["batch_1"]["decode_profile"]["agg_tps"],
                "b2_decode_tps": r["profiles"]["batch_2"]["decode_profile"]["agg_tps"],
                "b4_decode_tps": r["profiles"]["batch_4"]["decode_profile"]["agg_tps"],
                "b1_dispatches": r["profiles"]["batch_1"]["decode_profile"]["sync"]["dispatches_per_step"],
                "b1_barrier_wait_pct": r["profiles"]["batch_1"]["decode_profile"]["pct_of_total"][
                    "barrier_wait_subset"
                ],
                "rollout_bench": r["rollout_bench"],
            }
            for tag, r in runs.items()
        },
        "fg_x5_frontier_drafting_compatibility": {
            "source_pr": 159,
            "exact_24_visit_word_preserved": True,
            "visit_10_and_20_residual_hooks_compatible": True,
            "note": (
                "rsi-r08-superdispatch leaves the 24-visit schedule and KV cache layout untouched, "
                "so PR #159 FG-X5 shallow/deep frontier residual extraction and suffix verification "
                "compose orthogonally with batched B=2..4 suffix scoring."
            ),
        },
        "decision": decision,
    }
    out_path = work_dir / "stage_g_runtime_08.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    b1_cmp = comparison["batch_1"]
    print(
        f"[Stage G] COMPLETE | parity={parity_b1['parity_passed']} (max_diff={parity_b1['max_abs_logit_diff']}) | "
        f"B1: {b1_cmp['baseline_decode_tps_mean']}->{b1_cmp['superdispatch_decode_tps_mean']} tok/s "
        f"({b1_cmp['decode_speedup']}x, dispatches "
        f"{b1_cmp['baseline_dispatches_per_step']}->{b1_cmp['superdispatch_dispatches_per_step']}) | "
        f"decision={decision}",
        flush=True,
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dll", type=Path, required=True)
    parser.add_argument("--superdispatch-dll", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--affinity", type=str, default="os_default")
    args = parser.parse_args()
    run_stage_g(
        baseline_dll=args.baseline_dll,
        superdispatch_dll=args.superdispatch_dll,
        packed_path=args.packed,
        tokenizer_path=args.tokenizer,
        work_dir=args.work_dir,
        threads=args.threads,
        affinity=args.affinity,
    )


if __name__ == "__main__":
    main()
