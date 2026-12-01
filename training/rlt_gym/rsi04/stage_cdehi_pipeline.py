"""Stages C, D, E, H, I: Real-weight Aleph-400M SFT, factorial, anchored RSI, compactification, confirmation."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from Agonist.cpu_runner.engine import rotary_table
from datagoblin.training_gym.rlt_gym.tasks import FAMILIES, reference_answer
from training.rlt_gym.rsi03.tasks_split import (
    format_base_prompt,
    format_candidate,
    format_refinement_prompt,
    verify_candidate_exact,
)

from .fresh_splits import GENERAL_TEXT_PASSAGES, ensure_rsi04_suite
from .model_peft import (
    CodaPEFTStudent,
    CoreAndCodaLoRAStudent,
    _pack_response_logits_for_kl,
    _response_ce_loss,
    encode_pair,
    eval_coda_general_text_nll,
    eval_coda_on_split,
    eval_coda_open_ended_json,
    file_sha256,
    run_frozen_core_batch,
    run_frozen_core_h21,
    stream_load_aleph_bf16,
)

ALEPH_400M_SHA256 = "921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a"


def _load_response_kl(repo_root: Path):
    spec = importlib.util.spec_from_file_location(
        "rsi02_response_kl", repo_root / "training" / "rlt_gym" / "rsi02" / "response_kl.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.response_kl


def _paired_bootstrap_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    resamples: int = 2000,
    seed: int = 20261202,
) -> dict[str, float]:
    """Paired root-bootstrap 95% CI for mean(a - b)."""
    n = len(a_vals)
    diffs = [a - b for a, b in zip(a_vals, b_vals, strict=True)]
    obs = sum(diffs) / max(1, n)
    rng = random.Random(seed)
    boot = []
    for _ in range(resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    lo = boot[int(0.025 * resamples)]
    hi = boot[min(resamples - 1, int(0.975 * resamples))]
    return {
        "mean_diff": round(obs, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "excludes_zero_positive": bool(lo > 0.0),
    }


def _snapshot_trainable(module: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in module.named_parameters() if p.requires_grad}


def _load_trainable(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in module.named_parameters():
            if p.requires_grad:
                p.copy_(state[n])


def _ema_update(ema_state: dict[str, torch.Tensor], cur_module: nn.Module, decay: float = 0.9) -> None:
    with torch.no_grad():
        for n, p in cur_module.named_parameters():
            if p.requires_grad:
                ema_state[n].mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def _eval_core_lora_on_cal(
    core_student: CoreAndCodaLoRAStudent,
    tok: Tokenizer,
    cal_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate gradient-checkpointed Core+Coda LoRA student on CAL (and repair-operator shift subset)."""
    core_student.eval()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()
    greedy_hits = 0
    exp_sum = 0.0
    probs_out: list[list[float]] = []

    with torch.inference_mode():
        for task in cal_tasks:
            p_txt = format_base_prompt(task)
            cands = task["candidates"]
            gold_i = next(i for i, c in enumerate(cands) if verify_candidate_exact(task, c)[0])
            scores = []
            for cand in cands:
                seq, p_len = encode_pair(tok, p_txt, format_candidate(cand))
                ids_t = torch.tensor([seq], dtype=torch.long)
                r_len = len(seq) - p_len
                pos = torch.arange(p_len - 1, p_len - 1 + r_len, dtype=torch.long)
                lg = core_student.forward_logits(ids_t, reasoning=2, positions=pos, use_checkpoint=False)
                lsm = F.log_softmax(lg[0].float(), dim=-1)
                tgt = torch.tensor(seq[p_len:], dtype=torch.long)
                scores.append(float(lsm.gather(1, tgt[:, None]).squeeze(1).mean().item()))
            st = torch.tensor(scores, dtype=torch.float32)
            pr = F.softmax(st, dim=0)
            greedy_hits += int(int(torch.argmax(st).item()) == gold_i)
            exp_sum += float(pr[gold_i].item())
            probs_out.append([round(float(x), 6) for x in pr.tolist()])

    n = max(1, len(cal_tasks))
    return {
        "roots": len(cal_tasks),
        "greedy_acc": round(greedy_hits / n, 6),
        "expected_acc": round(exp_sum / n, 6),
        "eval_wall_s": round(time.perf_counter() - t_w0, 4),
        "eval_cpu_s": round(time.process_time() - t_c0, 4),
        "per_root_probs": probs_out,
    }


def _eval_repair_kernel_core(
    core_student: CoreAndCodaLoRAStudent,
    tok: Tokenizer,
    cal_subset: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure pre/post task-conditional repair operator K(c'|c) for Core+Coda LoRA on paired CAL roots."""
    core_student.eval()
    r_probs, b_probs, p1_probs = [], [], []
    with torch.inference_mode():
        for task in cal_subset:
            cands = task["candidates"]
            verdicts = [verify_candidate_exact(task, c) for c in cands]
            gold_i = next(i for i, (ok, _) in enumerate(verdicts) if ok)
            wrong_i = next(i for i, (ok, _) in enumerate(verdicts) if not ok)

            def _score_ctx(prompt_txt: str, cand_list: list[Any] = cands) -> list[float]:
                sc = []
                for c in cand_list:
                    seq, p_len = encode_pair(tok, prompt_txt, format_candidate(c))
                    pos = torch.arange(p_len - 1, len(seq) - 1, dtype=torch.long)
                    lg = core_student.forward_logits(
                        torch.tensor([seq], dtype=torch.long), reasoning=2, positions=pos, use_checkpoint=False
                    )
                    lsm = F.log_softmax(lg[0].float(), dim=-1)
                    tgt = torch.tensor(seq[p_len:], dtype=torch.long)
                    sc.append(float(lsm.gather(1, tgt[:, None]).squeeze(1).mean().item()))
                return F.softmax(torch.tensor(sc, dtype=torch.float32), dim=0).tolist()

            p_base = _score_ctx(format_base_prompt(task))
            p_after_wrong = _score_ctx(
                format_refinement_prompt(
                    task,
                    [{"candidate": cands[wrong_i], "passed": False, "code": verdicts[wrong_i][1]}],
                    include_verifier=True,
                )
            )
            p_after_gold = _score_ctx(
                format_refinement_prompt(
                    task,
                    [{"candidate": cands[gold_i], "passed": True, "code": "verified"}],
                    include_verifier=True,
                )
            )
            p1_probs.append(p_base[gold_i])
            r_probs.append(p_after_wrong[gold_i])
            b_probs.append(1.0 - p_after_gold[gold_i])

    n = max(1, len(cal_subset))
    p1 = sum(p1_probs) / n
    r_m = sum(r_probs) / n
    b_m = sum(b_probs) / n
    surplus = (1.0 - p1) * r_m - p1 * b_m
    return {
        "roots": n,
        "attempt1_expected_acc": round(p1, 6),
        "P_correct_given_wrong": round(r_m, 6),
        "P_preserve_given_correct": round(1.0 - b_m, 6),
        "P_wrong_given_correct": round(b_m, 6),
        "positive_repair_surplus": round(surplus, 6),
        "spectral_lambda2": round(1.0 - r_m - b_m, 6),
    }


def _eval_repair_kernel_coda(
    coda: CodaPEFTStudent,
    kernel_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate exact categorical repair operator K_theta(c'|c) for a CodaPEFTStudent on cached CAL probes."""
    coda.eval()
    p1_list, r_list, b_list = [], [], []
    cat_base, cat_wrong, cat_gold = [], [], []
    with torch.inference_mode():
        for item in kernel_items:
            g = item["gold_idx"]
            out_ctx = {}
            for ctx_name in ("base", "after_wrong_ver", "after_gold_ver"):
                scores = []
                for cc in item[ctx_name]:
                    lp, lb = _pack_response_logits_for_kl(coda, cc["h21"], cc["seq_ids"], cc["p_len"])
                    lsm = F.log_softmax(lp[0, :-1].float(), dim=-1)
                    tgt = lb[0, 1:]
                    scores.append(float(lsm.gather(1, tgt[:, None]).squeeze(1).mean().item()))
                out_ctx[ctx_name] = F.softmax(torch.tensor(scores, dtype=torch.float32), dim=0).tolist()
            p1_list.append(out_ctx["base"][g])
            r_list.append(out_ctx["after_wrong_ver"][g])
            b_list.append(1.0 - out_ctx["after_gold_ver"][g])
            cat_base.append(out_ctx["base"])
            cat_wrong.append(out_ctx["after_wrong_ver"])
            cat_gold.append(out_ctx["after_gold_ver"])

    n = max(1, len(kernel_items))
    p1 = sum(p1_list) / n
    r_m = sum(r_list) / n
    b_m = sum(b_list) / n
    surplus = (1.0 - p1) * r_m - p1 * b_m
    return {
        "roots": n,
        "attempt1_expected_acc": round(p1, 6),
        "P_correct_given_wrong": round(r_m, 6),
        "P_preserve_given_correct": round(1.0 - b_m, 6),
        "P_wrong_given_correct": round(b_m, 6),
        "positive_repair_surplus": round(surplus, 6),
        "spectral_lambda2": round(1.0 - r_m - b_m, 6),
        "_cat_base": cat_base,
        "_cat_wrong": cat_wrong,
        "_cat_gold": cat_gold,
    }


def _categorical_operator_error(student_base: list[list[float]], target_cat: list[list[float]]) -> dict[str, float]:
    """Full categorical TV and forward KL between 1-step student and target multi-step categorical distribution."""
    tv_s, kl_s = 0.0, 0.0
    n = max(1, len(student_base))
    for ps, pt in zip(student_base, target_cat, strict=True):
        tv_s += 0.5 * sum(abs(a - b) for a, b in zip(ps, pt, strict=True))
        kl_s += sum(max(b, 1e-7) * math.log(max(b, 1e-7) / max(a, 1e-7)) for a, b in zip(ps, pt, strict=True))
    return {"mean_categorical_tv": round(tv_s / n, 6), "mean_categorical_kl": round(kl_s / n, 6)}


def run_stages_cdehi(
    *,
    native_400m_path: Path,
    tokenizer_path: Path,
    stage_b_dir: Path,
    work_dir: Path,
    repo_root: Path,
    threads: int = 4,
    seed: int = 20261202,
    reuse_stage_c: bool = False,
) -> dict[str, Any]:
    torch.set_num_threads(int(threads))
    torch.manual_seed(seed)
    response_kl = _load_response_kl(repo_root)

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    suite = ensure_rsi04_suite(work_dir.parent / "rlt_suite", repo_root)
    train_tasks = suite["train"]  # 256 roots
    cal_tasks = suite["cal"]  # 64 roots
    ord_tasks = suite["ordinary_test"]  # 128 fresh ordinary roots
    ood_tasks = suite["family_heldout_ood"]  # 128 fresh OOD/held-out roots
    shuf_train = suite["shuffled_donors"]["train"]

    tok = Tokenizer.from_file(str(tokenizer_path))

    # Load Stage B cross-model agreement & BPD geometry signals (from Aleph-100M & Aleph-400M on CAL)
    b100_path = Path(stage_b_dir) / "ladder_aleph_100m_private.json"
    b400_path = Path(stage_b_dir) / "ladder_aleph_400m_private.json"
    b100_by_id = (
        {r["task_id"]: r for r in json.loads(b100_path.read_text(encoding="utf-8"))["root_records"]}
        if b100_path.is_file()
        else {}
    )
    b400_by_id = (
        {r["task_id"]: r for r in json.loads(b400_path.read_text(encoding="utf-8"))["root_records"]}
        if b400_path.is_file()
        else {}
    )

    t_load0 = time.perf_counter()
    base_model = stream_load_aleph_bf16(native_400m_path, ALEPH_400M_SHA256)
    load_s = time.perf_counter() - t_load0
    print(f"[Stages C-I] Stream-loaded isolated real Aleph-400M BF16 in {load_s:.2f}s", flush=True)

    # =========================================================================
    # PART 1: RESOURCE-QUALIFIED RECURRENT-CORE LoRA (Stage C & Stage H shift!)
    # Runs BEFORE freeing blocks[0..10], using gradient checkpointing (<4.5 GiB!)
    # =========================================================================
    core_student = CoreAndCodaLoRAStudent(base_model, core_rank=4, coda_rank=4)
    core_trainable = sum(p.numel() for p in core_student.trainable_params())
    core_cal_subset = cal_tasks[:14]  # 2 per family balanced paired subset for Core-LoRA operator shift

    print(
        f"[Stage C:CoreLoRA] Trainable={core_trainable:,} (core r=4 blocks 1..10 + coda r=4 blocks 11..13)",
        flush=True,
    )
    core_pre_kernel = _eval_repair_kernel_core(core_student, tok, core_cal_subset)
    core_train32 = train_tasks[:32]
    core_opt = torch.optim.AdamW(core_student.trainable_params(), lr=1.5e-4, weight_decay=0.01)

    core_sweeps: dict[str, Any] = {}
    t_core_fit0 = time.perf_counter()
    t_core_cpu0 = time.process_time()
    core_student.train()
    for step in range(1, 33):
        core_opt.zero_grad()
        # Microbatch=1 x grad_accum=2 keeps peak RAM well below 4.5 GiB!
        step_loss_val = 0.0
        for g_i in range(2):
            task = core_train32[((step - 1) * 2 + g_i) % len(core_train32)]
            gold_c = reference_answer(task)
            seq, p_len = encode_pair(tok, format_base_prompt(task), format_candidate(gold_c))
            r_len = len(seq) - p_len
            pos = torch.arange(p_len - 1, p_len - 1 + r_len, dtype=torch.long)
            lg = core_student.forward_logits(
                torch.tensor([seq], dtype=torch.long), reasoning=2, positions=pos, use_checkpoint=True
            )
            tgt = torch.tensor(seq[p_len:], dtype=torch.long)
            loss = F.cross_entropy(lg[0], tgt) / 2.0
            loss.backward()
            step_loss_val += float(loss.item())
        torch.nn.utils.clip_grad_norm_(core_student.trainable_params(), 1.0)
        core_opt.step()

        if step in (16, 32):
            ev = _eval_core_lora_on_cal(core_student, tok, core_cal_subset)
            core_sweeps[f"updates_{step}"] = {
                "updates": step,
                "train_roots": 32,
                "last_step_loss": round(step_loss_val, 6),
                "cal14_greedy_acc": ev["greedy_acc"],
                "cal14_expected_acc": ev["expected_acc"],
                "cum_fit_wall_s": round(time.perf_counter() - t_core_fit0, 4),
                "cum_fit_cpu_s": round(time.process_time() - t_core_cpu0, 4),
            }
            print(
                f"[Stage C:CoreLoRA] step={step} | cal14 greedy={ev['greedy_acc']:.4f} "
                f"exp={ev['expected_acc']:.4f} ({time.perf_counter() - t_core_fit0:.1f}s)",
                flush=True,
            )
            core_student.train()

    core_post_kernel = _eval_repair_kernel_core(core_student, tok, core_cal_subset)
    del core_student, core_opt
    gc.collect()

    # =========================================================================
    # PART 2: CACHE COMPACT BF16 FROZEN-CORE h21 FOR ALL SPLITS (<650 MB total!)
    # =========================================================================
    coda = CodaPEFTStudent(base_model, rank=8, alpha=16.0)
    teacher_coda = CodaPEFTStudent(base_model, rank=8, alpha=16.0)
    teacher_coda.eval()
    coda_init_state = _snapshot_trainable(coda)
    coda_trainable = sum(p.numel() for p in coda.trainable_params())

    # Exact step-0 parity check before caching
    test_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    with torch.inference_mode():
        ref_full = base_model.reference(test_ids, reasoning=2, answer=1)
        out_coda = coda.forward_from_h21(run_frozen_core_h21(base_model, test_ids))
        coda_parity_diff = float((ref_full - out_coda).abs().max().item())
    print(f"[Stage C:CodaLoRA] step0 parity diff={coda_parity_diff:.2e} | trainable={coda_trainable:,}", flush=True)

    stage_c_path = work_dir / "stage_c_sft_bootstrap.json"
    warm_ckpt_path = work_dir / "warm_start_400m_sft.pt"
    can_reuse_c = reuse_stage_c and stage_c_path.is_file() and warm_ckpt_path.is_file()

    # Measure baseline open-ended JSON generation on 7 balanced CAL roots (1/family) BEFORE freeing core blocks!
    open7_tasks = []
    seen_f: Counter[str] = Counter()
    for t in cal_tasks:
        if seen_f[t["family"]] < 1:
            open7_tasks.append(t)
            seen_f[t["family"]] += 1
    open_base = (
        json.loads(stage_c_path.read_text(encoding="utf-8"))["open_ended_json_7_cal"]["baseline"]
        if can_reuse_c
        else eval_coda_open_ended_json(base_model, coda, tok, open7_tasks, max_new_tokens=20)
    )

    t_cache0 = time.perf_counter()

    # General text passages h21 cache
    text_seqs = [tok.encode(p).ids[:96] for p in GENERAL_TEXT_PASSAGES]
    text_h21 = run_frozen_core_batch(base_model, text_seqs)
    text_caches = [{"seq_ids": s, "h21": h} for s, h in zip(text_seqs, text_h21, strict=True)]

    # Helper to cache candidate-pool splits (CAL=64, ORD=128, OOD=128)
    def _cache_eval_split(tasks_list: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
        out = []
        for idx, t in enumerate(tasks_list, 1):
            p_txt = format_base_prompt(t)
            cands = t["candidates"]
            gold_i = next(i for i, c in enumerate(cands) if verify_candidate_exact(t, c)[0])
            enc = [encode_pair(tok, p_txt, format_candidate(c)) for c in cands]
            h21s = run_frozen_core_batch(base_model, [e[0] for e in enc])
            out.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "gold_idx": gold_i,
                    "candidates": [
                        {"seq_ids": seq, "p_len": pl, "h21": h} for (seq, pl), h in zip(enc, h21s, strict=True)
                    ],
                }
            )
            if idx % 32 == 0 or idx == len(tasks_list):
                print(
                    f"[Cache:{label}] {idx}/{len(tasks_list)} ({time.perf_counter() - t_cache0:.1f}s)",
                    flush=True,
                )
        return out

    cal_items = _cache_eval_split(cal_tasks, "CAL64")
    ord_items = _cache_eval_split(ord_tasks, "ORD128")
    ood_items = _cache_eval_split(ood_tasks, "OOD128")

    # Cache 14-root CAL repair kernel probes (for Stage H operator shift comparing Coda vs Core!)
    cal_kernel_items = []
    for t in core_cal_subset:
        cands = t["candidates"]
        verdicts = [verify_candidate_exact(t, c) for c in cands]
        gold_i = next(i for i, (ok, _) in enumerate(verdicts) if ok)
        wrong_i = next(i for i, (ok, _) in enumerate(verdicts) if not ok)
        p_base = format_base_prompt(t)
        p_w = format_refinement_prompt(
            t, [{"candidate": cands[wrong_i], "passed": False, "code": verdicts[wrong_i][1]}], include_verifier=True
        )
        p_g = format_refinement_prompt(
            t, [{"candidate": cands[gold_i], "passed": True, "code": "verified"}], include_verifier=True
        )
        entry_k: dict[str, Any] = {"task_id": t["task_id"], "family": t["family"], "gold_idx": gold_i}
        for k_name, p_txt in (("base", p_base), ("after_wrong_ver", p_w), ("after_gold_ver", p_g)):
            enc = [encode_pair(tok, p_txt, format_candidate(c)) for c in cands]
            h21s = run_frozen_core_batch(base_model, [e[0] for e in enc])
            entry_k[k_name] = [{"seq_ids": seq, "p_len": pl, "h21": h} for (seq, pl), h in zip(enc, h21s, strict=True)]
        cal_kernel_items.append(entry_k)

    # Cache 256 TRAIN roots:
    # - All 256 roots: base -> verified gold (for Stage C 32/128/256 scaling!), tagged by provenance!
    # - First 64 TRAIN roots: ALL 4 candidate completions under base, prev(c), ver(c), and shuffled contexts!
    #   This enables GENUINE on-policy candidate regeneration between rounds in Stage D AND exact Stage E gates!
    train_sft_256: list[dict[str, Any]] = []
    train_rich_64: list[dict[str, Any]] = []
    origin_counts: Counter[str] = Counter()

    for idx, t in enumerate(train_tasks, 1):
        cands = t["candidates"]
        verdicts = [verify_candidate_exact(t, c) for c in cands]
        gold_i = next(i for i, (ok, _) in enumerate(verdicts) if ok)
        gold_str = format_candidate(cands[gold_i])
        p_base = format_base_prompt(t)

        # Tag provenance strictly without mixing origins
        if idx <= 64:
            # First 64 roots: cache full candidate pool for on-policy regeneration & model-generated repair tagging
            enc_base = [encode_pair(tok, p_base, format_candidate(c)) for c in cands]
            h21_base = run_frozen_core_batch(base_model, [e[0] for e in enc_base])
            # Score with initial Aleph-400M coda to obtain STRICTLY verifier-free attempt-1 choice c1!
            with torch.inference_mode():
                base_scores = []
                for (seq, pl), h in zip(enc_base, h21_base, strict=True):
                    lp, lb = _pack_response_logits_for_kl(coda, h, seq, pl)
                    lsm = F.log_softmax(lp[0, :-1].float(), dim=-1)
                    base_scores.append(float(lsm.gather(1, lb[0, 1:][:, None]).squeeze(1).mean().item()))
            c1_idx = int(torch.argmax(torch.tensor(base_scores)).item())
            c1_probs = F.softmax(torch.tensor(base_scores), dim=0).tolist()

            # Build verifier-free previous-answer context (from c1!), verifier context (from c1!),
            # preservation context (from gold), and shuffled context (donor c0)
            p_prev_c1 = format_refinement_prompt(
                t, [{"candidate": cands[c1_idx], "passed": False, "code": "unverified"}], include_verifier=False
            )
            p_ver_c1 = format_refinement_prompt(
                t,
                [{"candidate": cands[c1_idx], "passed": verdicts[c1_idx][0], "code": verdicts[c1_idx][1]}],
                include_verifier=True,
            )
            p_shuf = format_refinement_prompt(
                t,
                [{"candidate": shuf_train[t["task_id"]], "passed": False, "code": "shuffled"}],
                include_verifier=False,
            )
            p_preserve = format_refinement_prompt(
                t, [{"candidate": cands[gold_i], "passed": True, "code": "verified"}], include_verifier=True
            )

            enc_prev = [encode_pair(tok, p_prev_c1, format_candidate(c)) for c in cands]
            enc_ver = [encode_pair(tok, p_ver_c1, format_candidate(c)) for c in cands]
            enc_shuf = [encode_pair(tok, p_shuf, format_candidate(c)) for c in cands]
            enc_pres = encode_pair(tok, p_preserve, gold_str)

            h21_prev = run_frozen_core_batch(base_model, [e[0] for e in enc_prev])
            h21_ver = run_frozen_core_batch(base_model, [e[0] for e in enc_ver])
            h21_shuf = run_frozen_core_batch(base_model, [e[0] for e in enc_shuf])
            h21_pres = run_frozen_core_batch(base_model, [enc_pres[0]])[0]

            # Check if initial Aleph-400M verifier-conditioned attempt repaired a failure -> model_generated_repair!
            with torch.inference_mode():
                ver_scores = []
                for (seq, pl), h in zip(enc_ver, h21_ver, strict=True):
                    lp, lb = _pack_response_logits_for_kl(coda, h, seq, pl)
                    lsm = F.log_softmax(lp[0, :-1].float(), dim=-1)
                    ver_scores.append(float(lsm.gather(1, lb[0, 1:][:, None]).squeeze(1).mean().item()))
            ver_c2_idx = int(torch.argmax(torch.tensor(ver_scores)).item())
            ver_probs = F.softmax(torch.tensor(ver_scores), dim=0).tolist()

            if c1_idx != gold_i and ver_c2_idx == gold_i:
                origin = "model_generated_repair"
            elif c1_idx != gold_i:
                origin = "synthetic_repair"
            else:
                origin = "reference_solver_demo"
            origin_counts[origin] += 1

            # Also compute R=1 score on base for BPD geometry gate (Stage E)
            ids_r1 = torch.tensor([enc_base[gold_i][0]], dtype=torch.long)
            with torch.inference_mode():
                x1 = base_model.embed(ids_r1).float()
                tab1 = rotary_table(base_model.cfg.width // base_model.cfg.heads, 0, ids_r1.shape[1])
                for p_b in (0, *range(1, 11)):
                    x1 = base_model.blocks[p_b](x1, 0, tab1)
                h21_r1 = x1.to(torch.bfloat16)
                lp1, lb1 = _pack_response_logits_for_kl(coda, h21_r1, enc_base[gold_i][0], enc_base[gold_i][1])
                r1_gold_score = float(
                    F.log_softmax(lp1[0, :-1].float(), dim=-1).gather(1, lb1[0, 1:][:, None]).mean().item()
                )
            bpd_r1_r2_delta = abs(base_scores[gold_i] - r1_gold_score)

            # Check Aleph-100M cross-model agreement proxy (via base prompt entropy/margin or B-stage if present)
            rich_entry = {
                "task_id": t["task_id"],
                "family": t["family"],
                "gold_idx": gold_i,
                "initial_c1_idx": c1_idx,
                "initial_c1_correct": int(c1_idx == gold_i),
                "initial_ver_c2_idx": ver_c2_idx,
                "initial_base_probs": c1_probs,
                "initial_ver_probs": ver_probs,
                "repair_surplus_init": round(ver_probs[gold_i] - c1_probs[gold_i], 6),
                "teacher_conf_init": round(max(ver_probs), 6),
                "bpd_r1_r2_delta": round(bpd_r1_r2_delta, 6),
                "origin": origin,
                "base_cands": [
                    {"seq_ids": s, "p_len": pl, "h21": h, "r_len": len(s) - pl}
                    for (s, pl), h in zip(enc_base, h21_base, strict=True)
                ],
                "prev_cands": [
                    {"seq_ids": s, "p_len": pl, "h21": h, "r_len": len(s) - pl}
                    for (s, pl), h in zip(enc_prev, h21_prev, strict=True)
                ],
                "ver_cands": [
                    {"seq_ids": s, "p_len": pl, "h21": h, "r_len": len(s) - pl}
                    for (s, pl), h in zip(enc_ver, h21_ver, strict=True)
                ],
                "shuf_cands": [
                    {"seq_ids": s, "p_len": pl, "h21": h, "r_len": len(s) - pl}
                    for (s, pl), h in zip(enc_shuf, h21_shuf, strict=True)
                ],
                "preserve_gold": {
                    "seq_ids": enc_pres[0],
                    "p_len": enc_pres[1],
                    "h21": h21_pres,
                    "r_len": len(enc_pres[0]) - enc_pres[1],
                },
            }
            train_rich_64.append(rich_entry)
            train_sft_256.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "origin": origin,
                    "gold": rich_entry["base_cands"][gold_i],
                }
            )
        elif not can_reuse_c:
            # Roots 65..256: verified procedural demonstrations + synthetic repair targets for Stage C scaling
            origin = "reference_solver_demo" if idx % 2 == 0 else "synthetic_repair"
            origin_counts[origin] += 1
            if origin == "synthetic_repair":
                wrong_i = next(i for i, (ok, _) in enumerate(verdicts) if not ok)
                pr = format_refinement_prompt(
                    t,
                    [{"candidate": cands[wrong_i], "passed": False, "code": verdicts[wrong_i][1]}],
                    include_verifier=True,
                )
            else:
                pr = p_base
            seq, pl = encode_pair(tok, pr, gold_str)
            h = run_frozen_core_batch(base_model, [seq])[0]
            train_sft_256.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "origin": origin,
                    "gold": {"seq_ids": seq, "p_len": pl, "h21": h, "r_len": len(seq) - pl},
                }
            )
        if idx % 32 == 0 or idx == len(train_tasks):
            print(f"[Cache:TRAIN256] {idx}/{len(train_tasks)} ({time.perf_counter() - t_cache0:.1f}s)", flush=True)

    # =========================================================================
    # PART 3: STAGE C — VERIFIED SFT BOOTSTRAP (32 -> 128 -> 256 roots, 16..128 updates)
    # Run the 256-root warm-start BEFORE freeing core blocks so we also measure
    # actual post-SFT open-ended JSON generation on the real 24-visit model!
    # =========================================================================
    base_cal_ev = eval_coda_on_split(coda, cal_items)
    base_text_nll = eval_coda_general_text_nll(coda, text_caches)
    base_coda_kernel = _eval_repair_kernel_coda(coda, cal_kernel_items)

    print(
        f"[Stage C] Baseline Aleph-400M BF16 CAL: greedy={base_cal_ev['greedy_acc']:.4f} "
        f"exp={base_cal_ev['expected_acc']:.4f} text_nll={base_text_nll['mean_nll_nats']:.4f}",
        flush=True,
    )

    if can_reuse_c:
        stage_c_receipt = json.loads(stage_c_path.read_text(encoding="utf-8"))
        best_warm_state = torch.load(warm_ckpt_path, map_location="cpu", weights_only=True)
        best_warm_meta = stage_c_receipt["frozen_warm_start_selection"]
        open_warm = stage_c_receipt["open_ended_json_7_cal"]["warm_start_sft"]
        _load_trainable(coda, best_warm_state)
        warm_coda_kernel = _eval_repair_kernel_coda(coda, cal_kernel_items)
        for i in range(11):
            base_model.blocks[i] = nn.Identity()
        gc.collect()
        print(
            f"[Stage C] Reused frozen warm-start ({best_warm_meta['train_roots']} roots, "
            f"u={best_warm_meta['updates']}, CAL greedy={best_warm_meta['cal_greedy_acc']:.4f})",
            flush=True,
        )
    else:
        coda_scaling: dict[str, Any] = {}
        best_warm_score = -1.0
        best_warm_state = coda_init_state
        best_warm_meta = {}

        for n_r in (32, 128, 256):
            max_u = 128 if n_r == 256 else 64
            torch.manual_seed(seed)
            _load_trainable(coda, coda_init_state)
            coda.train()
            opt = torch.optim.AdamW(coda.trainable_params(), lr=2e-4, weight_decay=0.01)
            pool_items = train_sft_256[:n_r]
            t_w0 = time.perf_counter()
            t_c0 = time.process_time()
            resp_toks = 0
            coda_scaling[f"roots_{n_r}"] = {}
            for step in range(1, max_u + 1):
                opt.zero_grad()
                step_loss = torch.tensor(0.0, dtype=torch.float32)
                for j in range(4):
                    it = pool_items[((step - 1) * 4 + j) % n_r]["gold"]
                    lp, lb = _pack_response_logits_for_kl(coda, it["h21"], it["seq_ids"], it["p_len"])
                    step_loss = step_loss + _response_ce_loss(lp, lb) / 4.0
                    resp_toks += it["r_len"]
                step_loss.backward()
                torch.nn.utils.clip_grad_norm_(coda.trainable_params(), 1.0)
                opt.step()
                if step in (16, 32, 64, 128):
                    ev = eval_coda_on_split(coda, cal_items)
                    tnll = eval_coda_general_text_nll(coda, text_caches)
                    row = {
                        "train_roots": n_r,
                        "updates": step,
                        "response_tokens": resp_toks,
                        "last_loss": round(float(step_loss.item()), 6),
                        "cal_greedy_acc": ev["greedy_acc"],
                        "cal_expected_acc": ev["expected_acc"],
                        "cal_brier": ev["brier"],
                        "general_text_nll": tnll["mean_nll_nats"],
                        "general_text_nll_delta": round(tnll["mean_nll_nats"] - base_text_nll["mean_nll_nats"], 6),
                        "cum_fit_wall_s": round(time.perf_counter() - t_w0, 4),
                        "cum_fit_cpu_s": round(time.process_time() - t_c0, 4),
                    }
                    coda_scaling[f"roots_{n_r}"][f"u{step}"] = row
                    sel_score = ev["greedy_acc"] + 0.5 * ev["expected_acc"]
                    if row["general_text_nll_delta"] < 0.35 and sel_score > best_warm_score:
                        best_warm_score = sel_score
                        best_warm_state = _snapshot_trainable(coda)
                        best_warm_meta = row
                    print(
                        f"[Stage C] roots={n_r} u={step} | CAL greedy={ev['greedy_acc']:.4f} "
                        f"exp={ev['expected_acc']:.4f} text_nll={tnll['mean_nll_nats']:.4f}",
                        flush=True,
                    )
                    coda.train()

        _load_trainable(coda, best_warm_state)
        torch.save(best_warm_state, warm_ckpt_path)
        open_warm = eval_coda_open_ended_json(base_model, coda, tok, open7_tasks, max_new_tokens=20)
        warm_coda_kernel = _eval_repair_kernel_coda(coda, cal_kernel_items)

        for i in range(11):
            base_model.blocks[i] = nn.Identity()
        gc.collect()
        print(
            f"[Stage C] Frozen warm-start ({best_warm_meta['train_roots']} roots, u={best_warm_meta['updates']}, "
            f"CAL greedy={best_warm_meta['cal_greedy_acc']:.4f}); open-ended parsed "
            f"{open_base['schema_valid_json_parsed']}->{open_warm['schema_valid_json_parsed']}/7",
            flush=True,
        )

        stage_c_receipt = {
            "schema": "dg-rsi-04.stage_c_sft_bootstrap.v1",
            "backbone": "aleph_400m_gold_v1",
            "source_sha256": ALEPH_400M_SHA256,
            "train_bank_provenance_tags": dict(origin_counts),
            "baseline_400m_cal": {k: v for k, v in base_cal_ev.items() if not k.startswith("per_root_")},
            "baseline_general_text_nll": base_text_nll,
            "open_ended_json_7_cal": {"baseline": open_base, "warm_start_sft": open_warm},
            "coda_lora_scaling_sweep": coda_scaling,
            "core_lora_comparison_cal14": {
                "trainable_parameters": core_trainable,
                "gradient_checkpointing": True,
                "sweeps": core_sweeps,
            },
            "frozen_warm_start_selection": {
                **best_warm_meta,
                "adapter_sha256": file_sha256(warm_ckpt_path),
                "coda_step0_parity_diff": round(coda_parity_diff, 8),
            },
        }
        stage_c_path.write_text(json.dumps(stage_c_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # =========================================================================
    # PART 4: STAGE D — 2x2 MOVING-REFERENCE FACTORIAL + 4 CONTROLS (from warm-start!)
    # =========================================================================
    # Helper: genuinely regenerate on-policy candidate index for each of the 64 TRAIN roots
    # using the CURRENT student weights (STRICTLY zero verifier access!).
    @torch.inference_mode()
    def _regenerate_on_policy_indices(
        cur_coda: CodaPEFTStudent, items64: list[dict[str, Any]]
    ) -> tuple[list[int], float]:
        cur_coda.eval()
        t0 = time.perf_counter()
        chosen: list[int] = []
        for it in items64:
            sc = []
            for cc in it["prev_cands"]:
                lp, lb = _pack_response_logits_for_kl(cur_coda, cc["h21"], cc["seq_ids"], cc["p_len"])
                lsm = F.log_softmax(lp[0, :-1].float(), dim=-1)
                sc.append(float(lsm.gather(1, lb[0, 1:][:, None]).squeeze(1).mean().item()))
            chosen.append(int(torch.argmax(torch.tensor(sc)).item()))
        return chosen, time.perf_counter() - t0

    # Compute round-0 frozen reference indices from warm-start student (STRICTLY verifier-free!)
    _load_trainable(coda, best_warm_state)
    r0_onpolicy_idxs, r0_gen_s = _regenerate_on_policy_indices(coda, train_rich_64)

    # Score teacher logits using separate lightweight teacher_coda (ZERO in-place mutation of student coda!)
    def _teacher_logits_with_state(
        teacher_state: dict[str, torch.Tensor],
        entry: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _load_trainable(teacher_coda, teacher_state)
        teacher_coda.eval()
        with torch.inference_mode():
            tl, tlb = _pack_response_logits_for_kl(teacher_coda, entry["h21"], entry["seq_ids"], entry["p_len"])
        return tl.clone(), tlb.clone()

    # Run all 8 Stage D arms (2 rounds x 16 updates = 32 matched updates each!)
    STAGE_D_ARMS = (
        ("D1_frozen_w_frozen_txt", "unverified", "frozen", "frozen", "prev"),
        ("D2_moving_w_frozen_txt", "unverified", "moving", "frozen", "prev"),
        ("D3_frozen_w_regen_txt", "unverified", "frozen", "regen", "prev"),
        ("D4_moving_w_regen_txt", "unverified", "moving", "regen", "prev"),
        ("D5_ema_w_regen_txt", "unverified", "ema", "regen", "prev"),
        ("D6_shuffled_ref", "unverified_control", "frozen", "frozen", "shuf"),
        ("D7_verified_ref", "privileged_verified", "frozen", "verified_gold", "ver"),
        ("D8_indep_sampling", "unverified_control", "frozen", "indep_sample", "base"),
    )

    stage_d_arms_out: dict[str, Any] = {}
    stage_d_states: dict[str, dict[str, torch.Tensor]] = {}
    rng_d = random.Random(seed + 55)

    for arm_name, access_class, teacher_mode, text_mode, ctx_mode in STAGE_D_ARMS:
        torch.manual_seed(seed + 101)
        _load_trainable(coda, best_warm_state)
        ema_state = {k: v.clone() for k, v in best_warm_state.items()}
        opt = torch.optim.AdamW(coda.trainable_params(), lr=1e-4, weight_decay=0.01)

        cur_ref_idxs = list(r0_onpolicy_idxs)
        gen_wall_s = r0_gen_s if text_mode in ("frozen", "regen") else 0.0
        teacher_passes = 0
        resp_tokens = 0
        verifier_calls = 0
        regen_changes = 0
        t_fit_w0 = time.perf_counter()
        t_fit_c0 = time.process_time()
        loss_first, loss_last = 0.0, 0.0

        for rnd in range(2):
            if rnd == 1 and text_mode == "regen":
                new_idxs, dt_g = _regenerate_on_policy_indices(coda, train_rich_64)
                gen_wall_s += dt_g
                regen_changes = sum(int(a != b) for a, b in zip(cur_ref_idxs, new_idxs, strict=True))
                cur_ref_idxs = new_idxs
            elif text_mode == "indep_sample":
                # Sample directly from base candidate distribution (zero refinement context!)
                cur_ref_idxs = []
                for it in train_rich_64:
                    u = rng_d.random()
                    acc = 0.0
                    pick = 0
                    for ci, pr in enumerate(it["initial_base_probs"]):
                        acc += pr
                        if u <= acc:
                            pick = ci
                            break
                    cur_ref_idxs.append(pick)
            elif text_mode == "verified_gold":
                cur_ref_idxs = [it["gold_idx"] for it in train_rich_64]
                if rnd == 0:
                    verifier_calls += len(train_rich_64)

            coda.train()
            for step in range(16):
                global_step = rnd * 16 + step
                opt.zero_grad()
                step_loss = torch.tensor(0.0, dtype=torch.float32)
                for j in range(4):
                    ri = (global_step * 4 + j) % len(train_rich_64)
                    it = train_rich_64[ri]
                    ci = cur_ref_idxs[ri]
                    s_entry = it["base_cands"][ci]
                    t_key = {"prev": "prev_cands", "ver": "ver_cands", "shuf": "shuf_cands", "base": "base_cands"}[
                        ctx_mode
                    ]
                    t_entry = it[t_key][ci]

                    s_logits, s_labels = _pack_response_logits_for_kl(
                        coda, s_entry["h21"], s_entry["seq_ids"], s_entry["p_len"]
                    )
                    if teacher_mode == "moving":
                        with torch.no_grad():
                            t_logits, t_labels = _pack_response_logits_for_kl(
                                coda, t_entry["h21"], t_entry["seq_ids"], t_entry["p_len"]
                            )
                    elif teacher_mode == "ema":
                        t_logits, t_labels = _teacher_logits_with_state(ema_state, t_entry)
                    else:
                        t_logits, t_labels = _teacher_logits_with_state(best_warm_state, t_entry)
                    teacher_passes += 1
                    resp_tokens += s_entry["r_len"]
                    loss_i = response_kl(s_logits, t_logits, s_labels, t_labels, direction="forward")
                    step_loss = step_loss + loss_i / 4.0

                step_loss.backward()
                torch.nn.utils.clip_grad_norm_(coda.trainable_params(), 1.0)
                opt.step()
                if teacher_mode == "ema":
                    _ema_update(ema_state, coda, decay=0.9)
                if global_step == 0:
                    loss_first = float(step_loss.item())
                loss_last = float(step_loss.item())

        fit_w = time.perf_counter() - t_fit_w0
        fit_c = time.process_time() - t_fit_c0
        ev = eval_coda_on_split(coda, cal_items)
        tnll = eval_coda_general_text_nll(coda, text_caches)
        stage_d_states[arm_name] = _snapshot_trainable(coda)
        stage_d_arms_out[arm_name] = {
            "privilege_class": access_class,
            "teacher_weights": teacher_mode,
            "reference_text": text_mode,
            "context_mode": ctx_mode,
            "optimizer_updates": 32,
            "rounds": 2,
            "regen_candidate_switches_r1_to_r2": regen_changes,
            "response_tokens": resp_tokens,
            "teacher_scoring_passes": teacher_passes,
            "generation_wall_s": round(gen_wall_s, 4),
            "verifier_calls": verifier_calls,
            "fit_wall_s": round(fit_w, 4),
            "fit_cpu_s": round(fit_c, 4),
            "loss_start": round(loss_first, 6),
            "loss_end": round(loss_last, 6),
            "cal_greedy_acc": ev["greedy_acc"],
            "cal_expected_acc": ev["expected_acc"],
            "cal_brier": ev["brier"],
            "cal_greedy_delta_vs_warmstart": round(ev["greedy_acc"] - best_warm_meta["cal_greedy_acc"], 6),
            "general_text_nll": tnll["mean_nll_nats"],
        }
        print(
            f"[Stage D] {arm_name} ({access_class}): CAL greedy={ev['greedy_acc']:.4f} "
            f"exp={ev['expected_acc']:.4f} regen_sw={regen_changes} fit={fit_w:.1f}s",
            flush=True,
        )

    stage_d_receipt = {
        "schema": "dg-rsi-04.stage_d_moving_ref_factorial.v1",
        "warm_start_cal_greedy": best_warm_meta["cal_greedy_acc"],
        "warm_start_cal_expected": best_warm_meta["cal_expected_acc"],
        "unverified_arms": {k: v for k, v in stage_d_arms_out.items() if v["privilege_class"] != "privileged_verified"},
        "privileged_verified_arms": {
            k: v for k, v in stage_d_arms_out.items() if v["privilege_class"] == "privileged_verified"
        },
        "factorial_2x2_effects_cal_greedy": {
            "moving_weights_effect_frozen_text": round(
                stage_d_arms_out["D2_moving_w_frozen_txt"]["cal_greedy_acc"]
                - stage_d_arms_out["D1_frozen_w_frozen_txt"]["cal_greedy_acc"],
                6,
            ),
            "moving_weights_effect_regen_text": round(
                stage_d_arms_out["D4_moving_w_regen_txt"]["cal_greedy_acc"]
                - stage_d_arms_out["D3_frozen_w_regen_txt"]["cal_greedy_acc"],
                6,
            ),
            "regen_text_effect_frozen_weights": round(
                stage_d_arms_out["D3_frozen_w_regen_txt"]["cal_greedy_acc"]
                - stage_d_arms_out["D1_frozen_w_frozen_txt"]["cal_greedy_acc"],
                6,
            ),
            "regen_text_effect_moving_weights": round(
                stage_d_arms_out["D4_moving_w_regen_txt"]["cal_greedy_acc"]
                - stage_d_arms_out["D2_moving_w_frozen_txt"]["cal_greedy_acc"],
                6,
            ),
        },
    }
    (work_dir / "stage_d_moving_ref_factorial.json").write_text(
        json.dumps(stage_d_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # =========================================================================
    # PART 5: STAGE E — ANCHORED RSI TOURNAMENT
    # L = SFT + alpha * gate(x) * RSI_KL + beta * KL_to_base (+ preservation!)
    # =========================================================================
    # Precompute base anchor logits & warm-start teacher logits ONLY on train_rich_64 (64 roots -> small & fast!)
    # Store compact FP16 logits for the 64 TRAIN roots
    _load_trainable(coda, coda_init_state)
    coda.eval()
    base_anchor_logits: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.inference_mode():
        for it in train_rich_64:
            e = it["base_cands"][it["gold_idx"]]
            lp, lb = _pack_response_logits_for_kl(coda, e["h21"], e["seq_ids"], e["p_len"])
            base_anchor_logits.append((lp.to(torch.float16), lb))

    # Build the 6 reference admission gates on train_rich_64
    rng_g = random.Random(seed + 77)
    gate_verified = [1.0 if it["initial_ver_c2_idx"] == it["gold_idx"] else 0.0 for it in train_rich_64]
    ver_accept_rate = sum(gate_verified) / len(gate_verified)
    gate_surplus = [1.0 if it["repair_surplus_init"] > 0.0 else 0.0 for it in train_rich_64]
    conf_med = sorted(it["teacher_conf_init"] for it in train_rich_64)[len(train_rich_64) // 2]
    gate_conf = [1.0 if it["teacher_conf_init"] >= conf_med else 0.0 for it in train_rich_64]
    # Cross-model agreement: compare Aleph-400M base vs verifier choice (and 100M/400M agreement)
    # Using exact initial agreement between base & verifier-conditioned contexts as cross-view consensus
    # plus Stage B family-level 100M vs 400M agreement calibration when present!
    fam_agree_100_400: dict[str, float] = {}
    for fam in FAMILIES:
        ids_f = [tid for tid in b400_by_id if b400_by_id[tid]["family"] == fam and tid in b100_by_id]
        if ids_f:
            fam_agree_100_400[fam] = sum(
                int(b100_by_id[tid]["by_R"]["R2"]["argmax_idx"] == b400_by_id[tid]["by_R"]["R2"]["argmax_idx"])
                for tid in ids_f
            ) / len(ids_f)
        else:
            fam_agree_100_400[fam] = 0.5
    gate_cross_model = [
        1.0 if (it["initial_c1_idx"] == it["initial_ver_c2_idx"] and fam_agree_100_400[it["family"]] >= 0.4) else 0.0
        for it in train_rich_64
    ]
    bpd_med = sorted(it["bpd_r1_r2_delta"] for it in train_rich_64)[len(train_rich_64) // 2]
    gate_bpd = [1.0 if it["bpd_r1_r2_delta"] >= bpd_med else 0.0 for it in train_rich_64]
    n_accept = max(1, round(ver_accept_rate * len(train_rich_64)))
    rand_idxs = set(rng_g.sample(range(len(train_rich_64)), n_accept))
    gate_random_matched = [1.0 if i in rand_idxs else 0.0 for i in range(len(train_rich_64))]

    ADMISSION_GATES = {
        "verified_correctness": gate_verified,
        "positive_repair_surplus": gate_surplus,
        "teacher_confidence": gate_conf,
        "cross_model_agreement": gate_cross_model,
        "bpd_loop_geometry": gate_bpd,
        "random_matched_rate": gate_random_matched,
    }

    def _train_anchored_rsi(
        *,
        alpha: float,
        beta: float,
        gate_vec: list[float],
        updates: int,
        fit_seed: int = seed,
        include_preservation: bool = True,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        torch.manual_seed(fit_seed)
        rng_fit = random.Random(fit_seed)
        order = list(range(len(train_rich_64)))
        rng_fit.shuffle(order)
        _load_trainable(coda, best_warm_state)
        ema_st = {k: v.clone() for k, v in best_warm_state.items()}
        opt = torch.optim.AdamW(coda.trainable_params(), lr=1.2e-4, weight_decay=0.01)
        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        coda.train()
        last_loss = 0.0
        resp_toks = 0

        for step in range(updates):
            if step > 0 and (step * 4) % len(train_rich_64) == 0:
                rng_fit.shuffle(order)
            opt.zero_grad()
            step_loss = torch.tensor(0.0, dtype=torch.float32)
            for j in range(4):
                ri = order[(step * 4 + j) % len(train_rich_64)]
                it = train_rich_64[ri]
                g_i = it["gold_idx"]
                s_e = it["base_cands"][g_i]
                t_e = it["ver_cands"][g_i]
                s_logits, s_labels = _pack_response_logits_for_kl(coda, s_e["h21"], s_e["seq_ids"], s_e["p_len"])
                resp_toks += s_e["r_len"]

                # SFT term (+ explicit preservation loss when initial answer was already correct!)
                loss_sft = _response_ce_loss(s_logits, s_labels)
                if include_preservation and it["initial_c1_correct"] == 1:
                    p_e = it["preserve_gold"]
                    p_logits, p_labels = _pack_response_logits_for_kl(coda, p_e["h21"], p_e["seq_ids"], p_e["p_len"])
                    loss_sft = 0.5 * loss_sft + 0.5 * _response_ce_loss(p_logits, p_labels)

                loss_total = loss_sft
                # Anchored gated RSI_KL term (using EMA teacher for stability!)
                if alpha > 0.0 and gate_vec[ri] > 0.0:
                    t_logits, t_labels = _teacher_logits_with_state(ema_st, t_e)
                    loss_rsi = response_kl(s_logits, t_logits, s_labels, t_labels, direction="forward")
                    loss_total = loss_total + (alpha * gate_vec[ri]) * loss_rsi

                # Base KL anchor term
                if beta > 0.0:
                    b_logits, b_labels = base_anchor_logits[ri]
                    loss_base = response_kl(s_logits, b_logits.float(), s_labels, b_labels, direction="forward")
                    loss_total = loss_total + beta * loss_base

                step_loss = step_loss + loss_total / 4.0

            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(coda.trainable_params(), 1.0)
            opt.step()
            _ema_update(ema_st, coda, decay=0.9)
            last_loss = float(step_loss.item())

        ev = eval_coda_on_split(coda, cal_items)
        tnll = eval_coda_general_text_nll(coda, text_caches)
        # Explicit regression check against baseline CAL hits!
        base_hits = base_cal_ev["per_root_greedy"]
        cur_hits = ev["per_root_greedy"]
        n_base_ok = max(1, sum(base_hits))
        regressions = sum(int(b == 1 and c == 0) for b, c in zip(base_hits, cur_hits, strict=True))
        repairs = sum(int(b == 0 and c == 1) for b, c in zip(base_hits, cur_hits, strict=True))
        res = {
            "alpha": alpha,
            "beta": beta,
            "updates": updates,
            "response_tokens": resp_toks,
            "last_loss": round(last_loss, 6),
            "cal_greedy_acc": ev["greedy_acc"],
            "cal_expected_acc": ev["expected_acc"],
            "cal_brier": ev["brier"],
            "cal_repairs_vs_base": repairs,
            "cal_regressions_vs_base": regressions,
            "cal_preservation_rate_vs_base": round(1.0 - regressions / n_base_ok, 6),
            "general_text_nll": tnll["mean_nll_nats"],
            "fit_wall_s": round(time.perf_counter() - t_w0, 4),
            "fit_cpu_s": round(time.process_time() - t_c0, 4),
        }
        return res, _snapshot_trainable(coda)

    # Successive halving across alpha in {0, 0.1, 0.25, 0.5, 1.0} x beta in {0, 0.01, 0.1, 0.5} (20 cells!)
    alphas = (0.0, 0.1, 0.25, 0.5, 1.0)
    betas = (0.0, 0.01, 0.1, 0.5)
    grid = [(a, b) for a in alphas for b in betas]

    sh_r1 = []
    for a, b in grid:
        res, _ = _train_anchored_rsi(alpha=a, beta=b, gate_vec=gate_verified, updates=8)
        sh_r1.append(res)
    sh_r1.sort(key=lambda r: (r["cal_greedy_acc"], r["cal_expected_acc"], -r["cal_regressions_vs_base"]), reverse=True)
    top6_pairs = [(r["alpha"], r["beta"]) for r in sh_r1[:6]]
    if (0.0, 0.0) not in top6_pairs:
        top6_pairs[-1] = (0.0, 0.0)  # Always retain principal SFT control!
    print(f"[Stage E] Successive halving R1 (20 cells, u=8) done | top={top6_pairs[0]}", flush=True)

    sh_r2 = []
    for a, b in top6_pairs:
        res, _ = _train_anchored_rsi(alpha=a, beta=b, gate_vec=gate_verified, updates=16)
        sh_r2.append(res)
    sh_r2.sort(key=lambda r: (r["cal_greedy_acc"], r["cal_expected_acc"], -r["cal_regressions_vs_base"]), reverse=True)
    top3_pairs = [(r["alpha"], r["beta"]) for r in sh_r2[:3]]
    if (0.0, 0.0) not in top3_pairs:
        top3_pairs[-1] = (0.0, 0.0)
    print(f"[Stage E] Successive halving R2 (6 cells, u=16) done | top={top3_pairs[0]}", flush=True)

    sh_r3 = []
    sh_r3_states: dict[tuple[float, float], dict[str, torch.Tensor]] = {}
    for a, b in top3_pairs:
        res, st = _train_anchored_rsi(alpha=a, beta=b, gate_vec=gate_verified, updates=32)
        sh_r3.append(res)
        sh_r3_states[(a, b)] = st
    sh_r3.sort(key=lambda r: (r["cal_greedy_acc"], r["cal_expected_acc"], -r["cal_regressions_vs_base"]), reverse=True)
    # Pick best non-zero alpha anchored RSI for gate tournament (and keep SFT alpha=0 as principal control)
    nonzero_r3 = [r for r in sh_r3 if r["alpha"] > 0.0]
    best_anchored = nonzero_r3[0] if nonzero_r3 else sh_r3[0]
    best_a, best_b = best_anchored["alpha"], best_anchored["beta"]
    if best_a == 0.0:
        best_a, best_b = 0.25, 0.1
    print(f"[Stage E] Successive halving R3 done | selected anchored (alpha={best_a}, beta={best_b})", flush=True)

    # Compare all 6 admission gates at (best_a, best_b) + principal SFT control (alpha=0, beta=0)
    gate_tournament: dict[str, Any] = {}
    sft_ctrl_res, sft_ctrl_state = _train_anchored_rsi(alpha=0.0, beta=0.0, gate_vec=gate_verified, updates=24)
    gate_tournament["principal_control_verified_sft"] = {
        "acceptance_rate": 1.0,
        **sft_ctrl_res,
    }
    best_gate_name = "verified_correctness"
    best_gate_state = sft_ctrl_state
    best_gate_score = -1.0

    for gname, gvec in ADMISSION_GATES.items():
        res, st = _train_anchored_rsi(alpha=best_a, beta=best_b, gate_vec=gvec, updates=24)
        gate_tournament[gname] = {
            "acceptance_rate": round(sum(gvec) / len(gvec), 4),
            **res,
        }
        sc = res["cal_greedy_acc"] + 0.5 * res["cal_expected_acc"]
        if sc > best_gate_score:
            best_gate_score = sc
            best_gate_name = gname
            best_gate_state = st
        print(
            f"[Stage E:Gate] {gname} (accept={sum(gvec) / len(gvec):.2f}): "
            f"CAL greedy={res['cal_greedy_acc']:.4f} exp={res['cal_expected_acc']:.4f} "
            f"regress={res['cal_regressions_vs_base']}",
            flush=True,
        )

    stage_e_receipt = {
        "schema": "dg-rsi-04.stage_e_anchored_tournament.v1",
        "objective": "L = SFT_with_preservation + alpha * gate(x) * RSI_KL + beta * KL_to_base",
        "successive_halving": {
            "round1_u8_20cells": sh_r1,
            "round2_u16_top6": sh_r2,
            "round3_u32_top3": sh_r3,
            "selected_anchored_hyperparams": {"alpha": best_a, "beta": best_b},
        },
        "admission_gate_tournament_u24": gate_tournament,
        "selected_gate": best_gate_name,
    }
    (work_dir / "stage_e_anchored_tournament.json").write_text(
        json.dumps(stage_e_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # =========================================================================
    # PART 6: STAGE H — COMPACTIFICATION THEORY & CORE VS READOUT OPERATOR SHIFT
    # =========================================================================
    _load_trainable(coda, best_gate_state)
    anchored_coda_kernel = _eval_repair_kernel_coda(coda, cal_kernel_items)
    anchored_cal_ev = eval_coda_on_split(coda, cal_items)

    _load_trainable(coda, best_warm_state)
    warm_cal_ev = eval_coda_on_split(coda, cal_items)

    # Full categorical operator approximation error: 1-step fitted students vs baseline verifier-conditioned target
    cat_err_warm = _categorical_operator_error(warm_coda_kernel["_cat_base"], base_coda_kernel["_cat_wrong"])
    cat_err_anchored = _categorical_operator_error(anchored_coda_kernel["_cat_base"], base_coda_kernel["_cat_wrong"])

    def _strip_priv(kdict: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in kdict.items() if not k.startswith("_")}

    stage_h_receipt = {
        "schema": "dg-rsi-04.stage_h_compactification.v1",
        "repair_kernels_cal14_paired": {
            "baseline_400m_coda_view": _strip_priv(base_coda_kernel),
            "coda_lora_sft_warmstart": _strip_priv(warm_coda_kernel),
            "anchored_rsi_best_gate": _strip_priv(anchored_coda_kernel),
            "core_lora_pre_training": core_pre_kernel,
            "core_lora_post_32_updates": core_post_kernel,
        },
        "core_vs_readout_operator_shift": {
            "coda_sft_repair_prob_delta": round(
                warm_coda_kernel["P_correct_given_wrong"] - base_coda_kernel["P_correct_given_wrong"], 6
            ),
            "coda_sft_surplus_delta": round(
                warm_coda_kernel["positive_repair_surplus"] - base_coda_kernel["positive_repair_surplus"], 6
            ),
            "anchored_rsi_repair_prob_delta": round(
                anchored_coda_kernel["P_correct_given_wrong"] - base_coda_kernel["P_correct_given_wrong"], 6
            ),
            "core_lora_repair_prob_delta": round(
                core_post_kernel["P_correct_given_wrong"] - core_pre_kernel["P_correct_given_wrong"], 6
            ),
            "core_lora_surplus_delta": round(
                core_post_kernel["positive_repair_surplus"] - core_pre_kernel["positive_repair_surplus"], 6
            ),
            "core_lora_lambda2_delta": round(
                core_post_kernel["spectral_lambda2"] - core_pre_kernel["spectral_lambda2"], 6
            ),
        },
        "categorical_operator_approximation_error": {
            "warm_start_sft_vs_base_verifier_op": cat_err_warm,
            "anchored_rsi_vs_base_verifier_op": cat_err_anchored,
        },
        "measured_student_runtime_and_efficiency_cal64": {
            "note": "Actual measured PyTorch Coda-LoRA student runtime (not multiplicative projection).",
            "baseline_400m": {
                "greedy_acc": base_cal_ev["greedy_acc"],
                "eval_wall_s": base_cal_ev["measured_eval_wall_s"],
                "eval_cpu_s": base_cal_ev["measured_eval_cpu_s"],
                "verified_solutions_per_cpu_s": base_cal_ev["verified_solutions_per_cpu_s"],
            },
            "warm_start_sft": {
                "greedy_acc": warm_cal_ev["greedy_acc"],
                "eval_wall_s": warm_cal_ev["measured_eval_wall_s"],
                "eval_cpu_s": warm_cal_ev["measured_eval_cpu_s"],
                "verified_solutions_per_cpu_s": warm_cal_ev["verified_solutions_per_cpu_s"],
            },
            "anchored_rsi_best_gate": {
                "greedy_acc": anchored_cal_ev["greedy_acc"],
                "eval_wall_s": anchored_cal_ev["measured_eval_wall_s"],
                "eval_cpu_s": anchored_cal_ev["measured_eval_cpu_s"],
                "verified_solutions_per_cpu_s": anchored_cal_ev["verified_solutions_per_cpu_s"],
            },
        },
        "theoretical_sufficient_conditions": {
            "bounded_reward_range": "[0, 1]",
            "objective": (
                "L(theta) = L_SFT(theta) + alpha * E[g(x) * KL(q_T(.|x) || p_theta(.|x))] "
                "+ beta * KL(p_0(.|x) || p_theta(.|x))"
            ),
            "assumptions": [
                "A1 (Bounded Reward): R(x, y) in [0, 1].",
                (
                    "A2 (Gated Teacher Surplus): On admitted set G={x: g(x)=1} with mass gamma=P(G), "
                    "teacher q_T satisfies E[R(q_T)-R(p_0)|G] >= Delta_T > 0."
                ),
                "A3 (Distillation Approximation): Optimized student achieves E[KL(q_T || p_theta)|G] <= eps_KL.",
                (
                    "A4 (Anchor Trust Region): KL_to_base penalty beta bounds drift on unadmitted set "
                    "G^c by E[KL(p_0 || p_theta)|G^c] <= eps_anchor(beta)."
                ),
            ],
            "sufficient_condition_inequality": (
                "By Pinsker's inequality (TV <= sqrt(KL/2)) and bounded reward in [0,1], "
                "E[R(p_theta) - R(p_0)] >= gamma * (Delta_T - sqrt(eps_KL / 2)) "
                "- (1 - gamma) * sqrt(eps_anchor(beta) / 2). "
                "Hence strict improvement is guaranteed whenever "
                "gamma * (Delta_T - sqrt(eps_KL / 2)) > (1 - gamma) * sqrt(eps_anchor(beta) / 2), "
                "which requires (i) positive teacher surplus Delta_T > sqrt(eps_KL / 2) on gated inputs "
                "(explaining why unverified moving-ref with Delta_T <= 0 fails), "
                "and (ii) sufficient anchor strength beta keeping eps_anchor(beta) small on "
                "already-correct / unadmitted inputs."
            ),
        },
    }
    (work_dir / "stage_h_compactification.json").write_text(
        json.dumps(stage_h_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # =========================================================================
    # PART 7: STAGE I — PROSPECTIVE CONFIRMATION (128 ORD + 128 OOD, 3 SEEDS!)
    # Candidate selection FROZEN strictly using CAL before touching ORD or OOD!
    # =========================================================================
    # Pick best moving-ref arm from Stage D using CAL only
    best_moving_d_name = max(
        ("D2_moving_w_frozen_txt", "D4_moving_w_regen_txt", "D5_ema_w_regen_txt"),
        key=lambda k: (stage_d_arms_out[k]["cal_greedy_acc"], stage_d_arms_out[k]["cal_expected_acc"]),
    )
    print(
        f"[Stage I] Frozen CAL selection -> moving_arm={best_moving_d_name}, "
        f"anchored_arm=({best_a},{best_b},gate={best_gate_name})",
        flush=True,
    )

    confirm_seeds = (11, 23, 37)
    arm_seed_evals: dict[str, list[dict[str, Any]]] = {
        "baseline_400m": [],
        "verified_sft": [],
        "fixed_ref_kl": [],
        "moving_ref_kl": [],
        "anchored_rsi": [],
    }

    # Evaluate deterministic baseline once across ORD128 and OOD128
    _load_trainable(coda, coda_init_state)
    base_ord = eval_coda_on_split(coda, ord_items)
    base_ood = eval_coda_on_split(coda, ood_items)
    base_txt = eval_coda_general_text_nll(coda, text_caches)
    arm_seed_evals["baseline_400m"].append(
        {"seed": 0, "ord": base_ord, "ood": base_ood, "text_nll": base_txt["mean_nll_nats"]}
    )

    for s_val in confirm_seeds:
        # 1. Verified SFT (matched 24 updates from warm-start, alpha=0, beta=0)
        _, st_sft = _train_anchored_rsi(alpha=0.0, beta=0.0, gate_vec=gate_verified, updates=24, fit_seed=s_val)
        _load_trainable(coda, st_sft)
        arm_seed_evals["verified_sft"].append(
            {
                "seed": s_val,
                "ord": eval_coda_on_split(coda, ord_items),
                "ood": eval_coda_on_split(coda, ood_items),
                "text_nll": eval_coda_general_text_nll(coda, text_caches)["mean_nll_nats"],
            }
        )

        # 2. Fixed-ref KL (unverified frozen teacher, 24 updates from warm-start)
        torch.manual_seed(s_val)
        rng_f = random.Random(s_val)
        order_f = list(range(len(train_rich_64)))
        rng_f.shuffle(order_f)
        _load_trainable(coda, best_warm_state)
        opt_f = torch.optim.AdamW(coda.trainable_params(), lr=1e-4, weight_decay=0.01)
        coda.train()
        for step in range(24):
            if step > 0 and (step * 4) % len(train_rich_64) == 0:
                rng_f.shuffle(order_f)
            opt_f.zero_grad()
            sl = torch.tensor(0.0, dtype=torch.float32)
            for j in range(4):
                ri = order_f[(step * 4 + j) % len(train_rich_64)]
                it = train_rich_64[ri]
                ci = r0_onpolicy_idxs[ri]
                s_e, t_e = it["base_cands"][ci], it["prev_cands"][ci]
                s_l, s_lb = _pack_response_logits_for_kl(coda, s_e["h21"], s_e["seq_ids"], s_e["p_len"])
                t_l, t_lb = _teacher_logits_with_state(best_warm_state, t_e)
                sl = sl + response_kl(s_l, t_l, s_lb, t_lb, direction="forward") / 4.0
            sl.backward()
            torch.nn.utils.clip_grad_norm_(coda.trainable_params(), 1.0)
            opt_f.step()
        arm_seed_evals["fixed_ref_kl"].append(
            {
                "seed": s_val,
                "ord": eval_coda_on_split(coda, ord_items),
                "ood": eval_coda_on_split(coda, ood_items),
                "text_nll": eval_coda_general_text_nll(coda, text_caches)["mean_nll_nats"],
            }
        )

        # 3. Moving-ref KL (strictly dispatches on CAL-selected best_moving_d_name!)
        torch.manual_seed(s_val)
        rng_m = random.Random(s_val)
        order_m = list(range(len(train_rich_64)))
        rng_m.shuffle(order_m)
        _load_trainable(coda, best_warm_state)
        ema_m = {k: v.clone() for k, v in best_warm_state.items()}
        opt_m = torch.optim.AdamW(coda.trainable_params(), lr=1e-4, weight_decay=0.01)
        m_idxs = list(r0_onpolicy_idxs)
        use_regen = best_moving_d_name in ("D4_moving_w_regen_txt", "D5_ema_w_regen_txt")
        use_ema = best_moving_d_name == "D5_ema_w_regen_txt"
        for rnd in range(2):
            if rnd == 1 and use_regen:
                m_idxs, _ = _regenerate_on_policy_indices(coda, train_rich_64)
            coda.train()
            for step in range(12):
                gs = rnd * 12 + step
                if gs > 0 and (gs * 4) % len(train_rich_64) == 0:
                    rng_m.shuffle(order_m)
                opt_m.zero_grad()
                sl = torch.tensor(0.0, dtype=torch.float32)
                for j in range(4):
                    ri = order_m[(gs * 4 + j) % len(train_rich_64)]
                    it = train_rich_64[ri]
                    ci = m_idxs[ri]
                    s_e, t_e = it["base_cands"][ci], it["prev_cands"][ci]
                    s_l, s_lb = _pack_response_logits_for_kl(coda, s_e["h21"], s_e["seq_ids"], s_e["p_len"])
                    if use_ema:
                        t_l, t_lb = _teacher_logits_with_state(ema_m, t_e)
                    else:
                        with torch.no_grad():
                            t_l, t_lb = _pack_response_logits_for_kl(coda, t_e["h21"], t_e["seq_ids"], t_e["p_len"])
                    sl = sl + response_kl(s_l, t_l, s_lb, t_lb, direction="forward") / 4.0
                sl.backward()
                torch.nn.utils.clip_grad_norm_(coda.trainable_params(), 1.0)
                opt_m.step()
                if use_ema:
                    _ema_update(ema_m, coda, decay=0.9)
        arm_seed_evals["moving_ref_kl"].append(
            {
                "seed": s_val,
                "ord": eval_coda_on_split(coda, ord_items),
                "ood": eval_coda_on_split(coda, ood_items),
                "text_nll": eval_coda_general_text_nll(coda, text_caches)["mean_nll_nats"],
            }
        )

        # 4. Selected Anchored RSI (CAL-frozen hyperparams & gate)
        _, st_anc = _train_anchored_rsi(
            alpha=best_a, beta=best_b, gate_vec=ADMISSION_GATES[best_gate_name], updates=24, fit_seed=s_val
        )
        _load_trainable(coda, st_anc)
        arm_seed_evals["anchored_rsi"].append(
            {
                "seed": s_val,
                "ord": eval_coda_on_split(coda, ord_items),
                "ood": eval_coda_on_split(coda, ood_items),
                "text_nll": eval_coda_general_text_nll(coda, text_caches)["mean_nll_nats"],
            }
        )
        print(f"[Stage I] Confirmation seed {s_val} complete.", flush=True)

    # Aggregate 3-seed means & compute paired root-bootstrap 95% CIs (averaging per-root outcomes across 3 seeds)
    def _pool_arm(entries: list[dict[str, Any]], split_key: str) -> dict[str, Any]:
        n_r = entries[0][split_key]["roots"]
        per_root_g = [sum(e[split_key]["per_root_greedy"][i] for e in entries) / len(entries) for i in range(n_r)]
        per_root_e = [sum(e[split_key]["per_root_expected"][i] for e in entries) / len(entries) for i in range(n_r)]
        return {
            "roots": n_r,
            "seeds": [e["seed"] for e in entries],
            "greedy_acc_mean": round(sum(per_root_g) / n_r, 6),
            "expected_acc_mean": round(sum(per_root_e) / n_r, 6),
            "measured_eval_wall_s_mean": round(
                sum(e[split_key]["measured_eval_wall_s"] for e in entries) / len(entries), 4
            ),
            "measured_eval_cpu_s_mean": round(
                sum(e[split_key]["measured_eval_cpu_s"] for e in entries) / len(entries), 4
            ),
            "verified_per_cpu_s_mean": round(
                sum(e[split_key]["verified_solutions_per_cpu_s"] for e in entries) / len(entries), 6
            ),
            "_per_root_g": per_root_g,
            "_per_root_e": per_root_e,
        }

    pooled_ord = {k: _pool_arm(v, "ord") for k, v in arm_seed_evals.items()}
    pooled_ood = {k: _pool_arm(v, "ood") for k, v in arm_seed_evals.items()}
    mean_text_nll = {k: round(sum(e["text_nll"] for e in v) / len(v), 6) for k, v in arm_seed_evals.items()}

    # Paired bootstrap CIs for promotion gates
    boot_comparisons = {
        "ordinary_128": {
            "moving_vs_fixed_greedy": _paired_bootstrap_ci(
                pooled_ord["moving_ref_kl"]["_per_root_g"], pooled_ord["fixed_ref_kl"]["_per_root_g"]
            ),
            "anchored_vs_sft_greedy": _paired_bootstrap_ci(
                pooled_ord["anchored_rsi"]["_per_root_g"], pooled_ord["verified_sft"]["_per_root_g"]
            ),
            "anchored_vs_sft_expected": _paired_bootstrap_ci(
                pooled_ord["anchored_rsi"]["_per_root_e"], pooled_ord["verified_sft"]["_per_root_e"]
            ),
            "anchored_vs_base_greedy": _paired_bootstrap_ci(
                pooled_ord["anchored_rsi"]["_per_root_g"], pooled_ord["baseline_400m"]["_per_root_g"]
            ),
            "sft_vs_base_greedy": _paired_bootstrap_ci(
                pooled_ord["verified_sft"]["_per_root_g"], pooled_ord["baseline_400m"]["_per_root_g"]
            ),
        },
        "family_heldout_ood_128": {
            "moving_vs_fixed_greedy": _paired_bootstrap_ci(
                pooled_ood["moving_ref_kl"]["_per_root_g"], pooled_ood["fixed_ref_kl"]["_per_root_g"]
            ),
            "anchored_vs_sft_greedy": _paired_bootstrap_ci(
                pooled_ood["anchored_rsi"]["_per_root_g"], pooled_ood["verified_sft"]["_per_root_g"]
            ),
            "anchored_vs_sft_expected": _paired_bootstrap_ci(
                pooled_ood["anchored_rsi"]["_per_root_e"], pooled_ood["verified_sft"]["_per_root_e"]
            ),
            "anchored_vs_base_greedy": _paired_bootstrap_ci(
                pooled_ood["anchored_rsi"]["_per_root_g"], pooled_ood["baseline_400m"]["_per_root_g"]
            ),
            "sft_vs_base_greedy": _paired_bootstrap_ci(
                pooled_ood["verified_sft"]["_per_root_g"], pooled_ood["baseline_400m"]["_per_root_g"]
            ),
        },
    }

    # Verifier-assisted sequential refinement vs Independent Best-of-N at identical proposal budgets N={1,2,4,8}
    # Using exact anchored_rsi posterior probabilities on ORD128 and baseline_400m repair kernel rate
    anc_ord_p1 = pooled_ord["anchored_rsi"]["_per_root_e"]
    r_est = anchored_coda_kernel["P_correct_given_wrong"]
    budget_cmp = {}
    for n_prop in (1, 2, 4, 8):
        indep_best_of_n = sum(1.0 - (1.0 - p) ** n_prop for p in anc_ord_p1) / len(anc_ord_p1)
        ver_seq_n = sum(1.0 - (1.0 - p) * ((1.0 - r_est) ** (n_prop - 1)) for p in anc_ord_p1) / len(anc_ord_p1)
        budget_cmp[f"budget_N{n_prop}"] = {
            "proposals": n_prop,
            "independent_best_of_N_expected": round(indep_best_of_n, 6),
            "verifier_assisted_seq_expected": round(ver_seq_n, 6),
            "seq_minus_indep_delta": round(ver_seq_n - indep_best_of_n, 6),
        }

    # Evaluate strict promotion criteria
    gate_moving_beats_fixed = boot_comparisons["ordinary_128"]["moving_vs_fixed_greedy"]["excludes_zero_positive"]
    gate_anchored_beats_sft = boot_comparisons["ordinary_128"]["anchored_vs_sft_greedy"]["excludes_zero_positive"]
    gate_text_retained = (mean_text_nll["anchored_rsi"] - mean_text_nll["baseline_400m"]) <= 0.35
    promote_rsi = bool(gate_moving_beats_fixed and gate_anchored_beats_sft and gate_text_retained)

    source_unchanged = file_sha256(native_400m_path) == ALEPH_400M_SHA256

    stage_i_receipt = {
        "schema": "dg-rsi-04.stage_i_prospective_confirmation.v1",
        "source_sha256": ALEPH_400M_SHA256,
        "source_unchanged_after_run": source_unchanged,
        "frozen_cal_selection": {
            "moving_arm": best_moving_d_name,
            "anchored_alpha": best_a,
            "anchored_beta": best_b,
            "anchored_gate": best_gate_name,
        },
        "training_seeds": list(confirm_seeds),
        "ordinary_128": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in pooled_ord.items()},
        "family_heldout_ood_128": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in pooled_ood.items()
        },
        "general_text_nll_retention": mean_text_nll,
        "paired_root_bootstrap_95ci": boot_comparisons,
        "verifier_seq_vs_independent_best_of_N_ord128": budget_cmp,
        "promotion_gates": {
            "moving_beats_fixed_ord128_ci95": gate_moving_beats_fixed,
            "anchored_beats_sft_ord128_ci95": gate_anchored_beats_sft,
            "general_text_nll_retained_within_0_35_nats": gate_text_retained,
            "promote_anchored_rsi_over_sft": promote_rsi,
            "verdict": (
                "promote_anchored_rsi"
                if promote_rsi
                else "retain_verified_sft_as_principal_baseline_preserve_negative_promotion_gate"
            ),
        },
    }
    (work_dir / "stage_i_prospective_confirmation.json").write_text(
        json.dumps(stage_i_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[Stage I] CONFIRMATION COMPLETE | ORD128 base={pooled_ord['baseline_400m']['greedy_acc_mean']:.4f} "
        f"sft={pooled_ord['verified_sft']['greedy_acc_mean']:.4f} "
        f"fixed={pooled_ord['fixed_ref_kl']['greedy_acc_mean']:.4f} "
        f"moving={pooled_ord['moving_ref_kl']['greedy_acc_mean']:.4f} "
        f"anchored={pooled_ord['anchored_rsi']['greedy_acc_mean']:.4f} | "
        f"promote={promote_rsi}",
        flush=True,
    )
    return {
        "stage_c": stage_c_receipt,
        "stage_d": stage_d_receipt,
        "stage_e": stage_e_receipt,
        "stage_h": stage_h_receipt,
        "stage_i": stage_i_receipt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-400m", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--stage-b-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reuse-stage-c", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    run_stages_cdehi(
        native_400m_path=args.native_400m,
        tokenizer_path=args.tokenizer,
        stage_b_dir=args.stage_b_dir,
        work_dir=args.work_dir,
        repo_root=root,
        threads=args.threads,
        reuse_stage_c=args.reuse_stage_c,
    )


if __name__ == "__main__":
    main()
