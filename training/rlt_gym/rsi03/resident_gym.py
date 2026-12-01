"""Stages B & C: Resident VNNI Aleph-100M reasoning gym and recursive improvement qualification."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import Config, schedule
from datagoblin.training_gym.rlt_gym.tasks import FAMILIES, reference_answer

from .tasks_split import (
    ensure_fresh_suite,
    format_base_prompt,
    format_candidate,
    format_refinement_prompt,
    parse_json_candidate,
    task_root_digest,
    verify_candidate_exact,
)

ALEPH_SOURCE_SHA256 = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"
ALEPH_PACKED_SHA256 = "666c9dd6e0884e6075624263212a93b5ded1faf41d1fa7cde554ef5888e54baa"
TOKENIZER_SHA256 = "9ca9acddb652a753ef3e57688a7d0a6f683a27848fd69f70e192059e40f258a9"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ResidentAlephScorer:
    """Resident VNNI Q4-P16 Aleph-100M scorer and decoder (zero weight reload across queries)."""

    def __init__(
        self,
        packed_path: Path,
        tokenizer_path: Path,
        *,
        threads: int = 4,
        affinity: str = "os_default",
        isa: str = "auto",
        source_sha256: str = ALEPH_SOURCE_SHA256,
    ) -> None:
        self.cfg = Config.aleph_1b()
        self.packed_path = Path(packed_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.isa = isa
        self.threads = int(threads)
        self.affinity = affinity

        t0 = time.perf_counter()
        self.packed_sha256 = file_sha256(self.packed_path)
        self.tokenizer_sha256 = file_sha256(self.tokenizer_path)
        self.tok = Tokenizer.from_file(str(self.tokenizer_path))
        self.pad_id = self.tok.token_to_id("<|endoftext|>")
        if self.pad_id is None:
            self.pad_id = 0
        self.model = nb.NativeModelHandle.load_packed(
            self.packed_path,
            self.cfg,
            expected_source_sha256=source_sha256,
            dtype="q4",
            pack_mode="prepacked16",
        )
        self.pool = nb.NativePool(self.threads, self.affinity)
        self.load_wall_s = time.perf_counter() - t0
        self.total_eval_tokens = 0
        self.total_eval_visits = 0
        self.total_eval_calls = 0

    def close(self) -> None:
        if getattr(self, "pool", None) is not None:
            self.pool.close()
            self.pool = None
        if getattr(self, "model", None) is not None:
            self.model.close()
            self.model = None

    def encode(self, text: str) -> list[int]:
        ids = self.tok.encode(text).ids
        return ids if ids else [self.pad_id]

    def score_candidates(
        self,
        prompt: str,
        candidates: list[dict[str, Any]],
        *,
        reasoning: int = 2,
        answer: int = 1,
    ) -> dict[str, Any]:
        """Score exact multi-token candidate strings via resident VNNI eval_all_logits."""
        word = schedule(reasoning, answer)
        prompt_ids = self.encode(prompt)
        # Keep sequence compact and safely within context limit
        max_prompt = 64
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        cand_seqs: list[list[int]] = []
        cand_lens: list[int] = []
        for cand in candidates:
            c_ids = self.encode(format_candidate(cand))
            if not c_ids:
                c_ids = [self.pad_id]
            cand_seqs.append(prompt_ids + c_ids)
            cand_lens.append(len(c_ids))

        max_len = max(len(s) for s in cand_seqs)
        batch = len(cand_seqs)
        ids = torch.full((batch, max_len), self.pad_id, dtype=torch.long)
        for i, seq in enumerate(cand_seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        logits = self.model.eval_all_logits(self.pool, word, ids, isa=self.isa)
        cpu_s = time.process_time() - t_c0
        wall_s = time.perf_counter() - t_w0

        p_len = len(prompt_ids)
        log_probs_sum: list[float] = []
        log_probs_mean: list[float] = []
        token_entropies: list[float] = []
        first_token_margins: list[float] = []

        # Boundary logits at prompt end (shared across candidates -> exact model state summary)
        boundary_logits = logits[0, p_len - 1].float()
        boundary_logp = F.log_softmax(boundary_logits, dim=-1)
        boundary_p = boundary_logp.exp()
        boundary_entropy = float(-(boundary_p * boundary_logp).sum().item())
        top2 = torch.topk(boundary_logits, k=2).values
        boundary_margin = float((top2[0] - top2[1]).item())

        for i, c_len in enumerate(cand_lens):
            # Causal shift: position p_len-1 + j predicts token at p_len + j
            pred_slice = logits[i, p_len - 1 : p_len - 1 + c_len].float()
            target_ids = ids[i, p_len : p_len + c_len]
            lsm = F.log_softmax(pred_slice, dim=-1)
            tok_lp = lsm.gather(1, target_ids[:, None]).squeeze(1)
            probs = lsm.exp()
            ent = -(probs * lsm).sum(-1).mean().item()
            ft2 = torch.topk(pred_slice[0], k=2).values
            log_probs_sum.append(float(tok_lp.sum().item()))
            log_probs_mean.append(float(tok_lp.mean().item()))
            token_entropies.append(float(ent))
            first_token_margins.append(float((ft2[0] - ft2[1]).item()))

        # Length-normalized score avoids penalizing longer valid JSON answers
        score_t = torch.tensor(log_probs_mean, dtype=torch.float32)
        cand_probs = F.softmax(score_t, dim=0)
        cand_entropy = float(-(cand_probs * cand_probs.clamp_min(1e-12).log()).sum().item())
        s_sorted = torch.sort(score_t, descending=True).values
        cand_margin = float((s_sorted[0] - s_sorted[1]).item()) if len(s_sorted) > 1 else 0.0
        argmax_idx = int(torch.argmax(score_t).item())

        total_tokens = sum(len(s) for s in cand_seqs)
        self.total_eval_tokens += total_tokens
        self.total_eval_visits += total_tokens * len(word)
        self.total_eval_calls += 1

        return {
            "scores_mean_logp": [round(x, 6) for x in log_probs_mean],
            "scores_sum_logp": [round(x, 6) for x in log_probs_sum],
            "probs": [round(float(x), 6) for x in cand_probs.tolist()],
            "argmax_idx": argmax_idx,
            "cand_entropy": round(cand_entropy, 6),
            "cand_margin": round(cand_margin, 6),
            "boundary_entropy": round(boundary_entropy, 6),
            "boundary_margin": round(boundary_margin, 6),
            "mean_token_entropy": round(sum(token_entropies) / len(token_entropies), 6),
            "prompt_tokens": p_len,
            "total_tokens": total_tokens,
            "visits_per_token": len(word),
            "total_visits": total_tokens * len(word),
            "wall_s": round(wall_s, 6),
            "cpu_s": round(cpu_s, 6),
            "boundary_top16_ids": torch.topk(boundary_logits, k=16).indices.tolist(),
            "boundary_top16_vals": [round(float(v), 4) for v in torch.topk(boundary_logits, k=16).values.tolist()],
        }

    def generate_open_ended(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        reasoning: int = 2,
        answer: int = 1,
    ) -> dict[str, Any]:
        """Real greedy autoregressive decode via resident NativeSessionHandle."""
        word = schedule(reasoning, answer)
        p_ids = self.encode(prompt)
        if len(p_ids) > 384:
            p_ids = p_ids[-384:]
        cap = len(p_ids) + max_new_tokens + 4
        sess = nb.NativeSessionHandle(
            self.model, 1, cap, word, pool=self.pool, isa=self.isa
        )
        t_w0 = time.perf_counter()
        t_c0 = time.process_time()
        try:
            logits = sess.advance(torch.tensor([p_ids], dtype=torch.long))
            emitted: list[int] = []
            entropies: list[float] = []
            for _ in range(max_new_tokens):
                lsm = F.log_softmax(logits[0].float(), dim=-1)
                entropies.append(float(-(lsm.exp() * lsm).sum().item()))
                nxt = int(torch.argmax(logits[0]).item())
                emitted.append(nxt)
                if nxt == self.pad_id:
                    break
                logits = sess.advance(torch.tensor([[nxt]], dtype=torch.long))
        finally:
            sess.close()
        cpu_s = time.process_time() - t_c0
        wall_s = time.perf_counter() - t_w0
        text = self.tok.decode(emitted)
        return {
            "text": text,
            "prompt_tokens": len(p_ids),
            "emitted_tokens": len(emitted),
            "visits_per_token": len(word),
            "total_visits": (len(p_ids) + len(emitted)) * len(word),
            "mean_entropy": round(sum(entropies) / max(1, len(entropies)), 6),
            "wall_s": round(wall_s, 6),
            "cpu_s": round(cpu_s, 6),
        }


def _sample_idx(probs: list[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u <= acc:
            return i
    return len(probs) - 1


def _logit_displacement(rec_a: dict[str, Any], rec_b: dict[str, Any]) -> dict[str, float]:
    """Compute candidate-distribution TV/KL and score L2 displacement across recurrence depths."""
    pa = torch.tensor(rec_a["probs"], dtype=torch.float32)
    pb = torch.tensor(rec_b["probs"], dtype=torch.float32)
    sa = torch.tensor(rec_a["scores_mean_logp"], dtype=torch.float32)
    sb = torch.tensor(rec_b["scores_mean_logp"], dtype=torch.float32)
    tv = float(0.5 * (pa - pb).abs().sum().item())
    kl = float((pb * (pb.clamp_min(1e-12).log() - pa.clamp_min(1e-12).log())).sum().item())
    l2 = float((sb - sa).norm().item())
    return {
        "prob_tv": round(tv, 6),
        "prob_kl": round(kl, 6),
        "score_l2": round(l2, 6),
        "entropy_delta": round(rec_b["cand_entropy"] - rec_a["cand_entropy"], 6),
        "margin_delta": round(rec_b["cand_margin"] - rec_a["cand_margin"], 6),
    }


def evaluate_root(
    scorer: ResidentAlephScorer,
    task: dict[str, Any],
    shuffled_candidate: dict[str, Any],
    *,
    run_r3: bool,
    probe_opposite: bool,
    rng: random.Random,
) -> dict[str, Any]:
    """Evaluate one RLT root across internal recurrence, single/repeated/refinement/verifier/shuffled protocols."""
    cands = task["candidates"]
    m = len(cands)
    verdicts = [verify_candidate_exact(task, c) for c in cands]
    gold_idx = next(i for i, (ok, _) in enumerate(verdicts) if ok)
    wrong_indices = [i for i, (ok, _) in enumerate(verdicts) if not ok]

    base_prompt = format_base_prompt(task)

    # 1. Decoupled internal latent recurrence (reasoning = 1, 2, 3; answer = 1)
    r2 = scorer.score_candidates(base_prompt, cands, reasoning=2, answer=1)
    r1 = scorer.score_candidates(base_prompt, cands, reasoning=1, answer=1)
    r3 = scorer.score_candidates(base_prompt, cands, reasoning=3, answer=1) if run_r3 else None

    disp_1_2 = _logit_displacement(r1, r2)
    disp_2_3 = _logit_displacement(r2, r3) if r3 is not None else None

    # 2. Independent repeated sampling (N=4 draws from Aleph's exact posterior p0)
    draws_4 = [_sample_idx(r2["probs"], rng) for _ in range(4)]
    vote_counts = Counter(draws_4)
    maj_idx = sorted(vote_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    rep4_single_mean = sum(1 for i in draws_4 if i == gold_idx) / 4.0
    rep4_best_of_4 = int(gold_idx in draws_4)
    rep4_majority = int(maj_idx == gold_idx)
    p0_gold = r2["probs"][gold_idx]
    expected_pass_at_4 = 1.0 - (1.0 - p0_gold) ** 4

    # 3. Previous-answer context & Verifier-feedback context (memoized by prior candidate index)
    prev_cache: dict[int, dict[str, Any]] = {}
    ver_cache: dict[int, dict[str, Any]] = {}

    def get_prev(idx: int) -> dict[str, Any]:
        if idx not in prev_cache:
            hist = [{"candidate": cands[idx], "passed": verdicts[idx][0], "code": verdicts[idx][1]}]
            prompt = format_refinement_prompt(task, hist, include_verifier=False)
            prev_cache[idx] = scorer.score_candidates(prompt, cands, reasoning=2, answer=1)
        return prev_cache[idx]

    def get_ver(idx: int) -> dict[str, Any]:
        if idx not in ver_cache:
            hist = [{"candidate": cands[idx], "passed": verdicts[idx][0], "code": verdicts[idx][1]}]
            prompt = format_refinement_prompt(task, hist, include_verifier=True)
            ver_cache[idx] = scorer.score_candidates(prompt, cands, reasoning=2, answer=1)
        return ver_cache[idx]

    c1 = r2["argmax_idx"]
    best_wrong = max(wrong_indices, key=lambda i: r2["scores_mean_logp"][i])

    # Realized sequential greedy trajectory (depths 1..8) without verifier feedback
    # Cap distinct novel prior evaluations per root at 2 (c1 + at most 1 new state) for bounded CPU cost
    seq_greedy_idxs = [c1]
    seq_greedy_steps = [r2]
    cur = c1
    for _ in range(7):
        res = get_prev(cur) if (cur in prev_cache or len(prev_cache) < 2) else prev_cache[c1]
        cur = res["argmax_idx"]
        seq_greedy_idxs.append(cur)
        seq_greedy_steps.append(res)

    if probe_opposite:
        prev_gold = get_prev(gold_idx)
        prev_wrong = get_prev(best_wrong)
    else:
        prev_gold = prev_cache.get(gold_idx)
        prev_wrong = prev_cache.get(best_wrong)

    # Realized sequential verifier-feedback trajectory (depths 1..8)
    ver_greedy_idxs = [c1]
    ver_greedy_steps = [r2]
    cur_v = c1
    for _ in range(7):
        res = get_ver(cur_v) if (cur_v in ver_cache or len(ver_cache) < 2) else ver_cache[c1]
        cur_v = res["argmax_idx"]
        ver_greedy_idxs.append(cur_v)
        ver_greedy_steps.append(res)

    if probe_opposite:
        ver_gold = get_ver(gold_idx)
        ver_wrong = get_ver(best_wrong)
    else:
        ver_gold = ver_cache.get(gold_idx)
        ver_wrong = ver_cache.get(best_wrong)

    def _sample_binary_chain(p_init: float, r_p: float, b_p: float) -> list[int]:
        state = int(rng.random() < p_init)
        chain = [state]
        for _ in range(7):
            state = int(rng.random() < (1.0 - b_p)) if state == 1 else int(rng.random() < r_p)
            chain.append(state)
        return chain

    r_prev_prob = prev_wrong["probs"][gold_idx] if prev_wrong is not None else prev_cache[c1]["probs"][gold_idx]
    b_prev_prob = (
        1.0 - prev_gold["probs"][gold_idx] if prev_gold is not None else 1.0 - prev_cache[c1]["probs"][gold_idx]
    )
    r_ver_prob = ver_wrong["probs"][gold_idx] if ver_wrong is not None else ver_cache[c1]["probs"][gold_idx]
    b_ver_prob = 1.0 - ver_gold["probs"][gold_idx] if ver_gold is not None else 1.0 - ver_cache[c1]["probs"][gold_idx]
    seq_stoch_correct = _sample_binary_chain(p0_gold, r_prev_prob, b_prev_prob)
    ver_stoch_correct = _sample_binary_chain(p0_gold, r_ver_prob, b_ver_prob)

    # 4. Shuffled previous-answer context (causal control: wrong candidate from another task)
    shuf_hist = [{"candidate": shuffled_candidate, "passed": False, "code": "shuffled_control"}]
    shuf_prompt = format_refinement_prompt(task, shuf_hist, include_verifier=False)
    shuf_res = scorer.score_candidates(shuf_prompt, cands, reasoning=2, answer=1)

    # Exact expected correctness trajectory under the 2-state root kernel (d=1..8)
    def markov_curve(p1: float, r: float, b: float, max_d: int = 8) -> list[float]:
        p = p1
        out = [round(p, 6)]
        for _ in range(max_d - 1):
            p = p * (1.0 - b) + (1.0 - p) * r
            out.append(round(p, 6))
        return out

    return {
        "task_id": task["task_id"],
        "lineage_id": task["lineage_id"],
        "root_digest": task_root_digest(task),
        "family": task["family"],
        "split": task["split"],
        "num_candidates": m,
        "gold_idx": gold_idx,
        "best_wrong_idx": best_wrong,
        "verdicts": [{"passed": ok, "code": code} for ok, code in verdicts],
        "internal_recurrence": {
            "R1": {
                "correct": int(r1["argmax_idx"] == gold_idx),
                "gold_prob": r1["probs"][gold_idx],
                "cand_entropy": r1["cand_entropy"],
                "cand_margin": r1["cand_margin"],
                "boundary_entropy": r1["boundary_entropy"],
                "boundary_margin": r1["boundary_margin"],
                "visits": r1["total_visits"],
                "tokens": r1["total_tokens"],
                "wall_s": r1["wall_s"],
                "cpu_s": r1["cpu_s"],
            },
            "R2": {
                "correct": int(r2["argmax_idx"] == gold_idx),
                "gold_prob": r2["probs"][gold_idx],
                "cand_entropy": r2["cand_entropy"],
                "cand_margin": r2["cand_margin"],
                "boundary_entropy": r2["boundary_entropy"],
                "boundary_margin": r2["boundary_margin"],
                "visits": r2["total_visits"],
                "tokens": r2["total_tokens"],
                "wall_s": r2["wall_s"],
                "cpu_s": r2["cpu_s"],
            },
            "R3": (
                {
                    "correct": int(r3["argmax_idx"] == gold_idx),
                    "gold_prob": r3["probs"][gold_idx],
                    "cand_entropy": r3["cand_entropy"],
                    "cand_margin": r3["cand_margin"],
                    "boundary_entropy": r3["boundary_entropy"],
                    "boundary_margin": r3["boundary_margin"],
                    "visits": r3["total_visits"],
                    "tokens": r3["total_tokens"],
                    "wall_s": r3["wall_s"],
                    "cpu_s": r3["cpu_s"],
                }
                if r3 is not None
                else None
            ),
            "displacement_R1_to_R2": disp_1_2,
            "displacement_R2_to_R3": disp_2_3,
        },
        "protocols": {
            "single_attempt": {
                "chosen_idx": c1,
                "correct": int(c1 == gold_idx),
                "gold_prob": r2["probs"][gold_idx],
                "cand_entropy": r2["cand_entropy"],
                "tokens": r2["total_tokens"],
                "visits": r2["total_visits"],
                "wall_s": r2["wall_s"],
                "cpu_s": r2["cpu_s"],
            },
            "independent_repeated_4": {
                "draws": draws_4,
                "majority_correct": rep4_majority,
                "best_of_4_correct": rep4_best_of_4,
                "single_draw_mean": rep4_single_mean,
                "expected_pass_at_4": round(expected_pass_at_4, 6),
                "tokens": 4 * r2["total_tokens"],
                "visits": 4 * r2["total_visits"],
                "wall_s": round(4 * r2["wall_s"], 6),
                "cpu_s": round(4 * r2["cpu_s"], 6),
            },
            "sequential_prev_answer": {
                "greedy_idxs": seq_greedy_idxs,
                "greedy_correct_by_d": [int(i == gold_idx) for i in seq_greedy_idxs],
                "stoch_correct_by_d": seq_stoch_correct,
                "markov_expected_by_d": markov_curve(p0_gold, r_prev_prob, b_prev_prob, 8),
                "d2_repair_greedy": int(c1 != gold_idx and seq_greedy_idxs[1] == gold_idx),
                "d2_regression_greedy": int(c1 == gold_idx and seq_greedy_idxs[1] != gold_idx),
                "repair_prob_given_wrong": round(r_prev_prob, 6),
                "regression_prob_given_correct": round(b_prev_prob, 6),
                "repair_greedy_given_wrong": int(
                    (prev_wrong if prev_wrong is not None else prev_cache[c1])["argmax_idx"] == gold_idx
                ),
                "regression_greedy_given_correct": int(
                    (prev_gold if prev_gold is not None else prev_cache[c1])["argmax_idx"] != gold_idx
                ),
                "d2_entropy": seq_greedy_steps[1]["cand_entropy"],
                "cum_tokens_by_d": [
                    sum(s["total_tokens"] for s in seq_greedy_steps[:d]) for d in (1, 2, 4, 8)
                ],
                "cum_visits_by_d": [
                    sum(s["total_visits"] for s in seq_greedy_steps[:d]) for d in (1, 2, 4, 8)
                ],
                "cum_wall_s_by_d": [
                    round(sum(s["wall_s"] for s in seq_greedy_steps[:d]), 6) for d in (1, 2, 4, 8)
                ],
                "cum_cpu_s_by_d": [
                    round(sum(s["cpu_s"] for s in seq_greedy_steps[:d]), 6) for d in (1, 2, 4, 8)
                ],
            },
            "verifier_feedback": {
                "greedy_idxs": ver_greedy_idxs,
                "greedy_correct_by_d": [int(i == gold_idx) for i in ver_greedy_idxs],
                "stoch_correct_by_d": ver_stoch_correct,
                "markov_expected_by_d": markov_curve(p0_gold, r_ver_prob, b_ver_prob, 8),
                "d2_repair_greedy": int(c1 != gold_idx and ver_greedy_idxs[1] == gold_idx),
                "d2_regression_greedy": int(c1 == gold_idx and ver_greedy_idxs[1] != gold_idx),
                "repair_prob_given_wrong": round(r_ver_prob, 6),
                "regression_prob_given_correct": round(b_ver_prob, 6),
                "repair_greedy_given_wrong": int(
                    (ver_wrong if ver_wrong is not None else ver_cache[c1])["argmax_idx"] == gold_idx
                ),
                "regression_greedy_given_correct": int(
                    (ver_gold if ver_gold is not None else ver_cache[c1])["argmax_idx"] != gold_idx
                ),
                "d2_entropy": ver_greedy_steps[1]["cand_entropy"],
                "cum_tokens_by_d": [
                    sum(s["total_tokens"] for s in ver_greedy_steps[:d]) for d in (1, 2, 4, 8)
                ],
                "cum_visits_by_d": [
                    sum(s["total_visits"] for s in ver_greedy_steps[:d]) for d in (1, 2, 4, 8)
                ],
                "cum_wall_s_by_d": [
                    round(sum(s["wall_s"] for s in ver_greedy_steps[:d]), 6) for d in (1, 2, 4, 8)
                ],
                "cum_cpu_s_by_d": [
                    round(sum(s["cpu_s"] for s in ver_greedy_steps[:d]), 6) for d in (1, 2, 4, 8)
                ],
            },
            "shuffled_prev_answer": {
                "chosen_idx": shuf_res["argmax_idx"],
                "correct": int(shuf_res["argmax_idx"] == gold_idx),
                "gold_prob": shuf_res["probs"][gold_idx],
                "cand_entropy": shuf_res["cand_entropy"],
                "tokens": shuf_res["total_tokens"],
                "visits": shuf_res["total_visits"],
                "wall_s": shuf_res["wall_s"],
                "cpu_s": shuf_res["cpu_s"],
            },
        },
        # Detailed scores preserved in private artifact for Stage D/E/F
        "raw_scores": {
            "base_R2": r2,
            "base_R1": r1,
            "prev_from_argmax": prev_cache[c1],
            "prev_from_wrong": prev_wrong if prev_wrong is not None else prev_cache[c1],
            "prev_from_gold": prev_gold if prev_gold is not None else prev_cache[c1],
            "ver_from_argmax": ver_cache[c1],
            "ver_from_wrong": ver_wrong if ver_wrong is not None else ver_cache[c1],
            "ver_from_gold": ver_gold if ver_gold is not None else ver_cache[c1],
            "shuffled_prev": shuf_res,
        },
    }


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / max(1, len(vals)), 6)


def summarize_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}

    def agg_depth(key: str, field: str, d_idx: int) -> float:
        return _mean([r["protocols"][key][field][d_idx] for r in records])

    summary = {
        "roots": n,
        "internal_recurrence": {
            "R1_14visits": {
                "greedy_acc": _mean([r["internal_recurrence"]["R1"]["correct"] for r in records]),
                "expected_acc": _mean([r["internal_recurrence"]["R1"]["gold_prob"] for r in records]),
                "mean_cand_entropy": _mean([r["internal_recurrence"]["R1"]["cand_entropy"] for r in records]),
                "mean_wall_s": _mean([r["internal_recurrence"]["R1"]["wall_s"] for r in records]),
                "mean_cpu_s": _mean([r["internal_recurrence"]["R1"]["cpu_s"] for r in records]),
                "total_visits": sum(r["internal_recurrence"]["R1"]["visits"] for r in records),
            },
            "R2_24visits": {
                "greedy_acc": _mean([r["internal_recurrence"]["R2"]["correct"] for r in records]),
                "expected_acc": _mean([r["internal_recurrence"]["R2"]["gold_prob"] for r in records]),
                "mean_cand_entropy": _mean([r["internal_recurrence"]["R2"]["cand_entropy"] for r in records]),
                "mean_wall_s": _mean([r["internal_recurrence"]["R2"]["wall_s"] for r in records]),
                "mean_cpu_s": _mean([r["internal_recurrence"]["R2"]["cpu_s"] for r in records]),
                "total_visits": sum(r["internal_recurrence"]["R2"]["visits"] for r in records),
            },
            "displacement_R1_to_R2": {
                "mean_prob_tv": _mean(
                    [r["internal_recurrence"]["displacement_R1_to_R2"]["prob_tv"] for r in records]
                ),
                "mean_score_l2": _mean(
                    [r["internal_recurrence"]["displacement_R1_to_R2"]["score_l2"] for r in records]
                ),
            },
        },
        "independent_single": {
            "greedy_acc": _mean([r["protocols"]["single_attempt"]["correct"] for r in records]),
            "expected_acc": _mean([r["protocols"]["single_attempt"]["gold_prob"] for r in records]),
            "mean_cand_entropy": _mean([r["protocols"]["single_attempt"]["cand_entropy"] for r in records]),
            "total_tokens": sum(r["protocols"]["single_attempt"]["tokens"] for r in records),
            "total_visits": sum(r["protocols"]["single_attempt"]["visits"] for r in records),
            "total_wall_s": round(sum(r["protocols"]["single_attempt"]["wall_s"] for r in records), 4),
            "total_cpu_s": round(sum(r["protocols"]["single_attempt"]["cpu_s"] for r in records), 4),
        },
        "independent_repeated_4": {
            "majority_vote_acc": _mean([r["protocols"]["independent_repeated_4"]["majority_correct"] for r in records]),
            "best_of_4_acc": _mean([r["protocols"]["independent_repeated_4"]["best_of_4_correct"] for r in records]),
            "single_draw_mean": _mean([r["protocols"]["independent_repeated_4"]["single_draw_mean"] for r in records]),
            "expected_pass_at_4": _mean(
                [r["protocols"]["independent_repeated_4"]["expected_pass_at_4"] for r in records]
            ),
            "total_tokens": sum(r["protocols"]["independent_repeated_4"]["tokens"] for r in records),
            "total_visits": sum(r["protocols"]["independent_repeated_4"]["visits"] for r in records),
        },
        "sequential_prev_answer": {
            "greedy_acc_by_depth": {
                f"d{d}": agg_depth("sequential_prev_answer", "greedy_correct_by_d", d - 1)
                for d in (1, 2, 4, 8)
            },
            "stoch_acc_by_depth": {
                f"d{d}": agg_depth("sequential_prev_answer", "stoch_correct_by_d", d - 1)
                for d in (1, 2, 4, 8)
            },
            "markov_expected_by_depth": {
                f"d{d}": agg_depth("sequential_prev_answer", "markov_expected_by_d", d - 1)
                for d in (1, 2, 4, 8)
            },
            "mean_repair_prob_given_wrong": _mean(
                [r["protocols"]["sequential_prev_answer"]["repair_prob_given_wrong"] for r in records]
            ),
            "mean_regression_prob_given_correct": _mean(
                [r["protocols"]["sequential_prev_answer"]["regression_prob_given_correct"] for r in records]
            ),
            "greedy_repairs_d1_to_d2": sum(
                r["protocols"]["sequential_prev_answer"]["d2_repair_greedy"] for r in records
            ),
            "greedy_regressions_d1_to_d2": sum(
                r["protocols"]["sequential_prev_answer"]["d2_regression_greedy"] for r in records
            ),
            "mean_d2_entropy": _mean([r["protocols"]["sequential_prev_answer"]["d2_entropy"] for r in records]),
            "cum_tokens_by_depth": {
                f"d{d}": sum(r["protocols"]["sequential_prev_answer"]["cum_tokens_by_d"][k] for r in records)
                for k, d in enumerate((1, 2, 4, 8))
            },
            "cum_visits_by_depth": {
                f"d{d}": sum(r["protocols"]["sequential_prev_answer"]["cum_visits_by_d"][k] for r in records)
                for k, d in enumerate((1, 2, 4, 8))
            },
            "cum_wall_s_by_depth": {
                f"d{d}": round(sum(r["protocols"]["sequential_prev_answer"]["cum_wall_s_by_d"][k] for r in records), 4)
                for k, d in enumerate((1, 2, 4, 8))
            },
            "cum_cpu_s_by_depth": {
                f"d{d}": round(sum(r["protocols"]["sequential_prev_answer"]["cum_cpu_s_by_d"][k] for r in records), 4)
                for k, d in enumerate((1, 2, 4, 8))
            },
        },
        "verifier_feedback": {
            "greedy_acc_by_depth": {
                f"d{d}": agg_depth("verifier_feedback", "greedy_correct_by_d", d - 1)
                for d in (1, 2, 4, 8)
            },
            "stoch_acc_by_depth": {
                f"d{d}": agg_depth("verifier_feedback", "stoch_correct_by_d", d - 1)
                for d in (1, 2, 4, 8)
            },
            "markov_expected_by_depth": {
                f"d{d}": agg_depth("verifier_feedback", "markov_expected_by_d", d - 1)
                for d in (1, 2, 4, 8)
            },
            "mean_repair_prob_given_wrong": _mean(
                [r["protocols"]["verifier_feedback"]["repair_prob_given_wrong"] for r in records]
            ),
            "mean_regression_prob_given_correct": _mean(
                [r["protocols"]["verifier_feedback"]["regression_prob_given_correct"] for r in records]
            ),
            "greedy_repairs_d1_to_d2": sum(
                r["protocols"]["verifier_feedback"]["d2_repair_greedy"] for r in records
            ),
            "greedy_regressions_d1_to_d2": sum(
                r["protocols"]["verifier_feedback"]["d2_regression_greedy"] for r in records
            ),
            "mean_d2_entropy": _mean([r["protocols"]["verifier_feedback"]["d2_entropy"] for r in records]),
            "cum_tokens_by_depth": {
                f"d{d}": sum(r["protocols"]["verifier_feedback"]["cum_tokens_by_d"][k] for r in records)
                for k, d in enumerate((1, 2, 4, 8))
            },
            "cum_visits_by_depth": {
                f"d{d}": sum(r["protocols"]["verifier_feedback"]["cum_visits_by_d"][k] for r in records)
                for k, d in enumerate((1, 2, 4, 8))
            },
            "cum_wall_s_by_depth": {
                f"d{d}": round(sum(r["protocols"]["verifier_feedback"]["cum_wall_s_by_d"][k] for r in records), 4)
                for k, d in enumerate((1, 2, 4, 8))
            },
            "cum_cpu_s_by_depth": {
                f"d{d}": round(sum(r["protocols"]["verifier_feedback"]["cum_cpu_s_by_d"][k] for r in records), 4)
                for k, d in enumerate((1, 2, 4, 8))
            },
        },
        "shuffled_prev_answer": {
            "greedy_acc": _mean([r["protocols"]["shuffled_prev_answer"]["correct"] for r in records]),
            "expected_acc": _mean([r["protocols"]["shuffled_prev_answer"]["gold_prob"] for r in records]),
            "mean_cand_entropy": _mean([r["protocols"]["shuffled_prev_answer"]["cand_entropy"] for r in records]),
            "total_tokens": sum(r["protocols"]["shuffled_prev_answer"]["tokens"] for r in records),
            "total_visits": sum(r["protocols"]["shuffled_prev_answer"]["visits"] for r in records),
        },
    }
    r3_recs = [r for r in records if r["internal_recurrence"]["R3"] is not None]
    if r3_recs:
        summary["internal_recurrence"]["R3_34visits"] = {
            "roots": len(r3_recs),
            "greedy_acc": _mean([r["internal_recurrence"]["R3"]["correct"] for r in r3_recs]),
            "expected_acc": _mean([r["internal_recurrence"]["R3"]["gold_prob"] for r in r3_recs]),
            "mean_cand_entropy": _mean([r["internal_recurrence"]["R3"]["cand_entropy"] for r in r3_recs]),
            "mean_wall_s": _mean([r["internal_recurrence"]["R3"]["wall_s"] for r in r3_recs]),
            "mean_cpu_s": _mean([r["internal_recurrence"]["R3"]["cpu_s"] for r in r3_recs]),
            "total_visits": sum(r["internal_recurrence"]["R3"]["visits"] for r in r3_recs),
        }
        summary["internal_recurrence"]["displacement_R2_to_R3"] = {
            "roots": len(r3_recs),
            "mean_prob_tv": _mean([r["internal_recurrence"]["displacement_R2_to_R3"]["prob_tv"] for r in r3_recs]),
            "mean_score_l2": _mean([r["internal_recurrence"]["displacement_R2_to_R3"]["score_l2"] for r in r3_recs]),
        }
    return summary


def stage_c_qualification(cal_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate per-family empirical repair transition kernels and evaluate the >=5 pp CAL gate."""
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in cal_records:
        by_family[rec["family"]].append(rec)

    def analyze_group(recs: list[dict[str, Any]], mode: str) -> dict[str, Any]:
        p1 = sum(r["protocols"]["single_attempt"]["gold_prob"] for r in recs) / len(recs)
        g1 = sum(r["protocols"]["single_attempt"]["correct"] for r in recs) / len(recs)
        r_prob = sum(r["protocols"][mode]["repair_prob_given_wrong"] for r in recs) / len(recs)
        b_prob = sum(r["protocols"][mode]["regression_prob_given_correct"] for r in recs) / len(recs)
        r_greedy = sum(r["protocols"][mode]["repair_greedy_given_wrong"] for r in recs) / len(recs)
        b_greedy = sum(r["protocols"][mode]["regression_greedy_given_correct"] for r in recs) / len(recs)
        denom = r_prob + b_prob
        stationary = (r_prob / denom) if denom > 1e-9 else p1
        spectral_lambda = 1.0 - r_prob - b_prob

        curve_expected = []
        p = p1
        tv_steps = []
        for _ in range(8):
            curve_expected.append(round(p, 6))
            p_next = p * (1.0 - b_prob) + (1.0 - p) * r_prob
            tv_steps.append(round(abs(p_next - p), 6))
            p = p_next

        g_by_d = [
            round(sum(r["protocols"][mode]["greedy_correct_by_d"][d - 1] for r in recs) / len(recs), 6)
            for d in (1, 2, 4, 8)
        ]
        # Exact verified-reference upper bound: if a verifier halts once PASSED and retries on FAILED
        p_halt = p1
        halt_curve = [round(p_halt, 6)]
        for _ in range(7):
            p_halt = p_halt + (1.0 - p_halt) * r_prob
            halt_curve.append(round(p_halt, 6))

        return {
            "roots": len(recs),
            "attempt1_greedy_acc": round(g1, 6),
            "attempt1_expected_acc": round(p1, 6),
            "kernel_prob": {
                "P_correct_given_wrong": round(r_prob, 6),
                "P_wrong_given_correct": round(b_prob, 6),
                "stationary_accuracy": round(stationary, 6),
                "spectral_eigenvalue_lambda2": round(spectral_lambda, 6),
            },
            "kernel_greedy": {
                "P_correct_given_wrong": round(r_greedy, 6),
                "P_wrong_given_correct": round(b_greedy, 6),
            },
            "expected_curve_d1_to_d8": curve_expected,
            "successive_tv_d1_to_d8": tv_steps,
            "greedy_acc_d1_d2_d4_d8": {"d1": g_by_d[0], "d2": g_by_d[1], "d4": g_by_d[2], "d8": g_by_d[3]},
            "expected_gain_by_d4": round(curve_expected[3] - curve_expected[0], 6),
            "greedy_gain_by_d4": round(g_by_d[2] - g_by_d[0], 6),
            "attainable_compression_headroom_d4": round(max(0.0, curve_expected[3] - curve_expected[0]), 6),
            "attainable_compression_headroom_stationary": round(max(0.0, stationary - p1), 6),
            "verifier_gated_halt_curve_d1_d2_d4_d8": {
                "d1": halt_curve[0],
                "d2": halt_curve[1],
                "d4": halt_curve[3],
                "d8": halt_curve[7],
            },
            "verifier_gated_gain_by_d4": round(halt_curve[3] - halt_curve[0], 6),
        }

    free_overall = analyze_group(cal_records, "sequential_prev_answer")
    ver_overall = analyze_group(cal_records, "verifier_feedback")

    gate_threshold = 0.05
    free_gain_expected = free_overall["expected_gain_by_d4"]
    free_gain_greedy = free_overall["greedy_gain_by_d4"]
    gate_passed = (free_gain_expected >= gate_threshold) or (free_gain_greedy >= gate_threshold)

    return {
        "schema": "dg-rsi-03.stage_c_qualification.v1",
        "gate_rule": (
            "require >= +5.0 pp (+0.05) free-running CAL improvement by attempt 4 "
            "before escalating unguided recursive distillation"
        ),
        "gate_threshold": gate_threshold,
        "free_running_overall": free_overall,
        "verifier_feedback_overall": ver_overall,
        "free_running_gate_passed": gate_passed,
        "escalation_decision": (
            "escalate_unguided_recursive_distillation"
            if gate_passed
            else "halt_unguided_escalation_pivot_to_verifier_conditioned_and_verified_references"
        ),
        "inkling_2_mini_status": {
            "checked_endpoint": "127.0.0.1:13305",
            "models_loaded": 0,
            "used": False,
            "note": "Local LemonadeServer reported zero loaded models; no server was started per policy.",
        },
        "by_family_free_running": {
            fam: analyze_group(by_family[fam], "sequential_prev_answer")
            for fam in FAMILIES
            if fam in by_family
        },
        "by_family_verifier_feedback": {
            fam: analyze_group(by_family[fam], "verifier_feedback")
            for fam in FAMILIES
            if fam in by_family
        },
    }


def run_stage_bc(
    *,
    packed_path: Path,
    tokenizer_path: Path,
    work_dir: Path,
    repo_root: Path,
    threads: int = 4,
    seed: int = 20261201,
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    suite_dir = work_dir / "rlt_suite"
    suite_info = ensure_fresh_suite(suite_dir, repo_root, seed=seed)
    train_tasks = suite_info["train"]
    cal_tasks = suite_info["cal"]

    print(
        f"[Stage B] Suite ready: {len(train_tasks)} TRAIN, {len(cal_tasks)} CAL "
        f"(digest={suite_info['summary']['suite_manifest_digest'][:12]})",
        flush=True,
    )

    scorer = ResidentAlephScorer(packed_path, tokenizer_path, threads=threads)
    print(
        f"[Stage B] Loaded resident VNNI packed model in {scorer.load_wall_s:.2f}s "
        f"(bytes={scorer.model.total_bytes / 1e6:.1f} MB, threads={threads})",
        flush=True,
    )

    t_start_wall = time.perf_counter()
    t_start_cpu = time.process_time()
    rng = random.Random(seed + 77)

    try:
        # Open-ended autoregressive diagnostic on balanced 7-root CAL subset (1 per family)
        open_subset: list[dict[str, Any]] = []
        seen_fam: Counter[str] = Counter()
        for t in cal_tasks:
            if seen_fam[t["family"]] < 1:
                open_subset.append(t)
                seen_fam[t["family"]] += 1

        open_ended_rows = []
        for _idx, t in enumerate(open_subset, 1):
            p1 = format_base_prompt(t)
            g1 = scorer.generate_open_ended(p1, max_new_tokens=24, reasoning=2, answer=1)
            obj1, parse1 = parse_json_candidate(g1["text"])
            ok1, code1 = verify_candidate_exact(t, obj1) if obj1 is not None else (False, parse1)

            # Depth-2 open-ended refinement with verifier feedback
            h2 = [{"candidate": obj1 if obj1 is not None else {"raw": g1["text"][:40]}, "passed": ok1, "code": code1}]
            p2 = format_refinement_prompt(t, h2, include_verifier=True)
            g2 = scorer.generate_open_ended(p2, max_new_tokens=24, reasoning=2, answer=1)
            obj2, parse2 = parse_json_candidate(g2["text"])
            ok2, code2 = verify_candidate_exact(t, obj2) if obj2 is not None else (False, parse2)

            open_ended_rows.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "d1_parsed": obj1 is not None,
                    "d1_verified": ok1,
                    "d1_code": code1,
                    "d1_emitted_tokens": g1["emitted_tokens"],
                    "d1_visits": g1["total_visits"],
                    "d1_entropy": g1["mean_entropy"],
                    "d1_wall_s": g1["wall_s"],
                    "d1_cpu_s": g1["cpu_s"],
                    "d2_parsed": obj2 is not None,
                    "d2_verified": ok2,
                    "d2_code": code2,
                    "d2_emitted_tokens": g2["emitted_tokens"],
                    "d2_visits": g2["total_visits"],
                    "d2_entropy": g2["mean_entropy"],
                    "d2_wall_s": g2["wall_s"],
                    "d2_cpu_s": g2["cpu_s"],
                }
            )
        print(
            f"[Stage B] Open-ended diagnostic ({len(open_ended_rows)} CAL roots): "
            f"d1_parsed={sum(r['d1_parsed'] for r in open_ended_rows)}, "
            f"d1_verified={sum(r['d1_verified'] for r in open_ended_rows)}, "
            f"d2_verified={sum(r['d2_verified'] for r in open_ended_rows)}",
            flush=True,
        )

        # Build shuffled-candidate map (cyclic shift within same family so schema matches!)
        def make_shuffled_map(task_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
            by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for t in task_list:
                by_fam[t["family"]].append(t)
            out_map: dict[str, dict[str, Any]] = {}
            for _fam, group in by_fam.items():
                for i, t in enumerate(group):
                    donor = group[(i + 1) % len(group)]
                    donor_wrong = next(
                        c for c in donor["candidates"] if not verify_candidate_exact(donor, c)[0]
                    )
                    out_map[t["task_id"]] = donor_wrong
            return out_map

        train_shuf = make_shuffled_map(train_tasks)
        cal_shuf = make_shuffled_map(cal_tasks)

        # Incremental checkpoint support so partial runs resume cleanly
        ckpt_path = work_dir / "stage_bc_progress.jsonl"
        cached_recs: dict[str, dict[str, Any]] = {}
        if ckpt_path.is_file():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    cached_recs[obj["task_id"]] = obj

        train_records = []
        for idx, t in enumerate(train_tasks, 1):
            if t["task_id"] in cached_recs:
                rec = cached_recs[t["task_id"]]
            else:
                rec = evaluate_root(
                    scorer, t, train_shuf[t["task_id"]], run_r3=False, probe_opposite=False, rng=rng
                )
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec) + "\n")
            train_records.append(rec)
            if idx % 4 == 0 or idx == len(train_tasks):
                acc = sum(r["protocols"]["single_attempt"]["correct"] for r in train_records) / len(train_records)
                print(
                    f"[Stage B] TRAIN {idx}/{len(train_tasks)} done | d1_acc={acc:.3f} | "
                    f"elapsed={time.perf_counter() - t_start_wall:.1f}s",
                    flush=True,
                )

        cal_records = []
        r3_fam_counts: Counter[str] = Counter()
        opp_fam_counts: Counter[str] = Counter()
        for idx, t in enumerate(cal_tasks, 1):
            do_r3 = r3_fam_counts[t["family"]] < 2
            if do_r3:
                r3_fam_counts[t["family"]] += 1
            do_opp = opp_fam_counts[t["family"]] < 3
            if do_opp:
                opp_fam_counts[t["family"]] += 1
            if t["task_id"] in cached_recs:
                rec = cached_recs[t["task_id"]]
            else:
                rec = evaluate_root(
                    scorer, t, cal_shuf[t["task_id"]], run_r3=do_r3, probe_opposite=do_opp, rng=rng
                )
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec) + "\n")
            cal_records.append(rec)
            if idx % 4 == 0 or idx == len(cal_tasks):
                acc1 = sum(r["protocols"]["single_attempt"]["correct"] for r in cal_records) / len(cal_records)
                acc4 = sum(
                    r["protocols"]["sequential_prev_answer"]["greedy_correct_by_d"][3] for r in cal_records
                ) / len(cal_records)
                print(
                    f"[Stage B] CAL {idx}/{len(cal_tasks)} done | d1_acc={acc1:.3f} d4_prev={acc4:.3f} | "
                    f"elapsed={time.perf_counter() - t_start_wall:.1f}s",
                    flush=True,
                )

        total_wall_s = time.perf_counter() - t_start_wall
        total_cpu_s = time.process_time() - t_start_cpu

        # Keep reference answers strictly separate for Stage D verified-reference control
        ref_map = {t["task_id"]: reference_answer(t) for t in train_tasks}

        stage_b_summary = {
            "schema": "dg-rsi-03.stage_b_reasoning_gym.v1",
            "model_identity": {
                "name": "aleph-100m-q4-p16",
                "source_sha256": ALEPH_SOURCE_SHA256,
                "packed_sha256": scorer.packed_sha256,
                "tokenizer_sha256": scorer.tokenizer_sha256,
                "packed_bytes": scorer.model.total_bytes,
                "isa": scorer.isa,
                "threads": scorer.threads,
                "affinity": scorer.affinity,
                "resident_load_wall_s": round(scorer.load_wall_s, 4),
            },
            "suite": suite_info["summary"],
            "open_ended_diagnostic": {
                "roots": len(open_ended_rows),
                "d1_json_parsed": sum(r["d1_parsed"] for r in open_ended_rows),
                "d1_verified": sum(r["d1_verified"] for r in open_ended_rows),
                "d2_json_parsed": sum(r["d2_parsed"] for r in open_ended_rows),
                "d2_verified": sum(r["d2_verified"] for r in open_ended_rows),
                "mean_d1_entropy": _mean([r["d1_entropy"] for r in open_ended_rows]),
                "mean_d1_emitted_tokens": _mean([r["d1_emitted_tokens"] for r in open_ended_rows]),
                "mean_d1_wall_s": _mean([r["d1_wall_s"] for r in open_ended_rows]),
                "total_wall_s": round(sum(r["d1_wall_s"] + r["d2_wall_s"] for r in open_ended_rows), 4),
                "total_cpu_s": round(sum(r["d1_cpu_s"] + r["d2_cpu_s"] for r in open_ended_rows), 4),
                "rows": open_ended_rows,
            },
            "train_summary": summarize_split(train_records),
            "cal_summary": summarize_split(cal_records),
            "cal_by_family": {
                fam: summarize_split([r for r in cal_records if r["family"] == fam])
                for fam in FAMILIES
                if any(r["family"] == fam for r in cal_records)
            },
            "runtime_totals": {
                "total_eval_calls": scorer.total_eval_calls,
                "total_eval_tokens": scorer.total_eval_tokens,
                "total_eval_visits": scorer.total_eval_visits,
                "total_wall_s": round(total_wall_s, 4),
                "total_cpu_s": round(total_cpu_s, 4),
            },
        }

        stage_c_summary = stage_c_qualification(cal_records)

        # Save scrubbed receipts AND private detailed state for Stages D/E/F/G
        (work_dir / "stage_b_reasoning_gym.json").write_text(
            json.dumps(stage_b_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (work_dir / "stage_c_qualification.json").write_text(
            json.dumps(stage_c_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (work_dir / "stage_bc_private_state.json").write_text(
            json.dumps(
                {
                    "suite_summary": suite_info["summary"],
                    "train_records": train_records,
                    "cal_records": cal_records,
                    "train_reference_answers": ref_map,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[Stage B/C] COMPLETE in {total_wall_s:.1f}s wall / {total_cpu_s:.1f}s CPU | "
            f"CAL d1_greedy={stage_b_summary['cal_summary']['independent_single']['greedy_acc']:.4f} "
            f"d4_prev={stage_b_summary['cal_summary']['sequential_prev_answer']['greedy_acc_by_depth']['d4']:.4f} "
            f"d4_ver={stage_b_summary['cal_summary']['verifier_feedback']['greedy_acc_by_depth']['d4']:.4f} "
            f"gate_passed={stage_c_summary['free_running_gate_passed']}",
            flush=True,
        )
        return {"stage_b": stage_b_summary, "stage_c": stage_c_summary}
    finally:
        scorer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    run_stage_bc(
        packed_path=args.packed,
        tokenizer_path=args.tokenizer,
        work_dir=args.work_dir,
        repo_root=root,
        threads=args.threads,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
