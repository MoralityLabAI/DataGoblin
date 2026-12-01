"""End-to-end DG-RSI-03 runner: custody, teacher headroom, arms A-I, compactification & BPD."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from aleph_model import AlephConfig, AlephLoRA, load_aleph_bf16, make_schedule
from bank import LABELS, MenuItem, build_banks
from config import ARMS, ProtocolConfig, verify_and_stage_checkpoint
from extensions import (
    _choice_ids,
    bpd_adaptive_depth_study,
    compactification_analysis,
    evaluate_refinement_chain,
    score_menu,
)
from response_kl import response_kl
from tokenizers import Tokenizer
from torch.nn import functional as F


def _teacher_prompt(item: MenuItem, ref_idx: int) -> str:
    head = item.prompt.rsplit("Answer:", 1)[0]
    return f"{head}Reference attempt: {LABELS[ref_idx]}.\nVerify and give final letter.\nAnswer:"


def _eval_split(model: AlephLoRA, tok, items: list[MenuItem], choice_ids: list[int],
                reasoning: int = 2, max_len: int = 256) -> dict:
    per_root = []
    for item in items:
        p, _, _, _ = score_menu(model, tok, item.prompt, reasoning, choice_ids, max_len)
        pred = int(np.argmax(p))
        per_root.append(float(item.verify_choice(pred)))
    arr = np.array(per_root)
    return {"accuracy": float(arr.mean()), "per_root": per_root, "n": len(items)}


def _paired_bootstrap(a: list[float], b: list[float], seed: int = 20261201, draws: int = 1000) -> list[float]:
    diff = np.array(a) - np.array(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(draws, len(diff)))
    means = diff[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _lora_snap(model: AlephLoRA) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def _lora_load(model: AlephLoRA, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap:
                p.copy_(snap[n])


def _encode_pair(tok, prompt: str, resp_tok: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    pids = tok.encode(prompt, add_special_tokens=False).ids
    if len(pids) > max_len - 2:
        pids = pids[-(max_len - 2):]
    ids = torch.tensor([[*pids, resp_tok]], dtype=torch.long)
    labels = torch.tensor([[-100] * len(pids) + [resp_tok]], dtype=torch.long)
    return ids, labels


def train_arm(
    arm: str,
    model: AlephLoRA,
    base_lora: dict[str, torch.Tensor],
    tok,
    train_items: list[MenuItem],
    choice_ids: list[int],
    cfg: ProtocolConfig,
    *,
    kl_direction: str = "forward",
    kl_alpha: float = 0.5,
    updates: int | None = None,
) -> dict:
    """Train one arm from identical initial LoRA state, logging exact compute and token accounting."""
    _lora_load(model, base_lora)
    model.train()
    opt = torch.optim.AdamW(model.lora_parameters(), lr=cfg.lr, weight_decay=0.0)
    rng = random.Random(cfg.seed)
    total_updates = updates or cfg.updates_per_arm
    rounds = cfg.rounds
    per_round = max(1, total_updates // rounds)
    reasoning = 1 if arm == "H_nonrecurrent_matched" else 2
    micro_reps = 2 if arm == "H_nonrecurrent_matched" else 1
    sched = make_schedule(model.cfg, reasoning=reasoning, answer=1)

    acct = {
        "training_tokens": 0,
        "rollout_tokens": 0,
        "teacher_forward_passes": 0,
        "verifier_calls": 0,
        "actual_recurrent_passes": 0,
        "optimizer_updates": 0,
        "wall_seconds": 0.0,
    }
    t0 = time.monotonic()
    teacher_snap = copy.deepcopy(base_lora)
    # Moving/verified references refreshed between rounds
    ref_map: dict[str, int] = {}

    for _rnd in range(rounds):
        # Freeze teacher at round start; refresh moving references if applicable
        if arm in ("C_moving_ref", "F_verified_moving_ref", "G_moving_ref_latent",
                   "H_nonrecurrent_matched", "I_mixed_sft_kl"):
            teacher_snap = _lora_snap(model)
            model.eval()
            for item in train_items:
                p, _, ntok, nvis = score_menu(model, tok, item.prompt, reasoning, choice_ids, cfg.max_seq_len)
                acct["rollout_tokens"] += ntok
                acct["actual_recurrent_passes"] += nvis
                if arm == "F_verified_moving_ref":
                    order = np.argsort(p)[::-1]
                    chosen = int(order[0])
                    for cand in order[:2]:
                        acct["verifier_calls"] += 1
                        if item.verify_choice(int(cand)):
                            chosen = int(cand)
                            break
                    else:
                        chosen = (item.fixed_reference_index if item.fixed_reference_index is not None
                                  else item.gold_index)
                    ref_map[item.root] = chosen
                else:
                    ref_map[item.root] = int(np.argmax(p))
            model.train()
        elif arm == "B_fixed_ref":
            for item in train_items:
                ref_map[item.root] = item.prior_failed_index if item.prior_failed_index is not None else 0
        elif arm == "D_shuffled_ref":
            idxs = [rng.randrange(4) for _ in train_items]
            rng.shuffle(idxs)
            for item, idx in zip(train_items, idxs, strict=True):
                ref_map[item.root] = idx
        elif arm == "E_verified_fixed_ref":
            for item in train_items:
                ref_map[item.root] = (item.fixed_reference_index if item.fixed_reference_index is not None
                                      else item.gold_index)

        for _step in range(per_round):
            opt.zero_grad()
            total_loss_val = 0.0
            for _m in range(micro_reps):
                item = rng.choice(train_items)
                if arm == "A_sft":
                    resp_tok = choice_ids[item.gold_index]
                    s_ids, s_lbl = _encode_pair(tok, item.prompt, resp_tok, cfg.max_seq_len)
                    s_logits, _ = model(s_ids, sched)
                    loss = F.cross_entropy(s_logits[0, -2:-1].float(), torch.tensor([resp_tok]))
                    acct["training_tokens"] += s_ids.shape[1]
                    acct["actual_recurrent_passes"] += len(sched)
                    acct["verifier_calls"] += 1
                else:
                    # Sample response token from current student (or gold for SFT component)
                    student_snap = _lora_snap(model)
                    model.eval()
                    with torch.no_grad():
                        sp, _, ntok, nvis = score_menu(model, tok, item.prompt, reasoning, choice_ids, cfg.max_seq_len)
                    acct["rollout_tokens"] += ntok
                    acct["actual_recurrent_passes"] += nvis
                    sampled_idx = int(np.argmax(sp)) if rng.random() < 0.7 else rng.randrange(4)
                    resp_tok = choice_ids[sampled_idx]
                    s_ids, s_lbl = _encode_pair(tok, item.prompt, resp_tok, cfg.max_seq_len)
                    t_prompt = _teacher_prompt(item, ref_map.get(item.root, 0))
                    t_ids, t_lbl = _encode_pair(tok, t_prompt, resp_tok, cfg.max_seq_len)

                    # Frozen teacher forward
                    _lora_load(model, teacher_snap)
                    with torch.no_grad():
                        t_logits, _ = model(t_ids, sched)
                    acct["teacher_forward_passes"] += 1
                    acct["actual_recurrent_passes"] += len(sched)

                    # Student forward & response_kl
                    _lora_load(model, student_snap)
                    model.train()
                    s_logits, _ = model(s_ids, sched)
                    acct["training_tokens"] += s_ids.shape[1]
                    acct["actual_recurrent_passes"] += len(sched)
                    kl_loss = response_kl(s_logits, t_logits, s_lbl, t_lbl, direction=kl_direction)
                    if arm == "I_mixed_sft_kl":
                        g_tok = choice_ids[item.gold_index]
                        g_ids, _ = _encode_pair(tok, item.prompt, g_tok, cfg.max_seq_len)
                        g_logits, _ = model(g_ids, sched)
                        sft_loss = F.cross_entropy(g_logits[0, -2:-1].float(), torch.tensor([g_tok]))
                        acct["training_tokens"] += g_ids.shape[1]
                        acct["actual_recurrent_passes"] += len(sched)
                        acct["verifier_calls"] += 1
                        loss = (1.0 - kl_alpha) * sft_loss + kl_alpha * kl_loss
                    else:
                        loss = kl_loss
                (loss / micro_reps).backward()
                total_loss_val += float(loss.item()) / micro_reps
            opt.step()
            acct["optimizer_updates"] += 1

    model.eval()
    acct["wall_seconds"] = time.monotonic() - t0
    acct["final_lora"] = _lora_snap(model)
    return acct


def run_experiment(source_dir: Path, work_dir: Path, out_json: Path, cfg: ProtocolConfig) -> dict:
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    custody = verify_and_stage_checkpoint(source_dir, work_dir / "checkpoint_copy")
    banks = build_banks(cfg, work_dir / "banks")
    tok = Tokenizer.from_file(str(work_dir / "checkpoint_copy" / "tokenizer.json"))
    choice_ids = _choice_ids(tok)
    model = load_aleph_bf16(work_dir / "checkpoint_copy" / "model.safetensors",
                            AlephConfig(), lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha)
    model.eval()
    base_lora = _lora_snap(model)
    peak_rss = max(peak_rss, proc.memory_info().rss)

    # Stage 3: Teacher headroom qualification on calibration split
    cache_dir = work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hr_path = cache_dir / "headroom.json"
    if hr_path.exists():
        headroom = json.loads(hr_path.read_text(encoding="utf-8"))
        cal_gain_pp = headroom["gain_1_to_4_pp"]
    else:
        t_head0 = time.monotonic()
        headroom = evaluate_refinement_chain(model, tok, banks["calibration"], choice_ids,
                                             cfg.headroom_attempts, reasoning=2, max_len=cfg.max_seq_len)
        headroom["wall_seconds"] = time.monotonic() - t_head0
        cal_gain_pp = 100.0 * (headroom["attempts"]["4"] - headroom["attempts"]["1"])
        headroom["gain_1_to_4_pp"] = cal_gain_pp
        headroom["unguided_gate_passed"] = cal_gain_pp >= cfg.headroom_gate_pp
        hr_path.write_text(json.dumps(headroom, indent=2), encoding="utf-8")
    print(f"Teacher headroom 1->4: {cal_gain_pp:.2f} pp (gate={headroom['unguided_gate_passed']})", flush=True)

    # Calibrate KL direction and mixture alpha on calibration split only
    kl_path = cache_dir / "kl_cal.json"
    if kl_path.exists():
        cal_sweep = json.loads(kl_path.read_text(encoding="utf-8"))
    else:
        cal_sweep = []
        for direction in cfg.kl_directions:
            for alpha in cfg.kl_alphas:
                res = train_arm("I_mixed_sft_kl", model, base_lora, tok, banks["train"], choice_ids, cfg,
                                kl_direction=direction, kl_alpha=alpha, updates=max(8, cfg.updates_per_arm // 2))
                ev = _eval_split(model, tok, banks["calibration"][:16], choice_ids,
                                 reasoning=2, max_len=cfg.max_seq_len)
                cal_sweep.append({"direction": direction, "alpha": alpha, "cal_accuracy": ev["accuracy"],
                                  "wall_s": res["wall_seconds"]})
        kl_path.write_text(json.dumps(cal_sweep, indent=2), encoding="utf-8")
    best_kl = max(cal_sweep, key=lambda r: r["cal_accuracy"])

    # Stage 4: Matched training tournament (Arms A-I)
    arm_results = {}
    arm_snaps = {}
    for arm in ARMS:
        arm_json = cache_dir / f"{arm}.json"
        arm_pt = cache_dir / f"{arm}.pt"
        if arm_json.exists() and arm_pt.exists():
            arm_results[arm] = json.loads(arm_json.read_text(encoding="utf-8"))
            arm_snaps[arm] = torch.load(arm_pt, map_location="cpu", weights_only=True)
        else:
            t_a = time.monotonic()
            res = train_arm(arm, model, base_lora, tok, banks["train"], choice_ids, cfg,
                            kl_direction=best_kl["direction"], kl_alpha=best_kl["alpha"])
            snap = res.pop("final_lora")
            arm_snaps[arm] = snap
            _lora_load(model, snap)
            eval_r = 1 if arm == "H_nonrecurrent_matched" else 2
            ev_ord = _eval_split(model, tok, banks["ordinary_test"], choice_ids,
                                 reasoning=eval_r, max_len=cfg.max_seq_len)
            ev_fam = _eval_split(model, tok, banks["family_heldout"], choice_ids,
                                 reasoning=eval_r, max_len=cfg.max_seq_len)
            ev_cal = _eval_split(model, tok, banks["calibration"], choice_ids,
                                 reasoning=eval_r, max_len=cfg.max_seq_len)
            arm_results[arm] = {
                "accounting": res,
                "calibration": {"accuracy": ev_cal["accuracy"], "n": ev_cal["n"]},
                "ordinary_test": ev_ord,
                "family_heldout": ev_fam,
                "total_wall_s": time.monotonic() - t_a,
            }
            arm_json.write_text(json.dumps(arm_results[arm], indent=2), encoding="utf-8")
            torch.save(snap, arm_pt)
        peak_rss = max(peak_rss, proc.memory_info().rss)
        ev_ord, ev_fam = arm_results[arm]["ordinary_test"], arm_results[arm]["family_heldout"]
        res = arm_results[arm]["accounting"]
        print(f"{arm}: ord={ev_ord['accuracy']:.3f} fam={ev_fam['accuracy']:.3f} wall={res['wall_seconds']:.1f}s",
              flush=True)

    # Paired root-bootstrap intervals vs SFT (A) and Fixed-Ref (B)
    for arm in ARMS:
        for split in ("ordinary_test", "family_heldout"):
            arm_results[arm][split]["ci_vs_sft"] = _paired_bootstrap(
                arm_results[arm][split]["per_root"], arm_results["A_sft"][split]["per_root"])
            arm_results[arm][split]["ci_vs_fixed"] = _paired_bootstrap(
                arm_results[arm][split]["per_root"], arm_results["B_fixed_ref"][split]["per_root"])
    for arm in ARMS:
        for split in ("ordinary_test", "family_heldout"):
            del arm_results[arm][split]["per_root"]

    # Stage 5: Compactification Theory extension (best recursive arm vs frozen teacher)
    best_rec = max(("C_moving_ref", "F_verified_moving_ref", "G_moving_ref_latent", "I_mixed_sft_kl"),
                   key=lambda a: arm_results[a]["calibration"]["accuracy"])
    _lora_load(model, arm_snaps[best_rec])
    compact = compactification_analysis(model, base_lora, tok, banks["ordinary_test"][:24],
                                        choice_ids, cfg.compression_factors, cfg.max_seq_len)

    # Stage 6: BPD & adaptive-depth extension
    bpd = bpd_adaptive_depth_study(model, tok, banks["calibration"][:32], banks["ordinary_test"][:32],
                                   choice_ids, cfg.max_seq_len)
    peak_rss = max(peak_rss, proc.memory_info().rss)

    report = {
        "schema": "dg-rsi-03.report.v1",
        "evidence_class": "real_weight_aleph_1b_step39_lora_cpu",
        "protocol": cfg.to_dict(),
        "checkpoint_custody": custody,
        "bank": {k: (len(v) if isinstance(v, list) else v) for k, v in banks.items()},
        "teacher_headroom": headroom,
        "kl_calibration": {"sweep": cal_sweep, "selected": best_kl},
        "arms": arm_results,
        "best_recursive_arm": best_rec,
        "compactification": compact,
        "bpd_adaptive_depth": bpd,
        "peak_rss_gib": peak_rss / 2**30,
        "torch_version": torch.__version__,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path,
                    default=Path(r"C:\Users\patri\.gemini\antigravity\scratch\aleph-direct-a-10m-v2-upload"))
    ap.add_argument("--work", type=Path,
                    default=Path(r"C:\Users\patri\.gemini\antigravity\scratch\rsi03\run_smoke"))
    ap.add_argument("--out", type=Path,
                    default=Path(r"C:\Users\patri\.gemini\antigravity\scratch\rsi03\rsi03_smoke.json"))
    ap.add_argument("--train-roots", type=int, default=32)
    ap.add_argument("--cal-roots", type=int, default=64)
    ap.add_argument("--eval-roots", type=int, default=32)
    ap.add_argument("--updates", type=int, default=16)
    a = ap.parse_args()
    cfg = ProtocolConfig(train_roots=a.train_roots, cal_roots=a.cal_roots,
                         eval_roots=a.eval_roots, updates_per_arm=a.updates)
    run_experiment(a.source, a.work, a.out, cfg)


if __name__ == "__main__":
    main()
