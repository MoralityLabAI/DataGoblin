"""Frozen multi-axis evaluation suite for BG-NESTED-PREREG-01 (no composite score).

Reuses BPD-MATURE-PREREG-01's exact deterministic verifier logic on a strictly disjoint
developmental namespace:
  - bg_smoke:          [50901, 50908]
  - bg_fit_atlas:      [51001, 51064]
  - bg_dev_select:     [52001, 52064]
  - bg_novel_transfer: [53001, 53064]
  - bg_confirm_local:  [54001, 54064] (SEALED unless allow_sealed=True)

Separates:
  1. Format-token NLL (JSON braces, quotes, keys, colon, comma, <|im_end|>)
  2. Decision/answer-only NLL (the actual answer value tokens!)
  3. Correct vs incorrect candidate preference (mean_NLL(wrong_legal) - mean_NLL(gold),
     pairwise win rate, candidate forced-choice accuracy over ALL legal JSON completions)
  4. Greedy exact-match verifier (schema_valid, exact_match, invalid_action_or_id,
     revoked_false_accept, degenerate_loop_rate)
  5. Read-only Floodgates observer spectral & cross-visit cosine stats (sketch_dim=64,
     seed=20261208), strictly stratified allocation_feasibility vs non-arithmetic.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Import exact BPD #438 task generators & deterministic verifier (pure stdlib)
BPD_TASKS_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\BPD-mature-prereg-01\research\bpd_mature_prereg_01\gym")
if str(BPD_TASKS_DIR) not in sys.path:
    sys.path.insert(0, str(BPD_TASKS_DIR))

import tasks as bpd_tasks  # noqa: E402

BG_SPLIT_RANGES: dict[str, tuple[int, int]] = {
    "bg_smoke": (50901, 50908),
    "bg_fit_atlas": (51001, 51064),
    "bg_dev_select": (52001, 52064),
    "bg_novel_transfer": (53001, 53064),
    "bg_confirm_local": (54001, 54064),
}
BG_SEALED_SPLITS = frozenset({"bg_confirm_local"})


def generate_bg_split(split: str, *, allow_sealed: bool = False, items_per_family: int = 1) -> list[bpd_tasks.TaskItem]:
    if split not in BG_SPLIT_RANGES:
        raise ValueError(f"Unknown BG split: {split}")
    if split in BG_SEALED_SPLITS and not allow_sealed:
        raise PermissionError(f"Split {split} is SEALED; pass allow_sealed=True only for final once-only readout.")
    lo, hi = BG_SPLIT_RANGES[split]
    items: list[bpd_tasks.TaskItem] = []
    for seed in range(lo, hi + 1):
        rng = random.Random(seed * 7919 + 31)
        for idx in range(items_per_family):
            items.append(bpd_tasks._gen_allocation_feasibility(rng, seed, split, idx))
            items.append(bpd_tasks._gen_dependency_graph(rng, seed, split, idx))
            items.extend(bpd_tasks._gen_state_tracking_pair(rng, seed, split, idx))
            items.append(bpd_tasks._gen_evidence_staleness(rng, seed, split, idx))
            items.append(bpd_tasks._gen_dedup_provenance(rng, seed, split, idx))
            items.append(bpd_tasks._gen_strict_json_selection(rng, seed, split, idx))
    return items


def legal_candidate_jsons(item: bpd_tasks.TaskItem) -> list[tuple[str, bool]]:
    """Return list of (canonical_json_str, is_gold) covering all legal candidate answers."""
    cands: list[tuple[str, bool]] = []
    if item.family in ("allocation_feasibility", "dependency_graph_reasoning", "evidence_staleness_custody"):
        for lid in item.legal_ids:
            obj = {"pick": lid}
            cands.append((bpd_tasks._compact(obj), obj == item.gold_obj))
    elif item.family == "state_tracking_counterfactual":
        for st in range(4):
            obj = {"state": st}
            cands.append((bpd_tasks._compact(obj), obj == item.gold_obj))
    elif item.family == "dedup_provenance_curation":
        for kc in range(5):
            obj = {"keep_count": kc}
            cands.append((bpd_tasks._compact(obj), obj == item.gold_obj))
    elif item.family == "strict_json_selection":
        tgt = item.gold_obj["target"]
        for dec in ("allow", "deny"):
            obj = {"decision": dec, "target": tgt}
            cands.append((bpd_tasks._compact(obj), obj == item.gold_obj))
    else:
        raise ValueError(f"unknown family: {item.family}")
    assert sum(1 for _, ok in cands if ok) == 1, f"expected exactly 1 gold candidate for {item.item_id}"
    return cands


def _find_value_char_spans(gold_json: str, gold_obj: dict[str, Any]) -> list[tuple[int, int]]:
    """Locate exact character spans of JSON answer VALUES (excluding keys, quotes, braces, commas)."""
    spans: list[tuple[int, int]] = []
    for k, v in gold_obj.items():
        if isinstance(v, str):
            pat = f'"{k}":"{re.escape(v)}"'
            m = re.search(pat, gold_json)
            if m:
                val_s = m.start() + len(k) + 4
                spans.append((val_s, val_s + len(v)))
        else:
            pat = f'"{k}":{re.escape(str(v))}'
            m = re.search(pat, gold_json)
            if m:
                val_s = m.start() + len(k) + 3
                spans.append((val_s, val_s + len(str(v))))
    return spans


def classify_target_tokens_format_vs_decision(tok, prompt: str, gold_json: str, gold_obj: dict[str, Any]) -> tuple[list[int], list[int], list[bool]]:
    """Return (full_ids, target_positions_after_prompt, is_decision_flag_per_target_token).

    Splits completion `gold_json + "<|im_end|>"` into:
      - decision tokens: tokens whose character span overlaps any JSON answer VALUE span
      - format tokens: all remaining completion tokens (braces, quotes, keys, colons, commas, <|im_end|>)
    """
    comp = gold_json + "<|im_end|>"
    p_enc = tok(prompt, add_special_tokens=False)
    full_enc = tok(prompt + comp, add_special_tokens=False, return_offsets_mapping=True)
    p_len = len(p_enc["input_ids"])
    full_ids = full_enc["input_ids"]
    offsets = full_enc["offset_mapping"]
    p_char_len = len(prompt)
    val_spans = [(p_char_len + s, p_char_len + e) for s, e in _find_value_char_spans(gold_json, gold_obj)]

    tgt_pos = []
    is_dec = []
    for pos in range(p_len, len(full_ids)):
        ts, te = offsets[pos]
        dec = any(not (te <= vs or ts >= ve) for vs, ve in val_spans) if te > ts else False
        tgt_pos.append(pos)
        is_dec.append(dec)
    return full_ids, tgt_pos, is_dec


@torch.no_grad()
def eval_npz_split(model, npz_path: Path, tok, device: torch.device, *, batch_size: int = 4, max_packs: int | None = None) -> dict[str, Any]:
    """Compute exact NLL and UTF-8 nats/byte on a frozen .npz packed split."""
    if not npz_path.is_file():
        return {"present": False}
    data = np.load(npz_path)
    ids_all = data["input_ids"]
    msk_all = data["loss_mask"]
    n = len(ids_all) if max_packs is None else min(len(ids_all), max_packs)
    if n == 0:
        return {"present": True, "packs": 0}
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    tot_bytes = 0
    for i in range(0, n, batch_size):
        b_ids = torch.tensor(ids_all[i:i + batch_size], dtype=torch.long, device=device)
        b_msk = torch.tensor(msk_all[i:i + batch_size], dtype=torch.bool, device=device)
        logits, _ = model(b_ids, grad_ckpt=False)
        logits = logits[:, :-1, :].float()
        targets = b_ids[:, 1:]
        tmask = b_msk[:, 1:]
        if not bool(tmask.any()):
            continue
        lsum = F.cross_entropy(logits[tmask], targets[tmask], reduction="sum")
        tot_loss += float(lsum.detach().cpu())
        tot_tok += int(tmask.sum().item())
        for row_idx in range(b_ids.shape[0]):
            tids = targets[row_idx][tmask[row_idx]].detach().cpu().tolist()
            if tids:
                tot_bytes += len(tok.decode(tids, skip_special_tokens=False).encode("utf-8"))
    return {
        "present": True,
        "packs": n,
        "sup_tokens": tot_tok,
        "utf8_target_bytes": tot_bytes,
        "nll_nats": round(tot_loss / max(1, tot_tok), 6),
        "nats_per_byte": round(tot_loss / max(1, tot_bytes), 6),
        "ppl": round(math.exp(min(tot_loss / max(1, tot_tok), 20.0)), 4),
    }


@torch.no_grad()
def eval_jsonl_sft_val(model, jsonl_path: Path, device: torch.device) -> dict[str, Any]:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for r in rows:
        ids = torch.tensor(r["input_ids"], dtype=torch.long, device=device)[None]
        msk = torch.tensor(r["loss_mask"], dtype=torch.bool, device=device)[None]
        logits, _ = model(ids, grad_ckpt=False)
        tmask = msk[:, 1:]
        if not bool(tmask.any()):
            continue
        tot_loss += float(F.cross_entropy(logits[:, :-1, :].float()[tmask], ids[:, 1:][tmask], reduction="sum").detach().cpu())
        tot_tok += int(tmask.sum().item())
    nll = tot_loss / max(1, tot_tok)
    return {"rows": len(rows), "sup_tokens": tot_tok, "nll_nats": round(nll, 6), "ppl": round(math.exp(min(nll, 20.0)), 4)}


def _seeded_proj(in_dim: int, k: int, seed: int = 20261208) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((in_dim, k), generator=g, dtype=torch.float32) / math.sqrt(k)


@torch.no_grad()
def eval_bpd_suite_diagnostics(
    model,
    items: list[bpd_tasks.TaskItem],
    tok,
    device: torch.device,
    *,
    do_greedy: bool = True,
    max_new_tokens: int = 32,
    collect_floodgates: bool = False,
    batch_greedy: int = 16,
) -> dict[str, Any]:
    """Evaluate format vs decision NLL, preference margin, forced-choice acc, greedy verifier, & Floodgates."""
    model.eval()
    fmt_loss = fmt_tok = dec_loss = dec_tok = all_loss = all_tok = 0
    pref_margins = []
    pref_wins = 0
    fc_correct = 0
    by_fam_fmt: dict[str, list[float]] = defaultdict(list)
    by_fam_dec: dict[str, list[float]] = defaultdict(list)
    by_fam_margin: dict[str, list[float]] = defaultdict(list)
    by_fam_fc: dict[str, list[int]] = defaultdict(list)

    # Read-only Floodgates collector state
    fg_proj = _seeded_proj(model.hidden, 64, seed=20261208).to(device) if collect_floodgates else None
    fg_pair_cos: dict[str, dict[int, list[float]]] = {"allocation_feasibility": defaultdict(list), "non_arithmetic": defaultdict(list)}
    fg_err_records: list[dict[str, Any]] = []
    wanted_visits = list(range(1, 21)) if collect_floodgates else None

    # Precompute visit pairs for core blocks 1..10
    pos_map: dict[int, list[int]] = defaultdict(list)
    for vi, bid in enumerate(model.order):
        if 1 <= bid <= 10:
            pos_map[bid].append(vi)
    core_pairs = {b: (pos_map[b][0], pos_map[b][1]) for b in range(1, 11)}

    for item in items:
        full_ids, tgt_pos, is_dec = classify_target_tokens_format_vs_decision(tok, item.prompt, item.gold_json, item.gold_obj)
        inp = torch.tensor(full_ids, dtype=torch.long, device=device)[None]
        logits, captured = model(inp, grad_ckpt=False, collect_visits=wanted_visits)
        l_f = logits[0, :-1, :].float()
        t_ids = inp[0, 1:]

        f_l = f_c = d_l = d_c = 0.0
        for pos, dec_flag in zip(tgt_pos, is_dec):
            ce = float(F.cross_entropy(l_f[pos - 1:pos], t_ids[pos - 1:pos], reduction="sum").detach().cpu())
            all_loss += ce
            all_tok += 1
            if dec_flag:
                dec_loss += ce
                dec_tok += 1
                d_l += ce
                d_c += 1
            else:
                fmt_loss += ce
                fmt_tok += 1
                f_l += ce
                f_c += 1
        if f_c > 0:
            by_fam_fmt[item.family].append(f_l / f_c)
        if d_c > 0:
            by_fam_dec[item.family].append(d_l / d_c)

        # Floodgates read-only cross-visit cosine on prompt-end + target positions
        mean_cross_cos = 0.0
        if collect_floodgates and captured:
            stratum = "allocation_feasibility" if item.family == "allocation_feasibility" else "non_arithmetic"
            last_p = max(0, tgt_pos[0] - 1)
            cos_vals = []
            for b, (v1, v2) in core_pairs.items():
                z1 = (captured[v1][0, last_p:last_p + 1, :].float() @ fg_proj)
                z2 = (captured[v2][0, last_p:last_p + 1, :].float() @ fg_proj)
                c = float(F.cosine_similarity(z1, z2, dim=-1).item())
                fg_pair_cos[stratum][b].append(c)
                cos_vals.append(c)
            mean_cross_cos = float(np.mean(cos_vals))

        # Preference margin & candidate forced-choice accuracy over ALL legal candidate JSON completions
        cands = legal_candidate_jsons(item)
        p_ids = tok(item.prompt, add_special_tokens=False)["input_ids"]
        cand_rows = []
        cand_lens = []
        cand_gold = []
        for c_json, is_gold in cands:
            c_ids = tok(c_json + "<|im_end|>", add_special_tokens=False)["input_ids"]
            cand_rows.append(p_ids + c_ids)
            cand_lens.append(len(c_ids))
            cand_gold.append(is_gold)
        max_len = max(len(r) for r in cand_rows)
        pad_id = 0
        batch_t = torch.full((len(cand_rows), max_len), pad_id, dtype=torch.long, device=device)
        for ri, r in enumerate(cand_rows):
            batch_t[ri, :len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        c_logits, _ = model(batch_t, grad_ckpt=False)
        p_len = len(p_ids)
        cand_nlls = []
        for ri, clen in enumerate(cand_lens):
            sl = c_logits[ri, p_len - 1:p_len - 1 + clen, :].float()
            st = batch_t[ri, p_len:p_len + clen]
            nll_c = float(F.cross_entropy(sl, st, reduction="mean").detach().cpu())
            cand_nlls.append(nll_c)
        gold_idx = cand_gold.index(True)
        gold_nll = cand_nlls[gold_idx]
        wrong_nlls = [v for i, v in enumerate(cand_nlls) if i != gold_idx]
        margin = float(np.mean(wrong_nlls) - gold_nll)
        best_idx = int(np.argmin(cand_nlls))
        pref_margins.append(margin)
        if gold_nll < min(wrong_nlls):
            pref_wins += 1
        fc_ok = 1 if best_idx == gold_idx else 0
        fc_correct += fc_ok
        by_fam_margin[item.family].append(margin)
        by_fam_fc[item.family].append(fc_ok)

        if collect_floodgates:
            # Probability assigned to chosen candidate (for calibration ECE/Brier/AUROC)
            neg = -np.array(cand_nlls, dtype=np.float64)
            neg -= neg.max()
            probs = np.exp(neg) / np.exp(neg).sum()
            conf = float(probs[best_idx])
            fg_err_records.append({
                "family": item.family,
                "stratum": "allocation_feasibility" if item.family == "allocation_feasibility" else "non_arithmetic",
                "fc_ok": fc_ok,
                "conf": conf,
                "margin": margin,
                "fg_cross_cos": mean_cross_cos,
            })

    n = len(items)
    res: dict[str, Any] = {
        "n_items": n,
        "completion_nll": round(all_loss / max(1, all_tok), 6),
        "format_token_nll": round(fmt_loss / max(1, fmt_tok), 6),
        "format_tokens": fmt_tok,
        "decision_answer_only_nll": round(dec_loss / max(1, dec_tok), 6),
        "decision_tokens": dec_tok,
        "pref_margin_mean": round(float(np.mean(pref_margins)), 6),
        "pref_win_rate": round(pref_wins / max(1, n), 6),
        "forced_choice_acc": round(fc_correct / max(1, n), 6),
        "by_family": {
            fam: {
                "n": len(by_fam_fc[fam]),
                "format_nll": round(float(np.mean(by_fam_fmt[fam])), 5) if by_fam_fmt[fam] else None,
                "decision_nll": round(float(np.mean(by_fam_dec[fam])), 5) if by_fam_dec[fam] else None,
                "pref_margin": round(float(np.mean(by_fam_margin[fam])), 5),
                "forced_choice_acc": round(float(np.mean(by_fam_fc[fam])), 5),
            }
            for fam in sorted(by_fam_fc)
        },
    }

    # Greedy verifier decoding (batched left-padded for fast RTX 5080 throughput!)
    if do_greedy:
        schema_ok = exact_ok = inv_id = rev_fa = loops = 0
        fam_em: dict[str, list[int]] = defaultdict(list)
        fam_sc: dict[str, list[int]] = defaultdict(list)
        per_item_em: dict[str, bool] = {}
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is None or im_end_id < 0:
            im_end_id = 2
        for s in range(0, n, batch_greedy):
            chunk = items[s:s + batch_greedy]
            p_lists = [tok(it.prompt, add_special_tokens=False)["input_ids"] for it in chunk]
            ml = max(len(x) for x in p_lists)
            bs = len(chunk)
            inp_g = torch.zeros((bs, ml), dtype=torch.long, device=device)
            lens = []
            for ri, pl in enumerate(p_lists):
                inp_g[ri, ml - len(pl):] = torch.tensor(pl, dtype=torch.long, device=device)
                lens.append(len(pl))
            pos_g = torch.zeros((bs, ml), dtype=torch.long, device=device)
            mask_g = torch.zeros((bs, 1, ml, ml), dtype=torch.bool, device=device)
            # Use simple unbatched greedy loop with causal padding mask for exactness
            gen_ids = [[] for _ in range(bs)]
            done = [False] * bs
            cur = inp_g
            for step in range(max_new_tokens):
                tcur = cur.shape[1]
                # Build exact causal + ignore-left-pad attention mask
                p_valid = torch.zeros((bs, tcur), dtype=torch.bool, device=device)
                for ri, pl in enumerate(lens):
                    p_valid[ri, ml - pl:] = True
                pos_cur = (p_valid.cumsum(dim=1) - 1).clamp(min=0)
                tril = torch.tril(torch.ones((tcur, tcur), dtype=torch.bool, device=device))[None, None, :, :]
                amask = tril & p_valid[:, None, None, :]
                # Prevent all-False softmax NaNs on left-pad query positions
                eye = torch.eye(tcur, dtype=torch.bool, device=device)[None, None, :, :]
                amask = amask | (eye & (~p_valid[:, None, :, None]))
                lg, _ = model(cur, grad_ckpt=False, attn_mask=amask, pos_ids=pos_cur)
                nxt = lg[:, -1, :].argmax(dim=-1)
                for ri in range(bs):
                    if not done[ri]:
                        tid = int(nxt[ri].item())
                        gen_ids[ri].append(tid)
                        if tid in (0, im_end_id):
                            done[ri] = True
                if all(done):
                    break
                cur = torch.cat([cur, nxt[:, None]], dim=1)
            for ri, it in enumerate(chunk):
                txt = tok.decode(gen_ids[ri], skip_special_tokens=False)
                vr = bpd_tasks.verify_output(it, txt)
                schema_ok += int(vr["schema_valid"])
                exact_ok += int(vr["exact_match"])
                inv_id += int(vr["invalid_action_or_id"])
                rev_fa += int(vr["revoked_false_accept"])
                if len(gen_ids[ri]) >= max_new_tokens and len(set(gen_ids[ri][-12:])) <= 3:
                    loops += 1
                fam_em[it.family].append(int(vr["exact_match"]))
                fam_sc[it.family].append(int(vr["schema_valid"]))
                per_item_em[it.item_id] = bool(vr["exact_match"])

        res["greedy"] = {
            "json_schema_validity": round(schema_ok / max(1, n), 6),
            "exact_match": round(exact_ok / max(1, n), 6),
            "reasoning_exact_match": round(float(np.mean([v for f in bpd_tasks.REASONING_FAMILIES for v in fam_em[f]])), 6),
            "curation_exact_match": round(float(np.mean([v for f in bpd_tasks.CURATION_FAMILIES for v in fam_em[f]])), 6),
            "invalid_action_or_id_rate": round(inv_id / max(1, n), 6),
            "revoked_false_accept_count": rev_fa,
            "degenerate_loop_rate": round(loops / max(1, n), 6),
            "by_family_em": {f: round(float(np.mean(fam_em[f])), 5) for f in sorted(fam_em)},
            "by_family_schema": {f: round(float(np.mean(fam_sc[f])), 5) for f in sorted(fam_sc)},
        }
        res["g_comp"] = {
            "passed": bool(
                res["greedy"]["json_schema_validity"] >= 0.98
                and res["greedy"]["reasoning_exact_match"] >= 0.60
                and res["greedy"]["curation_exact_match"] >= 0.60
                and all(res["greedy"]["by_family_em"][f] >= 0.30 for f in bpd_tasks.REASONING_FAMILIES)
            ),
            "nonzero_families": [f for f, v in sorted(res["greedy"]["by_family_em"].items()) if v > 0.0],
        }
        res["_per_item_em"] = per_item_em

    if collect_floodgates and fg_err_records:
        fg_out = {"mode": "read_only_observer", "writes_enabled": False, "in_decision_path": False, "strata": {}}
        for st in ("allocation_feasibility", "non_arithmetic"):
            recs = [r for r in fg_err_records if r["stratum"] == st]
            if not recs:
                continue
            ys = np.array([r["fc_ok"] for r in recs], dtype=np.float64)
            ps = np.array([r["conf"] for r in recs], dtype=np.float64)
            brier = float(np.mean((ps - ys) ** 2))
            # 10-bin ECE
            ece = 0.0
            for bi in range(10):
                m = (ps >= bi / 10.0) & (ps < (bi + 1) / 10.0 + (1e-9 if bi == 9 else 0.0))
                if m.any():
                    ece += abs(float(ys[m].mean()) - float(ps[m].mean())) * (m.sum() / len(ps))
            fg_out["strata"][st] = {
                "n": len(recs),
                "fc_acc": round(float(ys.mean()), 5),
                "brier": round(brier, 5),
                "ece": round(float(ece), 5),
                "mean_cross_visit_cos": round(float(np.mean([r["fg_cross_cos"] for r in recs])), 5),
                "cross_visit_cos_by_block": {f"blk_{b}": round(float(np.mean(vs)), 5) for b, vs in sorted(fg_pair_cos[st].items())},
            }
        res["floodgates_readonly"] = fg_out

    return res
