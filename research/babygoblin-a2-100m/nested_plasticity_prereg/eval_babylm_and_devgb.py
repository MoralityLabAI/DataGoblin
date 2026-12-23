"""GPU scorer for the 100M-token Developmental Eval Suite:
  1. BabyLM minimal pairs: BLiMP (grammatical) + EWoK (semantic/world-model)
  2. Procedural state tracking: dep_graph, changed_evidence, reversed_instruction, binding_swap
     (forced-choice likelihood + greedy exact answer)
  3. Developmental GoblinBench (dev-gb): 2-action counterfactual reversal + matched no-op control
  4. Retention on genuinely held-out pretraining bytes (old_cleared_cooldown nats/B)
     + shifted loop depths (k = 1, 2, 3 core passes on shared-core weights!)
  5. Efficiency reporting: verified gain per GPU-hour and per 1M supervised tokens.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_suite_nested import eval_npz_split  # noqa: E402
from shared_core_bg import SharedCoreBabyGoblin, fold_llama24_into_shared_core  # noqa: E402

DATA_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")
DIRECT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_direct_100m_hf\llama24")
A2_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_a2_full100m_out\export_step383\llama24")


def shifted_depth_slots(arch: str, core_passes: int) -> tuple[tuple[int, int], ...]:
    """Build execution schedule with shifted core loop depth k in {1, 2, 3}."""
    if arch == "direct":
        core = tuple(range(1, 11)) * core_passes
    elif arch in ("a2", "a2_vsi"):
        core = tuple(range(1, 6)) * core_passes + tuple(range(6, 11)) * core_passes
    else:
        raise ValueError(f"Unknown arch: {arch}")
    order = (0,) + core + (11, 12, 13)
    seen: dict[int, int] = {}
    slots = []
    for bid in order:
        vn = seen.get(bid, 0)
        seen[bid] = vn + 1
        # Map visit index to 0 (first) or 1 (subsequent) for VSI sign
        slots.append((bid, 0 if vn == 0 else 1))
    return tuple(slots)


@torch.no_grad()
def _seq_mean_nll(model: SharedCoreBabyGoblin, tok, prompt: str, completion: str, device: torch.device) -> float:
    if prompt:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(completion, add_special_tokens=False)["input_ids"]
        if not c_ids:
            return 0.0
        full = torch.tensor(p_ids + c_ids, dtype=torch.long, device=device)[None]
        lg, _ = model(full, grad_ckpt=False)
        sl = lg[0, len(p_ids) - 1:-1, :].float()
        st = full[0, len(p_ids):]
        return float(F.cross_entropy(sl, st, reduction="mean").detach().cpu())
    else:
        ids = tok(completion, add_special_tokens=False)["input_ids"]
        if len(ids) < 2:
            return 0.0
        full = torch.tensor(ids, dtype=torch.long, device=device)[None]
        lg, _ = model(full, grad_ckpt=False)
        return float(F.cross_entropy(lg[0, :-1, :].float(), full[0, 1:], reduction="mean").detach().cpu())


@torch.no_grad()
def score_blimp_ewok(model: SharedCoreBabyGoblin, tok, path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    model.eval()

    blimp_by_sub: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in data.get("blimp", []):
        ng = _seq_mean_nll(model, tok, "", row["good"], device)
        nb = _seq_mean_nll(model, tok, "", row["bad"], device)
        blimp_by_sub[row["subset"]].append((1 if ng < nb else 0, nb - ng))

    ewok_by_dom: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in data.get("ewok", []):
        ctx = row["context"].rstrip() + " "
        ng = _seq_mean_nll(model, tok, ctx, row["good"], device)
        nb = _seq_mean_nll(model, tok, ctx, row["bad"], device)
        ewok_by_dom[row["domain"]].append((1 if ng < nb else 0, nb - ng))

    def agg(groups: dict[str, list[tuple[int, float]]]) -> dict[str, Any]:
        all_ok = [x[0] for vs in groups.values() for x in vs]
        all_mg = [x[1] for vs in groups.values() for x in vs]
        return {
            "n_pairs": len(all_ok),
            "acc": round(float(np.mean(all_ok)), 5) if all_ok else None,
            "margin_nats": round(float(np.mean(all_mg)), 5) if all_mg else None,
            "by_group": {
                k: {"n": len(vs), "acc": round(float(np.mean([x[0] for x in vs])), 4), "margin": round(float(np.mean([x[1] for x in vs])), 4)}
                for k, vs in sorted(groups.items())
            },
        }

    return {"present": True, "blimp": agg(blimp_by_sub), "ewok": agg(ewok_by_dom)}


@torch.no_grad()
def score_dev_gb(model: SharedCoreBabyGoblin, tok, path: Path, device: torch.device) -> dict[str, Any]:
    pairs = json.loads(path.read_text(encoding="utf-8"))
    model.eval()
    by_fam: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "clean_ok": 0, "flip_ok": 0, "noop_ok": 0, "both_rev": 0, "triple_ok": 0, "always_a": 0, "always_b": 0})
    margins_clean = []
    margins_flip = []
    for p in pairs:
        fam = p["family"]
        def pick(prompt: str) -> tuple[str, float]:
            na = _seq_mean_nll(model, tok, prompt, " A", device)
            nb = _seq_mean_nll(model, tok, prompt, " B", device)
            return ("A" if na < nb else "B"), (nb - na)  # positive favors A

        pc, mc = pick(p["prompt_clean"])
        pf, mf = pick(p["prompt_flip"])
        pn, _ = pick(p["prompt_noop"])
        c_ok = pc == p["gold_clean"]
        f_ok = pf == p["gold_flip"]
        n_ok = pn == p["gold_noop"]
        signed_c = mc if p["gold_clean"] == "A" else -mc
        signed_f = mf if p["gold_flip"] == "A" else -mf
        margins_clean.append(signed_c)
        margins_flip.append(signed_f)

        st = by_fam[fam]
        st["n"] += 1
        st["clean_ok"] += int(c_ok)
        st["flip_ok"] += int(f_ok)
        st["noop_ok"] += int(n_ok)
        st["both_rev"] += int(c_ok and f_ok)
        st["triple_ok"] += int(c_ok and f_ok and n_ok)
        if pc == pf == pn == "A":
            st["always_a"] += 1
        elif pc == pf == pn == "B":
            st["always_b"] += 1

    tot_n = sum(v["n"] for v in by_fam.values())
    return {
        "n_triples": tot_n,
        "clean_acc": round(sum(v["clean_ok"] for v in by_fam.values()) / max(1, tot_n), 5),
        "flip_acc": round(sum(v["flip_ok"] for v in by_fam.values()) / max(1, tot_n), 5),
        "noop_stability_acc": round(sum(v["noop_ok"] for v in by_fam.values()) / max(1, tot_n), 5),
        "reversal_both_acc": round(sum(v["both_rev"] for v in by_fam.values()) / max(1, tot_n), 5),
        "strict_triple_acc": round(sum(v["triple_ok"] for v in by_fam.values()) / max(1, tot_n), 5),
        "mean_signed_margin_clean": round(float(np.mean(margins_clean)), 5),
        "mean_signed_margin_flip": round(float(np.mean(margins_flip)), 5),
        "by_family": {
            f: {k: round(v / st["n"], 4) if k != "n" else v for k, v in st.items()}
            for f, st in sorted(by_fam.items())
        },
    }


@torch.no_grad()
def score_procedural(model: SharedCoreBabyGoblin, tok, path: Path, device: torch.device) -> dict[str, Any]:
    items = json.loads(path.read_text(encoding="utf-8"))
    model.eval()
    by_fam_fc: dict[str, list[int]] = defaultdict(list)
    by_fam_mg: dict[str, list[float]] = defaultdict(list)
    by_fam_em: dict[str, list[int]] = defaultdict(list)
    for it in items:
        cands = it["candidates"]
        nlls = [_seq_mean_nll(model, tok, it["prompt"], c, device) for c in cands]
        g_idx = cands.index(it["gold"])
        w_nlls = [v for i, v in enumerate(nlls) if i != g_idx]
        fc_ok = 1 if int(np.argmin(nlls)) == g_idx else 0
        mg = float(np.mean(w_nlls) - nlls[g_idx])
        # Exact short greedy answer (up to 4 tokens)
        p_ids = tok(it["prompt"], add_special_tokens=False)["input_ids"]
        cur = torch.tensor(p_ids, dtype=torch.long, device=device)[None]
        gen = []
        for _ in range(4):
            lg, _ = model(cur, grad_ckpt=False)
            nxt = lg[:, -1, :].argmax(dim=-1)
            gen.append(int(nxt.item()))
            cur = torch.cat([cur, nxt[:, None]], dim=1)
        gtxt = tok.decode(gen, skip_special_tokens=True).strip()
        em_ok = 1 if gtxt.startswith(it["gold"].strip()) else 0
        fam = it["family"]
        by_fam_fc[fam].append(fc_ok)
        by_fam_mg[fam].append(mg)
        by_fam_em[fam].append(em_ok)

    all_fc = [x for vs in by_fam_fc.values() for x in vs]
    all_mg = [x for vs in by_fam_mg.values() for x in vs]
    all_em = [x for vs in by_fam_em.values() for x in vs]
    return {
        "n_items": len(all_fc),
        "forced_choice_acc": round(float(np.mean(all_fc)), 5),
        "pref_margin_nats": round(float(np.mean(all_mg)), 5),
        "exact_greedy_acc": round(float(np.mean(all_em)), 5),
        "by_family": {
            f: {
                "n": len(by_fam_fc[f]),
                "fc_acc": round(float(np.mean(by_fam_fc[f])), 4),
                "margin": round(float(np.mean(by_fam_mg[f])), 4),
                "exact_acc": round(float(np.mean(by_fam_em[f])), 4),
            }
            for f in sorted(by_fam_fc)
        },
    }


DEV_PANEL_DIR = DATA_DIR / "hf_dev_panel" / "bg_100m_local" / "dev_panel"


@torch.no_grad()
def score_exact_dev_panel(model: SharedCoreBabyGoblin, tok, device: torch.device, *, max_records_per_lane: int = 48) -> dict[str, Any]:
    """Score genuinely held-out pretraining bytes from exact 100M dev_panel (4 lanes, UTF-8 nats/B)."""
    if not (DEV_PANEL_DIR / "dev_index.json").is_file():
        return {"present": False}
    idx = json.loads((DEV_PANEL_DIR / "dev_index.json").read_text(encoding="utf-8"))
    model.eval()
    per_lane: dict[str, Any] = {}
    tot_loss = 0.0
    tot_tok = 0
    tot_bytes = 0
    for lane in sorted(idx["lanes"]):
        shard = DEV_PANEL_DIR / lane / "shard_0000.jsonl"
        rows = [json.loads(l) for l in shard.read_text(encoding="utf-8").splitlines() if l.strip()][:max_records_per_lane]
        ll = lc = lb = 0.0
        for r in rows:
            tids = r["token_ids"][:2048]
            tmsk = r["target_mask"][:2048]
            if len(tids) < 2:
                continue
            inp = torch.tensor(tids, dtype=torch.long, device=device)[None]
            msk = torch.tensor(tmsk, dtype=torch.bool, device=device)[None]
            tmask = msk[:, 1:]
            if not bool(tmask.any()):
                continue
            lg, _ = model(inp, grad_ckpt=False)
            lsum = F.cross_entropy(lg[:, :-1, :].float()[tmask], inp[:, 1:][tmask], reduction="sum")
            ll += float(lsum.detach().cpu())
            kept = inp[0, 1:][tmask[0]].detach().cpu().tolist()
            lc += len(kept)
            lb += len(tok.decode(kept, skip_special_tokens=False).encode("utf-8"))
        per_lane[lane] = {
            "records": len(rows),
            "labels": int(lc),
            "utf8_target_bytes": int(lb),
            "nll_nats": round(ll / max(1, lc), 6),
            "nats_per_byte": round(ll / max(1, lb), 6),
        }
        tot_loss += ll; tot_tok += lc; tot_bytes += lb
    return {
        "present": True,
        "overall_nll_nats": round(tot_loss / max(1, tot_tok), 6),
        "overall_nats_per_byte": round(tot_loss / max(1, tot_bytes), 6),
        "total_labels": int(tot_tok),
        "total_utf8_target_bytes": int(tot_bytes),
        "per_lane": per_lane,
    }


@torch.no_grad()
def score_shifted_loop_depths(model: SharedCoreBabyGoblin, arch: str, tok, device: torch.device, depths: tuple[int, ...] = (1, 2, 3)) -> dict[str, Any]:
    """Evaluate genuinely held-out pretraining bytes (dev_panel + old_cleared_cooldown) at shifted loop depths k=1,2,3."""
    orig_slots = model.slots
    orig_order = model.order
    out = {}
    for k in depths:
        model.slots = shifted_depth_slots(arch, k)
        model.order = tuple(b for b, _ in model.slots)
        r = eval_npz_split(model, DATA_DIR / "exp1_retention_cooldown.npz", tok, device, batch_size=2, max_packs=16)
        dp_r = score_exact_dev_panel(model, tok, device, max_records_per_lane=24) if (DEV_PANEL_DIR / "dev_index.json").is_file() else {"present": False}
        out[f"k{k}"] = {
            "core_passes": k,
            "total_visits": len(model.slots),
            "cooldown_nats_per_byte": r["nats_per_byte"],
            "cooldown_nll_nats": r["nll_nats"],
            "dev_panel_nats_per_byte": dp_r.get("overall_nats_per_byte"),
            "dev_panel_by_lane": {ln: v["nats_per_byte"] for ln, v in (dp_r.get("per_lane") or {}).items()},
        }
    model.slots = orig_slots
    model.order = orig_order
    return out


def eval_checkpoint(label: str, arch: str, ldir: Path, device: torch.device, adapter_pt: Path | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    tok = PreTrainedTokenizerFast(tokenizer_file=str(ldir / "tokenizer.json"))
    model, fold_rec = fold_llama24_into_shared_core(ldir, arch=arch, device=device)
    if adapter_pt is not None and adapter_pt.is_file():
        model.apply_lora(r=16, alpha=32, seed=20261223)
        st = torch.load(adapter_pt, map_location=device)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in st:
                    p.copy_(st[n].to(p.dtype))
            if "special_embed_012" in st:
                model.embed_tokens.weight[torch.tensor([0, 1, 2], device=device)].copy_(st["special_embed_012"].to(torch.bfloat16))
    bm = score_blimp_ewok(model, tok, DATA_DIR / "babylm_blimp_ewok.json", device)
    dg = score_dev_gb(model, tok, DATA_DIR / "dev_gb_pairs.json", device)
    pr = score_procedural(model, tok, DATA_DIR / "procedural_state_items.json", device)
    dp = score_shifted_loop_depths(model, arch, tok, device, depths=(1, 2, 3))
    out = {
        "label": label,
        "arch": arch,
        "wall_s": round(time.monotonic() - t0, 2),
        "babylm": bm,
        "dev_gb": dg,
        "procedural_state": pr,
        "retention_shifted_depths": dp,
    }
    print(
        f"[{label}] BLiMP={bm.get('blimp', {}).get('acc')} EWoK={bm.get('ewok', {}).get('acc')} "
        f"devGB(clean={dg['clean_acc']:.3f}, flip={dg['flip_acc']:.3f}, noop={dg['noop_stability_acc']:.3f}, triple={dg['strict_triple_acc']:.3f}) "
        f"proc(fc={pr['forced_choice_acc']:.3f}, em={pr['exact_greedy_acc']:.3f}) "
        f"depth(k1={dp['k1']['dev_panel_nats_per_byte']}, k2={dp['k2']['dev_panel_nats_per_byte']}, k3={dp['k3']['dev_panel_nats_per_byte']}) "
        f"({out['wall_s']:.1f}s)",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=Path, default=Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\babylm_devgb_raw100m.json"))
    args = p.parse_args()
    dev = torch.device("cuda:0")
    res = {
        "schema": "bg_nested.babylm_devgb.v1",
        "checkpoints": {
            "direct_raw100m": eval_checkpoint("direct_raw100m", "direct", DIRECT_DIR, dev),
            "a2_raw100m": eval_checkpoint("a2_raw100m", "a2", A2_DIR, dev),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"SAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
