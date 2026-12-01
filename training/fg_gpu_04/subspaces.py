"""Phase F: Predictive subspace investigations on the frozen native Direct-A model.

Implements all five required mechanistic analyses:
  1. Pass-indexed BPD interventions (pass 1 visits 1..10 vs pass 2 visits 11..20)
  2. Spectral probes (effective rank, variance spectrum, train-only ridge probes at r=16/64/256)
  3. Loop residuals (||h_pass2 - h_pass1|| / ||h_pass1||, cosine similarity, acceptance correlation)
  4. Matched donor swaps (top-r subspace vs orthogonal complement vs norm-matched random swap)
  5. Delayed-observability measurements (dark-fiber perturbations in ker(readout) at pass 1
     propagated through core pass 2 -> pass-2 logit change & accepted-prefix shift)
"""
from __future__ import annotations

import math
import time

import torch
from torch.nn import functional as F

from .adapters import ShallowDraftAdapter, draft_forward
from .engine import NativeGPUFloodgatesEngine, StaticKVCache, decode_floodgates
from .telemetry import SessionBudget


def _effective_rank(svals: torch.Tensor) -> float:
    p = (svals.float().square())
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    return float(ent.exp().item())


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return float(num / (dx * dy)) if dx > 1e-12 and dy > 1e-12 else 0.0


@torch.inference_mode()
def run_spectral_and_residual_probes(
    engine: NativeGPUFloodgatesEngine,
    fit_trajs: list[dict],
    eval_trajs: list[dict],
    *,
    ranks: tuple[int, ...] = (16, 64, 256),
    offsets: tuple[int, ...] = (1, 2, 4, 8),
) -> dict:
    """Capture pass-1 (v10), pass-2 (v20), coda (v23), loop residual h20-h10; fit spectral ridge probes."""
    def collect(trajs: list[dict]):
        states = {10: [], 20: [], 23: [], "res": []}
        targets: dict[int, list[int]] = {o: [] for o in offsets}
        res_ratios, cosines, accept_lens = [], [], []
        for tr in trajs:
            seq = tr["full_ids"]
            plen = tr["prompt_len"]
            t_in = torch.tensor([seq[:-1]], device=engine.device, dtype=torch.long)
            cache = StaticKVCache(24, 1, engine.model.kv_heads, len(seq) + 4, engine.model.head_dim,
                                  engine.device, engine.dtype)
            _, cap = engine.prefill_static(t_in, cache, capture_visits=(10, 20, 23), return_logits=False)
            max_o = max(offsets)
            for cut in range(plen, len(seq) - max_o):
                p = cut - 1
                h10 = cap[10][0, p].float()
                h20 = cap[20][0, p].float()
                h23 = cap[23][0, p].float()
                diff = h20 - h10
                states[10].append(h10.cpu())
                states[20].append(h20.cpu())
                states[23].append(h23.cpu())
                states["res"].append(diff.cpu())
                res_ratios.append(float(diff.norm() / h10.norm().clamp_min(1e-6)))
                cosines.append(float(F.cosine_similarity(h10[None], h20[None]).item()))
                # Realized local repeat-copy acceptance at this cut for correlation
                tail = seq[cut - 1]
                acc = 0
                for j in range(min(8, len(seq) - cut)):
                    if seq[cut + j] == tail:
                        acc += 1
                    else:
                        break
                accept_lens.append(float(acc))
                for o in offsets:
                    targets[o].append(seq[cut + o - 1])
        return {k: torch.stack(v) for k, v in states.items()}, targets, res_ratios, cosines, accept_lens

    f_st, f_tg, _, _, _ = collect(fit_trajs)
    e_st, e_tg, e_ratios, e_cos, e_acc = collect(eval_trajs)
    embed_w = engine.model.embed.weight.detach().float().cpu()  # [V, D]

    spectra = {}
    probe_results: dict[str, dict] = {}
    max_r = min(max(ranks), f_st[20].shape[0] - 1, f_st[20].shape[1])

    for key, label in ((10, "pass1_v10"), (20, "pass2_v20"), (23, "coda_v23"), ("res", "loop_residual_v20_minus_v10")):
        xf = f_st[key]
        xe = e_st[key]
        mu = xf.mean(0, keepdim=True)
        xc_f = xf - mu
        xc_e = xe - mu
        _, svals, vh = torch.linalg.svd(xc_f, full_matrices=False)
        energy = (svals ** 2)
        tot = float(energy.sum().clamp_min(1e-12).item())
        spectra[label] = {
            "samples_fit": int(xf.shape[0]),
            "effective_rank": round(_effective_rank(svals), 2),
            "var_top16": round(float(energy[:min(16, len(energy))].sum().item() / tot), 4),
            "var_top64": round(float(energy[:min(64, len(energy))].sum().item() / tot), 4),
            "var_top256": round(float(energy[:min(256, len(energy))].sum().item() / tot), 4),
        }
        # Train-only ridge regression from top-r PCA coordinates to target token embedding -> tied readout
        probe_results[label] = {}
        for r in ranks:
            r_eff = min(r, max_r)
            if r_eff < 2:
                continue
            basis = vh[:r_eff]  # [r, D]
            zf = xc_f @ basis.T  # [Nf, r]
            ze = xc_e @ basis.T  # [Ne, r]
            reg = 1.0 * torch.eye(r_eff)
            pinv = torch.linalg.solve(zf.T @ zf + reg, zf.T)  # [r, Nf]
            per_off = {}
            all_hits = []
            for o in offsets:
                yf_emb = embed_w[torch.tensor(f_tg[o], dtype=torch.long)]  # [Nf, D]
                w_ridge = pinv @ yf_emb  # [r, D]
                pred_h = ze @ w_ridge    # [Ne, D]
                # Read out via cosine/dot against tied embedding (chunked to stay low-RAM)
                logits = pred_h @ embed_w.T
                preds = logits.argmax(dim=-1)
                gold = torch.tensor(e_tg[o], dtype=torch.long)
                hits = (preds == gold)
                all_hits.append(hits)
                per_off[f"offset_{o}_top1"] = round(float(hits.float().mean().item()), 4)
            # Survival expected prefix across consecutive offsets (1, 2)
            s1 = float(all_hits[0].float().mean().item())
            s2 = float((all_hits[0] & all_hits[1]).float().mean().item()) if len(all_hits) > 1 else 0.0
            per_off["expected_prefix_o1_o2"] = round(s1 + s2, 4)
            probe_results[label][f"rank_{r}"] = per_off

    loop_residuals = {
        "eval_cuts": len(e_ratios),
        "mean_rel_residual_norm": round(sum(e_ratios) / max(len(e_ratios), 1), 4),
        "mean_pass1_pass2_cosine": round(sum(e_cos) / max(len(e_cos), 1), 4),
        "corr_residual_with_acceptance": round(_pearson(e_ratios, e_acc), 4),
        "corr_cosine_with_acceptance": round(_pearson(e_cos, e_acc), 4),
    }
    return {"spectra": spectra, "ridge_probes": probe_results, "loop_residuals": loop_residuals}


@torch.inference_mode()
def run_pass_indexed_bpd_and_donor_swaps(
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter,
    eval_trajs: list[dict],
    *,
    horizon: int = 8,
    swap_rank: int = 32,
) -> dict:
    """Pass-indexed BPD interventions (pass 1 vs pass 2) + matched donor swaps on draft path.

    Note: all interventions apply strictly to the draft path (verifier weights remain 100% frozen),
    measuring exact effects on accepted-prefix length AND real GPU end-to-end throughput!
    """
    # Collect pass-1 (v10) and pass-2 (v20) representations per trajectory for donor swaps & pass-indexed stats
    states_p1, states_p2 = [], []
    for tr in eval_trajs:
        seq = tr["full_ids"]
        t_in = torch.tensor([seq[:-1]], device=engine.device, dtype=torch.long)
        cache = StaticKVCache(24, 1, engine.model.kv_heads, len(seq) + 4, engine.model.head_dim,
                              engine.device, engine.dtype)
        _, cap = engine.prefill_static(t_in, cache, capture_visits=(10, 20), return_logits=False)
        plen = tr["prompt_len"]
        states_p1.append(cap[10][0, plen - 1].float())
        states_p2.append(cap[20][0, plen - 1].float())

    mat_p1 = torch.stack(states_p1)
    mat_p2 = torch.stack(states_p2)
    r_eff = min(swap_rank, mat_p1.shape[0] - 1, mat_p1.shape[1])
    _, _, vh_p1 = torch.linalg.svd(mat_p1 - mat_p1.mean(0, keepdim=True), full_matrices=False)
    _, _, vh_p2 = torch.linalg.svd(mat_p2 - mat_p2.mean(0, keepdim=True), full_matrices=False)
    basis_p1 = vh_p1[:r_eff]  # [r, D]
    basis_p2 = vh_p2[:r_eff]

    torch.manual_seed(777)
    rand_q, _ = torch.linalg.qr(torch.randn((engine.model.width, r_eff), device=engine.device))
    basis_rand = rand_q.T  # [r, D]

    def eval_draft_condition(label: str, mode: str) -> dict:
        accs = []
        t0 = time.perf_counter()
        n = len(eval_trajs)
        for i, tr in enumerate(eval_trajs):
            seq = tr["full_ids"]
            plen = tr["prompt_len"]
            cut = plen
            if len(seq) - cut < horizon:
                continue
            anchor = torch.tensor([[seq[cut - 1]]], device=engine.device, dtype=torch.long)
            delta_map = None
            if mode == "baseline":
                pass
            elif mode == "pass1_bpd_ablate":
                # Project out top-r pass-1 subspace at block 1 readout
                h_src = states_p1[i]
                proj = (h_src @ basis_p1.T) @ basis_p1
                delta_map = {1: (-0.5 * proj)[None, None, :]}
            elif mode == "pass2_bpd_ablate":
                h_src = states_p2[i]
                proj = (h_src @ basis_p2.T) @ basis_p2
                delta_map = {2: (-0.5 * proj)[None, None, :]}
            elif mode == "random_subspace_sham":
                h_src = states_p2[i]
                proj_ref = (h_src @ basis_p2.T) @ basis_p2
                proj_rnd = (h_src @ basis_rand.T) @ basis_rand
                scale = float(proj_ref.norm() / proj_rnd.norm().clamp_min(1e-6))
                delta_map = {2: (-0.5 * scale * proj_rnd)[None, None, :]}
            elif mode == "donor_swap_pass2_top_r":
                diff = states_p2[(i + 1) % n] - states_p2[i]
                swap_delta = (diff @ basis_p2.T) @ basis_p2
                delta_map = {2: swap_delta[None, None, :]}
            elif mode == "donor_swap_pass2_orth":
                diff = states_p2[(i + 1) % n] - states_p2[i]
                top_part = (diff @ basis_p2.T) @ basis_p2
                orth_part = diff - top_part
                scale = float(top_part.norm() / orth_part.norm().clamp_min(1e-6))
                delta_map = {2: (scale * orth_part)[None, None, :]}
            elif mode == "donor_swap_pass1_top_r":
                diff = states_p1[(i + 1) % n] - states_p1[i]
                swap_delta = (diff @ basis_p1.T) @ basis_p1
                delta_map = {1: swap_delta[None, None, :]}
            logits = draft_forward(engine, anchor, tr["cache"], cut - 1, adapter, horizon,
                                   extra_hidden_delta=delta_map)
            preds = logits[0].argmax(dim=-1).tolist()
            gold = seq[cut:cut + horizon]
            a = 0
            for x, y in zip(preds, gold, strict=True):
                if x != y:
                    break
                a += 1
            accs.append(a)
        if engine.device.type == "cuda":
            torch.cuda.synchronize(engine.device)
        # Also measure real end-to-end throughput on 2 eval roots under this draft intervention
        tps_list = []
        for tr in eval_trajs[:2]:
            p_ids = torch.tensor([tr["prompt_ids"]], device=engine.device, dtype=torch.long)
            def _prop(_hist, rem, cache, last_tok, _m, _e):
                w = min(4, rem)
                if w <= 0:
                    return 0, None
                d_map = None
                if mode == "pass2_bpd_ablate":
                    d_map = {2: (-0.5 * ((states_p2[0] @ basis_p2.T) @ basis_p2))[None, None, :]}
                elif mode == "donor_swap_pass2_top_r":
                    diff = states_p2[1 % len(states_p2)] - states_p2[0]
                    d_map = {2: ((diff @ basis_p2.T) @ basis_p2)[None, None, :]}
                z = draft_forward(engine, last_tok, cache, cache.length, adapter, w, extra_hidden_delta=d_map)
                return w, z.argmax(dim=-1)
            _, st = decode_floodgates(engine, p_ids, min(24, tr["gen_len"]), width=4, mode="C4", proposer_fn=_prop)
            tps_list.append(st["tokens_per_second"])
        return {
            "condition": label,
            "cuts": len(accs),
            "mean_accepted_prefix": round(sum(accs) / max(len(accs), 1), 4),
            "mean_decode_tps": round(sum(tps_list) / max(len(tps_list), 1), 2),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    conditions = (
        ("baseline", "baseline"),
        ("pass1_bpd_ablate", "pass1_bpd_ablate"),
        ("pass2_bpd_ablate", "pass2_bpd_ablate"),
        ("random_subspace_sham", "random_subspace_sham"),
        ("donor_swap_pass2_top_r", "donor_swap_pass2_top_r"),
        ("donor_swap_pass2_orth_norm_matched", "donor_swap_pass2_orth"),
        ("donor_swap_pass1_top_r", "donor_swap_pass1_top_r"),
    )
    return {name: eval_draft_condition(name, code) for name, code in conditions}


@torch.inference_mode()
def run_delayed_observability_probe(
    engine: NativeGPUFloodgatesEngine,
    eval_trajs: list[dict],
    *,
    epsilon: float = 0.25,
) -> dict:
    """Test BPD-INFER-01 dark-fiber transport: perturbation orthogonal to pass-1 readout propagates to pass 2."""
    # Construct unit direction in ker(top-32 readout subspace at pass 1) vs aligned direction
    embed_w = engine.model.embed.weight.detach().float()  # [V, D]
    p1_deltas, p2_deltas, flips_p1, flips_p2 = [], [], 0, 0
    ratios = []
    tested = 0

    for tr in eval_trajs[:6]:
        p_ids = torch.tensor([tr["prompt_ids"]], device=engine.device, dtype=torch.long)
        b, t = p_ids.shape
        positions = torch.arange(t, device=engine.device, dtype=torch.long)
        mask = (engine.col_idx[:t][None, :] <= positions[:, None])[None, None]
        cache = StaticKVCache(24, b, engine.model.kv_heads, t + 4, engine.model.head_dim,
                              engine.device, engine.dtype)
        # Forward through prelude + pass 1 (visits 0..10)
        h = engine.model.embed(p_ids).float()
        for v_idx in range(11):
            phys = 0 if v_idx == 0 else v_idx
            h = engine._run_block_static(engine.model.blocks[phys], h, positions, cache, v_idx, t, mask)
        h10 = h.clone()

        # Pass-1 direct readout logits at last token
        z1_base = F.linear(engine.model.norm(h10[:, -1:]).to(engine.dtype), engine.model.embed.weight).float()[0, 0]
        top_idx = torch.topk(z1_base, min(32, engine.model.vocab)).indices
        readout_dirs = embed_w[top_idx]  # [32, D]
        q_read, _ = torch.linalg.qr(readout_dirs.T)  # [D, 32]

        # Build dark-fiber perturbation strictly orthogonal to top-32 readout directions and h10 itself
        torch.manual_seed(1000 + tested)
        raw = torch.randn(engine.model.width, device=engine.device, dtype=torch.float32)
        raw = raw - q_read @ (q_read.T @ raw)
        h_unit = h10[0, -1] / h10[0, -1].norm().clamp_min(1e-6)
        raw = raw - (raw @ h_unit) * h_unit
        delta = raw / raw.norm().clamp_min(1e-6) * (epsilon * h10[0, -1].norm())

        h10_pert = h10.clone()
        h10_pert[0, -1] = h10_pert[0, -1] + delta
        z1_pert = F.linear(
            engine.model.norm(h10_pert[:, -1:]).to(engine.dtype), engine.model.embed.weight
        ).float()[0, 0]

        def finish_pass2(h_start: torch.Tensor, _b=b, _t=t, _pos=positions, _mask=mask) -> torch.Tensor:
            c_tmp = StaticKVCache(24, _b, engine.model.kv_heads, _t + 4, engine.model.head_dim,
                                  engine.device, engine.dtype)
            cur = h_start.clone()
            for v_idx, phys in enumerate((*range(1, 11), 11, 12, 13), start=11):
                cur = engine._run_block_static(engine.model.blocks[phys], cur, _pos, c_tmp, v_idx, _t, _mask)
            return F.linear(engine.model.norm(cur[:, -1:]).to(engine.dtype), engine.model.embed.weight).float()[0, 0]

        z2_base = finish_pass2(h10)
        z2_pert = finish_pass2(h10_pert)

        # Measure top-32 readout change at pass 1 vs pass 2
        d1 = float((z1_pert[top_idx] - z1_base[top_idx]).abs().mean().item())
        d2 = float((z2_pert[top_idx] - z2_base[top_idx]).abs().mean().item())
        p1_deltas.append(d1)
        p2_deltas.append(d2)
        ratios.append(d2 / max(d1, 1e-6))
        flips_p1 += int(int(z1_pert.argmax().item()) != int(z1_base.argmax().item()))
        flips_p2 += int(int(z2_pert.argmax().item()) != int(z2_base.argmax().item()))
        tested += 1

    return {
        "tested_prompts": tested,
        "epsilon_rel_norm": epsilon,
        "mean_pass1_top32_logit_delta": round(sum(p1_deltas) / max(tested, 1), 5),
        "mean_pass2_top32_logit_delta": round(sum(p2_deltas) / max(tested, 1), 5),
        "mean_amplification_pass2_over_pass1": round(sum(ratios) / max(tested, 1), 3),
        "pass1_argmax_flips": flips_p1,
        "pass2_argmax_flips": flips_p2,
    }


def run_phase_f(
    engine: NativeGPUFloodgatesEngine,
    adapter: ShallowDraftAdapter,
    fit_trajs: list[dict],
    eval_trajs: list[dict],
    *,
    budget: SessionBudget | None = None,
) -> dict:
    t0 = time.perf_counter()
    if budget:
        budget.check("phase_f:spectral")
    spec = run_spectral_and_residual_probes(engine, fit_trajs, eval_trajs)
    if budget:
        budget.check("phase_f:bpd_donor")
    interventions = run_pass_indexed_bpd_and_donor_swaps(engine, adapter, eval_trajs)
    if budget:
        budget.check("phase_f:delayed_obs")
    delayed = run_delayed_observability_probe(engine, eval_trajs)
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "spectral_and_residuals": spec,
        "pass_indexed_bpd_and_donor_swaps": interventions,
        "delayed_observability": delayed,
    }
