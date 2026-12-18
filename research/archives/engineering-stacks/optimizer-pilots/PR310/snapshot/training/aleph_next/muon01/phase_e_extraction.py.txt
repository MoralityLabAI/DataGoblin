"""DG-CUDA-04E: Read-only Floodgates, BPD, and VPD signal extraction (Phases E1-E3).

Strictly read-only inference extraction:
- Inference-only v1/v2 weight loader (no optimizer state allocation).
- Phase E1: exact 24-visit schedule & numerical invariance vs uninstrumented native forward.
- Phase E2: spectral geometry + exact-vs-projected calibration (k=64/128/256 x 3 seeds)
  + exact full-dimensional normalized recurrent-state displacement ||h_2 - h_1|| / (||h_1|| + eps).
- Phase E3: bounded full-dimensional (d=2048) outcome-conditioned BPD (h_2 - h_1) and VPD (h)
  candidate directions with split-half alignment, shuffled-label null, and random-subspace null.
  No steering interventions, no optimizer updates, no raw activation dumps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from continuation_checkpoint import sha256_file
from floodgates_hooks import (
    FloodgatesSpectralCollector,
    block_site,
    make_observed_native_loss_fn,
    seeded_projection_matrix,
)
from real_data_continuation import FROZEN_TOKENIZER_SHA256, ROOT, _ensure_native_paths

GIB = 2**30
CALIBRATION_SEEDS = (20261208, 20261209, 20261210)
CALIBRATION_KS = (64, 128, 256)
CALIBRATION_SITES = ((0, 1), (5, 1), (5, 2), (11, 1), (13, 1))
EXPECTED_SCHEDULE = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)


def load_inference_weights_only(
    ckpt_dir: Path,
    net: torch.nn.Module,
    *,
    expected_manifest_sha256: str,
    expected_recipe_sha256: str,
    expected_tokenizer_sha256: str = FROZEN_TOKENIZER_SHA256,
) -> dict[str, Any]:
    """Load ONLY model weights from a verified v1 or v2 checkpoint without allocating optimizer state."""
    ckpt_dir = Path(ckpt_dir).resolve()
    manifest_path = ckpt_dir / "manifest.json"
    raw = manifest_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_manifest_sha256:
        raise ValueError(f"manifest sha256 mismatch: {actual_sha} != {expected_manifest_sha256}")
    manifest = json.loads(raw.decode("utf-8"))
    schema = str(manifest.get("schema", ""))
    if schema not in (
        "aleph.direct-a.continuation.v1",
        "aleph.direct-a.continuation.v2",
        "aleph.direct-a.hybrid-muon.v2",
    ):
        raise ValueError(f"unsupported checkpoint schema: {schema!r}")
    ident = manifest.get("identity", {})
    if ident.get("recipe") != expected_recipe_sha256:
        raise ValueError(f"recipe mismatch: {ident.get('recipe')} != {expected_recipe_sha256}")
    if ident.get("tokenizer") != expected_tokenizer_sha256:
        raise ValueError(f"tokenizer mismatch: {ident.get('tokenizer')} != {expected_tokenizer_sha256}")

    params = dict(net.named_parameters())
    entries = manifest.get("parameters", [])
    if len(entries) != len(params):
        raise ValueError(f"parameter count mismatch: {len(entries)} != {len(params)}")
    seen: set[str] = set()
    with torch.no_grad():
        for entry in entries:
            name = str(entry["name"])
            if name not in params or name in seen:
                raise ValueError(f"unexpected or duplicate parameter in manifest: {name}")
            seen.add(name)
            fpath = (ckpt_dir / entry["file"]).resolve()
            if not fpath.is_relative_to(ckpt_dir):
                raise ValueError(f"shard escapes checkpoint directory: {entry['file']}")
            got_sha = sha256_file(fpath)
            if got_sha != entry["sha256"]:
                raise ValueError(f"shard sha256 mismatch for {name}: {got_sha} != {entry['sha256']}")
            payload = torch.load(fpath, map_location="cpu", weights_only=True)
            w = (payload["weight"] if "weight" in payload else payload["w"]) if isinstance(payload, dict) else payload
            target = params[name]
            if tuple(w.shape) != tuple(target.shape):
                raise ValueError(f"shape mismatch for {name}: {tuple(w.shape)} != {tuple(target.shape)}")
            if not bool(torch.isfinite(w).all()):
                raise FloatingPointError(f"nonfinite weight in {name}")
            target.copy_(w.to(device=target.device, dtype=target.dtype))
            del payload, w
    return {
        "schema": schema,
        "manifest_sha256": actual_sha,
        "step": int(manifest.get("step", manifest.get("clocks", {}).get("global_step", 0))),
        "absolute_positions": int(
            manifest.get("absolute_positions", manifest.get("clocks", {}).get("absolute_positions", 0))
        ),
        "parameter_count": len(entries),
    }


def _eff_rank_from_eigs(eigvals: torch.Tensor) -> tuple[float, float, float]:
    e = eigvals.clamp(min=0.0)
    total = float(e.sum().item())
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    p = (e / total).clamp(min=1e-12)
    er = math.exp(float(-(p * p.log()).sum().item()))
    top_sv = math.sqrt(float(e[-1].item()))
    return total, er, top_sv


def exact_centered_spectral_stats(x: torch.Tensor) -> dict[str, float]:
    """Exact full-dimensional centered covariance trace, effective rank, and top singular value."""
    with torch.no_grad():
        xf = x.detach().to(device="cpu", dtype=torch.float32).reshape(-1, x.shape[-1])
        n, d = xf.shape
        if n < 2:
            raise ValueError("need at least 2 valid tokens")
        xc = xf - xf.mean(dim=0, keepdim=True)
        # Use min(n, d) Gram matrix so eigendecomposition stays bounded.
        gram = (xc @ xc.T) / float(n) if n <= d else (xc.T @ xc) / float(n)
        gram = 0.5 * (gram + gram.T)
        eigs = torch.linalg.eigvalsh(gram)
        trace, eff_rank, top_sv = _eff_rank_from_eigs(eigs)
        return {
            "n_tokens": float(n),
            "dim": float(d),
            "trace_exact": trace,
            "eff_rank_exact": eff_rank,
            "top_sv_exact": top_sv,
        }


def calibrate_projections(
    site_tensors: dict[tuple[int, int], torch.Tensor],
    *,
    ks: tuple[int, ...] = CALIBRATION_KS,
    seeds: tuple[int, ...] = CALIBRATION_SEEDS,
) -> dict[str, Any]:
    """Compare k=64/128/256 x 3 seeds against exact full-dimensional trace, eff_rank, and paired cosine."""
    exact: dict[str, dict[str, float]] = {}
    for key, x in sorted(site_tensors.items()):
        exact[f"b{key[0]}_v{key[1]}"] = exact_centered_spectral_stats(x)

    # Exact paired cosine on (5, 1) vs (5, 2) if present
    exact_paired_cos: float | None = None
    if (5, 1) in site_tensors and (5, 2) in site_tensors:
        x1 = site_tensors[(5, 1)].float()
        x2 = site_tensors[(5, 2)].float()
        u1 = x1 / x1.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        u2 = x2 / x2.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        exact_paired_cos = float((u1 * u2).sum(dim=-1).mean().item())

    by_k: dict[str, Any] = {}
    for k in ks:
        trace_errs: list[float] = []
        rank_ratios: list[float] = []
        cos_errs: list[float] = []
        per_site_seed: dict[str, list[dict[str, float]]] = {}
        for seed in seeds:
            proj = seeded_projection_matrix(next(iter(site_tensors.values())).shape[-1], k, seed=seed)
            for key, x in sorted(site_tensors.items()):
                sname = f"b{key[0]}_v{key[1]}"
                xc = x.float() - x.float().mean(dim=0, keepdim=True)
                xp = xc @ proj
                cov = (xp.T @ xp) / float(xp.shape[0])
                cov = 0.5 * (cov + cov.T)
                tr, er, tsv = _eff_rank_from_eigs(torch.linalg.eigvalsh(cov))
                ex = exact[sname]
                tr_err = abs(tr - ex["trace_exact"]) / max(ex["trace_exact"], 1e-12)
                trace_errs.append(tr_err)
                rank_ratios.append(er / max(ex["eff_rank_exact"], 1e-12))
                per_site_seed.setdefault(sname, []).append(
                    {
                        "seed": float(seed),
                        "trace_proj": tr,
                        "trace_rel_err": tr_err,
                        "eff_rank_proj": er,
                        "top_sv_proj": tsv,
                    }
                )
            if exact_paired_cos is not None:
                p1 = site_tensors[(5, 1)].float() @ proj
                p2 = site_tensors[(5, 2)].float() @ proj
                u1 = p1 / p1.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                u2 = p2 / p2.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                p_cos = float((u1 * u2).sum(dim=-1).mean().item())
                cos_errs.append(abs(p_cos - exact_paired_cos))

        mean_tr = sum(trace_errs) / max(len(trace_errs), 1)
        max_tr = max(trace_errs) if trace_errs else 0.0
        mean_cos_err = sum(cos_errs) / max(len(cos_errs), 1) if cos_errs else 0.0
        max_cos_err = max(cos_errs) if cos_errs else 0.0
        by_k[str(k)] = {
            "sketch_dim": k,
            "mean_trace_rel_error": mean_tr,
            "max_trace_rel_error": max_tr,
            "mean_eff_rank_ratio_proj_over_exact": sum(rank_ratios) / max(len(rank_ratios), 1),
            "mean_paired_cos_abs_error": mean_cos_err,
            "max_paired_cos_abs_error": max_cos_err,
            "passes_gate": (mean_tr <= 0.10) and (mean_cos_err <= 0.02),
            "per_site_seed": per_site_seed,
        }

    selected_k = next((k for k in ks if by_k[str(k)]["passes_gate"]), ks[-1])
    return {
        "exact_sites": exact,
        "exact_b5_paired_cosine": exact_paired_cos,
        "calibration_by_k": by_k,
        "selected_k": selected_k,
        "gate": {"mean_trace_rel_error_max": 0.10, "mean_paired_cos_abs_error_max": 0.02},
    }


class ExtendedFloodgatesCollector(FloodgatesSpectralCollector):
    """Extends FloodgatesSpectralCollector with exact normalized displacement and optional E3 sufficient stats."""

    def __init__(
        self,
        *,
        sketch_dim: int = 128,
        projection_seed: int = 20261208,
        capture_calibration: bool = False,
        track_e3_stats: bool = False,
    ) -> None:
        super().__init__(sketch_dim=sketch_dim, projection_seed=projection_seed)
        self.capture_calibration = capture_calibration
        self.track_e3_stats = track_e3_stats
        self.calibration_chunks: dict[tuple[int, int], list[torch.Tensor]] = {}
        self._v1_full_cache: dict[int, torch.Tensor] = {}
        self._disp_sum: dict[int, float] = {}
        self._disp_cnt: dict[int, int] = {}
        self._forward_count: int = 0
        self._last_forward_visits: list[tuple[int, int]] = []
        # Full-dimensional E3 sufficient statistics keyed by (split_tag, site_key)
        self._e3_pos_sum: dict[tuple[str, str], torch.Tensor] = {}
        self._e3_pos_cnt: dict[tuple[str, str], int] = {}
        self._e3_neg_sum: dict[tuple[str, str], torch.Tensor] = {}
        self._e3_neg_cnt: dict[tuple[str, str], int] = {}
        self._active_split: str | None = None
        self._active_pos_mask: torch.Tensor | None = None
        self._active_neg_mask: torch.Tensor | None = None

    def begin_forward(
        self,
        mask: torch.Tensor | None = None,
        *,
        split_tag: str | None = None,
        pos_mask: torch.Tensor | None = None,
        neg_mask: torch.Tensor | None = None,
    ) -> None:
        super().begin_forward(mask=mask)
        self._v1_full_cache.clear()
        self._last_forward_visits = []
        self._forward_count += 1
        self._active_split = split_tag
        self._active_pos_mask = pos_mask
        self._active_neg_mask = neg_mask
        # Keep executed_visits bounded (protocol: aggregate counts instead of retaining indefinitely)
        self.executed_visits.clear()

    def _accum_e3(
        self, split_tag: str, site_key: str, vecs: torch.Tensor, pos_sel: torch.Tensor, neg_sel: torch.Tensor
    ) -> None:
        d = vecs.shape[-1]
        k = (split_tag, site_key)
        if k not in self._e3_pos_sum:
            self._e3_pos_sum[k] = torch.zeros(d, dtype=torch.float64)
            self._e3_pos_cnt[k] = 0
            self._e3_neg_sum[k] = torch.zeros(d, dtype=torch.float64)
            self._e3_neg_cnt[k] = 0
        if bool(pos_sel.any()):
            pv = vecs[pos_sel]
            self._e3_pos_sum[k].add_(pv.double().sum(dim=0))
            self._e3_pos_cnt[k] += int(pv.shape[0])
        if bool(neg_sel.any()):
            nv = vecs[neg_sel]
            self._e3_neg_sum[k].add_(nv.double().sum(dim=0))
            self._e3_neg_cnt[k] += int(nv.shape[0])

    def observe(self, physical_block: int, hidden: torch.Tensor, *, mask: torch.Tensor | None = None) -> None:
        super().observe(physical_block, hidden, mask=mask)
        visit = self._visit_counter[physical_block]
        self._last_forward_visits.append((physical_block, visit))
        site = block_site(physical_block)
        use_mask = mask if mask is not None else self._active_mask

        with torch.no_grad():
            x = hidden.detach().to(device="cpu", dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            b, t, d = x.shape
            if use_mask is not None:
                m = use_mask.detach().to(device="cpu", dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0)
                valid = x[m]
            else:
                m = torch.ones((b, t), dtype=torch.bool)
                valid = x.reshape(-1, d)

            if self.capture_calibration and (physical_block, visit) in CALIBRATION_SITES and valid.shape[0] > 0:
                self.calibration_chunks.setdefault((physical_block, visit), []).append(valid.clone())

            # Exact full-dimensional normalized displacement ||h_2 - h_1|| / (||h_1|| + 1e-8)
            delta_full: torch.Tensor | None = None
            if site == "core" and valid.shape[0] > 0:
                if visit == 1:
                    self._v1_full_cache[physical_block] = valid
                elif visit == 2 and physical_block in self._v1_full_cache:
                    v1 = self._v1_full_cache.pop(physical_block)
                    if v1.shape == valid.shape:
                        delta_full = valid - v1
                        disp = delta_full.norm(dim=-1) / (v1.norm(dim=-1) + 1e-8)
                        self._disp_sum[physical_block] = (
                            self._disp_sum.get(physical_block, 0.0) + float(disp.sum().item())
                        )
                        self._disp_cnt[physical_block] = self._disp_cnt.get(physical_block, 0) + int(disp.numel())

            if (
                self.track_e3_stats
                and self._active_split is not None
                and self._active_pos_mask is not None
                and self._active_neg_mask is not None
                and valid.shape[0] > 0
            ):
                pm = self._active_pos_mask.detach().to(device="cpu", dtype=torch.bool)
                nm = self._active_neg_mask.detach().to(device="cpu", dtype=torch.bool)
                if pm.ndim == 1:
                    pm = pm.unsqueeze(0)
                if nm.ndim == 1:
                    nm = nm.unsqueeze(0)
                pos_sel = pm[m]
                neg_sel = nm[m]
                if site == "core" and visit == 2 and delta_full is not None:
                    self._accum_e3(
                        self._active_split, f"bpd_core_b{physical_block}_delta", delta_full, pos_sel, neg_sel
                    )
                elif site != "core" and visit == 1:
                    self._accum_e3(self._active_split, f"vpd_{site}_b{physical_block}", valid, pos_sel, neg_sel)

    def normalized_visit_displacement(self) -> dict[int, float]:
        return {
            blk: self._disp_sum[blk] / float(self._disp_cnt[blk])
            for blk in sorted(self._disp_cnt)
            if self._disp_cnt[blk] > 0
        }

    def export_extended_report(self) -> dict[str, Any]:
        rep = self.export_report()
        rep["forward_count"] = self._forward_count
        rep["executed_visit_count"] = self._forward_count * 24
        # Add centered covariance trace to each site summary
        for bucket in ("recurrent_bpd_sites", "fixed_depth_vpd_sites"):
            for row in rep[bucket]:
                st = self.stats[(row["physical_block"], row["visit"])]
                if st.token_count > 0 and st.gram is not None and st.sum_proj is not None:
                    mean = st.sum_proj / float(st.token_count)
                    cov = (st.gram / float(st.token_count)) - torch.outer(mean, mean)
                    row["projected_cov_trace"] = float(torch.diagonal(cov).clamp(min=0.0).sum().item())
                else:
                    row["projected_cov_trace"] = 0.0
        rep["core_normalized_visit_displacement"] = self.normalized_visit_displacement()
        return rep

    def export_e3_directions(self, *, null_seed: int = 20261208) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Derive full-width candidate directions on discovery split and verify alignment on validation split."""
        sites = sorted({site_key for (_, site_key) in self._e3_pos_sum})
        gen = torch.Generator(device="cpu").manual_seed(null_seed)
        summary: dict[str, Any] = {}
        basis: dict[str, torch.Tensor] = {}

        def _dir(split_tag: str, site_key: str) -> tuple[torch.Tensor | None, int, int, float]:
            k = (split_tag, site_key)
            np_, nn_ = self._e3_pos_cnt.get(k, 0), self._e3_neg_cnt.get(k, 0)
            if np_ == 0 or nn_ == 0:
                return None, np_, nn_, 0.0
            diff = (self._e3_pos_sum[k] / float(np_)) - (self._e3_neg_sum[k] / float(nn_))
            norm = float(diff.norm().item())
            if norm <= 1e-12:
                return None, np_, nn_, 0.0
            return (diff / norm).float(), np_, nn_, norm

        for s in sites:
            u_disc, dp, dn, dnorm = _dir("discovery", s)
            u_val, vp, vn, vnorm = _dir("validation", s)
            u_shuf_d, _, _, _ = _dir("shuffled_discovery", s)
            u_shuf_v, _, _, _ = _dir("shuffled_validation", s)
            if u_disc is None or u_val is None:
                continue
            align = float(torch.dot(u_disc, u_val).item())
            shuf_align = (
                float(torch.dot(u_shuf_d, u_shuf_v).item())
                if (u_shuf_d is not None and u_shuf_v is not None)
                else 0.0
            )
            # Random subspace null (100 random unit vectors in R^d)
            d = u_disc.numel()
            rand_vecs = torch.randn((100, d), generator=gen, dtype=torch.float32)
            rand_vecs = rand_vecs / rand_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            rand_abs = (rand_vecs @ u_disc).abs()
            summary[s] = {
                "family": "recurrent_bpd" if s.startswith("bpd_") else "fixed_depth_vpd",
                "dim": d,
                "discovery_pos_tokens": dp,
                "discovery_neg_tokens": dn,
                "validation_pos_tokens": vp,
                "validation_neg_tokens": vn,
                "discovery_diff_l2": dnorm,
                "validation_diff_l2": vnorm,
                "split_half_cosine": align,
                "shuffled_label_split_cosine": shuf_align,
                "random_null_mean_abs_cos": float(rand_abs.mean().item()),
                "random_null_p95_abs_cos": float(torch.quantile(rand_abs, 0.95).item()),
                "above_random_p95": abs(align) > float(torch.quantile(rand_abs, 0.95).item()),
            }
            basis[s] = u_disc
        return summary, basis


def freeze_dev_panel_packs(
    dev_base: Path,
    dev_index_path: Path,
    expected_dev_index_sha256: str,
    *,
    packs_per_lane: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load an exact ordered list of up to `packs_per_lane` packs per dev lane via native PackedStream."""
    _ensure_native_paths()
    from packing import PackedStream
    from stream import verify_lane_manifest

    dev_base = Path(dev_base).resolve()
    dev_index_path = Path(dev_index_path).resolve()
    raw = dev_index_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_dev_index_sha256:
        raise ValueError(f"dev index sha256 mismatch: {actual_sha} != {expected_dev_index_sha256}")
    idx = json.loads(raw.decode("utf-8"))
    context = int(idx.get("context", 2048))
    vocab_size = int(idx.get("vocab_size", 49152))
    tok_sha = str(idx["tokenizer_sha256"])

    packs: list[dict[str, Any]] = []
    replay_hasher = hashlib.sha256()
    per_lane_meta: dict[str, dict[str, int]] = {}

    with ExitStack() as stack:
        for lane in sorted(idx["lanes"].keys()):
            meta = idx["lanes"][lane]
            mpath = (dev_base / meta["manifest_path"]).resolve()
            if not mpath.is_relative_to(dev_base):
                raise ValueError(f"lane manifest escapes dev_base: {meta['manifest_path']}")
            verify_lane_manifest(
                mpath,
                meta["manifest_sha256"],
                split="dev",
                expected_tokenizer_sha256=tok_sha,
                context=context,
                vocab_size=vocab_size,
            )
            pstream = stack.enter_context(PackedStream(mpath, meta["manifest_sha256"], "dev", None))
            l_pos = 0
            l_labels = 0
            for p_idx in range(packs_per_lane):
                pack = pstream.next_pack((p_idx + 1) * context)
                if pack is None:
                    raise RuntimeError(f"dev lane {lane!r} exhausted at pack {p_idx}")
                np_cnt = int(pack["nonpadding"])
                lbl_cnt = sum(1 for v in pack["labels_at_query"] if v != -100)
                l_pos += np_cnt
                l_labels += lbl_cnt
                # Split assignment: 0..3 discovery, 4..5 validation, 6..7 reserved for future causal test
                if p_idx < 4:
                    split_role = "discovery"
                elif p_idx < 6:
                    split_role = "validation"
                else:
                    split_role = "reserved_causal_holdout"
                pack_digest = hashlib.sha256(
                    json.dumps(
                        {
                            "lane": lane,
                            "pack_idx": p_idx,
                            "ids": pack["input_ids"],
                            "labels": pack["labels_at_query"],
                            "seg": pack["segment_ids"],
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                replay_hasher.update(pack_digest.encode("ascii"))
                packs.append(
                    {
                        "lane": lane,
                        "pack_idx": p_idx,
                        "split_role": split_role,
                        "pack": pack,
                        "nonpadding": np_cnt,
                        "labels": lbl_cnt,
                        "pack_sha256": pack_digest,
                    }
                )
            per_lane_meta[lane] = {"packs": packs_per_lane, "nonpadding": l_pos, "labels": l_labels}

    meta_out = {
        "dev_index_sha256": expected_dev_index_sha256,
        "packs_per_lane": packs_per_lane,
        "total_packs": len(packs),
        "replay_sha256": replay_hasher.hexdigest(),
        "per_lane": per_lane_meta,
        "split_counts": {
            r: sum(1 for x in packs if x["split_role"] == r)
            for r in ("discovery", "validation", "reserved_causal_holdout")
        },
    }
    return packs, meta_out


def _per_token_nll(
    net: torch.nn.Module, ids: torch.Tensor, pos: torch.Tensor, seg: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Compute per-token cross-entropy NLL (B, T) for supervised query outcome contrasts (read-only)."""
    _ensure_native_paths()
    from packing import sdpa_mask
    from restart import schedule
    from tpu_backend import _tpu_block_op

    with torch.no_grad():
        h = net.embed(ids).float()
        mask = sdpa_mask(seg)
        for i in schedule(2, 1):
            blk = net.blocks[i]
            h = _tpu_block_op(
                h,
                pos,
                mask,
                blk.n1,
                blk.q.weight,
                blk.kp.weight,
                blk.v.weight,
                blk.o.weight,
                blk.n2,
                blk.gate.weight,
                blk.up.weight,
                blk.down.weight,
                blk.h,
                blk.kv,
                blk.k,
            )
        hn = net.norm(h).to(net.embed.weight.dtype)
        logits = torch.nn.functional.linear(hn, net.embed.weight).float()
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(y.shape)
        return ce


def _run_checkpoint_extraction(
    *,
    label: str,
    ckpt_dir: Path,
    expected_manifest_sha256: str,
    expected_recipe_sha256: str,
    packs: list[dict[str, Any]],
    device: torch.device,
    sketch_dim: int,
    do_calibration: bool,
    e3_outcome_masks: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None,
    guard: Any,
) -> tuple[dict[str, Any], dict[int, torch.Tensor], dict[str, Any] | None, dict[str, torch.Tensor] | None]:
    _ensure_native_paths()
    from colab10m_xla import tensors
    from restart import Aleph
    from tpu_backend import make_tpu_loss_fn, prepare_tpu_working_model

    t0 = time.monotonic()
    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    load_meta = load_inference_weights_only(
        ckpt_dir,
        net,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_recipe_sha256=expected_recipe_sha256,
    )
    prepare_tpu_working_model(net, device)
    net.eval()
    load_s = round(time.monotonic() - t0, 3)

    uninst_fwd = make_tpu_loss_fn(net, compile_tpu=False, remat=False)
    collector = ExtendedFloodgatesCollector(
        sketch_dim=sketch_dim,
        projection_seed=CALIBRATION_SEEDS[0],
        capture_calibration=do_calibration,
        track_e3_stats=(e3_outcome_masks is not None),
    )
    obs_fwd = make_observed_native_loss_fn(net, collector)

    # Also track per-lane collectors for E2 per-lane geometry comparison
    lane_collectors: dict[str, ExtendedFloodgatesCollector] = {}

    max_loss_abs_diff = 0.0
    uninst_s = 0.0
    obs_s = 0.0
    pack_losses: list[dict[str, Any]] = []
    token_nlls: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        for idx_p, item in enumerate(packs):
            guard()
            lane = item["lane"]
            if lane not in lane_collectors:
                lane_collectors[lane] = ExtendedFloodgatesCollector(
                    sketch_dim=sketch_dim, projection_seed=CALIBRATION_SEEDS[0]
                )
            ids, docpos, seg, y = tensors(item["pack"], device, 2048)

            # 1. Uninstrumented native forward (remat=False, no grad)
            t_u = time.monotonic()
            loss_u = float(uninst_fwd(ids, docpos, seg, y).detach().cpu())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            uninst_s += time.monotonic() - t_u

            # 2. Observed forward (full collector; capture calibration only on pack_idx == 0 per lane)
            collector.capture_calibration = do_calibration and (item["pack_idx"] == 0)
            t_o = time.monotonic()
            loss_o = float(obs_fwd(ids, docpos, seg, y).detach().cpu())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            obs_s += time.monotonic() - t_o

            # Verify exact 24 executed visits and schedule order
            actual_blocks = tuple(b for b, _ in collector._last_forward_visits)
            if actual_blocks != EXPECTED_SCHEDULE:
                raise RuntimeError(f"schedule mismatch on {label} pack {idx_p}: {actual_blocks}")
            diff = abs(loss_o - loss_u)
            max_loss_abs_diff = max(max_loss_abs_diff, diff)
            if diff > 1e-4:
                raise RuntimeError(f"observer invariance failed on {label} pack {idx_p}: diff={diff}")

            pack_losses.append(
                {
                    "lane": lane,
                    "pack_idx": item["pack_idx"],
                    "split_role": item["split_role"],
                    "labels": item["labels"],
                    "loss_sum": loss_o,
                    "nll": loss_o / max(item["labels"], 1),
                    "abs_diff_vs_uninstrumented": diff,
                }
            )

            # 3. Lane-specific geometry pass (reuse same read-only observer)
            lane_obs = make_observed_native_loss_fn(net, lane_collectors[lane])
            _ = lane_obs(ids, docpos, seg, y)

            # 4. Per-token NLL for discovery/validation packs (used to define paired outcome contrasts for E3)
            if item["split_role"] in ("discovery", "validation"):
                token_nlls[idx_p] = _per_token_nll(net, ids, docpos, seg, y).cpu()

        # 5. If E3 outcome masks provided, run read-only E3 sufficient-stat pass on discovery + validation packs ONLY
        e3_summary: dict[str, Any] | None = None
        e3_basis: dict[str, torch.Tensor] | None = None
        if e3_outcome_masks is not None:
            e3_collector = ExtendedFloodgatesCollector(
                sketch_dim=sketch_dim,
                projection_seed=CALIBRATION_SEEDS[0],
                capture_calibration=False,
                track_e3_stats=True,
            )
            for idx_p, (pos_m, neg_m, shuf_pos_m, shuf_neg_m) in e3_outcome_masks.items():
                guard()
                item = packs[idx_p]
                split_role = item["split_role"]
                assert split_role in ("discovery", "validation"), f"E3 must not touch {split_role}"
                ids, docpos, seg, y = tensors(item["pack"], device, 2048)

                # Real outcome-conditioned pass
                e3_collector.begin_forward(mask=(y != -100), split_tag=split_role, pos_mask=pos_m, neg_mask=neg_m)
                # Call forward body with custom begin_forward already set:
                _run_observed_body_no_reset(net, e3_collector, ids, docpos, seg, y)

                # Shuffled-label null pass
                e3_collector.begin_forward(
                    mask=(y != -100), split_tag=f"shuffled_{split_role}", pos_mask=shuf_pos_m, neg_mask=shuf_neg_m
                )
                _run_observed_body_no_reset(net, e3_collector, ids, docpos, seg, y)
            e3_summary, e3_basis = e3_collector.export_e3_directions()

    calib_res: dict[str, Any] | None = None
    if do_calibration and collector.calibration_chunks:
        stacked = {k: torch.cat(v, dim=0) for k, v in collector.calibration_chunks.items()}
        calib_res = calibrate_projections(stacked)
        collector.calibration_chunks.clear()

    peak_vram = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    report = {
        "label": label,
        "load_meta": load_meta,
        "load_seconds": load_s,
        "uninstrumented_seconds": round(uninst_s, 3),
        "observed_seconds": round(obs_s, 3),
        "observer_overhead_ratio": round(obs_s / max(uninst_s, 1e-6), 3),
        "max_loss_abs_diff_vs_uninstrumented": max_loss_abs_diff,
        "all_24_visits_verified": True,
        "peak_cuda_reserved_bytes": peak_vram,
        "overall_nll": sum(r["loss_sum"] for r in pack_losses) / max(sum(r["labels"] for r in pack_losses), 1),
        "pack_losses": pack_losses,
        "geometry": collector.export_extended_report(),
        "per_lane_geometry": {ln: lc.export_extended_report() for ln, lc in sorted(lane_collectors.items())},
        "calibration": calib_res,
    }
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report, token_nlls, e3_summary, e3_basis


def _run_observed_body_no_reset(
    net: torch.nn.Module,
    collector: ExtendedFloodgatesCollector,
    ids: torch.Tensor,
    pos: torch.Tensor,
    seg: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    _ensure_native_paths()
    from packing import sdpa_mask
    from restart import schedule
    from tpu_backend import _tpu_block_op, _tpu_head_loss_op

    h = net.embed(ids).float()
    mask = sdpa_mask(seg)
    for i in schedule(2, 1):
        blk = net.blocks[i]
        h = _tpu_block_op(
            h, pos, mask, blk.n1, blk.q.weight, blk.kp.weight, blk.v.weight, blk.o.weight,
            blk.n2, blk.gate.weight, blk.up.weight, blk.down.weight, blk.h, blk.kv, blk.k,
        )
        collector.observe(i, h)
    return _tpu_head_loss_op(h, net.norm, net.embed.weight, y)


def _run_e3_only(
    *,
    ckpt_dir: Path,
    expected_manifest_sha256: str,
    expected_recipe_sha256: str,
    packs: list[dict[str, Any]],
    device: torch.device,
    sketch_dim: int,
    e3_outcome_masks: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    guard: Any,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Run strictly read-only Phase E3 sufficient-statistic extraction on discovery + validation packs only."""
    _ensure_native_paths()
    from colab10m_xla import tensors
    from restart import Aleph
    from tpu_backend import prepare_tpu_working_model

    net = Aleph(2048, 49152, heads=16, kv=4, core_ff=8960)
    load_inference_weights_only(
        ckpt_dir,
        net,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_recipe_sha256=expected_recipe_sha256,
    )
    prepare_tpu_working_model(net, device)
    net.eval()

    e3_collector = ExtendedFloodgatesCollector(
        sketch_dim=sketch_dim,
        projection_seed=CALIBRATION_SEEDS[0],
        capture_calibration=False,
        track_e3_stats=True,
    )
    with torch.no_grad():
        for idx_p, (pos_m, neg_m, shuf_pos_m, shuf_neg_m) in sorted(e3_outcome_masks.items()):
            guard()
            item = packs[idx_p]
            split_role = item["split_role"]
            assert split_role in ("discovery", "validation"), f"E3 must not touch {split_role}"
            ids, docpos, seg, y = tensors(item["pack"], device, 2048)

            e3_collector.begin_forward(mask=(y != -100), split_tag=split_role, pos_mask=pos_m, neg_mask=neg_m)
            _run_observed_body_no_reset(net, e3_collector, ids, docpos, seg, y)

            e3_collector.begin_forward(
                mask=(y != -100), split_tag=f"shuffled_{split_role}", pos_mask=shuf_pos_m, neg_mask=shuf_neg_m
            )
            _run_observed_body_no_reset(net, e3_collector, ids, docpos, seg, y)
    summary, basis = e3_collector.export_e3_directions()
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, basis


def build_e3_outcome_masks(
    packs: list[dict[str, Any]],
    parent_nlls: dict[int, torch.Tensor],
    child_nlls: dict[int, torch.Tensor],
    *,
    shuffle_seed: int = 20261208,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Define balanced paired outcome masks (improved vs degraded tokens under child vs parent) + shuffled null."""
    gen = torch.Generator(device="cpu").manual_seed(shuffle_seed)
    masks: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for idx_p, p_nll in sorted(parent_nlls.items()):
        c_nll = child_nlls[idx_p]
        item = packs[idx_p]
        valid = torch.tensor(item["pack"]["labels_at_query"], dtype=torch.long).unsqueeze(0) != -100
        # Improvement delta > 0 means child reduced token NLL relative to parent (top-quartile vs bottom-quartile)
        delta = (p_nll - c_nll)
        v_vals = delta[valid]
        q75 = float(torch.quantile(v_vals, 0.75).item())
        q25 = float(torch.quantile(v_vals, 0.25).item())
        pos_m = valid & (delta >= q75)
        neg_m = valid & (delta <= q25)
        # Shuffled-label null: randomly permute valid token indices into matched-size pos/neg sets
        valid_idx = torch.nonzero(valid.reshape(-1), as_tuple=False).reshape(-1)
        perm = valid_idx[torch.randperm(valid_idx.numel(), generator=gen)]
        n_pos = int(pos_m.sum().item())
        n_neg = int(neg_m.sum().item())
        shuf_pos = torch.zeros_like(valid).reshape(-1)
        shuf_neg = torch.zeros_like(valid).reshape(-1)
        shuf_pos[perm[:n_pos]] = True
        shuf_neg[perm[n_pos : n_pos + n_neg]] = True
        masks[idx_p] = (pos_m, neg_m, shuf_pos.reshape(valid.shape), shuf_neg.reshape(valid.shape))
    return masks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--outer-watchdog-confirmed", action="store_true")
    p.add_argument("--parent-v1-dir", type=Path, required=True)
    p.add_argument("--expected-parent-sha256", required=True)
    p.add_argument("--child-v2-dir", type=Path, required=True)
    p.add_argument("--expected-child-sha256", required=True)
    p.add_argument("--expected-recipe-sha256", required=True)
    p.add_argument("--dev-base", type=Path, required=True)
    p.add_argument("--dev-index", type=Path, required=True)
    p.add_argument("--expected-dev-index-sha256", required=True)
    p.add_argument("--packs-per-lane", type=int, default=8)
    p.add_argument("--sketch-dim", type=int, default=128)
    p.add_argument("--gpu-cap-gib", type=float, default=12.5)
    p.add_argument("--host-reserve-gib", type=float, default=1.5)
    p.add_argument("--wall-seconds", type=int, default=1800)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-basis-pt", type=Path, required=True)
    args = p.parse_args()

    if not (args.execute and args.outer_watchdog_confirmed and 0 < args.wall_seconds <= 3600):
        p.error("explicit bounded execution and independent watchdog required")
    for out_p in (args.out_json, args.out_basis_pt):
        if out_p.resolve().is_relative_to(ROOT):
            p.error("outputs must stay outside Git checkout")
        out_p.parent.mkdir(parents=True, exist_ok=True)

    _ensure_native_paths()
    from probe_cuda import LocalCUDABackend, host_peak_rss_kib
    from run_cuda02 import host_available

    backend = LocalCUDABackend()
    cap = int(args.gpu_cap_gib * GIB)
    reserve = args.host_reserve_gib * GIB
    torch.cuda.set_per_process_memory_fraction(cap / backend.identity["memory_limit"], 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_num_threads(min(20, os.cpu_count() or 1))

    t0 = time.monotonic()
    deadline = t0 + args.wall_seconds

    def guard() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("wall cap reached")
        h = host_available()
        if min(h["available_physical"], h.get("available_commit", float("inf"))) < reserve:
            raise MemoryError("host physical/commit reserve exhausted")
        if torch.cuda.memory_reserved(0) > cap:
            raise MemoryError("CUDA allocator reserve exceeded cap")

    packs, panel_meta = freeze_dev_panel_packs(
        args.dev_base, args.dev_index, args.expected_dev_index_sha256, packs_per_lane=args.packs_per_lane
    )
    print(f"[E1] Froze {panel_meta['total_packs']} dev packs, replay={panel_meta['replay_sha256'][:16]}", flush=True)

    # Pass 1: 400M AdamW Parent (+ exact-vs-projected k=64/128/256 calibration on 4 packs)
    parent_rep, parent_nlls, _, _ = _run_checkpoint_extraction(
        label="parent_400m_adamw_v1",
        ckpt_dir=args.parent_v1_dir,
        expected_manifest_sha256=args.expected_parent_sha256,
        expected_recipe_sha256=args.expected_recipe_sha256,
        packs=packs,
        device=backend.device,
        sketch_dim=args.sketch_dim,
        do_calibration=True,
        e3_outcome_masks=None,
        guard=guard,
    )
    print(
        f"[E1/E2] Parent done: nll={parent_rep['overall_nll']:.6f} "
        f"max_diff={parent_rep['max_loss_abs_diff_vs_uninstrumented']:.2e} "
        f"calib_selected_k={parent_rep['calibration']['selected_k']}",
        flush=True,
    )

    # Pass 2: 401.05M Muon-zero Child (first get NLLs + geometry, then compute E3 paired outcome contrasts)
    child_rep, child_nlls, _, _ = _run_checkpoint_extraction(
        label="child_401m_muon_zero_v2",
        ckpt_dir=args.child_v2_dir,
        expected_manifest_sha256=args.expected_child_sha256,
        expected_recipe_sha256=args.expected_recipe_sha256,
        packs=packs,
        device=backend.device,
        sketch_dim=args.sketch_dim,
        do_calibration=False,
        e3_outcome_masks=None,
        guard=guard,
    )
    print(
        f"[E1/E2] Child done: nll={child_rep['overall_nll']:.6f} "
        f"max_diff={child_rep['max_loss_abs_diff_vs_uninstrumented']:.2e}",
        flush=True,
    )

    # Pass 3 (Phase E3): Full-dimensional BPD/VPD candidate direction extraction on Child (discovery + validation only)
    e3_masks = build_e3_outcome_masks(packs, parent_nlls, child_nlls)
    e3_summary, e3_basis = _run_e3_only(
        ckpt_dir=args.child_v2_dir,
        expected_manifest_sha256=args.expected_child_sha256,
        expected_recipe_sha256=args.expected_recipe_sha256,
        packs=packs,
        device=backend.device,
        sketch_dim=args.sketch_dim,
        e3_outcome_masks=e3_masks,
        guard=guard,
    )
    torch.save(e3_basis, args.out_basis_pt)
    basis_sha = sha256_file(args.out_basis_pt)
    print(f"[E3] Candidate basis saved ({len(e3_basis)} sites, sha256={basis_sha[:16]})", flush=True)

    out_payload = {
        "schema": "aleph.dg-cuda-04e.extraction.v1",
        "read_only": True,
        "steering_interventions": False,
        "optimizer_updates": False,
        "production_checkpoint_promoted": False,
        "missing_controls_not_retrained": ["adamw_control", "muon_mapped_m"],
        "hardware": backend.identity,
        "host_peak_rss_kib": host_peak_rss_kib(),
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "panel": panel_meta,
        "parent": parent_rep,
        "child": child_rep,
        "e3_candidate_directions": e3_summary,
        "e3_basis_sha256": basis_sha,
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[COMPLETE] total_wall_s={out_payload['total_wall_seconds']}", flush=True)


if __name__ == "__main__":
    main()
