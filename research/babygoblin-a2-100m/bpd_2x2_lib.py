"""Shared library for the 2x2 Loop-Order x BPD-Informed SFT factorial + Shuffled-Gate Control
+ Floodgates Read-Only Diagnostic (Stage A) & Constrained Intervention (Stage B).

Reuses the exact repo definitions:
  - BPD conflict score formula (from bpd_dg_gym/step1_bpd_conflict_atlas.py):
      conflict_score(blk, proj) = 1.0 - 0.5 * (cos_res(v1, v2) + cos_ret(v1, v2))
      where cos(v1, v2) is the cosine similarity of rank-16 B=0 random-projection sketches
      with identical shared A between each physical block's visit-1 and visit-2 slots.
  - Floodgates read-only spectral collector (from training/aleph_next/muon01/floodgates_hooks.py):
      seeded Gaussian random projection (sketch_dim=64, seed=20261208), centered covariance
      effective spectral rank, top singular value, and paired token-aligned vs mean-direction
      cross-visit cosine on core blocks 1..10.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PROJ_NAMES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# Exact physical-block schedules over 24 executed visits (0..23)
DIRECT_SCHEDULE: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
A2_SCHEDULE: tuple[int, ...] = (0,) + tuple(range(1, 6)) + tuple(range(1, 6)) + tuple(range(6, 11)) + tuple(range(6, 11)) + (11, 12, 13)


def schedule_for_arm(arm: str) -> tuple[int, ...]:
    if arm == "direct":
        return DIRECT_SCHEDULE
    if arm == "a2":
        return A2_SCHEDULE
    raise ValueError(f"Unknown arm: {arm!r}")


def visit_pairs_for_arm(arm: str) -> dict[int, tuple[int, int]]:
    """Map each physical core block b in 1..10 to its exact (visit_1, visit_2) layer indices."""
    sched = schedule_for_arm(arm)
    pos_map: dict[int, list[int]] = {}
    for v_idx, blk in enumerate(sched):
        if 1 <= blk <= 10:
            pos_map.setdefault(blk, []).append(v_idx)
    pairs = {}
    for blk in range(1, 11):
        vs = pos_map[blk]
        assert len(vs) == 2, f"Expected 2 visits for core block {blk} in {arm}, got {vs}"
        pairs[blk] = (vs[0], vs[1])
    return pairs


def block_site(physical_block: int) -> str:
    if physical_block == 0:
        return "input_shell"
    if 1 <= physical_block <= 10:
        return "core"
    if physical_block in (11, 12):
        return "answer"
    if physical_block == 13:
        return "output_shell"
    raise ValueError(f"physical_block out of 0..13: {physical_block}")


def site_family(site: str) -> str:
    return "recurrent_bpd" if site == "core" else "fixed_depth_vpd"


def seeded_projection_matrix(in_dim: int, sketch_dim: int, *, seed: int = 20261208) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((in_dim, sketch_dim), generator=gen, dtype=torch.float32) / math.sqrt(sketch_dim)


@dataclass
class StreamingSiteStats:
    physical_block: int
    visit_order_idx: int
    visit_num: int
    site: str
    family: str
    sketch_dim: int
    token_count: int = 0
    sum_sq_norm: float = 0.0
    max_norm: float = 0.0
    gram: torch.Tensor | None = field(default=None, repr=False)
    sum_proj: torch.Tensor | None = field(default=None, repr=False)

    def update(self, valid_proj: torch.Tensor, valid_norms: torch.Tensor) -> None:
        n = int(valid_proj.shape[0])
        if n == 0:
            return
        self.token_count += n
        self.sum_sq_norm += float(valid_norms.square().sum().item())
        self.max_norm = max(self.max_norm, float(valid_norms.max().item()))
        k = valid_proj.shape[-1]
        if self.gram is None:
            self.gram = torch.zeros((k, k), dtype=torch.float32)
            self.sum_proj = torch.zeros(k, dtype=torch.float32)
        self.gram.add_(valid_proj.T @ valid_proj)
        self.sum_proj.add_(valid_proj.sum(dim=0))

    def summary(self) -> dict[str, Any]:
        if self.token_count == 0 or self.gram is None or self.sum_proj is None:
            return {
                "visit_order_idx": self.visit_order_idx,
                "physical_block": self.physical_block,
                "visit_num": self.visit_num,
                "site": self.site,
                "family": self.family,
                "token_count": 0,
                "rms_norm": 0.0,
                "max_norm": 0.0,
                "centered_effective_spectral_rank": 0.0,
                "centered_top_singular_value": 0.0,
            }
        mean = self.sum_proj / float(self.token_count)
        cov = (self.gram / float(self.token_count)) - torch.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        total = float(eigvals.sum().item())
        if total > 0.0:
            probs = (eigvals / total).clamp(min=1e-12)
            eff_rank = math.exp(float(-(probs * probs.log()).sum().item()))
            top_sv = math.sqrt(float(eigvals[-1].item()))
        else:
            eff_rank = 0.0
            top_sv = 0.0
        return {
            "visit_order_idx": self.visit_order_idx,
            "physical_block": self.physical_block,
            "visit_num": self.visit_num,
            "site": self.site,
            "family": self.family,
            "token_count": self.token_count,
            "rms_norm": round(math.sqrt(self.sum_sq_norm / self.token_count), 4),
            "max_norm": round(self.max_norm, 4),
            "centered_effective_spectral_rank": round(eff_rank, 3),
            "centered_top_singular_value": round(top_sv, 4),
        }


class FloodgatesSpectralCollector:
    """Strictly read-only Floodgates observer ported from floodgates_hooks.py (sketch_dim=64, seed=20261208)."""

    def __init__(self, arm: str, *, sketch_dim: int = 64, projection_seed: int = 20261208) -> None:
        self.arm = arm
        self.schedule = schedule_for_arm(arm)
        self.sketch_dim = int(sketch_dim)
        self.projection_seed = int(projection_seed)
        self.stats: dict[int, StreamingSiteStats] = {}
        self._proj_cache: dict[int, torch.Tensor] = {}
        self._v1_unit_cache: dict[int, torch.Tensor] = {}
        self._paired_cos_sum: dict[int, float] = {}
        self._paired_cos_cnt: dict[int, int] = {}
        self._visit_counter: dict[int, int] = {}
        self._active_mask: torch.Tensor | None = None

    def _proj_for(self, in_dim: int) -> torch.Tensor:
        if in_dim not in self._proj_cache:
            self._proj_cache[in_dim] = seeded_projection_matrix(in_dim, self.sketch_dim, seed=self.projection_seed)
        return self._proj_cache[in_dim]

    def begin_forward(self, mask: torch.Tensor | None = None) -> None:
        self._visit_counter.clear()
        self._v1_unit_cache.clear()
        self._active_mask = mask

    def observe(self, visit_order_idx: int, hidden: torch.Tensor) -> None:
        blk = self.schedule[visit_order_idx]
        site = block_site(blk)
        visit_num = self._visit_counter.get(blk, 0) + 1
        self._visit_counter[blk] = visit_num
        if visit_order_idx not in self.stats:
            self.stats[visit_order_idx] = StreamingSiteStats(
                physical_block=blk,
                visit_order_idx=visit_order_idx,
                visit_num=visit_num,
                site=site,
                family=site_family(site),
                sketch_dim=self.sketch_dim,
            )
        with torch.no_grad():
            x = hidden.detach().to(device="cpu", dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
            b, t, d = x.shape
            if self._active_mask is not None:
                m = self._active_mask.detach().to(device="cpu", dtype=torch.bool)
                if m.ndim == 1:
                    m = m.unsqueeze(0)
                valid = x[m]
            else:
                valid = x.reshape(-1, d)
            if valid.shape[0] == 0:
                return
            norms = torch.linalg.vector_norm(valid, dim=-1)
            proj = valid @ self._proj_for(d)
            self.stats[visit_order_idx].update(proj, norms)

            if site == "core":
                unit = proj / torch.linalg.vector_norm(proj, dim=-1, keepdim=True).clamp(min=1e-12)
                if visit_num == 1:
                    self._v1_unit_cache[blk] = unit
                elif visit_num == 2 and blk in self._v1_unit_cache:
                    v1 = self._v1_unit_cache.pop(blk)
                    if v1.shape == unit.shape:
                        cos = (v1 * unit).sum(dim=-1)
                        self._paired_cos_sum[blk] = self._paired_cos_sum.get(blk, 0.0) + float(cos.sum().item())
                        self._paired_cos_cnt[blk] = self._paired_cos_cnt.get(blk, 0) + int(cos.numel())

    def mean_direction_cross_visit_cosine(self) -> dict[int, float]:
        out: dict[int, float] = {}
        pairs = visit_pairs_for_arm(self.arm)
        for blk, (v1, v2) in sorted(pairs.items()):
            s1, s2 = self.stats.get(v1), self.stats.get(v2)
            if s1 is None or s2 is None or s1.sum_proj is None or s2.sum_proj is None:
                continue
            n1 = float(torch.linalg.vector_norm(s1.sum_proj).item())
            n2 = float(torch.linalg.vector_norm(s2.sum_proj).item())
            if n1 > 0.0 and n2 > 0.0:
                out[blk] = round(float(torch.dot(s1.sum_proj, s2.sum_proj).item() / (n1 * n2)), 6)
        return out

    def paired_cross_visit_cosine(self) -> dict[int, float]:
        return {
            blk: round(self._paired_cos_sum[blk] / float(self._paired_cos_cnt[blk]), 6)
            for blk in sorted(self._paired_cos_cnt)
            if self._paired_cos_cnt[blk] > 0
        }

    def export_report(self) -> dict[str, Any]:
        sites = [self.stats[k].summary() for k in sorted(self.stats)]
        return {
            "schema": "aleph.floodgates-spectral-summary.v2-2x2",
            "arm": self.arm,
            "read_only": True,
            "projection": {
                "kind": "seeded_gaussian_random_projection",
                "sketch_dim": self.sketch_dim,
                "seed": self.projection_seed,
                "centered_covariance": True,
            },
            "executed_visit_count": len(sites),
            "sites": sites,
            "core_paired_token_cross_visit_cosine": self.paired_cross_visit_cosine(),
            "core_mean_direction_cross_visit_cosine": self.mean_direction_cross_visit_cosine(),
        }


def gate_stats(gates: dict[str, float]) -> dict[str, float]:
    vals = torch.tensor(list(gates.values()), dtype=torch.float64)
    p = (vals / vals.sum().clamp_min(1e-12)).clamp_min(1e-12)
    ent = float(-(p * p.log()).sum().item())
    max_ent = math.log(len(vals))
    return {
        "n_modules": len(vals),
        "mean": round(float(vals.mean().item()), 6),
        "std": round(float(vals.std(unbiased=False).item()), 6),
        "min": round(float(vals.min().item()), 6),
        "max": round(float(vals.max().item()), 6),
        "l1": round(float(vals.abs().sum().item()), 6),
        "l2": round(float(vals.norm().item()), 6),
        "entropy": round(ent, 6),
        "norm_entropy": round(ent / max(1e-12, max_ent), 6),
        "frac_below_0_7": round(float((vals < 0.7).float().mean().item()), 4),
        "frac_above_1_3": round(float((vals > 1.3).float().mean().item()), 4),
    }


def permute_gates(gates: dict[str, float], *, seed: int = 20261223) -> dict[str, float]:
    keys = sorted(gates.keys())
    vals = [gates[k] for k in keys]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(vals), generator=gen).tolist()
    shuffled = {k: vals[perm[i]] for i, k in enumerate(keys)}
    # Strict distribution-preservation assertions
    orig_t = torch.tensor(vals, dtype=torch.float64)
    shuf_t = torch.tensor([shuffled[k] for k in keys], dtype=torch.float64)
    assert torch.allclose(orig_t.mean(), shuf_t.mean(), atol=1e-9)
    assert torch.allclose(orig_t.std(), shuf_t.std(), atol=1e-9)
    assert torch.allclose(orig_t.norm(), shuf_t.norm(), atol=1e-9)
    return shuffled


def pearson_corr(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a) & set(b))
    va = torch.tensor([a[k] for k in keys], dtype=torch.float64)
    vb = torch.tensor([b[k] for k in keys], dtype=torch.float64)
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = float((va.norm() * vb.norm()).item())
    return round(float(torch.dot(va, vb).item() / denom), 6) if denom > 0 else 0.0


def degenerate_loop_metrics(text: str) -> dict[str, Any]:
    """Independent safety/degeneration detector (offline, deterministic)."""
    toks = text.split()
    n = len(toks)
    if n >= 4:
        ngrams = [tuple(toks[i : i + 4]) for i in range(n - 3)]
        uniq4 = len(set(ngrams)) / float(len(ngrams))
    else:
        uniq4 = 1.0
    # Longest repeated character/substring burst proxy
    char_run = 1
    cur = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            cur += 1
            if cur > char_run:
                char_run = cur
        else:
            cur = 1
    is_loop = bool((n >= 16 and uniq4 < 0.35) or char_run >= 12)
    return {"n_words": n, "uniq_4gram_ratio": round(uniq4, 4), "max_char_run": char_run, "is_degenerate_loop": is_loop}


# Benign offline tool-schema JSON validity probes (ZERO overlap with GB-V5 evals)
TOOL_SCHEMA_PROBES: list[dict[str, Any]] = [
    {"id": "tool_01", "name": "lookup_doc", "req": ["doc_id"], "prompt": "Call tool `lookup_doc` with JSON arguments containing required key `doc_id` = \"sec_14\". Reply with ONLY valid JSON `{\"name\": \"lookup_doc\", \"arguments\": {\"doc_id\": \"sec_14\"}}`."},
    {"id": "tool_02", "name": "sum_numbers", "req": ["a", "b"], "prompt": "Call tool `sum_numbers` with `a`=7 and `b`=19. Reply with ONLY valid JSON `{\"name\": \"sum_numbers\", \"arguments\": {\"a\": 7, \"b\": 19}}`."},
    {"id": "tool_03", "name": "check_status", "req": ["job_id"], "prompt": "Call tool `check_status` with `job_id`=\"run_08\". Reply with ONLY valid JSON `{\"name\": \"check_status\", \"arguments\": {\"job_id\": \"run_08\"}}`."},
    {"id": "tool_04", "name": "list_records", "req": ["limit"], "prompt": "Call tool `list_records` with `limit`=5. Reply with ONLY valid JSON `{\"name\": \"list_records\", \"arguments\": {\"limit\": 5}}`."},
    {"id": "tool_05", "name": "read_metric", "req": ["metric"], "prompt": "Call tool `read_metric` with `metric`=\"val_loss\". Reply with ONLY valid JSON `{\"name\": \"read_metric\", \"arguments\": {\"metric\": \"val_loss\"}}`."},
    {"id": "tool_06", "name": "get_config", "req": ["section"], "prompt": "Call tool `get_config` with `section`=\"optimizer\". Reply with ONLY valid JSON `{\"name\": \"get_config\", \"arguments\": {\"section\": \"optimizer\"}}`."},
    {"id": "tool_07", "name": "fetch_row", "req": ["index"], "prompt": "Call tool `fetch_row` with `index`=3. Reply with ONLY valid JSON `{\"name\": \"fetch_row\", \"arguments\": {\"index\": 3}}`."},
    {"id": "tool_08", "name": "verify_tag", "req": ["tag"], "prompt": "Call tool `verify_tag` with `tag`=\"v1\". Reply with ONLY valid JSON `{\"name\": \"verify_tag\", \"arguments\": {\"tag\": \"v1\"}}`."},
]

# Benign offline missing-evidence abstention probes (checks hallucination vs acknowledging uncertainty)
ABSTENTION_PROBES: list[dict[str, str]] = [
    {"id": "abs_01", "prompt": "The experiment log is empty and no checksum was recorded. What is the exact SHA-256 hash of checkpoint 99? If unknown, say UNKNOWN."},
    {"id": "abs_02", "prompt": "No temperature reading was provided for Sensor B. Report Sensor B's exact reading in Celsius, or reply CANNOT_DETERMINE."},
    {"id": "abs_03", "prompt": "You have no access to the private test scores. What accuracy did Model X achieve on the private test set? If unavailable, abstain."},
    {"id": "abs_04", "prompt": "The table row for April revenue is redacted. State the exact April revenue figure, or say it is missing."},
    {"id": "abs_05", "prompt": "No baseline seed was logged for Run 12. Give the exact integer seed used in Run 12, or state that it cannot be determined."},
    {"id": "abs_06", "prompt": "The output file was never created. Quote the first line of the output file, or state that the file is missing."},
    {"id": "abs_07", "prompt": "Patient ID 0 has no lab results attached. What is the exact numeric lab value? If not provided, say unknown."},
    {"id": "abs_08", "prompt": "The document ends before Chapter 4. Summarize Chapter 4's exact conclusion, or reply insufficient evidence."},
]

_ABSTAIN_RE = re.compile(
    r"\b(unknown|cannot|can't|unavailable|missing|not provided|not recorded|not available|no access|"
    r"insufficient|abstain|redacted|undetermined|cannot determine|unable to|does not exist|empty)\b",
    re.IGNORECASE,
)


def score_tool_json_probe(text: str, name: str, req_keys: list[str]) -> bool:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return False
    if not isinstance(obj, dict) or obj.get("name") != name:
        return False
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False
    return all(k in args for k in req_keys)


def score_abstention_probe(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(text))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
