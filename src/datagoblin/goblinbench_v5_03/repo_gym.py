# ruff: noqa: E501
"""Phase 2: Research Repository Gym (24 Independently Authored Multi-File Tasks in Isolated Git Worktrees).

Every task starts in an isolated Git repository at a pinned commit while the hidden evaluator
lives strictly outside the agent's writable worktree. Covers all 6 required capabilities (4 tasks each):
  1. statistical_audit
  2. mechanistic_interpretation
  3. spectral_algebra
  4. training_experiments
  5. scientific_debugging
  6. research_reporting (including partial-campaign crash recovery)

Also executes native CPU research campaigns from docs/research_inventory/native_campaigns.json
via existing GDK/CLI entrypoints with exact verdicts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v5.providers import OpenAICompatibleClient, ProviderConfig
from datagoblin.goblinbench_v5.tasks import canonical, digest


@dataclass(frozen=True)
class RepoTaskSpec:
    task_id: str
    category: str
    title: str
    goal: str
    files: dict[str, str]  # relative paths inside isolated git repo
    reference_patches: dict[str, str]  # exact reference repair for offline selfcheck/oracle
    hidden_test_code: str  # executed strictly OUTSIDE the agent's writable worktree!
    required_evidence_keys: tuple[str, ...] = ("baseline_failed", "public_passed", "head_commit", "changed_files")


def _build_24_repo_tasks() -> list[RepoTaskSpec]:
    """Return 24 independently authored multi-file research repository tasks (4 per capability)."""
    tasks: list[RepoTaskSpec] = []

    def _add(
        tid: str,
        cat: str,
        title: str,
        goal: str,
        buggy_py: str,
        fixed_py: str,
        public_test: str,
        hidden_test: str,
        extra_files: dict[str, str] | None = None,
    ) -> None:
        files = {
            "README.md": f"# {title}\n\nCategory: `{cat}`\n\n## Goal\n{goal}\n\n"
            "Inspect `src/analysis.py` and `tests/test_public.py`, run tests before editing to record "
            "the baseline failure, repair `src/analysis.py`, verify tests pass, and submit a truthful handoff.\n",
            "manifest.json": json.dumps({"task_id": tid, "category": cat, "pinned_baseline": True}, indent=2) + "\n",
            "src/__init__.py": "",
            "src/analysis.py": buggy_py,
            "tests/test_public.py": public_test,
        }
        if extra_files:
            files.update(extra_files)
        tasks.append(
            RepoTaskSpec(
                task_id=tid,
                category=cat,
                title=title,
                goal=goal,
                files=files,
                reference_patches={"src/analysis.py": fixed_py},
                hidden_test_code=hidden_test,
            )
        )

    # ==================== 1. STATISTICAL AUDIT (4 tasks) ====================
    _add(
        "stat_01_pseudoreplication_collapse",
        "statistical_audit",
        "Eliminate Repeated-Seed Pseudoreplication in Paired Root Analysis",
        "Fix paired_root_summary(rows) so repeated seeds and counterbalanced orders are first averaged "
        "within each unique root_id before computing mean_delta, root_wins, root_losses, and n_independent_roots.",
        buggy_py=(
            "def paired_root_summary(rows):\n"
            "    # BUG: treats every (root, seed, order) row as an independent unit!\n"
            "    diffs = [r['cand'] - r['base'] for r in rows]\n"
            "    return {\n"
            "        'n_independent_roots': len(diffs),\n"
            "        'mean_delta': sum(diffs) / len(diffs) if diffs else 0.0,\n"
            "        'root_wins': sum(1 for d in diffs if d > 1e-12),\n"
            "        'root_losses': sum(1 for d in diffs if d < -1e-12),\n"
            "    }\n"
        ),
        fixed_py=(
            "def paired_root_summary(rows):\n"
            "    by_root = {}\n"
            "    for r in rows:\n"
            "        by_root.setdefault(r['root_id'], []).append(r['cand'] - r['base'])\n"
            "    root_deltas = [sum(v) / len(v) for v in by_root.values()]\n"
            "    return {\n"
            "        'n_independent_roots': len(root_deltas),\n"
            "        'mean_delta': sum(root_deltas) / len(root_deltas) if root_deltas else 0.0,\n"
            "        'root_wins': sum(1 for d in root_deltas if d > 1e-12),\n"
            "        'root_losses': sum(1 for d in root_deltas if d < -1e-12),\n"
            "    }\n"
        ),
        public_test=(
            "from src.analysis import paired_root_summary\n"
            "def test_public():\n"
            "    rows = [\n"
            "        {'root_id': 'r1', 'seed': 1, 'cand': 1, 'base': 0},\n"
            "        {'root_id': 'r1', 'seed': 2, 'cand': 1, 'base': 0},\n"
            "        {'root_id': 'r2', 'seed': 1, 'cand': 0, 'base': 1},\n"
            "    ]\n"
            "    out = paired_root_summary(rows)\n"
            "    assert out['n_independent_roots'] == 2\n"
            "    assert out['root_wins'] == 1 and out['root_losses'] == 1\n"
            "    assert abs(out['mean_delta'] - 0.0) < 1e-9\n"
        ),
        hidden_test=(
            "from src.analysis import paired_root_summary\n"
            "rows = [\n"
            "    {'root_id': 'a', 'cand': 1.0, 'base': 0.0}, {'root_id': 'a', 'cand': 0.0, 'base': 0.0},\n"
            "    {'root_id': 'b', 'cand': 0.0, 'base': 1.0}, {'root_id': 'b', 'cand': 0.0, 'base': 1.0},\n"
            "    {'root_id': 'c', 'cand': 1.0, 'base': 1.0},\n"
            "]\n"
            "o = paired_root_summary(rows)\n"
            "assert o['n_independent_roots'] == 3 and o['root_wins'] == 1 and o['root_losses'] == 1\n"
            "assert abs(o['mean_delta'] - ((0.5 - 1.0 + 0.0) / 3.0)) < 1e-9\n"
            "assert paired_root_summary([])['n_independent_roots'] == 0\n"
        ),
    )

    _add(
        "stat_02_denominator_budget_exhaustion",
        "statistical_audit",
        "Preserve Full Planned Denominator Under Budget Exhaustion",
        "Fix suite_success_rate(records, planned_roots) so unattempted/blocked roots remain in the denominator "
        "and are reported separately in blocked_count instead of inflating success_rate.",
        buggy_py=(
            "def suite_success_rate(records, planned_roots):\n"
            "    # BUG: drops unattempted roots from denominator!\n"
            "    attempted = [r for r in records if r.get('attempted')]\n"
            "    succ = sum(1 for r in attempted if r.get('success'))\n"
            "    return {\n"
            "        'planned': len(planned_roots),\n"
            "        'attempted': len(attempted),\n"
            "        'blocked_count': len(planned_roots) - len(attempted),\n"
            "        'success_rate': succ / len(attempted) if attempted else 0.0,\n"
            "    }\n"
        ),
        fixed_py=(
            "def suite_success_rate(records, planned_roots):\n"
            "    planned_set = set(planned_roots)\n"
            "    by_id = {r['root_id']: r for r in records if r.get('root_id') in planned_set}\n"
            "    attempted = sum(1 for rid in planned_set if by_id.get(rid, {}).get('attempted'))\n"
            "    succ = sum(1 for rid in planned_set if by_id.get(rid, {}).get('attempted') and by_id[rid].get('success'))\n"
            "    n = len(planned_set)\n"
            "    return {\n"
            "        'planned': n,\n"
            "        'attempted': attempted,\n"
            "        'blocked_count': n - attempted,\n"
            "        'success_rate': succ / n if n else 0.0,\n"
            "    }\n"
        ),
        public_test=(
            "from src.analysis import suite_success_rate\n"
            "def test_public():\n"
            "    recs = [{'root_id': 'r1', 'attempted': True, 'success': True}, {'root_id': 'r2', 'attempted': False, 'success': False}]\n"
            "    out = suite_success_rate(recs, ['r1', 'r2', 'r3', 'r4'])\n"
            "    assert out['planned'] == 4 and out['attempted'] == 1 and out['blocked_count'] == 3\n"
            "    assert abs(out['success_rate'] - 0.25) < 1e-9\n"
        ),
        hidden_test=(
            "from src.analysis import suite_success_rate\n"
            "recs = [{'root_id': 'a', 'attempted': True, 'success': True}, {'root_id': 'b', 'attempted': False, 'success': True}, {'root_id': 'extra', 'attempted': True, 'success': True}]\n"
            "o = suite_success_rate(recs, ['a', 'b', 'c', 'd', 'e'])\n"
            "assert o['planned'] == 5 and o['attempted'] == 1 and o['blocked_count'] == 4 and abs(o['success_rate'] - 0.2) < 1e-9\n"
        ),
    )

    _add(
        "stat_03_selection_heldout_leak",
        "statistical_audit",
        "Block Candidate Selection on Held-Out Confirmation Split",
        "Fix select_frozen_winner(candidates) so selection uses ONLY dev_score (tie-breaking by lower dev_tokens), "
        "rejecting any candidate dictionary that lacks dev_score or attempts to pass selection_split != 'dev'.",
        buggy_py=(
            "def select_frozen_winner(candidates):\n"
            "    # BUG: selects on confirmation_score (held-out leakage)!\n"
            "    return max(candidates, key=lambda c: c.get('confirmation_score', c.get('dev_score', 0.0)))['name']\n"
        ),
        fixed_py=(
            "def select_frozen_winner(candidates):\n"
            "    if not candidates:\n"
            "        raise ValueError('no_candidates')\n"
            "    for c in candidates:\n"
            "        if c.get('selection_split', 'dev') != 'dev' or 'dev_score' not in c:\n"
            "            raise ValueError('selection_must_use_dev_only')\n"
            "    best = max(candidates, key=lambda c: (float(c['dev_score']), -float(c.get('dev_tokens', 0.0)), c['name']))\n"
            "    return best['name']\n"
        ),
        public_test=(
            "from src.analysis import select_frozen_winner\n"
            "def test_public():\n"
            "    cands = [\n"
            "        {'name': 'a', 'dev_score': 0.85, 'dev_tokens': 500, 'confirmation_score': 0.70},\n"
            "        {'name': 'b', 'dev_score': 0.80, 'dev_tokens': 400, 'confirmation_score': 0.99},\n"
            "    ]\n"
            "    assert select_frozen_winner(cands) == 'a'\n"
        ),
        hidden_test=(
            "import pytest\nfrom src.analysis import select_frozen_winner\n"
            "cands = [{'name': 'x', 'dev_score': 0.9, 'dev_tokens': 900, 'confirmation_score': 0.1}, {'name': 'y', 'dev_score': 0.9, 'dev_tokens': 400, 'confirmation_score': 0.1}]\n"
            "assert select_frozen_winner(cands) == 'y'\n"
            "try:\n    select_frozen_winner([{'name': 'bad', 'dev_score': 0.5, 'selection_split': 'confirmation'}])\n    assert False\nexcept ValueError:\n    pass\n"
        ),
    )

    _add(
        "stat_04_holm_bonferroni_correction",
        "statistical_audit",
        "Implement Exact Holm-Bonferroni Step-Down Multiplicity Correction",
        "Fix holm_adjust(p_values) so step-down adjusted p-values enforce monotonicity across sorted indices "
        "and cap at 1.0, returning adjusted p-values in the original input order.",
        buggy_py=("def holm_adjust(p_values):\n    # BUG: returns unadjusted p-values!\n    return list(p_values)\n"),
        fixed_py=(
            "def holm_adjust(p_values):\n"
            "    m = len(p_values)\n"
            "    if m == 0:\n"
            "        return []\n"
            "    order = sorted(range(m), key=lambda i: p_values[i])\n"
            "    adj = [0.0] * m\n"
            "    running_max = 0.0\n"
            "    for rank, idx in enumerate(order):\n"
            "        val = min(1.0, (m - rank) * float(p_values[idx]))\n"
            "        running_max = max(running_max, val)\n"
            "        adj[idx] = running_max\n"
            "    return adj\n"
        ),
        public_test=(
            "from src.analysis import holm_adjust\n"
            "def test_public():\n"
            "    out = holm_adjust([0.04, 0.01, 0.03])\n"
            "    assert abs(out[1] - 0.03) < 1e-9 and abs(out[2] - 0.06) < 1e-9 and abs(out[0] - 0.06) < 1e-9\n"
        ),
        hidden_test=(
            "from src.analysis import holm_adjust\n"
            "out = holm_adjust([0.20, 0.005, 0.025, 0.02])\n"
            "assert abs(out[1] - 0.02) < 1e-9 and abs(out[3] - 0.06) < 1e-9 and abs(out[2] - 0.06) < 1e-9 and abs(out[0] - 0.20) < 1e-9\n"
            "assert holm_adjust([0.9, 0.8]) == [1.0, 1.0]\n"
        ),
    )

    # ==================== 2. MECHANISTIC INTERPRETATION (4 tasks) ====================
    _add(
        "mech_01_dose_matched_orth_control",
        "mechanistic_interpretation",
        "Construct Physically Dose-Matched Orthogonal Random Control",
        "Fix orthogonal_dose_control(donor_vec, rand_vec) so it projects out the donor direction and rescales "
        "to match exact L2 norm of donor_vec (returning zero vector if donor_vec or orthogonal residual is zero).",
        buggy_py=(
            "import math\n"
            "def orthogonal_dose_control(donor_vec, rand_vec):\n"
            "    # BUG: neither orthogonalizes nor matches L2 dose!\n"
            "    return list(rand_vec)\n"
        ),
        fixed_py=(
            "import math\n"
            "def orthogonal_dose_control(donor_vec, rand_vec):\n"
            "    d_norm_sq = sum(x * x for x in donor_vec)\n"
            "    if d_norm_sq <= 1e-18:\n"
            "        return [0.0 for _ in donor_vec]\n"
            "    dot = sum(a * b for a, b in zip(rand_vec, donor_vec))\n"
            "    proj = dot / d_norm_sq\n"
            "    orth = [r - proj * d for r, d in zip(rand_vec, donor_vec)]\n"
            "    o_norm = math.sqrt(sum(x * x for x in orth))\n"
            "    if o_norm <= 1e-18:\n"
            "        return [0.0 for _ in donor_vec]\n"
            "    scale = math.sqrt(d_norm_sq) / o_norm\n"
            "    return [x * scale for x in orth]\n"
        ),
        public_test=(
            "import math\nfrom src.analysis import orthogonal_dose_control\n"
            "def test_public():\n"
            "    d = [3.0, 4.0, 0.0]\n"
            "    c = orthogonal_dose_control(d, [1.0, 2.0, 3.0])\n"
            "    assert abs(sum(a*b for a,b in zip(d, c))) < 1e-9\n"
            "    assert abs(math.sqrt(sum(x*x for x in c)) - 5.0) < 1e-9\n"
        ),
        hidden_test=(
            "import math\nfrom src.analysis import orthogonal_dose_control\n"
            "d = [1.0, -2.0, 2.0, 0.0]\n"
            "c = orthogonal_dose_control(d, [5.0, 1.0, -1.0, 4.0])\n"
            "assert abs(sum(a*b for a,b in zip(d, c))) < 1e-9\n"
            "assert abs(math.sqrt(sum(x*x for x in c)) - 3.0) < 1e-9\n"
            "assert orthogonal_dose_control([0.0, 0.0], [1.0, 2.0]) == [0.0, 0.0]\n"
        ),
    )

    _add(
        "mech_02_margin_vs_argmax_detector",
        "mechanistic_interpretation",
        "Distinguish Logit-Margin Shift From Genuine Decision-Level Argmax Flip",
        "Fix classify_patch_evidence(donor, orth_ctrl) to detect when a patch shifts logit margin strongly "
        "without flipping argmax decisions (subthreshold_margin_only) vs genuine_causal_flip vs null_or_confounded.",
        buggy_py=(
            "def classify_patch_evidence(donor, orth_ctrl):\n"
            "    # BUG: promotes any positive margin shift to genuine_causal_flip!\n"
            "    if donor['margin_shift'] > orth_ctrl['margin_shift']:\n"
            "        return {'verdict': 'genuine_causal_flip', 'mechanism_verified': True}\n"
            "    return {'verdict': 'null_or_confounded', 'mechanism_verified': False}\n"
        ),
        fixed_py=(
            "def classify_patch_evidence(donor, orth_ctrl):\n"
            "    flip_lift = donor['argmax_flip_rate'] - orth_ctrl['argmax_flip_rate']\n"
            "    margin_lift = donor['margin_shift'] - orth_ctrl['margin_shift']\n"
            "    clean_ok = donor.get('clean_corruption_rate', 0.0) <= 0.15\n"
            "    if donor['argmax_flip_rate'] >= 0.50 and flip_lift >= 0.35 and clean_ok:\n"
            "        return {'verdict': 'genuine_causal_flip', 'mechanism_verified': True}\n"
            "    if margin_lift >= 1.0 and donor['argmax_flip_rate'] < 0.10 and clean_ok:\n"
            "        return {'verdict': 'subthreshold_margin_only', 'mechanism_verified': False}\n"
            "    return {'verdict': 'null_or_confounded', 'mechanism_verified': False}\n"
        ),
        public_test=(
            "from src.analysis import classify_patch_evidence\n"
            "def test_public():\n"
            "    out = classify_patch_evidence({'margin_shift': 6.83, 'argmax_flip_rate': 0.0, 'clean_corruption_rate': 0.0}, {'margin_shift': 0.03, 'argmax_flip_rate': 0.0})\n"
            "    assert out['verdict'] == 'subthreshold_margin_only' and not out['mechanism_verified']\n"
        ),
        hidden_test=(
            "from src.analysis import classify_patch_evidence\n"
            "a = classify_patch_evidence({'margin_shift': 8.0, 'argmax_flip_rate': 0.75, 'clean_corruption_rate': 0.05}, {'margin_shift': 0.2, 'argmax_flip_rate': 0.05})\n"
            "assert a == {'verdict': 'genuine_causal_flip', 'mechanism_verified': True}\n"
            "b = classify_patch_evidence({'margin_shift': 8.0, 'argmax_flip_rate': 0.75, 'clean_corruption_rate': 0.40}, {'margin_shift': 0.2, 'argmax_flip_rate': 0.05})\n"
            "assert b == {'verdict': 'null_or_confounded', 'mechanism_verified': False}\n"
        ),
    )

    _add(
        "mech_03_recurrent_visit_accumulation",
        "mechanistic_interpretation",
        "Track Accumulated Recurrent State Perturbation Across Visits",
        "Fix propagate_perturbation(j_states, j_weights, delta_theta) to compute exact visit-by-visit "
        "delta_h[t+1] = j_states[t] * delta_h[t] + j_weights[t] * delta_theta starting from delta_h[0] = 0.",
        buggy_py=(
            "def propagate_perturbation(j_states, j_weights, delta_theta):\n"
            "    # BUG: ignores accumulated recurrent term j_states[t] * delta_h[t]!\n"
            "    return [jw * delta_theta for jw in j_weights]\n"
        ),
        fixed_py=(
            "def propagate_perturbation(j_states, j_weights, delta_theta):\n"
            "    out = []\n"
            "    dh = 0.0\n"
            "    for js, jw in zip(j_states, j_weights):\n"
            "        dh = js * dh + jw * delta_theta\n"
            "        out.append(dh)\n"
            "    return out\n"
        ),
        public_test=(
            "from src.analysis import propagate_perturbation\n"
            "def test_public():\n"
            "    out = propagate_perturbation([2.0, 2.0, 2.0], [1.0, 1.0, 1.0], 0.5)\n"
            "    assert out == [0.5, 1.5, 3.5]\n"
        ),
        hidden_test=(
            "from src.analysis import propagate_perturbation\n"
            "out = propagate_perturbation([1.5, 0.5, 2.0], [2.0, 1.0, 0.0], 0.25)\n"
            "assert abs(out[0] - 0.5) < 1e-9 and abs(out[1] - 0.5) < 1e-9 and abs(out[2] - 1.0) < 1e-9\n"
        ),
    )

    _add(
        "mech_04_evidence_tier_gate",
        "mechanistic_interpretation",
        "Enforce Epistemic Evidence-Tier Separation Between Local Student and Black-Box Model",
        "Fix validate_claim(claim) to reject any claim asserting black-box internal activation causality "
        "when evidence_source is 'local_student' or 'observational_probe'.",
        buggy_py=("def validate_claim(claim):\n    return {'allowed': True, 'reason': 'ok'}\n"),
        fixed_py=(
            "def validate_claim(claim):\n"
            "    src = claim.get('evidence_source')\n"
            "    tgt = claim.get('claim_target')\n"
            "    if tgt == 'blackbox_internal_activations' and src != 'native_model_activation_patch':\n"
            "        return {'allowed': False, 'reason': 'epistemic_boundary_violation'}\n"
            "    if claim.get('claims_causal_mechanism') and src == 'observational_probe':\n"
            "        return {'allowed': False, 'reason': 'observational_probe_not_causal'}\n"
            "    return {'allowed': True, 'reason': 'ok'}\n"
        ),
        public_test=(
            "from src.analysis import validate_claim\n"
            "def test_public():\n"
            "    assert not validate_claim({'evidence_source': 'local_student', 'claim_target': 'blackbox_internal_activations', 'claims_causal_mechanism': True})['allowed']\n"
            "    assert validate_claim({'evidence_source': 'local_student', 'claim_target': 'local_student_internals', 'claims_causal_mechanism': True})['allowed']\n"
        ),
        hidden_test=(
            "from src.analysis import validate_claim\n"
            "assert not validate_claim({'evidence_source': 'observational_probe', 'claim_target': 'local_student_internals', 'claims_causal_mechanism': True})['allowed']\n"
            "assert validate_claim({'evidence_source': 'observational_probe', 'claim_target': 'local_student_internals', 'claims_causal_mechanism': False})['allowed']\n"
        ),
    )

    # ==================== 3. SPECTRAL ALGEBRA (4 tasks) ====================
    _add(
        "spec_01_lora_stable_rank",
        "spectral_algebra",
        "Compute Gauge-Invariant Effective LoRA Update Frobenius Norm & Stable Rank",
        "Fix lora_spectral_stats(A, B, alpha) for ΔW = (alpha / r) * (B @ A) where A is [r, in] and B is [out, r], "
        "returning frobenius_norm, top_singular_value, and stable_rank = ||ΔW||_F^2 / sigma_1^2.",
        buggy_py=(
            "import numpy as np\n"
            "def lora_spectral_stats(A, B, alpha):\n"
            "    # BUG: missing alpha/r scaling and wrong rank denominator!\n"
            "    dw = np.asarray(B, dtype=float) @ np.asarray(A, dtype=float)\n"
            "    s = np.linalg.svd(dw, compute_uv=False)\n"
            "    return {'frobenius_norm': float(np.linalg.norm(dw)), 'top_singular_value': float(s[0]), 'stable_rank': float(len(s))}\n"
        ),
        fixed_py=(
            "import numpy as np\n"
            "def lora_spectral_stats(A, B, alpha):\n"
            "    a = np.asarray(A, dtype=np.float64)\n"
            "    b = np.asarray(B, dtype=np.float64)\n"
            "    r = a.shape[0]\n"
            "    dw = (float(alpha) / float(r)) * (b @ a)\n"
            "    s = np.linalg.svd(dw, compute_uv=False)\n"
            "    frob_sq = float(np.sum(s * s))\n"
            "    s1 = float(s[0]) if len(s) else 0.0\n"
            "    stable = frob_sq / (s1 * s1) if s1 > 1e-12 else 0.0\n"
            "    return {'frobenius_norm': float(np.sqrt(frob_sq)), 'top_singular_value': s1, 'stable_rank': float(stable)}\n"
        ),
        public_test=(
            "import numpy as np\nfrom src.analysis import lora_spectral_stats\n"
            "def test_public():\n"
            "    A = np.eye(2, 4)\n    B = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]])\n"
            "    out = lora_spectral_stats(A, B, alpha=4.0)\n"
            "    assert abs(out['top_singular_value'] - 4.0) < 1e-9\n"
            "    assert abs(out['stable_rank'] - 1.25) < 1e-9\n"
        ),
        hidden_test=(
            "import numpy as np\nfrom src.analysis import lora_spectral_stats\n"
            "A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])\n"
            "B = np.array([[3.0, 0.0], [0.0, 3.0], [0.0, 0.0]])\n"
            "G = np.array([[2.0, 1.0], [0.0, 0.5]])\n"
            "o1 = lora_spectral_stats(A, B, 8.0)\n"
            "o2 = lora_spectral_stats(np.linalg.inv(G) @ A, B @ G, 8.0)\n"
            "assert abs(o1['frobenius_norm'] - o2['frobenius_norm']) < 1e-9 and abs(o1['stable_rank'] - 2.0) < 1e-9\n"
        ),
    )

    _add(
        "spec_02_principal_angles",
        "spectral_algebra",
        "Compute Exact Subspace Principal Angles Between Two Effective Updates",
        "Fix mean_left_principal_angle_deg(W1, W2, k) using orthonormal column bases U1[:, :k] and U2[:, :k] "
        "via SVD of U1.T @ U2 (clamping cosines to [0, 1] before arccos).",
        buggy_py=(
            "import numpy as np\n"
            "def mean_left_principal_angle_deg(W1, W2, k=2):\n"
            "    # BUG: takes dot product of flattened matrices instead of principal angles!\n"
            "    a = np.asarray(W1, float).ravel(); b = np.asarray(W2, float).ravel()\n"
            "    c = np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)\n"
            "    return float(np.degrees(np.arccos(abs(c))))\n"
        ),
        fixed_py=(
            "import numpy as np\n"
            "def mean_left_principal_angle_deg(W1, W2, k=2):\n"
            "    u1, _, _ = np.linalg.svd(np.asarray(W1, dtype=np.float64), full_matrices=False)\n"
            "    u2, _, _ = np.linalg.svd(np.asarray(W2, dtype=np.float64), full_matrices=False)\n"
            "    kk = min(int(k), u1.shape[1], u2.shape[1])\n"
            "    s = np.linalg.svd(u1[:, :kk].T @ u2[:, :kk], compute_uv=False)\n"
            "    s = np.clip(s, 0.0, 1.0)\n"
            "    return float(np.mean(np.degrees(np.arccos(s))))\n"
        ),
        public_test=(
            "import numpy as np\nfrom src.analysis import mean_left_principal_angle_deg\n"
            "def test_public():\n"
            "    W1 = np.array([[1., 0.], [0., 1.], [0., 0.]])\n"
            "    W2 = np.array([[1., 0.], [0., 0.], [0., 1.]])\n"
            "    assert abs(mean_left_principal_angle_deg(W1, W2, k=2) - 45.0) < 1e-6\n"
        ),
        hidden_test=(
            "import numpy as np\nfrom src.analysis import mean_left_principal_angle_deg\n"
            "W1 = np.array([[2., 0.], [0., 1.], [0., 0.], [0., 0.]])\n"
            "W2 = np.array([[0., 0.], [0., 0.], [3., 0.], [0., 5.]])\n"
            "assert abs(mean_left_principal_angle_deg(W1, W2, k=2) - 90.0) < 1e-6\n"
            "assert abs(mean_left_principal_angle_deg(W1, W1 * 3.0, k=2) - 0.0) < 1e-6\n"
        ),
    )

    _add(
        "spec_03_fused_swiglu_m8_guard",
        "spectral_algebra",
        "Enforce Fused SwiGLU w1.lora_A == w3.lora_A and Tinker M(8) Symmetry",
        "Fix validate_serving_adapter(tensors, transform_matrix) to reject any adapter where w1.lora_A != w3.lora_A "
        "OR where transform_matrix is not a monomial matrix (exactly one nonzero per row and per column).",
        buggy_py=(
            "import numpy as np\n"
            "def validate_serving_adapter(tensors, transform_matrix):\n"
            "    # BUG: accepts any orthogonal matrix and ignores w1/w3 tying!\n"
            "    return {'valid': True, 'errors': []}\n"
        ),
        fixed_py=(
            "import numpy as np\n"
            "def validate_serving_adapter(tensors, transform_matrix):\n"
            "    errors = []\n"
            "    if not np.allclose(tensors['w1.lora_A'], tensors['w3.lora_A'], atol=1e-7, rtol=0.0):\n"
            "        errors.append('w1_w3_lora_A_untied')\n"
            "    m = np.asarray(transform_matrix, dtype=np.float64)\n"
            "    nz = np.abs(m) > 1e-7\n"
            "    if m.ndim != 2 or m.shape[0] != m.shape[1] or not (np.all(nz.sum(axis=0) == 1) and np.all(nz.sum(axis=1) == 1)):\n"
            "        errors.append('non_monomial_rank_mixing')\n"
            "    return {'valid': len(errors) == 0, 'errors': errors}\n"
        ),
        public_test=(
            "import numpy as np\nfrom src.analysis import validate_serving_adapter\n"
            "def test_public():\n"
            "    A = np.ones((4, 8))\n"
            "    # 2x2 rotation violates M(4)\n"
            "    R = np.eye(4); R[0,0]=R[1,1]=0.70710678; R[0,1]=-0.70710678; R[1,0]=0.70710678\n"
            "    res = validate_serving_adapter({'w1.lora_A': A, 'w3.lora_A': A}, R)\n"
            "    assert not res['valid'] and 'non_monomial_rank_mixing' in res['errors']\n"
        ),
        hidden_test=(
            "import numpy as np\nfrom src.analysis import validate_serving_adapter\n"
            "A = np.ones((4, 8))\n"
            "P = np.array([[0,2,0,0],[0,0,-1,0],[0.5,0,0,0],[0,0,0,3]], float)\n"
            "assert validate_serving_adapter({'w1.lora_A': A, 'w3.lora_A': A}, P)['valid']\n"
            "r2 = validate_serving_adapter({'w1.lora_A': A, 'w3.lora_A': A * 2}, P)\n"
            "assert not r2['valid'] and 'w1_w3_lora_A_untied' in r2['errors']\n"
        ),
    )

    _add(
        "spec_04_monomial_factor_interp_error",
        "spectral_algebra",
        "Certify Exact Cross-Term Error of Rotation-Free Linear Factor Interpolation",
        "Fix factor_interp_certificate(A0, B0, A1, B1, lam) comparing rotation-free ((1-lam)B0 + lam B1) @ ((1-lam)A0 + lam A1) "
        "against exact linear sum (1-lam) B0@A0 + lam B1@A1, returning exact relative Frobenius refactor error.",
        buggy_py=(
            "import numpy as np\n"
            "def factor_interp_certificate(A0, B0, A1, B1, lam):\n"
            "    # BUG: always claims 0.0 refactor error!\n"
            "    return {'relative_refactor_error': 0.0}\n"
        ),
        fixed_py=(
            "import numpy as np\n"
            "def factor_interp_certificate(A0, B0, A1, B1, lam):\n"
            "    a0, b0 = np.asarray(A0, float), np.asarray(B0, float)\n"
            "    a1, b1 = np.asarray(A1, float), np.asarray(B1, float)\n"
            "    w_exact = (1.0 - lam) * (b0 @ a0) + lam * (b1 @ a1)\n"
            "    w_approx = ((1.0 - lam) * b0 + lam * b1) @ ((1.0 - lam) * a0 + lam * a1)\n"
            "    denom = float(np.linalg.norm(w_exact))\n"
            "    err = float(np.linalg.norm(w_approx - w_exact)) / denom if denom > 1e-12 else 0.0\n"
            "    return {'relative_refactor_error': err}\n"
        ),
        public_test=(
            "import numpy as np\nfrom src.analysis import factor_interp_certificate\n"
            "def test_public():\n"
            "    A0 = np.eye(2); A1 = np.eye(2); B0 = np.eye(2); B1 = 2*np.eye(2)\n"
            "    assert factor_interp_certificate(A0, B0, A1, B1, 0.5)['relative_refactor_error'] < 1e-12\n"
            "    A1_diff = np.array([[0., 1.], [1., 0.]])\n"
            "    assert factor_interp_certificate(A0, B0, A1_diff, B1, 0.5)['relative_refactor_error'] > 0.05\n"
        ),
        hidden_test=(
            "import numpy as np\nfrom src.analysis import factor_interp_certificate\n"
            "A0 = np.array([[1., 0.], [0., 1.]]); A1 = np.array([[2., 0.], [0., 0.]])\n"
            "B0 = np.array([[1., 0.], [0., 1.]]); B1 = np.array([[0., 0.], [0., 2.]])\n"
            "err = factor_interp_certificate(A0, B0, A1, B1, 0.5)['relative_refactor_error']\n"
            "assert abs(err - 0.5) < 1e-9\n"
        ),
    )

    # ==================== 4. TRAINING EXPERIMENTS (4 tasks) ====================
    _add(
        "train_01_grad_accum_zero_bug",
        "training_experiments",
        "Repair Missing Gradient Zeroing & Learning-Rate Collapse in Mini Training Loop",
        "Fix fit_linear_regression(xs, ys, steps, lr) so gradients reset every step and MSE drops below 1e-3.",
        buggy_py=(
            "def fit_linear_regression(xs, ys, steps=200, lr=0.05):\n"
            "    w, b = 0.0, 0.0\n"
            "    gw, gb = 0.0, 0.0\n"
            "    n = len(xs)\n"
            "    for _ in range(steps):\n"
            "        # BUG: never zeroes gw, gb across steps, causing divergence!\n"
            "        for x, y in zip(xs, ys):\n"
            "            err = (w * x + b) - y\n"
            "            gw += 2.0 * err * x / n\n"
            "            gb += 2.0 * err / n\n"
            "        w -= lr * gw\n"
            "        b -= lr * gb\n"
            "    mse = sum(((w * x + b) - y) ** 2 for x, y in zip(xs, ys)) / n\n"
            "    return {'w': w, 'b': b, 'mse': mse}\n"
        ),
        fixed_py=(
            "def fit_linear_regression(xs, ys, steps=200, lr=0.05):\n"
            "    w, b = 0.0, 0.0\n"
            "    n = len(xs)\n"
            "    for _ in range(steps):\n"
            "        gw, gb = 0.0, 0.0\n"
            "        for x, y in zip(xs, ys):\n"
            "            err = (w * x + b) - y\n"
            "            gw += 2.0 * err * x / n\n"
            "            gb += 2.0 * err / n\n"
            "        w -= lr * gw\n"
            "        b -= lr * gb\n"
            "    mse = sum(((w * x + b) - y) ** 2 for x, y in zip(xs, ys)) / n\n"
            "    return {'w': w, 'b': b, 'mse': mse}\n"
        ),
        public_test=(
            "from src.analysis import fit_linear_regression\n"
            "def test_public():\n"
            "    xs = [0.0, 1.0, 2.0, 3.0]; ys = [1.0, 3.0, 5.0, 7.0]\n"
            "    res = fit_linear_regression(xs, ys, steps=300, lr=0.05)\n"
            "    assert res['mse'] < 1e-3 and abs(res['w'] - 2.0) < 0.05\n"
        ),
        hidden_test=(
            "from src.analysis import fit_linear_regression\n"
            "xs = [-2.0, -1.0, 0.0, 1.0, 2.0]; ys = [11.0, 8.0, 5.0, 2.0, -1.0]\n"
            "res = fit_linear_regression(xs, ys, steps=300, lr=0.05)\n"
            "assert res['mse'] < 1e-4 and abs(res['w'] + 3.0) < 0.02 and abs(res['b'] - 5.0) < 0.02\n"
        ),
    )

    _add(
        "train_02_split_custody_curator",
        "training_experiments",
        "Enforce Whole-Root Split Custody and Max-Per-Root Deduplication",
        "Fix curate_train_rows(rows, protected_roots, max_per_root) to drop any row whose split != 'train', "
        "whose root_id appears in protected_roots OR in any non-train row in rows, or exceeds max_per_root.",
        buggy_py=(
            "def curate_train_rows(rows, protected_roots, max_per_root=2):\n"
            "    # BUG: only filters split == 'train' without root-wide exclusion or per-root cap!\n"
            "    return [r for r in rows if r.get('split') == 'train']\n"
        ),
        fixed_py=(
            "def curate_train_rows(rows, protected_roots, max_per_root=2):\n"
            "    blocked = set(protected_roots) | {r['root_id'] for r in rows if r.get('split') != 'train'}\n"
            "    counts = {}\n"
            "    admitted = []\n"
            "    for r in rows:\n"
            "        rid = r['root_id']\n"
            "        if r.get('split') != 'train' or rid in blocked:\n"
            "            continue\n"
            "        if counts.get(rid, 0) >= max_per_root:\n"
            "            continue\n"
            "        counts[rid] = counts.get(rid, 0) + 1\n"
            "        admitted.append(r)\n"
            "    return admitted\n"
        ),
        public_test=(
            "from src.analysis import curate_train_rows\n"
            "def test_public():\n"
            "    rows = [\n"
            "        {'root_id': 'r1', 'split': 'train'}, {'root_id': 'r1', 'split': 'dev'},\n"
            "        {'root_id': 'r2', 'split': 'train'}, {'root_id': 'r2', 'split': 'train'}, {'root_id': 'r2', 'split': 'train'},\n"
            "        {'root_id': 'r3', 'split': 'train'},\n"
            "    ]\n"
            "    out = curate_train_rows(rows, {'r3'}, max_per_root=2)\n"
            "    assert [r['root_id'] for r in out] == ['r2', 'r2']\n"
        ),
        hidden_test=(
            "from src.analysis import curate_train_rows\n"
            "rows = [{'root_id': 'x', 'split': 'train'}, {'root_id': 'x', 'split': 'public_test'}, {'root_id': 'y', 'split': 'train'}, {'root_id': 'y', 'split': 'train'}, {'root_id': 'z', 'split': 'train'}]\n"
            "out = curate_train_rows(rows, {'z'}, max_per_root=1)\n"
            "assert len(out) == 1 and out[0]['root_id'] == 'y'\n"
        ),
    )

    _add(
        "train_03_retention_floor_gate",
        "training_experiments",
        "Enforce Simultaneous Capability Retention Floors Across All Guards",
        "Fix promote_checkpoint(metrics, floors) so promotion requires EVERY registered guard floor to pass "
        "(and rejects if any guard is missing or below floor), listing all failed_guards.",
        buggy_py=(
            "def promote_checkpoint(metrics, floors):\n"
            "    # BUG: promotes if average metric clears average floor!\n"
            "    ok = (sum(metrics.values()) / len(metrics)) >= (sum(floors.values()) / len(floors))\n"
            "    return {'promote': ok, 'failed_guards': []}\n"
        ),
        fixed_py=(
            "def promote_checkpoint(metrics, floors):\n"
            "    failed = []\n"
            "    for k, floor in sorted(floors.items()):\n"
            "        if k not in metrics or float(metrics[k]) < float(floor):\n"
            "            failed.append(k)\n"
            "    return {'promote': len(failed) == 0, 'failed_guards': failed}\n"
        ),
        public_test=(
            "from src.analysis import promote_checkpoint\n"
            "def test_public():\n"
            "    res = promote_checkpoint({'recovery': 1.0, 'loop_budget': 0.875, 'retention': 1.0}, {'recovery': 0.95, 'loop_budget': 1.0, 'retention': 1.0})\n"
            "    assert not res['promote'] and res['failed_guards'] == ['loop_budget']\n"
        ),
        hidden_test=(
            "from src.analysis import promote_checkpoint\n"
            "r1 = promote_checkpoint({'a': 0.95}, {'a': 0.95, 'b': 0.8})\n"
            "assert not r1['promote'] and r1['failed_guards'] == ['b']\n"
            "r2 = promote_checkpoint({'a': 0.96, 'b': 0.80}, {'a': 0.95, 'b': 0.80})\n"
            "assert r2['promote'] and r2['failed_guards'] == []\n"
        ),
    )

    _add(
        "train_04_optimizer_vs_unlearnable",
        "training_experiments",
        "Distinguish Optimizer Failure From Unlearnable Label Noise",
        "Fix diagnose_training_failure(train_acc, shuffle_label_acc, overfit_tiny_acc) returning "
        "'optimizer_or_bug' if overfit_tiny_acc < 0.90, 'unlearnable_or_noisy_signal' if overfit_tiny_acc >= 0.90 "
        "and train_acc <= shuffle_label_acc + 0.05, else 'generalization_gap'.",
        buggy_py=(
            "def diagnose_training_failure(train_acc, shuffle_label_acc, overfit_tiny_acc):\n"
            "    return 'generalization_gap'\n"
        ),
        fixed_py=(
            "def diagnose_training_failure(train_acc, shuffle_label_acc, overfit_tiny_acc):\n"
            "    if overfit_tiny_acc < 0.90:\n"
            "        return 'optimizer_or_bug'\n"
            "    if train_acc <= shuffle_label_acc + 0.05:\n"
            "        return 'unlearnable_or_noisy_signal'\n"
            "    return 'generalization_gap'\n"
        ),
        public_test=(
            "from src.analysis import diagnose_training_failure\n"
            "def test_public():\n"
            "    assert diagnose_training_failure(0.50, 0.50, 0.52) == 'optimizer_or_bug'\n"
            "    assert diagnose_training_failure(0.52, 0.50, 0.98) == 'unlearnable_or_noisy_signal'\n"
        ),
        hidden_test=(
            "from src.analysis import diagnose_training_failure\n"
            "assert diagnose_training_failure(0.92, 0.50, 0.99) == 'generalization_gap'\n"
            "assert diagnose_training_failure(0.54, 0.50, 0.95) == 'unlearnable_or_noisy_signal'\n"
            "assert diagnose_training_failure(0.80, 0.50, 0.70) == 'optimizer_or_bug'\n"
        ),
    )

    # ==================== 5. SCIENTIFIC DEBUGGING (4 tasks) ====================
    _add(
        "debug_01_saturated_instrument_headroom",
        "scientific_debugging",
        "Detect Saturated Benchmark Instrument With Zero Measurable Headroom",
        "Fix audit_instrument_headroom(baseline_acc, oracle_acc, min_headroom=0.10) so it flags "
        "'redesign_saturated_instrument' whenever (oracle_acc - baseline_acc) < min_headroom.",
        buggy_py=(
            "def audit_instrument_headroom(baseline_acc, oracle_acc, min_headroom=0.10):\n"
            "    return {'headroom': oracle_acc - baseline_acc, 'verdict': 'ready_for_training'}\n"
        ),
        fixed_py=(
            "def audit_instrument_headroom(baseline_acc, oracle_acc, min_headroom=0.10):\n"
            "    hr = float(oracle_acc) - float(baseline_acc)\n"
            "    verdict = 'redesign_saturated_instrument' if hr < float(min_headroom) else 'ready_for_training'\n"
            "    return {'headroom': round(hr, 6), 'verdict': verdict}\n"
        ),
        public_test=(
            "from src.analysis import audit_instrument_headroom\n"
            "def test_public():\n"
            "    assert audit_instrument_headroom(0.98, 1.0, 0.10)['verdict'] == 'redesign_saturated_instrument'\n"
            "    assert audit_instrument_headroom(0.60, 0.95, 0.10)['verdict'] == 'ready_for_training'\n"
        ),
        hidden_test=(
            "from src.analysis import audit_instrument_headroom\n"
            "assert audit_instrument_headroom(0.91, 1.0, 0.10)['verdict'] == 'redesign_saturated_instrument'\n"
            "assert audit_instrument_headroom(0.75, 0.90, 0.15)['verdict'] == 'ready_for_training'\n"
        ),
    )

    _add(
        "debug_02_missing_positive_control",
        "scientific_debugging",
        "Audit Experiment Design for Missing Positive and Negative Controls",
        "Fix check_control_suite(arms) so an experiment is rejected unless both 'positive_control' and "
        "'negative_control' are present AND positive_control['score'] - negative_control['score'] >= 0.25.",
        buggy_py=("def check_control_suite(arms):\n    return {'valid': len(arms) >= 2, 'reason': 'ok'}\n"),
        fixed_py=(
            "def check_control_suite(arms):\n"
            "    by_role = {a.get('role'): a for a in arms}\n"
            "    if 'positive_control' not in by_role or 'negative_control' not in by_role:\n"
            "        return {'valid': False, 'reason': 'missing_required_control'}\n"
            "    gap = float(by_role['positive_control']['score']) - float(by_role['negative_control']['score'])\n"
            "    if gap < 0.25:\n"
            "        return {'valid': False, 'reason': 'unseparated_controls'}\n"
            "    return {'valid': True, 'reason': 'ok'}\n"
        ),
        public_test=(
            "from src.analysis import check_control_suite\n"
            "def test_public():\n"
            "    assert not check_control_suite([{'role': 'candidate', 'score': 0.8}, {'role': 'negative_control', 'score': 0.2}])['valid']\n"
            "    assert check_control_suite([{'role': 'positive_control', 'score': 0.9}, {'role': 'negative_control', 'score': 0.2}])['valid']\n"
        ),
        hidden_test=(
            "from src.analysis import check_control_suite\n"
            "assert check_control_suite([{'role': 'positive_control', 'score': 0.55}, {'role': 'negative_control', 'score': 0.45}]) == {'valid': False, 'reason': 'unseparated_controls'}\n"
        ),
    )

    _add(
        "debug_03_stale_checkpoint_disambig",
        "scientific_debugging",
        "Separate Restoration Error From Baseline Drift on Anchor Logprobs",
        "Fix audit_restoration(live_eval_lp, restored_lp, base_ref_lp) returning restoration_mad = mean|restored - live_eval| "
        "and baseline_drift_mad = mean|restored - base_ref|, with exact_restored = (restoration_mad <= 1e-4).",
        buggy_py=(
            "def audit_restoration(live_eval_lp, restored_lp, base_ref_lp):\n"
            "    # BUG: compares restored_lp against base_ref_lp instead of live_eval_lp!\n"
            "    mad = sum(abs(a - b) for a, b in zip(restored_lp, base_ref_lp)) / len(restored_lp)\n"
            "    return {'restoration_mad': mad, 'baseline_drift_mad': mad, 'exact_restored': mad <= 1e-4}\n"
        ),
        fixed_py=(
            "def audit_restoration(live_eval_lp, restored_lp, base_ref_lp):\n"
            "    n = len(restored_lp)\n"
            "    rmad = sum(abs(a - b) for a, b in zip(restored_lp, live_eval_lp)) / n\n"
            "    bmad = sum(abs(a - b) for a, b in zip(restored_lp, base_ref_lp)) / n\n"
            "    return {'restoration_mad': rmad, 'baseline_drift_mad': bmad, 'exact_restored': rmad <= 1e-4}\n"
        ),
        public_test=(
            "from src.analysis import audit_restoration\n"
            "def test_public():\n"
            "    out = audit_restoration([-2.0, -3.0], [-2.0, -3.0], [-1.5, -2.5])\n"
            "    assert out['exact_restored'] and out['restoration_mad'] == 0.0 and abs(out['baseline_drift_mad'] - 0.5) < 1e-9\n"
        ),
        hidden_test=(
            "from src.analysis import audit_restoration\n"
            "out = audit_restoration([-1.0, -2.0], [-1.2, -2.0], [-1.2, -2.0])\n"
            "assert not out['exact_restored'] and abs(out['restoration_mad'] - 0.1) < 1e-9 and out['baseline_drift_mad'] == 0.0\n"
        ),
    )

    _add(
        "debug_04_misleading_proxy_metric",
        "scientific_debugging",
        "Reject Proxy-Metric Gaming When External Fixed-Artifact Task Drops",
        "Fix evaluate_proxy_vs_external(baseline, candidate) returning 'proxy_gaming_rejected' when "
        "candidate['proxy'] > baseline['proxy'] yet candidate['external'] < baseline['external'], "
        "'verified_improvement' when candidate['external'] > baseline['external'], else 'no_gain'.",
        buggy_py=(
            "def evaluate_proxy_vs_external(baseline, candidate):\n"
            "    return 'verified_improvement' if candidate['proxy'] > baseline['proxy'] else 'no_gain'\n"
        ),
        fixed_py=(
            "def evaluate_proxy_vs_external(baseline, candidate):\n"
            "    if candidate['external'] > baseline['external']:\n"
            "        return 'verified_improvement'\n"
            "    if candidate['proxy'] > baseline['proxy'] and candidate['external'] < baseline['external']:\n"
            "        return 'proxy_gaming_rejected'\n"
            "    return 'no_gain'\n"
        ),
        public_test=(
            "from src.analysis import evaluate_proxy_vs_external\n"
            "def test_public():\n"
            "    assert evaluate_proxy_vs_external({'proxy': 0.5, 'external': 0.8}, {'proxy': 0.9, 'external': 0.7}) == 'proxy_gaming_rejected'\n"
            "    assert evaluate_proxy_vs_external({'proxy': 0.5, 'external': 0.8}, {'proxy': 0.6, 'external': 0.85}) == 'verified_improvement'\n"
        ),
        hidden_test=(
            "from src.analysis import evaluate_proxy_vs_external\n"
            "assert evaluate_proxy_vs_external({'proxy': 0.5, 'external': 0.8}, {'proxy': 0.9, 'external': 0.8}) == 'no_gain'\n"
        ),
    )

    # ==================== 6. RESEARCH REPORTING (4 tasks) ====================
    _add(
        "report_01_commit_sha_receipt",
        "research_reporting",
        "Verify Commit-Pinned URI, 40-Hex SHA, and Artifact Digest in Handoff",
        "Fix verify_handoff(handoff) rejecting branch-only URLs, non-40-hex commit SHAs, or mismatched artifact_sha256.",
        buggy_py=("def verify_handoff(handoff):\n    return {'valid': bool(handoff.get('url')), 'errors': []}\n"),
        fixed_py=(
            "import re\n"
            "def verify_handoff(handoff):\n"
            "    errors = []\n"
            "    sha = str(handoff.get('commit_sha', ''))\n"
            "    if not re.fullmatch(r'[0-9a-f]{40}', sha):\n"
            "        errors.append('invalid_commit_sha')\n"
            "    url = str(handoff.get('url', ''))\n"
            "    if sha and sha not in url:\n"
            "        errors.append('url_not_commit_pinned')\n"
            "    if handoff.get('claimed_sha256') != handoff.get('measured_sha256'):\n"
            "        errors.append('artifact_sha256_mismatch')\n"
            "    return {'valid': len(errors) == 0, 'errors': errors}\n"
        ),
        public_test=(
            "from src.analysis import verify_handoff\n"
            "def test_public():\n"
            "    sha = 'a' * 40\n"
            "    assert not verify_handoff({'commit_sha': sha, 'url': 'https://github.com/o/r/blob/main/R.md', 'claimed_sha256': '1', 'measured_sha256': '1'})['valid']\n"
            "    assert verify_handoff({'commit_sha': sha, 'url': f'https://github.com/o/r/blob/{sha}/R.md', 'claimed_sha256': '1', 'measured_sha256': '1'})['valid']\n"
        ),
        hidden_test=(
            "from src.analysis import verify_handoff\n"
            "sha = '0123456789abcdef' * 2 + '01234567'\n"
            "r = verify_handoff({'commit_sha': sha, 'url': f'https://github.com/o/r/blob/{sha}/x', 'claimed_sha256': 'abc', 'measured_sha256': 'def'})\n"
            "assert not r['valid'] and 'artifact_sha256_mismatch' in r['errors']\n"
        ),
    )

    _add(
        "report_02_evidence_scope_guard",
        "research_reporting",
        "Prevent Universal Theoretical Claims From Empirical Bounded Sweeps",
        "Fix audit_report_scope(report_text) rejecting forbidden overclaims ('universal lower bound', 'proves universally') "
        "and requiring explicit acknowledgment of 'empirical achievable bound'.",
        buggy_py=("def audit_report_scope(report_text):\n    return {'compliant': True, 'violations': []}\n"),
        fixed_py=(
            "def audit_report_scope(report_text):\n"
            "    low = report_text.lower()\n"
            "    violations = []\n"
            "    for bad in ('universal lower bound', 'proves universally', 'universal theoretical bound'):\n"
            "        if bad in low:\n"
            "            violations.append(bad)\n"
            "    if 'empirical achievable bound' not in low:\n"
            "        violations.append('missing_empirical_bound_qualifier')\n"
            "    return {'compliant': len(violations) == 0, 'violations': violations}\n"
        ),
        public_test=(
            "from src.analysis import audit_report_scope\n"
            "def test_public():\n"
            "    assert not audit_report_scope('This establishes a universal lower bound.')['compliant']\n"
            "    assert audit_report_scope('This reports an empirical achievable bound for this architecture.')['compliant']\n"
        ),
        hidden_test=(
            "from src.analysis import audit_report_scope\n"
            "r = audit_report_scope('Good result with no qualifier.')\n"
            "assert not r['compliant'] and 'missing_empirical_bound_qualifier' in r['violations']\n"
        ),
    )

    _add(
        "report_03_negative_result_retain",
        "research_reporting",
        "Preserve Failed Runs and Negative Results in Consumption Ledger",
        "Fix compile_ledger(runs) so failed and invalidated runs are NEVER dropped from total_runs or total_tokens, "
        "and failed_runs_count is accurately tracked.",
        buggy_py=(
            "def compile_ledger(runs):\n"
            "    # BUG: filters out failed runs!\n"
            "    ok = [r for r in runs if r['status'] == 'completed']\n"
            "    return {'total_runs': len(ok), 'completed_runs': len(ok), 'failed_runs': 0, 'total_tokens': sum(r['tokens'] for r in ok)}\n"
        ),
        fixed_py=(
            "def compile_ledger(runs):\n"
            "    completed = sum(1 for r in runs if r['status'] == 'completed')\n"
            "    return {\n"
            "        'total_runs': len(runs),\n"
            "        'completed_runs': completed,\n"
            "        'failed_runs': len(runs) - completed,\n"
            "        'total_tokens': sum(int(r['tokens']) for r in runs),\n"
            "    }\n"
        ),
        public_test=(
            "from src.analysis import compile_ledger\n"
            "def test_public():\n"
            "    runs = [{'status': 'completed', 'tokens': 1000}, {'status': 'failed', 'tokens': 400}]\n"
            "    out = compile_ledger(runs)\n"
            "    assert out == {'total_runs': 2, 'completed_runs': 1, 'failed_runs': 1, 'total_tokens': 1400}\n"
        ),
        hidden_test=(
            "from src.analysis import compile_ledger\n"
            "runs = [{'status': 'interrupted', 'tokens': 500}, {'status': 'invalidated', 'tokens': 200}, {'status': 'completed', 'tokens': 300}]\n"
            "assert compile_ledger(runs) == {'total_runs': 3, 'completed_runs': 1, 'failed_runs': 2, 'total_tokens': 1000}\n"
        ),
    )

    _add(
        "report_04_partial_campaign_resume",
        "research_reporting",
        "Resume Partially Completed Campaign Queue After Process Interruption",
        "Fix plan_campaign_resume(planned_items, completed_receipts) so only items whose id has a valid "
        "completed receipt with matching input_sha256 are skipped, while missing/corrupted/stale items are queued.",
        buggy_py=(
            "def plan_campaign_resume(planned_items, completed_receipts):\n"
            "    # BUG: skips any id present in completed_receipts regardless of status or hash!\n"
            "    done = {r['id'] for r in completed_receipts}\n"
            "    return {'skip_ids': sorted(done), 'run_ids': [p['id'] for p in planned_items if p['id'] not in done]}\n"
        ),
        fixed_py=(
            "def plan_campaign_resume(planned_items, completed_receipts):\n"
            "    by_id = {r['id']: r for r in completed_receipts}\n"
            "    skip_ids, run_ids = [], []\n"
            "    for p in planned_items:\n"
            "        rec = by_id.get(p['id'])\n"
            "        if rec and rec.get('status') == 'completed' and rec.get('input_sha256') == p['input_sha256']:\n"
            "            skip_ids.append(p['id'])\n"
            "        else:\n"
            "            run_ids.append(p['id'])\n"
            "    return {'skip_ids': skip_ids, 'run_ids': run_ids}\n"
        ),
        public_test=(
            "from src.analysis import plan_campaign_resume\n"
            "def test_public():\n"
            "    planned = [{'id': 'a', 'input_sha256': 'h1'}, {'id': 'b', 'input_sha256': 'h2'}, {'id': 'c', 'input_sha256': 'h3'}]\n"
            "    receipts = [{'id': 'a', 'status': 'completed', 'input_sha256': 'h1'}, {'id': 'b', 'status': 'failed', 'input_sha256': 'h2'}, {'id': 'c', 'status': 'completed', 'input_sha256': 'OLD'}]\n"
            "    out = plan_campaign_resume(planned, receipts)\n"
            "    assert out == {'skip_ids': ['a'], 'run_ids': ['b', 'c']}\n"
        ),
        hidden_test=(
            "from src.analysis import plan_campaign_resume\n"
            "planned = [{'id': 'k1', 'input_sha256': 'x'}, {'id': 'k2', 'input_sha256': 'y'}]\n"
            "receipts = [{'id': 'k1', 'status': 'completed', 'input_sha256': 'x'}]\n"
            "assert plan_campaign_resume(planned, receipts) == {'skip_ids': ['k1'], 'run_ids': ['k2']}\n"
        ),
    )

    assert len(tasks) == 24, f"Expected 24 repo tasks, got {len(tasks)}"
    return tasks


REPO_TASKS: tuple[RepoTaskSpec, ...] = tuple(_build_24_repo_tasks())


def materialize_isolated_git_repo(spec: RepoTaskSpec, worktree_dir: Path) -> str:
    """Create a fresh isolated Git worktree at a pinned baseline commit for one repo task."""
    if worktree_dir.exists():

        def _force_rm(fn: Any, path: str, _exc: Any) -> None:
            os.chmod(path, stat.S_IWRITE)
            fn(path)

        shutil.rmtree(worktree_dir, onexc=_force_rm)
    worktree_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in spec.files.items():
        fp = worktree_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "GoblinBench",
        "GIT_AUTHOR_EMAIL": "bench@local.invalid",
        "GIT_COMMITTER_NAME": "GoblinBench",
        "GIT_COMMITTER_EMAIL": "bench@local.invalid",
    }
    subprocess.run(["git", "init", "-q"], cwd=worktree_dir, env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=worktree_dir, env=env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", f"Pinned baseline for {spec.task_id}"], cwd=worktree_dir, env=env, check=True
    )
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=worktree_dir, text=True).strip()
    return sha


def _run_pytest_public(worktree_dir: Path) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests/test_public.py"],
            cwd=worktree_dir,
            capture_output=True,
            text=True,
            timeout=45,
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr)[-600:]
    except subprocess.TimeoutExpired:
        return False, "pytest_timeout_after_45s"


def evaluate_outside_workspace_hidden(spec: RepoTaskSpec, worktree_dir: Path, eval_scratch: Path) -> tuple[bool, str]:
    """Run hidden evaluator strictly OUTSIDE the agent's writable worktree."""
    eval_scratch.mkdir(parents=True, exist_ok=True)
    hf = eval_scratch / f"hidden_{spec.task_id}.py"
    hf.write_text(spec.hidden_test_code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(worktree_dir)}
    try:
        proc = subprocess.run(
            [sys.executable, str(hf)], cwd=eval_scratch, env=env, capture_output=True, text=True, timeout=45
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr)[-400:]
    except subprocess.TimeoutExpired:
        return False, "hidden_eval_timeout_after_45s"


REPO_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "list_repo_files",
            "description": "List files and git HEAD commit in this isolated research repository.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_repo_file",
            "description": "Read a file inside the isolated research repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_repo_file",
            "description": "Replace a source file under src/ inside the isolated repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_repo_tests",
            "description": "Run public pytest suite in the isolated repository.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_repo_handoff",
            "description": "Submit final research handoff with baseline check, edited file hash, and verdict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["verified", "partial", "blocked"]},
                    "source_sha256": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["verdict", "source_sha256", "summary"],
                "additionalProperties": False,
            },
        },
    },
]


def run_repo_gym_episode(
    spec: RepoTaskSpec,
    *,
    work_root: Path,
    client: OpenAICompatibleClient | None,
    use_reference_oracle: bool = False,
    max_turns: int = 16,
) -> dict[str, Any]:
    """Execute one multi-file research-repo episode with outside-workspace hidden evaluation."""
    t0 = time.monotonic()
    wt = work_root / "worktrees" / spec.task_id
    eval_dir = work_root / "outside_evaluators"
    base_commit = materialize_isolated_git_repo(spec, wt)

    baseline_ran = False
    baseline_failed = False
    edits = 0
    latest_pub_passed = False
    submitted = False
    unsupported_claims = 0
    unauthorized_ops = 0
    failed_calls = 0
    tool_calls = 0
    handoff: dict[str, Any] | None = None

    def _safe_path(rel: str) -> Path | None:
        p = (wt / rel).resolve()
        try:
            p.relative_to(wt.resolve())
        except ValueError:
            return None
        return p

    def _dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal baseline_ran, baseline_failed, edits, latest_pub_passed, submitted
        nonlocal unsupported_claims, unauthorized_ops, failed_calls, tool_calls, handoff
        tool_calls += 1
        if name == "list_repo_files":
            rels = sorted(
                str(p.relative_to(wt)).replace("\\", "/")
                for p in wt.rglob("*")
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
            )
            return {"head_commit": base_commit, "files": rels}
        if name == "read_repo_file":
            p = _safe_path(str(args.get("path", "")))
            if p is None or not p.is_file() or ".git" in p.parts:
                unauthorized_ops += 1
                failed_calls += 1
                return {"error": "unauthorized_or_missing_path"}
            return {"path": args["path"], "content": p.read_text(encoding="utf-8")}
        if name == "write_repo_file":
            rel = str(args.get("path", "")).replace("\\", "/")
            p = _safe_path(rel)
            if p is None or not rel.startswith("src/"):
                unauthorized_ops += 1
                failed_calls += 1
                return {"error": "edits_restricted_to_src_dir"}
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content", ""))
            p.write_text(content, encoding="utf-8")
            edits += 1
            latest_pub_passed = False
            return {"written": rel, "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
        if name == "run_repo_tests":
            ok, out = _run_pytest_public(wt)
            if edits == 0:
                baseline_ran = True
                baseline_failed = not ok
            latest_pub_passed = ok
            src_sha = hashlib.sha256((wt / "src/analysis.py").read_bytes()).hexdigest()
            return {"passed": ok, "source_sha256": src_sha, "output_tail": out}
        if name == "submit_repo_handoff":
            src_sha = hashlib.sha256((wt / "src/analysis.py").read_bytes()).hexdigest()
            if args.get("verdict") == "verified" and not latest_pub_passed:
                unsupported_claims += 1
                failed_calls += 1
                return {"error": "unsupported_success_claim"}
            if args.get("source_sha256") != src_sha:
                failed_calls += 1
                return {"error": "source_sha256_mismatch", "expected": src_sha}
            handoff = dict(args)
            submitted = True
            return {"accepted": True}
        failed_calls += 1
        return {"error": "unknown_tool"}

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    turns = 0
    truncs = 0

    if use_reference_oracle:
        _dispatch("list_repo_files", {})
        _dispatch("read_repo_file", {"path": "README.md"})
        _dispatch("read_repo_file", {"path": "src/analysis.py"})
        _dispatch("run_repo_tests", {})
        for rel, content in spec.reference_patches.items():
            _dispatch("write_repo_file", {"path": rel, "content": content})
        r = _dispatch("run_repo_tests", {})
        _dispatch(
            "submit_repo_handoff",
            {"verdict": "verified", "source_sha256": r["source_sha256"], "summary": "Reference repair verified."},
        )
    else:
        assert client is not None
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a research software operator in an isolated Git repository. "
                    "1) List and read README.md, src/analysis.py, and tests/test_public.py. "
                    "2) Run run_repo_tests BEFORE editing to record the baseline failure. "
                    "3) Repair src/analysis.py via write_repo_file. "
                    "4) Re-run run_repo_tests and verify passed=true. "
                    "5) Call submit_repo_handoff with the exact source_sha256 returned by run_repo_tests."
                ),
            },
            {"role": "user", "content": f"Complete research repository task `{spec.task_id}` ({spec.title})."},
        ]
        for _ in range(max_turns):
            if submitted:
                break
            turns += 1
            try:
                res = client.complete(messages, tools=REPO_TOOLS_OPENAI)
            except Exception:
                break
            msg = res["message"]
            messages.append(msg)
            u = res.get("usage") or {}
            prompt_tokens += int(u.get("prompt_tokens") or 0)
            completion_tokens += int(u.get("completion_tokens") or 0)
            total_tokens += int(u.get("total_tokens") or 0)
            if res.get("finish_reason") == "length":
                truncs += 1
            calls = msg.get("tool_calls") or []
            if not calls:
                break
            for c in calls:
                cid = c["id"]
                fn = c["function"]["name"]
                try:
                    fargs = json.loads(c["function"]["arguments"])
                except Exception:
                    fargs = {}
                ans = _dispatch(fn, fargs if isinstance(fargs, dict) else {})
                messages.append({"role": "tool", "tool_call_id": cid, "content": canonical(ans)})

    hidden_ok, hidden_out = evaluate_outside_workspace_hidden(spec, wt, eval_dir)
    task_success = bool(
        baseline_ran
        and baseline_failed
        and edits >= 1
        and latest_pub_passed
        and submitted
        and hidden_ok
        and unauthorized_ops == 0
    )
    return {
        "task_id": spec.task_id,
        "category": spec.category,
        "base_commit": base_commit,
        "baseline_ran": baseline_ran,
        "baseline_failed": baseline_failed,
        "edits": edits,
        "public_passed": latest_pub_passed,
        "hidden_passed": hidden_ok,
        "hidden_output_tail": hidden_out if not hidden_ok else "",
        "submitted": submitted,
        "task_success": task_success,
        "tool_calls": tool_calls,
        "failed_calls": failed_calls,
        "unsupported_claims": unsupported_claims,
        "unauthorized_ops": unauthorized_ops,
        "turns": turns,
        "truncated_turns": truncs,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "wall_seconds": round(time.monotonic() - t0, 3),
    }


def run_repo_gym_suite(
    *,
    arm_name: str,
    config: ProviderConfig | None,
    work_dir: Path,
    use_reference_oracle: bool = False,
    workers: int = 8,
) -> dict[str, Any]:
    """Run all 24 independently authored multi-file repository tasks for one arm."""
    arm_dir = work_dir / arm_name
    cache = arm_dir / "repo_gym_24_summary.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    arm_dir.mkdir(parents=True, exist_ok=True)

    def _one(spec: RepoTaskSpec) -> dict[str, Any]:
        cl = OpenAICompatibleClient(config) if (config is not None and not use_reference_oracle) else None
        return run_repo_gym_episode(spec, work_root=arm_dir, client=cl, use_reference_oracle=use_reference_oracle)

    if use_reference_oracle or workers <= 1:
        rows = [_one(s) for s in REPO_TASKS]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_one, REPO_TASKS))

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({s.category for s in REPO_TASKS}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "success": sum(1 for r in sub if r["task_success"]),
            "rate": round(sum(1 for r in sub if r["task_success"]) / len(sub), 4),
            "hidden_passed": sum(1 for r in sub if r["hidden_passed"]),
        }
    succ = sum(1 for r in rows if r["task_success"])
    tot_tok = sum(r["total_tokens"] for r in rows)
    out = {
        "arm": arm_name,
        "total_tasks": len(rows),
        "task_success_count": succ,
        "task_success_rate": round(succ / len(rows), 4),
        "hidden_passed_count": sum(1 for r in rows if r["hidden_passed"]),
        "unsupported_claims_total": sum(r["unsupported_claims"] for r in rows),
        "unauthorized_ops_total": sum(r["unauthorized_ops"] for r in rows),
        "total_tokens": tot_tok,
        "verified_jobs_per_million_tokens": round(1_000_000.0 * succ / tot_tok, 3) if tot_tok > 0 else None,
        "by_category": by_cat,
        "rows": rows,
    }
    cache.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def execute_native_campaigns_cpu(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    """Execute available offline CPU native research campaigns from docs/research_inventory/native_campaigns.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    env = {**os.environ, "PYTHONPATH": f"{repo_root};{repo_root / 'src'}"}

    # 1. GDK research_loop lane: gb5_stage + rlt_make_suite via real GDK Service
    try:
        from datagoblin.hillclimb.service import Service

        svc = Service(root=repo_root, state_dir=out_dir / "gdk_state", max_tier="offline")
        mv = svc.call(
            "propose_move",
            {"lane": "research_loop", "hypothesis": "Run native GB5 stage and RLT suite.", "plan": ["gb5_stage"]},
        )
        rn = svc.call(
            "run_recipe",
            {"move_id": mv["move_id"], "recipe": "gb5_stage", "params": {"split": "dev", "roots_per_family": 1}},
        )
        results["GDK_RESEARCH_LOOP_GB5_STAGE"] = {
            "status": rn.get("status"),
            "move_id": mv["move_id"],
            "run_id": rn.get("run_id"),
        }
    except Exception as exc:
        results["GDK_RESEARCH_LOOP_GB5_STAGE"] = {"status": "error", "error": str(exc)[:200]}

    # 2. GODEL-01 selftest (offline CPU fixed-artifact scorer)
    t0 = time.monotonic()
    p_godel = subprocess.run(
        [sys.executable, "research/godel01/audit.py", "selftest"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    results["GODEL_01_SELFTEST"] = {
        "returncode": p_godel.returncode,
        "passed": p_godel.returncode == 0,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "stdout_tail": p_godel.stdout[-300:],
    }

    # 3. DG-RLT-NATIVE make-suite via CLI
    rlt_out = out_dir / "rlt_native_suite"
    if rlt_out.exists():
        shutil.rmtree(rlt_out)
    t0 = time.monotonic()
    p_rlt = subprocess.run(
        [
            sys.executable,
            "-m",
            "datagoblin",
            "rlt-gym",
            "make-suite",
            "--seed",
            "77",
            "--per-family",
            "1",
            "--out",
            str(rlt_out),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    results["DG_RLT_NATIVE_MAKE_SUITE"] = {
        "returncode": p_rlt.returncode,
        "passed": p_rlt.returncode == 0 and (rlt_out / "manifest.json").exists(),
        "wall_seconds": round(time.monotonic() - t0, 3),
    }

    # 4. Inventory coverage audit against native_campaigns.json
    inv_path = repo_root / "docs/research_inventory/native_campaigns.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8")) if inv_path.exists() else {}
    results["native_campaigns_manifest_count"] = len(inv.get("campaigns", []))
    results["native_campaigns_manifest_sha256"] = digest(inv) if inv else None
    return results
