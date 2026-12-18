"""Reference data-curation scorers, surface-cue baselines, and strict OOF learned scorers.

Includes:
- One-line heuristic priors:
    * PersonalPriorScorer   ("pick more personal_sieve" — BólèBench boldness-prior analogue)
    * SciencePdfPriorScorer ("pick more science/PDF" — misleading proxy baseline)
    * SourceCountBaseline   ("pick more distinct sources" — BólèBench length-baseline analogue)
    * SourceEntropyBaseline ("pick higher source entropy" — naive diversity heuristic)
- Explicit confound audit (unblinded, quarantined from leaderboard):
    * EarlierShardConfoundScorer ("pick lower shard index" — measures training-stage slope leakage)
- Strict Leave-One-Shard-Out (OOF) learned scorers (zero in-sample leakage):
    * AdditiveRidgeScorer        (RegMix-style L2 regression on source shares -> raw rttc)
    * StageDetrendedRidgeScorer  (RegMix-style L2 regression on source shares -> stage-detrended rttc)
    * ParetoSlotScorer           (BólèBench + IdeaTaste informed functional-slot + math-floor +
                                  anti-dilution Pareto scorer, calibrated strictly OOF)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .bole_tracks import PairPrediction
from .ideataste_mixture import SLOT_NAMES, extract_recipe_slots
from .ledger import ShardRecord


def _sigmoid(x: float) -> float:
    clipped = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-clipped))


class CurationScorer(ABC):
    """Base interface for all data-curation scorers evaluated in Curation Benchmark v2."""

    name: str
    description: str
    is_confound_audit: bool = False
    pair_scale_mnats: float = 15.0

    @abstractmethod
    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        """Return (predicted_utility_mnats, prob_pareto_safe) using blinded profile only."""

    def compare_pair(self, a: ShardRecord, b: ShardRecord) -> PairPrediction:
        sa, _ = self.predict_shard(a)
        sb, _ = self.predict_shard(b)
        prob_a = _sigmoid((sa - sb) / max(1e-6, self.pair_scale_mnats))
        return PairPrediction(prob_a_wins=round(prob_a, 6))


class PersonalPriorScorer(CurationScorer):
    """One-line boldness prior: pick the shard with >=1.0M more personal_sieve tokens (silent on ties)."""

    name = "prior_personal_sieve"
    description = "One-line heuristic: score proportional to personal_total_M (BólèBench boldness analogue)"
    pair_scale_mnats = 8.0

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        p = record.profile.personal_total_m
        # Deadzone < 1.0M matches PERSONAL_PRIOR_GAP_M so residual <1M code noise stays heuristic-silent
        eff_p = p if p >= 1.0 else 0.0
        score = 2.0 * eff_p - 0.5
        prob_safe = _sigmoid((eff_p - 2.0) / 4.0)
        return round(score, 3), round(prob_safe, 4)

    def compare_pair(self, a: ShardRecord, b: ShardRecord) -> PairPrediction:
        diff = a.profile.personal_total_m - b.profile.personal_total_m
        if abs(diff) < 1.0:
            return PairPrediction(prob_a_wins=0.5)
        return PairPrediction(prob_a_wins=round(_sigmoid((2.0 * diff) / self.pair_scale_mnats), 6))


class SciencePdfPriorScorer(CurationScorer):
    """Naive science/PDF prior: pick the shard with more pes2o + intellect3 + finepdfs."""

    name = "prior_science_pdf"
    description = "One-line proxy heuristic: score proportional to science_pdf_M"
    pair_scale_mnats = 10.0

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        s = record.profile.science_pdf_m
        score = s - 31.0
        prob_safe = _sigmoid((s - 30.5) / 5.0)
        return round(score, 3), round(prob_safe, 4)


class SourceCountBaseline(CurationScorer):
    """Surface-cue audit baseline: pick the shard with more distinct sources (length analogue)."""

    name = "surface_source_count"
    description = "Surface-cue audit: score proportional to distinct source_count"
    pair_scale_mnats = 5.0

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        c = float(record.profile.source_count)
        score = c - 24.0
        prob_safe = _sigmoid((c - 24.0) / 3.0)
        return round(score, 3), round(prob_safe, 4)


class SourceEntropyBaseline(CurationScorer):
    """Naive diversity heuristic: pick the shard with higher Shannon source entropy."""

    name = "surface_source_entropy"
    description = "Naive diversity heuristic: score proportional to Shannon source entropy (bits)"
    pair_scale_mnats = 0.5

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        ent = record.profile.source_entropy_bits
        score = ent - 3.6
        prob_safe = _sigmoid((ent - 3.6) / 0.25)
        return round(score, 4), round(prob_safe, 4)


class EarlierShardConfoundScorer(CurationScorer):
    """Unblinded stage-slope confound detector: picks the earlier shard index (quarantined audit)."""

    name = "audit_earlier_shard_slope"
    description = "UNBLINDED CONFOUND AUDIT: picks lower shard index to quantify early-stage NLL slope"
    is_confound_audit = True
    pair_scale_mnats = 15.0

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        score = 60.0 - float(record.shard)
        prob_safe = _sigmoid((55.0 - float(record.shard)) / 10.0)
        return round(score, 3), round(prob_safe, 4)


class _BaseOOFLinearScorer(CurationScorer):
    """Strict 5-fold stratified OOF standardized Ridge scorer (zero in-sample leakage).

    Uses interleaved 5-fold cross-validation with per-fold z-score standardization and
    zero-intercept pairwise scoring on centered targets so intercept variance cannot induce
    LOOCV mean anti-correlation (BólèBench Appendix I.1 order-invariant discipline).
    """

    def __init__(
        self,
        train_records: tuple[ShardRecord, ...],
        *,
        l2_alpha: float = 20.0,
        target_field: str = "gain_rttc_mnats",
        exclude_shard32: bool = True,
        n_folds: int = 5,
    ) -> None:
        self._l2_alpha = l2_alpha
        self._target_field = target_field
        self._n_folds = n_folds
        self._eval_pool = sorted(
            [r for r in train_records if r.is_evaluated and (not exclude_shard32 or r.shard != 32)],
            key=lambda r: r.shard,
        )
        self._feature_names = self._build_feature_names(train_records)
        self._oof_cache: dict[int, tuple[float, float]] = {}
        self._full_mu: np.ndarray
        self._full_sd: np.ndarray
        self._full_y_mean: float = 0.0
        self._full_s_mean: float = 0.5
        self._full_w_util: np.ndarray
        self._full_w_safe: np.ndarray
        self._fit_all()

    @abstractmethod
    def _build_feature_names(self, records: tuple[ShardRecord, ...]) -> tuple[str, ...]:
        """Return ordered feature names."""

    @abstractmethod
    def _featurize(self, record: ShardRecord) -> np.ndarray:
        """Convert one blinded ShardRecord into a 1D float64 feature vector (no bias column)."""

    def _fit_standardized_ridge(
        self, x_mat: np.ndarray, y_vec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        mu = x_mat.mean(axis=0)
        sd = x_mat.std(axis=0)
        sd_safe = np.where(sd > 1e-8, sd, 1.0)
        z = (x_mat - mu) / sd_safe
        y_mean = float(y_vec.mean())
        y_c = y_vec - y_mean
        n_feat = z.shape[1]
        reg = np.eye(n_feat, dtype=np.float64) * self._l2_alpha
        w = np.linalg.solve(z.T @ z + reg, z.T @ y_c)
        return mu, sd_safe, y_mean, w

    def _fit_all(self) -> None:
        x_all = np.vstack([self._featurize(r) for r in self._eval_pool])
        y_util = np.array([float(getattr(r, self._target_field)) for r in self._eval_pool], dtype=np.float64)
        y_safe = np.array([1.0 if r.is_pareto_safe else 0.0 for r in self._eval_pool], dtype=np.float64)

        self._full_mu, self._full_sd, self._full_y_mean, self._full_w_util = self._fit_standardized_ridge(
            x_all, y_util
        )
        _, _, self._full_s_mean, self._full_w_safe = self._fit_standardized_ridge(x_all, y_safe)

        # Interleaved K-fold CV across sorted shard order (stratified across regimes/timeline)
        # Subtract fold mean y_mean only for safety probability; use centered signal + global mean
        # for scalar utility so two shards from different folds share an identical baseline offset!
        global_y_mean = float(y_util.mean())
        for fold in range(self._n_folds):
            val_idx = [i for i in range(len(self._eval_pool)) if i % self._n_folds == fold]
            tr_idx = [i for i in range(len(self._eval_pool)) if i % self._n_folds != fold]
            if not val_idx or not tr_idx:
                continue
            mu_u, sd_u, _, w_u = self._fit_standardized_ridge(x_all[tr_idx], y_util[tr_idx])
            mu_s, sd_s, s_mean, w_s = self._fit_standardized_ridge(x_all[tr_idx], y_safe[tr_idx])
            for idx in val_idx:
                rec = self._eval_pool[idx]
                z_u = (x_all[idx] - mu_u) / sd_u
                z_s = (x_all[idx] - mu_s) / sd_s
                pred_u = global_y_mean + float(z_u @ w_u)
                pred_s = min(0.98, max(0.02, s_mean + float(z_s @ w_s)))
                self._oof_cache[rec.shard] = (round(pred_u, 3), round(pred_s, 4))

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        if record.shard in self._oof_cache:
            return self._oof_cache[record.shard]
        feat = self._featurize(record)
        z = (feat - self._full_mu) / self._full_sd
        pred_u = self._full_y_mean + float(z @ self._full_w_util)
        pred_s = min(0.98, max(0.02, self._full_s_mean + float(z @ self._full_w_safe)))
        return round(pred_u, 3), round(pred_s, 4)

    def top_weights(self, k: int = 8) -> list[dict[str, Any]]:
        pairs = list(zip(self._feature_names, self._full_w_util.tolist(), strict=True))
        pairs.sort(key=lambda kv: -abs(kv[1]))
        return [{"feature": name, "weight_std": round(val, 4)} for name, val in pairs[:k]]


class AdditiveRidgeScorer(_BaseOOFLinearScorer):
    """RegMix-style additive L2 regression on raw source token shares (5-fold OOF, raw rttc)."""

    name = "learned_additive_ridge_oof"
    description = "Strict 5-fold OOF standardized L2 ridge over source shares predicting raw rttc"
    pair_scale_mnats = 12.0

    def __init__(self, train_records: tuple[ShardRecord, ...], l2_alpha: float = 40.0) -> None:
        super().__init__(train_records, l2_alpha=l2_alpha, target_field="gain_rttc_mnats")

    def _build_feature_names(self, records: tuple[ShardRecord, ...]) -> tuple[str, ...]:
        return tuple(sorted({src for r in records if r.is_evaluated for src in r.profile.sources_m}))

    def _featurize(self, record: ShardRecord) -> np.ndarray:
        total = max(1.0, record.profile.total_tokens_m)
        return np.array([record.profile.sources_m.get(s, 0.0) / total for s in self._feature_names], dtype=np.float64)


class StageDetrendedRidgeScorer(_BaseOOFLinearScorer):
    """Strict 5-fold OOF standardized L2 ridge trained on stage-detrended residual rttc."""

    name = "learned_stage_detrended_ridge_oof"
    description = "Strict 5-fold OOF standardized L2 ridge predicting stage-detrended residual rttc"
    pair_scale_mnats = 12.0

    def __init__(self, train_records: tuple[ShardRecord, ...], l2_alpha: float = 40.0) -> None:
        super().__init__(train_records, l2_alpha=l2_alpha, target_field="resid_rttc_mnats")

    def _build_feature_names(self, records: tuple[ShardRecord, ...]) -> tuple[str, ...]:
        return tuple(sorted({src for r in records if r.is_evaluated for src in r.profile.sources_m}))

    def _featurize(self, record: ShardRecord) -> np.ndarray:
        total = max(1.0, record.profile.total_tokens_m)
        return np.array([record.profile.sources_m.get(s, 0.0) / total for s in self._feature_names], dtype=np.float64)


class ParetoSlotScorer(_BaseOOFLinearScorer):
    """BólèBench + IdeaTaste informed functional-slot & multi-lane Pareto scorer (5-fold OOF).

    Uses domain-transferable functional recipe slots rather than shard-specific source IDs so it
    generalizes cleanly to unseen dec2026 sources (shard_92..101):
      - Tier-1 curated research prose & proof synthesis (separate prose vs lean & diminishing returns)
      - Tier-2 science/PDF band & overload indicator (>45M science/PDF without personal synthesis)
      - Verifiable SWE/code density
      - Explicit math-reasoning floor deficit (prevents openthoughts3 collapse!)
      - Concrete IdeaTaste 5-slot satisfaction count & general-anchor anti-dilution cap
      - Active-source concentration (penalizes bloated dilution)
    Trained strictly 5-fold OOF on multi-lane pareto_utility_mnats.
    """

    name = "learned_pareto_slot_oof"
    description = (
        "Strict 5-fold OOF BólèBench+IdeaTaste functional-slot scorer predicting multi-lane Pareto utility "
        "(transfers to unseen dec2026 sources via slot abstraction)"
    )
    pair_scale_mnats = 14.0

    def __init__(self, train_records: tuple[ShardRecord, ...], l2_alpha: float = 12.0) -> None:
        super().__init__(train_records, l2_alpha=l2_alpha, target_field="resid_pareto_utility_mnats")

    def _build_feature_names(self, records: tuple[ShardRecord, ...]) -> tuple[str, ...]:
        del records
        return (
            "tier1_prose_sqrt",
            "tier1_lean_sqrt",
            "tier2_sci_share",
            "sci_overload_without_tier1",
            "swe_code_share",
            "math_floor_deficit",
            "formal_lean_share",
            "general_anchor_share",
            "slot_coverage_frac",
            "active_source_dilution",
        )

    def _featurize(self, record: ShardRecord) -> np.ndarray:
        p = record.profile
        total = max(1.0, p.total_tokens_m)
        slots = extract_recipe_slots(p)
        slot_frac = sum(1 for s in SLOT_NAMES if slots[s]) / len(SLOT_NAMES)
        tier1_prose_sqrt = math.sqrt(max(0.0, p.personal_prose_m)) / 4.0
        tier1_lean_sqrt = math.sqrt(max(0.0, p.personal_lean_m)) / 4.0
        tier2_sci_share = p.tier2_science_pdf_m / total
        no_tier1 = 1.0 if p.tier1_research_proof_m < 5.0 else 0.0
        sci_overload = max(0.0, (p.tier2_science_pdf_m - 45.0) / 15.0) * no_tier1
        swe_share = p.verifiable_swe_code_m / total
        math_deficit = max(0.0, (10.0 - p.math_reasoning_floor_m) / 10.0)
        lean_share = p.formal_lean_m / total
        anchor_share = p.general_anchor_m / total
        dilution = max(0.0, (float(p.active_source_count) - 18.0) / 15.0)
        return np.array(
            [
                tier1_prose_sqrt,
                tier1_lean_sqrt,
                tier2_sci_share,
                sci_overload,
                swe_share,
                math_deficit,
                lean_share,
                anchor_share,
                slot_frac,
                dilution,
            ],
            dtype=np.float64,
        )


def build_default_scorers(evaluated: tuple[ShardRecord, ...]) -> list[CurationScorer]:
    """Instantiate the full benchmark roster of heuristics, confound audits, and OOF scorers."""
    return [
        PersonalPriorScorer(),
        SciencePdfPriorScorer(),
        SourceCountBaseline(),
        SourceEntropyBaseline(),
        AdditiveRidgeScorer(evaluated),
        StageDetrendedRidgeScorer(evaluated),
        ParetoSlotScorer(evaluated),
        EarlierShardConfoundScorer(),
    ]
