"""DataGoblin Curation Benchmark v2: BólèBench + IdeaTaste grounded shard & mixture evaluation."""

from __future__ import annotations

from .bole_tracks import (
    NineAxisReportCard,
    PairItem,
    PairPrediction,
    build_pair_bank,
    evaluate_scorer,
    shared_error_report,
)
from .ideataste_mixture import PopulationReport, evaluate_population, evaluate_regime_populations
from .judgment_fork import (
    CustodyAuditReport,
    ForkArmManifest,
    JudgmentEvalItem,
    JudgmentPrediction,
    TraceSourceRecord,
    audit_fork_experiment,
    compare_three_arms,
    evaluate_judgment_arm,
)
from .ledger import ShardLedger, ShardRecord, load_shard_ledger
from .prospective import build_prospective_manifest, score_prospective_manifest
from .scorers import (
    AdditiveRidgeScorer,
    CurationScorer,
    EarlierShardConfoundScorer,
    ParetoSlotScorer,
    PersonalPriorScorer,
    SciencePdfPriorScorer,
    SourceCountBaseline,
    SourceEntropyBaseline,
    StageDetrendedRidgeScorer,
    build_default_scorers,
)

__all__ = [
    "AdditiveRidgeScorer",
    "CurationScorer",
    "CustodyAuditReport",
    "EarlierShardConfoundScorer",
    "ForkArmManifest",
    "JudgmentEvalItem",
    "JudgmentPrediction",
    "NineAxisReportCard",
    "PairItem",
    "PairPrediction",
    "ParetoSlotScorer",
    "PersonalPriorScorer",
    "PopulationReport",
    "SciencePdfPriorScorer",
    "ShardLedger",
    "ShardRecord",
    "SourceCountBaseline",
    "SourceEntropyBaseline",
    "StageDetrendedRidgeScorer",
    "TraceSourceRecord",
    "audit_fork_experiment",
    "build_default_scorers",
    "build_pair_bank",
    "build_prospective_manifest",
    "compare_three_arms",
    "evaluate_judgment_arm",
    "evaluate_population",
    "evaluate_regime_populations",
    "evaluate_scorer",
    "load_shard_ledger",
    "score_prospective_manifest",
    "shared_error_report",
]
