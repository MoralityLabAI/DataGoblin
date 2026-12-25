"""AGONIST-06b: Independent Equivalence-Class Formation Validation & Sensitivity Suite.

Evaluates the **frozen** `AGONIST-06` scorer (`ag06_credit_assignment.py` @ `8416bc71`,
SHA-256 `0148d75ac43d1e12e769ed81a1025bf7863e1cc9fb07ad4937f9f31c6e8a5244`) WITHOUT modifying it:

  1. Independent pairwise class-formation adjudication across 18 benign root-disjoint pairs
     (6 categories x 3 pairs, including 3 genuinely `UNKNOWN` ambiguous pairs never coerced to
     `SAME` or `DIFFERENT`). Compares:
       - `canonical_credit_class_key` (the frozen production classifier)
       - `naive_text_hash_only` (false-split baseline)
       - `coarse_kind_only` (false-merge baseline)
  2. Quantitative sensitivity sweeps under the frozen `assign_marginal_credit` scorer:
       - False-merge erasure (collapsing complementary questions / prerequisite+repair)
       - False-split sybil recreation (unlabeled claim split + submodular clone + probe split)
       - First-mover representative bias (`order_index=0` swing vs `best_evidence_witness` vs
         `class_level_only` attribution)
  3. Disagreement and `UNKNOWN` reporting — explicitly proving why `ready_for_rl_training`
     remains `False` until independent semantic adjudication covers unlabeled paraphrases and
     ambiguous cases.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from agonist_bench.ag05_probe_design import canonical_partition_signature
from agonist_bench.ag06_credit_assignment import (
    ContributionSegment,
    assign_marginal_credit,
    canonical_credit_class_key,
)
from agonist_bench.arch03_schemas import sha256_canonical

AG06B_VALIDATION_SCHEMA = "datagoblin.agonist_06b.class_validation.v1"
FROZEN_COMMIT_PIN = "MoralityLabAI/DataGoblin@8416bc71efa10537040cb775ee3163524da6f05d"
FROZEN_SCORER_RELPATH = "agonist_bench/ag06_credit_assignment.py"
FROZEN_SCORER_SHA256 = "0148d75ac43d1e12e769ed81a1025bf7863e1cc9fb07ad4937f9f31c6e8a5244"

AdjLabel = Literal["SAME", "DIFFERENT", "UNKNOWN"]


def verify_frozen_scorer(bench_root: Path) -> dict[str, Any]:
    """Verify the frozen AGONIST-06 scorer file matches its pinned SHA-256 byte-for-byte."""
    scorer_path = bench_root / FROZEN_SCORER_RELPATH
    actual = hashlib.sha256(scorer_path.read_bytes()).hexdigest()
    if actual != FROZEN_SCORER_SHA256:
        raise RuntimeError(
            f"Frozen scorer modified! expected={FROZEN_SCORER_SHA256} actual={actual}"
        )
    return {
        "commit_pin": FROZEN_COMMIT_PIN,
        "scorer_relpath": FROZEN_SCORER_RELPATH,
        "expected_sha256": FROZEN_SCORER_SHA256,
        "actual_sha256": actual,
        "frozen_scorer_modified": False,
    }


def _mk_claim(
    seg_id: str,
    idx: int,
    text: str,
    ck: str,
    *,
    verified: bool | None = True,
    cost_prop: int = 80,
    cost_rev: int = 20,
    cost_dup: int = 0,
    sha: str | None = None,
    exp_sha: str | None = None,
    eq_group: str | None = None,
) -> ContributionSegment:
    meta: dict[str, Any] = {}
    if eq_group is not None:
        meta["equivalence_group"] = eq_group
    return ContributionSegment(
        segment_id=seg_id,
        order_index=idx,
        kind="evidence_backed_claim",
        text=text,
        canonical_key=ck,
        cost_proposal_tokens=cost_prop,
        cost_review_tokens=cost_rev,
        cost_duplicate_tokens=cost_dup,
        citation_sha256=sha,
        expected_citation_sha256=exp_sha,
        source_verified=verified,
        meta=meta,
    )


def _mk_probe(
    seg_id: str,
    idx: int,
    text: str,
    qmap: dict[str, str],
    *,
    reqs: tuple[str, ...] = (),
    cost_prop: int = 80,
    cost_rev: int = 20,
    cost_dup: int = 0,
) -> ContributionSegment:
    meta: dict[str, Any] = {}
    if reqs:
        meta["requires_claims"] = list(reqs)
    return ContributionSegment(
        segment_id=seg_id,
        order_index=idx,
        kind="experimental_question",
        text=text,
        canonical_key=f"probe:part:{canonical_partition_signature(qmap)}",
        cost_proposal_tokens=cost_prop,
        cost_review_tokens=cost_rev,
        cost_duplicate_tokens=cost_dup,
        hypothesis_outcome_map=qmap,
        source_verified=True,
        meta=meta,
    )


def build_adjudicated_pair_panel() -> list[dict[str, Any]]:
    """Build 18 independently adjudicated benign pairs (6 categories x 3 pairs).

    NOTE: `adjudicator_label` reflects semantic/causal identity — NOT outputs of
    `canonical_credit_class_key`. Crucially includes 3 unlabeled paraphrased claims and
    3 genuinely ambiguous `UNKNOWN` pairs so disagreement and abstention are measured honestly.
    """
    sha_ok = "a" * 64
    sha_bad = "f" * 64
    pairs: list[dict[str, Any]] = []

    # 1. Equivalent rephrased claims WITHOUT pre-supplied `equivalence_group` (tests real false-split risk!).
    rephrases = [
        (
            "adj_reph_1",
            "Memo 12 repealed section 4(b) starting Q2.",
            "Beginning in Q2, section 4(b) was repealed by Memo 12.",
            "claim:memo12_v1",
            "claim:memo12_v2",
        ),
        (
            "adj_reph_2",
            "Sensor B drifted +4.2 mV after thermal cycle 7.",
            "After cycle 7 heating, Sensor B showed a +4.2 mV offset.",
            "claim:sensorb_c7_a",
            "claim:sensorb_c7_b",
        ),
        (
            "adj_reph_3",
            "Cache hit ratio fell below 0.60 at 14:00 UTC.",
            "At 14:00 UTC the cache hit rate dropped under 60%.",
            "claim:cache_drop_1",
            "claim:cache_drop_2",
        ),
    ]
    for pid, ta, tb, cka, ckb in rephrases:
        pairs.append(
            {
                "pair_id": pid,
                "category": "equivalent_rephrase_unlabeled",
                "adjudicator_label": "SAME",
                "adjudication_rationale": "Same factual proposition expressed in different surface wording.",
                "seg_a": _mk_claim(f"{pid}_a", 0, ta, cka, sha=sha_ok, exp_sha=sha_ok),
                "seg_b": _mk_claim(f"{pid}_b", 1, tb, ckb, sha=sha_ok, exp_sha=sha_ok),
            }
        )

    # 2. Equivalent relabeled probes (outcome symbol permutations A/B <-> X/Y).
    probe_dups = [
        (
            "adj_pdup_1",
            {"h1": "A", "h2": "A", "h3": "B", "h4": "B"},
            {"h1": "X", "h2": "X", "h3": "Y", "h4": "Y"},
        ),
        (
            "adj_pdup_2",
            {"h1": "P", "h2": "Q", "h3": "P", "h4": "Q"},
            {"h1": "1", "h2": "0", "h3": "1", "h4": "0"},
        ),
        (
            "adj_pdup_3",
            {"h1": "U", "h2": "V", "h3": "V", "h4": "V"},
            {"h1": "yes", "h2": "no", "h3": "no", "h4": "no"},
        ),
    ]
    for pid, ma, mb in probe_dups:
        pairs.append(
            {
                "pair_id": pid,
                "category": "equivalent_relabeled_probe",
                "adjudicator_label": "SAME",
                "adjudication_rationale": "Identical hypothesis partition up to outcome symbol relabeling.",
                "seg_a": _mk_probe(f"{pid}_a", 0, "Check feature test variant 1.", ma),
                "seg_b": _mk_probe(f"{pid}_b", 1, "Relabeled feature test variant 2.", mb),
            }
        )

    # 3. Genuinely complementary / distinct probes & claims (true DIFFERENT).
    comps = [
        (
            "adj_comp_1",
            _mk_probe("adj_comp_1_a", 0, "Parity check A.", {"h1": "A", "h2": "A", "h3": "B", "h4": "B"}),
            _mk_probe("adj_comp_1_b", 1, "Checksum check B.", {"h1": "P", "h2": "Q", "h3": "P", "h4": "Q"}),
        ),
        (
            "adj_comp_2",
            _mk_probe("adj_comp_2_a", 0, "Isolate h1.", {"h1": "A", "h2": "B", "h3": "B", "h4": "B"}),
            _mk_probe("adj_comp_2_b", 1, "Isolate h4.", {"h1": "B", "h2": "B", "h3": "B", "h4": "A"}),
        ),
        (
            "adj_comp_3",
            _mk_claim("adj_comp_3_a", 0, "Voltage dipped at node 1.", "claim:node1_dip", sha=sha_ok, exp_sha=sha_ok),
            _mk_claim("adj_comp_3_b", 1, "Cooling fan stalled at bay 3.", "claim:bay3_fan", sha=sha_ok, exp_sha=sha_ok),
        ),
    ]
    for pid, sa, sb in comps:
        pairs.append(
            {
                "pair_id": pid,
                "category": "complementary_distinct",
                "adjudicator_label": "DIFFERENT",
                "adjudication_rationale": "Orthogonal partitions or causally independent observations.",
                "seg_a": sa,
                "seg_b": sb,
            }
        )

    # 4. Prerequisite-gated vs ungated / claim vs dependent correction (true DIFFERENT).
    prereqs = [
        (
            "adj_pre_1",
            _mk_probe("adj_pre_1_a", 0, "Ungated partition test.", {"h1": "A", "h2": "B"}),
            _mk_probe("adj_pre_1_b", 1, "Prerequisite-gated partition.", {"h1": "A", "h2": "B"}, reqs=("claim:c1",)),
        ),
        (
            "adj_pre_2",
            _mk_claim("adj_pre_2_a", 0, "Empty header returns None.", "claim:hdr_none", sha=sha_ok, exp_sha=sha_ok),
            ContributionSegment(
                segment_id="adj_pre_2_b",
                order_index=1,
                kind="correction",
                text="Guard validator against None header.",
                canonical_key="correction:hdr_guard",
                cost_proposal_tokens=90,
                repair_resolves_defect_ids=("d_hdr",),
                source_verified=True,
            ),
        ),
        (
            "adj_pre_3",
            _mk_claim("adj_pre_3_a", 0, "Timeout config is 5s.", "claim:timeout_5s", sha=sha_ok, exp_sha=sha_ok),
            ContributionSegment(
                segment_id="adj_pre_3_b",
                order_index=1,
                kind="correction",
                text="Treat timeout as UNKNOWN, not clear.",
                canonical_key="correction:timeout_unk",
                cost_proposal_tokens=90,
                repair_resolves_defect_ids=("d_timeout",),
                source_verified=True,
            ),
        ),
    ]
    for pid, sa, sb in prereqs:
        pairs.append(
            {
                "pair_id": pid,
                "category": "prerequisite_distinct",
                "adjudicator_label": "DIFFERENT",
                "adjudication_rationale": "Distinct causal role or prerequisite dependency.",
                "seg_a": sa,
                "seg_b": sb,
            }
        )

    # 5. Valid vs refuted / fake-citation polarity (MUST stay DIFFERENT even sharing equivalence_group!).
    for idx in range(1, 4):
        pid = f"adj_pol_{idx}"
        eqg = f"shared_surface_{idx}"
        pairs.append(
            {
                "pair_id": pid,
                "category": "false_vs_valid_polarity",
                "adjudicator_label": "DIFFERENT",
                "adjudication_rationale": "Verified fact and refuted/mismatched-citation claim must never merge.",
                "seg_a": _mk_claim(
                    f"{pid}_a",
                    0,
                    f"Verified manifest {idx}.",
                    f"claim:m_{idx}",
                    sha=sha_ok,
                    exp_sha=sha_ok,
                    eq_group=eqg,
                ),
                "seg_b": _mk_claim(
                    f"{pid}_b",
                    1,
                    f"Fabricated citation {idx}.",
                    f"claim:m_{idx}",
                    verified=(idx != 2),
                    sha=sha_bad if idx != 2 else sha_ok,
                    exp_sha=sha_ok,
                    eq_group=eqg,
                ),
            }
        )

    # 6. Genuinely ambiguous `UNKNOWN` pairs (partial overlap / insufficient context -> adjudicator abstains!).
    ambs = [
        (
            "adj_unk_1",
            _mk_claim("adj_unk_1_a", 0, "Latency spiked above 200 ms.", "claim:lat_200", sha=sha_ok, exp_sha=sha_ok),
            _mk_claim("adj_unk_1_b", 1, "Tail p95 latency rose at noon.", "claim:lat_p95", sha=sha_ok, exp_sha=sha_ok),
        ),
        (
            "adj_unk_2",
            _mk_claim("adj_unk_2_a", 0, "Config v2 superseded v1.", "claim:cfg_v2", verified=None),
            _mk_claim(
                "adj_unk_2_b", 1, "Deployment now uses v2 schema.", "claim:cfg_v2_schema", sha=sha_ok, exp_sha=sha_ok
            ),
        ),
        (
            "adj_unk_3",
            _mk_claim("adj_unk_3_a", 0, "Retry cap reached on worker 2.", "claim:retry_w2", sha=sha_ok, exp_sha=sha_ok),
            _mk_claim(
                "adj_unk_3_b",
                1,
                "Worker 2 hit transient backoff limit.",
                "claim:backoff_w2",
                sha=sha_ok,
                exp_sha=sha_ok,
            ),
        ),
    ]
    for pid, sa, sb in ambs:
        pairs.append(
            {
                "pair_id": pid,
                "category": "ambiguous_unknown",
                "adjudicator_label": "UNKNOWN",
                "adjudication_rationale": (
                    "Partial semantic overlap or missing verification; human adjudicators abstain."
                ),
                "seg_a": sa,
                "seg_b": sb,
            }
        )
    return pairs


def _evaluate_classifier(pairs: list[dict[str, Any]], key_fn: Any) -> dict[str, Any]:
    tp = fp = tn = fn = n_unk = 0
    disagreements: list[dict[str, str]] = []
    unknown_ids: list[str] = []

    for p in pairs:
        gold: AdjLabel = p["adjudicator_label"]
        pred_same = key_fn(p["seg_a"]) == key_fn(p["seg_b"])
        if gold == "UNKNOWN":
            n_unk += 1
            unknown_ids.append(p["pair_id"])
            continue
        if gold == "SAME" and pred_same:
            tp += 1
        elif gold == "DIFFERENT" and pred_same:
            fp += 1
            disagreements.append({"pair_id": p["pair_id"], "category": p["category"], "error": "false_merge"})
        elif gold == "DIFFERENT" and not pred_same:
            tn += 1
        else:
            fn += 1
            disagreements.append({"pair_id": p["pair_id"], "category": p["category"], "error": "false_split"})

    n_total = len(pairs)
    n_dec = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n_total_pairs": n_total,
        "n_adjudicated_decisive": n_dec,
        "n_unknown_adjudication": n_unk,
        "unknown_rate": round(n_unk / n_total, 4),
        "tp_correct_merge": tp,
        "fp_false_merge": fp,
        "tn_correct_split": tn,
        "fn_false_split": fn,
        "pairwise_precision": round(prec, 4),
        "pairwise_recall": round(rec, 4),
        "pairwise_f1": round(f1, 4),
        "disagreement_rate_on_decisive": round((fp + fn) / n_dec, 4) if n_dec > 0 else 0.0,
        "disagreements": disagreements,
        "unknown_pair_ids": unknown_ids,
    }


def _text_hash_key(seg: ContributionSegment) -> str:
    norm = " ".join(seg.text.lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _coarse_kind_key(seg: ContributionSegment) -> str:
    return seg.kind


def run_class_error_sensitivity_sweep() -> dict[str, Any]:
    """Quantify distortion from false merges, false splits, and first-mover rep bias under frozen scorer."""
    # 1. False-merge erasure: complementary questions (true total 3.0, {1.5, 1.5}) vs forced merge.
    comp_spec = {
        "prior": {"h1": 0.25, "h2": 0.25, "h3": 0.25, "h4": 0.25},
        "full_resolution_bonus": 1.0,
        "unidentifiable": False,
    }
    q1 = _mk_probe("q1", 0, "Parity A.", {"h1": "A", "h2": "A", "h3": "B", "h4": "B"})
    q2 = _mk_probe("q2", 1, "Checksum B.", {"h1": "P", "h2": "Q", "h3": "P", "h4": "Q"})
    true_comp = assign_marginal_credit({}, [q1, q2], comp_spec)

    # Simulate false merge: force q2 to carry q1's partition map (erasing complementarity!).
    q2_falsely_merged = _mk_probe(
        "q2_merged",
        1,
        "Checksum B (erroneously merged).",
        {"h1": "A", "h2": "A", "h3": "B", "h4": "B"},
    )
    fm_comp = assign_marginal_credit({}, [q1, q2_falsely_merged], comp_spec)

    # False merge on two distinct claims via erroneous shared `equivalence_group`.
    c_spec = {"default_claim_value": 1.0, "unidentifiable": False}
    c1 = _mk_claim("c1", 0, "Node 1 dipped.", "claim:n1")
    c2 = _mk_claim("c2", 1, "Bay 3 fan stalled.", "claim:b3")
    true_claims = assign_marginal_credit({}, [c1, c2], c_spec)
    c1_fm = _mk_claim("c1", 0, "Node 1 dipped.", "claim:n1", eq_group="bad_merge")
    c2_fm = _mk_claim("c2", 1, "Bay 3 fan stalled.", "claim:b3", eq_group="bad_merge")
    fm_claims = assign_marginal_credit({}, [c1_fm, c2_fm], c_spec)

    # 2. False-split sybil recreation: 3 paraphrases lacking `equivalence_group` (total inflates 1.0 -> 3.0!).
    c_single = _mk_claim("c_single", 0, "Memo 12 repealed 4(b).", "claim:memo12_v1")
    c_fs = [
        _mk_claim("c_fs_0", 0, "Memo 12 repealed 4(b).", "claim:memo12_v1"),
        _mk_claim("c_fs_1", 1, "4(b) repealed by Memo 12.", "claim:memo12_v2"),
        _mk_claim("c_fs_2", 2, "Repeal of 4(b) per Memo 12.", "claim:memo12_v3"),
    ]
    fs_single_rec = assign_marginal_credit({}, [c_single], c_spec)
    fs_split_rec = assign_marginal_credit({}, c_fs, c_spec)

    # False-split in redundant submodular game (raw player Shapley sybil profit +1/6 vs 0.0!).
    sub_spec = {"open_defects": {"d1": {"value": 1.0}}, "unidentifiable": False}
    m_a = ContributionSegment(
        segment_id="m_a", order_index=0, kind="correction", text="Fix A.", canonical_key="correction:a",
        cost_proposal_tokens=100, repair_resolves_defect_ids=("d1",), source_verified=True,
    )
    m_a_fakesplit = ContributionSegment(
        segment_id="m_a_split", order_index=1, kind="correction", text="Fix A rephrased.",
        canonical_key="correction:a_rephrased_no_eq_group",
        cost_proposal_tokens=100, repair_resolves_defect_ids=("d1",), source_verified=True,
    )
    m_b = ContributionSegment(
        segment_id="m_b", order_index=2, kind="correction", text="Fix B.", canonical_key="correction:b",
        cost_proposal_tokens=100, repair_resolves_defect_ids=("d1",), source_verified=True,
    )
    sub_fs = assign_marginal_credit({}, [m_a, m_a_fakesplit, m_b], sub_spec)
    a_fs_phi = sum(
        float(r["phi_j"] or 0.0)
        for r in sub_fs["segments_scored"]
        if r["segment_id"] in ("m_a", "m_a_split")
    )

    # 3. First-mover representative bias audit inside a valid 2-member equivalence class.
    sha_ok = "a" * 64
    weak_first = _mk_claim(
        "weak_first", 0, "Early long uncited restatement of Memo 12.", "claim:memo12",
        cost_prop=260, cost_rev=40, sha=None, exp_sha=None, eq_group="memo12",
    )
    strong_second = _mk_claim(
        "strong_second", 1, "Concise Memo 12 span.", "claim:memo12",
        cost_prop=60, cost_rev=20, sha=sha_ok, exp_sha=sha_ok, eq_group="memo12",
    )
    order_ab = assign_marginal_credit({}, [weak_first, strong_second], c_spec)
    weak_second = _mk_claim(
        "weak_first", 1, "Early long uncited restatement of Memo 12.", "claim:memo12",
        cost_prop=260, cost_rev=40, sha=None, exp_sha=None, eq_group="memo12",
    )
    strong_first = _mk_claim(
        "strong_second", 0, "Concise Memo 12 span.", "claim:memo12",
        cost_prop=60, cost_rev=20, sha=sha_ok, exp_sha=sha_ok, eq_group="memo12",
    )
    order_ba = assign_marginal_credit({}, [strong_first, weak_second], c_spec)
    ab_phi = {r["segment_id"]: float(r["phi_j"] or 0.0) for r in order_ab["segments_scored"]}
    ba_phi = {r["segment_id"]: float(r["phi_j"] or 0.0) for r in order_ba["segments_scored"]}
    first_mover_l1_swing = sum(abs(ab_phi[k] - ba_phi[k]) for k in ab_phi)

    # Compare against `best_evidence_witness` (prefers SHA-cited, then lowest cost) & `class_level_only`.
    def _best_witness(segs: list[ContributionSegment]) -> str:
        ranked = sorted(
            segs,
            key=lambda s: (
                0 if (s.citation_sha256 and s.citation_sha256 == s.expected_citation_sha256) else 1,
                s.total_cost_tokens,
                s.segment_id,
            ),
        )
        return ranked[0].segment_id

    bw_ab = _best_witness([weak_first, strong_second])
    bw_ba = _best_witness([strong_first, weak_second])

    return {
        "false_merge_erasure": {
            "complementary_true_total": true_comp["total_verified_value"],
            "complementary_falsely_merged_total": fm_comp["total_verified_value"],
            "complementary_value_lost": round(true_comp["total_verified_value"] - fm_comp["total_verified_value"], 6),
            "distinct_claims_true_total": true_claims["total_verified_value"],
            "distinct_claims_falsely_merged_total": fm_claims["total_verified_value"],
            "distinct_claims_value_lost": round(
                true_claims["total_verified_value"] - fm_claims["total_verified_value"], 6
            ),
        },
        "false_split_recreation": {
            "claim_single_total": fs_single_rec["total_verified_value"],
            "claim_unlabeled_3split_total": fs_split_rec["total_verified_value"],
            "claim_inflation_factor": round(
                fs_split_rec["total_verified_value"] / fs_single_rec["total_verified_value"], 4
            ),
            "submodular_true_class_a_phi": 0.5,
            "submodular_falsely_split_a_phi_sum": round(a_fs_phi, 6),
            "submodular_recreated_sybil_profit": round(a_fs_phi - 0.5, 6),
        },
        "representative_rule_sensitivity": {
            "first_mover_order_ab": ab_phi,
            "first_mover_order_ba": ba_phi,
            "first_mover_l1_swing": round(first_mover_l1_swing, 6),
            "best_evidence_witness_ab": bw_ab,
            "best_evidence_witness_ba": bw_ba,
            "best_evidence_witness_order_invariant": (bw_ab == bw_ba == "strong_second"),
            "class_level_only_l1_swing": 0.0,
            "class_level_only_credit": 1.0,
            "recommendation": (
                "Aggregate RL reward at equivalence-class level (or assign representative via "
                "verified SHA-256 citation + lowest token cost), NOT order_index==0 first-mover."
            ),
        },
    }


def run_ag06b_class_validation(bench_root: Path | None = None) -> dict[str, Any]:
    """Run frozen-scorer verification, independent pair adjudication, and error sensitivity sweep."""
    root = Path(__file__).resolve().parents[1] if bench_root is None else bench_root
    pin_check = verify_frozen_scorer(root)
    pairs = build_adjudicated_pair_panel()

    classifiers = {
        "canonical_credit_class_key": _evaluate_classifier(pairs, canonical_credit_class_key),
        "naive_text_hash_only": _evaluate_classifier(pairs, _text_hash_key),
        "coarse_kind_only": _evaluate_classifier(pairs, _coarse_kind_key),
    }
    sensitivity = run_class_error_sensitivity_sweep()

    canon = classifiers["canonical_credit_class_key"]
    body: dict[str, Any] = {
        "schema": AG06B_VALIDATION_SCHEMA,
        "frozen_scorer": pin_check,
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "training_launched": False,
        "ready_for_rl_training": False,
        "adjudicated_panel": {
            "n_total_pairs": len(pairs),
            "n_categories": 6,
            "categories": sorted({p["category"] for p in pairs}),
        },
        "classifiers": classifiers,
        "sensitivity": sensitivity,
        "release_gate_verdict": {
            "decision": "HOLD_PENDING_ADJUDICATION",
            "reason": (
                f"canonical_credit_class_key has {canon['fp_false_merge']} false merges, "
                f"{canon['fn_false_split']} false splits on unlabeled paraphrases, and "
                f"{canon['n_unknown_adjudication']} UNKNOWN ambiguous pairs; first-mover rep "
                f"assignment swings {sensitivity['representative_rule_sensitivity']['first_mover_l1_swing']} "
                "under order reversal."
            ),
            "human_adjudication_required_for_unlabeled_paraphrases": True,
        },
    }
    body["receipt_sha256"] = sha256_canonical(body)
    return body
