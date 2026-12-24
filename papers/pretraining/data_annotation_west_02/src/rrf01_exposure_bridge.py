"""RRF-01 x Exposure-Ledger bridge compiler for DATAANNOTATION-WEST-02 (west02.v2).

Joins two complementary annotation layers without leaking raw prompts/paths/tokens:
  1. Provenance & correction history from `datagoblin.datasets.research_refinery` (RRF-01, PR #319)
  2. Longitudinal exposure & checkpoint-bracketing observations (NatsBench / Prime-style step tracking)

Hard invariants enforced at runtime:
  - Reuses RRF-01's exact allowlist validator & frozen adjudicator (never duplicates or weakens it).
  - Non-null `pre_exposure_nll` / `post_exposure_nll` / `matched_control_delta_nll` require valid
    64-hex bracketing `pre_checkpoint_sha256` / `post_checkpoint_sha256`.
  - When any longitudinal observation is absent, `missingness_reason` must be explicit (!= "none");
    when `missingness_reason == "none"`, all bracketing SHAs and NLL fields must be populated.
  - Sharp loss drops (`delta_nll <= -threshold_nats`) ONLY raise `flagged_for_manual_audit` and
    NEVER remove a sealed eval example (`sealed_denominator_unchanged == True`).
  - `shard_gain_attribution` is permanently `"not_attributable_to_row"`.
  - `certification_flags.uce_*` are permanently `false`.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WEST_DIR = HERE.parent
REPO_ROOT = WEST_DIR.parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from datagoblin.datasets import research_refinery as rrf  # noqa: E402

MISSINGNESS_REASONS = frozenset({
    "none",
    "not_evaluated",
    "pending_run",
    "checkpoint_not_saved",
    "pre_exposure_ckpt_unavailable",
    "post_exposure_ckpt_unavailable",
    "no_matched_control",
    "untracked_pack",
})
OVERLAP_STATUSES = frozenset({"clean", "flagged_sharp_drop", "exact_overlap_blocked", "unknown"})
SHARP_DROP_ACTION = "audit_only_never_auto_remove_sealed_eval"
SHARD_GAIN_ATTRIB = "not_attributable_to_row"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64.match(val))


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_exposure_ledger(ledger: dict[str, Any]) -> None:
    """Validate longitudinal exposure ledger invariants strictly."""
    expected_keys = {
        "arm_id", "pack_id_or_sha256", "first_seen_step", "pack_occurrences",
        "pre_checkpoint_sha256", "post_checkpoint_sha256",
        "pre_exposure_nll", "post_exposure_nll", "matched_control_delta_nll",
        "missingness_reason", "overlap_audit_status", "sharp_drop_delta_nll",
        "sharp_drop_action", "shard_gain_attribution",
    }
    if set(ledger.keys()) != expected_keys:
        raise ValueError(f"exposure_ledger keys mismatch: got {sorted(ledger.keys())}")
    if not isinstance(ledger["arm_id"], str) or not ledger["arm_id"]:
        raise ValueError("arm_id must be a non-empty string")
    for k in ("first_seen_step", "pack_occurrences"):
        v = ledger[k]
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
            raise ValueError(f"{k} must be null or non-negative int")
    pre_sha = ledger["pre_checkpoint_sha256"]
    post_sha = ledger["post_checkpoint_sha256"]
    if pre_sha is not None and not _is_hex64(pre_sha):
        raise ValueError("pre_checkpoint_sha256 must be null or 64-hex SHA-256")
    if post_sha is not None and not _is_hex64(post_sha):
        raise ValueError("post_checkpoint_sha256 must be null or 64-hex SHA-256")
    pre_nll = ledger["pre_exposure_nll"]
    post_nll = ledger["post_exposure_nll"]
    ctrl_d = ledger["matched_control_delta_nll"]
    for nm, val in (("pre_exposure_nll", pre_nll), ("post_exposure_nll", post_nll), ("matched_control_delta_nll", ctrl_d), ("sharp_drop_delta_nll", ledger["sharp_drop_delta_nll"])):
        if val is not None and not _is_finite_num(val):
            raise ValueError(f"{nm} must be null or finite number")
    if pre_nll is not None and pre_sha is None:
        raise ValueError("pre_exposure_nll requires bracketing pre_checkpoint_sha256")
    if post_nll is not None and post_sha is None:
        raise ValueError("post_exposure_nll requires bracketing post_checkpoint_sha256")
    if ctrl_d is not None and (pre_sha is None or post_sha is None):
        raise ValueError("matched_control_delta_nll requires both pre and post checkpoint SHAs")
    mr = ledger["missingness_reason"]
    if mr not in MISSINGNESS_REASONS:
        raise ValueError(f"invalid missingness_reason: {mr}")
    complete = all(x is not None for x in (pre_sha, post_sha, pre_nll, post_nll, ctrl_d))
    if mr == "none" and not complete:
        raise ValueError("missingness_reason='none' requires both bracketing SHAs, pre/post NLL, and matched_control_delta_nll")
    if mr != "none" and complete:
        raise ValueError("complete exposure ledger must set missingness_reason='none'")
    if ledger["overlap_audit_status"] not in OVERLAP_STATUSES:
        raise ValueError(f"invalid overlap_audit_status: {ledger['overlap_audit_status']}")
    if ledger["sharp_drop_action"] != SHARP_DROP_ACTION:
        raise ValueError(f"sharp_drop_action must be {SHARP_DROP_ACTION!r}")
    if ledger["shard_gain_attribution"] != SHARD_GAIN_ATTRIB:
        raise ValueError(f"shard_gain_attribution must be {SHARD_GAIN_ATTRIB!r}")


def build_exposure_ledger(
    *,
    arm_id: str,
    pack_id_or_sha256: str | None = None,
    first_seen_step: int | None = None,
    pack_occurrences: int | None = None,
    pre_checkpoint_sha256: str | None = None,
    post_checkpoint_sha256: str | None = None,
    pre_exposure_nll: float | None = None,
    post_exposure_nll: float | None = None,
    matched_control_delta_nll: float | None = None,
    missingness_reason: str = "not_evaluated",
    overlap_audit_status: str = "unknown",
    sharp_drop_delta_nll: float | None = None,
) -> dict[str, Any]:
    ledger = {
        "arm_id": arm_id,
        "pack_id_or_sha256": pack_id_or_sha256,
        "first_seen_step": first_seen_step,
        "pack_occurrences": pack_occurrences,
        "pre_checkpoint_sha256": pre_checkpoint_sha256,
        "post_checkpoint_sha256": post_checkpoint_sha256,
        "pre_exposure_nll": pre_exposure_nll,
        "post_exposure_nll": post_exposure_nll,
        "matched_control_delta_nll": matched_control_delta_nll,
        "missingness_reason": missingness_reason,
        "overlap_audit_status": overlap_audit_status,
        "sharp_drop_delta_nll": sharp_drop_delta_nll,
        "sharp_drop_action": SHARP_DROP_ACTION,
        "shard_gain_attribution": SHARD_GAIN_ATTRIB,
    }
    validate_exposure_ledger(ledger)
    return ledger


def compile_rrf01_bindings(rrf_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compile RRF-01 records using the canonical PR #319 compiler (zero duplication)
    and return strict allowlist `rrf01_binding` objects keyed by `rrf_receipt_sha256`.
    """
    compiled = rrf.compile_records(rrf_records)
    task_obs: dict[str, dict[str, Any]] = {}
    for split in ("train", "dev"):
        for t in compiled[f"tasks.{split}"]:
            task_obs[t["task_id"]] = t["observation"]
    out: dict[str, dict[str, Any]] = {}
    for split in ("train", "dev"):
        for lbl in compiled[f"labels.{split}"]:
            obs = task_obs[lbl["task_id"]]
            out[lbl["receipt"]] = {
                "rrf_task_id": lbl["task_id"],
                "rrf_root_sha256": lbl["root"],
                "rrf_receipt_sha256": lbl["receipt"],
                "rrf_split": split,
                "target_commit_sha": obs["target"],
                "remote_commit_sha": obs["remote"],
                "check_commit_sha": obs["check"],
                "check_status": obs["status"],
                "proposed_action": lbl["proposed"],
                "adjudicated_action": lbl["expected"],
                "correction_observed": bool(lbl["expected"] != lbl["proposed"]),
                "operator_attested_only": True,
            }
    return out


def bind_west_receipt(
    *,
    base_receipt: dict[str, Any],
    rrf01_binding: dict[str, Any] | None,
    exposure_ledger: dict[str, Any],
) -> dict[str, Any]:
    """Attach validated `rrf01_binding` and `exposure_ledger` onto a West-02 receipt."""
    validate_exposure_ledger(exposure_ledger)
    if base_receipt.get("certification_flags") != {
        "uce_certifies_correctness": False,
        "uce_certifies_rights": False,
        "uce_certifies_safety": False,
    }:
        raise ValueError("certification_flags must keep all uce_certifies_* permanently false")
    if rrf01_binding is not None:
        if rrf01_binding.get("operator_attested_only") is not True:
            raise ValueError("rrf01_binding.operator_attested_only must remain True")
        # Enforce strict allowlist (never allow raw text/path/token leakage!)
        allowed = {
            "rrf_task_id", "rrf_root_sha256", "rrf_receipt_sha256", "rrf_split",
            "target_commit_sha", "remote_commit_sha", "check_commit_sha",
            "check_status", "proposed_action", "adjudicated_action",
            "correction_observed", "operator_attested_only",
        }
        if set(rrf01_binding.keys()) != allowed:
            raise ValueError(f"rrf01_binding keys violate strict allowlist: {sorted(rrf01_binding.keys())}")
    joined = dict(base_receipt)
    joined["rrf01_binding"] = rrf01_binding
    joined["exposure_ledger"] = exposure_ledger
    return joined


def detect_sharp_loss_drops(
    eval_observations: list[dict[str, Any]],
    *,
    threshold_nats: float = 0.75,
) -> dict[str, Any]:
    """Read-only Prime-style consecutive-checkpoint sharp-loss-drop alarm.

    CRITICAL INVARIANT: Sharp drops ONLY trigger a manual audit flag; they NEVER
    remove any example from a sealed evaluation cohort or change its denominator.
    """
    if threshold_nats <= 0:
        raise ValueError("threshold_nats must be positive")
    audited: list[dict[str, Any]] = []
    flagged_ids: list[str] = []
    missing_ids: list[str] = []
    for obs in eval_observations:
        eid = str(obs["eval_id"])
        pre_sha = obs.get("pre_checkpoint_sha256")
        post_sha = obs.get("post_checkpoint_sha256")
        pre_nll = obs.get("pre_nll")
        post_nll = obs.get("post_nll")
        if pre_nll is None or post_nll is None or not _is_hex64(pre_sha) or not _is_hex64(post_sha):
            missing_ids.append(eid)
            audited.append({
                "eval_id": eid,
                "delta_nll": None,
                "audit_status": "missing_bracketing_measurement",
                "missingness_reason": obs.get("missingness_reason") or "checkpoint_not_saved",
                "pre_checkpoint_sha256": pre_sha,
                "post_checkpoint_sha256": post_sha,
                "removed_from_sealed_eval": False,
                "action": SHARP_DROP_ACTION,
            })
            continue
        delta = round(float(post_nll) - float(pre_nll), 6)
        flagged = delta <= -threshold_nats
        if flagged:
            flagged_ids.append(eid)
        audited.append({
            "eval_id": eid,
            "delta_nll": delta,
            "audit_status": "flagged_for_manual_audit" if flagged else "no_sharp_drop",
            "missingness_reason": "none",
            "pre_checkpoint_sha256": pre_sha,
            "post_checkpoint_sha256": post_sha,
            "removed_from_sealed_eval": False,
            "action": SHARP_DROP_ACTION,
        })
    assert len(audited) == len(eval_observations), "sealed denominator mutated!"
    return {
        "schema": "dg.dataannotation_west_02.sharp_drop_audit.v1",
        "threshold_nats": threshold_nats,
        "sealed_denominator_in": len(eval_observations),
        "sealed_denominator_out": len(audited),
        "sealed_denominator_unchanged": True,
        "flagged_count": len(flagged_ids),
        "missing_measurement_count": len(missing_ids),
        "flagged_eval_ids": flagged_ids,
        "policy": SHARP_DROP_ACTION,
        "records": audited,
    }


def build_preflight_summary() -> dict[str, Any]:
    """Emit a scrubbed real-manifest bridge preflight joining pinned U2 and W1 arms
    (using exact real SHA-256 digests and honest missingness — ZERO invented NLLs!).
    """
    b_idx = json.loads((WEST_DIR / "benchmark_index.json").read_text(encoding="utf-8"))
    w1_man = json.loads((WEST_DIR / "pack_manifest_w1_west_annot_v1.json").read_text(encoding="utf-8"))
    parent_sha = b_idx["frozen_parent"]["sha256"]
    u2_arm = next(a for a in b_idx["imported_frozen_arms"] if a["arm_id"] == "arm_u2_balanced")
    u2_sha = u2_arm["weights_sha256"]

    u2_ledger = build_exposure_ledger(
        arm_id="arm_u2_balanced",
        pack_id_or_sha256="arm_u2_balanced:1536x8k",
        first_seen_step=None,
        pack_occurrences=None,
        pre_checkpoint_sha256=parent_sha,
        post_checkpoint_sha256=u2_sha,
        pre_exposure_nll=None,
        post_exposure_nll=None,
        matched_control_delta_nll=None,
        missingness_reason="not_evaluated",
        overlap_audit_status="clean",
    )
    w1_ledger = build_exposure_ledger(
        arm_id="arm_w1_west_annot_v1",
        pack_id_or_sha256=w1_man["artifacts"]["pack_index_sha256"],
        first_seen_step=None,
        pack_occurrences=None,
        pre_checkpoint_sha256=parent_sha,
        post_checkpoint_sha256=None,
        pre_exposure_nll=None,
        post_exposure_nll=None,
        matched_control_delta_nll=None,
        missingness_reason="pending_run",
        overlap_audit_status="clean",
    )

    # Confirm sealed eval check against synthetic sharp-drop alarm (never mutates denominator)
    demo_alarm = detect_sharp_loss_drops([
        {
            "eval_id": "fixture_stable_01",
            "pre_checkpoint_sha256": parent_sha,
            "post_checkpoint_sha256": u2_sha,
            "pre_nll": 2.40,
            "post_nll": 2.31,
        },
        {
            "eval_id": "fixture_sharp_drop_02",
            "pre_checkpoint_sha256": parent_sha,
            "post_checkpoint_sha256": u2_sha,
            "pre_nll": 2.40,
            "post_nll": 1.10,
        },
        {
            "eval_id": "fixture_unmeasured_03",
            "pre_checkpoint_sha256": parent_sha,
            "post_checkpoint_sha256": None,
            "pre_nll": None,
            "post_nll": None,
            "missingness_reason": "post_exposure_ckpt_unavailable",
        },
    ], threshold_nats=0.75)

    return {
        "schema": "dg.dataannotation_west_02.rrf01_exposure_bridge_preflight.v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "schema_version": "west02.v2",
        "rrf01_source_module": "src/datagoblin/datasets/research_refinery.py",
        "arm_exposure_templates": {
            "arm_u2_balanced": u2_ledger,
            "arm_w1_west_annot_v1": w1_ledger,
        },
        "sharp_drop_audit_fixture_check": {
            "synthetic_fixture_only": True,
            "sealed_denominator_in": demo_alarm["sealed_denominator_in"],
            "sealed_denominator_out": demo_alarm["sealed_denominator_out"],
            "sealed_denominator_unchanged": demo_alarm["sealed_denominator_unchanged"],
            "flagged_count": demo_alarm["flagged_count"],
            "missing_measurement_count": demo_alarm["missing_measurement_count"],
            "policy": demo_alarm["policy"],
        },
        "real_step_nll_measurements_note": (
            "No per-example pre/post NLLs were invented; arm_u2_balanced records exact parent->final checkpoint SHAs "
            "with missingness_reason='not_evaluated', and arm_w1_west_annot_v1 records parent SHA with post=null and "
            "missingness_reason='pending_run' until equal-compute training runs."
        ),
    }


def main() -> int:
    summary = build_preflight_summary()
    out_p = WEST_DIR / "bridge_preflight_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
