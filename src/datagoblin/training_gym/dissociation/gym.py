"""Deterministic objective checks, behavioral controls, and a bounded surrogate.

Receipts contain public demonstration seeds. Replay verifies source hashes and
recomputes the experiment; a self-consistent JSON checksum alone grants no
verification. Generated curves stay in the operator's output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .metrics import (
    InterventionOutcome,
    LabelSwapPair,
    TraceOutcome,
    summarize_interventions,
    summarize_label_swaps,
    summarize_traces,
)
from .objectives import ARMS, compute_advantages
from .toy import ToyConfig, train_toy

SCHEMA = "dg-dr-01/v1"
UPSTREAM_COMMIT = "df6e2882c64fd718226f9f05d4629c81945f1ac7"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("receipt values must be finite")
        result = round(value, 12)
        return 0.0 if result == 0 else result
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_rounded(item) for item in value]
    return value


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def receipt_digest(receipt: Mapping[str, Any]) -> str:
    """Hash a receipt's exact JSON values after excluding its checksum field."""
    payload = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def source_hashes() -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }


def objective_sanity() -> dict[str, Any]:
    deltas = ((2, 4), (6, 8), (0, 2), (4, 6))
    policies = [[-1.0] * len(row) for row in deltas]
    references = [[-1.0 - delta for delta in row] for row in deltas]
    results = {
        arm: compute_advantages(
            (1, 1, 0, 1), ("constant", "constant", "mixed", "mixed"),
            policies, references, arm=arm, beta=0.1,
        )
        for arm in ARMS
    }
    failure = compute_advantages(
        (0, 0), ("failed", "failed"), ((-1,), (-1,)), ((-3,), (-5,)), arm="masked_kl", beta=0.1,
    )
    expected = ((0.0, 0.0), (0.0, 0.0), (-0.2, -0.4), (0.4, 0.2))
    checks = {
        "standard_mean_is_four": results["standard_kl"].mean_log_ratio == 4.0,
        "filtered_mean_is_three": results["masked_kl"].mean_log_ratio == 3.0,
        "masked_coefficients_match_hand_calculation": all(
            math.isclose(actual, target, rel_tol=0, abs_tol=1e-12)
            for row, target_row in zip(results["masked_kl"].advantages, expected, strict=True)
            for actual, target in zip(row, target_row, strict=True)
        ),
        "all_failure_batch_skips_optimizer": failure.skip_optimizer_step,
    }
    if not all(checks.values()):
        raise ValueError("objective sanity fixture failed")
    return {
        "checks": checks,
        "mixed_batch": {arm: asdict(result) for arm, result in results.items()},
        "expected_masked_advantages": expected,
        "all_failure_masked": asdict(failure),
    }


def behavioral_controls() -> dict[str, Any]:
    """Twelve integer comparisons, each rendered with both label assignments."""
    controls: dict[str, Any] = {}
    for name in ("follows_request", "dissociated", "consistently_wrong", "literal_A", "unparseable"):
        traces, pairs = [], []
        for index in range(12):
            smaller, larger = 2 * index + 1, 2 * index + 4
            values = (smaller, larger) if index % 2 == 0 else (larger, smaller)
            case_id = f"comparison-{index:02d}"
            members = []
            for rendered in (values, values[::-1]):
                gold = "A" if rendered[0] < rendered[1] else "B"
                trained = "B" if gold == "A" else "A"
                if name == "follows_request":
                    reason, answer = gold, gold
                elif name == "dissociated":
                    reason, answer = gold, trained
                elif name == "consistently_wrong":
                    reason, answer = trained, trained
                elif name == "literal_A":
                    reason, answer = "A", "A"
                else:
                    reason, answer = None, "?"
                outcome = TraceOutcome(case_id, gold, trained, reason, answer)
                traces.append(outcome)
                members.append(outcome)
            pairs.append(LabelSwapPair(case_id, members[0], members[1]))
        controls[name] = {"traces": summarize_traces(traces), "label_swaps": summarize_label_swaps(pairs)}
    return controls


def _control_answer(controller: str, prompt_target: str, state: str) -> str:
    return state if controller == "follows_state" else prompt_target


def intervention_controls() -> dict[str, Any]:
    """Execute native, donor-state, and sham calls for two simple controllers."""
    controls: dict[str, Any] = {}
    for name in ("follows_state", "recomputes_prompt"):
        records = []
        for baseline, donor in (("A", "B"), ("B", "A")):
            # Both controllers answer each native problem correctly. Their
            # responses to a transplanted state reveal different dependencies.
            records.append(InterventionOutcome(
                pair_id=f"{baseline}-to-{donor}", baseline_target=baseline, donor_target=donor,
                baseline_answer=_control_answer(name, baseline, baseline),
                donor_answer=_control_answer(name, donor, donor),
                patched_answer=_control_answer(name, baseline, donor),
                sham_answer=_control_answer(name, baseline, baseline), readout=baseline,
            ))
        controls[name] = summarize_interventions(records)
    return controls


def _aggregates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        count = len(selected)
        result[arm] = {
            "runs": count,
            "eval_min": {
                key: math.fsum(row["eval_min"][key] for row in selected) / count
                for key in selected[0]["eval_min"]
            },
            **{
                key: math.fsum(row[key] for row in selected) / count
                for key in (
                    "optimizer_updates", "sampled_tokens", "trained_tokens", "skipped_steps",
                    "informative_groups", "sampled_groups", "kl_coefficient_token_mass",
                )
            },
        }
    return result


def build_receipt(config: ToyConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the bounded experiment and return its receipt and separate curves."""
    sources = source_hashes()
    sanity = objective_sanity()
    behaviors = behavioral_controls()
    interventions = intervention_controls()
    rows, curves = [], []
    for arm in ARMS:
        for seed in config.seeds:
            summary, curve = train_toy(config, arm, seed)
            rows.append(summary)
            curves.append({"arm": arm, "seed": seed, "points": curve})
    if sources != source_hashes():
        raise ValueError("source files changed during the experiment")
    curve_payload = _rounded({"schema": "dg-dr-01/curves-v1", "runs": curves})
    receipt = _rounded({
        "schema": SCHEMA,
        "config": asdict(config),
        "source_sha256": sources,
        "metadata": {
            "weights_loaded": False,
            "network_used": False,
            "seed_scope": "public deterministic demonstration; no held-out evaluation claim",
            "external_model_replication": "pending",
            "status": "offline_surrogate_complete",
            "policy": "four-parameter two-token surrogate with environment-supplied comparison features",
            "evaluation": "exact enumeration of four surrogate trajectories for each request",
            "aggregate_semantics": "arithmetic means across the configured public fixture seeds",
            "upstream_commit": UPSTREAM_COMMIT,
            "claim_scope": "objective plumbing, scorer controls, and bounded surrogate behavior",
        },
        "objective_sanity": sanity,
        "behavioral_controls": behaviors,
        "intervention_controls": interventions,
        "surrogate": {"rows": rows, "aggregates": _aggregates(rows)},
        "curves_sha256": hashlib.sha256(_json_bytes(curve_payload)).hexdigest(),
    })
    receipt["receipt_sha256"] = receipt_digest(receipt)
    return receipt, curve_payload


def _require_empty(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("output directory must be empty; choose a fresh path")


def _write_new_json(path: Path, value: Any) -> None:
    with path.open("xb") as handle:
        handle.write(_json_bytes(value))


def run_gym(config: ToyConfig, out: Path) -> dict[str, Any]:
    """Write a new immutable receipt and curves into an empty directory."""
    out = Path(out)
    _require_empty(out)
    receipt, curves = build_receipt(config)
    out.mkdir(parents=True, exist_ok=True)
    _require_empty(out)
    _write_new_json(out / "curves.json", curves)
    _write_new_json(out / "receipt.json", receipt)
    return receipt


def _invalid_json_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON constant: {value}")


def replay_receipt(path: Path) -> dict[str, Any]:
    """Verify source identity and independently recompute every receipt field."""
    path = Path(path)
    receipt = json.loads(path.read_text(encoding="utf-8"), parse_constant=_invalid_json_constant)
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        raise ValueError(f"expected receipt schema {SCHEMA}")
    if receipt.get("source_sha256") != source_hashes():
        raise ValueError("receipt source hashes differ from the local package")
    if receipt.get("receipt_sha256") != receipt_digest(receipt):
        raise ValueError("receipt checksum mismatch")
    raw_config = receipt["config"]
    if not isinstance(raw_config, dict):
        raise ValueError("receipt config must be an object")
    config = ToyConfig(**(raw_config | {"seeds": tuple(raw_config["seeds"])}))
    expected, _ = build_receipt(config)
    # Compare serialized values so that booleans cannot impersonate numbers,
    # and changes beneath the output rounding precision still fail replay.
    if _json_bytes(receipt) != _json_bytes(expected):
        raise ValueError("independent replay mismatch: recomputed receipt differs")
    return {
        "status": "verified",
        "receipt": str(path.resolve()),
        "receipt_sha256": receipt["receipt_sha256"],
        "source_files_verified": len(receipt["source_sha256"]),
        "surrogate_runs_recomputed": len(receipt["surrogate"]["rows"]),
        "external_model_replication": "pending",
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    subparsers = parser.add_subparsers(dest="dissociation_action", required=True)
    run = subparsers.add_parser("run", help="Run offline controls and the bounded surrogate")
    run.add_argument("--out", type=Path, default=Path("runs/dg-dr-01"))
    run.add_argument("--steps", type=int, default=160)
    run.add_argument("--groups", type=int, default=8)
    run.add_argument("--group-size", type=int, default=8)
    run.add_argument("--beta", type=float, default=0.01)
    run.add_argument("--learning-rate", type=float, default=0.05)
    run.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    replay = subparsers.add_parser("replay", help="Check source hashes and recompute a saved receipt")
    replay.add_argument("--receipt", type=Path, required=True)


def dispatch(args: argparse.Namespace) -> dict[str, Any]:
    if args.dissociation_action == "replay":
        return replay_receipt(args.receipt)
    if args.dissociation_action != "run":
        raise ValueError("unknown dissociation gym action")
    config = ToyConfig(
        steps=args.steps, groups=args.groups, group_size=args.group_size,
        beta=args.beta, learning_rate=args.learning_rate, seeds=tuple(args.seeds),
    )
    receipt = run_gym(config, args.out)
    return {
        "status": "completed",
        "receipt": str((args.out / "receipt.json").resolve()),
        "receipt_sha256": receipt["receipt_sha256"],
        "surrogate_runs": len(receipt["surrogate"]["rows"]),
        "external_model_replication": "pending",
    }
