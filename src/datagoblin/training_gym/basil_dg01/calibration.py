"""Audit the paired four-versus-32-step Basil development calibration.

This read-only analysis checks the original collector's receipts.  It performs
no model inference and creates no training examples.  Every calibration root
must already belong to the baseline's exposed development slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .pipeline import _basil_decoder, score_teacher
from .tasks import FAMILIES, file_sha, parse_answer, read_jsonl, verify_answer, write_json, write_jsonl
from .teacher import ANSWER_PREFIX, HF_REPO, HF_REVISION, completion_metadata, stable_root_seed

CALIBRATION_STEPS = 32
_SEED_MODULUS = 2**63 - 1


def _float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _alpha(time_value: float) -> float:
    """Mirror scalar FP32 operations in the pinned log-linear schedule."""
    product = _float32(_float32(0.999) * _float32(1.0 - time_value))
    return _float32(_float32(0.001) + product)


def _finite_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid finite nonnegative {label}")
    return float(value)


def _validate_calibration_manifest(
    baseline: dict[str, Any], calibration: dict[str, Any], dev_roots: list[str]
) -> None:
    """Freeze all collection settings except the registered budget change."""
    expected = {
        **baseline,
        "selected_root_ids": dev_roots,
        "loops": [4],
        "reduced_depth_intervention": [],
        "steps_per_block": CALIBRATION_STEPS,
    }
    if set(calibration) != set(expected):
        raise ValueError("calibration manifest keys differ from the baseline")
    for key, value in expected.items():
        if calibration[key] != value:
            raise ValueError(f"calibration changed unregistered manifest setting: {key}")
    if len(dev_roots) != len(set(dev_roots)) or not dev_roots:
        raise ValueError("calibration needs unique existing development roots")


def _validate_calibration_tokens(row: dict[str, Any], decode: Callable[[list[int]], str]) -> None:
    """Independently reconstruct all sampled text and all 32 transitions."""
    def block(value: Any, label: str) -> list[int]:
        if (not isinstance(value, list) or len(value) != 32
                or any(isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < 65536
                       for token in value)):
            raise ValueError(f"invalid 32-token block: {label}")
        return value

    final_ids = block(row.get("token_ids"), "final")
    initial = block(row.get("initial_token_ids"), "initial noise")
    expected_noise_sha = hashlib.sha256(json.dumps(initial).encode()).hexdigest()
    if row.get("initial_noise_sha256") != expected_noise_sha:
        raise ValueError("calibration initial noise hash mismatch")
    stopping = completion_metadata(final_ids, {0, 3}, 1)
    for key, value in stopping.items():
        if row.get(key) != value:
            raise ValueError(f"calibration stopping metadata mismatch: {key}")
    completion = decode(stopping["completion_token_ids"])
    expected_text = {
        "completion_text": completion,
        "raw_block_text": decode(final_ids),
        "answer_prefix": ANSWER_PREFIX,
        "response_text": ANSWER_PREFIX + completion,
    }
    for key, value in expected_text.items():
        if row.get(key) != value:
            raise ValueError(f"calibration text does not reconstruct from tokens: {key}")
    records = row.get("step_records")
    if not isinstance(records, list) or len(records) != CALIBRATION_STEPS:
        raise ValueError("calibration requires every one of the 32 denoising steps")
    preceding = initial
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get("step") != index:
            raise ValueError("calibration steps are incomplete or out of order")
        if block(record.get("input_token_ids"), "step input") != preceding:
            raise ValueError("calibration trajectory has a discontinuous input")
        predicted = block(record.get("predicted_x0_token_ids"), "step prediction")
        output = block(record.get("output_token_ids"), "step output")
        prediction_stopping = completion_metadata(predicted, {0, 3}, 1)
        if record.get("predicted_stop_seen") is not prediction_stopping["stop_seen"]:
            raise ValueError("calibration predicted stopping flag mismatch")
        if record.get("predicted_completion_text") != decode(prediction_stopping["completion_token_ids"]):
            raise ValueError("calibration predicted text mismatch")
        if record.get("coda_keep") != 7 or record.get("loophole_source_stage") != 7:
            raise ValueError("calibration changed the coda or feedback boundary")
        if record.get("core_seed") != (row["seed"] + 2 + 2 * index) % _SEED_MODULUS:
            raise ValueError("calibration core seed mismatch")
        final = index == CALIBRATION_STEPS - 1
        posterior_seed = None if final else (row["seed"] + 3 + 2 * index) % _SEED_MODULUS
        if record.get("posterior_seed") != posterior_seed:
            raise ValueError("calibration posterior seed mismatch")
        if record.get("draw") != ("greedy_final" if final else "official_uniform_posterior"):
            raise ValueError("calibration draw mode mismatch")
        if final and predicted != output:
            raise ValueError("calibration final greedy output differs from its prediction")
        time_value = 1.0 - index / CALIBRATION_STEPS
        next_time = 1.0 - (index + 1) / CALIBRATION_STEPS
        for name, expected in (("t", time_value), ("alpha_t", _alpha(time_value)),
                               ("alpha_s", _alpha(next_time))):
            actual = _finite_nonnegative(record.get(name), name)
            if abs(actual - expected) > 1e-7:
                raise ValueError(f"calibration diffusion schedule mismatch: {name}")
        preceding = output
    if preceding != final_ids:
        raise ValueError("calibration final block differs from its trajectory")


def _validate_same_root(
    row: dict[str, Any], baseline: dict[str, Any], case: dict[str, Any], base_seed: int
) -> None:
    for key in ("root_id", "family", "split", "prompt", "depth"):
        if row.get(key) != case[key] or row.get(key) != baseline[key]:
            raise ValueError(f"calibration does not match its baseline root: {key}")
    if row.get("split") != "dev":
        raise ValueError("calibration accepts existing development roots only")
    if row.get("model_id") != HF_REPO or row.get("model_revision") != HF_REVISION:
        raise ValueError("calibration model pin mismatch")
    if row.get("loops") != 4 or row.get("steps") != CALIBRATION_STEPS:
        raise ValueError("calibration inference schedule mismatch")
    if row.get("native_loop_count") != 4 or row.get("reduced_depth_intervention") is not False:
        raise ValueError("calibration must retain native recurrent depth")
    expected_seed = stable_root_seed(case["root_id"], base_seed)
    if row.get("seed") != expected_seed or row.get("seed") != baseline.get("seed"):
        raise ValueError("calibration root seed differs from baseline")
    for key in ("initial_token_ids", "initial_noise_sha256", "prompt_tokens",
                "prompt_padding_tokens", "prompt_nonpadding_tokens"):
        if row.get(key) != baseline.get(key):
            raise ValueError(f"calibration root pairing changed: {key}")
    expected_sampler = {**baseline["sampler_provenance"], "steps": CALIBRATION_STEPS}
    if row.get("sampler_provenance") != expected_sampler:
        raise ValueError("calibration sampler provenance differs beyond denoising budget")
    if row.get("model_forward_calls") != CALIBRATION_STEPS + 1:
        raise ValueError("calibration forward-call accounting mismatch")
    expected_positions = (row["prompt_tokens"] + CALIBRATION_STEPS * 32) * 29
    if row.get("executed_layer_token_positions") != expected_positions:
        raise ValueError("calibration layer-token accounting mismatch")
    _finite_nonnegative(row.get("elapsed_seconds"), "row elapsed_seconds")
    confidence = _finite_nonnegative(row.get("first_answer_token_confidence"), "confidence")
    if confidence > 1.0:
        raise ValueError("calibration confidence exceeds one")


def _answer_score(row: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    text = row["completion_text"]
    parsed = parse_answer(text)
    terminated = row["stop_seen"] and not row["truncated"]
    correct = verify_answer(case["family"], case["spec"], text)
    accepted = bool(terminated and correct)
    reason = "accepted" if accepted else (
        "generation_cap" if not terminated else "answer_format" if parsed is None else "wrong_answer"
    )
    return {
        "accepted": accepted, "correct_value": correct, "terminated": terminated,
        "well_formed": parsed is not None, "parsed_answer": parsed,
        "completion_text": text, "reason": reason,
        "elapsed_seconds": row["elapsed_seconds"],
        "executed_layer_token_positions": row["executed_layer_token_positions"],
    }


def _aggregate(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {"roots": len(pairs)}
    for arm in ("baseline_4_steps", "calibration_32_steps"):
        rows = [pair[arm] for pair in pairs]
        totals[arm] = {
            "accepted": sum(row["accepted"] for row in rows),
            "terminated": sum(row["terminated"] for row in rows),
            "well_formed": sum(row["well_formed"] for row in rows),
            "reasons": dict(Counter(row["reason"] for row in rows)),
        }
    totals["paired_outcomes"] = {
        "improved": sum(pair["acceptance_delta"] == 1 for pair in pairs),
        "degraded": sum(pair["acceptance_delta"] == -1 for pair in pairs),
        "both_accepted": sum(pair["baseline_4_steps"]["accepted"]
                             and pair["calibration_32_steps"]["accepted"] for pair in pairs),
        "both_rejected": sum(not pair["baseline_4_steps"]["accepted"]
                             and not pair["calibration_32_steps"]["accepted"] for pair in pairs),
    }
    totals["accuracy_delta"] = sum(pair["acceptance_delta"] for pair in pairs) / len(pairs) if pairs else None
    return totals


def score_calibration(suite: Path, baseline: Path, calibration: Path, basil_tokenizer: Path) -> dict[str, Any]:
    """Reverify baseline and calibration receipts before paired analysis."""
    baseline_result = score_teacher(suite, baseline, basil_tokenizer)
    baseline_manifest = json.loads((baseline / "manifest.json").read_text())
    manifest = json.loads((calibration / "manifest.json").read_text())
    requests = [row for row in read_jsonl(suite / "teacher_requests.jsonl") if row["split"] == "dev"]
    dev_roots = [row["root_id"] for row in requests]
    _validate_calibration_manifest(baseline_manifest, manifest, dev_roots)
    if json.loads((calibration / "public_inputs.json").read_text()) != requests:
        raise ValueError("calibration public input snapshot differs from frozen dev requests")
    runtime = json.loads((calibration / "runtime.json").read_text())
    parity = json.loads((calibration / "parity.json").read_text())
    sampler = json.loads((calibration / "sampler_check.json").read_text())
    baseline_sampler = json.loads((baseline / "sampler_check.json").read_text())
    if runtime.get("finished") is not True or runtime.get("device") != "cpu":
        raise ValueError("calibration CPU run is incomplete")
    if sampler.get("passed") is not True or sampler != baseline_sampler:
        raise ValueError("calibration sampler check differs from the verified baseline")
    if parity.get("bc01.native_match") is not True or parity.get("loops") != 4:
        raise ValueError("calibration native parity failed")
    expected_parity = {
        "raw_hidden_bitwise_equal": True, "same_state_patch_bitwise_equal": True,
        "normalized_hidden_bitwise_equal": True, "max_abs_hidden": 0.0,
        "max_abs_logits": 0.0, "argmax_equal": True,
        "instrumented_output_bitwise_equal": True, "instrumented_latent_bitwise_equal": True,
        "instrumentation_max_abs": 0.0,
    }
    if parity.get("details") != expected_parity:
        raise ValueError("calibration native parity details are incomplete or unequal")
    raw = read_jsonl(calibration / "raw_teacher.jsonl")
    if len(raw) != len(dev_roots) or runtime.get("collected_rows") != len(dev_roots):
        raise ValueError("calibration row count differs from all registered dev roots")
    native_baseline = {
        row["root_id"]: row for row in read_jsonl(baseline / "raw_teacher.jsonl")
        if row["loops"] == 4 and row["split"] == "dev"
    }
    decode = _basil_decoder(basil_tokenizer)
    pairs = []
    seen = set()
    for row in raw:
        root = row.get("root_id")
        if root not in native_baseline or root in seen:
            raise ValueError("calibration contains a new or duplicate dev root")
        seen.add(root)
        case = baseline_result["cases"][root]
        original = native_baseline[root]
        _validate_same_root(row, original, case, manifest["base_seed"])
        _validate_calibration_tokens(row, decode)
        before = _answer_score(original, case)
        after = _answer_score(row, case)
        pairs.append({
            "root_id": root, "family": case["family"], "split": "dev",
            "expected_answer": int(case["answer_text"]), "seed": row["seed"],
            "initial_noise_sha256": row["initial_noise_sha256"],
            "baseline_4_steps": before, "calibration_32_steps": after,
            "acceptance_delta": int(after["accepted"]) - int(before["accepted"]),
        })
    if seen != set(dev_roots):
        raise ValueError("calibration omits registered dev roots")
    expected_runtime = {
        "unique_roots": len(dev_roots),
        "stop_seen_rows": sum(row["stop_seen"] for row in raw),
        "truncated_rows": sum(row["truncated"] for row in raw),
        "generated_nonpadding_tokens": sum(row["generated_nonpadding_tokens"] for row in raw),
        "executed_layer_token_positions": sum(row["executed_layer_token_positions"] for row in raw),
        "paired_initial_noise": True,
    }
    for key, value in expected_runtime.items():
        if runtime.get(key) != value:
            raise ValueError(f"calibration runtime accounting mismatch: {key}")
    _finite_nonnegative(runtime.get("elapsed_seconds"), "runtime elapsed_seconds")
    _finite_nonnegative(runtime.get("peak_rss_kib"), "peak RSS")
    costs = {}
    for arm in ("baseline_4_steps", "calibration_32_steps"):
        costs[arm] = {
            "matched_root_generation_seconds": sum(pair[arm]["elapsed_seconds"] for pair in pairs),
            "executed_layer_token_positions": sum(pair[arm]["executed_layer_token_positions"] for pair in pairs),
            "cost_scope": "matched root generation; load, parity and extra readouts excluded",
        }
    costs["calibration_process_runtime"] = runtime
    summary = {
        "status": "DENOISING_CALIBRATION_MEASURED",
        "evidence_class": "adaptive_exposed_development",
        "independent_unit": "existing canonical development problem root",
        "fresh_roots": 0,
        "confirmation": False,
        "hypothesis": (
            "Increasing ancestral denoising from four to 32 steps improves terminated whole-answer correctness."
        ),
        "primary_contrast": "32 minus four denoising steps at native recurrent depth four",
        "matched_controls": (
            "checkpoint, prompt, prefix, no-think mode, first-block length, root seed and initial noise"
        ),
        "scope": "decoder-budget diagnosis; all roots were exposed during the initial teacher screen",
        "training_rows_exported": 0,
        "production_dg_trained": False,
        "student_uplift_measured": False,
        "corpus_policy_promoted": False,
        "overall": _aggregate(pairs),
        "families": {family: _aggregate([pair for pair in pairs if pair["family"] == family])
                     for family in FAMILIES},
        "cost": costs,
        "inputs": {
            "suite_manifest_sha256": file_sha(suite / "manifest.json"),
            "baseline_manifest_sha256": file_sha(baseline / "manifest.json"),
            "baseline_raw_sha256": file_sha(baseline / "raw_teacher.jsonl"),
            "calibration_manifest_sha256": file_sha(calibration / "manifest.json"),
            "calibration_raw_sha256": file_sha(calibration / "raw_teacher.jsonl"),
            "calibration_parity_sha256": file_sha(calibration / "parity.json"),
            "calibration_sampler_sha256": file_sha(calibration / "sampler_check.json"),
            "basil_tokenizer_sha256": file_sha(basil_tokenizer),
        },
        "source_sha256": {name: file_sha(Path(__file__).with_name(name))
                          for name in ("calibration.py", "pipeline.py", "teacher.py", "tasks.py")},
    }
    return {"summary": summary, "pairs": pairs}


def run_calibration(
    suite: Path, baseline: Path, calibration: Path, basil_tokenizer: Path, output: Path
) -> dict[str, Any]:
    if output.exists():
        raise ValueError("output already exists; preserve the previous calibration receipt")
    result = score_calibration(suite, baseline, calibration, basil_tokenizer)
    output.mkdir(parents=True)
    write_json(output / "summary.json", result["summary"])
    write_jsonl(output / "paired_roots.jsonl", result["pairs"])
    return result["summary"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--basil-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = run_calibration(args.suite, args.baseline, args.calibration, args.basil_tokenizer, args.out)
    print(json.dumps({"status": summary["status"], "overall": summary["overall"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
