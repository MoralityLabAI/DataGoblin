"""Reverify Basil receipts and select a train-only corpus under DG token quotas."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .curation import POLICIES, TokenAccountant, curate_candidates
from .tasks import (
    FAMILIES,
    file_sha,
    load_suite,
    parse_answer,
    read_jsonl,
    verify_answer,
    write_json,
    write_jsonl,
)
from .teacher import (
    ANSWER_PREFIX,
    BC01_HASHES,
    BC01_REVISION,
    CONFIG_SHA256,
    HF_REPO,
    HF_REVISION,
    TOKENIZER_SHA256,
    UPSTREAM_HASHES,
    UPSTREAM_REVISION,
    WEIGHTS_SHA256,
    completion_metadata,
    stable_root_seed,
)


def _validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate the checkpoint, implementation and fixed collection protocol."""
    expected = {
        "experiment_id": "BASIL-DG-01-CPU-TEACHER",
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "checkpoint_sha256": {
            "model.safetensors": WEIGHTS_SHA256,
            "config.json": CONFIG_SHA256,
            "tokenizer/tokenizer.json": TOKENIZER_SHA256,
        },
        "upstream_revision": UPSTREAM_REVISION,
        "native_source_sha256": UPSTREAM_HASHES,
        "bc01_revision": BC01_REVISION,
        "bc01_source_sha256": BC01_HASHES,
        "collector_sha256": file_sha(Path(__file__).with_name("teacher.py")),
        "native_loop_count": 4,
        "steps_per_block": 4,
        "block_size": 32,
        "generation_blocks": 1,
        "fixed_answer_prefix": ANSWER_PREFIX,
        "think": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "greedy_final": True,
        "gold_tokens_supplied": 0,
        "device": "cpu",
        "dtype": "bfloat16",
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"teacher manifest differs from pinned {key}")
    if sorted(manifest.get("loops", [])) != [1, 4]:
        raise ValueError("teacher manifest has an unregistered recurrence schedule")


def _basil_decoder(path: Path) -> Callable[[list[int]], str]:
    """Load the exact local Basil tokenizer for independent text reconstruction."""
    if file_sha(path) != TOKENIZER_SHA256:
        raise ValueError("Basil decoder tokenizer SHA mismatch")
    import tokenizers

    tokenizer = tokenizers.Tokenizer.from_file(str(path))
    return lambda ids: tokenizer.decode(ids, skip_special_tokens=False)


def _validate_token_receipt(row: dict[str, Any], decode: Callable[[list[int]], str]) -> None:
    """Rebuild stopping and text from saved sampled IDs before answer scoring.

    This checks receipt consistency. Checkpoint authentication remains supplied
    by the hash-locked, observed collection process and its manifest.
    """
    def block(value: Any, label: str) -> list[int]:
        if (not isinstance(value, list) or len(value) != 32
                or any(isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < 65536
                       for token in value)):
            raise ValueError(f"invalid 32-token block for {label}")
        return value

    ids = block(row.get("token_ids"), "final output")
    initial = block(row.get("initial_token_ids"), "initial noise")
    noise_sha = hashlib.sha256(json.dumps(initial).encode()).hexdigest()
    if row.get("initial_noise_sha256") != noise_sha:
        raise ValueError("initial noise hash differs from saved token IDs")
    stopping = completion_metadata(ids, {0, 3}, 1)
    for key, value in stopping.items():
        if row.get(key) != value:
            raise ValueError(f"teacher stopping metadata differs from sampled tokens: {key}")
    completion = decode(stopping["completion_token_ids"])
    if row.get("completion_text") != completion:
        raise ValueError("teacher completion text differs from sampled token IDs")
    if row.get("raw_block_text") != decode(ids):
        raise ValueError("teacher raw block text differs from sampled token IDs")
    if row.get("answer_prefix") != ANSWER_PREFIX or row.get("response_text") != ANSWER_PREFIX + completion:
        raise ValueError("teacher response prefix or text differs from the registered format")
    steps = row.get("step_records")
    if not isinstance(steps, list) or len(steps) != 4:
        raise ValueError("teacher receipt requires all four denoising records")
    preceding = initial
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or step.get("step") != index:
            raise ValueError("teacher denoising steps are incomplete or out of order")
        if block(step.get("input_token_ids"), "denoising input") != preceding:
            raise ValueError("teacher denoising trajectory has a discontinuous input")
        predicted = block(step.get("predicted_x0_token_ids"), "denoising prediction")
        output = block(step.get("output_token_ids"), "denoising output")
        predicted_stopping = completion_metadata(predicted, {0, 3}, 1)
        if step.get("predicted_stop_seen") is not predicted_stopping["stop_seen"]:
            raise ValueError("teacher predicted stopping flag differs from token IDs")
        if step.get("predicted_completion_text") != decode(predicted_stopping["completion_token_ids"]):
            raise ValueError("teacher predicted completion differs from token IDs")
        if step.get("coda_keep") != 7 or step.get("loophole_source_stage") != 7:
            raise ValueError("teacher denoising record has an unregistered coda/feedback boundary")
        if step.get("core_seed") != (row["seed"] + 2 + 2 * index) % (2**63 - 1):
            raise ValueError("teacher denoising core seed mismatch")
        posterior_seed = None if index == 3 else (row["seed"] + 3 + 2 * index) % (2**63 - 1)
        if step.get("posterior_seed") != posterior_seed:
            raise ValueError("teacher posterior seed mismatch")
        expected_draw = "greedy_final" if index == 3 else "official_uniform_posterior"
        if step.get("draw") != expected_draw:
            raise ValueError("teacher denoising draw differs from registered sampler")
        if index == 3 and predicted != output:
            raise ValueError("final greedy draw differs from its prediction")
        preceding = output
    if preceding != ids:
        raise ValueError("teacher final block differs from its denoising trajectory")


def _score_row(row: dict[str, Any], case: dict[str, Any], base_seed: int) -> dict[str, Any]:
    for key in ("root_id", "family", "split", "prompt", "depth"):
        if row.get(key) != case[key]:
            raise ValueError(f"teacher request does not match frozen {key}")
    if row.get("model_id") != HF_REPO or row.get("model_revision") != HF_REVISION:
        raise ValueError("unregistered teacher model or revision")
    if row.get("loops") not in (1, 4) or row.get("steps") != 4:
        raise ValueError("unregistered teacher schedule")
    if row.get("seed") != stable_root_seed(row["root_id"], base_seed):
        raise ValueError("teacher root seed mismatch")
    if not isinstance(row.get("stop_seen"), bool) or not isinstance(row.get("truncated"), bool):
        raise ValueError("missing termination metadata")
    confidence = row.get("first_answer_token_confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("missing measured confidence")
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("invalid measured confidence")
    text = row.get("completion_text")
    if not isinstance(text, str):
        raise ValueError("missing complete teacher output")
    parsed = parse_answer(text)
    correct_value = verify_answer(case["family"], case["spec"], text)
    terminated = row["stop_seen"] and not row["truncated"]
    accepted = bool(terminated and correct_value)
    reason = "accepted" if accepted else (
        "generation_cap" if not terminated else "answer_format" if parsed is None else "wrong_answer"
    )
    return {"root_id": row["root_id"], "family": row["family"], "split": row["split"],
            "loops": row["loops"], "parsed_answer": parsed, "expected_answer": int(case["answer_text"]),
            "terminated": terminated, "well_formed": parsed is not None,
            "correct_value": correct_value, "accepted": accepted, "reason": reason,
            "elapsed_seconds": row["elapsed_seconds"], "confidence": confidence}


def score_teacher(suite: Path, teacher: Path, basil_tokenizer: Path) -> dict[str, Any]:
    """Check provenance before evaluating every frozen root/depth observation."""
    suite_manifest, cases = load_suite(suite)
    manifest = json.loads((teacher / "manifest.json").read_text())
    _validate_manifest(manifest)
    decode = _basil_decoder(basil_tokenizer)
    runtime = json.loads((teacher / "runtime.json").read_text())
    parity = json.loads((teacher / "parity.json").read_text())
    sampler = json.loads((teacher / "sampler_check.json").read_text())
    if runtime.get("finished") is not True:
        raise ValueError("teacher run is incomplete")
    if parity.get("bc01.native_match") is not True or sampler.get("passed") is not True:
        raise ValueError("teacher native parity or sampler check failed")
    sampler_provenance = sampler.get("sampler_provenance", {})
    if (sampler_provenance.get("source_sha256") != UPSTREAM_HASHES["samplers.py"]
            or sampler_provenance.get("upstream_revision") != UPSTREAM_REVISION):
        raise ValueError("teacher sampler check does not identify the pinned implementation")
    if manifest["public_input_sha256"] != suite_manifest["files"]["teacher_requests.jsonl"]:
        raise ValueError("teacher public inputs do not match frozen suite")
    requests = read_jsonl(suite / "teacher_requests.jsonl")
    expected_roots = {row["root_id"] for row in requests}
    if set(manifest["selected_root_ids"]) != expected_roots:
        raise ValueError("teacher root slice differs from registration")
    raw = read_jsonl(teacher / "raw_teacher.jsonl")
    if len(raw) != runtime["collected_rows"] or len(raw) != 2 * len(expected_roots):
        raise ValueError("teacher receipt count mismatch")
    paired: dict[str, dict[int, tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(dict)
    scored = []
    for row in raw:
        root = row.get("root_id")
        if root not in expected_roots:
            raise ValueError("unregistered teacher root")
        _validate_token_receipt(row, decode)
        score = _score_row(row, cases[root], manifest["base_seed"])
        if row["loops"] in paired[root]:
            raise ValueError("duplicate teacher root/depth observation")
        paired[root][row["loops"]] = row, score
        scored.append(score)

    raw_sha = file_sha(teacher / "raw_teacher.jsonl")
    candidates = []
    pairs = []
    for root, observations in sorted(paired.items()):
        if set(observations) != {1, 4}:
            raise ValueError("missing paired depth observation")
        low, low_score = observations[1]
        high, high_score = observations[4]
        if low["initial_noise_sha256"] != high["initial_noise_sha256"]:
            raise ValueError("teacher depth arms have unpaired initial noise")
        case = cases[root]
        loop_gain = int(high_score["accepted"]) - int(low_score["accepted"])
        pairs.append({"root_id": root, "family": case["family"], "split": case["split"],
                      "r1_correct": int(low_score["accepted"]), "r4_correct": int(high_score["accepted"]),
                      "r4_minus_r1": loop_gain})
        first_step = high["step_records"][0]
        first_correct = bool(first_step["predicted_stop_seen"] and verify_answer(
            case["family"], case["spec"], first_step["predicted_completion_text"]))
        candidates.append({
            "root_id": root, "split": case["split"], "family": case["family"],
            "family_id": case["family_id"], "depth": case["depth"], "prompt": case["prompt"],
            "answer_text": str(high_score["parsed_answer"]) if high_score["accepted"] else high["completion_text"],
            "verified": high_score["accepted"], "verification_scope": "final_answer_only",
            "reasoning_verified": False, "teacher_kind": "native_basil_cpu",
            "teacher": {"model": HF_REPO, "revision": HF_REVISION, "loops": 4},
            "features": {"confidence": high_score["confidence"], "loop_gain": loop_gain,
                         "revision_gain": int(high_score["accepted"]) - int(first_correct),
                         "geometry_novelty": None},
            "measured_geometry": high["geometry"],
            "source_rights_review_required": True, "training_ready": False,
            "verification_reason": high_score["reason"],
            "teacher_receipt_sha256": raw_sha,
        })

    table = []
    for split in ("train", "dev"):
        for family in FAMILIES:
            for depth in (1, 4):
                rows = [row for row in scored if (row["split"], row["family"], row["loops"]) == (split, family, depth)]
                table.append({"split": split, "family": family, "loops": depth, "attempted": len(rows),
                              "terminated": sum(row["terminated"] for row in rows),
                              "well_formed": sum(row["well_formed"] for row in rows),
                              "accepted": sum(row["accepted"] for row in rows),
                              "reasons": dict(Counter(row["reason"] for row in rows))})
    summary = {
        "status": "TEACHER_PILOT_MEASURED", "evidence_class": "exposed_development",
        "unit": "canonical_problem_root", "n_units": len(paired), "n_cases": len(scored),
        "primary_contrast": "r4 minus r1 full-answer verified correctness",
        "physical_dose": "one versus four recurrent visits; full seven-block coda; paired initial noise",
        "planned_comparisons": 1, "actual_primary_comparisons": 1,
        "descriptive_subgroups": "six families in train and dev",
        "readout_selection_exposure": "development; one checkpoint and one seed per root",
        "matched_sham_floor": None, "causal_controls": "matched noise; native parity; no deletion-matched sham",
        "production_dg_trained": False, "corpus_policy_promoted": False,
        "teacher_cost": runtime, "counts": table,
        "paired_total": {str(delta): sum(row["r4_minus_r1"] == delta for row in pairs) for delta in (-1, 0, 1)},
        "files": {"suite_manifest": file_sha(suite / "manifest.json"),
                  "teacher_manifest": file_sha(teacher / "manifest.json"),
                  "raw_teacher": file_sha(teacher / "raw_teacher.jsonl")},
    }
    return {"summary": summary, "scores": scored, "pairs": pairs, "candidates": candidates,
            "cases": cases}


def run_pipeline(suite: Path, teacher: Path, tokenizer: Path, output: Path, *, basil_tokenizer: Path,
                 budget_tokens: int = 2048,
                 seed: int = 71) -> dict[str, Any]:
    if output.exists():
        raise ValueError("output already exists; preserve the previous immutable receipt")
    result = score_teacher(suite, teacher, basil_tokenizer)
    accountant = TokenAccountant.from_tokenizer_file(tokenizer)
    output.mkdir(parents=True)
    write_json(output / "teacher_summary.json", result["summary"])
    write_jsonl(output / "teacher_scores.jsonl", result["scores"])
    write_jsonl(output / "paired_roots.jsonl", result["pairs"])
    write_jsonl(output / "candidates.jsonl", result["candidates"])
    dev = [row for row in result["cases"].values() if row["split"] == "dev"]
    transfer = [row for row in result["cases"].values() if row["split"] == "transfer"]
    write_jsonl(output / "student_dev.jsonl", dev)
    write_jsonl(output / "student_transfer.jsonl", transfer)

    def reverify(row: dict[str, Any]) -> bool:
        case = result["cases"][row["root_id"]]
        return bool(row["verified"] and row["split"] == case["split"] == "train"
                    and row["prompt"] == case["prompt"]
                    and row["teacher"] == {"model": HF_REPO, "revision": HF_REVISION, "loops": 4}
                    and verify_answer(case["family"], case["spec"], row["answer_text"]))

    selections = {}
    for policy in POLICIES:
        selected = curate_candidates(result["candidates"], policy=policy, budget_tokens=budget_tokens,
                                     accountant=accountant, verifier=reverify, seed=seed)
        files = selected.write(output / policy)
        selections[policy] = {"receipt": selected.receipt, "token_manifest": selected.token_manifest,
                              "files": files}
    overlap = {}
    for left in POLICIES:
        left_ids = {row["root_id"] for row in read_jsonl(output / left / "selected.jsonl")}
        overlap[left] = {}
        for right in POLICIES:
            right_ids = {row["root_id"] for row in read_jsonl(output / right / "selected.jsonl")}
            overlap[left][right] = len(left_ids & right_ids)
    manifest = {
        "experiment_id": "BASIL-DG-01", "status": "PIPELINE_VALIDATED", "evidence_class": "development",
        "requested_nonpadding_tokens_per_policy": budget_tokens, "tokenizer": accountant.metadata,
        "policies": selections, "selected_root_overlap_counts": overlap,
        "teacher_roots": result["summary"]["n_units"],
        "teacher_rows": result["summary"]["n_cases"], "corpus_policy_promoted": False,
        "production_dg_trained": False, "training_ready": False,
        "seed": seed, "source_sha256": {
            name: file_sha(Path(__file__).parent / name)
            for name in ("tasks.py", "teacher.py", "curation.py", "pipeline.py")
        },
        "inputs": {"suite_manifest": file_sha(suite / "manifest.json"),
                   "teacher_manifest": file_sha(teacher / "manifest.json"),
                   "raw_teacher": file_sha(teacher / "raw_teacher.jsonl")},
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--basil-tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args(argv)
    result = run_pipeline(args.suite, args.teacher, args.tokenizer, args.out,
                          basil_tokenizer=args.basil_tokenizer, budget_tokens=args.budget_tokens, seed=args.seed)
    print(json.dumps({"status": result["status"], "teacher_roots": result["teacher_roots"],
                      "policies": list(result["policies"]), "training_ready": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
