"""Bounded CPU collection from the pinned Basil checkpoint and BC01 adapter.

This module records model outputs without accepting gold labels.  Environment
verifiers own correctness.  Four recurrent visits are the checkpoint default;
other depths are interventions.  The emitted full completion is the scoring
unit, including termination metadata.  Raw states remain in process memory.

The external BC01 adapter imports the original Basil PyTorch blocks while
excluding its CUDA/Triton engines.  Required files are checked before import;
no upstream source or checkpoint is copied into DataGoblin.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import resource
import sys
import time
from collections.abc import Iterable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

HF_REPO = "Rhine-AI/basil-1b"
HF_REVISION = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
UPSTREAM_REVISION = "e3a743a21e294576e3daacb8799cbf51a4f2185c"
BC01_REVISION = "f3fad716f50d5df43008fc4c159cc02bb05f9c4c"
WEIGHTS_SHA256 = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"
CONFIG_SHA256 = "5092b9e905c428d40bd3decf76ee5f214ee2fab266b2e9613ec82405ad40dacc"
TOKENIZER_SHA256 = "6b8702047c7d9ef85c7f11ab38c6101ca1d696176728af369a30bf0b12af6b99"
BC01_HASHES = {
    "basil_cpu.py": "0c212bcc9efeb5045beb97e42e691d830b9c710324ae004da6fcbae3ce2aad93",
    "rollout.py": "aa15caa90bb0a2a27cc123403a5e96c0f6ad0fc5880f6dfe82d508afb4b85da1",
}
UPSTREAM_HASHES = {
    "model.py": "73f7adaf9df208dece0171b1f5250a338042728716ab523296e675ec01b4acda",
    "dit.py": "5a76dcbf95fda6d1c15f0b9194f3dcdd5263222360f4d4e527ea616bcb6779ba",
    "formatting.py": "27793571cdad2d9cb2351813961a89352730210466764698496e2eda77f55b58",
    "samplers.py": "7f2b9f4662f7c9df6f8d7b46de59828a834797a80feebaed4b02093ccc304a10",
}
ANSWER_PREFIX = "The answer is "
PUBLIC_FIELDS = {"root_id", "split", "family", "prompt", "depth"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def enforce_hashes(folder: Path, expected: dict[str, str]) -> dict[str, str]:
    actual = {}
    for name, wanted in expected.items():
        got = sha256_file(folder / name)
        if got != wanted:
            raise ValueError(f"Pinned file hash mismatch for {name}: {got}; expected {wanted}")
        actual[name] = got
    return actual


def require_external_caps() -> dict[str, int]:
    """Require the operator's process wrapper before any checkpoint import."""
    limits = {
        "address_space_bytes": resource.getrlimit(resource.RLIMIT_AS),
        "cpu_seconds": resource.getrlimit(resource.RLIMIT_CPU),
    }
    if any(soft == resource.RLIM_INFINITY or hard == resource.RLIM_INFINITY
           for soft, hard in limits.values()):
        raise RuntimeError(
            "Basil collection requires finite external memory and CPU hard caps. "
            "Run through the registered CPU recipe or an operator-provided "
            "timeout/prlimit wrapper."
        )
    return {name: int(hard) for name, (_, hard) in limits.items()}


def stable_root_seed(root_id: str, base_seed: int) -> int:
    material = f"basil-dg01/{base_seed}/{root_id}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**63 - 1)


def load_public_rows(
    input_path: Path, *, max_rows: int, split: str | None = None
) -> list[dict[str, Any]]:
    """Accept prompt-only JSONL; gold/spec fields fail before model loading."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    if split not in (None, "train", "dev"):
        raise ValueError("split must be train or dev")
    rows = []
    roots = set()
    for line_number, line in enumerate(input_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != PUBLIC_FIELDS:
            raise ValueError(f"Line {line_number} must contain exactly {sorted(PUBLIC_FIELDS)}")
        if row["split"] not in ("train", "dev"):
            raise ValueError("Teacher collection accepts only train/dev public rows")
        if any(not isinstance(row[key], str) or not row[key].strip()
               for key in ("root_id", "family", "prompt")):
            raise ValueError(f"Invalid public strings on line {line_number}")
        if isinstance(row["depth"], bool) or not isinstance(row["depth"], int) or row["depth"] < 1:
            raise ValueError(f"Invalid depth on line {line_number}")
        if row["root_id"] in roots:
            raise ValueError(f"Duplicate root_id: {row['root_id']}")
        roots.add(row["root_id"])
        if split is None or row["split"] == split:
            rows.append(row)
    selected = rows[:max_rows]
    if not selected:
        raise ValueError("No public roots matched the requested split")
    return selected


def completion_metadata(token_ids: Sequence[int], stop_ids: Iterable[int], pad_id: int) -> dict[str, Any]:
    """Keep every sampled token while identifying the entire delivered answer."""
    stops = set(stop_ids)
    stop = next((i for i, token in enumerate(token_ids) if token in stops), len(token_ids))
    delivered = list(token_ids[:stop])
    return {
        "token_ids": list(token_ids),
        "completion_token_ids": delivered,
        "stop_seen": stop < len(token_ids),
        "stop_token_id": int(token_ids[stop]) if stop < len(token_ids) else None,
        "stop_index": stop if stop < len(token_ids) else None,
        "truncated": stop == len(token_ids),
        "generated_nonpadding_tokens": sum(token != pad_id for token in delivered),
        "sampled_block_tokens": len(token_ids),
    }


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _geometry(trace: Any) -> dict[str, Any]:
    """Descriptive final-step geometry at the first answer position."""
    states = [state[0, 0].detach().float() for state in trace.states]
    norms = [float(state.norm()) for state in states]
    deltas = [float((states[i] - states[i - 1]).norm()) for i in range(1, len(states))]
    cosines = []
    for before, after in pairwise(states):
        denominator = float(before.norm() * after.norm())
        cosines.append(float(before.dot(after)) / denominator if denominator else None)
    return {
        "scope": "last denoising step, first answer token, raw core/coda states",
        "stage_labels": ["last_core"] + [f"coda_{i}" for i in range(1, 8)],
        "state_norms": norms,
        "adjacent_delta_norms": deltas,
        "adjacent_cosines": cosines,
        "interpretation": "observational features; no causal or correctness claim",
    }


def run_teacher(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    checkpoint_dir: str | Path,
    upstream_dir: str | Path,
    bc01_dir: str | Path,
    threads: int = 4,
    max_rows: int = 64,
    loops: Sequence[int] = (1, 4),
    steps: int = 4,
    seed: int = 20261210,
    split: str | None = None,
    max_prompt_tokens: int = 512,
) -> dict[str, Any]:
    """Collect one 32-token block per root/depth under external hard caps.

    The caller scores ``completion_text`` against private fixtures.  All model
    tokens are retained.  ``truncated`` must be handled explicitly by admission
    policy.  A complete scalar may occur without EOS; it remains flagged.
    """
    if threads < 1 or steps < 1 or max_prompt_tokens < 32:
        raise ValueError("threads/steps must be positive; max_prompt_tokens must be at least 32")
    if not loops or len(loops) != len(set(loops)) or any(
        isinstance(depth, bool) or not isinstance(depth, int) or depth not in (1, 2, 3, 4)
        for depth in loops
    ):
        raise ValueError("loops must be unique integers from 1 through 4")
    caps = require_external_caps()
    input_path, output_dir = Path(input_path), Path(output_dir)
    checkpoint_dir, upstream_dir, bc01_dir = map(Path, (checkpoint_dir, upstream_dir, bc01_dir))
    public_rows = load_public_rows(input_path, max_rows=max_rows, split=split)
    source_hashes = enforce_hashes(upstream_dir / "src" / "basil_infer", UPSTREAM_HASHES)
    adapter_hashes = enforce_hashes(bc01_dir, BC01_HASHES)
    checkpoint_hashes = enforce_hashes(checkpoint_dir, {
        "model.safetensors": WEIGHTS_SHA256,
        "config.json": CONFIG_SHA256,
        "tokenizer/tokenizer.json": TOKENIZER_SHA256,
    })
    output_dir.mkdir(parents=True, exist_ok=False)
    begun = time.monotonic()
    import torch

    adapter = _load_module(bc01_dir / "basil_cpu.py", "_bdg01_bc01_cpu")
    sampler = _load_module(bc01_dir / "rollout.py", "_bdg01_bc01_rollout")
    model = adapter.BasilCPU(checkpoint_dir, upstream_dir, threads=threads)
    tokenizer = model.tokenizer
    manifest = {
        "experiment_id": "BASIL-DG-01-CPU-TEACHER",
        "evidence_class": "teacher_development_screen",
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "checkpoint_sha256": checkpoint_hashes,
        "upstream_revision": UPSTREAM_REVISION,
        "native_source_sha256": source_hashes,
        "bc01_revision": BC01_REVISION,
        "bc01_source_sha256": adapter_hashes,
        "collector_sha256": sha256_file(Path(__file__)),
        "public_input_sha256": sha256_file(input_path),
        "selected_root_ids": [row["root_id"] for row in public_rows],
        "independent_unit": "generated problem root",
        "loops": list(loops),
        "native_loop_count": 4,
        "reduced_depth_intervention": [depth for depth in loops if depth != 4],
        "steps_per_block": steps,
        "block_size": model.block_size,
        "generation_blocks": 1,
        "fixed_answer_prefix": ANSWER_PREFIX,
        "think": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "greedy_final": True,
        "base_seed": seed,
        "rng_pairing": "root-indexed initial noise, prefill, core and posterior streams shared across depths",
        "gold_tokens_supplied": 0,
        "device": "cpu",
        "dtype": "bfloat16",
        "threads": threads,
        "parameter_count": model.parameter_count,
        "external_hard_caps": caps,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "full_states_saved": False,
        "scoring": "external environment verifier must score the full completion",
        "licensing": "No license field/file found in pinned upstream/HF metadata; sources and weights remain external.",
    }
    _dump(output_dir / "manifest.json", manifest)
    _dump(output_dir / "public_inputs.json", public_rows)
    _dump(output_dir / "sampler_check.json", sampler.sampler_self_check(upstream_dir))
    prompt_ids_by_root = {}
    for row in public_rows:
        prompt_ids = model.prompt_ids(row["prompt"], answer_prefix=ANSWER_PREFIX)
        if len(prompt_ids) > max_prompt_tokens:
            raise ValueError(f"Prompt {row['root_id']} exceeds max_prompt_tokens={max_prompt_tokens}")
        prompt_ids_by_root[row["root_id"]] = prompt_ids

    first = public_rows[0]
    parity_seed = stable_root_seed(first["root_id"], seed)
    cache = model.prefill(prompt_ids_by_root[first["root_id"]], seed=(parity_seed + 1) % (2**63 - 1), loops=4)
    noise = torch.randint(0, model.vocab_size, (1, model.block_size),
                          generator=torch.Generator(device="cpu").manual_seed(parity_seed))
    with torch.inference_mode():
        parity = model.upstream_trace_parity(
            noise, cache, alpha=0.001, seed=(parity_seed + 2) % (2**63 - 1)
        )
    native_match = all(value is True if key.endswith("equal") else value == 0.0
                       for key, value in parity.items())
    _dump(output_dir / "parity.json", {
        "bc01.native_match": native_match, "loops": 4, "details": parity,
        "scope": "fixed-RNG instrumented native CPU forward and coda replay; GPU parity unmeasured",
    })
    if not native_match:
        raise RuntimeError("Pinned BC01 CPU model failed native forward/replay parity")
    del cache, noise
    count = 0
    stopped = 0
    generated_tokens = 0
    total_forward_positions = 0
    all_pairs = True
    with (output_dir / "raw_teacher.jsonl").open("x") as stream, torch.inference_mode():
        for public in public_rows:
            prompt_ids = prompt_ids_by_root[public["root_id"]]
            root_seed = stable_root_seed(public["root_id"], seed)
            first_noise = None
            for depth in loops:
                tick = time.monotonic()
                result = sampler.rollout(
                    model, prompt_ids, seed=root_seed, steps=steps,
                    coda_keep=7, loops=depth, temperature=0.0,
                )
                elapsed = time.monotonic() - tick
                if first_noise is None:
                    first_noise = result.initial_token_ids
                if result.initial_token_ids != first_noise:
                    all_pairs = False
                    raise RuntimeError("Depth arms received different initial token noise")
                stopping = completion_metadata(
                    result.token_ids, [tokenizer.ids["im_end"], tokenizer.ids["eos"]], model.pad_id
                )
                completion = tokenizer.decode(stopping["completion_token_ids"], skip_special_tokens=False)
                logits = model.readout(result.final_trace, stage=7, positions=None).float()
                first_probs = torch.softmax(logits[0, 0], dim=-1)
                confidence = float(first_probs.max())
                if not math.isfinite(confidence):
                    raise RuntimeError("Nonfinite confidence")
                denoising = []
                for record in result.step_records:
                    metadata = completion_metadata(record["predicted_x0_token_ids"],
                                                   [tokenizer.ids["im_end"], tokenizer.ids["eos"]], model.pad_id)
                    denoising.append({
                        **record,
                        "predicted_completion_text": tokenizer.decode(
                            metadata["completion_token_ids"], skip_special_tokens=False
                        ),
                        "predicted_stop_seen": metadata["stop_seen"],
                    })
                physical_positions = (len(prompt_ids) + steps * model.block_size) * (9 + 5 * depth)
                output = {
                    **public,
                    "model_id": HF_REPO,
                    "model_revision": HF_REVISION,
                    "loops": depth,
                    "steps": steps,
                    "seed": root_seed,
                    "native_loop_count": 4,
                    "reduced_depth_intervention": depth != 4,
                    "answer_prefix": ANSWER_PREFIX,
                    "completion_text": completion,
                    "response_text": ANSWER_PREFIX + completion,
                    "raw_block_text": tokenizer.decode(result.token_ids, skip_special_tokens=False),
                    **stopping,
                    "initial_token_ids": result.initial_token_ids,
                    "initial_noise_sha256": hashlib.sha256(json.dumps(result.initial_token_ids).encode()).hexdigest(),
                    "prompt_tokens": len(prompt_ids),
                    "prompt_padding_tokens": prompt_ids.count(model.pad_id),
                    "prompt_nonpadding_tokens": len(prompt_ids) - prompt_ids.count(model.pad_id),
                    "first_answer_token_confidence": confidence,
                    "confidence_definition": (
                        "maximum softmax probability before temperature conversion "
                        "at final denoising step, answer position zero"
                    ),
                    "geometry": _geometry(result.final_trace),
                    "step_records": denoising,
                    "sampler_provenance": result.sampler_provenance,
                    "model_forward_calls": 1 + steps,
                    "executed_layer_token_positions": physical_positions,
                    "cost_scope": (
                        "one clean-prefix forward plus denoising; instrumentation readout, "
                        "parity and loading excluded"
                    ),
                    "elapsed_seconds": elapsed,
                }
                stream.write(json.dumps(output, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                count += 1
                stopped += int(stopping["stop_seen"])
                generated_tokens += stopping["generated_nonpadding_tokens"]
                total_forward_positions += physical_positions
                print(json.dumps({"root_id": public["root_id"], "loops": depth,
                                  "completion_text": completion, "stop_seen": stopping["stop_seen"],
                                  "elapsed_seconds": elapsed}), flush=True)
                del logits, first_probs, result
    runtime = {
        "finished": True,
        "elapsed_seconds": time.monotonic() - begun,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "collected_rows": count,
        "unique_roots": len(public_rows),
        "stop_seen_rows": stopped,
        "truncated_rows": count - stopped,
        "generated_nonpadding_tokens": generated_tokens,
        "executed_layer_token_positions": total_forward_positions,
        "paired_initial_noise": all_pairs,
        "device": "cpu",
    }
    _dump(output_dir / "runtime.json", runtime)
    _dump(output_dir / "summary.json", {**runtime, "correctness": "awaiting independent full-answer scoring"})
    return runtime


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--bc01-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-rows", type=int, default=64)
    parser.add_argument("--loops", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--split", choices=["train", "dev"])
    parser.add_argument("--max-prompt-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    run_teacher(args.input, args.out, checkpoint_dir=args.checkpoint,
                upstream_dir=args.upstream, bc01_dir=args.bc01_dir,
                threads=args.threads, max_rows=args.max_rows, loops=args.loops,
                steps=args.steps, seed=args.seed, split=args.split,
                max_prompt_tokens=args.max_prompt_tokens)


if __name__ == "__main__":
    main()
