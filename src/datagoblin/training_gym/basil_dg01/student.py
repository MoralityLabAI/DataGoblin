"""CPU byte-GRU screen for Basil curation policies.

This is a newly initialized surrogate with its own byte vocabulary. Its results
have no production DataGoblin scale-transfer or tokenizer-equivalence claim.
Every optimizer step consumes the same exact count of nonpadding next-token
positions from complete examples. Answer bytes and EOS carry the loss; prompt
positions and padding never do. Repetition is measured explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import resource
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "datagoblin.basil_dg01.cpu_student.v1"
TOKENIZER = "utf8_bytes_plus_bos_eos_pad_v1"
BOS, EOS, PAD, VOCAB_SIZE = 256, 257, 258, 259
ANSWER_PATTERN = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _prompt_key(prompt: str) -> str:
    return " ".join(prompt.split()).casefold()


@dataclass(frozen=True)
class Example:
    root_id: str
    family: str
    prompt: str
    answer_text: str
    split: str
    prefix: tuple[int, ...]
    inputs: tuple[int, ...]
    targets: tuple[int, ...]
    loss_mask: tuple[bool, ...]

    @property
    def nonpadding_tokens(self) -> int:
        return len(self.inputs)

    @property
    def supervised_tokens(self) -> int:
        return sum(self.loss_mask)


def encode_example(row: dict[str, Any], *, max_positions: int = 4096) -> Example:
    """Encode one full scalar-answer example; never shorten its prompt or target."""
    for key in ("root_id", "family", "prompt", "answer_text", "split"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"student row needs a nonempty string {key}")
    answer = row["answer_text"]
    if not ANSWER_PATTERN.fullmatch(answer) or answer == "-0":
        raise ValueError("student answer_text must be one canonical integer")
    prefix = (BOS, *f"Question: {row['prompt']}\nAnswer: ".encode())
    answer_ids = tuple(answer.encode("ascii"))
    full = (*prefix, *answer_ids, EOS)
    inputs, targets = full[:-1], full[1:]
    if len(inputs) > max_positions:
        raise ValueError("complete student example exceeds max_positions")
    mask = tuple(index >= len(prefix) - 1 for index in range(len(inputs)))
    return Example(row["root_id"], row["family"], row["prompt"], answer, row["split"],
                   prefix, inputs, targets, mask)


def validate_custody(
    arms: dict[str, list[dict[str, Any]]], dev_rows: list[dict[str, Any]],
) -> tuple[dict[str, list[Example]], list[Example]]:
    """Reject root and normalized-prompt reuse across every train/dev boundary."""
    if not arms or not dev_rows:
        raise ValueError("student tournament requires training arms and development rows")
    if any(not isinstance(name, str) or not name for name in arms):
        raise ValueError("student arm names must be nonempty strings")
    dev = [encode_example(row) for row in dev_rows]
    if any(row.split not in {"dev", "transfer", "extrapolation"} for row in dev):
        raise ValueError("student evaluation rows need a public development split")
    dev_roots = {row.root_id for row in dev}
    dev_prompts = {_prompt_key(row.prompt) for row in dev}
    if len(dev_roots) != len(dev) or len(dev_prompts) != len(dev):
        raise ValueError("duplicate development roots or prompts")
    encoded: dict[str, list[Example]] = {}
    all_train_roots: dict[str, tuple[str, str]] = {}
    for name, rows in sorted(arms.items()):
        if not rows:
            raise ValueError(f"empty student arm: {name}")
        samples = [encode_example(row) for row in rows]
        if any(row.split != "train" for row in samples):
            raise ValueError(f"non-train row in student arm: {name}")
        roots = {row.root_id for row in samples}
        prompts = {_prompt_key(row.prompt) for row in samples}
        if len(roots) != len(samples) or len(prompts) != len(samples):
            raise ValueError(f"duplicate roots or normalized prompts in arm: {name}")
        if roots & dev_roots or prompts & dev_prompts:
            raise ValueError(f"student train/dev root or prompt leakage: {name}")
        for row in samples:
            identity = (_prompt_key(row.prompt), row.answer_text)
            if row.root_id in all_train_roots and all_train_roots[row.root_id] != identity:
                raise ValueError("one training root has conflicting content across arms")
            all_train_roots[row.root_id] = identity
        encoded[name] = samples
    return encoded, dev


def reachable_budget(lengths: list[int], budget: int) -> bytearray:
    """Unbounded coin reachability for whole-example token lengths."""
    if not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= 65536:
        raise ValueError("tokens_per_step must be an integer between 1 and 65536")
    if not lengths or any(not isinstance(x, int) or x <= 0 for x in lengths):
        raise ValueError("positive complete-example lengths are required")
    lengths = sorted(set(lengths))
    reachable = bytearray(budget + 1)
    reachable[0] = 1
    for total in range(1, budget + 1):
        reachable[total] = any(length <= total and reachable[total - length] for length in lengths)
    if not reachable[budget]:
        raise ValueError(f"cannot fill exact token budget {budget} with complete examples")
    return reachable


def sample_exact_batch(
    examples: list[Example], budget: int, reachable: bytearray, rng: random.Random,
) -> list[Example]:
    """Sample uniformly among rows that leave a reachable remaining budget."""
    if len(reachable) != budget + 1 or not reachable[budget]:
        raise ValueError("wrong reachability table for the batch budget")
    remaining, batch = budget, []
    while remaining:
        choices = [row for row in examples if row.nonpadding_tokens <= remaining
                   and reachable[remaining - row.nonpadding_tokens]]
        if not choices:
            raise ValueError("budget table does not match the supplied examples")
        row = choices[rng.randrange(len(choices))]
        batch.append(row)
        remaining -= row.nonpadding_tokens
    return batch


def _build_model(torch: Any, embedding_dim: int, hidden_size: int) -> Any:
    class ByteGRU(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(VOCAB_SIZE, embedding_dim, padding_idx=PAD)
            self.gru = torch.nn.GRU(embedding_dim, hidden_size, batch_first=True)
            self.head = torch.nn.Linear(hidden_size, VOCAB_SIZE)

        def forward(self, tokens: Any, lengths: Any) -> Any:
            packed = torch.nn.utils.rnn.pack_padded_sequence(
                self.embedding(tokens), lengths.cpu(), batch_first=True, enforce_sorted=False,
            )
            states, hidden = self.gru(packed)
            states, _ = torch.nn.utils.rnn.pad_packed_sequence(
                states, batch_first=True, total_length=tokens.shape[1],
            )
            return self.head(states), hidden

    return ByteGRU()


def _batch_tensors(torch: Any, rows: list[Example]) -> tuple[Any, Any, Any, Any]:
    size = max(row.nonpadding_tokens for row in rows)
    inputs = torch.full((len(rows), size), PAD, dtype=torch.long)
    targets = torch.full_like(inputs, PAD)
    masks = torch.zeros_like(inputs, dtype=torch.bool)
    lengths = torch.tensor([row.nonpadding_tokens for row in rows], dtype=torch.long)
    for index, row in enumerate(rows):
        count = row.nonpadding_tokens
        inputs[index, :count] = torch.tensor(row.inputs, dtype=torch.long)
        targets[index, :count] = torch.tensor(row.targets, dtype=torch.long)
        masks[index, :count] = torch.tensor(row.loss_mask, dtype=torch.bool)
    return inputs, targets, masks, lengths


def _state_hash(model: Any) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def label_prior_baselines(examples: list[Example], dev: list[Example]) -> dict[str, Any]:
    """Expose success obtainable from training-label frequencies alone."""
    def mode(rows: list[Example]) -> str:
        counts = Counter(row.answer_text for row in rows)
        return min(counts, key=lambda answer: (-counts[answer], int(answer)))

    global_answer = mode(examples)
    family_answers = {family: mode([row for row in examples if row.family == family])
                      for family in sorted({row.family for row in examples})}
    fixed_correct = sum(row.answer_text == global_answer for row in dev)
    family_correct = sum(row.answer_text == family_answers.get(row.family, global_answer) for row in dev)
    return {
        "global_mode": {"answer": global_answer, "correct": fixed_correct,
                        "roots": len(dev), "accuracy": fixed_correct / len(dev)},
        "family_mode": {"answers": family_answers, "fallback": global_answer,
                        "correct": family_correct, "roots": len(dev), "accuracy": family_correct / len(dev)},
        "scope": "training-label priors; family comparator receives generator family metadata",
    }


def _evaluate(torch: Any, model: Any, rows: list[Example], *, max_answer_bytes: int = 16) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            inputs, targets, mask, lengths = _batch_tensors(torch, batch)
            logits, _ = model(inputs, lengths)
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none",
            ).reshape(targets.shape)
            token_nll = (losses * mask).sum(1)
            prefix_lengths = torch.tensor([len(row.prefix) for row in batch], dtype=torch.long)
            prefix_tokens = torch.full((len(batch), int(prefix_lengths.max())), PAD, dtype=torch.long)
            for index, row in enumerate(batch):
                prefix_tokens[index, :len(row.prefix)] = torch.tensor(row.prefix, dtype=torch.long)
            _, hidden = model(prefix_tokens, prefix_lengths)
            predicted: list[list[int]] = [[] for _ in batch]
            done = [False] * len(batch)
            for _ in range(max_answer_bytes + 1):
                next_ids = model.head(hidden[-1]).argmax(-1)
                for index, value in enumerate(next_ids.tolist()):
                    if not done[index]:
                        predicted[index].append(value)
                        done[index] = value == EOS
                if all(done):
                    break
                _, hidden = model.gru(model.embedding(next_ids).unsqueeze(1), hidden)
            for index, row in enumerate(batch):
                ids = predicted[index]
                stop_seen = bool(ids and ids[-1] == EOS)
                answer_ids = ids[:-1] if stop_seen else ids
                valid_bytes = all(0 <= token <= 255 for token in answer_ids)
                output = bytes(answer_ids).decode("utf-8", errors="replace") if valid_bytes else None
                cases.append({
                    "root_id": row.root_id, "family": row.family, "split": row.split,
                    "gold_answer": row.answer_text, "prediction": output, "token_ids": ids,
                    "stop_seen": stop_seen, "valid_bytes": valid_bytes,
                    "correct": stop_seen and valid_bytes and output == row.answer_text,
                    "target_nll_sum": float(token_nll[index]),
                    "supervised_tokens": row.supervised_tokens,
                })
    families: dict[str, dict[str, Any]] = {}
    for family in sorted({row.family for row in rows}):
        group = [case for case in cases if case["family"] == family]
        families[family] = {"correct": sum(case["correct"] for case in group), "roots": len(group)}
        families[family]["accuracy"] = families[family]["correct"] / len(group)
    return {
        "roots": len(cases), "correct": sum(case["correct"] for case in cases),
        "accuracy": sum(case["correct"] for case in cases) / len(cases),
        "family_macro_accuracy": sum(row["accuracy"] for row in families.values()) / len(families),
        "target_nll": sum(case["target_nll_sum"] for case in cases)
                      / sum(case["supervised_tokens"] for case in cases),
        "families": families, "cases": cases,
    }


def run_tournament(
    arms: dict[str, list[dict[str, Any]]],
    dev_rows: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = (17, 29, 43),
    steps: int = 100,
    tokens_per_step: int = 2048,
    embedding_dim: int = 32,
    hidden_size: int = 64,
    threads: int = 2,
    learning_rate: float = 0.003,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train each arm under a shared exact exposure budget and matched seed."""
    encoded, dev = validate_custody(arms, dev_rows)
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)):
        raise ValueError("distinct integer student seeds are required")
    if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 5000:
        raise ValueError("student steps must be in 1..5000")
    if not 1 <= threads <= 2:
        raise ValueError("CPU micro-student threads must be in 1..2")
    if not 4 <= embedding_dim <= 128 or not 8 <= hidden_size <= 256:
        raise ValueError("student dimensions exceed the bounded micro-student range")
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 0.1:
        raise ValueError("invalid learning rate")
    reachability = {
        name: reachable_budget([row.nonpadding_tokens for row in examples], tokens_per_step)
        for name, examples in encoded.items()
    }
    label_priors = {name: label_prior_baselines(examples, dev) for name, examples in encoded.items()}
    # Torch is optional for all generation/verification/curation tooling.
    import torch

    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    started = time.monotonic()
    runs: list[dict[str, Any]] = []
    baselines: list[dict[str, Any]] = []
    parameter_count = None
    try:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                torch.manual_seed(seed)
                baseline_model = _build_model(torch, embedding_dim, hidden_size)
                parameter_count = sum(parameter.numel() for parameter in baseline_model.parameters())
                initial_state = {key: value.clone() for key, value in baseline_model.state_dict().items()}
                initial_hash = _state_hash(baseline_model)
                baselines.append({"seed": seed, "weight_sha256": initial_hash,
                                  "evaluation": _evaluate(torch, baseline_model, dev)})
                del baseline_model
                for name, examples in encoded.items():
                    torch.manual_seed(seed)
                    model = _build_model(torch, embedding_dim, hidden_size)
                    model.load_state_dict(initial_state, strict=True)
                    assert _state_hash(model) == initial_hash
                    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
                    rng = random.Random(seed + 901_003)
                    counts: Counter[str] = Counter()
                    supervised, padding, loss_sum = 0, 0, 0.0
                    schedule_hash = hashlib.sha256()
                    fit_started = time.monotonic()
                    model.train()
                    for _ in range(steps):
                        batch = sample_exact_batch(examples, tokens_per_step, reachability[name], rng)
                        inputs, targets, mask, lengths = _batch_tensors(torch, batch)
                        assert int(lengths.sum()) == tokens_per_step
                        target_count = int(mask.sum())
                        optimizer.zero_grad(set_to_none=True)
                        logits, _ = model(inputs, lengths)
                        loss = torch.nn.functional.cross_entropy(logits[mask], targets[mask])
                        if not torch.isfinite(loss):
                            raise RuntimeError("nonfinite CPU student loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        counts.update(row.root_id for row in batch)
                        supervised += target_count
                        padding += inputs.numel() - tokens_per_step
                        loss_sum += float(loss.detach()) * target_count
                        schedule_hash.update(_canonical([row.root_id for row in batch]).encode())
                    fit_seconds = time.monotonic() - fit_started
                    evaluation = _evaluate(torch, model, dev)
                    baseline = baselines[-1]["evaluation"]
                    runs.append({
                        "arm": name, "seed": seed, "initial_weight_sha256": initial_hash,
                        "final_weight_sha256": _state_hash(model),
                        "train_roots_available": len(examples), "train_roots_seen": len(counts),
                        "unique_input_positions_available": sum(row.nonpadding_tokens for row in examples),
                        "processed_nonpadding_positions": steps * tokens_per_step,
                        "processed_supervised_positions": supervised, "padding_positions": padding,
                        "optimizer_steps": steps, "example_presentations": sum(counts.values()),
                        "root_presentations": dict(sorted(counts.items())),
                        "presentation_schedule_sha256": schedule_hash.hexdigest(),
                        "training_target_nll": loss_sum / supervised, "fit_wall_seconds": fit_seconds,
                        "evaluation": evaluation,
                        "accuracy_gain_from_initialization": evaluation["accuracy"] - baseline["accuracy"],
                        "accuracy_minus_family_label_prior": evaluation["accuracy"]
                                                             - label_priors[name]["family_mode"]["accuracy"],
                        "target_nll_change_from_initialization": evaluation["target_nll"] - baseline["target_nll"],
                    })
                    if progress is not None:
                        progress({"event": "student_arm_completed", "arm": name, "seed": seed,
                                  "accuracy": evaluation["accuracy"], "target_nll": evaluation["target_nll"],
                                  "fit_wall_seconds": fit_seconds})
                    del optimizer, model
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic)
    aggregates: dict[str, Any] = {}
    for name in encoded:
        group = [run for run in runs if run["arm"] == name]
        aggregates[name] = {
            "seeds": len(group),
            "mean_accuracy": sum(run["evaluation"]["accuracy"] for run in group) / len(group),
            "mean_family_macro_accuracy": sum(run["evaluation"]["family_macro_accuracy"] for run in group)
                                          / len(group),
            "mean_target_nll": sum(run["evaluation"]["target_nll"] for run in group) / len(group),
            "accuracy_by_seed": {str(run["seed"]): run["evaluation"]["accuracy"] for run in group},
        }
    return {
        "schema": SCHEMA, "status": "CPU_SURROGATE_MEASURED", "production_policy_promoted": False,
        "student": {"architecture": "one-layer causal GRU", "parameters": parameter_count,
                    "embedding_dim": embedding_dim, "hidden_size": hidden_size,
                    "tokenizer": TOKENIZER, "vocab_size": VOCAB_SIZE, "device": "cpu", "dtype": "float32",
                    "production_dg_checkpoint": None, "production_dg_tokenizer_used_for_training": False},
        "budget": {"optimizer_steps": steps, "tokens_per_step": tokens_per_step,
                   "processed_nonpadding_positions_per_run": steps * tokens_per_step,
                   "equality": "exact across every arm and seed; complete examples sampled with replacement",
                   "supervised_positions": "measured separately; answer lengths and EOS determine this count",
                   "unique_corpus_tokens": "determined by the upstream selector; distinct from repeated exposures"},
        "optimizer": {"name": "AdamW", "learning_rate": learning_rate, "weight_decay": 0.01,
                      "clip_gradient_l2": 1.0},
        "seed_schedule": list(seeds), "threads": threads, "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "student_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {"arms": {name: _digest(rows) for name, rows in sorted(arms.items())},
                   "development": _digest(dev_rows)},
        "custody": {"train_dev_root_overlap": 0, "train_dev_normalized_prompt_overlap": 0,
                    "evaluation_scope": "public development roots; no confirmation inference",
                    "independent_training_seeds": len(seeds), "evaluation_roots": len(dev)},
        "baseline": baselines, "label_prior_baselines": label_priors, "runs": runs, "aggregates": aggregates,
        "wall_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "evidence_scope": "newly initialized byte-language-model development screen",
        "scale_transfer_measured": False,
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("student input must contain JSON objects")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", required=True, help="NAME=JSONL entries")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--tokens-per-step", type=int, default=2048)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    args = parser.parse_args(argv)
    arms, paths = {}, {}
    for specification in args.arms:
        name, separator, path_string = specification.partition("=")
        if not separator or not name or name in arms:
            parser.error("each --arms entry needs a unique NAME=JSONL")
        path = Path(path_string)
        arms[name] = _read_rows(path)
        paths[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    dev_rows = _read_rows(args.dev)
    args.out.mkdir(parents=True, exist_ok=False)
    registration = {
        "schema": SCHEMA, "arms": paths,
        "dev": {"path": str(args.dev), "sha256": hashlib.sha256(args.dev.read_bytes()).hexdigest()},
        "steps": args.steps, "tokens_per_step": args.tokens_per_step, "seeds": args.seeds,
        "embedding_dim": args.embedding_dim, "hidden_size": args.hidden_size,
        "threads": args.threads, "learning_rate": args.learning_rate,
        "scope": "CPU surrogate development comparison", "confirmation": False,
    }
    (args.out / "registration.json").write_text(json.dumps(registration, indent=2, sort_keys=True) + "\n")
    try:
        result = run_tournament(
            arms, dev_rows, seeds=tuple(args.seeds), steps=args.steps, tokens_per_step=args.tokens_per_step,
            embedding_dim=args.embedding_dim, hidden_size=args.hidden_size, threads=args.threads,
            learning_rate=args.learning_rate,
            progress=lambda event: print(json.dumps(event, sort_keys=True), file=sys.stderr, flush=True),
        )
    except Exception as error:
        (args.out / "failure.json").write_text(json.dumps({"error": type(error).__name__, "detail": str(error)}) + "\n")
        raise
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "student": result["student"],
                      "aggregates": result["aggregates"], "budget": result["budget"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
