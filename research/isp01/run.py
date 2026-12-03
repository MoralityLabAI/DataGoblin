"""Replay the ISP-01 public development campaign and write auditable artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from research.isp01.shift_gym import (
    Task,
    dyadic_spectral_fixture,
    exact_oracle,
    exact_proposal,
    numerical_diagnostics,
    numerical_proposal,
    public_tasks,
    verify_proposal,
)

ROOT = Path(__file__).resolve().parents[2]


def source_hash() -> str:
    digest = hashlib.sha256()
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths += sorted((Path(__file__).parent / "lean").glob("*.lean"))
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def export_task(task: Task) -> dict[str, Any]:
    if task.split != "train":
        raise ValueError("training export accepts train roots only")
    gold = exact_oracle(task)
    proposal = exact_proposal(task)
    verification = verify_proposal(task, proposal)
    if not verification["accepted"]:
        raise AssertionError(f"analytic proposal failed verification: {task.task_id}")
    return {
        "id": hashlib.sha256(task.task_id.encode()).hexdigest()[:24],
        "root_id": hashlib.sha256(task.root_id.encode()).hexdigest()[:24],
        "split": "train",
        "record_type": "verifier_generated_finite_task",
        "source_kind": "original_synthetic",
        "prompt": {
            "operator": "T e_i = 2^(-a_i) e_(i+1); a_i=null means zero",
            "edge_exponents": task.edge_exponents,
            "source_index": task.source,
            "target_index": task.target,
            "degree_limit": task.degree_limit,
            "coefficient_bound_log2": task.coefficient_bits,
            "question": "Give the feasible polynomial, or classify the exact obstruction.",
            "status_priority": ["unreachable", "degree_limited", "coefficient_limited", "reachable"],
        },
        "answer": proposal,
        "verification": verification,
        "minimal_degree": gold["minimal_degree"],
        "required_coefficient_log2": gold["coefficient_log2"],
        "evaluation_custody": "public_training_root",
        "model_generated": False,
        "model_input_field": "prompt",
    }


def campaign(tasks: list[Task]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    totals: dict[str, Counter] = defaultdict(Counter)
    by_split: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    methods = {
        "eigenvalue_only_unreachable": lambda _task: {"status": "unreachable", "coefficients": {}},
        "raw_fp32_svd": lambda task: numerical_proposal(task, np.float32),
        "raw_fp64_svd": lambda task: numerical_proposal(task, np.float64),
        "rescaled_fp32_integer_exponents": lambda task: numerical_proposal(task, np.float32, rescale=True),
        "rescaled_fp64_integer_exponents": lambda task: numerical_proposal(task, np.float64, rescale=True),
        "exact_rational_analytic": exact_proposal,
    }
    for task in tasks:
        gold = exact_oracle(task)
        results = {}
        for name, method in methods.items():
            proposal = method(task)
            verification = verify_proposal(task, proposal)
            accepted = verification["accepted"]
            false_reach = proposal["status"] == "reachable" and not accepted
            totals[name].update(total=1, accepted=int(accepted), false_reach=int(false_reach))
            by_split[task.split][name].update(total=1, accepted=int(accepted), false_reach=int(false_reach))
            results[name] = {"proposal": proposal, "verification": verification}
        rows.append(
            {
                "task": task.to_json(),
                "gold": gold,
                "numerics": [numerical_diagnostics(task, np.float32), numerical_diagnostics(task, np.float64)],
                "methods": results,
            }
        )
    summary = {
        "tasks": len(tasks),
        "roots": len({task.root_id for task in tasks}),
        "splits": dict(Counter(task.split for task in tasks)),
        "gold_statuses": dict(Counter(row["gold"]["status"] for row in rows)),
        "methods": {name: dict(counts) for name, counts in totals.items()},
        "by_split": {
            split: {name: dict(counts) for name, counts in methods.items()} for split, methods in by_split.items()
        },
        "paired_spectrum_test": {
            "pairs": len(tasks) // 5,
            "same_characteristic_polynomial": "z^dimension",
            "pair_types": ["open", "broken_bridge"],
            "eigenvalue_only_max_balanced_accuracy": 0.5,
            "reason": "Both members have identical exact spectra and opposite algebraic reachability labels.",
        },
    }
    if totals["exact_rational_analytic"]["accepted"] != len(tasks):
        raise AssertionError("exact analytic baseline failed independent replay")
    return rows, summary


def render_figure(rows: list[dict[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [
        row for row in rows if row["task"]["root_id"].startswith("n16-b4-") and row["task"]["task_id"].endswith("-open")
    ]
    exponent = [row["task"]["edge_exponents"][3] for row in selected]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)
    colors = ("#ba5b3f", "#3d6b9e")
    for index, dtype in enumerate(("float32", "float64")):
        axes[0].plot(
            exponent,
            [row["numerics"][index]["raw_rank"] for row in selected],
            "o-",
            label=f"Raw {dtype}",
            color=colors[index],
        )
    axes[0].plot(
        exponent,
        [row["numerics"][1]["rescaled_rank"] for row in selected],
        "s--",
        label="Rescaled FP64",
        color="#33856b",
    )
    axes[0].set(
        xlabel="Weak-edge exponent a (weight = 2^-a)",
        ylabel="Numerical Krylov rank",
        ylim=(0, 18),
        title="Exact rank stays 16",
    )
    axes[0].legend(frameon=False)
    axes[1].plot(exponent, [row["gold"]["coefficient_log2"] for row in selected], "o-", color="#6f5599")
    axes[1].axhline(64, linestyle="--", color="#777777", label="Example coefficient budget: 2^64")
    axes[1].set(
        xlabel="Weak-edge exponent a", ylabel="log2 of required coefficient", title="Target e15 requires degree 15"
    )
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.15)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("ISP-01 | Polynomial reach under shrinking coupling", fontsize=15)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-paper-step", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be new or empty; evaluated records are immutable")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = public_tasks()
    rows, summary = campaign(tasks)
    summary.update(
        {
            "schema": "isp01.campaign.v1",
            "source_sha256": source_hash(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "evaluation_scope": "public_development_fixtures",
            "learned_models_evaluated": 0,
            "training_updates": 0,
            "spectral_counterexample": dyadic_spectral_fixture(),
            "rank_tolerance": "max(K.shape) * eps(dtype) * sigma_max(K)",
            "coefficient_semantics": "max abs(c_k) <= 2^coefficient_bits; exact integer representation",
        }
    )
    if args.with_paper_step:
        from research.isp01.paper_step import run

        summary["paper_step"] = run()
    with (args.output / "cases.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    train = [export_task(task) for task in tasks if task.split == "train"]
    with (args.output / "train_tasks.jsonl").open("w") as stream:
        for row in train:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    summary["exported_train_tasks"] = len(train)
    if args.plot:
        render_figure(rows, args.output / "precision_and_reach.png")
    summary["elapsed_seconds"] = time.perf_counter() - started
    if platform.system() == "Windows":
        summary["peak_rss_mib"] = None
    else:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary["peak_rss_mib"] = rss / (1024 * 1024 if platform.system() == "Darwin" else 1024)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    manifest = []
    for path in sorted(args.output.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            manifest.append(
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    (args.output / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("tasks", "roots", "methods", "exported_train_tasks", "elapsed_seconds", "peak_rss_mib")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
