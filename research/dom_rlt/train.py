"""Run the registered CPU development comparison on independent paired roots."""

import argparse
import json
import math
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from measure import bpd_projection, branch_read_gradient, evaluate, gradient_prognosis, native
from model import FEEDBACKS, OBJECTIVES, MechanismModel, subset
from verify import PAIR_SHA256, require, verify_corpus
from worlds import bind, create_suite, family, from_archive

HERE = Path(__file__).resolve().parent


def structures(entries):
    return tuple(tuple(tuple(cycle) for cycle in worlds) for worlds in entries)


def group_indices(strata):
    groups = defaultdict(list)
    for i, label in enumerate(strata):
        groups[label].append(i)
    return list(groups.values())


def make_data(config):
    data = {}
    archive = verify_corpus()
    forbidden = {
        "families": {family(row["world"]) for row in archive},
        "roots": {row["root_sha256"] for row in archive},
    }
    for depth in config["depths"]:
        train, labels = from_archive(depth)
        probe_families = structures(config["probe_families"])
        dev_families = structures(config["development_families"])
        probe, probe_roots, probe_id, _ = create_suite(
            config["probe_seed"] + depth, config["probe_roots_per_depth"], depth, probe_families, forbidden,
        )
        dev, dev_roots, dev_id, quotient = create_suite(
            config["development_seed"] + depth, config["development_roots_per_depth"], depth, dev_families, {
                "families": forbidden["families"] | set(probe_families),
                "roots": forbidden["roots"] | probe_roots,
            },
        )
        forbidden["roots"].update(probe_roots | dev_roots)
        data[depth] = train, group_indices(labels), probe, dev, probe_id, dev_id, quotient
    return data


class Curriculum:
    def __init__(self):
        self.log_weights = torch.zeros(3)

    def choose(self, model, train, groups, depth, config, clocks, rng, batch_index, policy):
        cap, size = config["candidates"], config["pair_batch"]
        candidates = rng.sample(range(len(train["start"])), cap)
        trial = subset(train, candidates)
        gradient = branch_read_gradient(model, trial, depth, clocks)
        susceptibility = (gradient[:, 0] - gradient[:, 1]).square().mean(dim=(1, 2)).sqrt()
        with torch.no_grad():
            logits = native(model, trial, depth, clocks)["terminal"]
            targets = trial["nodes"][:, :, -1]
            log_probs = logits.log_softmax(-1)
            item_losses = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean(dim=1)
            signatures = F.one_hot(trial["alternatives"], logits.shape[-1]).float()
            weights = self.log_weights.softmax(0)
            mixture = (signatures * weights[None, None, :, None]).sum(dim=2)
            disagreement = -torch.special.xlogy(mixture, mixture).sum(dim=-1).mean(dim=-1)
            ect_score = disagreement * susceptibility
            predicted_mechanism_fit = log_probs.gather(-1, trial["alternatives"]).mean(dim=1)
        shuffled = rng.sample(candidates, size)
        uniform = [rng.choice(groups[(batch_index * size + j) % len(groups)]) for j in range(size)]
        rankings = {
            "uniform": uniform,
            "random": shuffled,
            "loss": [candidates[i] for i in item_losses.argsort(descending=True, stable=True)[:size].tolist()],
            "ectl": [candidates[i] for i in ect_score.argsort(descending=True, stable=True)[:size].tolist()],
        }
        # Update the mechanism distribution from a common pre-update candidate pool.
        # This tracks the student's relative agreement with each finite hypothesis.
        self.log_weights = 0.9 * self.log_weights + predicted_mechanism_fit.mean(dim=0)
        projection = bpd_projection(model, trial, depth, clocks, config["rank"])
        return rankings[policy], projection


def fit(seed, objective, clocks, policy, data, config):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = MechanismModel(config["width"], config["rank"], config["answer_visits"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.001)
    curricula = {depth: Curriculum() for depth in config["depths"]}
    exposures = Counter()
    arm_index = OBJECTIVES.index(objective)
    mask = torch.zeros(len(OBJECTIVES))
    mask[0] = 1
    if arm_index:
        mask[arm_index] = config["aux_weight"]
    update_seconds = 0
    start = time.perf_counter()
    marks = []
    for step in range(config["steps"] + 1):
        if step in config["checkpoints"]:
            measurements = {}
            for depth, (train, _, probe, dev, *_) in data.items():
                model.eval()
                check = evaluate(model, probe, dev, depth, clocks, seed + depth)
                if step in (0, config["steps"]):
                    candidates = random.Random(seed + depth).sample(range(len(train["start"])), 8)
                    check["bpd_prognosis"] = gradient_prognosis(
                        model, train, dev, candidates, depth, clocks, config["rank"], config["virtual_lr"],
                    )
                measurements[str(depth)] = check
            marks.append({"step": step, "measurements": measurements})
        if step == config["steps"]:
            break
        model.train()
        depth = config["depths"][step % len(config["depths"])]
        train, groups, *_ = data[depth]
        before = time.perf_counter()
        ids, projection = curricula[depth].choose(model, train, groups, depth, config, clocks, rng, step, policy)
        batch = subset(train, ids)
        output = native(model, batch, depth, clocks)
        loss = model.objectives(batch, output, depth, projection) @ mask
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        update_seconds += time.perf_counter() - before
        exposures[depth] += len(ids)
    return {
        "seed": seed, "objective": objective, "transport": clocks[0], "answer": clocks[1], "policy": policy,
        "checkpoints": marks, "train_pair_exposures_by_depth": dict(exposures),
        "resources": {
            "parameters": sum(p.numel() for p in model.parameters()),
            "update_loop_seconds_including_selection": update_seconds,
            "whole_fit_seconds_including_diagnostics": time.perf_counter() - start,
            "optimizer_updates": config["steps"],
            "selector_candidate_presentations": config["steps"] * config["candidates"],
            "paid_calls": 0,
        },
    }


def score(row):
    return row["checkpoints"][-1]["measurements"]["6"]["terminal"]["paired_accuracy"]


def gain_summary(rows, config, selected):
    effects = {}
    for baseline in ("terminal", "exact", "mode", "marginal", "shared"):
        paired = []
        for seed in config["fit_seeds"]:
            by_objective = {r["objective"]: r for r in rows if r["seed"] == seed
                            and r["transport"] == r["answer"] == "direct"
                            and r["policy"] in ("uniform", "ectl")}
            paired.append(score(by_objective[selected]) - score(by_objective[baseline]))
        effects[baseline] = {"paired_seed_differences": paired, "mean": sum(paired) / len(paired)}
    threshold = config["promotion_minimum_pair_accuracy_gain"]
    eligible = all(value["mean"] >= threshold and min(value["paired_seed_differences"]) > 0
                   for value in effects.values())
    return {
        "selected_objective": selected, "paired_development_effects": effects,
        "confirmation_eligible": eligible, "aleph_eligible": False,
    }


def campaign(config, manifest_hash, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    data = make_data(config)
    receipt = {
        "design": config["design"], "manifest_sha256": manifest_hash, "training_corpus_sha256": PAIR_SHA256,
        "platform": platform.platform(), "torch": torch.__version__, "python": platform.python_version(),
        "suite_hashes": {str(depth): {"probe": row[-3], "development": row[-2]} for depth, row in data.items()},
        "predictive_quotients": {str(depth): row[-1] for depth, row in data.items()},
        "fits": [],
    }

    def execute(objective, clocks, policy):
        print(objective, *clocks, policy, flush=True)
        for seed in config["fit_seeds"]:
            result = fit(seed, objective, clocks, policy, data, config)
            receipt["fits"].append(result)
            if not math.isfinite(score(result)):
                raise ValueError("non-finite result")
            (out / "progress.json").write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")

    for objective in OBJECTIVES:
        execute(objective, ("direct", "direct"), "ectl" if objective == "ectl" else "uniform")
    for policy in ("random", "loss"):
        execute("path", ("direct", "direct"), policy)
    finalists = ("path", "bpd", "ectl")
    selected = max(finalists, key=lambda objective: sum(score(r) for r in receipt["fits"]
                                                       if r["objective"] == objective and r["policy"] not in (
                                                           "random", "loss")))
    for objective in ("exact", selected):
        for kind in FEEDBACKS[1:]:
            for clocks in ((kind, "direct"), ("direct", kind)):
                execute(objective, clocks, "ectl" if objective == "ectl" else "uniform")
    receipt["decision"] = gain_summary(receipt["fits"], config, selected)
    receipt["wall_seconds"] = time.perf_counter() - started
    (out / "results.json").write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "development.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, manifest_hash = bind(args.manifest)
    require(config["checkpoints"][0] == 0 and config["checkpoints"][-1] == config["steps"], "invalid checkpoints")
    campaign(config, manifest_hash, args.out)


if __name__ == "__main__":
    main()
