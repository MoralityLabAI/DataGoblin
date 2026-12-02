"""Grade locked courier selections on both pooled and held-out-only observed action sets."""

import json
import os
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import ambiguity_curation, ambiguity_export
from .ambiguity_curation import ABSTAIN, ARMS, SEEDS, group_ledger, sha
from .ambiguity_export import VIEWS, analyze_groups, certify_witness
from .native import canonical, digest
from .split import TOPOLOGIES


def group_counts(groups):
    return {"groups": len(groups), "decisions": sum(len(g["members"]) for g in groups.values()),
            "singletons": sum(len(g["members"]) == 1 for g in groups.values()),
            "ambiguous_groups": sum(not g["common"] for g in groups.values()),
            "ambiguous_decisions": sum(len(g["members"]) for g in groups.values() if not g["common"]),
            "without_disjoint_pair": sum(g["pairless_conflict"] for g in groups.values())}


def grade(prediction, acceptable, shared):
    abstained = prediction == ABSTAIN
    ambiguous = not shared
    return {"decisions": 1, "answered": int(not abstained), "action_correct": int(prediction in acceptable),
            "combined_correct": int((ambiguous and abstained) or prediction in shared),
            "ambiguous": int(ambiguous), "appropriate_abstentions": int(ambiguous and abstained),
            "unnecessary_abstentions": int(not ambiguous and abstained),
            "shared_action_correct": int(prediction in shared)}


def evaluate(run, frames, labels, test_ids, fit_groups, shared_groups, test_groups):
    v = run["view"]
    totals = {mode: {rule: Counter() for rule in ("threshold", "argmax")} for mode in ("combined", "test_only")}
    rare_totals, root_counts = Counter(), defaultdict(Counter)
    rare = {key for key, g in fit_groups.items() if g["common"] and g["roots"] <= 2}
    retained = {frames[k].views[v] for k, _ in run["selection"]}
    for key, (argmax, threshold) in zip(test_ids, run["predictions"], strict=True):
        f = frames[key]
        visible = f.views[v]
        for mode, groups in (("combined", shared_groups), ("test_only", test_groups)):
            shared = groups[visible]["common"]
            for rule, pred in (("threshold", threshold), ("argmax", argmax)):
                measures = grade(pred, labels[key], shared)
                totals[mode][rule].update(measures)
                if (mode, rule) == ("combined", "threshold"):
                    root_counts[f.root].update(measures)
                    if visible in fit_groups and fit_groups[visible]["roots"] <= 2 and shared:
                        rare_totals.update(measures)
    return {"seed": run["seed"], "view": v, "arm": run["arm"], "scores": totals, "by_root": root_counts,
            "rare_heldout": rare_totals, "rare_fit_groups_available": len(rare),
            "rare_fit_groups_retained": len(rare & retained), "selected_abstention_targets":
            sum(list(targets) == [ABSTAIN] for _, targets in run["selection"])}


def contrasts(rows, export):
    metrics = ("combined_correct", "action_correct")
    indexed = {(r["seed"], r["arm"], r["view"]): r["by_root"] for r in rows}
    result = {}
    for view in VIEWS:
        result[view] = {}
        for baseline in ("random", "dedup"):
            rng = np.random.default_rng(2101)
            roots_all, bootstrap = [], np.zeros((10000, len(metrics)))
            for family in TOPOLOGIES:
                roots = sorted(r for r, part in export.partition.items() if part == "test" and
                               export.families[r] == family)
                differences = []
                for root in roots:
                    paired = []
                    for seed in SEEDS:
                        a = indexed[seed, "aware", view][root]
                        b = indexed[seed, baseline, view][root]
                        if a["decisions"] != b["decisions"]:
                            raise ValueError("Unmatched test population")
                        paired.append([(a[m] - b[m]) / a["decisions"] for m in metrics])
                    differences.append(np.mean(paired, axis=0))
                differences = np.asarray(differences)
                roots_all.extend(differences)
                indices = rng.integers(0, len(roots), size=(10000, len(roots)))
                bootstrap += differences[indices].sum(axis=1)
            intervals = np.quantile(bootstrap / len(roots_all), [0.025, 0.975], axis=0).T
            result[view][baseline] = {m: {"estimate": float(v), "ci95": ci.tolist()} for m, v, ci in
                                      zip(metrics, np.mean(roots_all, axis=0), intervals, strict=True)}
    return result


def starting_conflicts(export, test_labels, prefixes):
    """Check whether identical empty histories can witness a conflict in reduced views."""
    result = {}
    for view in ("sensors", "sensors_menu"):
        groups = defaultdict(list)
        for key in sorted(test_labels):
            if not prefixes[key]:
                groups[export.frames[key].views[view]].append(key)
        count = 0
        first = None
        for visible, members in sorted(groups.items()):
            for a, b in combinations(members, 2):
                if not set(test_labels[a]).isdisjoint(test_labels[b]):
                    continue
                count += 1
                if first is None:
                    witness = [a, b]
                    first = {"visible": visible, "members": witness, "roots": [export.frames[k].root for k in witness],
                             "optimal": [test_labels[k] for k in witness],
                             **certify_witness(export, witness, test_labels, prefixes)}
        result[view] = {"conflicting_pairs": count, "first": first}
    return result


def publish(path, value):
    """Publish a complete result once and accept exact repeats after an interrupted run."""
    payload = canonical(value) + b"\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        scratch = Path(stage) / path.name
        scratch.write_bytes(payload)
        try:
            if os.name == "nt":
                os.rename(scratch, path)  # Windows rename refuses an existing destination.
            else:
                os.link(scratch, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Existing result differs: {path.name}") from None


def score(export, out):
    lock_hash = sha(out / "fit.json")
    if lock_hash != (out / "fit.sha256").read_text(encoding="ascii"):
        raise ValueError("Training lock is damaged")
    lock = json.loads((out / "fit.json").read_bytes())
    test_ids = sorted(k for k, f in export.frames.items() if f.part == "test")
    public_sha = digest([[k, export.frames[k].views] for k in sorted(export.frames)])
    sources = {p.name: sha(p) for p in (Path(ambiguity_curation.__file__), Path(ambiguity_export.__file__))}
    if (lock["archive"] != export.identity or lock["partition"] != export.partition or lock["test_ids"] != test_ids
            or public_sha != lock["public_input_sha"] or sources != lock["source_sha"]):
        raise ValueError("Export, observations or fitting code differ from the lock")
    models = {run["model"]: run["model_sha"] for run in lock["runs"]}
    if any(sha(out / "models" / name) != expected for name, expected in models.items()):
        raise ValueError("Stored fitted weights differ from the lock")
    if (len(lock["runs"]) != len(SEEDS) * len(VIEWS) * len(ARMS) or
            {(r["seed"], r["view"], r["arm"]) for r in lock["runs"]} !=
            {(s, v, a) for s in SEEDS for v in VIEWS for a in ARMS}):
        raise ValueError("Unmatched study arms")
    fit_labels, fit_prefixes = export.labels("fit")
    test_labels, test_prefixes = export.labels("test")
    labels, prefixes = fit_labels | test_labels, fit_prefixes | test_prefixes
    report = {"fit_sha256": lock_hash, "budget": lock["budget"], "train": len(fit_labels), "test": len(test_labels),
              "views": {}, "runs": []}
    grouping, examples = {}, {}
    for v in VIEWS:
        sets = {part: analyze_groups(export.frames, data, v) for part, data in
                (("fit", fit_labels), ("test", test_labels), ("combined", labels))}
        fit_groups, test_groups, shared = sets["fit"], sets["test"], sets["combined"]
        if canonical(group_ledger(fit_groups)) != canonical(lock["fit_groups"][v]):
            raise ValueError("Training ambiguity groups changed after fitting")
        test_keys = {export.frames[k].views[v] for k in test_ids}
        unseen = test_keys - set(fit_groups)
        new_conflicts = sum(not shared[k]["common"] and bool(test_groups[k]["common"]) for k in test_keys)
        report["views"][v] = {part: group_counts(g) for part, g in sets.items()}
        report["views"][v].update(unseen_test_groups=len(unseen),
                                  unseen_test_rows=sum(len(test_groups[k]["members"]) for k in unseen),
                                  cross_split_new_conflicts=new_conflicts)
        grouping[v] = {name: group_ledger(groups) for name, groups in sets.items()}
        conflict = next(((k, g) for k, g in shared.items() if not g["common"]), None)
        if conflict:
            visible, group = conflict
            witness = group["witness"]
            proof = certify_witness(export, witness, labels, prefixes)
            examples[v] = {"visible": visible, "witness": [{"id": k, "root": export.frames[k].root,
                            "optimal": labels[k], "prefix": prefixes[k]} for k in witness], **proof}
        for run in (r for r in lock["runs"] if r["view"] == v):
            if (len(run["selection"]) != lock["budget"] or digest(run["selection"]) != run["selection_sha"]
                    or any(k not in fit_labels for k, _ in run["selection"])):
                raise ValueError("Selection size, identity or custody mismatch")
            report["runs"].append(evaluate(run, export.frames, labels, test_ids, fit_groups, shared, test_groups))
    report["contrasts"] = contrasts(report["runs"], export)
    report["groups_sha256"] = digest(grouping)
    report["witness_sha256"] = digest(examples)
    publish(out / "groups.json", grouping)
    publish(out / "witnesses.json", examples)
    publish(out / "starts.json", starting_conflicts(export, test_labels, test_prefixes))
    publish(out / "report.json", report)
    print(json.dumps({"runs": len(report["runs"]), "report_sha256": sha(out / "report.json"),
                      "views": report["views"], "contrasts": report["contrasts"]}))
