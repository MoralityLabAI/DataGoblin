"""Freeze equally sized courier curation arms and predictions before held-out grading."""

import argparse
import hashlib
import json
import random
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import ambiguity_export
from .ambiguity_export import VIEWS, Export, analyze_groups
from .native import STOP, canonical, digest

ARMS = ("random", "dedup", "aware")
SEEDS = (11, 23, 37, 53, 71)
ABSTAIN = STOP + 1


def save(path, value):
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choices(order, frames, labels, view, groups, arm):
    selected, seen = [], set()
    for key in order:
        visible = frames[key].views[view]
        label = labels[key]
        if arm == "aware":
            label = groups[visible]["common"] or (ABSTAIN,)
        identity = (visible, label)
        if arm != "random" and identity in seen:
            continue
        selected.append((key, label))
        seen.add(identity)
    return selected


def decisions(probabilities, view, frames):
    choices = []
    for scores, frame in zip(probabilities, frames, strict=True):
        allowed = range(ABSTAIN + 1) if view == "sensors" else (*frame.legal, ABSTAIN)
        best = min(allowed, key=lambda a: (-scores[a], a))
        choices.append([best, best if scores[best] >= 0.50 else ABSTAIN])
    return choices


def group_ledger(groups):
    return {digest(key): g for key, g in groups.items()}


def fit(export, out):
    from ..looped.model import upstream_revision

    out.mkdir(parents=True, exist_ok=False)
    fit_labels, _ = export.labels("fit")
    fit_ids = sorted(fit_labels)
    test_ids = sorted(key for key, frame in export.frames.items() if frame.part == "test")
    groups = {v: analyze_groups(export.frames, fit_labels, v) for v in VIEWS}
    cap = min(256, *(len(g) for g in groups.values()))
    lock = {"archive": export.identity, "budget": cap, "partition": export.partition,
            "upstream_model": upstream_revision(), "versions": {p: version(p) for p in
            ("hyperon", "torch", "numpy", "scikit-learn", "joblib")}, "test_ids": test_ids,
            "public_input_sha": digest([[k, export.frames[k].views] for k in sorted(export.frames)]),
            "source_sha": {p.name: sha(p) for p in (Path(__file__), Path(ambiguity_export.__file__))},
            "fit_groups": {v: group_ledger(g) for v, g in groups.items()}, "runs": []}
    models = out / "models"
    models.mkdir()
    test_frames = [export.frames[k] for k in test_ids]
    for seed in SEEDS:
        order = fit_ids.copy()
        random.Random(seed).shuffle(order)
        for view in VIEWS:
            features = np.asarray([frame.views[view] for frame in test_frames])
            fitted = {}
            for arm in ARMS:
                candidates = choices(order, export.frames, fit_labels, view, groups[view], arm)
                selected = candidates[:cap]
                if len(selected) != cap or any(key not in fit_labels for key, _ in selected):
                    raise ValueError("Training sample size or partition mismatch")
                # Reuse the identical estimator only for byte-identical ordered training records in this seed/view.
                selection_sha = digest(selected)
                if selection_sha not in fitted:
                    x = np.asarray([export.frames[k].views[view] for k, _ in selected])
                    y = np.zeros((cap, ABSTAIN + 1), dtype=np.float64)
                    for i, (_, targets) in enumerate(selected):
                        y[i, list(targets)] = 1 / len(targets)
                    model = ExtraTreesRegressor(n_estimators=64, max_features=1.0, min_samples_leaf=1,
                                                n_jobs=1, random_state=seed)
                    model.fit(x, y)
                    path = models / f"{seed}-{view}-{selection_sha}.joblib"
                    joblib.dump(model, path, compress=3)
                    predictions = decisions(model.predict(features), view, test_frames)
                    fitted[selection_sha] = (path.name, sha(path), predictions)
                name, model_sha, predictions = fitted[selection_sha]
                lock["runs"].append({"seed": seed, "view": view, "arm": arm, "pool_size": len(candidates),
                                     "selection": selected, "selection_sha": selection_sha, "model": name,
                                     "model_sha": model_sha, "predictions": predictions})
    save(out / "fit.json", lock)
    digest_value = sha(out / "fit.json")
    (out / "fit.sha256").write_text(digest_value, encoding="ascii")
    print(json.dumps({"fit_sha256": digest_value, "fit_frames": len(fit_ids), "test_inputs": len(test_ids),
                      "rows_per_arm": cap, "runs": len(lock["runs"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "score"))
    for key in ("archive", "storyworld", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    export = Export(args.archive, args.storyworld)
    if args.phase == "fit":
        fit(export, args.out)
    else:
        from .ambiguity_evaluation import score

        score(export, args.out)


if __name__ == "__main__":
    main()
