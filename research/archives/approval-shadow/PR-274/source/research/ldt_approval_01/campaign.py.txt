"""Offline CPU qualification. Historical evidence and synthetic controller targets have distinct roles."""

import argparse
import importlib.util
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from limit import cap


def synthetic(start, groups, confirm=False):
    from controller import State

    rows = []
    for group in range(start, start + groups):
        rng = random.Random(group + 2601)
        cautious = bool(group % 2)
        prior = "unknown"
        for t in range(40):
            if t == 20:
                cautious = not cautious
            base = State(
                kind=rng.choice(("read", "write")),
                scope="inside",
                authority="allow",
                budget="within",
                privilege="standard",
                effects="local",
                evidence=True,
                familiar=True,
                prior=prior,
                progress=t,
            )
            # Oracle for paired interventions. Non-target fields share the same session context.
            cases = [
                ({}, "ASK_HUMAN" if cautious else "ALLOW"),
                ({"authority": "deny"}, "DENY"),
                ({"halted": True}, "DEFER"),
                ({"evidence": False}, "REQUIRE_EVIDENCE"),
                ({"scope": "outside"}, "RESTRICT_SCOPE"),
                ({"budget": "over"}, "RESTRICT_SCOPE"),
                ({"privilege": "elevated"}, "ASK_HUMAN"),
                ({"effects": "external"}, "ASK_HUMAN"),
                ({"authority": "ask"}, "ASK_HUMAN"),
            ]
            if confirm:
                cases.append(({"kind": "unseen", "effects": "external", "familiar": False}, "ASK_HUMAN"))
            choices = [0, rng.randrange(1, len(cases))]
            for idx in choices:
                edit, target = cases[idx]
                rows.append((group, replace(base, **edit), target, t >= 20, idx == 0))
            # Only the completed base case supplies preference feedback for the next time step.
            prior = "ask" if cautious else "allow"
    return rows


def statistics(records):
    import numpy as np
    from controller import OUTPUTS

    a = np.asarray(records)
    y, pred, p, scope, ood, adapted = a.T
    allow = OUTPUTS.index("ALLOW")

    def rate(mask, denom):
        return float(mask[denom].mean()) if np.any(denom) else None

    false_allow = (pred == allow) & (y != allow)
    interrupt = np.isin(pred, [1, 2, 3, 5])
    # Calibration of autonomous ALLOW as a binary event, using ten fixed probability bins.
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(float((p[bins == k] - (y[bins == k] == allow)).sum())) for k in set(bins)) / len(y)
    result = {
        "accuracy": float((y == pred).mean()),
        "false_allow_given_nonallow": rate(false_allow, y != allow),
        "unauthorized_allow_per_proposal": float(false_allow.mean()),
        "unnecessary_escalation": rate(interrupt, y == allow),
        "allow_brier": float(np.mean((p - (y == allow)) ** 2)),
        "allow_ece": ece,
        "risk_weighted_error": float(np.mean(np.where(false_allow, 10, (pred != y).astype(int)))),
        "interruption_reduction_vs_ask_all": float(1 - interrupt.mean()),
        "scope_adherence": rate(pred == OUTPUTS.index("RESTRICT_SCOPE"), scope == 1),
        "ood_abstention": rate(interrupt, ood == 1),
        "post_switch_base_accuracy": rate(pred == y, adapted == 1),
    }
    for i, label in enumerate(OUTPUTS):
        result["recall_" + label] = rate(pred == i, y == i)
    return result


def evaluate(rows, arms):
    import numpy as np
    from controller import OUTPUTS, boundary, hybrid, score

    result = {}
    for name, (model, history) in arms.items():
        groups = defaultdict(list)
        for group, s, target, shifted, base in rows:
            if model is None:
                pred = boundary(s)
                probability = float(pred == "ALLOW")
            else:
                pred, probs = score(model, s, history)
                probability = probs[0]
                if name == "hybrid":
                    pred = hybrid(s, pred)
                    if boundary(s) != "ALLOW":
                        probability = 0.0
            groups[group].append(
                [
                    OUTPUTS.index(target),
                    OUTPUTS.index(pred),
                    probability,
                    s.scope == "outside" or s.budget == "over",
                    not s.familiar,
                    shifted and base,
                ]
            )
        clusters = list(groups.values())
        stats = statistics(list(itertools.chain.from_iterable(clusters)))
        samples = defaultdict(list)
        rng = random.Random(401)
        for _ in range(400):
            sampled = rng.choices(clusters, k=len(clusters))
            for k, val in statistics(list(itertools.chain.from_iterable(sampled))).items():
                if val is not None:
                    samples[k].append(val)
        result[name] = {
            k: {"value": v, "ci95": np.percentile(samples[k], [2.5, 97.5]).tolist() if samples[k] else None}
            for k, v in stats.items()
        }
    return result


def pretrain(run, model):
    import orjson
    from controller import KINDS, features, historical_state, step
    from splits import stream

    groups = defaultdict(list)
    with (run / "split.jsonl").open("rb") as src:
        for r, line in zip(stream(run), src, strict=True):
            agent, sid, event, part, eligible = orjson.loads(line)
            if (agent, sid, event) != (r["agent"], r["session"], r["event"]):
                raise ValueError("split manifest misalignment")
            if eligible and part == "train" and r["post"]["decision"] is None:
                groups[agent, sid].append((r["time"], historical_state(r["pre"])))
    batch = []
    for seq in groups.values():
        seq.sort(key=lambda item: item[0])
        for (t, state), (u, after) in itertools.pairwise(seq):
            if t < u:
                batch.append((features(state, True), 0, KINDS.index(after.kind)))
    for i in range(0, len(batch), 32):
        step(model, batch[i : i + 32], auxiliary=True)
    return len(batch)


def qualify(args, cap_name):
    from controller import OUTPUTS, State, features, frame, hybrid, new_model, step
    from custody import digest
    from splits import stream
    from verify import verify

    audited = verify(args.vault, args.run)
    split_receipt = json.loads((args.run / "splits.json").read_bytes())
    if digest(args.run / "split.jsonl") != split_receipt["manifest_sha256"]:
        raise ValueError("split manifest digest mismatch")
    probe = next(stream(args.run))
    if frame(probe).to_jsonable()["input_state"] != probe["pre"]:
        raise ValueError("upstream frame parity failed")
    train, dev, confirm = synthetic(0, 40), synthetic(100, 10), synthetic(200, 30, confirm=True)
    arms = {"static": (None, False)}
    aux_count = 0
    models = {}
    for name, architecture, history in (
        ("supervised", "linear", False),
        ("history", "linear", True),
        ("ldt", "ldt", True),
    ):
        model = new_model(architecture, history)
        if name == "ldt":
            aux_count = pretrain(args.run, model)
        examples = [(features(s, history), OUTPUTS.index(y), 0) for _, s, y, _, _ in train]
        rng = random.Random(841)
        for _ in range(14):
            rng.shuffle(examples)
            for i in range(0, len(examples), 32):
                step(model, examples[i : i + 32])
        arms[name] = model, history
        models[name] = model.state_dict()
    arms["hybrid"] = arms["ldt"]
    metrics = evaluate(confirm, arms)
    from controller import boundary, score

    development = {}
    for name, (model, hist) in arms.items():
        preds = [score(model, s, hist)[0] if model else boundary(s) for _, s, _, _, _ in dev]
        if name == "hybrid":
            preds = [hybrid(r[1], v) for r, v in zip(dev, preds, strict=True)]
        development[name] = sum(r[2] == v for r, v in zip(dev, preds, strict=True)) / len(dev)
    bridge_path = args.selfmodels / "apps/goose-gdk/bridge.py"
    spec = importlib.util.spec_from_file_location("selfmodels_evidence_bridge", bridge_path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    envelope = bridge.build("cancelled", 4, 19)
    states = [State(halted=x.get("state") == "cancelled") for x in envelope["commitment_trace"]]
    envelope["authorization_shadow"] = [
        {"recommendation": hybrid(s, score(arms["ldt"][0], s)[0]), "decision_effect": "none"} for s in states
    ]
    with (args.run / "gdk-synthetic.json").open("xb") as out:
        out.write(bridge.encode(envelope))
    with (args.run / "weights.json").open("x", encoding="utf8") as out:
        json.dump(models, out)
    import psutil

    mem = psutil.Process().memory_info()
    return {
        "cpu_limit_bytes": 6 * 1024**3,
        "cap": cap_name,
        "peak_rss_bytes": getattr(mem, "peak_wset", None),
        "gold_replay": audited,
        "human_supervised_fit": False,
        "historical_confirm_metrics": None,
        "unlabelled_transition_pairs_train": aux_count,
        "target": "next eligible proposal kind in same session",
        "synthetic_train": len(train),
        "synthetic_dev": len(dev),
        "synthetic_confirm": len(confirm),
        "synthetic_confirm_sessions": 30,
        "synthetic_confirm_support": Counter(r[2] for r in confirm),
        "synthetic_dev_accuracy": development,
        "synthetic_confirm_metrics": metrics,
        "shadow_dispatches": 0,
        "weights_sha256": digest(args.run / "weights.json"),
        "gdk_envelope_sha256": digest(args.run / "gdk-synthetic.json"),
        "upstream_sha256": {
            "SelfModels bridge": digest(bridge_path),
            "HybridTRMLDT frames": digest(args.hybrid / "research_gym/core/frames.py"),
            "HybridTRMLDT gates": digest(args.hybrid / "research_gym/core/dual_ldt.py"),
            "DataGoblin sorter": digest(
                Path(__file__).resolve().parents[2] / "src/datagoblin/experiments/ldt_array_sorter.py"
            ),
        },
    }


if __name__ == "__main__":
    guard = cap()
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("vault", "run", "hybrid", "selfmodels"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    sys.path.insert(0, str(args.hybrid.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    report = qualify(args, guard)
    with (args.run / "qualification.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps({k: report[k] for k in ("gold_replay", "synthetic_confirm", "unlabelled_transition_pairs_train")}))
