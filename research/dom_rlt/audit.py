"""Audit completed DOM-RLT-03 development evidence independently of training code."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from verify import PAIR_SHA256, digest, read, require

HERE = Path(__file__).resolve().parent
DIRECT = "direct"


def metrics(row):
    return row["checkpoints"][-1]["measurements"]["6"]


def audit(receipt, manifest):
    config = read(manifest)
    require(receipt["manifest_sha256"] == digest(manifest), "manifest mismatch")
    require(receipt["training_corpus_sha256"] == PAIR_SHA256, "source corpus mismatch")
    selected = receipt["decision"]["selected_objective"]
    objectives = ("terminal", "exact", "mode", "marginal", "shared", "path", "bpd", "ectl")
    require(selected in {"path", "bpd", "ectl"}, "ineligible selected objective")
    required = {(o, DIRECT, DIRECT, "ectl" if o == "ectl" else "uniform") for o in objectives}
    required |= {("path", DIRECT, DIRECT, p) for p in ("random", "loss")}
    required |= {
        (o, a, b, "ectl" if o == "ectl" else "uniform")
        for o in ("exact", selected)
        for feedback in ("rectified", "damping")
        for a, b in ((feedback, DIRECT), (DIRECT, feedback))
    }
    grouped = defaultdict(list)
    count = Counter()
    steps = config["steps"]
    depth_counts = Counter(str(config["depths"][i % len(config["depths"])]) for i in range(steps))
    sizes = {k: v * config["pair_batch"] for k, v in depth_counts.items()}
    parameters = set()
    for row in receipt["fits"]:
        key = row["objective"], row["transport"], row["answer"], row["policy"]
        count[key, row["seed"]] += 1
        grouped[key].append(row)
        cost = row["resources"]
        parameters.add(cost["parameters"])
        require(cost["optimizer_updates"] == steps, "update mismatch")
        require(cost["selector_candidate_presentations"] == steps * config["candidates"], "unequal proposal compute")
        require(cost["paid_calls"] == 0 and row["train_pair_exposures_by_depth"] == sizes, "exposure or spend drift")
        require([c["step"] for c in row["checkpoints"]] == config["checkpoints"], "missing checkpoint")
        for checkpoint in row["checkpoints"]:
            for check in checkpoint["measurements"].values():
                require(check["native_logits_equal_after_physical_head_removal"], "head removal changes native logits")
                for edits in check["interventions"].values():
                    for target, control in (("sibling_swap", "swap_dose_random"),
                                            ("mode_ablation", "ablation_dose_random")):
                        require(math.isclose(edits[target]["rms_state_dose"], edits[control]["rms_state_dose"],
                                             rel_tol=5e-5, abs_tol=1e-7), "state intervention dose mismatch")
    require(count == Counter((key, seed) for key in required for seed in config["fit_seeds"]), "incomplete fit grid")
    require(len(parameters) == 1, "parameter allocation mismatch")
    policy = "ectl" if selected == "ectl" else "uniform"
    by_seed = {r["seed"]: r for r in grouped[selected, DIRECT, DIRECT, policy]}
    require(selected == max(("path", "bpd", "ectl"), key=lambda o: sum(
        metrics(r)["terminal"]["paired_accuracy"]
        for r in grouped[o, DIRECT, DIRECT, "ectl" if o == "ectl" else "uniform"]
    )), "selection differs from the registered rule")
    gate = True
    threshold = config["promotion_minimum_pair_accuracy_gain"]
    for baseline in ("terminal", "exact", "mode", "marginal", "shared"):
        controls = {r["seed"]: r for r in grouped[baseline, DIRECT, DIRECT, "uniform"]}
        paired = [
            metrics(by_seed[s])["terminal"]["paired_accuracy"] - metrics(controls[s])["terminal"]["paired_accuracy"]
            for s in config["fit_seeds"]
        ]
        recorded = receipt["decision"]["paired_development_effects"][baseline]
        require(recorded["paired_seed_differences"] == paired, "incorrect paired differences")
        require(math.isclose(mean(paired), recorded["mean"]), "incorrect mean difference")
        gate &= min(paired) > 0 and mean(paired) >= threshold
    require(gate == receipt["decision"]["confirmation_eligible"], "incorrect confirmation decision")
    entries = {}
    for key, rows in grouped.items():
        checks = [metrics(row) for row in rows]
        concordances = [c["bpd_prognosis"]["rank_concordance"] for c in checks]
        entries["/".join(key)] = {
            "paired_accuracy": mean(c["terminal"]["paired_accuracy"] for c in checks),
            "accuracy": mean(c["terminal"]["accuracy"] for c in checks),
            "native_nll": mean(c["terminal"]["nll"] for c in checks),
            "mean_heldout_prognosis_rank_concordance": mean(c for c in concordances if c is not None)
            if any(c is not None for c in concordances) else None,
            "mean_bounded_paired_mode_cmi_nats": mean(c["paired_mode_cmi_lower_bound_nats"] for c in checks),
            "mean_fit_seconds": mean(r["resources"]["whole_fit_seconds_including_diagnostics"] for r in rows),
            "mean_update_seconds": mean(r["resources"]["update_loop_seconds_including_selection"] for r in rows),
        }
    return {
        "fit_count": len(receipt["fits"]), "arms": entries,
        "decision": receipt["decision"], "total_campaign_wall_seconds": receipt["wall_seconds"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE / "development.json")
    args = parser.parse_args()
    print(json.dumps(audit(read(args.receipt), args.manifest), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
