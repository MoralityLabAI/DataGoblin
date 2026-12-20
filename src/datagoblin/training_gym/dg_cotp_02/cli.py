"""CLI entry point for DG-COTP-02 — Research Policy Foundry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .cot_proxy import (
    build_matched_cot_proxy_variants,
    evaluate_recurrent_depth_transfer_cpu,
    write_cot_proxy_variant_pack,
)
from .counterfactual import (
    build_counterfactual_decision_pair,
    evaluate_counterfactual_regret,
    fork_research_state,
)
from .fable_client import run_offline_mock_episode
from .frontier import build_frontier_manifest, load_frontier_roots
from .models import COUNTERFACTUAL_PERTURBATIONS, DecisionProxy
from .prints_and_atlas import build_research_atlas, build_stage_l_manifests, write_episode_artifacts
from .scoring import compute_campaign_metrics, score_episode
from .verifiers import execute_fixture_observation


def run_mock_campaign(manifest_path: Path, out_dir: Path, *, max_roots: int = 12) -> dict[str, Any]:
    """Run deterministic offline mock campaign across all 7 faculties + counterfactuals + CoT-Proxy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frontier_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    roots = [r for r in load_frontier_roots(manifest_path) if r.split != "confirmation_sealed"][:max_roots]

    episodes: list[dict[str, Any]] = []
    scores_by_ep: dict[str, dict[str, Any]] = {}
    cf_pairs: list[dict[str, Any]] = []

    for idx, root in enumerate(roots, 1):
        ep = run_offline_mock_episode(root, episode_index=idx)
        ep_dir = out_dir / "episodes" / root.root_id
        written = write_episode_artifacts(ep, ep_dir)
        ep["files_present"] = written["files_present"]
        ep["preprint_markdown"] = written["preprint_markdown"]
        ep["verification_receipt"] = written["verification_receipt"]
        sc = score_episode(ep)
        (ep_dir / "score.json").write_text(json.dumps(sc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        scores_by_ep[ep["episode_id"]] = sc
        episodes.append(ep)

        # Fork first 4 completed episodes across counterfactual perturbations
        if idx <= 4:
            for p_idx in range(2):
                pert = COUNTERFACTUAL_PERTURBATIONS[((idx - 1) * 2 + p_idx) % len(COUNTERFACTUAL_PERTURBATIONS)]
                fork = fork_research_state(ep, pert)
                regret = evaluate_counterfactual_regret(fork, chosen_action_index=0)
                dp = DecisionProxy(
                    evidence=f"Counterfactual fork ({pert}) applied to {root.root_id}.",
                    uncertainty="Optimal policy may shift under perturbed budget/noise/hypothesis.",
                    scientific_purpose="Select minimum-regret continuation under single-condition perturbation.",
                    expected_value=f"Bounded finite regret ({regret.get('expected_regret')}).",
                    compact_summary=f"Under {pert}, re-optimize verification choice for {root.root_id}.",
                )
                pair = build_counterfactual_decision_pair(
                    fork,
                    proposed_action={
                        "action_type": "counterfactual_replan",
                        "perturbation": pert,
                        "chosen_action_index": 0,
                    },
                    decision_proxy=dp,
                    regret_receipt=regret,
                )
                pair["teacher_provenance"] = ep["teacher_provenance"]
                pair["split"] = ep["split"]
                cf_pairs.append(pair)

    variants = build_matched_cot_proxy_variants(episodes, counterfactual_pairs=cf_pairs)
    cot_manifest = write_cot_proxy_variant_pack(variants, out_dir / "cot_proxy_variants")
    depth_eval = evaluate_recurrent_depth_transfer_cpu()
    (out_dir / "recurrent_depth_eval.json").write_text(
        json.dumps(depth_eval, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    atlas = build_research_atlas(frontier_data, episodes, scores_by_ep, out_dir / "atlas")
    stage_l = build_stage_l_manifests(episodes, cf_pairs, out_dir / "manifests")
    metrics = compute_campaign_metrics(
        list(scores_by_ep.values()),
        total_spend_usd=0.0,
        useful_negative_results=sum(1 for e in episodes if e["revised_after_discrepancy"]),
        counterexamples_caught=len(cf_pairs),
        counterexample_probes=len(cf_pairs),
    )
    summary = {
        "schema_version": "dg.cotp02.mock_campaign_summary.v1",
        "api_calls": 0,
        "episodes_completed": len(episodes),
        "counterfactual_pairs": len(cf_pairs),
        "campaign_metrics": metrics,
        "cot_proxy_pack_sha256": cot_manifest["pack_sha256"],
        "atlas_sha256": atlas["atlas_sha256"],
        "manifests": stage_l,
    }
    (out_dir / "mock_campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m datagoblin.training_gym.dg_cotp_02")
    sub = p.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("build-frontier")
    pf.add_argument("--harvest", type=Path, required=True)
    pf.add_argument("--out", type=Path, required=True)
    pf.add_argument("--target-roots", type=int, default=336)

    mc = sub.add_parser("mock-campaign")
    mc.add_argument("--manifest", type=Path, required=True)
    mc.add_argument("--out", type=Path, required=True)
    mc.add_argument("--max-roots", type=int, default=12)

    vr = sub.add_parser("verify-root")
    vr.add_argument("--manifest", type=Path, default=Path("configs/dg_cotp_02/frontier_manifest.json"))
    vr.add_argument("--root-id", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-frontier":
        harvest = json.loads(args.harvest.read_text(encoding="utf-8"))
        manifest = build_frontier_manifest(harvest, target_total_roots=args.target_roots)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    k: manifest[k]
                    for k in ("total_roots", "faculty_counts", "difficulty_counts", "split_counts", "manifest_sha256")
                },
                indent=2,
            )
        )
        return 0
    if args.command == "mock-campaign":
        res = run_mock_campaign(args.manifest, args.out, max_roots=args.max_roots)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.command == "verify-root":
        roots = {r.root_id: r for r in load_frontier_roots(args.manifest)}
        if args.root_id not in roots:
            print(f"unknown root_id: {args.root_id}", file=sys.stderr)
            return 2
        r = roots[args.root_id]
        obs = execute_fixture_observation(root_id=r.root_id, fixture_spec=r.fixture_spec)
        print(json.dumps(obs, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
