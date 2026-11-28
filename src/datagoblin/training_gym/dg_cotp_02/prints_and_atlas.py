"""Stage J & L: Episode artifact writer, publication-style research prints, atlas, and DataGoblin manifests.

Writes all 13 required episode artifacts, renders 10-section research prints
with explicit claim-status badges (original/known/speculative/conjectural),
candidate Lean 4 statements, follow-up tickets, the cross-project Research
Frontier Atlas, and strictly separated `research_only` vs `authorized_training`
DataGoblin manifests.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_file, sha256_json

from .models import (
    CAMPAIGN_ID,
    COT_PROXY_PAPER_URL,
    CUSTODY_AUTHORIZED_TRAINING,
    CUSTODY_RESEARCH_ONLY,
    EPISODE_REQUIRED_FILES,
    FACULTY_LABELS,
    PREPRINT_REQUIRED_SECTIONS,
    validate_no_oracle_leakage,
)


def render_preprint_markdown(episode: dict[str, Any]) -> str:
    """Render a publication-style research print with all 10 required sections."""
    # If the teacher already supplied a complete preprint containing all 10 headings, preserve it
    raw_preprint = str(episode.get("preprint_markdown", "")).strip()
    if raw_preprint and all(sec.lower() in raw_preprint.lower() for sec in PREPRINT_REQUIRED_SECTIONS):
        return raw_preprint + "\n"

    anchors = episode.get("anchors", [])
    anchor_lines = (
        "\n".join(f"- `{a['uri']}` (SHA-256 `{a['file_sha256'][:16]}...`) — {a['title']}" for a in anchors)
        or "- None recorded"
    )

    obs_lines = (
        "\n".join(
            f"- `{o['verifier_kind']}` -> status `{o['verifier_status']}`, "
            f"observed `{o['primary_observed_value']}`, prediction_match=`{o['prediction_exact_match']}` "
            f"(receipt `{o['observation_sha256'][:16]}...`)"
            for o in episode.get("independent_observations", [])
        )
        or "- No independent observations recorded."
    )

    lean_stmt = str(episode.get("candidate_lean_statement", "")).strip() or (
        "-- Candidate Lean 4 target (unverified unless backed by verified_lean_kernel receipt)\n"
        f"-- Root: {episode.get('root_id')}"
    )
    followups = episode.get("followup_tickets", [])
    default_ticket = (
        f"- **T-{episode.get('root_id', '001')}-1**: "
        "Run fresh development-root replication under EvalMath power preflight."
    )
    ticket_lines = (
        "\n".join(
            f"- **{t.get('ticket_id', 'T1')}** [{t.get('priority', 'medium')}]: {t.get('summary', '')}"
            for t in followups
        )
        or default_ticket
    )

    custody = episode.get("teacher_provenance", {}).get("custody_lane", CUSTODY_RESEARCH_ONLY)
    model_id = episode.get("teacher_provenance", {}).get("model_id", "unknown")
    fac_label = FACULTY_LABELS.get(episode.get("faculty", ""), episode.get("faculty", ""))
    train_elig = episode.get("teacher_provenance", {}).get("training_eligible", False)
    orig_txt = episode.get("original_claims", "See derivation above; finite subclaims mechanically checked.")
    known_txt = episode.get("known_claims", "Pinned EvalMath/DataGoblin/repository theorems cited above.")
    spec_txt = episode.get("speculative_claims", "Cross-domain generalization beyond finite fixtures.")
    conj_txt = episode.get("conjectural_claims", "Unproved asymptotic or neural-scale extensions.")
    lim_txt = episode.get(
        "limitations",
        "Finite checks establish only the stated finite cases; unverified claims remain conjectural.",
    )
    open_txt = episode.get(
        "open_questions",
        "1. Extend exact finite bounds to broader regimes. 2. Formalize remaining lemmas in Lean 4.",
    )

    return (
        f"# {episode.get('root_id')}: {episode.get('title')}\n\n"
        f"- **Campaign**: `{CAMPAIGN_ID}` | **Faculty**: `{fac_label}`\n"
        f"- **Difficulty**: `{episode.get('difficulty')}` | **Split**: `{episode.get('split')}`\n"
        f"- **Teacher**: `{model_id}` | **Custody**: `{custody}` | **Training eligible**: `{train_elig}`\n\n"
        f"## Abstract\n\n"
        f"{episode.get('abstract') or episode.get('research_question')}\n\n"
        f"## Scientific question and motivation\n\n"
        f"{episode.get('research_question')}\n\n"
        f"## Relationship to existing literature\n\n"
        f"Grounded in CoT-Proxy ({COT_PROXY_PAPER_URL}) and the following pinned repository sources:\n\n"
        f"{anchor_lines}\n\n"
        f"## Definitions and assumptions\n\n"
        f"{episode.get('background_and_assumptions')}\n\n"
        f"## Main mathematical arguments\n\n"
        f"{episode.get('mathematical_derivation')}\n\n"
        f"### Epistemic classification\n\n"
        f"- **Original results (candidate)**: {orig_txt}\n"
        f"- **Known results (cited from pinned sources)**: {known_txt}\n"
        f"- **Speculative connections**: {spec_txt}\n"
        f"- **Conjectures**: {conj_txt}\n\n"
        f"## Experimental methods and controls\n\n"
        f"{episode.get('experiment_protocol')}\n\n"
        f"## Findings\n\n"
        f"{obs_lines}\n\n"
        f"### Critique and revision\n\n"
        f"{episode.get('critique')}\n\n"
        f"{episode.get('revision')}\n\n"
        f"## Counterexamples and limitations\n\n"
        f"{lim_txt}\n\n"
        f"## Open questions\n\n"
        f"{open_txt}\n\n"
        f"### Candidate Lean 4 statement\n\n"
        f"```lean\n{lean_stmt}\n```\n\n"
        f"### Minimal follow-up research tickets\n\n"
        f"{ticket_lines}\n\n"
        f"## Reproducibility instructions\n\n"
        f"Reproduce local verification offline (CPU-only) via:\n\n"
        f"```bash\n"
        f"python -m datagoblin.training_gym.dg_cotp_02 verify-root --root-id {episode.get('root_id')}\n"
        f"```\n"
    )


def write_episode_artifacts(episode: dict[str, Any], episode_dir: Path) -> dict[str, Any]:
    """Write all 13 required episode artifacts and return their SHA-256 manifest."""
    episode_dir.mkdir(parents=True, exist_ok=True)
    preprint_md = render_preprint_markdown(episode)

    (episode_dir / "research_question.md").write_text(
        f"# Research Question ({episode['root_id']})\n\n{episode['research_question']}\n",
        encoding="utf-8",
    )
    (episode_dir / "background_and_assumptions.md").write_text(
        f"# Background and Assumptions ({episode['root_id']})\n\n{episode['background_and_assumptions']}\n",
        encoding="utf-8",
    )
    (episode_dir / "competing_hypotheses.json").write_text(
        json.dumps(episode["competing_hypotheses"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (episode_dir / "mathematical_derivation.md").write_text(
        f"# Mathematical Derivation ({episode['root_id']})\n\n{episode['mathematical_derivation']}\n",
        encoding="utf-8",
    )
    (episode_dir / "predictions.json").write_text(
        json.dumps(episode["predictions"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    action_lines = [json.dumps(step, sort_keys=True, separators=(",", ":")) for step in episode["action_trace"]]
    (episode_dir / "action_trace.jsonl").write_text(
        "\n".join(action_lines) + ("\n" if action_lines else ""),
        encoding="utf-8",
    )
    (episode_dir / "experiment_protocol.md").write_text(
        f"# Experiment Protocol ({episode['root_id']})\n\n{episode['experiment_protocol']}\n",
        encoding="utf-8",
    )
    obs_lines = [json.dumps(obs, sort_keys=True, separators=(",", ":")) for obs in episode["independent_observations"]]
    (episode_dir / "independent_observations.jsonl").write_text(
        "\n".join(obs_lines) + ("\n" if obs_lines else ""),
        encoding="utf-8",
    )
    (episode_dir / "critique.md").write_text(
        f"# Adversarial Critique ({episode['root_id']})\n\n{episode['critique']}\n",
        encoding="utf-8",
    )
    (episode_dir / "revision.md").write_text(
        f"# Revision After Independent Observation ({episode['root_id']})\n\n{episode['revision']}\n",
        encoding="utf-8",
    )
    (episode_dir / "preprint.md").write_text(preprint_md, encoding="utf-8")

    # Verification receipt (mechanically computed from independent observations)
    obs_list = episode["independent_observations"]
    v_receipt = {
        "schema_version": "dg.cotp02.verification_receipt.v1",
        "episode_id": episode["episode_id"],
        "root_id": episode["root_id"],
        "claims_verified_count": sum(1 for o in obs_list if str(o.get("verifier_status", "")).startswith("verified_")),
        "claims_refuted_count": sum(1 for o in obs_list if o.get("verifier_status") == "refuted_counterexample"),
        "failed_attempts_preserved": sum(
            1 for o in obs_list if str(o.get("verifier_status", "")).startswith(("failed_", "rejected_"))
        ),
        "remaining_claims_status": "conjectural",
        "observation_hashes": [o.get("observation_sha256") for o in obs_list],
        "evalmath_receipts": [
            o["evalmath_audit_receipt"]["receipt_sha256"] for o in obs_list if o.get("evalmath_audit_receipt")
        ],
        "authority": "independent_local_cpu_verifier",
    }
    v_receipt["verification_receipt_sha256"] = sha256_json(v_receipt)
    (episode_dir / "verification_receipt.json").write_text(
        json.dumps(v_receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Evidence manifest hashing all other 12 required files + source anchors
    file_hashes = {
        fname: sha256_file(episode_dir / fname) for fname in EPISODE_REQUIRED_FILES if fname != "evidence_manifest.json"
    }
    evidence_manifest = {
        "schema_version": "dg.cotp02.evidence_manifest.v1",
        "campaign_id": CAMPAIGN_ID,
        "episode_id": episode["episode_id"],
        "root_id": episode["root_id"],
        "faculty": episode["faculty"],
        "difficulty": episode["difficulty"],
        "split": episode["split"],
        "teacher_provenance": episode["teacher_provenance"],
        "source_anchors": episode["anchors"],
        "predictions_frozen_before_observation": bool(episode.get("predictions_frozen_before_observation", True)),
        "artifact_sha256": file_hashes,
    }
    evidence_manifest["evidence_manifest_sha256"] = sha256_json(evidence_manifest)
    (episode_dir / "evidence_manifest.json").write_text(
        json.dumps(evidence_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "episode_dir": episode_dir.as_posix(),
        "files_present": list(EPISODE_REQUIRED_FILES),
        "evidence_manifest": evidence_manifest,
        "verification_receipt": v_receipt,
        "preprint_markdown": preprint_md,
    }


def build_research_atlas(
    frontier_manifest: dict[str, Any],
    episodes: Sequence[dict[str, Any]],
    scores_by_episode: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Maintain the cross-project Research Frontier Atlas linking prints across repositories."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_repo: dict[str, list[dict[str, Any]]] = {}
    print_entries: list[dict[str, Any]] = []
    for ep in episodes:
        sc = scores_by_episode.get(ep["episode_id"], {})
        entry = {
            "episode_id": ep["episode_id"],
            "root_id": ep["root_id"],
            "title": ep["title"],
            "faculty": ep["faculty"],
            "difficulty": ep["difficulty"],
            "custody_lane": ep["teacher_provenance"]["custody_lane"],
            "teacher_model": ep["teacher_provenance"]["model_id"],
            "total_score_100": sc.get("total_score_100"),
            "mechanically_verified_85": sc.get("mechanically_verified_components", {}).get("subtotal_out_of_85"),
            "review_originality_15": sc.get("review_judgment_components", {}).get("subtotal_out_of_15"),
            "repos": sorted({a["repo"] for a in ep.get("anchors", [])}),
            "anchor_uris": [a["uri"] for a in ep.get("anchors", [])],
        }
        print_entries.append(entry)
        for repo in entry["repos"]:
            by_repo.setdefault(repo, []).append(entry)

    atlas_json = {
        "schema_version": "dg.cotp02.research_atlas.v1",
        "campaign_id": CAMPAIGN_ID,
        "frontier_total_roots": frontier_manifest["total_roots"],
        "frontier_manifest_sha256": frontier_manifest["manifest_sha256"],
        "repo_pins": frontier_manifest["repo_pins"],
        "completed_prints": len(print_entries),
        "prints": print_entries,
        "prints_by_repo": {k: [e["root_id"] for e in v] for k, v in sorted(by_repo.items())},
    }
    atlas_json["atlas_sha256"] = sha256_json(atlas_json)
    (out_dir / "research_atlas.json").write_text(
        json.dumps(atlas_json, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        f"# {CAMPAIGN_ID} — Research Frontier Atlas",
        "",
        f"- **Frontier roots indexed**: `{frontier_manifest['total_roots']}` "
        f"across `{len(frontier_manifest['repo_pins'])}` pinned repositories",
        f"- **Completed research prints**: `{len(print_entries)}`",
        f"- **Primary method**: CoT-Proxy ({COT_PROXY_PAPER_URL})",
        "",
        "## Pinned Repository Commits",
        "",
        "| Repository | Commit | Remote |",
        "|---|---|---|",
    ]
    for repo, info in sorted(frontier_manifest["repo_pins"].items()):
        lines.append(f"| `{repo}` | `{info['commit'][:12]}` | {info.get('remote', '')} |")

    lines.extend(
        [
            "",
            "## Frontier Coverage by Faculty",
            "",
            "| Faculty | Roots |",
            "|---|---:|",
        ]
    )
    for fac, count in sorted(frontier_manifest["faculty_counts"].items()):
        lines.append(f"| {FACULTY_LABELS.get(fac, fac)} | {count} |")

    lines.extend(
        [
            "",
            "## Research Print Library Index",
            "",
            "| Root | Faculty | Diff | Teacher | Custody | Score (/100) | Mech (/85) | Repos | Title |",
            "|---|---|---|---|---|---:|---:|---|---|",
        ]
    )
    for e in sorted(print_entries, key=lambda x: (-(x["total_score_100"] or 0.0), x["root_id"])):
        lines.append(
            f"| `{e['root_id']}` | `{e['faculty']}` | `{e['difficulty']}` | `{e['teacher_model']}` "
            f"| `{e['custody_lane']}` | {e['total_score_100']} | {e['mechanically_verified_85']} "
            f"| {', '.join(e['repos'])} | {e['title']} |"
        )

    (out_dir / "research_atlas.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return atlas_json


def build_stage_l_manifests(
    episodes: Sequence[dict[str, Any]],
    counterfactual_pairs: Sequence[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Produce SEPARATE research_only and authorized_training manifests (Stage L).

    Strictly enforces:
    - No evaluator gold in any manifest or training packet.
    - No confirmation_sealed roots in training manifest.
    - No Anthropic/Fable records in authorized_training manifest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cf_by_ep: dict[str, list[dict[str, Any]]] = {}
    for pair in counterfactual_pairs:
        cf_by_ep.setdefault(str(pair.get("base_episode_id", "")), []).append(pair)

    research_only_records: list[dict[str, Any]] = []
    authorized_training_records: list[dict[str, Any]] = []

    for ep in episodes:
        prov = ep["teacher_provenance"]
        custody = prov["custody_lane"]
        eligible = bool(prov["training_eligible"]) and custody == CUSTODY_AUTHORIZED_TRAINING
        if prov.get("provider", "").lower() == "anthropic":
            eligible = False
            custody = CUSTODY_RESEARCH_ONLY

        rec = {
            "episode_id": ep["episode_id"],
            "root_id": ep["root_id"],
            "original_source_lineage": [a["uri"] for a in ep.get("anchors", [])],
            "research_faculty": ep["faculty"],
            "difficulty": ep["difficulty"],
            "explicit_decision_proxies": [step.get("decision_proxy", {}) for step in ep.get("action_trace", [])],
            "proposed_actions": [step.get("proposed_action", {}) for step in ep.get("action_trace", [])],
            "executed_actions": [step.get("executed_action", {}) for step in ep.get("action_trace", [])],
            "independently_verified_observations": [
                {
                    "verifier_kind": o.get("verifier_kind"),
                    "verifier_status": o.get("verifier_status"),
                    "primary_observed_value": o.get("primary_observed_value"),
                    "observation_sha256": o.get("observation_sha256"),
                }
                for o in ep.get("independent_observations", [])
            ],
            "counterfactual_pairs": [
                {
                    "perturbation": p.get("perturbation"),
                    "pair_sha256": p.get("pair_sha256"),
                    "expected_regret": p.get("regret_receipt", {}).get("expected_regret"),
                }
                for p in cf_by_ep.get(ep["episode_id"], [])
            ],
            "proof_and_claim_status": {
                "verified_count": sum(
                    1
                    for o in ep.get("independent_observations", [])
                    if str(o.get("verifier_status", "")).startswith("verified_")
                ),
                "remaining_novel_claims": "conjectural",
            },
            "failure_and_repair_trajectories": ep.get("failure_and_repair_trajectories", []),
            "teacher_provenance": prov,
            "training_eligibility": eligible,
            "custody_lane": custody,
            "split_assignment": ep["split"],
            "token_counts": ep.get("token_counts", {"input_tokens": 0, "output_tokens": 0}),
            "content_hash": sha256_json(ep),
        }
        validate_no_oracle_leakage(rec)
        if eligible and ep["split"] != "confirmation_sealed":
            authorized_training_records.append(rec)
        else:
            research_only_records.append(rec)

    research_manifest = {
        "schema_version": "dg.cotp02.dataset_manifest.v1",
        "campaign_id": CAMPAIGN_ID,
        "manifest_kind": CUSTODY_RESEARCH_ONLY,
        "training_allowed": False,
        "evaluator_gold_excluded": True,
        "record_count": len(research_only_records),
        "records": research_only_records,
    }
    research_manifest["manifest_sha256"] = sha256_json(research_manifest)

    training_manifest = {
        "schema_version": "dg.cotp02.dataset_manifest.v1",
        "campaign_id": CAMPAIGN_ID,
        "manifest_kind": CUSTODY_AUTHORIZED_TRAINING,
        "training_allowed": True,
        "fable_records_excluded": True,
        "confirmation_sealed_excluded": True,
        "evaluator_gold_excluded": True,
        "record_count": len(authorized_training_records),
        "records": authorized_training_records,
    }
    training_manifest["manifest_sha256"] = sha256_json(training_manifest)

    (out_dir / "research_only_manifest.json").write_text(
        json.dumps(research_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "authorized_training_manifest.json").write_text(
        json.dumps(training_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "research_only_count": len(research_only_records),
        "authorized_training_count": len(authorized_training_records),
        "research_only_sha256": research_manifest["manifest_sha256"],
        "authorized_training_sha256": training_manifest["manifest_sha256"],
    }
