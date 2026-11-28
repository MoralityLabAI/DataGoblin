"""Read-only checkpoint milestone hooks and append-only scientific lineage ledger.

Generates a fresh scientific research packet whenever an approved training
milestone is reached, without altering weights, optimizer states, cursors, or
ongoing pretraining. Preserves the complete sequence of hypotheses, proposed
recipes, independent observations (including failures), and revised scientific
understanding in an immutable append-only JSONL ledger.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datagoblin.training_gym import dg_srs_01 as srs

SCHEMA = "dg.srs01.checkpoint_hook.v1"
DEFAULT_MILESTONES_POSITIONS: tuple[int, ...] = (
    10_000_000,
    100_000_000,
    200_000_000,
    500_000_000,
    1_000_000_000,
    2_000_000_000,
    5_000_000_000,
    8_000_000_000,
    10_000_000_000,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ScientificLineageLedger:
    """Append-only chronological record of snapshots, proposals, observations, failures, and revisions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read_events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))
        return events

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        srs.safe_tree(payload)
        existing = self.read_events()
        prev_hash = existing[-1]["event_sha256"] if existing else "0" * 64
        record = srs.bind(
            {
                "schema": "dg.srs01.lineage_event.v1",
                "seq": len(existing) + 1,
                "prev_event_sha256": prev_hash,
                "recorded_at_utc": _utc_now(),
                "event_type": event_type,
                "payload": payload,
            },
            "event_sha256",
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        return record

    def verify_chain(self) -> dict[str, Any]:
        events = self.read_events()
        expected_prev = "0" * 64
        for idx, ev in enumerate(events, start=1):
            srs.verify_bound(ev, "event_sha256")
            if ev["seq"] != idx or ev["prev_event_sha256"] != expected_prev:
                raise ValueError(f"lineage chain broken at seq {idx}")
            expected_prev = ev["event_sha256"]
        return {
            "valid": True,
            "event_count": len(events),
            "head_sha256": expected_prev,
            "event_types": [e["event_type"] for e in events],
        }


def snapshot_from_checkpoint_dir(
    checkpoint_root: Path,
    *,
    recipe_config: dict[str, Any],
    source_ids: list[str],
    durable_store_uri: str | None = None,
) -> dict[str, Any]:
    """Build a verified read-only snapshot from LATEST.json, PROGRESS.json, and IDENTITY.json."""
    latest = srs.read(checkpoint_root / "LATEST.json")
    progress = srs.read(checkpoint_root / "PROGRESS.json")
    identity_path = checkpoint_root / "IDENTITY.json"
    identity = srs.read(identity_path) if identity_path.exists() else {}
    qual_path = checkpoint_root / "QUALIFICATION_RECEIPT.json"
    qual = srs.read(qual_path) if qual_path.exists() else {}

    recs = progress.get("records", [])
    last = recs[-1] if recs else {}
    total_labels = sum(int(r.get("labels", 0)) for r in recs)

    return {
        "schema": "dg.srs01.checkpoint_snapshot.v1",
        "checkpoint_id": f"{latest.get('directory', 'unknown')}-step{int(latest.get('step', 0)):04d}",
        "checkpoint_sha256": latest.get("sha256"),
        "data_manifest_sha256": progress.get("stage_index_sha256") or identity.get("index"),
        "stage_contract_sha256": progress.get("stage_contract_sha256") or identity.get("stage_contract"),
        "optimizer_step": int(latest.get("step", progress.get("completed_step", 0))),
        "processed_positions": int(progress.get("absolute_positions", last.get("stop", 0))),
        "loss_bearing_labels": int(total_labels),
        "architecture": recipe_config.get("construction", recipe_config.get("model", {})),
        "backend": (
            f"{identity.get('hardware', 'unknown')} ({identity.get('backend', 'unknown')}, "
            f"world_size={identity.get('world_size', 1)})"
        ),
        "qualification_parity": qual.get("parity", {}),
        "observed_development_summary": {
            "latest_loss_nats_per_label": last.get("loss"),
            "latest_gradient_norm": last.get("gradient_norm"),
            "latest_lr": last.get("lr"),
            "latest_useful_positions_per_second": last.get("useful_positions_per_second"),
            "durable_store_uri": durable_store_uri,
        },
        "source_ids": source_ids,
        "scope": "Read-only checkpoint hook snapshot; training weights and cursors untouched.",
    }


class CheckpointResearchHook:
    """Trigger idempotent scientific dossier packets at approved training milestones."""

    def __init__(
        self,
        *,
        catalog: dict[str, Any],
        root_id: str,
        recipe: dict[str, Any],
        reviewed_sources: list[dict[str, Any]],
        reviewer: str,
        out_dir: Path,
        milestones_positions: tuple[int, ...] = DEFAULT_MILESTONES_POSITIONS,
        extra_steps: tuple[int, ...] = (),
    ) -> None:
        self.catalog = catalog
        self.root_id = root_id
        self.recipe = recipe
        self.reviewed_sources = reviewed_sources
        self.reviewer = reviewer
        self.out_dir = out_dir
        self.milestones_positions = tuple(sorted(set(milestones_positions)))
        self.extra_steps = tuple(sorted(set(extra_steps)))
        self.ledger = ScientificLineageLedger(out_dir / "lineage.jsonl")

    def match_milestone(self, snapshot: dict[str, Any]) -> str | None:
        pos = int(snapshot.get("processed_positions", 0))
        step = int(snapshot.get("optimizer_step", -1))
        if step in self.extra_steps:
            return f"step_{step:04d}_{pos}pos"
        for m in self.milestones_positions:
            # Trigger once milestone is reached within one update group tolerance (or exact)
            if m <= pos < m + 524_288:
                label = f"{m // 1_000_000}M" if m < 1_000_000_000 else f"{m // 1_000_000_000}B"
                return f"milestone_{label}"
        return None

    def on_checkpoint(
        self,
        snapshot: dict[str, Any],
        *,
        mode: str = "prospective",
        review_note: str = "Automated read-only checkpoint milestone hook packet.",
        force_milestone_label: str | None = None,
    ) -> dict[str, Any] | None:
        milestone = force_milestone_label or self.match_milestone(snapshot)
        if milestone is None:
            return None

        ckpt_tag = str(snapshot.get("checkpoint_sha256") or "unhashed")[:12]
        case_dir = self.out_dir / f"{milestone}__{ckpt_tag}"
        packet_path = case_dir / "packet.json"

        # Idempotent: if already generated for this exact (milestone, checkpoint_sha256), return existing.
        if packet_path.exists():
            existing_packet = srs.read(packet_path)
            srs.verify_bound(existing_packet, "packet_sha256")
            return {
                "triggered": False,
                "already_exists": True,
                "milestone": milestone,
                "case_dir": str(case_dir),
                "packet_sha256": existing_packet["packet_sha256"],
            }

        review = {
            "approved_for_actor": True,
            "reviewer": self.reviewer,
            "review_note": review_note,
            "recipe_sha256": self.recipe["config_sha256"],
            "snapshot_sha256": srs.digest(snapshot),
        }
        packet = srs.prepare(
            self.catalog,
            self.root_id,
            self.recipe,
            snapshot,
            self.reviewed_sources,
            review,
            mode=mode,
        )
        srs.write_once(case_dir / "snapshot.json", snapshot)
        srs.write_once(packet_path, packet)

        ev = self.ledger.append(
            "milestone_packet_created",
            {
                "milestone": milestone,
                "root_id": self.root_id,
                "mode": mode,
                "checkpoint_id": snapshot["checkpoint_id"],
                "checkpoint_sha256": snapshot["checkpoint_sha256"],
                "processed_positions": snapshot["processed_positions"],
                "recipe_sha256": self.recipe["config_sha256"],
                "packet_sha256": packet["packet_sha256"],
            },
        )
        return {
            "triggered": True,
            "already_exists": False,
            "milestone": milestone,
            "case_dir": str(case_dir),
            "packet_sha256": packet["packet_sha256"],
            "lineage_event_sha256": ev["event_sha256"],
        }

    def record_lifecycle_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Append proposal, observation, failure, or revision record to the scientific lineage."""
        allowed = {
            "hypothesis_frozen",
            "recipe_proposed",
            "independent_observation",
            "experiment_failure_preserved",
            "scientific_revision",
            "followup_branch_proposed",
        }
        if event_type not in allowed:
            raise ValueError(f"unsupported lineage event type: {event_type}")
        return self.ledger.append(event_type, payload)
