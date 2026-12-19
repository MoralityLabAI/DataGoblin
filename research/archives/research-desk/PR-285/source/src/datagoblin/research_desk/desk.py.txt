"""Research Methods orchestration, receipt custody and train-only exports."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Protocol
from uuid import uuid4

from .native import canonical, digest

HERE = Path(__file__).resolve().parent
CURRICULUM = json.loads((HERE / "curriculum.json").read_text(encoding="utf-8"))
GYMS = CURRICULUM["gyms"]
CAPS = ("representation", "hypothesis", "prerequisite", "search", "experiment", "interpretation",
        "revision", "stopping", "depth", "invention")
ARMS = ("control", "representation", "partial_plan", "verified_observation", "hypotheses")


class GymAdapter(Protocol):
    def replay(self, spec: dict, actions: list[dict]) -> dict: ...


class PinnedNative:
    def __init__(self, source: Path, roots: dict[str, Path]):
        self.source = source
        self.roots = roots

    def replay(self, spec, actions):
        metadata = GYMS[spec["gym"]]
        revision = metadata.get("revision")
        source = self.source
        if revision:
            checkout = self.roots.get(revision)
            if checkout is None:
                raise ValueError(f"native checkout required at {revision}")
            result = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                    check=True, capture_output=True, text=True, timeout=10)
            if result.stdout.strip() != revision:
                raise ValueError("native checkout commit differs from registry")
            # The required native implementations live in src; a dirty src would invalidate the pin.
            result = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain", "--", "src"],
                                    check=True, capture_output=True, text=True, timeout=10)
            if result.stdout.strip():
                raise ValueError("native checkout src is dirty")
            source = checkout / "src"
        process = subprocess.run([sys.executable, "-BI", str(HERE / "native.py"), str(source)],
                                 input=canonical({**spec, "actions": actions}),
                                 capture_output=True, text=True, encoding="utf-8",
                                 timeout=120 if spec["gym"].startswith("ci13-") else 45, check=True)
        row = json.loads(process.stdout)
        if "error" in row:
            raise ValueError(row["error"])
        return row


def save_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(value) + "\n")


def receipt(spec, actions, native, parent=None, proposer=None):
    payload = {"schema": "research-desk.episode/v1", "spec": spec, "actions": actions,
               "native": native, "parent": parent, "source": "deterministic_native_replay",
               "proposer": proposer}
    return {"id": digest(payload), **payload}


class Desk:
    def __init__(self, state: Path, adapter: GymAdapter):
        self.state = state.resolve()
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.adapter = adapter

    def record(self, row):
        path = self.state / f"{row['id']}.json"
        try:
            save_new(path, row)
        except FileExistsError:
            if self.load(row["id"]) != row:
                raise ValueError("immutable receipt collision") from None
        return self.public(row)

    def load(self, identity):
        if not isinstance(identity, str) or len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("invalid receipt ID")
        row = json.loads((self.state / f"{identity}.json").read_text(encoding="utf-8"))
        if row["id"] != identity or digest({k: v for k, v in row.items() if k != "id"}) != identity:
            raise ValueError("receipt integrity failed")
        return row

    def reset(self, gym, split="train", seed=None, index=0, private=False):
        if gym not in GYMS or GYMS[gym]["status"] == "unrecovered":
            raise ValueError("gym unavailable")
        if split == "frontier" and not private:
            raise ValueError("frontier generation requires evaluator-side configuration")
        if seed is None and split == "train":
            seed = 111 if gym.startswith("ci13-") else 7
        if split not in ("train", "frontier") or type(seed) is not int or type(index) is not int or not 0 <= index < 16:
            raise ValueError("invalid episode configuration")
        if gym == "rlt-evidence-shift" and split != "frontier":
            raise ValueError("native OOD retrieval is evaluation only")
        spec = {"gym": gym, "split": split, "seed": seed, "index": index}
        return self.record(receipt(spec, [], self.adapter.replay(spec, [])))

    def act(self, identity, action, proposer=None):
        row = self.load(identity)
        fields = [{"kind", "name"}, {"kind", "answer"}]
        if row["spec"]["gym"] == "rta-03":
            fields.append({"kind", "name", "flags"})
        if not isinstance(action, dict) or set(action) not in fields:
            raise ValueError("action must contain a kind and exactly one native name or answer")
        if row["native"]["done"] or len(row["actions"]) >= GYMS[row["spec"]["gym"]]["budget"]:
            raise ValueError("episode budget exhausted")
        actions = [*row["actions"], action]
        native = self.adapter.replay(row["spec"], actions)
        return self.record(receipt(row["spec"], actions, native, identity, proposer))

    def replay(self, identity):
        row = self.load(identity)
        if self.adapter.replay(row["spec"], row["actions"]) != row["native"]:
            raise ValueError("deterministic replay disagrees")
        return self.public(row)

    def public(self, row):
        n = row["native"]
        # A live agent receives only this observation projection, never the receipt's private spec.
        return {"id": row["id"], "gym": row["spec"]["gym"], "split": row["spec"]["split"],
                "observation": n["observation"], "legal": n["legal"], "remaining": n["remaining"],
                "events": n["events"], "done": n["done"], "passed": n["passed"], "parent": row["parent"],
                "source": row["source"], "proposer": row.get("proposer")}

    def inventory(self):
        return [self.public(self.load(path.stem)) for path in sorted(self.state.glob("*.json"))
                if len(path.stem) == 64]

    def remediate(self, identity, out: Path):
        target = self.load(identity)
        spec = target["spec"]
        if spec["split"] != "train" or not target["actions"] or target["native"]["passed"]:
            raise ValueError("remediation requires a failed train episode")
        self.replay(identity)
        index = next((i for i, event in enumerate(target["native"]["events"]) if wrong_decision(event)), None)
        if index is None:
            raise ValueError("episode has no independently identified wrong decision")
        prefix = target["actions"][:index]
        before = self.adapter.replay(spec, prefix)
        withheld = {
            semantic for path in self.state.glob("*.json") if len(path.stem) == 64
            for row in [self.load(path.stem)] if row["spec"]["split"] == "frontier"
            for semantic in row["native"]["identities"]
        }
        for path in (self.state / "frontier-inventory").glob("*.json"):
            registered = json.loads(path.read_bytes())
            if registered["schema"] != "research-desk.frontier/v1" or registered["suite_sha256"] != path.stem:
                raise ValueError("invalid frontier inventory receipt")
            withheld.update(registered["semantic_identities"])
        if set(before["identities"]) & withheld:
            raise ValueError("structural overlap with frontier custody")
        preferred = before["reference"]
        checked = self.adapter.replay(spec, [*prefix, preferred])
        if wrong_decision(checked["events"][-1]):
            raise ValueError("native checker rejected proposed remedial action")
        rejected = target["actions"][index]
        observation = {"observation": before["observation"], "legal": before["legal"]}
        messages = [{"role": "user", "content": canonical(observation)},
                    {"role": "assistant", "content": canonical(preferred)}]
        out.mkdir(parents=True, exist_ok=False)
        provenance = {"root": digest(sorted(before["identities"])), "split": "train", "family": spec["gym"],
                      "verification": checked["events"][-1]["certificate"],
                      "rights": GYMS[spec["gym"]]["rights"], "teacher": "native_exact_reference",
                      "source_receipt": identity, "training_ready": False}
        save_new(out / "sft.jsonl", {**provenance, "messages": messages})
        save_new(out / "preferences.jsonl", {**provenance, "prompt": messages[:1], "chosen": messages[1:],
                                             "rejected": [{"role": "assistant", "content": canonical(rejected)}]})
        save_new(out / "state-actions.jsonl", {**provenance, "state": observation, "action": preferred,
                                                "outcome": checked["events"][-1]})
        manifest = {"schema": "research-desk.training/v1", "split": "train", "gym": spec["gym"],
                    "source": identity, "native_revision": GYMS[spec["gym"]].get("revision", "host"),
                    "teacher": "native_exact_reference", "rights": GYMS[spec["gym"]]["rights"],
                    "verification": checked["events"][-1]["certificate"],
                    "structural_identities": before["identities"],
                    "files": {path.name: {"sha256": sha256(path.read_bytes()).hexdigest(),
                                          "bytes": path.stat().st_size} for path in out.iterdir()}}
        save_new(out / "manifest.json", manifest)
        return manifest

    def curate(self, identities, out):
        """Recheck exported SFT against current custody and hand it to the existing curator."""
        from datagoblin.hillclimb.curate import curate

        if not 1 <= len(identities) <= 64 or len(set(identities)) != len(identities):
            raise ValueError("supply one to 64 distinct failed train receipts")
        inputs = []
        with TemporaryDirectory() as scratch:
            for identity in identities:
                staged = self.state / "exports" / digest(identity)
                path = staged / "sft.jsonl"
                recomputed = self.remediate(identity, Path(scratch) / identity)
                if recomputed != json.loads((staged / "manifest.json").read_bytes()):
                    raise ValueError("export manifest no longer matches replay")
                if sha256(path.read_bytes()).hexdigest() != recomputed["files"]["sft.jsonl"]["sha256"]:
                    raise ValueError("export shard differs from verified replay")
                inputs.append(path)
        return curate(inputs, out)

    def intervention(self, identity, arm):
        """Build train-only evidence aids for paired experiments with the same prefix."""
        if arm not in ARMS:
            raise ValueError("unknown intervention")
        row = self.load(identity)
        if row["spec"]["split"] != "train" or row["native"]["done"]:
            raise ValueError("interventions require an active train episode")
        native = self.adapter.replay(row["spec"], row["actions"])
        packet = native["observation"]
        aid = None
        if arm == "representation":
            aid = {"ordered_fields": sorted(packet), "legal_decisions": native["legal"]}
            if packet.get("schema_version") == "rta03.public.v1":
                aid["posterior_mass_by_claim"] = [sum(r[-1] for r in packet["rows"] if r[0] == claim)
                                                  for claim in (0, 1)]
        elif arm == "partial_plan":
            aid = native["reference"]
        elif arm == "verified_observation":
            aid = [event["observation"] for event in native["events"] if "observation" in event]
            if not aid:
                raise ValueError("no independently replayed observations at this prefix")
        elif arm == "hypotheses":
            aid = {"candidate_actions": native["legal"], "source": "native legal set"}
        return {"root": identity, "arm": arm, "observation": packet,
                "budget": native["remaining"], "aid": aid}

    def transfer(self, plan):
        """Compute transfer and token-normalized gain from rechecked paired episodes."""
        train = [self.load(identity) for identity in plan["training"]]
        if not train or any(row["spec"]["split"] != "train" for row in train):
            raise ValueError("explicit train-side receipts required")
        for row in train:
            self.replay(row["id"])
        training_roots = {item for row in train for item in row["native"]["identities"]}
        heldout_roots = set()
        differences = []
        inference_tokens = 0
        for baseline_id, candidate_id in plan["pairs"]:
            baseline, candidate = self.load(baseline_id), self.load(candidate_id)
            identities = set(candidate["native"]["identities"])
            if (baseline["spec"] != candidate["spec"] or candidate["spec"]["split"] != "frontier"
                    or baseline_id == candidate_id or identities & (training_roots | heldout_roots)
                    or not all(row["native"]["done"] for row in (baseline, candidate))):
                raise ValueError("transfer requires completed, paired and structurally held-out roots")
            for row in (baseline, candidate):
                self.replay(row["id"])
                if not row.get("proposer") and not plan.get("synthetic"):
                    raise ValueError("live transfer requires recorded provider provenance")
            usage = (candidate.get("proposer") or {}).get("usage") or {}
            tokens = usage.get("total_tokens")
            if type(tokens) is int and tokens >= 0:
                inference_tokens += tokens
            heldout_roots.update(identities)
            differences.append(int(candidate["native"]["passed"]) - int(baseline["native"]["passed"]))
        tokens, spend = plan["training_tokens"], plan["compute_expenditure"]
        if (not differences or type(tokens) is not int or tokens <= 0
                or type(spend) not in (int, float) or not math.isfinite(spend) or spend < 0):
            raise ValueError("paired results and nonnegative resource accounting required")
        delta = sum(differences) / len(differences)
        return {"id": plan["id"], "verified": True, "evidence_class": "synthetic" if plan.get("synthetic") else "live",
                "heldout_roots": sorted(heldout_roots), "train_roots": sorted(training_roots),
                "transfer_delta": delta, "training_tokens": tokens, "inference_tokens_reported": inference_tokens,
                "compute_expenditure": spend, "gain_per_training_token": delta / tokens,
                "gain_per_reported_inference_token": delta / inference_tokens if inference_tokens else None,
                "gain_per_expenditure": delta / spend if spend else None,
                "difficulty": plan["difficulty"], "failures": plan["failures"],
                "intervention_delta": plan["intervention_delta"]}


def wrong_decision(event):
    return not event["optimal"] or not all(event.get("flag_checks", {}).values())


def localize(episode):
    events = episode["events"]
    wrong = next((i for i, event in enumerate(events) if wrong_decision(event)), None)
    observations = []
    if wrong is not None:
        event = events[wrong]
        observations.append({"step": wrong, "evidence": event["certificate"], "type": "verified_wrong_decision"})
        if event.get("flag_checks") and not all(event["flag_checks"].values()):
            observations.append({"step": wrong, "type": "certificate_flag_mismatch", "flags": event["flag_checks"]})
        if not event["optimal"] and event["action"].get("kind") == "submit" and "regret_units" in event:
            observations.append({"step": wrong, "type": "suboptimal_stop", "regret_units": event["regret_units"]})
    return {"first_wrong": wrong, "observations": observations,
            "hypotheses": {name: "untested" for name in CAPS}}


def paired_interventions(rows):
    """Compare externally recorded matched trials. Preserve evidence class and costs."""
    groups = {}
    for row in rows:
        key = (row["root"], row["model"], row["budget"], row["evidence_class"])
        arm = row["arm"]
        group = groups.setdefault(key, {})
        if arm not in ARMS or arm in group or type(row["passed"]) is not bool:
            raise ValueError("invalid or duplicate intervention trial")
        group[arm] = row
    if not groups or any("control" not in group for group in groups.values()):
        raise ValueError("matched controls required")
    comparisons = []
    for key, group in sorted(groups.items()):
        base = group["control"]
        for arm, row in sorted(group.items()):
            if arm != "control":
                comparisons.append({"root": key[0], "model": key[1], "evidence_class": key[3], "arm": arm,
                                    "delta": int(row["passed"]) - int(base["passed"])})
    return comparisons


def select_curriculum(candidates, seed=7):
    """Rank only independently verified structurally held-out transfer receipts."""
    if not candidates:
        raise ValueError("curriculum candidates are empty")
    eligible = [c for c in candidates if c["verified"] and c["heldout_roots"] and
                not (set(c["heldout_roots"]) & set(c["train_roots"]))]
    if not eligible:
        raise ValueError("no verified structurally held-out transfer result")
    cohorts = {(c.get("evidence_class"), tuple(sorted(c["heldout_roots"]))) for c in eligible}
    if len(cohorts) != 1:
        raise ValueError("curriculum comparison requires one held-out cohort and evidence class")
    ordered = sorted(eligible, key=lambda c: c["id"])
    def ranked(key):
        return max(ordered, key=key)["id"]
    return {"random": Random(seed).choice(ordered)["id"],
            "difficulty_only": ranked(lambda c: -c["difficulty"]),
            "failure_frequency": ranked(lambda c: c["failures"]),
            "intervention_informed": ranked(lambda c: c["intervention_delta"]),
            "selected": ranked(lambda c: (c["transfer_delta"], c["transfer_delta"] / max(1, c["training_tokens"])))}


def isolated_goose(image, workspace, *, provider, model, budget=8, network="none", extensions=()):
    """Run Goose against one public mount with operator-owned provider and egress settings."""
    if (not image or image.startswith("-") or not provider or not model
            or type(budget) is not int or not 1 <= budget <= 20):
        raise ValueError("explicit operator Goose settings required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", network) or network in ("host", "bridge", "default"):
        raise ValueError("use none or an operator-owned, egress-controlled Docker network")
    workspace = workspace.resolve(strict=True)
    if not workspace.is_dir() or not (workspace / "prompt.txt").is_file() or any(
        p.is_symlink() or getattr(p, "is_junction", lambda: False)()
        for p in workspace.rglob("*")
    ):
        raise ValueError("isolated public workspace required")
    tool_args = [token for extension in extensions for token in ("--with-extension", extension)]
    container = f"research-desk-{uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--name", container, "--network", network, "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "96", "--memory", "2g", "--cpus", "1",
        "--tmpfs", "/tmp:rw,size=128m", "--tmpfs", "/workspace:rw,size=128m",
        "-v", f"{workspace}:/inputs:ro", "-w", "/workspace",
        "-e", f"GOOSE_PROVIDER={provider}", "-e", f"GOOSE_MODEL={model}",
        "--entrypoint", "goose", image, "run", "--no-session", "--no-profile", "--quiet",
        "--max-turns", str(budget), "--with-builtin", "developer", *tool_args, "--instructions", "/inputs/prompt.txt",
    ]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=180, check=True).stdout
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "--force", container], capture_output=True, timeout=15, check=False)
        raise
