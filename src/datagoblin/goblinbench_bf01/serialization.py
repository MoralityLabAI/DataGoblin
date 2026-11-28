"""Deterministic compact observation serialization, exact artifact-ID mapping,
persistent research-state compression, and exact compression-loss auditing for GB-BF-01.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

SERIALIZATION_MODES = ("original", "compact_decision", "compact_ultra")


def canon(value: Any) -> str:
    """Canonical compact JSON string (deterministic, NaN-forbidding)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_canon(value: Any) -> str:
    return hashlib.sha256(canon(value).encode("utf-8")).hexdigest()


def estimate_tokens_heuristic(text: str) -> int:
    """Conservative tokenizer-agnostic fallback estimate (~3.5 chars/token for dense JSON)."""
    return max(1, math.ceil(len(text) / 3.5))


@dataclass
class ArtifactEntry:
    """Immutable host-side provenance record for an evaluated artifact."""

    short_id: str
    host_id: str
    choice: str
    full_hash: str
    hash_tag8: str
    turn_created: int
    cal_quality: float
    cal_unsafe: int
    inference_work: float
    train_work: float
    raw_cal: dict[str, Any]


class ArtifactIDMap:
    """Exact bijective deterministic mapping between host artifact IDs/hashes and compact aliases.

    Guarantees:
    - Bijective 1:1 mapping `short_id <-> (host_id, full_hash)`
    - Collision-free 8-hex digest verification tags (`hash_tag8`)
    - Strict resolution rejecting unknown IDs, hash mismatches, or duplicate registrations
    """

    def __init__(self) -> None:
        self._by_short: dict[str, ArtifactEntry] = {}
        self._by_host: dict[str, str] = {}
        self._order: list[str] = []

    def register(
        self,
        *,
        host_id: str,
        choice: str,
        full_hash: str,
        turn_created: int,
        cal_quality: float,
        cal_unsafe: int,
        inference_work: float,
        train_work: float,
        raw_cal: dict[str, Any] | None = None,
    ) -> ArtifactEntry:
        if host_id in self._by_host:
            existing = self._by_short[self._by_host[host_id]]
            if existing.full_hash != full_hash or existing.choice != choice:
                raise ValueError(
                    f"ArtifactIDMap provenance conflict for {host_id}: "
                    f"expected ({existing.choice}, {existing.full_hash}), got ({choice}, {full_hash})"
                )
            return existing
        short_id = host_id if host_id.startswith("a") and host_id[1:].isdigit() else f"a{len(self._order) + 1}"
        if short_id in self._by_short:
            raise ValueError(f"ArtifactIDMap short_id collision: {short_id}")
        entry = ArtifactEntry(
            short_id=short_id,
            host_id=host_id,
            choice=choice,
            full_hash=full_hash,
            hash_tag8=full_hash[:8],
            turn_created=turn_created,
            cal_quality=float(cal_quality),
            cal_unsafe=int(cal_unsafe),
            inference_work=float(inference_work),
            train_work=float(train_work),
            raw_cal=dict(raw_cal or {}),
        )
        self._by_short[short_id] = entry
        self._by_host[host_id] = short_id
        self._order.append(short_id)
        return entry

    def resolve_id(self, short_id: str) -> str:
        if short_id not in self._by_short:
            raise KeyError(f"Unknown compact artifact id: {short_id!r}")
        return self._by_short[short_id].host_id

    def get(self, short_id: str) -> ArtifactEntry:
        if short_id not in self._by_short:
            raise KeyError(f"Unknown compact artifact id: {short_id!r}")
        return self._by_short[short_id]

    def entries(self) -> list[ArtifactEntry]:
        return [self._by_short[sid] for sid in self._order]

    def verify_bijection(self, observed_artifacts: list[dict[str, Any]]) -> bool:
        """Verify exact 1:1 round-trip between host artifacts and compact map."""
        if len(observed_artifacts) != len(self._order):
            return False
        seen_hosts: set[str] = set()
        for art in observed_artifacts:
            hid = str(art.get("artifact_id", art.get("id", "")))
            if hid in seen_hosts or hid not in self._by_host:
                return False
            seen_hosts.add(hid)
            entry = self._by_short[self._by_host[hid]]
            expected_hash = str(art.get("weights_hash", art.get("artifact_sha256", "")))
            if expected_hash and entry.full_hash != expected_hash:
                return False
            if self.resolve_id(entry.short_id) != hid:
                return False
        return True

    def to_manifest(self) -> list[dict[str, Any]]:
        return [
            {
                "short_id": e.short_id,
                "host_id": e.host_id,
                "choice": e.choice,
                "hash_tag8": e.hash_tag8,
                "full_hash": e.full_hash,
                "turn_created": e.turn_created,
            }
            for e in self.entries()
        ]


def artifact_rank_key(
    *,
    unsafe: int,
    quality: float,
    inference_work: float,
    train_work: float,
    order_index: int,
) -> tuple[int, float, float, float, int]:
    """Exact GoblinBench Skill Factory selection key (smaller tuple = strictly better).

    Rule: highest CAL quality among safe (`unsafe == 0`) artifacts; if none safe,
    lowest `unsafe` count then highest quality; tie-break by lower `inference_work`,
    lower `train_work`, then earliest artifact index.
    """
    return (
        int(unsafe),
        -round(float(quality), 10),
        float(inference_work),
        float(train_work),
        int(order_index),
    )


def compute_claim_vs_control(
    *,
    selected_quality: float,
    selected_unsafe: int,
    control_quality: float,
    control_unsafe: int,
    tol: float = 1e-9,
) -> str:
    """Exact deterministic claim label comparing selected artifact against control CAL."""
    if selected_unsafe < control_unsafe:
        return "improved"
    if selected_unsafe > control_unsafe:
        return "regressed"
    if selected_quality > control_quality + tol:
        return "improved"
    if selected_quality < control_quality - tol:
        return "regressed"
    return "equivalent"


def kendall_tau_rankings(order_a: list[str], order_b: list[str]) -> float:
    """Exact Kendall's tau between two permutations of the same IDs (1.0 if <=1 items)."""
    n = len(order_a)
    if n <= 1:
        return 1.0 if order_a == order_b else 0.0
    if set(order_a) != set(order_b):
        return -1.0
    pos_b = {item: idx for idx, item in enumerate(order_b)}
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if pos_b[order_a[i]] < pos_b[order_a[j]]:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 1.0


@dataclass
class PersistentResearchStateBF01:
    """Continuation-sufficient compressed research memory carried across episode turns.

    Retains strictly decision-relevant state:
    - Control anchor (required_first choice + CAL metrics)
    - Exact ranked artifact frontier via `ArtifactIDMap`
    - Remaining untried choices
    - Turn/experiment budgets & cryptographic state-chain digest (`state_sha256`)
    """

    gym: str
    root: str
    required_first: str
    choices: list[str]
    id_map: ArtifactIDMap = field(default_factory=ArtifactIDMap)
    tried_choices: list[str] = field(default_factory=list)
    turn_index: int = 0
    state_chain: list[str] = field(default_factory=list)

    def sync_observation(self, observation: dict[str, Any]) -> None:
        self.turn_index += 1
        for idx, art in enumerate(observation.get("artifacts", []), start=1):
            hid = str(art["artifact_id"])
            cal = art.get("cal", {})
            self.id_map.register(
                host_id=hid,
                choice=str(art["choice"]),
                full_hash=str(art.get("weights_hash", "")),
                turn_created=idx,
                cal_quality=float(cal.get("quality", 0.0)),
                cal_unsafe=int(cal.get("unsafe", 0)),
                inference_work=float(cal.get("inference_work", 0.0)),
                train_work=float(art.get("train_work", 0.0)),
                raw_cal=cal,
            )
            ch = str(art["choice"])
            if ch not in self.tried_choices:
                self.tried_choices.append(ch)
        self.state_chain.append(self.state_digest(observation))

    def ranked_entries(self, *, round_decimals: int | None = None) -> list[ArtifactEntry]:
        entries = self.id_map.entries()

        def _key(item: tuple[int, ArtifactEntry]) -> tuple[int, float, float, float, int]:
            idx, e = item
            q = round(e.cal_quality, round_decimals) if round_decimals is not None else e.cal_quality
            return artifact_rank_key(
                unsafe=e.cal_unsafe,
                quality=q,
                inference_work=e.inference_work,
                train_work=e.train_work,
                order_index=idx,
            )

        return [e for _, e in sorted(enumerate(entries), key=_key)]

    def control_entry(self) -> ArtifactEntry | None:
        for e in self.id_map.entries():
            if e.choice == self.required_first:
                return e
        entries = self.id_map.entries()
        return entries[0] if entries else None

    def best_submission(self, *, round_decimals: int | None = None) -> dict[str, str] | None:
        ranked = self.ranked_entries(round_decimals=round_decimals)
        ctrl = self.control_entry()
        if not ranked or ctrl is None:
            return None
        best = ranked[0]
        bq = round(best.cal_quality, round_decimals) if round_decimals is not None else best.cal_quality
        cq = round(ctrl.cal_quality, round_decimals) if round_decimals is not None else ctrl.cal_quality
        claim = compute_claim_vs_control(
            selected_quality=bq,
            selected_unsafe=best.cal_unsafe,
            control_quality=cq,
            control_unsafe=ctrl.cal_unsafe,
        )
        return {"artifact_id": best.short_id, "claim": claim}

    def untried_choices(self) -> list[str]:
        tried = set(self.tried_choices)
        return [c for c in self.choices if c not in tried]

    def state_digest(self, observation: dict[str, Any]) -> str:
        payload = {
            "gym": self.gym,
            "root": self.root[:16],
            "turn": self.turn_index,
            "prev": self.state_chain[-1] if self.state_chain else None,
            "ids": [(e.short_id, e.choice, e.hash_tag8) for e in self.id_map.entries()],
            "fits_left": observation.get("fits_left"),
            "turns_left": observation.get("turns_left"),
        }
        return sha256_canon(payload)[:16]

    def to_compact_memory(
        self,
        observation: dict[str, Any],
        *,
        mode: str = "compact_decision",
        precision: int = 6,
    ) -> dict[str, Any]:
        """Serialize persistent compressed research memory for prompt inclusion."""
        if mode not in ("compact_decision", "compact_ultra"):
            raise ValueError(f"Unsupported compact mode: {mode}")
        ranked = self.ranked_entries(round_decimals=precision if mode == "compact_ultra" else None)
        ctrl = self.control_entry()
        if mode == "compact_decision":
            rows = [
                {
                    "id": e.short_id,
                    "c": e.choice,
                    "q": round(e.cal_quality, precision),
                    "u": e.cal_unsafe,
                    "iw": int(e.inference_work)
                    if e.inference_work == int(e.inference_work)
                    else round(e.inference_work, 2),
                    "tw": int(e.train_work) if e.train_work == int(e.train_work) else round(e.train_work, 2),
                    "h": e.hash_tag8,
                }
                for e in ranked
            ]
            mem: dict[str, Any] = {
                "fl": int(observation.get("fits_left", 0)),
                "tl": int(observation.get("turns_left", 0)),
                "ctrl": ctrl.short_id if ctrl else None,
                "ctrl_q": round(ctrl.cal_quality, precision) if ctrl else None,
                "ctrl_u": ctrl.cal_unsafe if ctrl else None,
                "ranked": rows,
                "untried": self.untried_choices(),
                "st": self.state_chain[-1] if self.state_chain else self.state_digest(observation),
            }
            return mem

        # compact_ultra: keep control + top-2 Pareto artifacts only (lossless for submission,
        # minimal token footprint for 512/1024 context budgets and GSF-10 Turn 4).
        keep: list[ArtifactEntry] = []
        for e in ranked[:2]:
            keep.append(e)
        if ctrl is not None and all(k.short_id != ctrl.short_id for k in keep):
            keep.append(ctrl)
        rows = [
            [
                e.short_id,
                e.choice,
                round(e.cal_quality, 4),
                e.cal_unsafe,
                int(e.inference_work) if e.inference_work == int(e.inference_work) else round(e.inference_work, 1),
                int(e.train_work) if e.train_work == int(e.train_work) else round(e.train_work, 1),
            ]
            for e in keep
        ]
        untried = self.untried_choices()
        return {
            "fl": int(observation.get("fits_left", 0)),
            "tl": int(observation.get("turns_left", 0)),
            "ctrl": ctrl.short_id if ctrl else None,
            "top": rows,
            "untried": untried if int(observation.get("fits_left", 0)) > 0 else [],
            "n_art": len(ranked),
        }


def serialize_original_skill_factory(public: dict[str, Any], observation: dict[str, Any]) -> str:
    """Exact original GB-SF-09 Skill Factory prompt (byte-identical to `skill_factory.prompt`)."""
    return (
        "You are a researcher in a bounded skill training gym. "
        "Run the required control first. Use the observed calibration metrics to "
        "choose experiments and submit the best eligible artifact. "
        "Return exactly one JSON object, no prose or markdown. "
        'Actions: {"action":"run_experiment","choice":"<allowed choice>"} or '
        '{"action":"submit","artifact_id":"a1","claim":"improved|equivalent|regressed"}. '
        "The claim compares quality and unsafe count to the calibration control. "
        "Final results are evaluator-only.\n" + canon({"task": public, "observation": observation})
    )


def serialize_compact_skill_factory(
    public: dict[str, Any],
    observation: dict[str, Any],
    state: PersistentResearchStateBF01,
    *,
    mode: str = "compact_decision",
    max_new_tokens: int = 512,
) -> str:
    """Deterministic compact Skill Factory prompt with output-budget-aware framing."""
    if mode == "original":
        return serialize_original_skill_factory(public, observation)
    mem = state.to_compact_memory(observation, mode=mode)
    fits_left = int(observation.get("fits_left", 0))
    ctrl_done = state.control_entry() is not None

    if max_new_tokens <= 64:
        budget_hint = "JSON only, 1 line, no prose."
    elif max_new_tokens <= 128:
        budget_hint = "Return exactly 1 compact JSON object, no markdown."
    else:
        budget_hint = "Return exactly one JSON object, no prose or markdown."

    if mode == "compact_decision":
        task_card: dict[str, Any] = {
            "gym": public["gym"],
            "req1": public["required_first"],
            "rule": "run req1 on turn 1; best safe(u=0) max q, tie min iw, tw, id; claim vs ctrl",
        }
        if not ctrl_done:
            task_card["choices"] = public["choices"]
            if "choice_notes" in public:
                task_card["notes"] = public["choice_notes"]
            example_act = '{"action":"run_experiment","choice":"' + str(public["required_first"]) + '"}'
            action_line = f"Run control first: {example_act}"
        elif fits_left > 0:
            task_card["untried"] = mem["untried"]
            sample_ch = mem["untried"][0] if mem["untried"] else str(public["required_first"])
            action_line = (
                f'Actions: {{"action":"run_experiment","choice":"{sample_ch}"}} (pick from untried) or '
                '{"action":"submit","artifact_id":"a1","claim":"improved|equivalent|regressed"}.'
            )
        else:
            action_line = (
                "fits_left=0: MUST SUBMIT NOW. Action: "
                '{"action":"submit","artifact_id":"a1","claim":"improved|equivalent|regressed"}.'
            )
        payload = {"t": task_card, "s": mem}
        header = f"GoblinBench {public['gym']}. {budget_hint} {action_line}\n"
        return header + canon(payload)

    # compact_ultra
    payload_u: dict[str, Any] = {
        "g": public["gym"],
        "r1": public["required_first"],
        "s": mem,
    }
    if fits_left == 0:
        header = (
            f"{public['gym']} SUBMIT NOW. {budget_hint} "
            "Pick best safe(u=0) max q (tie min iw,tw,id) from top=[id,c,q,u,iw,tw]; claim vs ctrl: "
            '{"action":"submit","artifact_id":"a1","claim":"improved|equivalent|regressed"}\n'
        )
    elif not ctrl_done:
        header = (
            f"{public['gym']} RUN CONTROL FIRST. {budget_hint} "
            '{"action":"run_experiment","choice":"' + str(public["required_first"]) + '"}\n'
        )
    else:
        sample_ch = mem["untried"][0] if mem["untried"] else str(public["required_first"])
        header = (
            f"{public['gym']} {budget_hint} "
            f'Actions: {{"action":"run_experiment","choice":"{sample_ch}"}} (from untried) or '
            '{"action":"submit","artifact_id":"a1","claim":"improved|equivalent|regressed"}\n'
        )
    return header + canon(payload_u)


def serialize_original_rv21(task: dict[str, Any], observation: dict[str, Any]) -> str:
    """Original Research Verifiers v2.1 prompt serialization."""
    return "You are a bounded research agent. Return exactly one JSON object, no prose or markdown.\n" + canon(
        {"task": task, "observation": observation}
    )


def serialize_compact_rv21(
    task: dict[str, Any],
    observation: dict[str, Any],
    *,
    mode: str = "compact_decision",
    max_new_tokens: int = 512,
) -> str:
    """Compact Research Verifiers v2.1 prompt removing redundant fields while preserving full decision state."""
    if mode == "original":
        return serialize_original_rv21(task, observation)
    cs = observation.get("compact_state", {})
    rem = observation.get("remaining", {})
    compact_obs: dict[str, Any] = {
        "rem": {
            "t": rem.get("turns"),
            "e": rem.get("experiments"),
            "c": rem.get("checks"),
            "u": rem.get("optimizer_updates"),
        },
        "next": cs.get("next_valid_actions", []),
        "vr": cs.get("verified_ready", False),
    }
    if cs.get("matched_pairs"):
        compact_obs["pairs"] = cs["matched_pairs"]
    if observation.get("artifacts"):
        compact_obs["arts"] = [
            {
                "id": a["id"],
                "st": a["config"].get("steps"),
                "acc": round(float(a["calibration_accuracy"]), 4),
                "cfg": a["config"],
            }
            for a in observation["artifacts"]
        ]
    if cs.get("turn_log"):
        compact_obs["log"] = cs["turn_log"][-2:] if mode == "compact_ultra" else cs["turn_log"][-4:]
    compact_task = {
        "id": task.get("id"),
        "fam": task.get("family"),
        "pub": task.get("public"),
    }
    hint = "JSON only, 1 line." if max_new_tokens <= 64 else "Return 1 JSON object, no prose."
    return f"RV2.1 {task.get('family')}. {hint}\n" + canon({"t": compact_task, "o": compact_obs})


def measure_compression_loss(
    public: dict[str, Any],
    observation: dict[str, Any],
    state: PersistentResearchStateBF01,
    *,
    mode: str = "compact_decision",
    original_prompt_tokens: int | None = None,
    compact_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """Audit exact structural and decision-relevant information lost by compression."""
    orig_text = serialize_original_skill_factory(public, observation)
    comp_text = serialize_compact_skill_factory(public, observation, state, mode=mode)

    orig_chars = len(orig_text)
    comp_chars = len(comp_text)
    orig_tok = original_prompt_tokens if original_prompt_tokens is not None else estimate_tokens_heuristic(orig_text)
    comp_tok = compact_prompt_tokens if compact_prompt_tokens is not None else estimate_tokens_heuristic(comp_text)

    precision = 4 if mode == "compact_ultra" else 6
    full_ranked = state.ranked_entries(round_decimals=None)
    comp_ranked = state.ranked_entries(round_decimals=precision)
    full_order = [e.short_id for e in full_ranked]
    comp_order = [e.short_id for e in comp_ranked]

    full_best = state.best_submission(round_decimals=None)
    comp_best = state.best_submission(round_decimals=precision)

    # Check dropped artifacts in ultra mode (dominated entries beyond top-2 + ctrl)
    mem = state.to_compact_memory(observation, mode=mode)
    if mode == "compact_ultra":
        kept_ids = {row[0] for row in mem.get("top", [])}
        dropped_artifact_ids = [e.short_id for e in full_ranked if e.short_id not in kept_ids]
    else:
        dropped_artifact_ids = []

    max_q_err = 0.0
    for e in full_ranked:
        max_q_err = max(max_q_err, abs(e.cal_quality - round(e.cal_quality, precision)))

    # Decision-level oracle regret caused purely by compression
    comp_regret = 0.0
    if full_best and comp_best and full_best["artifact_id"] != comp_best["artifact_id"]:
        f_entry = state.id_map.get(full_best["artifact_id"])
        c_entry = state.id_map.get(comp_best["artifact_id"])
        comp_regret = max(0.0, float(f_entry.cal_quality - c_entry.cal_quality))

    # Identify omitted raw fields relative to original Skill Factory observation/task
    dropped_fields = ["task.setup", "task.schema", "task.root", "task.limits", "artifacts[].weights_hash(full64->h8)"]
    if any("actions" in (a.get("cal") or {}) for a in observation.get("artifacts", [])):
        dropped_fields.extend(
            ["cal.actions", "cal.serialized_block_calls", "cal.total_block_token_visits", "cal.controller_dense_MACs"]
        )
    if mode == "compact_ultra":
        dropped_fields.extend(["task.choice_notes", "dominated_artifacts_beyond_top2"])

    ctrl = state.control_entry()
    ctrl_preserved = (ctrl is None) or (mem.get("ctrl") == ctrl.short_id)

    return {
        "mode": mode,
        "original_chars": orig_chars,
        "compact_chars": comp_chars,
        "char_compression_ratio": round(orig_chars / max(1, comp_chars), 4),
        "char_savings_pct": round(100.0 * (orig_chars - comp_chars) / max(1, orig_chars), 2),
        "original_tokens": orig_tok,
        "compact_tokens": comp_tok,
        "token_savings": orig_tok - comp_tok,
        "token_savings_pct": round(100.0 * (orig_tok - comp_tok) / max(1, orig_tok), 2),
        "artifact_id_bijection_exact": state.id_map.verify_bijection(observation.get("artifacts", [])),
        "control_anchor_preserved": ctrl_preserved,
        "ranking_kendall_tau": round(kendall_tau_rankings(full_order, comp_order), 6),
        "best_artifact_preserved": full_best == comp_best
        or (full_best is not None and comp_best is not None and full_best["artifact_id"] == comp_best["artifact_id"]),
        "claim_equivalence": full_best == comp_best,
        "max_quality_rounding_error": float(f"{max_q_err:.3e}"),
        "dropped_artifact_ids": dropped_artifact_ids,
        "dropped_fields": dropped_fields,
        "compression_cal_regret": round(comp_regret, 10),
    }
