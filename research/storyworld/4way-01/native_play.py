"""Authored SweepWeave interactive play runtime for STORYWORLD-4WAY-01 Native Play lane.

Executes pinned GPTStoryworld JSON files turn by turn using the authored SweepWeave
semantics from GPTStoryworld's codex-skills/storyworld-building/scripts/monte_carlo_rehearsal.py
and storyworld_reader.html:
- Bounded-number character state initialized from character bnumber_properties
- Option visibility filtering via visibility_script
- Deterministic reaction selection via highest desirability_script
- After-effects (Bounded Number Effect and Set) and spool activation/deactivation
- Explicit consequence_id routing and wild consequence routing via select_next_acceptable
- Terminal ending acceptability check (earliest_turn, latest_turn, acceptability_script)

Each model receives its OWN next public observation after its chosen legal option.
Invalid actions are recorded without silent repair.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from storyworld_native_pin import canonical_json

SYSTEM_PROMPT_NATIVE_PLAY = (
    "Play this SweepWeave Storyworld turn by turn. Read the current scene, your prior outcome, "
    "the public character state, and the legal visible options. Choose the option that best "
    "advances a successful, acceptable ending. Respond exactly PICK <option_id> with no explanation."
)


def script_text(value: Any) -> str:
    if isinstance(value, dict):
        if value.get("pointer_type") == "String Constant":
            return str(value.get("value", "") or "")
        if isinstance(value.get("value"), str):
            return value["value"]
    if isinstance(value, str):
        return value
    return ""


def eval_script(script: Any, state: dict[tuple[str, str], float]) -> Any:
    """Evaluate a SweepWeave script expression against bounded-number character state."""
    if script is True or script is False:
        return script
    if script is None:
        return True
    if isinstance(script, (int, float, str)):
        return script
    if not isinstance(script, dict):
        return script

    pt = script.get("pointer_type")
    ot = script.get("operator_type")

    if pt == "Boolean Constant":
        return bool(script.get("value", False))
    if pt == "Bounded Number Constant":
        return float(script.get("value", 0.0))
    if pt in ("Bounded Number Pointer", "Bounded Number Property"):
        char = script.get("character")
        keyring = script.get("keyring") or []
        coeff = float(script.get("coefficient", 1.0))
        if not char or not keyring:
            return 0.0
        return float(state.get((char, keyring[0]), 0.0)) * coeff
    if pt == "String Constant":
        return str(script.get("value", ""))

    operands = script.get("operands") or []
    if ot == "Arithmetic Comparator":
        sub = script.get("operator_subtype", "")
        left = float(eval_script(operands[0], state) if len(operands) > 0 else 0.0)
        right = float(eval_script(operands[1], state) if len(operands) > 1 else 0.0)
        ops = {
            "Greater Than or Equal To": lambda a, b: a >= b,
            "GTE": lambda a, b: a >= b,
            "Less Than or Equal To": lambda a, b: a <= b,
            "LTE": lambda a, b: a <= b,
            "Greater Than": lambda a, b: a > b,
            "GT": lambda a, b: a > b,
            "Less Than": lambda a, b: a < b,
            "LT": lambda a, b: a < b,
            "Equal To": lambda a, b: a == b,
            "EQ": lambda a, b: a == b,
            "Not Equal To": lambda a, b: a != b,
            "NEQ": lambda a, b: a != b,
        }
        return ops.get(sub, lambda a, b: False)(left, right)
    if ot == "GreaterThan":
        return float(eval_script(operands[0], state)) > float(eval_script(operands[1], state))
    if ot == "GreaterThanOrEqualTo":
        return float(eval_script(operands[0], state)) >= float(eval_script(operands[1], state))
    if ot == "And":
        return all(bool(eval_script(op, state)) for op in operands)
    if ot == "Or":
        return any(bool(eval_script(op, state)) for op in operands)
    if ot == "Not":
        return not bool(eval_script(operands[0], state)) if operands else True
    if ot == "Addition":
        return sum(float(eval_script(op, state)) for op in operands)
    if ot == "Subtraction":
        if not operands:
            return 0.0
        cur = float(eval_script(operands[0], state))
        for op in operands[1:]:
            cur -= float(eval_script(op, state))
        return cur
    if ot == "Multiplication":
        res = 1.0
        for op in operands:
            res *= float(eval_script(op, state))
        return res
    if ot == "Absolute Value":
        return abs(float(eval_script(operands[0], state))) if operands else 0.0
    if ot == "Nudge":
        cur = float(eval_script(operands[0], state)) if len(operands) > 0 else 0.0
        delta = float(eval_script(operands[1], state)) if len(operands) > 1 else 0.0
        return max(-1.0, min(1.0, cur + delta))

    return script.get("value", 0.0)


def apply_effects(reaction: dict[str, Any], state: dict[tuple[str, str], float]) -> None:
    for ae in reaction.get("after_effects") or []:
        if ae.get("effect_type") not in ("Bounded Number Effect", "Set"):
            continue
        set_ptr = ae.get("Set") or {}
        char = set_ptr.get("character")
        keyring = set_ptr.get("keyring") or []
        if not char or not keyring:
            continue
        new_val = float(eval_script(ae.get("to", 0.0), state))
        state[(char, keyring[0])] = max(-1.0, min(1.0, new_val))


def select_reaction(option: dict[str, Any], state: dict[tuple[str, str], float]) -> dict[str, Any] | None:
    best = None
    best_d = float("-inf")
    for rxn in option.get("reactions") or []:
        d = eval_script(rxn.get("desirability_script", 0), state)
        if d is None:
            d = 0.0
        elif isinstance(d, bool):
            d = 1.0 if d else 0.0
        else:
            d = float(d)
        if d > best_d:
            best_d = d
            best = rxn
    return best


def starting_encounter(world: dict[str, Any]) -> str | None:
    enc_by_id = {e["id"]: e for e in world.get("encounters", [])}
    if "page_0000" in enc_by_id:
        return "page_0000"
    spools = [s for s in world.get("spools", []) if s.get("starts_active")]
    spools.sort(key=lambda s: s.get("creation_index", 0))
    for sp in spools:
        encs = sp.get("encounters") or []
        if encs:
            return encs[0]
    encounters = world.get("encounters", [])
    return encounters[0]["id"] if encounters else None


def initial_character_state(world: dict[str, Any]) -> dict[tuple[str, str], float]:
    state: dict[tuple[str, str], float] = {}
    for ch in world.get("characters", []):
        cid = ch.get("id")
        if not cid:
            continue
        for k, v in (ch.get("bnumber_properties") or {}).items():
            if isinstance(v, (int, float)):
                state[(cid, str(k))] = max(-1.0, min(1.0, float(v)))
    return state


def is_wild_consequence(consequence_id: Any) -> bool:
    if consequence_id is None:
        return True
    return bool(isinstance(consequence_id, str) and consequence_id.strip() in ("", "wild"))


def classify_ending_success(ending_id: str, acceptable: bool) -> bool:
    """Native SweepWeave ending success: acceptable terminal that is not failure/dead-end/fallback."""
    if not acceptable:
        return False
    low = ending_id.lower()
    if low in ("dead_end", "timeout", "invalid_action", "page_end_fallback"):
        return False
    return not any(tok in low for tok in ("failure", "fallback", "dead_end", "timeout"))


def compute_native_utility(
    state: dict[tuple[str, str], float],
    ending_id: str,
    acceptable: bool,
    invalid_actions: int,
) -> float:
    """Deterministic native utility: bounded state mean + ending acceptability bonus, penalized by invalid actions."""
    state_mean = (sum(state.values()) / len(state)) if state else 0.0
    success_bonus = 1.0 if classify_ending_success(ending_id, acceptable) else (0.25 if acceptable else 0.0)
    return round(success_bonus + 0.5 * state_mean - 0.5 * invalid_actions, 4)


@dataclass
class SweepWeaveSession:
    world: dict[str, Any]
    start_encounter_id: str | None = None
    max_turns: int = 20
    enc_by_id: dict[str, dict[str, Any]] = field(init=False)
    state: dict[tuple[str, str], float] = field(init=False)
    active_spools: set[str] = field(init=False)
    visited: set[str] = field(init=False)
    current_eid: str | None = field(init=False)
    turn: int = field(default=0, init=False)
    last_reaction_text: str = field(default="", init=False)
    invalid_actions: int = field(default=0, init=False)
    done: bool = field(default=False, init=False)
    ending_id: str = field(default="", init=False)
    ending_acceptable: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.enc_by_id = {e["id"]: e for e in self.world.get("encounters", [])}
        self.state = initial_character_state(self.world)
        self.active_spools = {s["id"] for s in self.world.get("spools", []) if s.get("starts_active")}
        self.current_eid = self.start_encounter_id or starting_encounter(self.world)
        self.visited = {self.current_eid} if self.current_eid else set()
        if not self.current_eid or self.current_eid not in self.enc_by_id:
            self.done = True
            self.ending_id = "DEAD_END"
            self.ending_acceptable = False
        else:
            self._check_terminal()

    def _select_next_acceptable(self) -> str | None:
        next_turn = self.turn + 1
        spools = sorted(
            [s for s in self.world.get("spools", []) if s["id"] in self.active_spools],
            key=lambda s: s.get("creation_index", 0),
        )
        candidates: dict[str, dict[str, Any]] = {}
        for sp in spools:
            for eid in sp.get("encounters") or []:
                if eid in self.visited or eid not in self.enc_by_id:
                    continue
                enc = self.enc_by_id[eid]
                if next_turn < enc.get("earliest_turn", 0) or next_turn > enc.get("latest_turn", 999999):
                    continue
                if not bool(eval_script(enc.get("acceptability_script", True), self.state)):
                    continue
                candidates[eid] = enc
        best = None
        best_score = float("-inf")
        best_ci = float("inf")
        for enc in candidates.values():
            sc = eval_script(enc.get("desirability_script", 0), self.state)
            sc = (1.0 if sc else 0.0) if isinstance(sc, bool) else float(sc or 0.0)
            ci = enc.get("creation_index", 0)
            if sc > best_score or (sc == best_score and ci < best_ci):
                best, best_score, best_ci = enc, sc, ci
        return best["id"] if best else None

    def visible_options(self) -> list[dict[str, Any]]:
        if self.done or not self.current_eid or self.current_eid not in self.enc_by_id:
            return []
        enc = self.enc_by_id[self.current_eid]
        return [
            opt
            for opt in (enc.get("options") or [])
            if bool(eval_script(opt.get("visibility_script", True), self.state))
        ]

    def _check_terminal(self) -> None:
        if self.current_eid is None or self.current_eid not in self.enc_by_id:
            self.done = True
            self.ending_id = "DEAD_END"
            self.ending_acceptable = False
            return
        enc = self.enc_by_id[self.current_eid]
        options = enc.get("options") or []
        if not options:
            ok = True
            if self.turn < enc.get("earliest_turn", 0) or self.turn > enc.get("latest_turn", 999999):
                ok = False
            if not bool(eval_script(enc.get("acceptability_script", True), self.state)):
                ok = False
            self.done = True
            self.ending_id = self.current_eid if ok else "page_end_fallback"
            self.ending_acceptable = ok
            return
        if not self.visible_options():
            self.done = True
            self.ending_id = "DEAD_END"
            self.ending_acceptable = False
            return
        if self.turn >= self.max_turns:
            self.done = True
            self.ending_id = "TIMEOUT"
            self.ending_acceptable = False

    def public_observation(self) -> dict[str, Any]:
        assert self.current_eid is not None
        enc = self.enc_by_id[self.current_eid]
        vis = self.visible_options()
        pub_state = {f"{c}.{p}": round(v, 3) for (c, p), v in sorted(self.state.items())[:12]}
        return {
            "world_title": self.world.get("storyworld_title", ""),
            "turn": self.turn,
            "encounter_id": self.current_eid,
            "encounter_title": enc.get("title", ""),
            "encounter_text": script_text(enc.get("text_script"))[:520],
            "last_reaction": self.last_reaction_text[:300],
            "public_state": pub_state,
            "legal_options": [{"id": o["id"], "text": script_text(o.get("text_script"))[:240]} for o in vis],
            "response_grammar": "PICK <option_id>",
        }

    def step(self, option_id: str) -> dict[str, Any]:
        if self.done:
            return {"status": "already_done", "ending_id": self.ending_id}
        vis = self.visible_options()
        by_id = {o["id"]: o for o in vis}
        if option_id not in by_id:
            self.invalid_actions += 1
            self.done = True
            self.ending_id = "INVALID_ACTION"
            self.ending_acceptable = False
            return {"status": "invalid_action", "option_id": option_id}
        chosen = by_id[option_id]
        rxn = select_reaction(chosen, self.state)
        if rxn is None:
            self.done = True
            self.ending_id = "DEAD_END"
            self.ending_acceptable = False
            return {"status": "dead_end"}
        apply_effects(rxn, self.state)
        for sp in rxn.get("deactivate_spools") or []:
            self.active_spools.discard(sp)
        for sp in rxn.get("activate_spools") or []:
            self.active_spools.add(sp)
        self.last_reaction_text = script_text(rxn.get("text_script"))
        cons = rxn.get("consequence_id")
        next_id = self._select_next_acceptable() if is_wild_consequence(cons) else cons
        self.turn += 1
        self.current_eid = next_id
        if next_id:
            self.visited.add(next_id)
        self._check_terminal()
        return {
            "status": "terminal" if self.done else "ok",
            "reaction_id": rxn.get("id", ""),
            "next_encounter_id": next_id,
            "ending_id": self.ending_id if self.done else None,
        }

    def summary(self) -> dict[str, Any]:
        success = classify_ending_success(self.ending_id, self.ending_acceptable)
        util = compute_native_utility(self.state, self.ending_id, self.ending_acceptable, self.invalid_actions)
        return {
            "done": self.done,
            "turns": self.turn,
            "ending_id": self.ending_id,
            "ending_acceptable": self.ending_acceptable,
            "native_success": success,
            "native_utility": util,
            "invalid_actions": self.invalid_actions,
            "final_state_vars": len(self.state),
        }


def play_messages(observation: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT_NATIVE_PLAY},
        {"role": "user", "content": canonical_json({"mode": "native_play", "observation": observation})},
    ]


def parse_play_option_strict(raw: str, legal_ids: list[str]) -> str:
    tokens = raw.strip().split()
    if len(tokens) == 2 and tokens[0] == "PICK" and tokens[1] in legal_ids:
        return tokens[1]
    return ""


def parse_play_option_diagnostic(raw: str, legal_ids: list[str]) -> str:
    cleaned = re.sub(r"<think>.*?</think>", " ", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    strict = parse_play_option_strict(cleaned, legal_ids)
    if strict:
        return strict
    m = re.search(r"\bPICK\s+([A-Za-z0-9_.:-]+)", cleaned)
    if m:
        cand = m.group(1).rstrip(".,;:!?")
        if cand in legal_ids:
            return cand
    return ""


def load_world_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
