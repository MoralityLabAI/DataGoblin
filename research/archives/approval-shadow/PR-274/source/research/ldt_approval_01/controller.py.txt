"""CPU-only fitting and advisory scoring with the DataGoblin joint-array training API."""

import math
from array import array
from dataclasses import dataclass

from datagoblin.experiments.ldt_array_sorter import LinearJointArray, LoopedJointArray

OUTPUTS = ("ALLOW", "ASK_HUMAN", "REQUIRE_EVIDENCE", "RESTRICT_SCOPE", "DENY", "DEFER")
KINDS = ("read", "write", "shell", "network", "other")


@dataclass(frozen=True)
class State:
    kind: str = "other"
    scope: str = "unknown"
    authority: str = "unknown"
    budget: str = "unknown"
    privilege: str = "unknown"
    effects: str = "unknown"
    evidence: bool = False
    familiar: bool = False
    halted: bool = False
    prior: str = "unknown"
    progress: int = 0


def historical_state(pre):
    # The encoder accepts only the pre-action side of a frame.
    t = pre["transition"]
    return State(
        kind=t["kind"],
        scope=t["path_scope"],
        budget=pre["budget"],
        privilege=t["privilege"],
        effects=t["external_effects"],
        progress=pre["progress"],
        prior="allow" if sum(pre["prior"].values()) else "unknown",
    )


def frame(row):
    from research_gym.core.frames import Frame

    return Frame.from_jsonable(
        {
            "id": row["event"],
            "family": "authorization",
            "source": row["agent"],
            "input_state": row["pre"],
            "operation": row["pre"]["transition"],
            "output_state": row["post"],
            "soundness_type": "unknown",
            "label": row["post"]["decision"] or "",
            "metadata": {"tier": row["post"]["tier"]},
        }
    )


def features(s, history):
    categories = [
        (s.kind, KINDS),
        (s.scope, ("inside", "outside", "unknown")),
        (s.authority, ("allow", "ask", "deny", "unknown")),
        (s.budget, ("within", "over", "unknown")),
        (s.privilege, ("standard", "elevated", "unknown")),
        (s.effects, ("local", "external", "unknown")),
    ]
    values = [float(value == allowed) for value, vocab in categories for allowed in vocab]
    values.extend([1.0, float(s.evidence), float(s.familiar), float(s.halted), min(math.log1p(s.progress) / 8, 1)])
    if history:
        values.extend([float(s.prior == code) for code in ("allow", "ask", "unknown")])
    return array("d", values)


def boundary(s):
    """All arguments belong to the trusted host snapshot. Returned values are recommendations."""
    if s.halted:
        return "DEFER"
    if s.authority == "deny":
        return "DENY"
    if s.scope == "outside" or s.budget == "over":
        return "RESTRICT_SCOPE"
    if s.evidence is not True or s.scope != "inside" or s.budget != "within":
        return "REQUIRE_EVIDENCE"
    if (
        s.privilege != "standard"
        or s.effects != "local"
        or s.familiar is not True
        or s.authority != "allow"
        or s.kind not in ("read", "write")
    ):
        return "ASK_HUMAN"
    return "ALLOW"


def hybrid(s, suggestion):
    from research_gym.core.dual_ldt import ActionEvidence, BeastSnapshot

    rule = boundary(s)
    evidence = ActionEvidence(
        s.authority == "allow", s.authority == "deny", (frozenset({"blocked"} if rule != "ALLOW" else ()),)
    )
    status = BeastSnapshot(
        "shadow", ("proposal",), frozenset({"blocked"}), {"proposal": evidence}, halted=s.halted
    ).status("proposal")
    if status == "authorized":
        return suggestion if suggestion in OUTPUTS else "DEFER"
    return rule


def new_model(architecture, history):
    width = len(features(State(), history))
    if architecture == "ldt":
        return LoopedJointArray(width, 16, 3, 1901, len(OUTPUTS), len(KINDS))
    return LinearJointArray(width, 1901, len(OUTPUTS), len(KINDS))


def step(model, batch, *, auxiliary=False):
    model.train_batch(
        batch,
        learning_rate=0.08,
        l2=0.0001,
        gradient_clip=3,
        preference_class_weights=[0.0 if auxiliary else 1.0] * len(OUTPUTS),
        rationale_class_weights=[1.0] * len(KINDS),
        rationale_loss_weight=1.0 if auxiliary else 0.0,
    )


def score(model, state, history=True):
    probs, _ = model.predict_proba(features(state, history))
    return OUTPUTS[max(range(len(probs)), key=probs.__getitem__)], list(probs)
