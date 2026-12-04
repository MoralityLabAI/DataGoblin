"""Evaluator-side bridge to pinned native graders. Executed in a separate interpreter."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path
from random import Random


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def native_rlt(gym, split, seed, index):
    from datagoblin.training_gym.rlt_gym import tasks

    native_split = "ood_test" if gym == "rlt-evidence-shift" else (
        "train" if split == "train" else "ordinary_test"
    )
    suite = tasks.generate_tasks(seed, per_family=4)
    task = [t for t in suite if t["family"] == "evidence_retrieval" and t["split"] == native_split][index]
    public = tasks.public_task(task)
    # Ignore file names, document order and root labels for split custody.
    semantic = {"query": public["input"]["query"], "documents": sorted(
        canonical({k: v for k, v in document.items() if k != "id"})
         for document in public["input"]["documents"]
    )}
    return public, [digest(semantic)], task, tasks.reference_answer(task), tasks.verify


def native_creative(gym, split, seed, index):
    from datagoblin.creative_induction import creativity

    # Confirmation is generated first by the native implementation.
    suite = creativity.generate(seed, per_kind=(4, 2, 4))
    native_split = "train" if split == "train" else "confirmation"
    kinds = ("abstraction",) if gym == "ci13-abstraction" else ("synthesis", "repair")
    task = [t for t in suite[native_split] if t["kind"] in kinds][index]
    return ({"prompt": creativity.prompt(task), "kind": task["kind"], "domain": task["domain"]},
            task["semantics"], task, task["answer"], creativity.score)


def native_rta(request):
    from datagoblin.training_gym.rlt_gym import rta03, rta03_verify

    split = "train" if request["split"] == "train" else "confirm"
    model, state, _ = rta03.generate(split, request["index"], namespace=str(request["seed"]))
    initial = rta03_verify.public_packet(model, state)
    random = Random(digest([request["seed"], request["index"], "rta03-evidence"]))
    # Sample one latent row at reset. Every purchased observation conditions this same world.
    latent = random.choices(model.rows, weights=state.weights, k=1)[0]
    events = []
    finished = False

    def flags():
        return {"factor_valid": rta03.factor_valid(model, state), "certified_stop": rta03.certified_stop(model, state)}

    for action in request["actions"]:
        if finished:
            raise ValueError("episode already terminated")
        scores, certificate = rta03_verify.verified_actions(model, state)
        name = action.get("name")
        if name not in scores or action.get("kind") not in ("buy", "submit"):
            raise ValueError("illegal acquisition or terminal action")
        index = next((i for i, exp in enumerate(model.experiments) if exp.name == name), None)
        if (index is None) != (action["kind"] == "submit"):
            raise ValueError("action kind conflicts with native decision")
        correct = scores[name] == max(scores.values())
        event = {"action": action, "optimal": correct, "regret_units": max(scores.values()) - scores[name],
                 "score_denominator": certificate["denominator"], "certificate": certificate["code"]}
        if "flags" in action:
            expected = flags()
            declared = action["flags"]
            event["flag_checks"] = {name: isinstance(declared, dict) and declared.get(name) is value
                                    for name, value in expected.items()}
        if index is None:
            finished = True
        else:
            chances = latent.later if state.used else latent.initial
            outcome = int(random.randrange(rta03.DEN) < chances[index])
            state = rta03.purchase(model, state, index, outcome)
            event["observation"] = outcome
        events.append(event)
    scores, receipt = rta03_verify.verified_actions(model, state)
    best = max(scores, key=scores.__getitem__)
    packet = rta03_verify.public_packet(model, state)
    return {"initial": initial, "observation": packet, "legal": [] if finished else sorted(scores),
            "events": events, "remaining": state.budget, "done": finished,
            "passed": finished and all(x["optimal"] and all(x.get("flag_checks", {}).values()) for x in events),
            "identities": [digest(initial)], "reference": {"kind": "buy" if best in {
                exp.name for exp in model.experiments
            } else "submit", "name": best, "flags": flags()}, "native_certificate": receipt["code"]}


def evaluate(request):
    gym, split, seed, index = (request[k] for k in ("gym", "split", "seed", "index"))
    if gym == "rta-03":
        return native_rta(request)
    loader = native_rlt if gym.startswith("rlt-") else native_creative
    public, identities, task, reference, verifier = loader(gym, split, seed, index)
    actions = request["actions"]
    if len(actions) > 1 or (actions and actions[0].get("kind") != "submit"):
        raise ValueError("only one submission is permitted")
    events = []
    if actions:
        result = verifier(task, actions[0]["answer"])
        events.append({"action": actions[0], "optimal": result.get("passed", result.get("pass", False)),
                       "certificate": result.get("code", result.get("status", "native"))})
    return {"initial": public, "observation": public, "legal": [] if actions else ["submit"],
            "events": events, "remaining": 1 - len(actions), "done": bool(actions),
            "passed": bool(events and events[0]["optimal"]), "identities": identities,
            "reference": {"kind": "submit", "answer": reference}}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    try:
        print(canonical(evaluate(json.load(sys.stdin))))
    except (ValueError, KeyError, IndexError, TypeError) as error:
        print(canonical({"error": f"{type(error).__name__}: {error}"}))
