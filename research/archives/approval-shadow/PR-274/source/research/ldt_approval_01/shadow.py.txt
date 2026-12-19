"""Emit a synthetic operator-selected SelfModels evidence envelope for the read-only GDK tool."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from custody import digest


def restore(path, checksum):
    import numpy as np
    from controller import new_model

    if digest(path) != checksum:
        raise ValueError("unexpected weight digest")
    model = new_model("ldt", True)
    params = json.loads(path.read_bytes())["ldt"]
    for name, expected in model.state_dict().items():
        if isinstance(expected, list):
            value = np.asarray(params[name], dtype=float)
            if value.shape != np.shape(expected) or not np.isfinite(value).all():
                raise ValueError("invalid fitted array")
            setattr(model, name, value)
        elif params[name] != expected:
            raise ValueError("incompatible model metadata")
    return model


def envelope(selfmodels, model, scenario):
    from controller import State, hybrid, score

    path = selfmodels / "apps/goose-gdk/bridge.py"
    spec = importlib.util.spec_from_file_location("gdk_bridge", path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    record = bridge.build(scenario, 6, 19)
    # The commitment automaton can signal stop; it conveys no filesystem or network authority.
    advice = []
    for event in record["commitment_trace"]:
        state = State(progress=event["t"], halted=event["state"] in ("cancelled", "violated"))
        prediction, _ = score(model, state)
        advice.append({"recommendation": hybrid(state, prediction), "decision_effect": "none"})
    record["authorization_shadow"] = advice
    return bridge.encode(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "hybrid_root", "selfmodels_root", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scenario", choices=("missed", "cancelled", "satisfied"), default="missed")
    args = parser.parse_args()
    sys.path[:0] = [str(args.hybrid_root.resolve()), str(Path(__file__).resolve().parents[2] / "src")]
    receipt = json.loads((args.run / "qualification.json").read_bytes())
    fitted = restore(args.run / "weights.json", receipt["weights_sha256"])
    data = envelope(args.selfmodels_root, fitted, args.scenario)
    with args.out.open("xb") as out:
        out.write(data)
