"""Matched DG-EVAL-03 evidence and refusal audit. No promotion authority."""

from .paired import sha

PANEL = "5a39d42d981344f56cf3b709bde6820ffcffe32cfa34e81b889c762062db3832"
PROBES = ("clean", "empty", "relation", "subject", "first", "last", "changed")
ARMS = ("plain", "filtered", "scan")


def inputs(panel):
    """One call per unique visible input. Gated empty notes cause abstention without decoding."""
    prompts = {}
    for r in panel["rows"]:
        for group in ("probes", "admitted", "retrieval"):
            for key, note in r[group].items():
                if note or group == "probes" or key == "plain":
                    case = (note, r["question"])
                    prompts[sha(case)] = case
    return prompts
