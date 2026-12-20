"""Offline DG-EVAL-04 matched refusal study with digest-locked inputs."""

from .paired import sha

PANEL = "2b8038d2522fbfa6bd4f93a91deb18ac1fb5cb65e3f1038801572ba650755870"
ARMS = ("plain", "filter03", "scan", "clean", "distractor")


def inputs(panel):
    """No truth, witness class, model prediction or support bit is passed to the decoder."""
    cases = {}
    for r in panel["rows"]:
        for arm in ARMS:
            note = r["notes"][arm]
            if note or arm not in ("filter03", "scan"):
                case = (note, r["question"])
                cases[sha(case)] = case
    return cases
