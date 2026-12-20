"""Paired offline attribution on the registered DG-EVAL-05 prose panel."""

from .paired import sha

PANEL = "4ab9c1579327a5de53f6ac56f83ba8442a7ca9f2f937c35df1083c118dec777e"
CONTROLS = ("clean", "subject", "relation")
ROUTES = ("plain", "scan")
ARMS = ROUTES + CONTROLS


def inputs(panel):
    prompts = {}
    for row in panel["rows"]:
        for arm in ARMS:
            note = row["notes"][arm]
            if note or arm != "scan":
                key = (note, row["question"])
                prompts[sha(key)] = key
    return prompts
