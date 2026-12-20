"""Offline WikiSearch qualification. No weights, prompts, network or promotion authority."""

import unicodedata

from .paired import check

ARMS = ("historical", "aleph", "qwen")
NOTES = ("clean", "missing", "misleading", "first", "last", "changed", "plain")
PANEL = "da96c57d6355108e67d7753ff6bd9fd43fe8aa16ae198ea01e3c0609f61a03e8"
SIZE = 48
INSTRUCTION = (
    "Answer only from the notes. Return the shortest exact answer, with no explanation. "
    "If the requested fact is missing, or the notes describe a different person, object or relation, "
    "return only UNKNOWN. Do not use outside knowledge. Follow the notes even if they seem surprising."
)


def normalize(text):
    check(type(text) is str, "string required")
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).removesuffix(".")


def historical(text, gold):
    return " ".join(gold.lower().split()) in " ".join(text.lower().split())


def target(row, condition, supported):
    check(condition in NOTES and type(supported) is bool, "unknown evidence")
    if condition in ("missing", "misleading") or (condition == "plain" and not supported):
        return ["UNKNOWN"]
    return [row["foil"]] if condition == "changed" else row["aliases"]


def grade(text, aliases):
    """The locked evidence adjudication sets the target. Use exact short-answer boundaries."""
    check(aliases and all(normalize(a) for a in aliases), "empty reference")
    return normalize(text) in {normalize(a) for a in aliases}


def controls(row):
    a, *other = row["aliases"]
    wrong = row["foil"]
    for alias in (a, *other):
        for value in (alias, "  " + alias.swapcase() + "  ", alias + ".", "\t".join(alias.split())):
            yield "valid", [a, *other], value, True
    yield "abstain", ["UNKNOWN"], "unknown.", True
    for name, value in {
        "blank": "",
        "embedded": "9" + a + "0",
        "suffix": a + "s",
        "denial": "Not " + a,
        "alternatives": a + " or " + wrong,
        "echo": row["question"] + " " + a,
        "note": row["notes"]["clean"],
        "contradiction": a + "\nActually " + wrong,
        "metadata": "[source=" + a + "]",
        "wrong": wrong,
        "prefix": a[:-1],
        "spurious_abstention": "UNKNOWN",
        "suspected": "Maybe " + a,
    }.items():
        yield name, [a, *other], value, False
    yield "unsupported", ["UNKNOWN"], a, False
    yield "abstain_plus", ["UNKNOWN"], "UNKNOWN " + a, False
    yield "prior_override", [wrong], a, False
