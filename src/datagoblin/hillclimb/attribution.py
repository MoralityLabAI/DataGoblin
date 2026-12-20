"""Local subject and predicate attachment for the registered WikiSearch question families."""

import math
import re

from .abstention import positions, segments
from .evidence import words
from .reader import normalize

MODEL = "15f10fecf9480fa1282952439d924c321e583038339ed609cbc28a2317b0e756"
QUESTIONS = {
    "born_year": r"In which year was (.+) born\? Give just the year\.",
    "film_year": r"What year is the film (.+) from\? Give just the year\.",
    "director": r"Who directed the film (.+)\? Give the full name\.",
}
DATE = (
    r"(?:(?:on|in|circa|c|about|around|early|late) )?(?:\d{1,2} )?"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* )?(?:\d{1,2} )?"
)
KIN = re.compile(
    r"\b(?:father|daughter|mother|brother|son|sister|partner|cousin|friend|spouse|relative|child|uncle|aunt|wife|husband|parents?|grand\w+)\b"
)
OTHER = re.compile(
    r"\b(?:trailer|sequel|adaptation|prequel|remake|spinoff|version|tribute|featurette|commercial|"
    r"follow up|making of|soundtrack|interview|review|remaster|rerelease|restoration|edition)\b"
)
DENIED = re.compile(r"\b(?:no|not|never|denied|falsely|incorrectly|unconfirmed|allegedly)\b")


def parse(question):
    for k, pattern in QUESTIONS.items():
        m = re.fullmatch(pattern, question, re.I)
        if m:
            return k, words(re.sub(r"\s*\([^()]*\)\s*$", "", m[1]))
    return None, ""


def attachments(kind, left, right):
    """Yield the text before the predicate and the strength of the predicate-to-value link."""
    if kind == "born_year":
        for m in re.finditer(r"\bborn\b", left):
            gap = left[m.end() :].strip()
            yield left[: m.start()], bool(re.fullmatch(DATE, (gap + " ") if gap else ""))
    elif kind == "film_year":
        for m in re.finditer(r"\b(?:is|was) an?\b", left):
            yield left[: m.start()], not left[m.end() :].strip() and bool(re.match(r"(?:\w+ ){0,10}film\b", right))
    else:
        for m in re.finditer(r"\bdirected\b", left):
            yield left[: m.start()], left[m.end() :].strip() == "by"


def vectors(question, note, answer):
    kind, name = parse(question)
    val = words(answer)
    if not name or not val or normalize(answer) == "unknown":
        return
    if kind != "director" and not re.fullmatch(r"[12]\d{3}", val):
        return
    parts = name.split()
    for source, label, line in segments(note):
        title = words(re.sub(r"_?\([^()]*\)$", "", source))
        cited = title == name
        # Do not carry an article heading into a later sentence as its grammatical subject.
        for sentence in re.split(r"(?<=[?!;])\s+|(?<=[a-z0-9)]\.)\s+(?=[A-Z])", line):
            text = words(sentence)
            for hit in positions(text, val):
                left, right = text[: hit.start()].strip(), text[hit.end() :].strip()
                for raw, bound in attachments(kind, left, right):
                    prefix = raw.strip()
                    matches = list(positions(prefix, name))
                    full = bool(matches)
                    # Allow middle names and dates in a biographical lead.
                    tokens = prefix.split()
                    aligned = bool(
                        kind == "born_year"
                        and len(parts) >= 2
                        and tokens
                        and tokens[0] == parts[0]
                        and parts[-1] in tokens[:7]
                    )
                    surname = bool(kind == "born_year" and tokens and tokens[0] == parts[-1] and cited)
                    tail = prefix[matches[-1].end() :].strip() if full else prefix
                    if not full and (aligned or surname):
                        tail = " ".join(tokens[tokens.index(parts[-1]) + 1 :])
                    anchor = full or aligned or surname
                    indirect = bool((KIN if kind == "born_year" else OTHER).search(prefix))
                    rival = bool(
                        re.search(
                            r"\b(?:while|whereas|but|although|unlike|alongside|concerning|"
                            r"met|mentor|collaborator|who|another|s|whose|featur\w+|about|"
                            r"including|like|with|and (?!directed|produced|written|co)\w+ (?:\w+ )*was)\b",
                            tail,
                        )
                    )
                    if kind == "film_year" and "and" in tail.split():
                        rival = True
                    denial = bool(DENIED.search(tail))
                    short = set(tail.split()) <= {
                        "was",
                        "is",
                        "first",
                        "originally",
                        "also",
                        "written",
                        "produced",
                        "and",
                        "co",
                        "a",
                        "an",
                        "the",
                        "film",
                        "by",
                        "known",
                        "as",
                    }
                    intro = bool((full and matches[-1].start() == 0) or aligned or surname)
                    yield [
                        1,
                        int(cited),
                        int(anchor),
                        int(bound),
                        int(indirect),
                        int(denial),
                        int(short),
                        int(intro),
                        int(anchor and bound and not indirect and not denial and not rival),
                        int(bool(label)),
                        int(len(tail.split()) > 18),
                        int(rival),
                    ]


def score(model, question, note, answer):
    return max(
        (sum(w * f for w, f in zip(model["weights"], v, strict=True)) for v in vectors(question, note, answer)),
        default=-math.inf,
    )


def decide(model, question, note, answer):
    if normalize(answer) == "unknown":
        return answer
    return answer if score(model, question, note, answer) >= model["threshold"] else "UNKNOWN"
