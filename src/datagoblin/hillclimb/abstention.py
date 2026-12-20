"""Answer-level verifier for a frozen WikiSearch generation. No reference or stratum input."""

import math
import re

from .evidence import ATTRIBUTES, STOP, render, words
from .reader import normalize

MODEL = "3ab9deca4d18e52c8789b44b481aba719115f4bfe379dcf63cee30bd6b6f7f70"
FRESH = "c98b32b0cf35582734f6c7712d98ca321c35200fc6b8245d309cd261bbb62712"
ORDER = "e53eeab2e6101443c9973de9ce832866706f2dd09a007a85df592cb8f8e0feb5"

SUBJECTS = STOP | {"year", "yearly", "premiere", "premiered", "just", "directed", "from", "locality", "original"}
RELATIONS = {
    "born_year": r"born|birth",
    "film_year": r"film|movie|released",
    "debut": r"premier\w*",
    "director": r"directed|director",
    **ATTRIBUTES,
}
CITATION = re.compile(r"\[([^\[\]\s:]+):[^\[\]\n]*\]", re.I)
INDIRECT = re.compile(
    r"\b(tribute|making of|sequel|trailer|remake|soundtrack album|stage version|"
    r"parent|father|mother|sister|daughter|son|brother|partner|reissue|retrospective)\b"
)
DENIAL = re.compile(r"\b(unknown|unlisted|omitted|not|never|incorrect|denied|rumored|unconfirmed)\b")


def relation(question):
    q = words(question)
    if "year" in q.split():
        for k in ("born_year", "debut", "film_year"):
            if re.search(r"\b(?:" + RELATIONS[k] + r")\b", q):
                return k
    if re.search(r"\b(directed|director)\b", q) and "photography" not in q:
        return "director"
    for key, pattern in ATTRIBUTES.items():
        if re.search(r"\b(?:" + pattern + r")\b", q):
            return key
    return None


def segments(note):
    """Keep abbreviations intact. Never use a passage ID, timestamp or label as the answer."""
    matches = list(CITATION.finditer(note))
    chunks = [("", note[: matches[0].start()] if matches else note)]
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(note)
        chunks.append((m[1], note[m.end() : end]))
    for source, chunk in chunks:
        for line in re.split(r"[\n|]", chunk):
            line = line.strip()
            if not line or re.match(r"^\**(?:Revision ID|Timestamp)\b", line):
                continue
            subject = source
            if " — " in line and ":" in line and not source:
                subject, line = line.split(" — ", 1)
            match = re.match(r"^([\w ]{2,36})\s*[:=]\s*(.*)$", line)
            if match:
                yield subject, words(match[1]), render(match[2])
            else:
                yield subject, "", render(line)


def positions(s, answer):
    return re.finditer(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", s)


def candidates(question, note, answer):
    query = words(question)
    predicate = relation(question)
    value = words(answer)
    if not value or predicate is None or normalize(answer) == "unknown" or len(value.split()) > 14:
        return
    cue = re.compile(r"\b(?:" + RELATIONS[predicate] + r")\b")
    names = set(cue.sub(" ", query).split()) - SUBJECTS
    year = predicate in ("born_year", "film_year", "debut")
    numeric = predicate in ("children", "runtime", "num_episodes")
    if (year and not re.fullmatch(r"(?:1|2)\d{3}", value)) or (numeric and not value.isdecimal()):
        return
    for source, label, raw in segments(note):
        content = words(raw)
        title = words(source)
        same = bool(title and f" {title} " in f" {query} ")
        overlap = len(names & set((title or content).split())) / max(1, len(names))
        for hit in positions(content, value):
            left = content[max(0, hit.start() - 90) : hit.start()].strip()
            right = content[hit.end() : hit.end() + 64].strip()
            nearby = left + " " + right
            context = label or nearby
            immediate = left.split()[-6:] + right.split()[:5]
            bound = bool(cue.search(label or " ".join(immediate)))
            # A year modifying the film itself, not just another date on the page.
            if predicate == "film_year":
                bound = bool(re.search(r"\b(?:is|was) an?$", left) and re.search(r"\bfilm\b", right))
            if predicate == "born_year":
                bound = bool(
                    re.search(r"\bborn(?: \w+){0,4}$", left)
                    and not re.search(r"\b\d{4}\b", " ".join(left.split()[-4:]))
                )
            if predicate == "debut":
                bound = bool(
                    re.search(r"\bpremiered(?: \w+){0,8}$", left)
                    and not re.search(r"\b\d{4}\b", " ".join(left.split()[-5:]))
                )
            if predicate == "director":
                bound = bool(re.search(r"\bdirected by$", left))
            yield [
                1,
                int(same),
                overlap,
                int(bool(cue.search(context))),
                int(bound),
                int(bool(label)),
                int(not left),
                int(bool(DENIAL.search(nearby))),
                int(bool(INDIRECT.search(nearby))),
                int(value == content),
                int(
                    bool(
                        re.search(
                            r"\b(?:also|later|alongside|another|attended|visited|review|includes|including)$", left
                        )
                    )
                ),
                int(bool(title)),
            ]


def score(weights, question, note, answer):
    return max(
        (sum(w * f for w, f in zip(weights, x, strict=True)) for x in candidates(question, note, answer)),
        default=-math.inf,
    )


def decide(model, question, note, answer):
    if normalize(answer) == "unknown":
        return answer
    return answer if score(model["weights"], question, note, answer) >= model["threshold"] else "UNKNOWN"
