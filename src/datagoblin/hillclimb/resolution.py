"""Resolve the local bearer before allowing a frozen reader answer through."""

import math
import re

from .abstention import CITATION, positions
from .attribution import DATE, DENIED, parse
from .evidence import render, words
from .reader import normalize

MODEL = "e6710f4613bb75627ad356e2d069375808c95903c3b9401e672cd77638a6edcb"
FORMS = {
    "born_year": "In which year was @ born? Give just the year.",
    "film_year": "What year is the film @ from? Give just the year.",
    "director": "Who directed the film @? Give the full name.",
}
QUOTED = re.compile(r'"([^"\n]+)"')
INDIRECT = re.compile(
    r"\b(?:mother|father|son|daughter|sister|brother|cousin|child|friend|wife|husband|associate|"
    r"sequel|prequel|remake|advert\w*|trailer|poster|review|stage|production of|adaptation|spin off|"
    r"exhibit\w*|exhibition|screening|soundtrack|tribute|commercial|costume|photo\w*|campaign|"
    r"play|interview|promo\w*|documentary about|biography|press|launch|edition|archive|party)\b"
)
AUX = re.compile(r"\b(?:is|was|has been|had been|were|being|who|which|itself|also|originally|then|first|the film)\b")
CLAUSE = re.compile(r"(?<=[?!;])\s+|(?<=[a-z0-9)]\.)\s+(?=[A-Z])|\n+|\|")
PROPER = re.compile(r"\b[A-Z][\w'\-]+")
RELATION = {
    "born_year": re.compile(r"\b(?:born|birth(?: year)?)\b", re.I),
    "film_year": re.compile(r"\b(?:(?:is|was) an?|released|premiered|debuted|came out|opened)\b", re.I),
    "director": re.compile(r"\b(?:directed|director|direction)\b", re.I),
}


def canonical(question):
    """One visible-text adapter for both verifiers. Never use a route, source, label or alias."""
    topics = QUOTED.findall(question)
    if not topics:
        return question if parse(question)[0] else ""
    if len(topics) != 1:
        return ""
    cues = set(words(QUOTED.sub(" ", question)).split())
    if cues & {"born", "birth", "birthyear"}:
        key = "born_year"
    elif cues & {"director", "directed", "direction"}:
        key = "director"
    elif cues & {"year", "date"} and cues & {"film", "movie", "release", "released", "premiere", "cinema"}:
        key = "film_year"
    else:
        return ""
    return FORMS[key].replace("@", topics[0])


def passages(note):
    hits = list(CITATION.finditer(note))
    yield "", note[: hits[0].start()] if hits else note
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(note)
        yield words(re.sub(r"_?\([^()]*\)$", "", m[1])), note[m.end() : end]


def links(kind, line, value):
    """Only propose spans near an explicit predicate. Keep the original prefix for name casing."""
    for rel in RELATION[kind].finditer(line):
        tail = words(line[rel.end() :])
        for hit in positions(tail, value):
            gap = tail[: hit.start()].strip()
            if len(gap.split()) > 18:
                continue
            after = tail[hit.end() :].strip()
            if kind == "born_year":
                direct = bool(re.fullmatch(DATE, gap + " " if gap else "")) or gap in {"was", "is", "in the year"}
                if re.fullmatch(r"in [a-z ]+ (?:on|in) (?:[a-z]+ \d{1,2}|\d{1,2} [a-z]+)", gap):
                    direct = True
            elif kind == "director":
                direct = gap in {"by", "was", "is", "of", "credit goes to", "from"}
            elif words(rel[0]).startswith(("is ", "was ")):
                noun = re.match(r"((?:\w+ ){0,10}?)(?:film|movie)\b", after)
                direct = (
                    not gap
                    and bool(noun)
                    and not re.search(
                        r"\b(?:of|in|on|for|to|article|essay|book|review|about|based|by|from|the|a)\b", noun[1]
                    )
                )
            else:
                direct = gap in {"", "in", "during"} or bool(re.fullmatch(DATE, gap + " "))
            yield line[: rel.start()], direct


def vector(kind, name, cited, raw, direct):
    # Remove a closed pronunciation gloss or alternate title, but keep an open birth parenthesis.
    prefix = re.sub(r"\([^()]*\)", " ", raw)
    text = words(prefix)
    parts = name.split()
    tokens = text.split()
    found = list(positions(text, name))
    # Reject embedded matches inside a longer capitalized name.
    if found:
        leading = len(text[: found[-1].start()].split())
        if leading and len(prefix.split()) == len(tokens):
            previous = prefix.split()[leading - 1]
            if PROPER.fullmatch(previous) and previous not in {"In", "For", "On", "Unlike", "As", "When", "The"}:
                found = []
    exact = bool(found)
    start = bool(exact and found[0].start() == 0)
    intro = bool(
        tokens
        and len(parts) > 1
        and parts[-1] in tokens[:8]
        and (parts[0] in tokens[:4] or tokens[0][:3] == parts[0][:3])
    )
    if exact:
        tail = text[found[-1].end() :].strip()
    elif intro:
        tail = " ".join(tokens[tokens.index(parts[-1]) + 1 :])
    else:
        tail = text
    short = not AUX.sub("", tail).strip()
    # The words after the last topic mention expose a competing proper name.
    remaining = len(tail.split())
    suffix = " ".join(prefix.strip().split()[-remaining:]) if remaining else ""
    competing = bool(PROPER.search(suffix))
    copula = bool(re.match(r"(?:(?:which|that) )?(?:is|was) (?:a|an|the) ", tail))
    credit = kind == "director" and copula and "film" in tail.split()
    pronoun = bool(re.fullmatch(r"(?:the |this )?(?:film|movie|it|he|she)(?: was| is)?", text))
    local = bool((exact or intro) and short)
    parenthetical = kind == "born_year" and "(" in raw and len(tokens) <= 10
    alias = bool(
        cited
        and parenthetical
        and len(parts) > 1
        and tokens
        and (
            (parts[-1] == tokens[-1] and (intro or exact or parts[0][:1] == tokens[0][:1]))
            or (start and remaining == 1 and competing and "," not in raw)
        )
    )
    indirect = bool(INDIRECT.search(tail if start else text))
    possessive = tail.startswith("s ")
    denial = bool(DENIED.search(tail))
    anchored = bool(local or (exact and credit) or (cited and pronoun) or alias)
    return [
        1,
        int(cited),
        int(exact),
        int(start),
        int(intro),
        int(local),
        int(alias),
        int(credit),
        int(cited and pronoun),
        int(competing),
        int(indirect),
        int(possessive),
        int(denial),
        int(direct),
        int(anchored and direct and not (denial or indirect or possessive)),
        int(remaining > 6),
        int(not text),
    ]


def vectors(question, note, answer):
    kind, name = parse(canonical(question))
    value = words(answer)
    if not name or not value or normalize(answer) == "unknown":
        return
    if kind != "director" and not re.fullmatch(r"[12]\d{3}", value):
        return
    for title, passage in passages(note):
        passage = re.sub(r"\([^()]{0,120};\s*(?=born\b)", "(", passage)
        antecedent = False
        for line in CLAUSE.split(passage):
            clean = render(line)
            for raw, direct in links(kind, clean, value):
                pronoun = bool(re.fullmatch(r"(?:the |this )?(?:film|movie|it)(?: was| is)?", words(raw)))
                yield vector(kind, name, antecedent if pronoun else title == name, raw, direct)
            antecedent = bool(re.match(re.escape(name) + r" (?:is|was) (?:an?|the) .{0,90}\bfilm\b", words(clean)))


def score(model, question, note, answer):
    return max(
        (sum(w * x for w, x in zip(model["weights"], row, strict=True)) for row in vectors(question, note, answer)),
        default=-math.inf,
    )


def decide(model, question, note, answer):
    if normalize(answer) == "unknown":
        return answer
    return answer if score(model, question, note, answer) >= model["threshold"] else "UNKNOWN"
