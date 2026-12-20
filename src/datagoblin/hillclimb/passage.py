"""Rank local prose spans using only a visible question and BM25's top three pages."""

import re

from .attribution import parse
from .evidence import words
from .resolution import canonical

MODEL = "9584abb6f4986a2bdc156615ebdabe7fb0eeee15158b87c39084230e6a556aa1"

SIGNAL = {
    "director": re.compile(r"\b(?:directed by|director (?:is|was)|directed the film)\b", re.I),
    "film_year": re.compile(
        r"\b(?:(?:is|was) an? (?:19|20)\d\d\b[^.!?]{0,90}?\bfilm|"
        r"(?:released|premiered|opened|debuted) (?:on |in )?[^.]{0,32}(?:19|20)\d\d)\b",
        re.I,
    ),
    "born_year": re.compile(r"\bborn (?:[^.!?]{0,48} )?(?:18|19|20)\d\d\b", re.I),
}
DISTRACTOR = re.compile(
    r"\b(?:sequel|remake|prequel|trailer|album|soundtrack|short about|adaptation of|"
    r"preview|tribute|biography|brother|sister|father|mother|relative|child|son|daughter|"
    r"never|unconfirmed|falsely|not|reissue|restoration)\b"
)
WIDTH = 360


def spans(body, kind):
    """Search paragraph openings and windows near the requested relation.

    Widen left context to a sentence boundary when possible. Also retain
    the opening so that a pronoun can keep its antecedent.
    """
    for paragraph in body.splitlines():
        text = paragraph.strip()
        if not text or text.startswith("#"):
            continue
        starts = {0}
        for m in SIGNAL[kind].finditer(text):
            pos = m.start()
            if pos < WIDTH - 85:
                continue
            left = max(0, pos - 230)
            boundary = max(text.rfind(mark, left, pos) for mark in (". ", "? ", "! "))
            starts.add(boundary + 2 if boundary >= 0 else text.find(" ", left, pos) + 1)
        for start in sorted(starts):
            yield text[start : start + WIDTH]


def feature(kind, topic, title, span):
    content = words(span)
    title = words(re.sub(r"\s*\([^()]*\)\s*$", "", title))
    match = SIGNAL[kind].search(span)
    prefix = words(span[: match.start()]) if match else content
    tokens = set(topic.split())
    whole = f" {topic} " in f" {prefix} "
    tail = prefix.rsplit(topic, 1)[-1].strip() if whole else prefix
    # A relative or a related work can precede the topic as well as follow it.
    relation_context = prefix.replace(topic, " ")
    other = bool(DISTRACTOR.search(relation_context))
    subject = title == topic
    name_parts = topic.split()
    bearer = bool(name_parts and name_parts[-1] in prefix.split()[:9] and tokens & set(prefix.split()[:5]))
    close = bool(whole and len(tail.split()) < 12)
    return [
        1,
        int(subject),
        int(bool(match)),
        int(whole),
        int(close),
        len(tokens & set(prefix.split())) / max(1, len(tokens)),
        int(other),
        int(bool(match and subject and whole and not other)),
        int(bool(match and subject)),
        int(bool(match and close and not other)),
        int(prefix.startswith(topic + " ") or prefix == topic),
        int(bool(re.search(r"\b(?:is|was) an?\b", prefix))),
        int(bool(match and subject and not other)),
        int(bool(match and subject and bearer and not other)),
        int(bool(match and subject and whole and prefix.startswith(topic) and not other)),
    ]


def ranked(weights, question, pages):
    if len(pages) > 3:
        raise ValueError("top-three budget")
    kind, topic = parse(canonical(question))
    if not topic or kind not in SIGNAL:
        return
    for page in pages:
        title = page["title"]
        for span in spans(page["content"], kind):
            vec = feature(kind, topic, title, span)
            yield sum(w * x for w, x in zip(weights, vec, strict=True)), title, span


def choose(model, question, pages):
    best = max(ranked(model["weights"], question, pages), key=lambda r: r[0], default=None)
    if best is None or best[0] < model["threshold"]:
        return ""
    _, title, span = best
    return cite(title, span)


def cite(title, span):
    return f"[{title.replace(' ', '_')}:article] {span}"


def lead(pages):
    if not pages or len(pages) > 3:
        raise ValueError("invalid page budget")
    first = pages[0]
    paragraph = next((s.strip() for s in first["content"].splitlines() if s.strip() and not s.startswith("#")), "")
    return cite(first["title"], paragraph[:WIDTH]) if paragraph else ""
