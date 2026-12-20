"""Bind a proposed date or credit to a work using visible prose alone."""

import math
import re

from .attribution import DATE, DENIED, parse
from .evidence import render, words
from .reader import normalize
from .resolution import CLAUSE, canonical, passages

MODEL = "c092cc1783bccc32ecf302d34abd241fb9670eb85ecebd1f9bdfe118f6bd2e16"

# Film nouns name the requested object only with a topic anchor. Associated
# objects and events override a more distant title, including possessives.
MOVIE = r"(?:film|movie|feature|picture|motion picture|feature film|original film)"
RELATED = (
    r"(?:remake|reboot|prequel|sequel|follow up|spin off|short|documentary|adaptation|novel|book|"
    r"show|series|album|soundtrack|track|song|single|score|video|game|interview|podcast|trailer|"
    r"teaser|advert\w*|commercial|promo\w*|featurette|making of|exhibit\w*|remaster\w*|restor\w*|"
    r"reissue|rerelease|re release|edition|cut|version|screening|event|ceremony|festival|"
    r"gala|launch|party|celebration|tour|concert|performance|tribute|play|musical|opera|"
    r"production|campaign|review|article|account|biography|recording|opening night|staging|broadcast)"
)
HEAD = re.compile(rf"\b({RELATED}|{MOVIE}|titletoken)\b")
DEPS = re.compile(r"\b(?:of|to|about|for|on|from|after|based on|inspired by|promoting|featuring|called|entitled)\b")
CREDIT = (
    r"directed (?:by )?|(?:direction|director|directing credit|director credit) "
    r"(?:(?:is|was|went to|goes to|credited to|from|by|of) )?"
)
RELEASE = (
    r"(?:released|premiered|opened|debuted|came out|appeared in cinemas|first shown|first screened|release|premiere)"
)
YEAR = re.compile(rf"\b{RELEASE} (?:(?:was|is|took place|came|fell) )?{DATE}valuetoken\b")
LEAD = re.compile(rf"\b(?:is|was) an? valuetoken ((?:\w+ ){{0,10}}?){MOVIE}\b")
BY = re.compile(rf"\b(?:{CREDIT})valuetoken\b")
ACTIVE = re.compile(r"\bvaluetoken (?:also |personally )?(?:directed|helmed|was the director of|is the director of) ")
FRONT = re.compile(rf"\b(?:in {DATE}valuetoken |valuetoken )(.{{1,100}}?)\b{RELEASE}\b")


def arguments(kind, line):
    """Return a local subject/object and the predicate construction."""
    if kind == "director":
        for match in BY.finditer(line):
            prefix = line[: match.start()].strip()
            if not prefix:
                after = line[match.end() :].strip()
                if after.startswith(("titletoken ", "the film titletoken ", "the movie titletoken ")):
                    yield after.split("titletoken", 1)[0] + "titletoken", "front"
            else:
                yield prefix, "passive"
        for match in ACTIVE.finditer(line):
            if not DENIED.search(line[: match.start()]):
                yield line[match.end() :].split(" and ")[0].strip(), "active"
    elif kind == "film_year":
        for match in LEAD.finditer(line):
            if not re.search(r"\b(?:about|for|on|a|of|by|to|book|review|novel|essay|based|from)\b", match[1]):
                yield line[: match.start()].strip(), "lead"
        for match in YEAR.finditer(line):
            yield line[: match.start()].strip(), "date"
        for match in FRONT.finditer(line):
            if match.start() == 0:
                yield match[1].strip(), "front"


def attachment(subject, anchored, construction, prior=False):
    """Resolve the governing noun, keeping modifiers apart from competing heads."""
    if not subject or DENIED.search(subject):
        return
    heads = list(HEAD.finditer(subject))
    if not heads:
        if not (prior and re.fullmatch(r"(it|the)( was| is)?", subject)):
            return
        yield [1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1]
        return
    head = heads[-1]
    # A film title in a prepositional complement does not own the credit.
    while len(heads) >= 2:
        previous = heads[-2]
        between = subject[previous.end() : head.start()].strip()
        if re.fullmatch(RELATED, previous[0]) and (
            DEPS.fullmatch(between.removesuffix(" the")) or between in {"s", "of the film", "for the film"}
        ):
            heads.pop()
            head = previous
        else:
            break
    rest = subject[head.end() :].strip()
    left = subject[: head.start()].strip()
    title = head[0] == "titletoken"
    movie = bool(re.fullmatch(MOVIE, head[0]))
    direct = bool(
        re.fullmatch(
            r"(?:(?:itself|which|that|has|been|had|was|is|s|the|also|originally|first|officially|"
            r"initially|written|produced|co|created|conceived|edited|then|and|finally|theatrically|worldwide|"
            r"jointly|alone|own|internationally|first ever|credited|as|here|its|original)(?: |$))*",
            rest,
        )
    )
    explicit = "titletoken" in subject.split()
    linked = title or (movie and (anchored or explicit))
    other = not (title or movie) or bool(re.search(r"\b(?:other|another|different|second|new|later|next)$", left))
    if movie and re.search(r"\b(?:related|remastered|restored|companion|shorter|promotional|spin off)$", left):
        other = True
    if title and re.search(rf"\b{RELATED} (?:was |is )?{DEPS.pattern} (?:the )?(?:{MOVIE} )?$", left + " "):
        other = True
    if movie and re.search(r"\btitletoken (?:inspired|spawned|led to|is based on|preceded|was followed by)\b", left):
        other = True
    if construction == "active" and title and left and not re.fullmatch(rf"(?:the )?{MOVIE}", left):
        other = True
    if not linked and not other:
        return
    yield [
        1,
        int(title),
        int(movie),
        int(anchored),
        int(explicit),
        int(construction == "lead"),
        int(construction == "active"),
        int(not rest),
        int(other),
        int(direct),
        int(linked and direct and not other),
    ]


def vectors(question, note, answer):
    kind, name = parse(canonical(question))
    value = words(answer)
    if kind not in {"director", "film_year"} or not name or not value or normalize(answer) == "unknown":
        return
    if kind == "film_year" and not re.fullmatch(r"[12]\d{3}", value):
        return
    if kind == "director" and (value.isnumeric() or len(value.split()) > 7):
        return
    for citation, body in passages(note):
        prior = False
        for sentence in CLAUSE.split(render(body)):
            # A capitalized continuation suggests a partial personal name.
            if kind == "director" and re.search(r"(?i:\b" + re.escape(answer.strip()) + r")\s+[A-Z][\w-]+", sentence):
                prior = False
                continue
            sentence = re.sub(
                r", (?:a |an )?(?:film|movie) (?:produced|scored|written|edited) by [^,]{1,55}, (?=was directed)",
                " ",
                sentence,
            )
            line = words(re.sub(r"\([^()]*\)", " ", sentence))
            if {"titletoken", "valuetoken"} & set(line.split()):
                continue
            line = re.sub(rf"\b{re.escape(name)}\b", "titletoken", line)
            tagged = re.sub(rf"\b{re.escape(value)}\b", "valuetoken", line)
            for subject, construction in arguments(kind, tagged):
                yield from attachment(subject, prior or citation == name, construction, prior)
            prior = bool(re.match(r"titletoken (is|was) an? .{0,80}\b(film|movie)\b", line))


def score(model, q, n, a):
    # Never pass an explicitly competing work, regardless of fitted score.
    return max(
        (sum(w * x for w, x in zip(model["weights"], row, strict=True)) for row in vectors(q, n, a) if not row[8]),
        default=-math.inf,
    )


def decide(model, question, note, answer):
    if normalize(answer) == "unknown":
        return answer
    return answer if score(model, question, note, answer) >= model["threshold"] else "UNKNOWN"
