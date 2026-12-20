"""Custodian candidate generator. These witnesses never go into the runtime decision code."""

import re

from datagoblin.hillclimb.evidence import fields, render, words

ASK = {
    "capital": "What is the capital of @?",
    "birth_place": "Where was @ born? Give the first locality.",
    "death_place": "Where did @ die? Give the first locality.",
    "birth_name": "What was the full birth name of @?",
    "distributor": "Which company distributed @?",
    "runtime": "What is the runtime in minutes of @? Use digits only.",
    "children": "How many children are listed for @? Use digits only.",
    "num_episodes": "How many episodes are listed for @? Use digits only.",
    "editing": "Who edited @? Give the full name.",
    "cinematography": "Who handled the cinematography of @?",
    "music": "Who composed the music for @?",
    "language": "What is the original language of @?",
    "born_year": "In which year was @ born? Give just the year.",
    "film_year": "What year is the film @ from? Give just the year.",
    "debut": "In which year did @ premiere? Give just the year.",
    "director": "Who directed the film @? Give the full name.",
}
PATTERNS = {
    "born_year": r"\bborn (?:[A-Z][a-z]+ \d{1,2},? |\d{1,2} [A-Z][a-z]+ )?((?:18|19|20)\d{2})\b",
    "film_year": r"\bis an? ((?:19|20)\d{2})\b[^.]{0,100}?\bfilm\b",
    "debut": r"\bpremiered (?:on |in )?[^.]{0,46}?\b((?:19|20)\d{2})\b",
    "director": (
        r"\bdirected by ((?:[A-Z][\w'\u2019.-]* ){1,3}[A-Z][\w'\u2019-]+)"
        r"(?=,|\.| and | from | based | with | starring )"
    ),
}


def values(key, value):
    if any(t in value for t in ("[", "]", "|", "{{", "}}", ";", "http", "&", "<", ">", "\n")):
        return []
    if key == "runtime":
        m = re.fullmatch(r"(\d{2,3}) minutes?", value)
        return [m[1]] if m else []
    if key in ("children", "num_episodes"):
        return [value] if value.isdecimal() else []
    if key.endswith("_place"):
        parts = value.split(", ")
        return [", ".join(parts[:j]) for j in range(1, len(parts) + 1)] if len(parts[0]) >= 3 else []
    if len(value) < 3 or len(value) > 58 or re.search(r"[(),/]| and |[a-z][A-Z][a-z]{2}", value):
        return []
    return [value.removesuffix(".")]


def candidates(page):
    content = page["content"]
    title = content.splitlines()[0].lstrip("# ").strip()
    if not title or len(title) > 76:
        return
    for k, v in fields(content):
        aliases = values(k, v)
        if aliases:
            yield "field", k, title, aliases, f"{k} = {v}"
    found = set()
    for raw in content[:7500].splitlines():
        line = raw.strip()
        if len(line) < 45 or line.startswith(("|", "#", "[", "{", "}", "*Revision")):
            continue
        t = render(line)
        for k, pat in PATTERNS.items():
            m = re.search(pat, t[:550])
            if m and k not in found and set(words(title.split("(")[0]).split()) & set(words(t[: m.start()]).split()):
                found.add(k)
                end = t.find(". ", m.end())
                witness = t[: end + 1 if end != -1 else m.end() + 80]
                if len(witness) <= 540:
                    yield "prose", k, title, [m[1]], witness
        if found:
            break
