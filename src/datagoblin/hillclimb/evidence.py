"""Private-input evidence ranking for explicit WikiSearch attributes, without a reference answer."""

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from .paired import check, sha

TRAIN = "e4166a07fbfe6db734de7226106bb59cc5cc41ea6e39983b4856ca1b08e21c00"
MODEL = "306d5d4e2f2820e07e6c8022c8c6e3db2409d1454c00aae5ff1a895bb7513646"
CONFIRM = "a0b7d8409109f521cf0e1ce5aafffe2d90982828c451ad5e7a88ef91a7c89205"
ATTRIBUTES = {
    "capital": r"capital",
    "children": r"children|kids|offspring",
    "num_episodes": r"episodes?|episode count",
    "birth_name": r"birth name|name at birth|born as|named at birth|original name|born under|given name|birthname",
    "death_place": r"death place|death|died?|dies|passed away",
    "distributor": r"distribut\w*|theatrical release by",
    "editing": r"editing|editors?|edited|edit|cut by",
    "cinematography": r"cinematograph\w*|director of photography|photography|shot by|filmed by|camera work",
    "music": r"music\w*|compos\w*|score\w*|soundtrack",
    "runtime": r"minutes?|running time|run time|runtime|duration|length|runs for|lasts for",
    "birth_place": r"birthplace|birth place|born|place of birth|birth",
    "language": r"languages?|tongue|spoken in",
}
LABELS = {k: k.replace("_", " ") for k in ATTRIBUTES}
LABELS.update(num_episodes="number of episodes", birth_place="place of birth", death_place="place of death")
STOP = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "been",
    "being",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "give",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "its",
    "just",
    "listed",
    "listing",
    "locality",
    "long",
    "many",
    "name",
    "named",
    "number",
    "of",
    "on",
    "only",
    "or",
    "provided",
    "recorded",
    "snapshot",
    "state",
    "the",
    "this",
    "to",
    "total",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whose",
    "with",
    "according",
    "alone",
    "answer",
    "full",
    "please",
    "first",
    "list",
    "original",
    "primary",
    "place",
    "location",
    "city",
    "town",
    "village",
    "country",
    "company",
    "firm",
    "person",
    "title",
    "film",
    "movie",
    "show",
    "series",
    "television",
    "work",
    "tv",
    "credits",
    "credited",
    "release",
    "released",
    "production",
    "handle",
    "handled",
    "wrote",
    "provide",
    "serve",
    "served",
    "performed",
    "data",
    "report",
    "entry",
    "return",
    "value",
    "noted",
    "attributed",
    "holds",
    "known",
    "count",
    "word",
    "short",
    "one",
    "english",
    "digits",
    "numeric",
    "use",
    "s",
}
REFERENCE = re.compile(r"\[([^\[\]\s:]+):[^\[\]\n]*\]")
RAW = re.compile(r"(?m)^[ \t]*\|[ \t]*(\w+)[ \t]*=[ \t]*([^\n|]+)")


def words(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("_", " "))
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def cue(text):
    text = words(text)
    for k, pattern in ATTRIBUTES.items():
        if re.search(r"\b(?:" + pattern + r")\b", text):
            return k
    return None


def render(value):
    # Source text has both Markdown links and split links like [Last](First)(First Last).
    def link(m):
        return m[3] or m[1]

    t = re.sub(r"\[([^\]]+)\]\(([^()]*)\)(?:\(([^()]+)(?: \([^()]*\))?\))?", link, value)
    return " ".join(t.replace("*", "").strip(" \t{}").split())


def fields(text):
    for k, v in RAW.findall(text[:3500]):
        if k in ATTRIBUTES and render(v):
            yield k, render(v)


def units(note):
    """Yield visible evidence, its local subject (when cited), and explicit attribute if present."""
    for chunk in re.split(r"(?=\[[^\[\]\s:]+:[^\[\]\n]*\])", note):
        ref = REFERENCE.match(chunk)
        title = ""
        if ref:
            title = ref[1].replace("_", " ")
            chunk = chunk[ref.end() :]
        for line in re.split(r"[\n|]", chunk):
            k, sep, val = line.partition("=")
            key = k.strip()
            if sep and key in ATTRIBUTES:
                yield title, key, render(val)
            elif not sep and len(line.strip()) > 2 and not line.strip().startswith(("*Revision", "---")):
                for sentence in re.split(r"(?<=[.?!])\s+(?=[A-Z])", line):
                    yield title, None, render(sentence)


def features(question, title, key, line):
    q = words(question)
    text = words(line)
    attr = cue(q)
    known = key or cue(text)
    subject = words(title)
    remainder = re.sub(r"\b(?:" + ATTRIBUTES.get(attr, r"(?!)") + r")\b", " ", q)
    names = set(remainder.split()) - STOP
    proper = {words(w) for w in re.findall(r"[^\W_]+", question) if w[0].isupper() or w.isdigit()}
    # Preserve the case-bearing portion of a title amid paraphrased instructions.
    if proper & names:
        names &= proper
    # Names can consist entirely of function words.
    if not names:
        names = set(remainder.split()) - {"what", "is", "the", "of", "in", "was", "for"}
    observed = set((subject or text).split())
    ratio = len(names & observed) / max(1, len(names))
    anchor = bool(subject and f" {subject} " in f" {q} ")
    denial = bool(
        re.search(r"\b(no|not|never|unknown|unavailable|unconfirmed|unlisted|missing|omitted|redacted)\b", text)
    )
    indirect = (
        bool(
            re.search(
                r"\b(mother|father|brother|sister|cousin|neighbor|friend|sequel|prequel|remake|trailer|documentary|"
                r"tribute|biography|interview|podcast|translation|dubbed|adaptation|parody|spinoff|spin off)\b",
                text,
            )
        )
        if not key
        else False
    )
    return [
        1,
        int(bool(attr and known == attr)),
        ratio,
        int(anchor),
        int(denial),
        int(indirect),
        int(bool(names) and names <= observed),
        int(bool(key)),
        int(not known),
    ]


def probability(model, x):
    return float(1 / (1 + np.exp(-np.dot(model["weights"], x))))


def select(model, question, items):
    best = 0
    note = ""
    for title, k, value in items:
        if not value or not words(value) or value.endswith("\ufffd"):
            continue
        p = probability(model, features(question, title, k, value))
        if p > best and p >= model["threshold"]:
            best = p
            note = f"{title} — {LABELS[k]}: {value}" if k else value
    return note


def route(model, question, note):
    return select(model, question, units(note))


def search(model, question, note, pages):
    """Only top-three raw page text, in BM25 rank order. No gold page, relation or support bit."""
    check(len(pages) <= 3, "page budget")
    items = ((p["content"].splitlines()[0].lstrip("# "), k, v) for p in pages for k, v in fields(p["content"]))
    return select(model, question, items) or route(model, question, note)


def analogues(pages):
    for pid, page in pages.items():
        title = page["content"].splitlines()[0].lstrip("# ")
        if not title:
            continue
        for k, v in fields(page["content"]):
            if not 1 <= len(v) <= 80 or not words(v):
                continue
            q = f"What is the {LABELS[k]} of {title}?"
            other = next(a for a in ATTRIBUTES if a != k)
            yield pid, q, (title, k, v), 1
            yield pid, q, ("", None, f"{title} has {LABELS[k]} {v}."), 1
            yield pid, q, (title, other, v), 0
            yield pid, q, ("Separate entity", k, v), 0
            yield pid, q, ("", None, f"The {LABELS[k]} of another subject is {v}."), 0
            yield pid, q, ("", None, f"The {LABELS[k]} of {title} is unknown."), 0
            yield pid, q, ("", None, f"The {LABELS[k]} of a documentary about {title} is {v}."), 0
            yield pid, q, ("", None, f"{title} has an unrelated connection with {v}."), 0
            # A prose paraphrase with one extra content word, plus a title-sharing decoy.
            alt = f"Which {LABELS[k]} is reported for {title}?"
            yield pid, alt, ("", None, f"{LABELS[k].title()} for {title}: {v}"), 1
            yield pid, alt, (title, k, v), 1
            yield pid, alt, ("", None, f"{title} does not list the {LABELS[k]}."), 0
            yield pid, alt, ("", None, f"The {LABELS[k]} of the sequel to {title} is {v}."), 0
            if len(set(words(title).split()) - STOP) >= 2:
                relative = "Unrelated " + sorted(set(words(title).split()) - STOP)[-1]
                yield pid, q, ("", None, f"{relative} has {LABELS[k]} {v}."), 0
            yield pid, q, ("", None, f"{title} has {LABELS[other]} {v}."), 0


def fit(pages):
    check(sha(pages) == TRAIN and len(pages) == 813, "training custody")
    # Split by source within training. No confirmation data or predictions used.
    calibration_ids = set(sorted(pages)[::5])
    examples = list(analogues(pages))
    validation = np.array([p in calibration_ids for p, *_ in examples])
    x = np.asarray([features(q, *t) for _, q, t, _ in examples], dtype=float)
    y = np.array([b for *_, b in examples])
    a, b = x[~validation], y[~validation]
    weights = np.zeros(x.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-(a @ weights)))
        grad = a.T @ (p - b) + weights
        h = a.T @ ((p * (1 - p))[:, None] * a) + np.eye(len(weights))
        weights -= np.linalg.solve(h, grad)
    weights = np.round(weights, 8).tolist()
    proba = 1 / (1 + np.exp(-(x[validation] @ weights)))
    y = y[validation].astype(bool)
    candidates = []
    for t in range(5, 96, 5):
        pred = proba >= t / 100
        recall = float(pred[y].mean())
        fpr = float(pred[~y].mean())
        candidates.append((round(recall - 2 * fpr, 8), -abs(t - 50), t, recall, fpr))
    _, _, t, recall, fpr = max(candidates)
    model = dict(weights=weights, threshold=t / 100)
    metrics = dict(
        pages=len({p for p, *_ in examples}),
        fit=len(b),
        fit_positive=int(b.sum()),
        calibration=len(y),
        calibration_positive=int(y.sum()),
        recall=recall,
        false_positive_rate=fpr,
        threshold=t / 100,
        model_sha256=sha(model),
    )
    return model, metrics


def write(path, value):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
