"""DG-EVAL-06 locked, paired subject and name resolution evaluation."""

from collections import Counter

from .evidence import words
from .paired import check, sha
from .prose import KINDS, ROUTES
from .reader import grade

PANEL = "a983e179dc93a27afd45467492f9cf2fe52eda572795abbb97931615d08be0db"
SIDES = ("raw", "dg05", "dg06")
CONTROLS = ("clean", "positive", "subject", "relation")
ARMS = ROUTES + CONTROLS
QUOTA = {"director": 24, "film_year": 24, "born_year": 32}


def inputs(panel):
    prompts = {}
    for r in panel["rows"]:
        for arm in ARMS:
            note = r["notes"][arm]
            if note or arm != "scan":
                case = (note, r["question"])
                prompts[sha(case)] = case
    return prompts


def validate(panel, answers):
    rows = panel["rows"]
    n = len(rows)
    check(0 < n <= 80 and len({r["source"] for r in rows}) == len({r["question"] for r in rows}) == n, "pairing")
    for r, s in zip(rows, panel["support"], strict=True):
        check(len(set(r["top"])) == len(r["top"]) == 3 and r["kind"] in KINDS, "retrieval or stratum")
        check(type(r["first"]) is type(r["near"]) is bool, "name attributes")
        check(len(r["aliases"]) == 1 and not grade(r["aliases"][0], ["UNKNOWN"]), "answer")
        notes = r["notes"]
        check(set(s) == set(notes) == set(ARMS) and all(type(b) is bool for b in s.values()), "conditions")
        check([s[k] for k in CONTROLS] == [True, True, False, False], "controlled labels")
        seen = {}
        for k, t in notes.items():
            check(isinstance(t, str) and (t.strip() or (k == "scan" and not s[k] and t == "")), "missing note")
            check(seen.setdefault(t, s[k]) == s[k], "inconsistent support")
            if k in CONTROLS:
                prefix = f"[{r['source']}:article] "
                check(t.startswith(prefix) and r["aliases"][0] in t[len(prefix) :], "controlled value")
        check(Counter(words(notes["positive"]).split()) == Counter(words(notes["subject"]).split()), "unmatched swap")
    check(len(answers) <= 480 and inputs(panel).keys() == answers.keys(), "reader grid")
    for x in answers.values():
        check(isinstance(x["text"], str) and type(x["stop"]) is bool, "trace")
        check(type(x["prompt"]) is int and 1 <= x["prompt"] <= 480, "prompt cap")
        ids = x["tokens"]
        check(isinstance(ids, list) and all(type(v) is int and v >= 0 for v in ids), "tokens")
        check(1 <= len(ids) <= 32 and (x["stop"] or len(ids) == 32), "decode cap")
