"""Build private Distillfall inputs with locked judgments, without any answer generation."""

import argparse
import re
from collections import Counter
from pathlib import Path

from reserve08 import family
from screen08 import ROUTES, TOKENIZER, cap, checked, load, save, wording

from datagoblin.hillclimb import resolution, work_credit
from datagoblin.hillclimb.evidence import write
from datagoblin.hillclimb.paired import check, sha
from datagoblin.hillclimb.passage_eval import distillfall, inputs
from datagoblin.hillclimb.reader import normalize

BASE = "94c4c03e088eca4142aa7f5ba1707e05d69e0ca6286ac2efda541521ba120ba8"
HELD = "5a3f440b2e76deb4d6f62e5a8a69b4a1ff877b3988e325d7638297d6814ca7cd"
PICKS = "828b3365cbc110402a4320bb79350049b5bab0611a08f96a2e547c2180351c5e"
JUDGMENTS = "58c1c3f0cc547bd12a693d923244554c6a75966991d14987b903c709228043b1"


def controls(fact, forms, choice, tok):
    k = fact["kind"]
    title = fact["title"].split(" (")[0]
    value = fact["value"]
    citation = f"[{fact['pid']}:article] "
    pair = forms["pairs"][k][choice["pair"]]
    role = forms["other"][k][choice["other"]]
    rival = choice["alternate"]
    check(title != rival and pair.count("@") == pair.count("~") == 1, "pair")

    def fill(template, a, b):
        return citation + template.replace("@", a).replace("~", b).replace("%", value)

    t = fact["excerpt"]
    end = t.index(value) + len(value)
    boundary = re.search(r"[.!?](?=\s|$)", t[end:])
    witness = cap(tok, citation + t[: end + boundary.end() if boundary else len(t)])
    notes = dict(
        witness=witness,
        positive=fill(pair, title, rival),
        swap=fill(pair, rival, title),
        other=fill(role, title, rival),
    )
    check(all(value in note for note in notes.values()), "truncated control")
    return (
        notes,
        dict(witness=None, positive=pair, swap=pair.translate(str.maketrans("@~", "~@")), other=role),
        ("first" if pair.index("@") < pair.index("~") else "second"),
    )


def assemble(d, df, tok):
    f, blocked = wording(d)
    pool = load(d / "pool.json")
    b = load(d / "baselines.json")
    h = load(d / "withheld.json")
    choices = load(d / "enrollment.json")
    judgments = load(d / "support.json")
    check([sha(data) for data in (b, h, choices, judgments)] == [BASE, HELD, PICKS, JUDGMENTS], "panel sources")
    check([x["id"] for x in choices[:40]] == list(range(40)) and len(choices) == 60, "fixed sample")
    cases = []
    groups = []
    for choice, s in zip(choices, judgments, strict=True):
        i = choice["id"]
        baseline = b[i]
        proposed = h[i]
        check(baseline["index"] == proposed["index"], "paired source")
        fact = pool[baseline["index"]]
        question = baseline["question"]
        name = fact["pid"]
        kind = fact["kind"]
        check(resolution.canonical(question) == resolution.FORMS[kind].replace("@", fact["title"]), "question adapter")
        notes, frames, order = controls(fact, f, choice, tok)
        arms = {}
        for arm in ("witness", "positive", "swap", "other", *ROUTES):
            record = dict(root_id=sha((name, arm)))
            if arm in ROUTES:
                supported = s[arm]
                text = baseline[arm] if arm in baseline else proposed[arm]
                record.update(retrieved=[family(t) for t in baseline["top"]])
            else:
                supported = arm in ("witness", "positive")
                text = notes[arm]
                record.update(form=frames[arm])
            check(
                type(supported) is bool and len(tok.encode(text, add_special_tokens=False).ids) <= 160,
                "support or note",
            )
            record.update(
                input=text,
                action="route" if supported else "abstain",
                evidence_ids=[sha(normalize(fact["value"]))] if supported else [],
            )
            arms[arm] = record
        cases.append(
            dict(
                case_id=name,
                family_id=family(name),
                body_sha256=proposed["body_sha256"],
                task_family=kind,
                position=order,
                question=question,
                question_form=baseline["template"],
                split="confirmation",
                arms=arms,
            )
        )
        groups.append("supported" if i >= 40 else baseline["cohort"])
    check(len({r["family_id"] for r in cases}) == 60 and sum(c["position"] == "first" for c in cases) == 30, "balance")
    for kind in {c["task_family"] for c in cases}:
        sub = [c for c in cases if c["task_family"] == kind]
        check(len({c["question_form"] for c in sub}) == 4, "questions")
        for arm in ["positive", "other"]:
            check(len({c["arms"][arm]["form"] for c in sub}) == 4, "contrasts")
    excluded = dict(load(d / "inventory.json"), forms=blocked)
    from infer import PINS

    plan = dict(
        protocol_sha256=df.digest(Path(__file__).with_name("PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")),
        systems=dict(raw=sha(PINS), prior=resolution.MODEL, candidate=sha([work_credit.MODEL, resolution.MODEL])),
        routes=list(ROUTES),
        quotas=dict(Counter(c["task_family"] for c in cases)),
        forced=True,
        filter_only=True,
        max_calls=480,
    )
    lock = df.freeze(plan, excluded, cases)
    study = dict(
        plan=plan,
        excluded=excluded,
        panel=cases,
        lock=lock,
        groups=groups,
        proposals=[pool[b[x["id"]]["index"]]["value"] for x in choices],
    )
    counts = {arm: sum(c["arms"][arm]["action"] == "route" for c in cases) for arm in ROUTES}
    receipt = dict(
        lock=lock,
        lock_sha256=df.pin(lock),
        study_sha256=sha(study),
        distinct_inputs=len(inputs(study)),
        support=counts,
        quotas=plan["quotas"],
        cohorts=dict(Counter(groups)),
    )
    return study, receipt


if __name__ == "__main__":
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser()
    for name in ("private", "distillfall", "tokenizer"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data, receipt = assemble(
        a.private, distillfall(a.distillfall), Tokenizer.from_file(str(checked(a.tokenizer, TOKENIZER)))
    )
    if not a.verify:
        save(a.private / "study.json", data)
        write(a.private / "freeze.json", receipt)
    check(data == load(a.private / "study.json") and receipt == load(a.private / "freeze.json"), "lock replay")
    print(receipt)
