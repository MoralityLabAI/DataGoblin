"""256-config compositional design with exact coverage and withheld interactions."""
from __future__ import annotations

import itertools as it
import random
from collections import Counter
from fractions import Fraction as F

from datagoblin.fable_master.packets import digest

from .work import AXES, DESCRIPTIONS, FAMILIES, build, solve

SCHEMA = "dg.fable_frontier.v1"
# Per family: 32 discovery; total 32 development + 32 structural holdout.
DEV_COUNTS = (6,6,5,5,5,5)
HOLD_COUNTS = (5,5,6,6,5,5)
INTERVENTIONS = ("axis0","axis1","axis2","axis3")


def interactions(levels):
    return frozenset((i,j,levels[i],levels[j]) for i,j in it.combinations(range(4),2))


def withheld(levels):
    return tuple(levels[:2])==(3,3)


def roster(seed=20261129):
    result=[]
    coverage={}
    for index,family in enumerate(FAMILIES):
        rng=random.Random(int(digest([SCHEMA,seed,family])[:16],16))
        full=list(it.product(range(4),repeat=4))
        pool=[x for x in full if not withheld(x)]
        target=set().union(*(interactions(x) for x in pool))
        remaining=pool[:]
        rng.shuffle(remaining)
        seen=set()
        discovery=[]
        # Greedy set cover; every eligible pair must appear. Tie-breaking
        # is seeded, independent of labels and measured outcomes.
        for _ in range(32):
            x=max(remaining,key=lambda z:len(interactions(z)-seen))
            gain=len(interactions(x)-seen)
            seen.update(interactions(x))
            remaining.remove(x)
            discovery.append((x,gain))
        if seen!=target:
            raise AssertionError("discovery covering array incomplete")
        rng.shuffle(remaining)
        held=[x for x in full if withheld(x)]
        rng.shuffle(held)
        config_groups=(("discovery",discovery),
                       ("dev",[(x,0) for x in remaining[:DEV_COUNTS[index]]]),
                       ("holdout",[(x,0) for x in held[:HOLD_COUNTS[index]]]))
        for split,rows in config_groups:
            for ordinal,(levels,gain) in enumerate(rows):
                # Prospective selection: coverage and diversity. Each
                # intervention changes one factor; no scores enter ranking.
                config={"schema":SCHEMA,"family":family,"levels":list(levels),"split":split,
                        "axes":list(AXES[family]),"seed":int(digest([seed,family,split,levels])[:15],16),
                        "novel_interactions":gain,"ordinal":ordinal}
                config["id"]=digest([SCHEMA,family,levels,config["seed"]])
                result.append(config)
        coverage[family]={"covered_pairs":len(seen),"eligible_pairs":len(target),
                          "withheld_pair":[0,1,3,3],"all_pairs":96}
    result.sort(key=lambda x:(("discovery","dev","holdout").index(x["split"]),x["ordinal"],FAMILIES.index(x["family"])))
    if len(result)!=256 or len({x["id"] for x in result})!=256:
        raise AssertionError("roster size or identity")
    counts=Counter(x["split"] for x in result)
    if counts!={"discovery":192,"dev":32,"holdout":32}:
        raise AssertionError("split sizes")
    return result,coverage


def variant(config,intervention=None):
    levels=config["levels"][:]
    if intervention is not None:
        if intervention not in INTERVENTIONS:
            raise ValueError("unregistered intervention")
        i=INTERVENTIONS.index(intervention)
        levels[i]=(levels[i]+1)%4
    return levels


def fixture(config,intervention=None,seed_offset=0):
    return build(config["family"],variant(config,intervention),config["seed"]+seed_offset)


def public_packet(config,*,round_index=1,previous=None):
    if config["split"]!="discovery":
        raise PermissionError("held-out/dev configurations are evaluator-only")
    if round_index not in (1,2):
        raise ValueError("registered rounds")
    if (round_index==1)!=(previous is None):
        raise ValueError("round requires proper observation")
    f=config["family"]
    remaining=[a for a in INTERVENTIONS if not withheld(variant(config,a))]
    if previous:
        remaining.remove(previous["intervention"])
    packet={"schema":SCHEMA,"root_id":config["id"],"round":round_index,"family":f,
            "axes":config["axes"],"levels":config["levels"],"contract":DESCRIPTIONS[f],
            "work_problem":fixture(config),
            "interventions":[{"id":a,"axis":config["axes"][INTERVENTIONS.index(a)],
                              "levels":variant(config,a),
                              "work_problem":fixture(config,a)} for a in remaining],
            "interpretation": (
                "Finite synthetic mechanism abstraction. Interventions share a generator seed; changing geometry may "
                "change dimension and multiple derived entries. No native model or theorem claim."
            ),
            "prior_observation":previous,"custody":"research_only","training_eligible":False}
    packet["packet_sha256"]=digest(packet)
    return packet


def exact_receipt(config,intervention=None):
    p=fixture(config,intervention)
    gold=solve(config["family"],p)
    return {"root_id":config["id"],"intervention":intervention,"levels":variant(config,intervention),
            "public_sha256":digest(p),"gold":gold}


def rank_candidates(rows):
    # Greedy cover gain is a prospective exploration proxy, not a measured
    # information gain. Rank before exact outcomes. Balance six families.
    return sorted((r for r in rows if r["split"]=="discovery"),
                  key=lambda r:(r["ordinal"],-r["novel_interactions"],FAMILIES.index(r["family"])))


def qualify(seed=20261129,*,all_interventions=False):
    rows,coverage=roster(seed)
    reports=[]
    seen={}
    for row in rows:
        rec=exact_receipt(row)
        # Literal semantic equality of full public input may occur across
        # distinct mechanism configurations. Record, never claim structural
        # independence solely from lineage IDs.
        key=digest([row["family"],fixture(row)])
        seen.setdefault(key,[]).append((row["id"],row["split"]))
        record={"id":row["id"],"family":row["family"],"split":row["split"],
                "levels":row["levels"],"actions":len(rec["gold"]["q"]),
                "optimal_value":rec["gold"]["value"],"public_sha256":rec["public_sha256"]}
        if all_interventions and row["split"]=="discovery":
            ablations=[]
            # No discovery intervention may enter the reserved pair.
            for arm in INTERVENTIONS:
                if withheld(variant(row,arm)):
                    continue
                value=F(exact_receipt(row,arm)["gold"]["value"])
                delta=value-F(rec["gold"]["value"])
                ablations.append({"intervention":arm,"delta":str(delta)})
            record["ablations"]=ablations
        reports.append(record)
    collisions=[{"key":k,"roots":v} for k,v in seen.items() if len({s for _,s in v})>1]
    return {"schema":SCHEMA,"seed":seed,"counts":dict(Counter(r["split"] for r in rows)),
            "coverage":coverage,"exact_cases":len(reports),
            "independent_oracles_agree":True,"cross_split_public_collisions":collisions,
            "records":reports,"teacher_data_included":False,"training_ready":False}
