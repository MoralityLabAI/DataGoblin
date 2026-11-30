"""GEN-04: bounded weight consolidation in synthetic symbol-transition worlds."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from Agonist.genesis01 import CONTEXT, FREE, LOW, LR, RANK, TTL, FreeProvider, grade_reason
from Agonist.tinker_gym import Journal, canonical, digest

VERSION = "genesis04.v1"
NODES = 6
CAP = 256


def world(cohort, index):
    if cohort not in {"old", "new", "filler", "novel"}:
        raise ValueError("invalid cohort")
    root = digest([VERSION, cohort, index])
    rng = random.Random(int(root[:16], 16))
    nxt = list(range(NODES))
    rng.shuffle(nxt)
    return {"root": root, "world": root[:12], "cohort": cohort, "next": nxt}


def query_prompt(w, start, hops, explicit=False):
    obj = {"world": w["world"], "start": start, "steps": hops,
           "instruction": "In this named world, follow its fixed zero-based next-node "
                          "mapping for the requested steps. Return JSON with integer answer."}
    if explicit:
        obj["next"] = w["next"]
    return canonical(obj)


def answer(w, start, hops):
    for _ in range(hops):
        start = w["next"][start]
    return start


def demonstrations(worlds):
    if any(w["cohort"] == "novel" for w in worlds):
        raise ValueError("novel worlds cannot enter training")
    return [[{"role": "user", "content": query_prompt(w, start, 1)},
             {"role": "assistant", "content": canonical({"answer": answer(w, start, 1)})}]
            for w in worlds for start in range(NODES)]


def curriculum(nworlds):
    if nworlds not in {2, 4, 6, 8}:
        raise ValueError("nworlds must be even and 2..8")
    old = [world("old", i) for i in range(nworlds)]
    new = [world("new", i) for i in range(nworlds)]
    filler = [world("filler", i) for i in range(nworlds // 2)]
    novel = [world("novel", i) for i in range(nworlds // 2)]
    first = demonstrations(old)
    fresh = demonstrations(new)
    shared_new = demonstrations(new[:nworlds // 2])
    replay = demonstrations(old[:nworlds // 2])
    unrelated = demonstrations(filler)

    def mix(a, b):
        return [row for pair in zip(a, b, strict=True) for row in pair]

    phases = {"new_only": [first, fresh],
              "replay": [first, mix(shared_new, replay)],
              "filler": [first, mix(shared_new, unrelated)]}
    return old, new, filler, novel, phases


class SleepProvider(FreeProvider):
    """Finite staged SFT; preserve sampler snapshots, never deploy or promote."""
    def fit_phases(self, arm, phases):
        if len(phases) != 2 or any(not p or len(p) > 64 for p in phases):
            raise ValueError("two bounded phases required")
        data = []
        token_counts = []
        for phase in phases:
            batch = []
            tokens = 0
            for row in phase:
                model_input, weights = self.renderer.build_supervised_example(row, effort=LOW)
                if model_input.length > CONTEXT or not bool(weights.sum() > 0):
                    raise ValueError("invalid supervised example")
                batch.append(self.to_datum(model_input, weights, max_length=CONTEXT))
                tokens += model_input.length
            data.append(batch)
            token_counts.append(tokens)

        def invoke():
            client = self.service.create_lora_training_client(
                base_model=FREE, rank=RANK, seed=20261130).result()
            snapshots = []
            for i, phase in enumerate(data):
                for start in range(0, len(phase), 8):
                    if (self.journal.directory / "STOP").exists():
                        raise RuntimeError("STOP during fit; reconcile incomplete receipt")
                    client.forward_backward(phase[start:start + 8], loss_fn="cross_entropy").result()
                    client.optim_step(self.tinker.AdamParams(learning_rate=LR)).result()
                name = "sleep-" + digest([VERSION, arm, phases, i])[:24]
                snapshots.append(client.save_weights_for_sampler(name, ttl_seconds=TTL).result().path)
            return {"samplers": snapshots, "rows": [len(p) for p in phases],
                    "steps": [(len(p) + 7) // 8 for p in phases],
                    "training_tokens": token_counts, "rank": RANK, "lr": LR, "ttl": TTL}

        result = self.journal.call("sleep-fit:" + arm, "tinker-free",
                                   [VERSION, FREE, self.renderer_name, arm, phases, RANK, LR, TTL],
                                   0, 0, invoke)
        return result["samplers"]


def run_sleep(provider, nworlds):
    old, new, filler, novel, phases = curriculum(nworlds)
    arms = {"base": None, "explicit_map": None}
    for name, stages in phases.items():
        before, after = provider.fit_phases(name, stages)
        arms[name + ":before"] = before
        arms[name + ":after"] = after
    records = []
    # Retention is intentionally tested on trained lookup facts. Composition
    # prompts, in contrast, have never been included as supervised targets.
    for w in old + new + filler + novel:
        rng = random.Random(int(w["root"][:16], 16))
        starts = rng.sample(range(NODES), 2)
        for start, hops in zip(starts, (1, 2), strict=True):
            task = {"answer": answer(w, start, hops)}
            query_id = digest([w["root"], start, hops])
            for arm, snapshot in arms.items():
                explicit = arm == "explicit_map"
                out = provider.sample(f"sleep:{arm}:{query_id}",
                                      query_prompt(w, start, hops, explicit), LOW, CAP, snapshot)
                records.append({"root": w["root"], "cohort": w["cohort"], "query": query_id,
                                "hops": hops, "arm": arm, "correct": grade_reason(task, out["object"]),
                                "clean": out["clean"], "input_tokens": out["input_tokens"],
                                "output_tokens": out["output_tokens"],
                                "shared_new": w in new[:nworlds // 2],
                                "replayed_old": w in old[:nworlds // 2]})
    return {"status": "complete", "records": records,
            "phase_rows": {name: [len(p) for p in stages] for name, stages in phases.items()},
            "worlds": {name: [w["root"] for w in group]
                       for name, group in (("old", old), ("new", new), ("filler", filler), ("novel", novel))}}


def fixture():
    old, new, filler, novel, phases = curriculum(4)
    worlds = old + new + filler + novel
    assert len({w["root"] for w in worlds}) == len(worlds)
    assert all(sorted(w["next"]) == list(range(NODES)) for w in worlds)
    assert all(len(stages[0]) == len(stages[1]) == 24 for stages in phases.values())
    assert all(stages[0] == phases["new_only"][0] for stages in phases.values())
    assert phases["replay"][1][::2] == phases["filler"][1][::2]
    for stages in phases.values():
        for rows in stages:
            for row in rows:
                p = json.loads(row[0]["content"])
                assert "next" not in p and p["steps"] == 1
    return {"status": "fixture_pass", "worlds": len(worlds), "provider_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "sleep"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--accept-storage-charges", action="store_true")
    parser.add_argument("--worlds", type=int, choices=[2, 4, 6, 8], default=4)
    args = parser.parse_args()
    if args.mode == "fixture":
        print(canonical(fixture()))
        return
    if not args.live or not args.accept_storage_charges or not args.out:
        parser.error("live mode requires --live --accept-storage-charges --out")
    if not os.environ.get("TINKER_API_KEY"):
        parser.error("TINKER_API_KEY missing")
    journal = Journal(args.out, "clean")
    journal.event("genesis:contract", {"version": VERSION, "mode": args.mode, "model": FREE,
                                       "worlds": args.worlds, "cap": CAP,
                                       "rank": RANK, "lr": LR, "ttl": TTL})
    result = run_sleep(SleepProvider(journal), args.worlds)
    journal.event("genesis:result", result)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(canonical({"status": result["status"], "journal": journal.summary()}))


if __name__ == "__main__":
    main()
