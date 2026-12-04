"""GOBLIN GENESIS 01: finite free-tier SFT and decision-memory pilot.

Run fixture without a provider. Live runs require operator authorization and
use the existing Agonist journal. All tasks are generated locally; model
outputs are data only. No external tools or automated promotion.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from Agonist.tinker_gym import Journal, canonical, digest

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BASE = "thinkingmachines/Inkling-2-Mini"  # tokenizer/renderer metadata only
VERSION = "genesis01.v1"
LOW, HIGH = 0.1, 0.9
CONTEXT = 16_384
TTL = 86_400
RANK = 8
LR = 5e-5


def rng_for(split, family, i):
    if split not in {"train", "dev", "fixture"}:
        raise ValueError("invalid namespace")
    return random.Random(int(digest([VERSION, split, family, i])[:16], 16))


def reasoning(split, i):
    family = ("affine", "pointer")[i % 2]
    rng = rng_for(split, family, i)
    if family == "affine":
        p = rng.choice([31, 43, 59, 71, 97])
        x = rng.randrange(p)
        ops = [[rng.randrange(1, p), rng.randrange(p)] for _ in range(8 + i % 5)]
        public = {"start": x, "modulus": p, "operations": ops,
                  "rule": "For each [a,b], replace x by (a*x+b) modulo modulus."}
        trace = []
        for a, b in ops:
            x = (a * x + b) % p
            trace.append(x)
    else:
        n = 24 + i % 7
        nxt = [rng.randrange(n) for _ in range(n)]
        x = rng.randrange(n)
        steps = 10 + i % 6
        public = {"start": x, "next": nxt, "steps": steps,
                  "rule": "Use zero-based indices. Repeat x=next[x] for steps iterations."}
        trace = []
        for _ in range(steps):
            x = nxt[x]
            trace.append(x)
    return {"root": digest([VERSION, split, family, i]), "split": split,
            "family": family, "public": public, "answer": x, "certificate": trace}


def reason_prompt(task, certificate=False):
    spec = ("Return JSON with integer answer and certificate (array of states after every step)."
            if certificate else "Return JSON with integer answer. A certificate array is optional.")
    return canonical({"problem": task["public"], "instruction": spec})


def int_value(x):
    return type(x) is int


def grade_reason(task, obj, certificate=False):
    if not isinstance(obj, dict) or not int_value(obj.get("answer")):
        return False
    if obj["answer"] != task["answer"]:
        return False
    if not certificate:
        return True
    trace = obj.get("certificate")
    return (isinstance(trace, list) and all(int_value(x) for x in trace)
            and trace == task["certificate"])


def memory(split, i):
    rng = rng_for(split, "memory", i)
    keys = sorted(rng.sample([f"k{j:02}" for j in range(24)], 6))
    noise = [f"k{j:02}" for j in range(24) if f"k{j:02}" not in keys]
    events = [[k, rng.randrange(10000, 99999)] for k in keys]
    # Some important updates appear early, and the suffix contains only distractors.
    for _ in range(12):
        events.append([rng.choice(keys), rng.randrange(10000, 99999)])
    distractors = 16 if i % 2 == 0 else 96
    for _ in range(distractors):
        events.append([rng.choice(noise), rng.randrange(10000, 99999)])
    exact = {k: v for k, v in events if k in keys}
    query = rng.choice(keys)
    return {"root": digest([VERSION, split, "memory", i]), "split": split,
            "keys": keys, "events": events, "state": exact, "query": query,
            "answer": exact[query], "distractors": distractors}


def compress_prompt(task):
    # Future query, answer and exact state are never present as labels in this prompt.
    return canonical({"tracked_keys": task["keys"], "events": task["events"],
                      "instruction": "Last write wins. Return JSON {state: {key: latest integer value}} "
                                     "containing only tracked keys; no commentary."})


def normalize_memory(task, obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("state"), dict):
        return {}
    return {k: v for k, v in obj["state"].items()
            if k in task["keys"] and int_value(v) and 10000 <= v <= 99998}


def read_prompt(task, source, is_state):
    return canonical({"query": task["query"], "state" if is_state else "events": source,
                      "instruction": "Find the latest integer value of query (last write wins). "
                                     "Return JSON with integer answer, or null if absent."})


def sft_row(task, prompt, target):
    if task["split"] != "train":
        raise ValueError("SFT requires train roots")
    return [{"role": "user", "content": prompt},
            {"role": "assistant", "content": canonical(target)}]


class FreeProvider:
    """No paid base model is sent to a client factory; checkpoints are short-lived."""
    def __init__(self, journal):
        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError("TINKER_API_KEY missing")
        import tinker
        from tinker_cookbook import model_info
        from tinker_cookbook.renderers import get_renderer, get_text_content
        from tinker_cookbook.supervised.common import datum_from_model_input_weights
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self.journal = journal
        self.tinker = tinker
        self.service = tinker.ServiceClient()
        self.renderer_name = model_info.get_recommended_renderer_name(BASE)
        self.renderer = get_renderer(self.renderer_name, get_tokenizer(BASE))
        self.get_text = get_text_content
        self.to_datum = datum_from_model_input_weights
        self.samplers = {}

    def sample(self, key, prompt, effort, cap, snapshot=None):
        rendered = self.renderer.build_generation_prompt(
            [{"role": "user", "content": prompt}], effort=effort)
        if rendered.length + cap > CONTEXT:
            raise ValueError("local context cap exceeded")

        def invoke():
            identity = snapshot or FREE
            if identity not in self.samplers:
                args = {"model_path": snapshot} if snapshot else {"base_model": FREE}
                self.samplers[identity] = self.service.create_sampling_client(**args).result()
            seq = self.samplers[identity].sample(
                prompt=rendered, num_samples=1,
                sampling_params=self.tinker.SamplingParams(
                    max_tokens=cap, temperature=0.2,
                    stop=self.renderer.get_stop_sequences())).result().sequences[0]
            message, termination = self.renderer.parse_response(seq.tokens)
            obj = None
            if termination.is_clean:
                try:
                    obj = json.loads(self.get_text(message))
                    # Reject non-finite numeric values before durable serialization.
                    canonical(obj)
                except (ValueError, TypeError):
                    obj = None
            return {"object": obj, "input_tokens": rendered.length,
                    "output_tokens": len(seq.tokens), "stop": str(seq.stop_reason),
                    "clean": bool(termination.is_clean), "effort": effort}

        return self.journal.call(
            key, "tinker-free", [VERSION, FREE, snapshot, self.renderer_name, prompt,
                                 effort, cap, 0.2], 0, 0, invoke)

    def fit(self, arm, rows):
        if not rows or len(rows) > 64:
            raise ValueError("bounded nonempty batch required")
        data = []
        for row in rows:
            model_input, weights = self.renderer.build_supervised_example(row, effort=LOW)
            if model_input.length > CONTEXT or not bool(weights.sum() > 0):
                raise ValueError("invalid supervised example")
            data.append(self.to_datum(model_input, weights, max_length=CONTEXT))

        def invoke():
            client = self.service.create_lora_training_client(
                base_model=FREE, rank=RANK, seed=20261130).result()
            for start in range(0, len(data), 8):
                if (self.journal.directory / "STOP").exists():
                    raise RuntimeError("STOP during fit; reconcile incomplete receipt")
                client.forward_backward(data[start:start + 8], loss_fn="cross_entropy").result()
                client.optim_step(self.tinker.AdamParams(learning_rate=LR)).result()
            name = "gen-" + digest([VERSION, arm, rows])[:24]
            path = client.save_weights_for_sampler(name, ttl_seconds=TTL).result().path
            return {"sampler": path, "rows": len(rows), "steps": (len(rows) + 7) // 8,
                    "rank": RANK, "lr": LR, "ttl_seconds": TTL}

        return self.journal.call("fit:" + arm, "tinker-free",
                                 [VERSION, FREE, self.renderer_name, arm, rows, RANK, LR, TTL],
                                 0, 0, invoke)["sampler"]


def receipt(provider, key, prompt, effort, cap, snapshot=None):
    return provider.sample(key, prompt, effort, cap, snapshot)


def run_reason(provider, ntrain, ndev):
    train = [reasoning("train", i) for i in range(ntrain)]
    dev = [reasoning("dev", i) for i in range(ndev)]
    selected = []
    teacher_records = []
    for task in train:
        result = receipt(provider, "teacher:" + task["root"], reason_prompt(task, True), HIGH, 2048)
        passed = grade_reason(task, result["object"], True)
        teacher_records.append({"root": task["root"], "family": task["family"],
                                "pass": passed, "output_tokens": result["output_tokens"]})
        if passed:
            selected.append(task)
    # Compare teacher-qualified roots to a fixed, family-matched random oracle sample.
    # Same-root direct vs certificate isolates target format, with equal optimizer steps.
    if len(selected) < 4 or len({x["family"] for x in selected}) < 2:
        return {"status": "insufficient_verified_teacher_rows", "teacher": teacher_records}
    control = []
    for family in ("affine", "pointer"):
        pool = [t for t in train if t["family"] == family]
        random.Random(20261130).shuffle(pool)
        control.extend(pool[:sum(t["family"] == family for t in selected)])
    arms = {"base": None}
    for name, tasks, certificate in (("teacher_direct", selected, False),
                                      ("same_root_certificate", selected, True),
                                      ("random_oracle_direct", control, False)):
        rows = []
        for task in tasks:
            target = {"answer": task["answer"]}
            if certificate:
                target["certificate"] = task["certificate"]
            rows.append(sft_row(task, reason_prompt(task), target))
        arms[name] = provider.fit(name, rows)
    records = []
    for name, snapshot in arms.items():
        for effort in (LOW, HIGH):
            for task in dev:
                key = f"reason:{name}:{effort}:{task['root']}"
                out = receipt(provider, key, reason_prompt(task), effort, 512, snapshot)
                records.append({"root": task["root"], "family": task["family"], "arm": name,
                                "effort": effort, "correct": grade_reason(task, out["object"]),
                                "clean": out["clean"], "input_tokens": out["input_tokens"],
                                "output_tokens": out["output_tokens"]})
    return {"status": "complete", "teacher": teacher_records,
            "selected_roots": [t["root"] for t in selected],
            "control_roots": [t["root"] for t in control], "records": records}


def run_memory(provider, ntrain, ndev):
    train = [memory("train", i) for i in range(ntrain)]
    rows = [sft_row(t, compress_prompt(t), {"state": t["state"]}) for t in train]
    trained = provider.fit("memory", rows)
    records = []
    for i in range(ndev):
        task = memory("dev", i)
        sources = {"full": (task["events"], False, 0, 0),
                   "suffix": (task["events"][-12:], False, 0, 0),
                   "exact": (task["state"], True, 0, 0)}
        for name, snapshot in (("base_compressor", None), ("trained_compressor", trained)):
            out = receipt(provider, f"compress:{name}:{task['root']}", compress_prompt(task),
                          LOW, 256, snapshot)
            state = normalize_memory(task, out["object"])
            sources[name] = (state, True, out["input_tokens"], out["output_tokens"])
        for name, (source, is_state, ci, co) in sources.items():
            # Reader is frozen base at identical effort and completion cap for all arms.
            out = receipt(provider, f"read:{name}:{task['root']}",
                          read_prompt(task, source, is_state), LOW, 256)
            records.append({"root": task["root"], "arm": name, "distractors": task["distractors"],
                            "correct": grade_reason(task, out["object"]), "clean": out["clean"],
                            "reader_input": out["input_tokens"], "reader_output": out["output_tokens"],
                            "compressor_input": ci, "compressor_output": co,
                            "state_exact": source == task["state"] if is_state else None})
    return {"status": "complete", "records": records}


def fixture():
    roots = set()
    for split in ("train", "dev", "fixture"):
        for i in range(64):
            task = reasoning(split, i)
            assert task["root"] not in roots
            roots.add(task["root"])
            assert grade_reason(task, task, True)
            assert not grade_reason(task, {"answer": task["answer"] + 1}, True)
            m = memory(split, i)
            assert m["root"] not in roots
            roots.add(m["root"])
            assert normalize_memory(m, {"state": m["state"]}) == m["state"]
            assert all(k not in m["keys"] for k, _ in m["events"][-12:])
            assert m["state"][m["query"]] == m["answer"]
            # Check prompt contains only public events and declared tracked keys.
            assert set(json.loads(compress_prompt(m))) == {"tracked_keys", "events", "instruction"}
    return {"status": "fixture_pass", "unique_roots": len(roots), "provider_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixture", "reason", "memory"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--accept-storage-charges", action="store_true")
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--dev", type=int, default=16)
    args = parser.parse_args()
    if args.mode == "fixture":
        print(canonical(fixture()))
        return
    if not args.live or not args.accept_storage_charges or not args.out:
        parser.error("live mode requires --live --accept-storage-charges --out")
    if not 4 <= args.train <= 64 or not 4 <= args.dev <= 64:
        parser.error("train and dev must be 4..64")
    journal = Journal(args.out, "clean")
    journal.event("genesis:contract", {"version": VERSION, "mode": args.mode, "model": FREE,
                                       "train": args.train, "dev": args.dev, "rank": RANK, "lr": LR,
                                       "ttl_seconds": TTL, "context": CONTEXT})
    provider = FreeProvider(journal)
    result = (run_reason if args.mode == "reason" else run_memory)(provider, args.train, args.dev)
    journal.event("genesis:result", result)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(canonical({"status": result["status"], "journal": journal.summary()}))


if __name__ == "__main__":
    main()
