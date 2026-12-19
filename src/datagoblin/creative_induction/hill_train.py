"""Train and compare bounded hosted Inkling LoRA checkpoints on the creativity gym."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from random import Random
from time import monotonic

from Agonist.tinker_gym import Journal
from datagoblin.hashing import sha256_file, sha256_json

from . import creativity
from .run import read, write
from .teacher import TINKER_MODEL

BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod"
RENDERER = "Inkling2"
EFFORT = 0.1
LIMITS = {
    "generation_per_task": 2048, "sample_batch": 3, "max_completion_tokens": 120_000,
    "training_tokens": 44_000, "max_context": 4096, "max_updates": 8, "model_rank": 8,
    "learning_rate": 0.0005, "checkpoint_ttl_seconds": 7 * 24 * 3600,
}
BASE = "base"
ROUND1 = "round1"
ROUND2 = "round2"


@contextmanager
def configured_tinker_credential():
    """Preserve the managed key value through the SDK's credential-command interface."""
    key = os.getenv("TINKER_API_KEY")
    if not key or key.startswith(("tml-", "eyJ")) or os.getenv("TINKER_CREDENTIAL_CMD"):
        yield
        return
    alias = "DG_CREATIVE_TINKER_CREDENTIAL"
    reader = [sys.executable, "-c", f"import os; print(os.environ[{alias!r}])"]
    original = {name: os.environ.get(name) for name in (alias, "TINKER_CREDENTIAL_CMD", "TINKER_API_KEY")}
    os.environ[alias] = os.environ.pop("TINKER_API_KEY")
    os.environ["TINKER_CREDENTIAL_CMD"] = shlex.join(reader)
    try:
        yield
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def prepare(directory, conceptarc, seed=None):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    freeze = directory / "freeze.json"
    if freeze.exists():
        raise ValueError("output directory already contains a frozen study")
    seed = secrets.randbits(64) if seed is None else seed
    suite = creativity.generate(seed)
    source = subprocess.check_output(["git", "-C", str(conceptarc), "rev-parse", "HEAD"], text=True).strip()
    suite["transfer"] = creativity.load_conceptarc(conceptarc / "corpus")
    study = {"schema": "ci-inky-hill-v1", "model": TINKER_MODEL, "limits": LIMITS, "effort": EFFORT,
             "suite_sha256": sha256_json(suite), "seed_commitment": sha256_json(seed),
             "conceptarc_revision": source, "counts": {k: len(v) for k, v in suite.items()},
             "code_sha256": sha256_file(Path(creativity.__file__)),
             "runner_sha256": sha256_file(Path(__file__)),
             "selection": "compare dev exact passes, with total sampled tokens as the tiebreak among adapters"}
    training = {}
    verification_cases = 0
    for record in suite["train"]:
        mark = creativity.score(record, record["answer"])
        if not mark["pass"]:
            raise ValueError("training label fails independent verification")
        training[record["id"]] = mark
        verification_cases += mark["cases"]
    study["train_verification_cases"] = verification_cases
    write(directory / "sealed-suite.json", suite)
    write(directory / "train-certificates.json", training)
    write(freeze, study)
    return study


class Hosted:
    def __init__(self, journal, *, lesson=creativity, limits=None):
        import tinker
        from tml_renderers.renderers import Inkling2

        self.tinker, self.renderer, self.journal = tinker, Inkling2(effort=EFFORT), journal
        self.lesson = lesson
        self.limits = LIMITS if limits is None else limits
        self.service = tinker.ServiceClient(base_url=BASE_URL, display_name="DataGoblin creative induction")
        self.samplers = {}

    def messages(self, task):
        return [{"role": "user", "content": self.lesson.prompt(task)}]

    def datum(self, task, certificate):
        from tml_renderers import chat
        from tml_renderers.tinker import training_example_to_tinker_model_input_and_weights

        if (task["split"] != "train" or not certificate["pass"]
                or certificate != self.lesson.score(task, task["answer"])):
            raise ValueError("training example is outside the verified lane")
        messages = [*self.messages(task), {"role": "assistant", "content": creativity.canonical_json(task["answer"])}]
        rendered, = self.renderer.render_for_sft(chat.MessageList.from_openai_chat_dicts(messages))
        unshifted, weights = training_example_to_tinker_model_input_and_weights(rendered)
        tokens = unshifted.to_ints()
        if not 0 < sum(weights[1:]) < len(weights) or len(tokens) > self.limits["max_context"]:
            raise ValueError("invalid response-only example")
        return self.tinker.Datum(model_input=self.tinker.ModelInput.from_ints(tokens[:-1]),
                                 loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]})

    def train(self, label, rows, certificates, state=None):
        from itertools import islice
        from math import isfinite

        data = [self.datum(row, certificates[row["id"]]) for row in rows]
        lengths = [item.model_input.length for item in data]
        batch_size = 6 if label == ROUND1 else 4
        steps = (len(data) + batch_size - 1) // batch_size
        if sum(lengths) > self.limits["training_tokens"] or steps > self.limits["max_updates"]:
            raise ValueError("training stage exceeds its cap")
        fingerprint = [label, state, *[row["id"] for row in rows]]

        def invoke():
            kwargs = {"base_model": TINKER_MODEL, "rank": self.limits["model_rank"], "seed": 13}
            future = (self.service.create_training_client_from_state_with_optimizer(state) if state
                      else self.service.create_lora_training_client(**kwargs))
            client = future.result(timeout=120)
            batches = iter(data)
            metrics = []
            for _ in range(steps):
                batch = list(islice(batches, batch_size))
                backward = client.forward_backward(batch, loss_fn="cross_entropy")
                step = client.optim_step(self.tinker.AdamParams(learning_rate=self.limits["learning_rate"]))
                values = backward.result(timeout=180).metrics
                step.result(timeout=180)
                metrics.append({k: float(v) for k, v in values.items()
                                if isinstance(v, (int, float)) and isfinite(v)})
            name = "dg-creativity-" + label + "-" + sha256_json(fingerprint)[:12]
            ttl = self.limits["checkpoint_ttl_seconds"]
            full = client.save_state(name, ttl_seconds=ttl).result(timeout=180)
            sampler = client.save_weights_for_sampler(name, ttl_seconds=ttl).result(timeout=180)
            return {"label": label, "sampler": sampler.path, "state": full.path, "updates": steps,
                    "shifted_input_tokens": sum(lengths), "train_roots": len(rows), "step_metrics": metrics}

        return self.journal.call("train-" + label, "tinker-free", fingerprint, 0, 0, invoke)

    def _sampler(self, snapshot):
        if snapshot not in self.samplers:
            kwargs = {"model_path": snapshot} if snapshot else {"base_model": TINKER_MODEL}
            self.samplers[snapshot] = self.service.create_sampling_client(**kwargs).result(timeout=80)
        return self.samplers[snapshot]

    @staticmethod
    def _visible_text(parsed):
        from tml_renderers import chat

        return "".join(message.content.text for message in parsed.messages
                       if message.author.kind == chat.AuthorKind.Model and isinstance(message.content, chat.Text))

    def sample(self, phase, label, snapshot, rows):
        from tml_renderers import chat
        from tml_renderers.parse_errors import ParseError
        from tml_renderers.tinker import token_spans_to_tinker_model_input

        cap = self.limits["generation_per_task"]
        size = self.limits["sample_batch"]
        outputs = []
        for start in range(0, len(rows), size):
            batch = rows[start:start + size]
            keys = [row["id"] for row in batch]

            def invoke(batch=batch):
                begun = monotonic()
                sampler = self._sampler(snapshot)
                futures = []
                for item in batch:
                    messages = chat.MessageList.from_openai_chat_dicts(self.messages(item))
                    spans, parser = self.renderer.render_for_completion(messages)
                    model_input = token_spans_to_tinker_model_input(spans)
                    if model_input.length + cap > self.limits["max_context"]:
                        raise ValueError("evaluation context exceeds frozen budget")
                    params = self.tinker.SamplingParams(max_tokens=cap, temperature=0.2, seed=13,
                                                        stop=self.renderer.stop())
                    future = sampler.sample(prompt=model_input, num_samples=1, sampling_params=params)
                    futures.append((parser, future, model_input.length))
                outcomes = []
                for item, (parser, future, prompt_tokens) in zip(batch, futures, strict=True):
                    sequence = future.result(timeout=140).sequences[0]
                    try:
                        parsed = parser.parse_tokens(sequence.tokens)
                    except ParseError:
                        verdict = {"pass": False, "status": "renderer_parse_error", "cases": 0}
                    else:
                        verdict = self.lesson.score_reply(item, self._visible_text(parsed))
                    outcomes.append({"id": item["id"], "kind": item["kind"], "domain": item.get("domain"),
                                     "prompt_tokens": prompt_tokens, "completion_tokens": len(sequence.tokens),
                                     "stop_reason": str(sequence.stop_reason), "verdict": verdict})
                return {"rows": outcomes, "wall_seconds": round(monotonic() - begun, 3)}

            result = self.journal.call(f"eval-{phase}-{label}-{start}", "tinker-free", [snapshot, keys, cap],
                                       0, 0, invoke)
            outputs.extend(result["rows"])
        return outputs


def aggregate(rows):
    tallies = {}
    for kind in sorted({r["kind"] for r in rows}):
        task = [r for r in rows if r["kind"] == kind]
        tallies[kind] = {"exact": sum(r["verdict"]["pass"] for r in task), "total": len(task),
                         "checked_cases": sum(r["verdict"]["cases"] for r in task),
                         "failures": Counter(r["verdict"]["status"] for r in task if not r["verdict"]["pass"])}
    return {"exact": sum(r["verdict"]["pass"] for r in rows), "total": len(rows), "by_task": tallies,
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["completion_tokens"] for r in rows),
            "length_stops": sum(r["stop_reason"] == "length" for r in rows)}


def paired(baseline, candidate):
    pairs = list(zip(baseline, candidate, strict=True))
    if any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("paired evaluation order changed")
    results = [(a["verdict"]["pass"], b["verdict"]["pass"]) for a, b in pairs]
    return {"wins": results.count((False, True)), "losses": results.count((True, False)),
            "ties": sum(a == b for a, b in results)}


def execute(directory, *, live):
    if not live:
        raise ValueError("pass --live to activate the frozen hosted training run")
    study = read(directory / "freeze.json")
    suite = read(directory / "sealed-suite.json")
    certificates = read(directory / "train-certificates.json")
    if (study["model"] != TINKER_MODEL or study["limits"] != LIMITS or study["suite_sha256"] != sha256_json(suite)
            or study["code_sha256"] != sha256_file(Path(creativity.__file__))
            or study["runner_sha256"] != sha256_file(Path(__file__))):
        raise ValueError("frozen study changed")
    creativity.validate_splits(suite)
    maximum_calls = 3 * len(suite["development"]) + 2 * (len(suite["confirmation"]) + len(suite["transfer"]))
    if maximum_calls * LIMITS["generation_per_task"] > LIMITS["max_completion_tokens"]:
        raise ValueError("sampling plan exceeds token cap")
    begun = monotonic()
    journal = Journal(directory / "provider", mode="clean")
    with configured_tinker_credential():
        hosted = Hosted(journal)
        # Preflight the whole train partition, an upper bound on the two nonoverlapping batches.
        tokens = sum(hosted.datum(row, certificates[row["id"]]).model_input.length for row in suite["train"])
        if tokens > LIMITS["training_tokens"]:
            raise ValueError("training partition exceeds the total token cap")
        base_dev = hosted.sample("dev", BASE, None, suite["development"])
        base_summary = aggregate(base_dev)
        print(f"Development baseline {base_summary['exact']}/{base_summary['total']}", flush=True)
        primary, reserve = [], {}
        for kind in creativity.KINDS:
            cases = [row for row in suite["train"] if row["kind"] == kind]
            primary.extend(cases[:-4])
            reserve[kind] = cases[-4:]
        Random(13).shuffle(primary)
        first = hosted.train(ROUND1, primary, certificates)
        first_dev = hosted.sample("dev", ROUND1, first["sampler"], suite["development"])
        first_summary = aggregate(first_dev)
        print(f"Development after first adapter {first_summary['exact']}/{first_summary['total']}", flush=True)
        worst = min(creativity.KINDS, key=lambda kind: first_summary["by_task"][kind]["exact"])
        focus = [row for kind, examples in reserve.items() for row in examples[:4 if kind == worst else 2]]
        Random(29).shuffle(focus)
        second = hosted.train(ROUND2, focus, certificates, first["state"])
        second_dev = hosted.sample("dev", ROUND2, second["sampler"], suite["development"])
        second_summary = aggregate(second_dev)
        print(f"Development after targeted adapter {second_summary['exact']}/{second_summary['total']}", flush=True)
        candidates = [(r, (s["exact"], -s["completion_tokens"])) for r, s in (
            (first, first_summary), (second, second_summary))]
        contender, _ = max(candidates, key=lambda candidate: candidate[1])
        summaries = {"base": base_summary, ROUND1: first_summary, ROUND2: second_summary}
        best_dev = summaries[contender["label"]]
        selected = contender["label"] if best_dev["exact"] > base_summary["exact"] else BASE
        journal.event("frozen-selection", {"selected": selected, "adapter_for_comparison": contender["label"],
                                           "dev": summaries, "focus": worst})
        held_base = hosted.sample("confirmation", BASE, None, suite["confirmation"])
        held_candidate = hosted.sample("confirmation", contender["label"], contender["sampler"], suite["confirmation"])
        transfer_base = hosted.sample("transfer", BASE, None, suite["transfer"])
        transfer_candidate = hosted.sample("transfer", contender["label"], contender["sampler"], suite["transfer"])
        hosted.service.close("success").result(timeout=60)
    versions = {k: version(k) for k in ("tinker", "tml-renderers")}
    result = {"study": study, "renderer": RENDERER, "dependencies": versions,
              "development": summaries, "confirmed_candidate": contender["label"], "selected": selected,
              "focused_round2": worst, "training": [first, second],
              "held_out": {"base": aggregate(held_base), "candidate": aggregate(held_candidate),
                           "paired": paired(held_base, held_candidate)},
              "conceptarc": {"base": aggregate(transfer_base), "candidate": aggregate(transfer_candidate),
                             "paired": paired(transfer_base, transfer_candidate)},
              "provider": journal.summary(), "wall_seconds": round(monotonic() - begun, 3)}
    write(directory / "report.json", result)
    return result


def recover_report(directory):
    """Recover a report from completed provider receipts without sending requests."""
    study = read(directory / "freeze.json")
    suite = read(directory / "sealed-suite.json")
    if sha256_json(suite) != study["suite_sha256"]:
        raise ValueError("frozen custody mismatch")
    journal = Journal(directory / "provider", mode="clean")
    receipts = journal.receipts()
    if any(item["state"] != "complete" for item in receipts):
        raise ValueError("provider journal contains pending records")
    logged = {item["call_id"]: item["result"] for item in receipts}

    def rows(phase, label, split):
        batch = study["limits"]["sample_batch"]
        data = [row for i in range(0, len(suite[split]), batch)
                for row in logged[f"eval-{phase}-{label}-{i}"]["rows"]]
        if [d["id"] for d in data] != [x["id"] for x in suite[split]]:
            raise ValueError("provider record does not match the frozen tasks")
        return data

    decision = journal.get_event("frozen-selection")
    contender = decision["adapter_for_comparison"]
    held_base = rows("confirmation", BASE, "confirmation")
    held_candidate = rows("confirmation", contender, "confirmation")
    transfer_base = rows("transfer", BASE, "transfer")
    transfer_candidate = rows("transfer", contender, "transfer")
    development = {label: aggregate(rows("dev", label, "development")) for label in (BASE, ROUND1, ROUND2)}
    if development != decision["dev"]:
        raise ValueError("development measurements do not match the frozen decision")
    result = {"study": study, "renderer": RENDERER, "development": development,
              "confirmed_candidate": contender, "selected": decision["selected"], "focused_round2": decision["focus"],
              "training": [logged["train-round1"], logged["train-round2"]],
              "held_out": {"base": aggregate(held_base), "candidate": aggregate(held_candidate),
                           "paired": paired(held_base, held_candidate)},
              "conceptarc": {"base": aggregate(transfer_base), "candidate": aggregate(transfer_candidate),
                             "paired": paired(transfer_base, transfer_candidate)},
              "provider": journal.summary(), "wall_seconds": None,
              "evaluation_batch_wall_seconds": sum(r.get("wall_seconds", 0) for r in logged.values()),
              "recovered_from_completed_journal": True}
    write(directory / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stage = stages.add_parser("prepare")
    stage.add_argument("--out", type=Path, required=True)
    stage.add_argument("--conceptarc", type=Path, required=True)
    stage.add_argument("--seed", type=int)
    stage = stages.add_parser("run")
    stage.add_argument("--out", type=Path, required=True)
    stage.add_argument("--live", action="store_true")
    stage = stages.add_parser("recover")
    stage.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        print(json.dumps(prepare(args.out, args.conceptarc, args.seed)))
    else:
        report = recover_report(args.out) if args.stage == "recover" else execute(args.out, live=args.live)
        print(json.dumps({k: report[k] for k in ("selected", "development", "held_out", "conceptarc", "wall_seconds")}))


if __name__ == "__main__":
    main()
