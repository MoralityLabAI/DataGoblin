"""Repack verified sequential research transcripts into causal training examples.

Only trusted train corpus packages from taste_corpus are supported. This
rechecks public receipts; withheld target outcomes are never reconstructed.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import taste_acquisition as acq
from . import taste_corpus as corpus
from . import taste_criticism as criticism
from . import taste_prospective as prior
from . import taste_robust as robust

VERSION = "dg-taste-turn-segments-v1"
CHECK_FIELDS = {"receipt", "robust_receipt", "acquisition", "registration"}


def equal(a, b):
    return corpus.canonical(a) == corpus.canonical(b)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def notes_valid(notes):
    return isinstance(notes, dict) and all(
        isinstance(notes.get(k), str) and 0 < len(notes[k].strip()) <= 1000
        for k in ("assumption", "limitation", "next_test")
    )


def check_finish(stage, p, req):
    """Validate only the public-facing finish receipt, not hidden-label accuracy."""
    require(notes_valid(req.get("notes")), "bad finish notes")
    targets = p["holdout_rows"]
    forecasts = req.get("forecasts")
    require(isinstance(forecasts, list) and len(forecasts) == len(targets), "wrong forecasts")
    probabilities = [prior.prob(x) for x in forecasts]
    if stage == 8:
        model = criticism.Model(p)
        receipt = model.receipt()
        require(equal(req.get("receipt"), receipt), "incorrect criticism finish receipt")
        adopt = req.get("adopt")
        abstain = req.get("abstain")
        require(type(adopt) is int and -2 <= adopt < len(p["theories"]), "invalid adoption")
        require(isinstance(abstain, list) and len(abstain) == len(targets)
                and all(type(x) is bool for x in abstain), "invalid abstention")
        expected = [model.prediction(r)[1] if adopt == -2 else model.prediction(r)[0][adopt+1] for r in targets]
        require(probabilities == expected, "adopted forecasts disagree")
        return
    post = prior.Posterior(p, p["history"])
    expected = post.receipt(req.get("challenger"), targets, {})
    old = prior.Posterior(p, p["history"][:-1])
    require(equal(req.get("receipt"), expected), "incorrect finish receipt")
    require(equal(req.get("leave_last_out"), [prior.qstr(old.prediction(r)) for r in targets]), "bad sensitivity")
    if stage == 6:
        require(equal(req.get("acquisition"), acq.frontier(p)), "bad acquisition finish")
    if stage == 7:
        expected = robust.Panel(p).receipt(req.get("extension"))
        require(equal(req.get("robust_receipt"), expected), "bad robust finish")


def turns(stage, payload):
    """Yield predecision observation and request, then replay the disclosed result.

    The episode stub contains no hidden target and only the current disclosed
    query label. Calling finish on it would be an error; check_finish does not
    invoke the private scorer.
    """
    cls = {5: prior.Session, 6: acq.Session, 7: robust.Session, 8: criticism.Session}[stage]
    ep = SimpleNamespace(public=payload["observation"], labels={})
    session = cls(ep)
    tr = payload["transcript"]
    require(isinstance(tr, list) and bool(tr), "empty transcript")
    for i, entry in enumerate(tr):
        require(isinstance(entry, dict) and set(entry) <= {"request", "result"}, "invalid transcript entry")
        req = entry["request"]
        obs = session.observation()
        kind = req.get("kind")
        if kind == "finish":
            require(i == len(tr)-1 and "result" not in entry, "finish must be last and unscored")
            check_finish(stage, obs, req)
            yield i, obs, req
            return
        require(kind == "query" or (stage == 8 and kind == "register"), "invalid request kind")
        require(isinstance(entry.get("result"), dict), "missing disclosed result")
        result = entry["result"]
        if kind == "query":
            row, y = req.get("row"), result.get("label")
            require(type(row) is int and type(y) is int and y in (0, 1), "invalid disclosed label")
            ep.labels = {row: y}
        checked = session.submit(req)
        ep.labels = {}
        require(equal(checked, result), "transcript replay mismatch")
        # obs was copied before submit; the training input cannot see the result.
        yield i, obs, req
    raise ValueError("missing finish")


def packet(observation, instruction, output, locked=None, path=None, section=None):
    x = {"observation": observation, "instruction": instruction}
    if locked is not None:
        x["locked_action"] = locked
        x["certificate_path"] = path
        if section is not None:
            x["array_slice"] = section
    return {"input": x, "target": output}


def split_turn(obs, request, measure, cap):
    """Return complete or factored supervised examples; verify exact reconstruction.

    A factored action target has no certificate fields. Certificate subtasks
    condition on this already-locked action, never on subsequent observations.
    Oversized atomic leaves are retained for quarantine instead of truncation.
    """
    parts = []

    def add(example, kind):
        text = corpus.canonical(example)
        n = measure(text)
        parts.append({"kind": kind, "text": text, "text_tokens": n,
                      "disposition": "candidate" if n <= cap else "oversized"})
        return json.loads(text)["target"]

    whole = packet(obs, "Return the complete research request for this observation.", request)
    if measure(corpus.canonical(whole)) <= cap:
        rebuilt = add(whole, "complete_request")
    else:
        locked = {k: v for k, v in request.items() if k not in CHECK_FIELDS}
        rebuilt = add(packet(obs, "Choose the action and its non-certificate fields.", locked), "action")
        instruction = ("For this locked research action, calculate the exact certificate field at the specified "
                       "JSON path. If array_slice is supplied, return those items in order; bounds are half-open. "
                       "Return only the requested value.")

        def field(value, path, section=None):
            example = packet(obs, instruction, value, locked, path, section)
            if measure(corpus.canonical(example)) <= cap:
                return add(example, "certificate")
            if isinstance(value, dict) and value:
                return {k: field(v, [*path, k]) for k, v in sorted(value.items())}
            if isinstance(value, list) and len(value) > 1:
                start = section[0] if section is not None else 0
                mid = len(value)//2
                left = field(value[:mid], path, [start, start+mid])
                right = field(value[mid:], path, [start+mid, start+len(value)])
                return [*left, *right]
            if isinstance(value, list) and len(value) == 1:
                start = section[0] if section is not None else 0
                return [field(value[0], [*path, start])]
            return add(example, "certificate")

        for key in sorted(CHECK_FIELDS & request.keys()):
            rebuilt[key] = field(request[key], [key])
    require(equal(rebuilt, request), "factored request reconstruction mismatch")
    return parts


def validate_shard(source, shard):
    name = shard["file"]
    require(isinstance(name, str) and Path(name).name == name and name.endswith(".jsonl"), "invalid shard name")
    path = source/name
    require(path.is_file() and not path.is_symlink(), "missing or linked shard")
    require(corpus.file_summary(path) == {k: shard[k] for k in ("sha256", "file_bytes")}, "shard hash mismatch")
    return path


def export(source, dest, measure, cap, tokenizer_info, all_interactive=False):
    require(not dest.exists() and cap > 0, "invalid output or cap")
    manifest_bytes = (source/"manifest.json").read_bytes()
    original = json.loads(manifest_bytes)
    require(original.get("schema") == corpus.VERSION and original.get("split") == "train", "not a train corpus")
    require(equal(original["tokenizer"], tokenizer_info), "source tokenizer mismatch")
    totals = Counter()
    shards = []
    seen = set()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".taste-segments-", dir=dest.parent) as tmp:
        package = Path(tmp)/"package"
        package.mkdir()
        for shard in original["shards"]:
            path = validate_shard(source, shard)
            stage, level = shard["stage"], shard["level"]
            target = stage in (5, 6, 7, 8) and shard["group"].startswith("research_trace-")
            target = target and (all_interactive or shard["group"].endswith("-oversized"))
            if not target:
                if shard["group"].endswith("-oversized"):
                    totals["unsupported_or_unselected_oversized_documents"] += shard["documents"]
                continue
            handles, counts = {}, {}
            try:
                nrows, nbytes, ntokens = 0, 0, 0
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        row = json.loads(line)
                        nrows += 1
                        text = row["text"]
                        sha = corpus.digest(text.encode())
                        size = len(text.encode())
                        tokens = measure(text)
                        nbytes += size
                        ntokens += tokens
                        require(row["split"] == "train" and row["stage"] == stage and row["level"] == level
                                and row["lane"] == "research_trace" and row["sha256"] == sha
                                and row["text_tokens"] == tokens
                                and row["disposition"] == shard["group"].split("-")[-1],
                                "source row mismatch")
                        require(sha not in seen, "duplicate source")
                        seen.add(sha)
                        payload = json.loads(text)
                        corpus.check_observation(payload["observation"], level)
                        require(row["source_id"] == payload["observation"]["id"], "source identity mismatch")
                        totals.update(source_documents=1, source_text_tokens=tokens)
                        complete = True
                        for turn, obs, req in turns(stage, payload):
                            parts = split_turn(obs, req, measure, cap)
                            totals["verified_public_requests"] += 1
                            for i, part in enumerate(parts):
                                group = part["disposition"]
                                if group == "oversized":
                                    complete = False
                                if group not in handles:
                                    disposition = shard["group"].split("-")[-1]
                                    filename = f"taste{stage:02d}-l{level}-{group}-{disposition}.jsonl"
                                    handles[group] = (package/filename).open("x", encoding="utf-8")
                                    counts[group] = Counter()
                                record = {"schema": VERSION, "split": "train", "stage": stage, "level": level,
                                          "source_id": row["source_id"], "source_sha256": sha, "turn": turn,
                                          "part": i, "parts": len(parts),
                                          "sha256": corpus.digest(part["text"].encode()),
                                          **part}
                                handles[group].write(corpus.canonical(record)+"\n")
                                counts[group].update(documents=1, tokens=part["text_tokens"],
                                                     text_bytes=len(part["text"].encode()))
                        totals["sources_all_parts_fit" if complete else "sources_with_oversized_parts"] += 1
                require(nrows == shard["documents"] and nbytes == shard["text_bytes"] and ntokens == shard["tokens"],
                        "source shard accounting mismatch")
            finally:
                for handle in handles.values():
                    handle.close()
            for group, count in sorted(counts.items()):
                path = Path(handles[group].name)
                shards.append({"file": path.name, "stage": stage, "level": level, "group": group, **count,
                               **corpus.file_summary(path)})
                totals.update({group+"_"+k: v for k, v in count.items()})
        report = {"schema": VERSION, "split": "train", "source_manifest_sha256": corpus.digest(manifest_bytes),
                  "source_commit": original["source_commit"], "tokenizer": tokenizer_info, "max_text_tokens": cap,
                  "source_policy": "all_interactive" if all_interactive else "oversized_interactive_only",
                  "verification": "public_receipt_replay_and_exact_request_reconstruction",
                  "admission": "candidate_only", "totals": dict(totals), "shards": shards,
                  "warning": "Replacement segments; exclude parent source documents from the same training mixture."}
        (package/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        require(not dest.exists(), "destination appeared during export")
        package.rename(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=10000)
    parser.add_argument("--all-interactive", action="store_true")
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args(argv)
    source = args.input.resolve()
    info = json.loads((source/"manifest.json").read_text(encoding="utf-8"))["tokenizer"]
    if info["kind"] == "local_tokenizer_json":
        measure, actual = corpus.tokenizer(tokenizer_json=args.tokenizer_json, expected_sha=info["sha256"])
    elif info["kind"] == "reference_tiktoken":
        measure, actual = corpus.tokenizer(encoding=info["encoding"])
    else:
        parser.error("source requires exact tokenizer accounting")
    if measure is None:
        parser.error("provide the source tokenizer JSON")
    report = export(source, args.output.resolve(), measure, args.max_tokens, actual, args.all_interactive)
    print(json.dumps(report["totals"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
