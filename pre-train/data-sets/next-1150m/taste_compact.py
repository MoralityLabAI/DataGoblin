"""Project replay-verified research decisions into bounded Aleph training views.

These are deliberately partial receipts, not reconstructed full trajectories.
The original canonical episode identity survives every projection.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

from datagoblin.training_gym import taste_corpus as c
from datagoblin.training_gym import taste_prospective as p
from datagoblin.training_gym import taste_recover as recover
from datagoblin.training_gym import taste_release as release
from datagoblin.training_gym import taste_segments as segments

from taste_candidates import CONTEXT, VIEW_CAP, load_frozen, require, token_identity

STAGES = (5, 6, 7, 8)
SCORING = {
    5: "Maximize expanded predictive disagreement p(1-p)/cost; tie-break by smaller row.",
    6: "Maximize target Brier-risk gain per cost among exact-fill rows if any; tie-break by smaller row.",
    7: "Maximize the minimum nominal/skeptical/broad target-risk gain per cost among exact-fill rows "
       "if any; tie-break by smaller row.",
    8: "Gated theory registration; for a query maximize mixture target gain plus between-model variance/4 "
       "plus search disagreement/8; tie-break by smaller row.",
}
BASE_FIELDS = ("core_evidence", "compound_evidence", "bayes_factor", "compound_posterior")
ACTION_FIELDS = ("kind", "row", "forecast", "challenger", "extension", "code", "adopt", "forecasts", "abstain")


def action(req):
    return {k: req[k] for k in ACTION_FIELDS if k in req}


def evidence(stage, req):
    if req["kind"] == "register":
        return {"registration": req["registration"]}
    if stage == 8:
        rc = req["receipt"]
        return {"base": {k: rc["base_evidence"][k] for k in BASE_FIELDS},
                "model_weights": rc["weights"], "peak_critic_e": rc["peak_e"], "alarm": rc["alarm"]}
    result = {k: req["receipt"][k] for k in BASE_FIELDS}
    if stage == 6:
        result["target_risk"] = req["acquisition"]["target_risk"]
    if stage == 7:
        rc = req["robust_receipt"]["model_check"]
        result["extension"] = {k: rc[k] for k in (
            "class_evidence", "extension_bayes_factor", "extension_posterior", "alarm")}
    return result


def comparison(stage, req):
    """Return exact selected and runner-up objective values, checked against source."""
    require(req["kind"] == "query", "query required")
    if stage == 5:
        rows, key = req["receipt"]["frontier"], "disagreement_per_cost"
    elif stage == 6:
        rows, key = req["acquisition"]["queries"], "gain_per_cost"
    elif stage == 7:
        rows, key = req["robust_receipt"]["queries"], "robust_gain_per_cost"
    else:
        rows, key = req["receipt"]["frontier"], None
    if stage in (6, 7):
        rows = [r for r in rows if r["exact_fill"]] or rows

    def score(row):
        if key:
            return Fraction(row[key])
        return (Fraction(row["target_gain"]) + Fraction(row["between_model_variance"])/4
                + Fraction(row["search_disagreement"])/8)

    ordered = sorted(rows, key=lambda r: (-score(r), r["row"]))
    require(bool(ordered) and ordered[0]["row"] == req["row"], "source differs from declared reference objective")

    def item(row):
        return {"row": row["row"], "score": p.qstr(score(row)),
                **{k: row[k] for k in ("cost", "exact_fill") if k in row}}

    return {"chosen": item(ordered[0]), "runner_up": item(ordered[1]) if len(ordered) > 1 else None}


def make_view(stage, obs, req, count):
    """Try explicitly named projections; never truncate or fabricate exact values."""
    public = {k: v for k, v in obs.items() if k not in ("protocol", "acquisition_contract")}
    a = action(req)
    ev = evidence(stage, req)
    instruction = SCORING[stage]
    variants = []

    def add(kind, task, answer, extra=None):
        x = {"observation": public, "reference_rule": instruction, "task": task}
        if extra:
            x.update(extra)
        variants.append((kind, {"input": x, "target": answer}))

    if req["kind"] == "query":
        comp = comparison(stage, req)
        add("decision_comparison",
            "Return action, exact model evidence summary and chosen/runner-up objective values.",
            {"action": a, "evidence": ev, "comparison": comp})
        add("decision_comparison", "Return action and exact chosen/runner-up objective values.",
            {"action": a, "comparison": comp})
    elif req["kind"] == "register":
        add("registration", "Return the registered theory and its exact registration certificate.",
            {"action": a, "evidence": ev})
    elif req["kind"] == "finish":
        add("finish_evidence", "Return final forecasts/adoption and exact model evidence summary.",
            {"action": a, "evidence": ev})
    add("decision", "Return the non-certificate research action fields.", a)
    if req["kind"] == "finish":
        # A forecast subtask, explicitly identified as such, not a complete finish request.
        for n in (8, 4, 2, 1):
            rows = obs["holdout_rows"][:n]
            selected = [{"row": row, "forecast": req["forecasts"][i]}
                        for i, row in enumerate(rows)]
            if "abstain" in req:
                for i, item in enumerate(selected):
                    item["abstain"] = req["abstain"][i]
            extra = {k: a[k] for k in ("adopt", "challenger", "extension") if k in a}
            add("forecast_subset", "Return forecasts for the specified target rows, conditional on the locked model.",
                selected, {"target_rows": rows, "locked_model": extra})
    for kind, value in variants:
        text = c.canonical(value)
        tokens, token_sha = count(text)
        if 32 <= tokens <= CONTEXT:
            return {"kind": kind, "text": text, "aleph_tokens": tokens, "aleph_token_sha256": token_sha}
    return None


def views(stage, payload, count):
    checked = list(segments.turns(stage, payload))
    require(bool(checked) and checked[-1][2]["kind"] == "finish", "incomplete replay")
    query = [i for i, _, req in checked if req["kind"] == "query"]
    registered = [i for i, _, req in checked if req["kind"] == "register"]
    priorities = [checked[-1][0], *registered[:1], *query[:1], *query[-1:], *query[len(query)//2:len(query)//2+1]]
    order = list(dict.fromkeys([*priorities, *range(len(checked))]))
    found = []
    for i in order:
        _, obs, req = checked[i]
        view = make_view(stage, obs, req, count)
        if view:
            found.append({"turn": i, **view})
        if len(found) == VIEW_CAP:
            break
    return sorted(found, key=lambda r: r["turn"]), len(checked)


def export(parts, original, dest, reference_measure, info, count, source_revision):
    """Bind raw stage packages to the successful full release manifest."""
    require(not dest.exists(), "output exists")
    full, full_sha = release.manifest(original, release.VERSION, info)
    allowed = {x["source_manifest_sha256"] for x in full["sources"]}
    inputs = []
    for stage in STAGES:
        path = parts/f"taste-stage-{stage}"/"source"
        meta, sha = release.manifest(path, c.VERSION, info)
        require(sha in allowed and meta["source_commit"] == full["source_commit"], "foreign source package")
        require({tuple(x) for x in meta["plan"]} == {(stage, d) for d in c.STAGES[stage][1]}, "wrong stage plan")
        require(meta["count_per_context_level"] == full["count_per_context_level"], "wrong generation count")
        inputs.append((stage, path, meta, sha))
    totals = Counter()
    parents, text_hashes, token_hashes = set(), set(), set()
    stats = {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".taste-compact-", dir=dest.parent) as tmp:
        package = Path(tmp)/"package"
        package.mkdir()
        handles = {}
        try:
            for stage, path, meta, _ in inputs:
                n = 0
                for row in release.read_rows(path, meta, reference_measure):
                    require(row["stage"] == stage and row["lane"] == "research_trace", "wrong source lane")
                    n += 1
                    payload = json.loads(row["text"])
                    c.check_observation(payload["observation"], row["level"])
                    require(payload["observation"]["id"] == row["source_id"], "parent id mismatch")
                    root = (stage, row["source_id"])
                    require(root not in parents, "duplicate original parent")
                    parents.add(root)
                    result, requests = views(stage, payload, count)
                    totals.update(source_documents=1, source_reference_tokens=row["text_tokens"],
                                  verified_public_requests=requests)
                    kept = 0
                    for view in result:
                        text = view["text"]
                        sha = c.digest(text.encode())
                        token_sha = view["aleph_token_sha256"]
                        if sha in text_hashes or token_sha in token_hashes:
                            totals["exact_duplicate_views"] += 1
                            continue
                        text_hashes.add(sha)
                        token_hashes.add(token_sha)
                        refs = reference_measure(text)
                        require(refs <= 10000, "unexpected reference length")
                        name = f'taste{stage:02d}-l{row["level"]}-research_trace-candidate.jsonl'
                        if name not in handles:
                            handles[name] = (package/name).open("x", encoding="utf-8", newline="\n")
                            stats[name] = Counter()
                        record = {**row, **view, "schema": recover.VERSION, "origin": "compact_projection",
                                  "source_sha256": row["sha256"], "sha256": sha,
                                  "text_tokens": refs, "disposition": "candidate"}
                        handles[name].write(c.canonical(record)+"\n")
                        stat = {"documents": 1, "tokens": refs, "text_bytes": len(text.encode())}
                        stats[name].update(stat)
                        totals.update({"research_trace-candidate_"+k: v for k, v in stat.items()})
                        totals["aleph_tokens"] += view["aleph_tokens"]
                        totals["kind_"+view["kind"]] += 1
                        kept += 1
                    totals["parents_with_views" if kept else "parents_without_views"] += 1
                    totals["parents_at_four_views"] += int(kept == VIEW_CAP)
                require(n == meta["totals"]["source_rows"], "source parent count mismatch")
        finally:
            for handle in handles.values():
                handle.close()
        shards = [{"file": name, **values, **c.file_summary(package/name)}
                  for name, values in sorted(stats.items())]
        manifest = {"schema": recover.VERSION, "split": "train", "source_commit": full["source_commit"],
                    "projection_revision": source_revision, "source_release_manifest_sha256": full_sha,
                    "tokenizer": info, "max_text_tokens": 10000, "aleph_context": CONTEXT,
                    "max_views_per_parent": VIEW_CAP, "plan": [x for _, _, meta, _ in inputs for x in meta["plan"]],
                    "source_manifests": [sha for _, _, _, sha in inputs], "totals": dict(totals), "shards": shards,
                    "admission": "candidate_only",
                    "warning": "Alternative partial views of the same roots. Do not add to original release."}
        (package/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        require(not dest.exists(), "destination appeared")
        package.rename(dest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    info = json.loads((args.original/"manifest.json").read_text(encoding="utf-8"))["tokenizer"]
    require(info["kind"] == "reference_tiktoken", "reference tokenizer required")
    measure, actual = c.tokenizer(encoding=info["encoding"])
    tok = load_frozen(args.tokenizer)
    report = export(args.parts, args.original, args.output, measure, actual,
                    lambda text: token_identity(tok, text), c.source_revision())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
