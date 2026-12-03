"""DataGoblin response-only projections from independently verified train roots."""

from __future__ import annotations

import json
from pathlib import Path

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json

from .benchmark import counterfactuals, parameters
from .language import Signature, inputs, parse, semantic_id
from .verify import reference

SCHEMA = "creative-induction-v1"
LANES = ("research_action_sft", "counterfactual_preferences", "research_value",
         "adaptive_computation", "eval_generator_synthesis", "strategy_invention",
         "representation_discovery", "abstraction_repair", "failure_diagnosis", "verified_programs")


def projected(kind, row, state, target, identity):
    context = {"research_state": state["research_state"], "observations": state["observations"]}
    example_id = sha256_json([kind, context, target])
    return {"schema_version": SCHEMA, "campaign": "CI-13", "kind": kind, "id": example_id,
            "root": row["world_id"], "family": row["domain"], "split": "train",
            "semantic_id": identity, "input": context, "target": target,
            "verification": {"status": "finite_exhaustive", "receipt_id": row["verification"]["receipt_id"]},
            "loss": {"boundary": "response_only", "field": "target", "eligible": True},
            "episode_digest": row["receipt_id"], "source_model": {"provider": "symbolic", "model": None}}


def validate_record(record):
    if (record.get("schema_version") != SCHEMA or record.get("campaign") != "CI-13"
            or record.get("split") != "train" or record.get("kind") not in LANES
            or record.get("verification", {}).get("status") != "finite_exhaustive"
            or record.get("loss") != {"boundary": "response_only", "field": "target", "eligible": True}
            or not isinstance(record.get("target"), dict)
            or set(record.get("input", {})) != {"research_state", "observations"}):
        raise ValueError("CI-13 evidence gate")
    if record["id"] != sha256_json([record["kind"], record["input"], record["target"]]):
        raise ValueError("CI-13 record digest mismatch")


def _admissible(row, forbidden):
    ver = row["verification"] or {}
    return (row["split"] == "train" and row["program"] is not None and ver.get("status") == "finite_exhaustive"
            and row["exact"] and ver["semantic_id"] == row["semantic_target"]
            and ver["semantic_id"] not in forbidden)


def _expanded(expr, defs):
    from .language import Expr, substitute

    if isinstance(expr.name, int):
        return expr
    args = tuple(_expanded(x, defs) for x in expr.args)
    if expr.name in defs:
        return _expanded(substitute(defs[expr.name], args), defs)
    return Expr(expr.name, args)


def _blocked_subprograms(row, expr, forbidden):
    from .archive import subtrees
    from .language import DOMAINS, type_of

    domain = row["domain"]
    params = tuple(row["public"]["signature"]["inputs"])
    for term in subtrees(expr):
        if term.size == 1 and isinstance(term.name, int):
            continue
        sig = Signature(params, type_of(term, params, DOMAINS[domain]))
        digest = semantic_id(domain, sig, (reference(term, args, {}) for args in inputs(sig)))
        if digest in forbidden:
            return True
    return False


def _lane_rows(groups, forbidden, seconds):
    seen_documents, seen_meanings = set(), set()
    for rows in groups:
        if any(row["split"] != "train" or row["semantic_target"] in forbidden for row in rows):
            continue
        if rows[0]["regime"] is None:
            continue
        eligible = [row for row in rows if _admissible(row, forbidden)]
        if not eligible:
            continue
        ranked = sorted(eligible, key=lambda row: (row["costs"]["unit_cost"], row["arm"]))
        selected = ranked[0]
        thought, receipts = counterfactuals(rows, parameters(selected["regime"], seconds))
        by_arm = {r["action"]["parameters"].get("arm"): r for r in receipts}
        selected_receipt = by_arm[selected["arm"]]
        identity = selected["verification"]["semantic_id"]
        definitions = {op: parse(value) for op, value in selected["definitions"].items()}
        expr = _expanded(parse(selected["program"]), definitions)
        if _blocked_subprograms(selected, expr, forbidden):
            continue
        choice = selected_receipt["action"]
        outcomes = [{"action": item["action"], "value": item["research_value"], "status": item["status"],
                     "receipt_id": item["receipt_id"]} for item in receipts]
        contenders = [row for row in rows if row["arm"] != selected["arm"]
                      and (not row["exact"] or row["costs"]["unit_cost"] > selected["costs"]["unit_cost"])]
        useable_outcomes = [(item["action"], item["value"]) for item in outcomes]
        base = {
            "research_action_sft": {"action": choice, "lineage": [selected_receipt["receipt_id"]]},
            "research_value": {"outcomes": outcomes},
            "adaptive_computation": {"action": choice, "stop_after": "independent_check",
                                     "budget": selected_receipt["budget"]},
            "verified_programs": {"program": expr.json(), "signature": selected["public"]["signature"]},
        }
        if contenders:
            alternative = min(contenders, key=lambda row: (row["exact"], row["costs"]["unit_cost"], row["arm"]))
            base["counterfactual_preferences"] = {"chosen": choice, "rejected": by_arm[alternative["arm"]]["action"],
                                                   "observed_values": useable_outcomes}
        failed = [item for item in outcomes if item["action"]["type"] != "STOP"
                  and item["value"]["verified_capability_gain"] == 0]
        if failed:
            base["failure_diagnosis"] = {"failed_actions": [
                {"action": item["action"], "category": (
                    "refuted_on_finite_universe" if by_arm[item["action"]["parameters"]["arm"]]["result"][
                        "verification_status"] == "refuted" else "search_exhausted"
                )} for item in failed]}
        if selected["routed_strategy"] == "classical":
            base["strategy_invention"] = {"strategy": "domain_specific_baseline",
                                          "verified_plan": expr.json()}
        if selected["routed_strategy"] == "semantic":
            base["representation_discovery"] = {"representation": "observational_equivalence",
                                                  "action": choice}
        for kind, target in base.items():
            record = projected(kind, selected, thought, target, identity)
            meaning = (kind, identity, sha256_json(thought) if kind != "verified_programs" else "")
            if record["id"] in seen_documents or meaning in seen_meanings:
                continue
            validate_record(record)
            seen_documents.add(record["id"])
            seen_meanings.add(meaning)
            yield record


def _tokenizer(tokenizer_path):
    if tokenizer_path is None:
        return None, None
    digest = sha256_file(tokenizer_path)
    if tokenizer_path.suffix == ".tiktoken":
        from tiktoken import Encoding
        from tiktoken.load import load_tiktoken_bpe

        expected = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
        if digest != expected:
            raise ValueError("expected the pinned cl100k_base ranks")
        # Pattern from OpenAI tiktoken's MIT-licensed cl100k_base registry.
        pattern = (
            r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+|"
            r" ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
        )
        tok = Encoding("cl100k_base", pat_str=pattern, special_tokens={},
                       mergeable_ranks=load_tiktoken_bpe(str(tokenizer_path), expected_hash=expected))
        encode = lambda value: len(tok.encode_ordinary(value))  # noqa: E731
        name = "cl100k_base"
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))
        tok.no_truncation()
        tok.no_padding()
        encode = lambda value: len(tok.encode(value, add_special_tokens=False).ids)  # noqa: E731
        name = "huggingface-tokenizer-json"
    serialization = "canonical UTF-8 JSONL with newline, independently encoded rows, no special tokens"
    return encode, {"format": name, "sha256": digest, "serialization": serialization}


def emit(groups, directory, forbidden, seconds, tokenizer_path=None):
    directory.mkdir(parents=True, exist_ok=True)
    encode, tokenizer = _tokenizer(tokenizer_path)
    lanes = {kind: [] for kind in LANES}
    for record in _lane_rows(groups, forbidden, seconds):
        lanes[record["kind"]].append(canonical_json(record) + "\n")
    shards = {}
    for kind, lines in lanes.items():
        path = directory / f"{kind}.jsonl"
        path.write_text("".join(lines), encoding="utf-8", newline="\n")
        shards[kind] = {"path": path.name, "sha256": sha256_file(path), "records": len(lines),
                        "bytes": path.stat().st_size, "tokens": sum(map(encode, lines)) if encode else None}
    total = sum(s["tokens"] or 0 for s in shards.values()) if encode else None
    # Intake position counts across separately consumable views. Reusing a root
    # across lanes does not create an additional unique training world.
    result = {"schema_version": SCHEMA, "campaign": "CI-13", "split": "train", "tokenizer": tokenizer,
              "held_out_semantics_commitment": sha256_json(sorted(forbidden)), "shards": shards,
              "serialized_tokens": total, "unique_semantic_roots": len({
                  json.loads(line)["semantic_id"] for lines in lanes.values() for line in lines}),
              "intake_targets": {str(n): (total >= n if total is not None else None)
                                 for n in (10_000, 100_000, 1_000_000)}}
    (directory / "manifest.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
    return result


def load_shard(directory: Path, kind: str):
    """Yield response-only rows after checking train custody and the shard hash."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("split") != "train" or manifest.get("schema_version") != SCHEMA or kind not in LANES:
        raise ValueError("invalid train manifest")
    shard = manifest["shards"][kind]
    path = directory / f"{kind}.jsonl"
    if path.name != shard["path"] or sha256_file(path) != shard["sha256"]:
        raise ValueError("distillation shard changed")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != shard["records"]:
        raise ValueError("distillation shard size mismatch")
    seen = set()
    for line in lines:
        record = json.loads(line)
        validate_record(record)
        if record["kind"] != kind or record["id"] in seen:
            raise ValueError("distillation kind or uniqueness")
        seen.add(record["id"])
        yield record
