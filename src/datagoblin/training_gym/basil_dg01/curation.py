"""Auditable, train-only curation for the bounded BASIL-DG-01 CPU gym.

Teacher correctness is rechecked by a caller-owned verifier. All input rows,
including rejected outputs, survive in the audit. Selection is provisional:
source rights and measured student uplift remain separate admission gates.

Token sequences are explicitly serialized as separately encoded prompt and
answer segments. Their concatenation, with no automatically added special
tokens, is the exported sequence. Token counts describe that sequence exactly.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DG_TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
DG_TOKENIZER_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DG_TOKENIZERS_VERSION = "0.22.2"
POLICIES = ("random", "confidence", "loop_gain", "shortest", "diversity")
PROMPT_SUFFIX = "\nAnswer:\n"
_DP_MEMORY_LIMIT = 64 * 1024 * 1024


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


@dataclass(frozen=True)
class TokenizedRecord:
    prompt_ids: tuple[int, ...]
    answer_ids: tuple[int, ...]

    @property
    def nonpadding_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.answer_ids)

    @property
    def target_tokens(self) -> int:
        return len(self.answer_ids)


class TokenAccountant:
    """An explicit local DG tokenizer or an explicitly selected byte proxy."""

    def __init__(self, encode: Callable[[str], Sequence[int]], metadata: Mapping[str, Any]):
        self._encode = encode
        self._metadata = dict(metadata)

    @classmethod
    def from_tokenizer_file(cls, path: str | Path) -> TokenAccountant:
        """Load a local tokenizer.json only after validating the DG SHA lock."""
        tokenizer_path = Path(path)
        actual = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if actual != DG_TOKENIZER_SHA256:
            raise ValueError(f"DG tokenizer SHA mismatch: expected {DG_TOKENIZER_SHA256}, got {actual}")
        try:
            import tokenizers
        except ImportError as exc:
            raise RuntimeError("The tokenizers package is required for the pinned local tokenizer") from exc
        if tokenizers.__version__ != DG_TOKENIZERS_VERSION:
            raise ValueError(
                f"DG tokenizer runtime mismatch: expected {DG_TOKENIZERS_VERSION}, got {tokenizers.__version__}"
            )
        tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
        tokenizer.encode_special_tokens = True
        tokenizer.no_truncation()
        tokenizer.no_padding()
        if tokenizer.get_vocab_size() != 49152:
            raise ValueError("DG tokenizer vocabulary mismatch")
        fixture = tokenizer.encode("∀ x, x = x", add_special_tokens=False).ids
        if fixture != [22052, 218, 1792, 28, 1792, 446, 1792]:
            raise ValueError("DG tokenizer Unicode fixture mismatch")
        return cls(
            lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
            {
                "mode": "DG_SMOLLM2",
                "name": "SmolLM2",
                "sha256": actual,
                "revision": DG_TOKENIZER_REVISION,
                "tokenizers_version": tokenizers.__version__,
                "encode_special_tokens": True,
                "unicode_fixture_passed": True,
                "vocab_size": tokenizer.get_vocab_size(),
            },
        )

    @classmethod
    def byte_proxy(cls) -> TokenAccountant:
        """Opt into a byte-token surrogate; this never claims DG token counts."""
        return cls(
            lambda text: list(text.encode("utf-8")),
            {
                "mode": "BYTE_PROXY",
                "name": "UTF-8 bytes",
                "sha256": None,
                "vocab_size": 256,
                "dg_token_counts": False,
                "explicit_surrogate": True,
            },
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def measure(self, row: Mapping[str, Any]) -> TokenizedRecord:
        prompt = row["prompt"] + PROMPT_SUFFIX
        return TokenizedRecord(tuple(self._encode(prompt)), tuple(self._encode(row["answer_text"])))


@dataclass
class SelectionResult:
    selected_rows: list[dict[str, Any]]
    audit_rows: list[dict[str, Any]]
    receipt: dict[str, Any]
    token_manifest: dict[str, Any]

    def write(self, output_dir: str | Path) -> dict[str, str]:
        """Write whole selected records, every audit outcome, and both manifests."""
        directory = Path(output_dir)
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ValueError("Curation output is nonempty; preserve the existing immutable receipt")
        directory.mkdir(parents=True, exist_ok=True)
        outputs: dict[str, str] = {}
        for filename, rows in (("selected.jsonl", self.selected_rows), ("audit.jsonl", self.audit_rows)):
            path = directory / filename
            with path.open("x", encoding="utf-8") as handle:
                handle.write("".join(_canonical_json(row) + "\n" for row in rows))
            outputs[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        for filename, value in (("selection_receipt.json", self.receipt), ("token_manifest.json", self.token_manifest)):
            path = directory / filename
            with path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
            outputs[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        return outputs


def _row_validation(row: Mapping[str, Any]) -> None:
    for key in ("root_id", "split", "family", "prompt", "answer_text"):
        if not isinstance(row.get(key), str) or (key != "answer_text" and not row[key].strip()):
            raise ValueError(f"Candidate requires string field {key}")
    if not isinstance(row.get("verified"), bool):
        raise ValueError("Candidate verified flag must be boolean")
    if row.get("verification_scope") != "final_answer_only":
        raise ValueError("BASIL-DG-01 accepts only the declared final_answer_only verification scope")
    if row.get("source_rights_review_required") is not True:
        raise ValueError("Candidates must retain source_rights_review_required=true")
    teacher = row.get("teacher")
    if not isinstance(teacher, Mapping):
        raise ValueError("Candidate requires teacher provenance")
    for key in ("model", "revision"):
        if not isinstance(teacher.get(key), str) or not teacher[key].strip():
            raise ValueError(f"Teacher requires a nonempty {key}")
    loops = teacher.get("loops")
    if not isinstance(loops, int) or isinstance(loops, bool) or loops < 1:
        raise ValueError("Teacher loops must be a positive integer")
    if not isinstance(row.get("features"), Mapping):
        raise ValueError("Candidate requires an explicit features mapping")
    _canonical_json(dict(row))


def _apportion(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    if not weights:
        return {}
    if any(not math.isfinite(value) or value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Quota weights must be finite, nonnegative, and have positive total")
    weight_sum = sum(weights.values())
    exact = {key: total * value / weight_sum for key, value in weights.items()}
    result = {key: math.floor(value) for key, value in exact.items()}
    remaining = total - sum(result.values())
    order = sorted(weights, key=lambda key: (-(exact[key] - result[key]), key))
    for key in order[:remaining]:
        result[key] += 1
    return result


def _length_bin(length: int, edges: tuple[int, ...]) -> str:
    lower = 0
    for upper in edges:
        if length <= upper:
            return f"{lower + 1}-{upper}"
        lower = upper
    return f"{lower + 1}+"


def _depth(row: Mapping[str, Any]) -> int | None:
    value = row.get("depth")
    if value is None and isinstance(row.get("problem"), Mapping):
        value = row["problem"].get("depth")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _complete_subset(
    ordered: list[int], costs: Mapping[int, int], quota: int
) -> tuple[list[int], dict[str, Any]]:
    """Maximize reachable spend, then lexicographically prefer ranked records.

    Integer bitsets implement exact subset-sum feasibility. A declared memory
    cap switches to a deterministic complete-record greedy pack for large
    input collections; its receipt discloses the weaker budget guarantee.
    """
    active = [index for index in ordered if 0 < costs[index] <= quota]
    if not active or quota <= 0:
        return [], {"solver": "exact_subset_sum", "reachable_tokens": 0, "exact_reachable_spend": True}
    ceiling = min(quota, sum(costs[index] for index in active))
    estimate = (len(active) + 1) * ((ceiling + 8) // 8 + 32)
    if estimate > _DP_MEMORY_LIMIT:
        selected: list[int] = []
        spent = 0
        for index in active:
            if spent + costs[index] <= quota:
                selected.append(index)
                spent += costs[index]
        return selected, {
            "solver": "greedy_memory_capped",
            "reachable_tokens": spent,
            "exact_reachable_spend": False,
            "estimated_dp_bytes": estimate,
            "dp_memory_limit_bytes": _DP_MEMORY_LIMIT,
        }
    mask = (1 << (ceiling + 1)) - 1
    suffix = [1] * (len(active) + 1)
    for offset in range(len(active) - 1, -1, -1):
        tail = suffix[offset + 1]
        suffix[offset] = (tail | (tail << costs[active[offset]])) & mask
    target = suffix[0].bit_length() - 1
    remaining = target
    selected = []
    for offset, index in enumerate(active):
        cost = costs[index]
        if remaining >= cost and (suffix[offset + 1] >> (remaining - cost)) & 1:
            selected.append(index)
            remaining -= cost
    if remaining:
        raise RuntimeError("Subset reconstruction failed")
    return selected, {"solver": "exact_subset_sum", "reachable_tokens": target, "exact_reachable_spend": True}


def curate_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    budget_tokens: int,
    accountant: TokenAccountant,
    verifier: Callable[[Mapping[str, Any]], bool],
    seed: int = 0,
    family_weights: Mapping[str, float] | None = None,
    length_bin_edges: tuple[int, ...] = (64, 128, 256, 512),
) -> SelectionResult:
    """Select whole verified train examples at shared family/length quotas.

    ``verifier`` is an environment-owned callback, called on training rows.
    It must return a literal boolean. A row's self-reported ``verified`` flag
    never substitutes for that check. The returned dataset remains a research
    candidate and cannot promote a training or corpus policy.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown curation policy {policy!r}")
    if not isinstance(budget_tokens, int) or isinstance(budget_tokens, bool) or budget_tokens < 0:
        raise ValueError("budget_tokens must be a nonnegative integer")
    if not callable(verifier):
        raise ValueError("An independent verification callback is required")
    if any(not isinstance(edge, int) or isinstance(edge, bool) or edge <= 0 for edge in length_bin_edges):
        raise ValueError("Length-bin edges must be positive integers")
    if tuple(sorted(set(length_bin_edges))) != length_bin_edges:
        raise ValueError("Length-bin edges must be strictly increasing")

    # Validate custody before any verifier executes or any selection is made.
    materialized = [json.loads(_canonical_json(dict(row))) for row in rows]
    root_splits: dict[str, str] = {}
    prompt_splits: dict[str, str] = {}
    for row in materialized:
        _row_validation(row)
        for ledger, identity, label in (
            (root_splits, row["root_id"], "root"),
            (prompt_splits, _normalized(row["prompt"]), "normalized prompt"),
        ):
            previous = ledger.setdefault(identity, row["split"])
            if previous != row["split"]:
                raise ValueError(f"Split collision for {label}: {previous!r} and {row['split']!r}")

    audit: list[dict[str, Any]] = []
    measured: dict[int, TokenizedRecord] = {}
    base_indices: list[int] = []
    seen_roots: set[str] = set()
    seen_semantics: set[tuple[str, str]] = set()
    for index, row in enumerate(materialized):
        entry: dict[str, Any] = {
            "row_index": index,
            "candidate_sha256": _sha(row),
            "candidate": row,
            "status": "rejected",
            "reason": None,
        }
        audit.append(entry)
        if row["split"] != "train":
            entry["reason"] = "non_train_split"
            continue
        if not row["answer_text"].strip():
            entry["reason"] = "empty_answer"
            continue
        try:
            checked = verifier(row)
            if not isinstance(checked, bool):
                raise TypeError("Verifier must return a literal bool")
        except Exception as exc:  # A malformed proposal cannot bypass the verifier.
            entry.update(reason="verification_error", verifier_error_type=type(exc).__name__)
            continue
        entry["independent_verifier_accepted"] = checked
        if not checked:
            entry["reason"] = "independent_verification_failed"
            continue
        if not row["verified"]:
            entry["reason"] = "candidate_not_claimed_verified"
            continue
        semantics = (_normalized(row["prompt"]), _normalized(row["answer_text"]))
        if semantics in seen_semantics:
            entry["reason"] = "duplicate_semantic_record"
            continue
        if row["root_id"] in seen_roots:
            entry["reason"] = "duplicate_root"
            continue
        seen_roots.add(row["root_id"])
        seen_semantics.add(semantics)
        record = accountant.measure(row)
        if record.nonpadding_tokens <= 0 or record.target_tokens <= 0:
            entry["reason"] = "empty_tokenized_record"
            continue
        measured[index] = record
        entry["token_counts"] = {
            "nonpadding_tokens": record.nonpadding_tokens,
            "prompt_tokens": len(record.prompt_ids),
            "supervised_target_tokens": record.target_tokens,
        }
        entry["length_bin"] = _length_bin(record.nonpadding_tokens, length_bin_edges)
        entry["status"] = "eligible"
        base_indices.append(index)

    family_counts = Counter(materialized[index]["family"] for index in base_indices)
    if family_weights is None:
        weights = {key: float(count) for key, count in sorted(family_counts.items())}
    else:
        weights = {str(key): float(value) for key, value in family_weights.items()}
        if set(family_counts) - set(weights):
            raise ValueError("Explicit family weights must cover every verified training family")
    family_quotas = _apportion(budget_tokens, weights)
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in base_indices:
        strata[(materialized[index]["family"], audit[index]["length_bin"])].append(index)
    stratum_quotas: dict[tuple[str, str], int] = {}
    for family, quota in family_quotas.items():
        bin_counts = {key[1]: float(len(indices)) for key, indices in strata.items() if key[0] == family}
        if not bin_counts:
            stratum_quotas[(family, "unavailable")] = quota
        else:
            for bin_name, bin_quota in _apportion(quota, bin_counts).items():
                stratum_quotas[(family, bin_name)] = bin_quota

    rarity = Counter((materialized[index]["family"], _depth(materialized[index])) for index in base_indices)
    rng = random.Random(seed)
    random_scores = {index: rng.random() for index in base_indices}
    scores: dict[int, float] = {}
    for index in base_indices:
        row = materialized[index]
        if policy in ("confidence", "loop_gain"):
            value = row["features"].get(policy)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                audit[index].update(status="rejected", reason=f"missing_or_invalid_{policy}")
                continue
            if policy == "confidence" and not 0 <= value <= 1:
                audit[index].update(status="rejected", reason="confidence_out_of_range")
                continue
            scores[index] = float(value)
        elif policy == "shortest":
            scores[index] = -float(measured[index].nonpadding_tokens)
        elif policy == "diversity":
            depth = _depth(row)
            if depth is None:
                audit[index].update(status="rejected", reason="missing_or_invalid_depth")
                continue
            scores[index] = 1.0 / rarity[(row["family"], depth)]
        else:
            scores[index] = random_scores[index]
        audit[index]["selection_score"] = scores[index]

    selected_indices: list[int] = []
    stratum_receipts: list[dict[str, Any]] = []
    costs = {index: record.nonpadding_tokens for index, record in measured.items()}
    for (family, bin_name), quota in sorted(stratum_quotas.items()):
        indices = strata.get((family, bin_name), [])
        available = [index for index in indices if index in scores]
        ordered = sorted(available, key=lambda index: (-scores[index], audit[index]["candidate_sha256"]))
        chosen, solver = _complete_subset(ordered, costs, quota)
        selected_indices.extend(chosen)
        spent = sum(costs[index] for index in chosen)
        stratum_receipts.append({
            "family": family,
            "length_bin": bin_name,
            "quota_tokens": quota,
            "base_pool_roots": len(indices),
            "policy_eligible_roots": len(available),
            "selected_roots": len(chosen),
            "selected_nonpadding_tokens": spent,
            "underfill_tokens": quota - spent,
            **solver,
        })
    selected_set = set(selected_indices)
    selected: list[dict[str, Any]] = []
    record_manifest: list[dict[str, Any]] = []
    for index, entry in enumerate(audit):
        if index in selected_set:
            entry.update(status="selected", reason=None)
            record = measured[index]
            exported = dict(materialized[index])
            exported["token_ids"] = [*record.prompt_ids, *record.answer_ids]
            exported["target_start"] = len(record.prompt_ids)
            exported["token_counts"] = entry["token_counts"]
            exported["tokenizer_mode"] = accountant.metadata["mode"]
            exported["training_ready"] = False
            selected.append(exported)
            record_manifest.append({
                "root_id": exported["root_id"],
                "candidate_sha256": entry["candidate_sha256"],
                "token_ids_sha256": _sha(exported["token_ids"]),
                **entry["token_counts"],
            })
        elif entry["status"] == "eligible":
            entry.update(status="eligible_not_selected", reason="quota_or_ranking")

    spent = sum(measured[index].nonpadding_tokens for index in selected_indices)
    targets = sum(measured[index].target_tokens for index in selected_indices)
    common_pool = [
        {"candidate_sha256": audit[index]["candidate_sha256"], "tokens": costs[index]}
        for index in base_indices
    ]
    by_family: dict[str, dict[str, int]] = {}
    for family in sorted({row["family"] for row in materialized} | set(weights)):
        entries = [entry for entry in audit if entry["candidate"]["family"] == family]
        by_family[family] = {
            "input_rows": len(entries),
            "train_rows": sum(entry["candidate"]["split"] == "train" for entry in entries),
            "claimed_verified_train_rows": sum(
                entry["candidate"]["split"] == "train" and entry["candidate"]["verified"] for entry in entries
            ),
            "verified_unique_train_roots": family_counts.get(family, 0),
            "selected_roots": sum(entry["status"] == "selected" for entry in entries),
            "rejected_rows": sum(entry["status"] == "rejected" for entry in entries),
        }
    receipt = {
        "schema": "basil-dg01-selection-v1",
        "status": "PROVISIONAL_CURATION_ONLY",
        "policy": policy,
        "seed": seed,
        "input_rows": len(materialized),
        "audit_rows": len(audit),
        "common_verified_train_pool_roots": len(base_indices),
        "common_pool_sha256": _sha(common_pool),
        "requested_nonpadding_tokens": budget_tokens,
        "selected_nonpadding_tokens": spent,
        "supervised_target_tokens": targets,
        "underfill_tokens": budget_tokens - spent,
        "exact_budget_filled": spent == budget_tokens,
        "complete_examples_only": True,
        "selected_roots": len(selected),
        "selected_root_ids": [row["root_id"] for row in selected],
        "family_quota_tokens": family_quotas,
        "quota_basis": "common verified train root counts, or explicit family weights; root-count length-bin weights",
        "quota_redistribution": False,
        "length_bin_edges": list(length_bin_edges),
        "strata": stratum_receipts,
        "by_family": by_family,
        "rejection_reasons": dict(
            sorted(Counter(entry["reason"] for entry in audit if entry["status"] == "rejected").items())
        ),
        "tokenizer": accountant.metadata,
        "verification_scope": "final_answer_only",
        "reasoning_verified": False,
        "source_rights_review_required": True,
        "training_ready": False,
        "student_uplift_measured": False,
        "promotion_authorized": False,
        "diversity_interpretation": (
            "inverse frequency of (task family, declared depth); simple heuristic, no BPD claim"
        ),
    }
    token_manifest = {
        "schema": "basil-dg01-token-manifest-v1",
        "tokenizer": accountant.metadata,
        "budget_unit": "nonpadding_input_plus_target_positions",
        "serialization": {
            "prompt_segment": "prompt + suffix",
            "prompt_suffix": PROMPT_SUFFIX,
            "answer_segment": "answer_text",
            "encoding": "encode segments independently, then concatenate",
            "special_tokens_added": False,
            "padding_tokens": 0,
            "truncated_tokens": 0,
            "cross_record_packing": False,
        },
        "requested_nonpadding_tokens": budget_tokens,
        "selected_nonpadding_tokens": spent,
        "prompt_tokens": spent - targets,
        "supervised_target_tokens": targets,
        "underfill_tokens": budget_tokens - spent,
        "records": record_manifest,
    }
    return SelectionResult(selected, audit, receipt, token_manifest)
