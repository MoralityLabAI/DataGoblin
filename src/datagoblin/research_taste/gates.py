"""Custody, etiquette, safe XML, deduplication, and frozen-tokenizer gates."""
from __future__ import annotations

import hashlib
import re
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .schema import (
    EXPECTED_TOKENIZER_NAME,
    EXPECTED_TOKENIZER_REV,
    EXPECTED_TOKENIZER_SHA256,
    EXPECTED_TOKENIZER_VOCAB,
    MAX_PRESENTATIONS_PER_ROOT,
    SPLIT_SEED,
    NormalizedResearchEpisode,
)

# --- Secret & PII patterns ---
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    (
        "private_key_pem",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
SSN_PATTERN = re.compile(
    r"(?i)\b(?:ssn|social\s+security(?:\s+number)?)\s*[:#-]?\s*\d{3}-\d{2}-\d{4}\b"
)
LOCAL_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:\\Users\\[^\s\"'<>]+|/(?:Users|home)/[A-Za-z0-9._-]+/[^\s\"'<>]+)"
)

EVAL_BENCHMARK_MARKERS: tuple[str, ...] = (
    "prometheus-eval/into-the-unknown",
    "into-the-unknown",
    "frontier-evals/tree/main/project/paperbench",
    "paperbench",
    "scienceagentbench",
    "blade-bench",
    "ankilok/researchbench",
    "internscience/researchclawbench",
    "artificial-scientist-lab/scimuse",
)

# --- Safe JATS XML guard ---
_XML_ENTITY_RE = re.compile(r"<!\s*ENTITY\b", re.IGNORECASE)
_XML_DOCTYPE_INTERNAL_RE = re.compile(r"<!\s*DOCTYPE\b[^>]*\[", re.IGNORECASE | re.DOTALL)
_XML_DOCTYPE_SIMPLE_RE = re.compile(r"<!\s*DOCTYPE\b[^>\[]*>", re.IGNORECASE | re.DOTALL)


class UnsafeXMLError(ValueError):
    """Raised when XML contains entity definitions or internal DTD subsets."""


def sanitize_jats_xml(raw_xml: str | bytes) -> str:
    """Reject external/internal entity declarations before XML parsing.

    Allows standard JATS DOCTYPE declarations without internal subsets by stripping
    them prior to ElementTree parsing so zero external resolution can occur.
    """
    text = raw_xml.decode("utf-8", errors="replace") if isinstance(raw_xml, bytes) else raw_xml
    if _XML_ENTITY_RE.search(text):
        raise UnsafeXMLError("XML contains forbidden <!ENTITY declaration")
    if _XML_DOCTYPE_INTERNAL_RE.search(text):
        raise UnsafeXMLError("XML contains forbidden <!DOCTYPE internal DTD subset")
    return _XML_DOCTYPE_SIMPLE_RE.sub("", text, count=1)


def normalize_text_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def content_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text_for_hash(text).encode("utf-8")).hexdigest()


@dataclass
class EtiquetteScanResult:
    ok: bool
    rejection_reason: str | None
    secret_hits: list[str] = field(default_factory=list)
    redacted_emails: int = 0
    redacted_paths: int = 0
    cleaned_text: str = ""


def scan_and_redact_text(text: str) -> EtiquetteScanResult:
    """Screen text for hard secrets/SSNs (reject) and redact personal emails/local paths."""
    secret_hits: list[str] = []
    for name, pat in SECRET_PATTERNS:
        if pat.search(text):
            secret_hits.append(name)
    if secret_hits:
        return EtiquetteScanResult(
            ok=False,
            rejection_reason="secret_or_credential",
            secret_hits=secret_hits,
            cleaned_text="",
        )
    if SSN_PATTERN.search(text):
        return EtiquetteScanResult(
            ok=False,
            rejection_reason="unredacted_ssn_pii",
            cleaned_text="",
        )
    cleaned, email_count = EMAIL_PATTERN.subn("[REDACTED_EMAIL]", text)
    cleaned, path_count = LOCAL_PATH_PATTERN.subn("[REDACTED_PATH]", cleaned)
    return EtiquetteScanResult(
        ok=True,
        rejection_reason=None,
        redacted_emails=email_count,
        redacted_paths=path_count,
        cleaned_text=cleaned,
    )


def matches_eval_benchmark(text_or_id: str) -> str | None:
    low = text_or_id.lower()
    for marker in EVAL_BENCHMARK_MARKERS:
        if marker in low:
            return marker
    return None


# --- Deterministic cross-process MinHash (zlib.crc32, never Python hash()) ---
_MINHASH_NUM_PERM = 64
_MINHASH_BANDS = 8
_MINHASH_ROWS = 8
_MINHASH_MERSENNE = (1 << 32) - 1
_MINHASH_A = tuple((0x9E3779B1 * (i + 1) + 0x85EBCA6B) & _MINHASH_MERSENNE | 1 for i in range(_MINHASH_NUM_PERM))
_MINHASH_B = tuple((0xC2B2AE35 * (i + 1) + 0x27D4EB2F) & _MINHASH_MERSENNE for i in range(_MINHASH_NUM_PERM))
_WORD_RE = re.compile(r"[a-z0-9]+")

try:
    import numpy as _np

    _NP_A = _np.array(_MINHASH_A, dtype=_np.uint64)
    _NP_B = _np.array(_MINHASH_B, dtype=_np.uint64)
except ImportError:  # pragma: no cover
    _np = None
    _NP_A = None
    _NP_B = None


def compute_minhash(text: str, *, shingle_k: int = 5, max_words: int = 1000) -> tuple[int, ...]:
    """Compute a deterministic 64-permutation MinHash signature using zlib.crc32."""
    words = _WORD_RE.findall(text.lower())[:max_words]
    if len(words) < shingle_k:
        shingles = {" ".join(words)} if words else {""}
    else:
        shingles = {
            " ".join(words[i : i + shingle_k])
            for i in range(0, len(words) - shingle_k + 1)
        }
    crcs = [zlib.crc32(s.encode("utf-8")) & _MINHASH_MERSENNE for s in shingles]
    if not crcs:
        return (0,) * _MINHASH_NUM_PERM
    if _np is not None:
        arr = _np.fromiter(crcs, dtype=_np.uint64, count=len(crcs))[:, None]
        mins = ((arr * _NP_A + _NP_B) & _np.uint64(_MINHASH_MERSENNE)).min(axis=0)
        return tuple(int(x) for x in mins.tolist())
    sig: list[int] = []
    for a, b in zip(_MINHASH_A, _MINHASH_B):
        m = _MINHASH_MERSENNE
        for c in crcs:
            h = (a * c + b) & _MINHASH_MERSENNE
            if h < m:
                m = h
        sig.append(m)
    return tuple(sig)


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / float(len(sig_a))


def minhash_lsh_keys(sig: Sequence[int]) -> list[tuple[int, bytes]]:
    keys: list[tuple[int, bytes]] = []
    for b in range(_MINHASH_BANDS):
        start = b * _MINHASH_ROWS
        chunk = sig[start : start + _MINHASH_ROWS]
        keys.append((b, struct.pack("<8I", *chunk)))
    return keys


class NearDuplicateIndex:
    """Exact + LSH MinHash near-duplicate detector for intra- and cross-corpus checks."""

    def __init__(self, *, jaccard_threshold: float = 0.80) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.exact_hashes: dict[str, str] = {}
        self.signatures: dict[str, tuple[int, ...]] = {}
        self.buckets: dict[tuple[int, bytes], list[str]] = defaultdict(list)

    def add_reference(self, doc_id: str, text: str, *, include_minhash: bool = True) -> None:
        h = content_sha256(text)
        self.exact_hashes.setdefault(h, doc_id)
        if include_minhash:
            sig = compute_minhash(text)
            self.signatures[doc_id] = sig
            for k in minhash_lsh_keys(sig):
                self.buckets[k].append(doc_id)

    def check_and_add(
        self, doc_id: str, text: str, *, add_if_unique: bool = True
    ) -> tuple[str | None, str | None, float]:
        """Return (dup_kind, matched_doc_id, jaccard) where dup_kind is 'exact'|'near'|None."""
        h = content_sha256(text)
        if h in self.exact_hashes:
            return ("exact", self.exact_hashes[h], 1.0)
        sig = compute_minhash(text)
        keys = minhash_lsh_keys(sig)
        candidates: set[str] = set()
        for k in keys:
            bucket = self.buckets.get(k)
            if bucket:
                # Bound bucket comparisons for extreme boilerplate collisions.
                candidates.update(bucket[:64])
        best_id: str | None = None
        best_sim = 0.0
        for cid in candidates:
            sim = minhash_jaccard(sig, self.signatures[cid])
            if sim > best_sim:
                best_sim = sim
                best_id = cid
        if best_id is not None and best_sim >= self.jaccard_threshold:
            return ("near", best_id, best_sim)
        if add_if_unique:
            self.exact_hashes[h] = doc_id
            self.signatures[doc_id] = sig
            for k in keys:
                self.buckets[k].append(doc_id)
        return (None, None, best_sim)


# --- Connected-component root custody & deterministic split ---
class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> str:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        # Deterministic canonical representative (lexicographically smallest).
        if ra < rb:
            self.parent[rb] = ra
            return ra
        self.parent[ra] = rb
        return rb


def deterministic_split_for_component(
    component_id: str,
    *,
    seed: str = SPLIT_SEED,
    train_frac: float = 0.80,
    dev_frac: float = 0.10,
) -> str:
    digest = hashlib.sha256(f"{seed}:{component_id}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if val < train_frac:
        return "train"
    if val < train_frac + dev_frac:
        return "dev"
    return "test"


def assign_connected_component_splits(
    episodes: list[NormalizedResearchEpisode],
    *,
    official_holdout_roots: set[str] | None = None,
    extra_edges: Sequence[tuple[str, str]] = (),
    seed: str = SPLIT_SEED,
) -> tuple[dict[str, str], dict[str, int]]:
    """Freeze connected components over roots, split groups, IDs, and near-dup edges.

    Returns (episode_id -> assigned_split, presentation_counts_by_root).
    Enforces MAX_PRESENTATIONS_PER_ROOT and ensures official holdout components never enter train/dev.
    """
    holdouts = set(official_holdout_roots or ())
    uf = UnionFind()
    id_to_first_root: dict[str, str] = {}
    root_has_holdout: set[str] = set()

    for ep in episodes:
        root = str(ep.identity["canonical_root"])
        sgroup = str(ep.identity.get("split_group") or root)
        uf.find(root)
        uf.union(root, sgroup)
        for oid in ep.identity.get("original_ids") or []:
            oid_s = str(oid)
            if oid_s in id_to_first_root:
                uf.union(root, id_to_first_root[oid_s])
            else:
                id_to_first_root[oid_s] = root
            if oid_s in holdouts:
                root_has_holdout.add(root)
        for edge_target in ep.identity.get("lineage_edges") or []:
            uf.union(root, str(edge_target))
        if root in holdouts or sgroup in holdouts or ep.identity.get("original_split") == "official_test":
            root_has_holdout.add(root)

    for a, b in extra_edges:
        uf.union(a, b)

    holdout_components = {uf.find(r) for r in root_has_holdout}

    # For small discrete topic-grouped sources (e.g. AI-Researcher with 7 topics),
    # ensure deterministic non-empty dev and test topics while preserving whole-topic custody.
    ai_topic_components = sorted(
        {
            uf.find(str(ep.identity["canonical_root"]))
            for ep in episodes
            if ep.source_name == "stanford_ai_researcher"
            and uf.find(str(ep.identity["canonical_root"])) not in holdout_components
        },
        key=lambda c: hashlib.sha256(f"{seed}:ai_topic:{c}".encode("utf-8")).hexdigest(),
    )
    forced_component_split: dict[str, str] = {}
    if len(ai_topic_components) >= 3:
        forced_component_split[ai_topic_components[0]] = "test"
        forced_component_split[ai_topic_components[1]] = "dev"
        for c in ai_topic_components[2:]:
            forced_component_split[c] = "train"

    presentation_counts: dict[str, int] = defaultdict(int)
    assignments: dict[str, str] = {}

    for ep in episodes:
        root = str(ep.identity["canonical_root"])
        comp = uf.find(root)
        ep.identity["component_id"] = comp
        presentation_counts[root] += 1
        ep.presentation_index = presentation_counts[root]
        if presentation_counts[root] > MAX_PRESENTATIONS_PER_ROOT:
            split = "quarantine"
            ep.metadata["exclusion_reason"] = "exceeded_max_presentations_per_root"
        elif comp in holdout_components:
            split = "official_test"
        elif comp in forced_component_split:
            split = forced_component_split[comp]
        else:
            split = deterministic_split_for_component(comp, seed=seed)
        ep.identity["assigned_split"] = split
        assignments[ep.episode_id] = split

    return assignments, dict(presentation_counts)


# --- Frozen Aleph (SmolLM2-135M) Tokenizer ---
class FrozenSmolLM2Tokenizer:
    """Exact frozen SmolLM2-135M tokenizer with SHA-256 and vocab integrity check."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        from tokenizers import Tokenizer

        self.path = Path(tokenizer_json_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Frozen tokenizer not found: {self.path}")
        actual_sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if actual_sha != EXPECTED_TOKENIZER_SHA256:
            raise ValueError(
                f"Tokenizer SHA-256 mismatch: expected {EXPECTED_TOKENIZER_SHA256}, got {actual_sha}"
            )
        self._tok = Tokenizer.from_file(str(self.path))
        actual_vocab = self._tok.get_vocab_size()
        if actual_vocab != EXPECTED_TOKENIZER_VOCAB:
            raise ValueError(
                f"Tokenizer vocab mismatch: expected {EXPECTED_TOKENIZER_VOCAB}, got {actual_vocab}"
            )
        self.sha256 = actual_sha
        self.vocab_size = actual_vocab
        self.name = EXPECTED_TOKENIZER_NAME
        self.revision = EXPECTED_TOKENIZER_REV

    def count_batch(self, texts: Sequence[str], *, batch_size: int = 512) -> list[int]:
        counts: list[int] = []
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i : i + batch_size])
            encs = self._tok.encode_batch(chunk, add_special_tokens=False)
            counts.extend(len(e.ids) for e in encs)
        return counts

    def count_one(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)

    def receipt(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "revision": self.revision,
            "sha256": self.sha256,
            "vocab": self.vocab_size,
            "verified": True,
        }


def build_reference_corpus_index(
    parquet_paths: Iterable[Path],
    *,
    text_columns: tuple[str, ...] = ("text", "content", "prompt", "response", "messages"),
    max_rows_per_file: int | None = None,
) -> tuple[NearDuplicateIndex, dict[str, Any]]:
    """Index existing curated Parquet corpora for exact & near-duplicate cross-corpus audit."""
    import pyarrow.parquet as pq

    idx = NearDuplicateIndex(jaccard_threshold=0.80)
    stats = {
        "reference_files_scanned": 0,
        "reference_rows_indexed": 0,
        "reference_files": [],
    }
    for path in parquet_paths:
        p = Path(path)
        if not p.is_file():
            continue
        pf = pq.ParquetFile(p)
        schema_names = set(pf.schema_arrow.names)
        chosen = [c for c in text_columns if c in schema_names]
        if not chosen:
            continue
        rows_this_file = 0
        for batch in pf.iter_batches(batch_size=2048, columns=chosen):
            cols = {c: batch.column(c).to_pylist() for c in chosen}
            n = len(next(iter(cols.values())))
            for i in range(n):
                parts: list[str] = []
                for c in chosen:
                    v = cols[c][i]
                    if isinstance(v, str) and v:
                        parts.append(v)
                    elif isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict) and item.get("content"):
                                parts.append(str(item["content"]))
                            elif isinstance(item, str):
                                parts.append(item)
                joined = "\n".join(parts)
                if len(joined) < 80:
                    continue
                doc_id = f"ref:{p.name}:{rows_this_file}"
                # Exact hash + MinHash for cross-corpus audit
                idx.add_reference(doc_id, joined, include_minhash=True)
                rows_this_file += 1
                if max_rows_per_file is not None and rows_this_file >= max_rows_per_file:
                    break
            if max_rows_per_file is not None and rows_this_file >= max_rows_per_file:
                break
        stats["reference_files_scanned"] += 1
        stats["reference_rows_indexed"] += rows_this_file
        stats["reference_files"].append({"file": p.name, "rows": rows_this_file})
    return idx, stats
