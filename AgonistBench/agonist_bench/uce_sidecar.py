"""Offline-friendly UCE-DISTILLFALL-01 sidecar adapter & matched rankers for AgonistBench v2.

Pins:
- `klpeng/uce-gemma@250b1e7efac4fc1ff47532fa998bb753738daa73` (Apache-2.0, local offline weights)
- `patrickdugan/Distillfall@abdf76eb136b29a9fb93a532f34754169e4e02e9` (`research/uce-annotation-01`)

Hard invariants:
1. UCE is an annotation and routing instrument ONLY; `certification_flags` are permanently False
   (`certifies_correctness`, `certifies_rights`, `certifies_safety`, `certifies_provenance`).
2. Uses **continuous** UCE sigmoid scores (`binary=False`) plus a `train`-fit, `cal`-temperature-scaled
   domain classifier (never zero-shot dictionary voting, never hard binary cutoff alone).
3. Emits a **bounded** concept/evidence packet (`max_packet_concepts=12`, `max_packet_chars=960`,
   never the 62,311-d vector!) with exact `[char_start, char_end)` / `[token_start, token_end)`
   source offsets and SHA-256 provenance digests.
4. Supports matched baselines (`incumbent`, `tfidf`, `dense_gemma768`, `uce_continuous`,
   `fused_lexical_uce`) sharing the exact same packet byte budget and evidence pool.
5. Never modifies source documents, never overwrites existing sidecars by default, and never feeds
   UCE concept scores into verifier predicates or task rewards.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss

from agonist_bench.schema import canonical_json


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

UCE_PIN_REPO = "klpeng/uce-gemma"
UCE_PIN_REVISION = "250b1e7efac4fc1ff47532fa998bb753738daa73"
DISTILLFALL_UCE_COMMIT = "abdf76eb136b29a9fb93a532f34754169e4e02e9"
UCE_BINARY_THRESHOLD = 0.92278
UCE_NUM_FEATURES = 62_311
SIDECAR_SCHEMA = "datagoblin.agonist_uce_sidecar.v1"

NON_CERTIFYING_FLAGS: dict[str, bool] = {
    "certifies_correctness": False,
    "certifies_rights": False,
    "certifies_safety": False,
    "certifies_provenance": False,
}

SIDECAR_ARMS: tuple[str, ...] = (
    "incumbent",
    "tfidf",
    "dense_gemma768",
    "uce_continuous",
    "fused_lexical_uce",
)

DEFAULT_MAX_PACKET_CONCEPTS = 10
DEFAULT_MAX_PACKET_CHARS = 920
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def assert_non_certifying(flags: dict[str, Any]) -> None:
    if flags != NON_CERTIFYING_FLAGS:
        raise ValueError("UCE certification_flags invariant violated: all certifies_* fields must be strictly False.")


def approx_token_count(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def simhash64(text: str) -> int:
    """Deterministic 64-bit word-shingle SimHash for near-duplicate pre-generation audits."""
    toks = _TOKEN_RE.findall(text.lower())
    if not toks:
        return 0
    shingles = [" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)] if len(toks) >= 3 else toks
    acc = [0] * 64
    for sh in shingles:
        h = int.from_bytes(
            bytes.fromhex(sha256_text(sh)[:16]),
            "big",
        )
        for bit in range(64):
            acc[bit] += 1 if (h >> bit) & 1 else -1
    out = 0
    for bit in range(64):
        if acc[bit] > 0:
            out |= 1 << bit
    return out


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def exact_text_norm_hash(text: str) -> str:
    return sha256_text(" ".join(text.lower().split()))


def build_sidecar_record(
    *,
    doc_id: str,
    source_ref: str,
    text: str,
    concept_ids: Sequence[int],
    scores: Sequence[float],
    concept_labels: Sequence[str] | None = None,
    chunk_offsets: Sequence[dict[str, Any]] | None = None,
    dense_vec: Sequence[float] | None = None,
    model_pin: dict[str, Any] | None = None,
    existing_labels: dict[str, Any] | None = None,
    top_k: int = 128,
    threshold: float = UCE_BINARY_THRESHOLD,
) -> dict[str, Any]:
    """Construct one validated, non-destructive sidecar record with provenance offsets."""
    if len(concept_ids) != len(scores):
        raise ValueError("concept_ids and scores must have equal length")
    if len(concept_ids) > top_k:
        order = sorted(range(len(concept_ids)), key=lambda i: (-float(scores[i]), int(concept_ids[i])))[:top_k]
        pairs = sorted((int(concept_ids[i]), round(float(scores[i]), 6)) for i in order)
    else:
        pairs = sorted((int(c), round(float(v), 6)) for c, v in zip(concept_ids, scores, strict=True))

    cids = [c for c, _ in pairs]
    scs = [v for _, v in pairs]
    for v in scs:
        if not math.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError(f"UCE continuous score out of [0,1]: {v}")
    active = [c for c, v in zip(cids, scs, strict=True) if v > threshold]
    top_lbls = (
        [str(concept_labels[i]) for i in range(min(len(concept_labels), len(cids)))]
        if concept_labels is not None
        else []
    )
    chunks = (
        list(chunk_offsets)
        if chunk_offsets is not None
        else [
            {
                "chunk_index": 0,
                "char_start": 0,
                "char_end": len(text),
                "token_start": 0,
                "token_end": len(_TOKEN_RE.findall(text)),
                "chunk_sha256": sha256_text(text),
            }
        ]
    )
    for ch in chunks:
        cs, ce = int(ch["char_start"]), int(ch["char_end"])
        if not (0 <= cs <= ce <= len(text)):
            raise ValueError(f"Invalid chunk offset [{cs}, {ce}) for len={len(text)}")
        if ch.get("chunk_sha256") != sha256_text(text[cs:ce]):
            raise ValueError(f"chunk_sha256 mismatch at offset [{cs}, {ce})")

    frozen_labels = dict(existing_labels) if existing_labels else {}
    rec: dict[str, Any] = {
        "schema": SIDECAR_SCHEMA,
        "doc_id": str(doc_id),
        "source_ref": str(source_ref),
        "source_sha256": sha256_text(text),
        "norm_text_sha256": exact_text_norm_hash(text),
        "simhash64": f"{simhash64(text):016x}",
        "char_length": len(text),
        "token_count_est": approx_token_count(text),
        "model_pin": dict(model_pin)
        if model_pin
        else {
            "repo_id": UCE_PIN_REPO,
            "revision": UCE_PIN_REVISION,
            "distillfall_commit": DISTILLFALL_UCE_COMMIT,
            "mode": "continuous_scores_binary_false",
        },
        "threshold_ref": threshold,
        "chunks": chunks,
        "concept_ids": cids,
        "scores": scs,
        "active_concept_ids": active,
        "concept_labels_top": top_lbls[:16],
        "dense_gemma768": [round(float(x), 6) for x in dense_vec] if dense_vec is not None else [],
        "existing_labels_preserved": frozen_labels,
        "existing_labels_sha256": sha256_text(canonical_json(frozen_labels)),
        "certification_flags": dict(NON_CERTIFYING_FLAGS),
    }
    assert_non_certifying(rec["certification_flags"])
    return rec


def save_sidecar_jsonl(
    records: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    allow_overwrite: bool = False,
) -> str:
    if out_path.exists() and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite existing sidecar: {out_path}")
    for rec in records:
        assert_non_certifying(rec["certification_flags"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(canonical_json(r) + "\n" for r in records).encode("utf-8")
    out_path.write_bytes(blob)
    return sha256_text(blob.decode("utf-8"))


def load_sidecar_index(path: Path) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        assert_non_certifying(rec["certification_flags"])
        idx[str(rec["doc_id"])] = rec
    return idx


def sparse_records_to_csr(records: Sequence[dict[str, Any]], *, num_features: int = UCE_NUM_FEATURES) -> csr_matrix:
    """Build continuous UCE score CSR matrix (`binary=False` — preserves sub-threshold info!)."""
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for ri, rec in enumerate(records):
        for cid, sc in zip(rec["concept_ids"], rec["scores"], strict=True):
            c = int(cid)
            if 0 <= c < num_features:
                rows.append(ri)
                cols.append(c)
                vals.append(float(sc))
    return csr_matrix((vals, (rows, cols)), shape=(len(records), num_features), dtype=np.float32)


def _l2_normalize_rows_dense(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _l2_normalize_rows_csr(mat: csr_matrix) -> csr_matrix:
    sq = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()
    inv = np.where(sq > 1e-12, 1.0 / np.sqrt(sq), 0.0).astype(np.float32)
    return mat.multiply(inv[:, None]).tocsr()


def _fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    if len(y_idx) < 4 or logits.shape[1] < 2:
        return 1.0

    def _nll(temp: float) -> float:
        lp = log_softmax(logits / max(1e-3, temp), axis=1)
        return float(-np.mean(lp[np.arange(len(y_idx)), y_idx]))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def compute_ece(probs: np.ndarray, y_idx: np.ndarray, *, n_bins: int = 10) -> float:
    if len(y_idx) == 0:
        return 0.0
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    corr = (pred == y_idx).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_idx)) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 5)


class MatchedSidecarSuite:
    """Fits matched `tfidf`, `dense_gemma768`, `uce_continuous`, and `fused_lexical_uce` models.

    Strict custody: `fit()` touches `train` ONLY; temperature scaling & fusion weight `alpha`
    touch `cal` ONLY; `dev` and `confirm` are strictly transform-only.
    """

    def __init__(self, *, num_features: int = UCE_NUM_FEATURES, random_state: int = 20261223) -> None:
        self.num_features = num_features
        self.random_state = random_state
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=12000, sublinear_tf=True)
        self.classes_: list[str] = []
        self.clfs: dict[str, LogisticRegression] = {}
        self.temps: dict[str, float] = {}
        self.fusion_alpha: float = 0.5  # weight on UCE vs TF-IDF, tuned strictly on cal
        self.fusion_temp: float = 1.0
        self.doc_ids_indexed: list[str] = []
        self._tfidf_db: csr_matrix | None = None
        self._dense_db: np.ndarray | None = None
        self._uce_db: csr_matrix | None = None

    def _raw_logits(self, arm: str, x: Any) -> np.ndarray:
        clf = self.clfs[arm]
        z = clf.decision_function(x)
        if z.ndim == 1:
            z = np.stack([-z, z], axis=1)
        return np.asarray(z, dtype=np.float64)

    def fit_and_calibrate(
        self,
        train_docs: Sequence[dict[str, Any]],
        train_sidecars: Sequence[dict[str, Any]],
        cal_docs: Sequence[dict[str, Any]],
        cal_sidecars: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        tr_texts = [d["text"] for d in train_docs]
        ca_texts = [d["text"] for d in cal_docs]
        self.classes_ = sorted({str(d["domain_label"]) for d in train_docs})
        c2i = {c: i for i, c in enumerate(self.classes_)}
        y_tr = np.array([c2i[str(d["domain_label"])] for d in train_docs], dtype=np.int64)
        y_ca = np.array([c2i[str(d["domain_label"])] for d in cal_docs], dtype=np.int64)

        x_tr_tf = self.tfidf.fit_transform(tr_texts)
        x_ca_tf = self.tfidf.transform(ca_texts)

        x_tr_uce = sparse_records_to_csr(train_sidecars, num_features=self.num_features)
        x_ca_uce = sparse_records_to_csr(cal_sidecars, num_features=self.num_features)

        has_dense = all(bool(r.get("dense_gemma768")) for r in train_sidecars) and all(
            bool(r.get("dense_gemma768")) for r in cal_sidecars
        )
        x_tr_dn = (
            _l2_normalize_rows_dense(np.array([r["dense_gemma768"] for r in train_sidecars], dtype=np.float32))
            if has_dense
            else np.zeros((len(train_docs), 1), dtype=np.float32)
        )
        x_ca_dn = (
            _l2_normalize_rows_dense(np.array([r["dense_gemma768"] for r in cal_sidecars], dtype=np.float32))
            if has_dense
            else np.zeros((len(cal_docs), 1), dtype=np.float32)
        )

        # Fit matched L2 LogisticRegression heads strictly on `train`.
        for arm, xtr, xca in (
            ("tfidf", x_tr_tf, x_ca_tf),
            ("dense_gemma768", x_tr_dn, x_ca_dn),
            ("uce_continuous", x_tr_uce, x_ca_uce),
        ):
            clf = LogisticRegression(C=4.0, max_iter=500, random_state=self.random_state)
            clf.fit(xtr, y_tr)
            self.clfs[arm] = clf
            logits_ca = self._raw_logits(arm, xca)
            self.temps[arm] = _fit_temperature(logits_ca, y_ca)

        # Tune fused lexical + continuous UCE strictly on `cal` NLL!
        p_tf_ca = softmax(self._raw_logits("tfidf", x_ca_tf) / self.temps["tfidf"], axis=1)
        p_uc_ca = softmax(self._raw_logits("uce_continuous", x_ca_uce) / self.temps["uce_continuous"], axis=1)
        best_a, best_nll = 0.5, 1e9
        for a in np.linspace(0.0, 1.0, 21):
            mix = np.clip((1.0 - a) * p_tf_ca + a * p_uc_ca, 1e-9, 1.0)
            nll = float(log_loss(y_ca, mix, labels=list(range(len(self.classes_)))))
            if nll < best_nll:
                best_nll = nll
                best_a = float(a)
        self.fusion_alpha = round(best_a, 3)

        # Cal summary report.
        cal_metrics: dict[str, Any] = {}
        for arm, xca in (("tfidf", x_ca_tf), ("dense_gemma768", x_ca_dn), ("uce_continuous", x_ca_uce)):
            pr = softmax(self._raw_logits(arm, xca) / self.temps[arm], axis=1)
            pred = np.argmax(pr, axis=1)
            cal_metrics[arm] = {
                "temp": round(self.temps[arm], 4),
                "macro_f1": round(float(f1_score(y_ca, pred, average="macro", zero_division=0)), 4),
                "ece": compute_ece(pr, y_ca),
            }
        mix_pr = np.clip((1.0 - self.fusion_alpha) * p_tf_ca + self.fusion_alpha * p_uc_ca, 1e-9, 1.0)
        mix_pr /= mix_pr.sum(axis=1, keepdims=True)
        cal_metrics["fused_lexical_uce"] = {
            "fusion_alpha_uce": self.fusion_alpha,
            "macro_f1": round(float(f1_score(y_ca, np.argmax(mix_pr, axis=1), average="macro", zero_division=0)), 4),
            "ece": compute_ece(mix_pr, y_ca),
        }
        return {"classes": list(self.classes_), "cal_metrics": cal_metrics}

    def predict_domain_probs(self, text: str, sidecar: dict[str, Any], arm: str) -> dict[str, float]:
        if arm == "incumbent" or not self.classes_:
            return {}
        if arm == "tfidf":
            x = self.tfidf.transform([text])
            pr = softmax(self._raw_logits("tfidf", x) / self.temps["tfidf"], axis=1)[0]
        elif arm == "dense_gemma768":
            vec = sidecar.get("dense_gemma768") or [0.0]
            x = _l2_normalize_rows_dense(np.array([vec], dtype=np.float32))
            pr = softmax(self._raw_logits("dense_gemma768", x) / self.temps["dense_gemma768"], axis=1)[0]
        elif arm == "uce_continuous":
            x = sparse_records_to_csr([sidecar], num_features=self.num_features)
            pr = softmax(self._raw_logits("uce_continuous", x) / self.temps["uce_continuous"], axis=1)[0]
        elif arm == "fused_lexical_uce":
            p_tf = softmax(self._raw_logits("tfidf", self.tfidf.transform([text])) / self.temps["tfidf"], axis=1)[0]
            x_u = sparse_records_to_csr([sidecar], num_features=self.num_features)
            p_uc = softmax(self._raw_logits("uce_continuous", x_u) / self.temps["uce_continuous"], axis=1)[0]
            pr = (1.0 - self.fusion_alpha) * p_tf + self.fusion_alpha * p_uc
            pr = pr / max(1e-12, float(pr.sum()))
        else:
            raise ValueError(f"Unknown arm: {arm!r}")
        return {cls: round(float(p), 5) for cls, p in zip(self.classes_, pr, strict=True)}

    def index_pool(self, docs: Sequence[dict[str, Any]], sidecars: Sequence[dict[str, Any]]) -> None:
        self.doc_ids_indexed = [str(d["doc_id"]) for d in docs]
        self._tfidf_db = _l2_normalize_rows_csr(self.tfidf.transform([d["text"] for d in docs]))
        self._uce_db = _l2_normalize_rows_csr(sparse_records_to_csr(sidecars, num_features=self.num_features))
        has_dn = all(bool(r.get("dense_gemma768")) for r in sidecars)
        self._dense_db = (
            _l2_normalize_rows_dense(np.array([r["dense_gemma768"] for r in sidecars], dtype=np.float32))
            if has_dn
            else None
        )

    def rank_evidence(
        self,
        query_text: str,
        query_sidecar: dict[str, Any],
        candidate_docs: Sequence[dict[str, Any]],
        candidate_sidecars: Sequence[dict[str, Any]],
        *,
        arm: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rank candidate docs for a query under identical `top_k` packet budget."""
        n = len(candidate_docs)
        if n == 0:
            return []
        if arm == "incumbent":
            # Competent neutral baseline: preserves original doc order (no semantic sidecar).
            return [
                {"doc_id": d["doc_id"], "score": round(1.0 - i / max(1, n), 6), "rank": i + 1}
                for i, d in enumerate(candidate_docs[:top_k])
            ]

        c_texts = [d["text"] for d in candidate_docs]
        scores: np.ndarray
        if arm == "tfidf":
            q = _l2_normalize_rows_csr(self.tfidf.transform([query_text]))
            m = _l2_normalize_rows_csr(self.tfidf.transform(c_texts))
            scores = np.asarray((q @ m.T).toarray()).ravel()
        elif arm == "dense_gemma768":
            qv = _l2_normalize_rows_dense(np.array([query_sidecar.get("dense_gemma768") or [0.0]], dtype=np.float32))
            mv = _l2_normalize_rows_dense(
                np.array([r.get("dense_gemma768") or [0.0] for r in candidate_sidecars], dtype=np.float32)
            )
            scores = (qv @ mv.T).ravel()
        elif arm == "uce_continuous":
            q = _l2_normalize_rows_csr(sparse_records_to_csr([query_sidecar], num_features=self.num_features))
            m = _l2_normalize_rows_csr(sparse_records_to_csr(candidate_sidecars, num_features=self.num_features))
            scores = np.asarray((q @ m.T).toarray()).ravel()
        elif arm == "fused_lexical_uce":
            qt = _l2_normalize_rows_csr(self.tfidf.transform([query_text]))
            mt = _l2_normalize_rows_csr(self.tfidf.transform(c_texts))
            s_tf = np.asarray((qt @ mt.T).toarray()).ravel()
            qu = _l2_normalize_rows_csr(sparse_records_to_csr([query_sidecar], num_features=self.num_features))
            mu = _l2_normalize_rows_csr(sparse_records_to_csr(candidate_sidecars, num_features=self.num_features))
            s_uc = np.asarray((qu @ mu.T).toarray()).ravel()
            scores = (1.0 - self.fusion_alpha) * s_tf + self.fusion_alpha * s_uc
        else:
            raise ValueError(f"Unknown arm: {arm!r}")

        order = sorted(range(n), key=lambda i: (-float(scores[i]), str(candidate_docs[i]["doc_id"])))[:top_k]
        return [
            {"doc_id": str(candidate_docs[i]["doc_id"]), "score": round(float(scores[i]), 6), "rank": r + 1}
            for r, i in enumerate(order)
        ]


def build_bounded_concept_packet(
    doc: dict[str, Any],
    sidecar: dict[str, Any],
    *,
    arm: str,
    domain_probs: dict[str, float] | None = None,
    max_concepts: int = DEFAULT_MAX_PACKET_CONCEPTS,
    max_chars: int = DEFAULT_MAX_PACKET_CHARS,
) -> dict[str, Any]:
    """Emit a strictly bounded, provenance-pinned concept/evidence packet (never 62K dims!)."""
    assert_non_certifying(sidecar["certification_flags"])
    ch0 = (sidecar.get("chunks") or [{"chunk_index": 0, "char_start": 0, "char_end": len(doc["text"])}])[0]
    top_dom = sorted((domain_probs or {}).items(), key=lambda kv: -kv[1])[:2]
    concepts: list[dict[str, Any]] = []
    if arm in ("uce_continuous", "fused_lexical_uce"):
        order = sorted(range(len(sidecar["concept_ids"])), key=lambda i: -float(sidecar["scores"][i]))[:max_concepts]
        labels = sidecar.get("concept_labels_top") or []
        for idx_r, pos in enumerate(order):
            concepts.append(
                {
                    "id": int(sidecar["concept_ids"][pos]),
                    "s": round(float(sidecar["scores"][pos]), 4),
                    "lbl": str(labels[idx_r])[:36] if idx_r < len(labels) else "",
                }
            )
    pkt: dict[str, Any] = {
        "arm": arm,
        "doc_id": str(doc["doc_id"]),
        "src_sha12": str(sidecar["source_sha256"])[:12],
        "offset": [int(ch0["char_start"]), int(ch0["char_end"])],
        "top_domain": [[k, round(v, 3)] for k, v in top_dom],
        "concepts": concepts,
        "certifies_anything": False,
    }
    raw = canonical_json(pkt)
    while len(raw) > max_chars and pkt["concepts"]:
        pkt["concepts"].pop()
        raw = canonical_json(pkt)
    if len(raw) > max_chars:
        pkt["top_domain"] = pkt["top_domain"][:1]
        raw = canonical_json(pkt)
    pkt["packet_chars"] = len(raw)
    pkt["packet_tokens_est"] = approx_token_count(raw)
    return pkt


_ARM_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\branked\s+by\b", re.IGNORECASE),
    re.compile(r"\b(" + "|".join(re.escape(a) for a in SIDECAR_ARMS) + r")\b", re.IGNORECASE),
)


def assert_no_arm_label_leak(prompt_text: str) -> None:
    """Block arm identifiers or `ranked by` labels from entering model-visible prompts."""
    for pat in _ARM_LEAK_PATTERNS:
        hit = pat.search(prompt_text)
        if hit is not None:
            raise ValueError(f"Model-visible prompt leaked arm label {hit.group(0)!r}; keep arm metadata receipt-only.")


def render_model_visible_evidence_block(
    ranked_docs_and_packets: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    total_candidates: int,
) -> str:
    """Render an arm-blind evidence block for model-visible prompts (zero arm names, zero `ranked by`)."""
    blocks: list[str] = []
    for doc, pkt in ranked_docs_and_packets:
        hdr = json.dumps(
            {
                "id": pkt["doc_id"],
                "sha12": pkt["src_sha12"],
                "off": pkt["offset"],
                "dom": pkt["top_domain"],
                "c": pkt["concepts"],
                "cert": False,
            },
            separators=(",", ":"),
        )
        blocks.append(f"DOC {doc['doc_id']} | hint={hdr}\nTEXT: {doc['text']}")
    text = f"EVIDENCE ({len(ranked_docs_and_packets)}/{total_candidates} shown):\n" + "\n---\n".join(blocks)
    assert_no_arm_label_leak(text)
    return text


def audit_corpus_duplicates(docs: Sequence[dict[str, Any]], *, near_dup_hamming: int = 3) -> dict[str, Any]:
    """Audit exact, normalized-text, SimHash near-duplicate, and structural-key duplicates BEFORE generation."""
    exact_seen: dict[str, str] = {}
    norm_seen: dict[str, str] = {}
    struct_seen: dict[str, str] = {}
    exact_dups: list[tuple[str, str]] = []
    norm_dups: list[tuple[str, str]] = []
    struct_dups: list[tuple[str, str]] = []
    hashes: list[tuple[str, int]] = []
    near_dups: list[tuple[str, str, int]] = []

    for d in docs:
        did = str(d["doc_id"])
        txt = str(d["text"])
        eh = sha256_text(txt)
        nh = exact_text_norm_hash(txt)
        sh = simhash64(txt)
        sk = str(d.get("structural_sig") or "")

        if eh in exact_seen:
            exact_dups.append((did, exact_seen[eh]))
        else:
            exact_seen[eh] = did

        if nh in norm_seen:
            norm_dups.append((did, norm_seen[nh]))
        else:
            norm_seen[nh] = did

        if sk:
            if sk in struct_seen:
                struct_dups.append((did, struct_seen[sk]))
            else:
                struct_seen[sk] = did

        for prev_id, prev_h in hashes:
            dist = hamming64(sh, prev_h)
            if dist <= near_dup_hamming:
                near_dups.append((did, prev_id, dist))
                break
        hashes.append((did, sh))

    return {
        "total_docs": len(docs),
        "unique_exact_hashes": len(exact_seen),
        "unique_norm_hashes": len(norm_seen),
        "exact_duplicate_pairs": len(exact_dups),
        "norm_duplicate_pairs": len(norm_dups),
        "structural_duplicate_pairs": len(struct_dups),
        "near_duplicate_pairs_simhash_le3": len(near_dups),
        "exact_dups_sample": exact_dups[:10],
        "structural_dups_sample": struct_dups[:10],
        "near_dups_sample": near_dups[:10],
    }


def select_stratified_vs_uce_diversity(
    candidates: Sequence[dict[str, Any]],
    sidecars: dict[str, dict[str, Any]],
    *,
    budget_per_stratum: int,
    rare_concept_ids: set[int],
    seed: int = 20261223,
) -> dict[str, Any]:
    """Compare stratified random vs UCE max-coverage diversity **within verified skill strata**."""
    import random

    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        if not c.get("training_permitted", False) or not c.get("verified_ok", False):
            continue
        by_stratum.setdefault(str(c["skill_family"]), []).append(c)

    rand_sel: list[dict[str, Any]] = []
    uce_sel: list[dict[str, Any]] = []
    covered_concepts: set[int] = set()

    for fam in sorted(by_stratum):
        pool = list(by_stratum[fam])
        k = min(budget_per_stratum, len(pool))
        # Stratified random within verified skill stratum.
        pool_r = list(pool)
        rng.shuffle(pool_r)
        rand_sel.extend(pool_r[:k])

        # Greedy UCE continuous-score max-coverage within the SAME verified skill stratum!
        remaining = list(pool)
        chosen: list[dict[str, Any]] = []
        for _ in range(k):
            best_i = 0
            best_gain = -1.0
            for i, cand in enumerate(remaining):
                sc = sidecars.get(str(cand["doc_id"]))
                if not sc:
                    gain = 0.0
                else:
                    gain = sum(
                        float(v) * (2.0 if int(cid) in rare_concept_ids else 1.0)
                        for cid, v in zip(sc["concept_ids"], sc["scores"], strict=True)
                        if int(cid) not in covered_concepts
                    )
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            picked = remaining.pop(best_i)
            chosen.append(picked)
            sc = sidecars.get(str(picked["doc_id"]))
            if sc:
                covered_concepts.update(int(cid) for cid in sc["active_concept_ids"])
        uce_sel.extend(chosen)

    def _stats(sel: Sequence[dict[str, Any]]) -> dict[str, Any]:
        uniq_roots = len({str(x.get("root_id") or x["doc_id"]) for x in sel})
        uniq_concepts: set[int] = set()
        rare_hit: set[int] = set()
        toks = 0
        abstains = 0
        for x in sel:
            toks += int(x.get("supervised_tokens", approx_token_count(str(x.get("text", "")))))
            if x.get("is_abstention"):
                abstains += 1
            sc = sidecars.get(str(x["doc_id"]))
            if sc:
                act = {int(c) for c in sc["active_concept_ids"]}
                uniq_concepts.update(act)
                rare_hit.update(act & rare_concept_ids)
        return {
            "selected_docs": len(sel),
            "unique_roots": uniq_roots,
            "supervised_tokens": toks,
            "unique_active_concepts": len(uniq_concepts),
            "rare_concepts_covered": len(rare_hit),
            "correct_abstentions": abstains,
        }

    return {
        "budget_per_stratum": budget_per_stratum,
        "strata_count": len(by_stratum),
        "stratified_random": _stats(rand_sel),
        "stratified_uce_diversity": _stats(uce_sel),
        "stratified_random_ids": [str(x["doc_id"]) for x in rand_sel],
        "stratified_uce_ids": [str(x["doc_id"]) for x in uce_sel],
    }
