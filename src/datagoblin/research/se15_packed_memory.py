"""SE15-NATIVE Stage B: Actual binary packed INT8 durable cache with canonical
record-content digests bound to ResearchMembrane, plus equal-byte & parameter-matched
memory factorial across capacity sweeps (12, 39, 78, 156).
"""
from __future__ import annotations

import hashlib
import struct
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np

from datagoblin.domain.evidence import EvidenceClaim, EvidenceType
from datagoblin.domain.experiments import LifecycleStatus
from datagoblin.research.membrane import (
    EvidenceVerification,
    ProposalAction,
    ResearchMembrane,
    ResearchProposal,
)
from datagoblin.research.state import ResearchState, TransitionAuthority


@dataclass(frozen=True)
class PackedRecord:
    record_id: int
    epoch: int
    key_q: np.ndarray  # int8 [key_dim]
    key_scale: float
    val_q: np.ndarray  # int8 [val_dim]
    val_scale: float
    content_digest_hex: str  # full SHA-256 of canonical binary record content
    receipt_hash: str  # ResearchMembrane EvidenceVerification receipt hash


def canonical_record_digest(
    record_id: int,
    key_q: np.ndarray,
    key_scale: float,
    val_q: np.ndarray,
    val_scale: float,
) -> str:
    """Canonical SHA-256 digest of the exact serialized INT8 key/value record payload."""
    h = hashlib.sha256()
    h.update(b"SE15REC1")
    h.update(struct.pack("<Iff", int(record_id), float(key_scale), float(val_scale)))
    h.update(np.asarray(key_q, dtype=np.int8).tobytes())
    h.update(np.asarray(val_q, dtype=np.int8).tobytes())
    return h.hexdigest()


class PackedINT8DurableCache:
    """Actual binary-packed INT8 durable record store bound to DataGoblin's ResearchMembrane.

    Binary format:
      - Header (32 bytes): magic b'SE15INT8' (8 B) + <6I (version, key_dim, val_dim, capacity, count, epoch)
      - Per slot (24 + key_dim + val_dim bytes):
          <IIff8s (record_id, epoch, key_scale, val_scale, content_digest_prefix_8B)
          + key_q (key_dim bytes, int8)
          + val_q (val_dim bytes, int8)

    Every promotion computes the canonical record-content SHA-256 digest, binds it into
    ResearchProposal.payload['canonical_record_digest'], and requires an independently
    verified EvidenceVerification receipt from ResearchMembrane.apply().
    """

    MAGIC = b"SE15INT8"
    VERSION = 1
    HEADER_FMT = "<8s6I"
    HEADER_BYTES = struct.calcsize(HEADER_FMT)  # exactly 32 bytes
    SLOT_HDR_FMT = "<IIff8s"
    SLOT_HDR_BYTES = struct.calcsize(SLOT_HDR_FMT)  # exactly 24 bytes

    def __init__(self, byte_budget: int = 4096, key_dim: int = 64, val_dim: int = 16) -> None:
        self.byte_budget = int(byte_budget)
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.bytes_per_slot = self.SLOT_HDR_BYTES + self.key_dim + self.val_dim
        usable = self.byte_budget - self.HEADER_BYTES
        if usable < self.bytes_per_slot:
            raise ValueError("byte_budget too small for header + one packed slot")
        self.capacity = usable // self.bytes_per_slot
        self.records: dict[int, PackedRecord] = {}
        self.order: list[int] = []
        self.epoch = 0
        self.evictions = 0
        self.accepted_authorized = 0
        self.rejected_unauthorized = 0
        self.membrane = ResearchMembrane(
            verification_authorities={
                "se15_independent_verifier": frozenset({EvidenceType.INDEPENDENT_HARNESS}),
            }
        )
        self.state = ResearchState(
            state_id="se15_packed_int8_cache",
            lifecycle_status=LifecycleStatus.DRAFT,
            candidate_hypothesis_ids=(),
            frozen_evaluation_hash=None,
            public_payload={},
        )

    @staticmethod
    def quantize_int8(vec: np.ndarray) -> tuple[np.ndarray, float]:
        arr = np.asarray(vec, dtype=np.float64)
        max_abs = float(np.max(np.abs(arr)))
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return q, float(np.float32(scale))

    def promote(
        self,
        record_id: int,
        key: np.ndarray,
        value: np.ndarray,
        *,
        proposer_id: str,
        verifier_id: str | None,
        valid_proof: bool,
        tamper_content_digest: bool = False,
        tamper_state_binding: bool = False,
    ) -> bool:
        kq, ks = self.quantize_int8(key)
        vq, vs = self.quantize_int8(value)
        digest = canonical_record_digest(record_id, kq, ks, vq, vs)
        claimed_digest = ("0" * 64) if tamper_content_digest else digest

        proposal = ResearchProposal(
            action=ProposalAction.PROPOSE_HYPOTHESIS,
            payload={
                "record_id": int(record_id),
                "epoch": self.epoch,
                "canonical_record_digest": claimed_digest,
            },
            claimed_evidence=EvidenceClaim(
                evidence_type=EvidenceType.INDEPENDENT_HARNESS if valid_proof else EvidenceType.MODEL_INFERRED,
                source_component="se15_packed_int8_cache",
                artifact_refs=(f"se15://record/{record_id}/{digest[:16]}",),
                asserted_by=proposer_id,
                note=f"packed_record_{record_id}",
            ),
            requested_status=None,
        )
        verification: EvidenceVerification | None = None
        if valid_proof and verifier_id is not None:
            target_state = (
                ResearchState(
                    state_id="tampered_state",
                    lifecycle_status=LifecycleStatus.DRAFT,
                    candidate_hypothesis_ids=(),
                    frozen_evaluation_hash=None,
                    public_payload={},
                )
                if tamper_state_binding
                else self.state
            )
            verification = EvidenceVerification.issue(
                target_state,
                proposal,
                evidence_type=EvidenceType.INDEPENDENT_HARNESS,
                verifier_id=verifier_id,
                artifact_refs=(f"se15://record/{record_id}/{digest[:16]}",),
            )
        decision = self.membrane.apply(
            self.state,
            proposal,
            verification=verification,
            authority=TransitionAuthority.ENVIRONMENT if verification else TransitionAuthority.MODEL,
        )
        # Strict binding check: membrane accepted + bound receipt + canonical content digest matches payload!
        if (
            not decision.accepted
            or decision.verification_receipt_hash is None
            or proposal.payload.get("canonical_record_digest") != digest
        ):
            self.rejected_unauthorized += 1
            return False

        self.state = decision.after
        self.epoch += 1
        if record_id not in self.records and len(self.order) >= self.capacity:
            evict_id = self.order.pop(0)
            self.records.pop(evict_id, None)
            self.evictions += 1
        if record_id not in self.records:
            self.order.append(record_id)
        self.records[record_id] = PackedRecord(
            record_id=int(record_id),
            epoch=self.epoch,
            key_q=kq,
            key_scale=ks,
            val_q=vq,
            val_scale=vs,
            content_digest_hex=digest,
            receipt_hash=decision.verification_receipt_hash,
        )
        self.accepted_authorized += 1
        return True

    def to_packed_bytes(self) -> bytes:
        """Serialize active records into an exact fixed-format binary blob <= byte_budget."""
        parts = [
            struct.pack(
                self.HEADER_FMT,
                self.MAGIC,
                self.VERSION,
                self.key_dim,
                self.val_dim,
                self.capacity,
                len(self.order),
                self.epoch,
            )
        ]
        for rid in self.order:
            rec = self.records[rid]
            parts.append(
                struct.pack(
                    self.SLOT_HDR_FMT,
                    rec.record_id,
                    rec.epoch,
                    rec.key_scale,
                    rec.val_scale,
                    bytes.fromhex(rec.content_digest_hex[:16]),
                )
            )
            parts.append(rec.key_q.tobytes())
            parts.append(rec.val_q.tobytes())
        blob = b"".join(parts)
        if len(blob) > self.byte_budget:
            raise AssertionError(f"packed blob {len(blob)} exceeded byte_budget {self.byte_budget}")
        return blob

    @classmethod
    def from_packed_bytes(cls, blob: bytes, *, byte_budget: int | None = None) -> PackedINT8DurableCache:
        """Deserialize and verify every slot's canonical record-content digest prefix."""
        magic, ver, key_dim, val_dim, cap, count, epoch = struct.unpack_from(cls.HEADER_FMT, blob, 0)
        if magic != cls.MAGIC or ver != cls.VERSION:
            raise ValueError("invalid packed INT8 cache header")
        slot_bytes = cls.SLOT_HDR_BYTES + key_dim + val_dim
        budget = byte_budget if byte_budget is not None else cls.HEADER_BYTES + cap * slot_bytes
        inst = cls(byte_budget=budget, key_dim=key_dim, val_dim=val_dim)
        inst.epoch = epoch
        offset = cls.HEADER_BYTES
        for _ in range(count):
            rid, rec_ep, ks, vs, pref = struct.unpack_from(cls.SLOT_HDR_FMT, blob, offset)
            offset += cls.SLOT_HDR_BYTES
            kq = np.frombuffer(blob, dtype=np.int8, count=key_dim, offset=offset).copy()
            offset += key_dim
            vq = np.frombuffer(blob, dtype=np.int8, count=val_dim, offset=offset).copy()
            offset += val_dim
            digest = canonical_record_digest(rid, kq, ks, vq, vs)
            if bytes.fromhex(digest[:16]) != pref:
                raise ValueError(f"canonical record digest mismatch on slot {rid}")
            inst.order.append(rid)
            inst.records[rid] = PackedRecord(rid, rec_ep, kq, ks, vq, vs, digest, "")
        return inst

    def read_nearest(
        self, query_key: np.ndarray, *, min_cos: float = 0.45
    ) -> tuple[np.ndarray | None, float, int | None]:
        if not self.records:
            return None, 0.0, None
        q = np.asarray(query_key, dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        best_cos = -2.0
        best_rec: PackedRecord | None = None
        for rec in self.records.values():
            kr = rec.key_q.astype(np.float64) * rec.key_scale
            kr /= max(float(np.linalg.norm(kr)), 1e-12)
            sc = float(np.dot(q, kr))
            if sc > best_cos:
                best_cos = sc
                best_rec = rec
        if best_rec is None or best_cos < min_cos:
            return None, best_cos, None
        return best_rec.val_q.astype(np.float64) * best_rec.val_scale, best_cos, best_rec.record_id


def measure_packed_vs_process_memory(byte_budget: int = 4096, key_dim: int = 64, val_dim: int = 16) -> dict[str, Any]:
    """Measure exact packed serialized byte length separately from Python retained object memory."""
    rng = np.random.default_rng(1501)
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    cache = PackedINT8DurableCache(byte_budget=byte_budget, key_dim=key_dim, val_dim=val_dim)
    for i in range(cache.capacity):
        k = rng.normal(size=key_dim)
        k /= np.linalg.norm(k)
        v = rng.normal(size=val_dim)
        cache.promote(
            i, k, v, proposer_id="se15_bench", verifier_id="se15_independent_verifier", valid_proof=True
        )
    blob = cache.to_packed_bytes()
    snap_after = tracemalloc.take_snapshot()
    if not was_tracing:
        tracemalloc.stop()

    # Round-trip integrity verification
    restored = PackedINT8DurableCache.from_packed_bytes(blob, byte_budget=byte_budget)
    assert len(restored.records) == cache.capacity
    diffs = snap_after.compare_to(snap_before, "lineno")
    retained_python_bytes = sum(max(0, d.size_diff) for d in diffs)
    return {
        "byte_budget": byte_budget,
        "capacity_slots": cache.capacity,
        "bytes_per_slot": cache.bytes_per_slot,
        "header_bytes": cache.HEADER_BYTES,
        "packed_serialized_bytes_full": len(blob),
        "packed_blob_sha256": hashlib.sha256(blob).hexdigest(),
        "python_retained_heap_bytes": int(retained_python_bytes),
        "roundtrip_verified": True,
    }
