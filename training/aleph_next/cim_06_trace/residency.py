"""CIM-08: deterministic resident-pool accounting for direct-A weight/KV storage."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

MIB = 1 << 20
WORD = (0, *range(1, 11), *range(1, 11), 11, 12, 13)


def schedule(width=2048, vocab=49152, heads=16, kv=4, core_ff=8960, bits=4, scales=True):
    """Whole tensors; norms FP32; hypothetical packed matrices with 2-byte group-64 scales."""
    if bits not in (4, 8, 32) or width % heads or heads % kv:
        raise ValueError("invalid geometry/precision")
    head = width // heads

    def matrix(n):
        return (n * bits + 7) // 8 + (2 * ((n + 63) // 64) if scales and bits < 32 else 0)

    embed = matrix(width * vocab)
    seq = [("embed", embed)]
    for block in WORD:
        ff = core_ff if 1 <= block <= 10 else 4 * width
        for name, size in (
            ("n1", width * 4), ("q", matrix(width * width)),
            ("kp", matrix(width * kv * head)), ("v", matrix(width * kv * head)),
            ("o", matrix(width * width)), ("n2", width * 4),
            ("gate", matrix(width * ff)), ("up", matrix(width * ff)),
            ("down", matrix(width * ff)),
        ):
            seq.append((f"b{block}.{name}", size))
    return [*seq, ("norm", width * 4), ("embed", embed)]


def replay(seq, prompt, steps, budget, kv_per_visit, pins, reserve):
    """Pin a fixed subset of visits, grow only at prediction boundaries, stream others.

    Oversize misses bypass the resident pool. Transient execution scratch is separate.
    Every unpinned KV append writes externally; every read streams the compact prefix.
    Pinned cache has no external backing traffic in this model. No migration or prefetch.
    """
    if min(prompt, steps, kv_per_visit) <= 0 or budget < 0 or not 0 <= pins <= 24:
        raise ValueError("invalid run dimensions")
    if reserve not in ("static", "grow"):
        raise ValueError("invalid allocation mode")
    unique = dict(seq)
    if not unique or any(unique[k] != n or n <= 0 for k, n in seq):
        raise ValueError("inconsistent weight granule")
    end = prompt + steps - 1
    if pins * end * kv_per_visit > budget:
        return None
    resident = OrderedDict()
    occupied = 0
    weight_bytes = kv_reads = kv_writes = 0
    peak = 0
    cold = warm = 0
    demand = sum(n for _, n in seq)
    for t in range(steps):
        length = prompt + t
        kv_bytes = pins * (end if reserve == "static" else length) * kv_per_visit
        available = budget - kv_bytes
        while occupied > available:
            _, removed = resident.popitem(last=False)
            occupied -= removed
        before = weight_bytes
        for key, size in seq:
            if key in resident:
                resident.move_to_end(key)
                continue
            weight_bytes += size
            if size > available:
                continue
            while occupied + size > available:
                _, removed = resident.popitem(last=False)
                occupied -= removed
            resident[key] = size
            occupied += size
            peak = max(peak, occupied + kv_bytes)
        peak = max(peak, occupied + kv_bytes)
        if t == 0:
            cold = weight_bytes - before
        else:
            warm += weight_bytes - before
        kv_reads += (24 - pins) * length * kv_per_visit
        kv_writes += (24 - pins) * (prompt if t == 0 else 1) * kv_per_visit
    assert peak <= budget and sum(unique.values()) <= weight_bytes <= demand * steps
    return {"weight_external": weight_bytes, "kv_read_external": kv_reads,
            "kv_write_external": kv_writes, "total_external": weight_bytes + kv_reads + kv_writes,
            "cold_weight": cold, "later_weight": warm, "peak_resident": peak,
            "weight_unique": sum(unique.values()), "logical_weight": demand * steps,
            "kv_final_resident": pins * end * kv_per_visit}


def validate_fixture(path):
    """Compare constructed sequence to an actual CIM-07 miniature trace, using role aliases."""
    doc = json.loads(Path(path).read_text())
    assert doc["schema"] == "CIM-TRACE-v1" and doc["metadata"]["kv_cache"].startswith("preallocated")
    seq = schedule(16, 64, 4, 1, 70, 32)
    events = doc["events"]
    actual = [(e["storage_id"], e["bytes"]) for e in events if e["kind"] == "weight"]
    expected = seq * doc["accepted_tokens"]
    assert len(actual) == len(expected)
    aliases = {}
    for (key, size), (storage, observed) in zip(expected, actual, strict=True):
        assert size == observed and aliases.setdefault(key, storage) == storage
    assert len(set(aliases.values())) == len(dict(seq))
    prompt, steps = doc["metadata"]["prompt_tokens"], doc["accepted_tokens"]
    kv = [e for e in events if e["kind"] == "kv"]
    for direction, total in [("read", 32 * 24 * sum(range(prompt, prompt + steps))),
                             ("write", 32 * 24 * (prompt + steps - 1))]:
        assert sum(e["bytes"] for e in kv if e["direction"] == direction) == total
    return {"weight_requests": len(actual), "storage_ids": len(aliases), "kv_events": len(kv)}


def self_test():
    checks = 0
    seq = [("a", 2), ("b", 3), ("a", 2)]
    assert replay(seq, 1, 2, 5, 1, 0, "static")["weight_external"] == 5
    assert replay(seq, 1, 2, 0, 1, 0, "grow")["weight_external"] == 14
    assert replay(seq, 1, 2, 5, 1, 3, "static") is None
    assert replay(seq, 1, 2, 7, 1, 1, "grow")["weight_external"] == 5
    checks += 4
    # Independent list-based reference for short schedules and growing capacity.
    for a in range(1, 4):
        for b in range(1, 4):
            seq = [("a", a), ("b", b), ("a", a)]
            for cap in range(9):
                for pins in range(3):
                    for mode in ("static", "grow"):
                        result = replay(seq, 1, 3, cap, 1, pins, mode)
                        if pins * 3 > cap:
                            assert result is None
                        else:
                            lru = []
                            traffic = 0
                            for length in range(1, 4):
                                limit = cap - pins * (3 if mode == "static" else length)
                                while sum(dict(seq)[k] for k in lru) > limit:
                                    lru.pop(0)
                                for key, n in seq:
                                    if key in lru:
                                        lru.remove(key)
                                    else:
                                        traffic += n
                                        if n > limit:
                                            continue
                                        while sum(dict(seq)[k] for k in lru) + n > limit:
                                            lru.pop(0)
                                    lru.append(key)
                            assert result is not None and result["weight_external"] == traffic
                            assert result["kv_read_external"] == (24 - pins) * 6
                            assert result["kv_write_external"] == (24 - pins) * 3
                        checks += 1
    assert sum(dict(schedule(bits=32)).values()) == 999352320 * 4
    return checks + 1


def sweep():
    rows = []
    for bits, kv_bits in [(4, 16), (4, 32), (8, 16), (32, 32)]:
        seq = schedule(bits=bits)
        weights = sum(dict(seq).values())
        # Four KV heads, 128 dimensions, K and V, bytes per scalar.
        per_visit = 2 * 4 * 128 * kv_bits // 8
        base = (weights + MIB - 1) // MIB
        for end in (32, 128, 512, 1024, 2048):
            prompt = end - 31
            full_kv = 24 * end * per_visit
            for cap_mib in sorted({base, base + 16, base + 32, base + 64,
                                   (weights + full_kv + MIB - 1) // MIB}):
                cap = cap_mib * MIB
                for reserve in ("static", "grow"):
                    best = None
                    controls = {}
                    for pins in range(25):
                        r = replay(seq, prompt, 32, cap, per_visit, pins, reserve)
                        if r is not None and (
                            best is None or (r["total_external"], -pins) < (best["total_external"], -best["pins"])
                        ):
                            best = {"pins": pins, **r}
                        if pins in (0, 24):
                            controls[str(pins)] = r
                    rows.append({"bits": bits, "kv_bits": kv_bits, "context": end, "capacity_mib": cap_mib,
                                 "reserve": reserve, "weight_bytes": weights, "full_kv_bytes": full_kv,
                                 "best": best, "controls": controls})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = {"schema": "CIM-08-v1", "checks": self_test(),
              "fixture": validate_fixture(a.fixture) if a.fixture else None, "rows": sweep()}
    with a.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
