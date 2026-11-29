"""Collector for lanes `titrated_synthetic` (parent `open_reasoning`) and `native_research` (parent `research_mechinterp`).

1. titrated_synthetic:
   Generates fresh exact-verifier-checked procedural state-trace problems across all 16 SYNVAL
   families in a provably disjoint namespace (MOD in {11, 13, 17}, lengths {8, 10, 12},
   seed_base=20261129450; SYNVAL dev/assessment uses MOD=7, len=4/6).
   Target: ~30M tokens (~99M chars): 50% full_trace, 25% intermediate_endpoint, 25% endpoint_repair,
   all on distinct roots with uniform family floor.
   GoblinBench is excluded (no train-split generator designation; dev/eval only).
2. native_research:
   Owned prose reports, papers, model_atlas, synval docs, and verified non-benchmark ledgers
   across DataGoblin, EvalMath, LoopedTransformers, BPD (no V3 archive), HybridTRMLDT, SelfModels.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
from collections import Counter
from pathlib import Path

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
RE_EXCL = re.compile(r"(?i)(?:eval|dev|test|val|heldout|sealed|benchmark|goblinbench|v3_archive|session_logs|transcript|subagents|\.claude|node_modules|\.git)")


class PartWriter:
    def __init__(self, d: Path, max_bytes: int = 180 * 1024 * 1024):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.idx = len(list(d.glob("part-*.jsonl.done")))
        self.fp = None
        self.total_records = 0
        self.total_chars = 0
        self._open()

    def _open(self):
        self.path = self.d / f"part-{self.idx:04d}.jsonl"
        self.fp = self.path.open("wb")
        self.h = hashlib.sha256()
        self.n = 0
        self.chars = 0
        self.bytes = 0

    def write(self, rec: dict):
        line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self.fp.write(line)
        self.h.update(line)
        self.n += 1
        self.chars += len(rec["text"])
        self.bytes += len(line)
        self.total_records += 1
        self.total_chars += len(rec["text"])
        if self.bytes >= self.max_bytes:
            self.close_part()
            self.idx += 1
            self._open()

    def close_part(self):
        self.fp.close()
        if self.n == 0:
            self.path.unlink(missing_ok=True)
            return
        Path(str(self.path) + ".done").write_text(
            json.dumps({"records": self.n, "sha256": self.h.hexdigest(), "chars": self.chars})
        )
        print(f"[part] {self.d.parent.name}/{self.d.name}/{self.path.name} records={self.n} chars={self.chars:,}", flush=True)


FAMILIES = [
    ("additive", ((1, 1), (1, 2), (1, 3), (1, 4))),
    ("affine_original", ((1, 1), (1, 2), (2, 0), (3, 0))),
    ("multiplicative", ((2, 0), (3, 0), (4, 0), (5, 0))),
    ("affine_mixed", ((2, 1), (3, 2), (4, 3), (6, 4))),
    ("swap_cycle", ("shift", "swap", "inv", "mul3")),
    ("random_perm_a", (1101, 1102, 1103, 1104)),
    ("dihedral", ("shift", "reverse", "shift2", "reflect2")),
    ("random_perm_b", (1201, 1202, 1203, 1204)),
    ("clamp", ("inc", "dec", "halve", "doublecap")),
    ("reset_mix", ("shift", "mul3", "zero", "one")),
    ("fold", ("square", "halve", "reverse", "shift2")),
    ("random_maps", (1301, 1302, 1303, 1304)),
    ("conjugate_affine", ((1, 1), (1, 2), (2, 0), (3, 0))),
    ("conditional", ("evenstep", "oddstep", "swap", "square")),
    ("conjugate_add", ((1, 1), (1, 2), (1, 3), (1, 4))),
    ("mixed_maps", ("shift", "inv", "halve", "evenstep")),
]


def build_maps(spec, mod: int):
    name, rules = spec
    maps = []
    for rule in rules:
        if isinstance(rule, tuple):
            a, b = rule
            m = [(a * x + b) % mod for x in range(mod)]
        elif isinstance(rule, int):
            rng = random.Random(rule * 100 + mod)
            m = list(range(mod))
            if name.startswith("random_perm"):
                rng.shuffle(m)
            else:
                m = [rng.randrange(mod) for _ in m]
        else:
            m = [{
                "shift": (x + 1) % mod, "shift2": (x + 2) % mod,
                "swap": 1 - x if x < 2 else x, "inv": pow(x, -1, mod) if x else 0,
                "mul3": 3 * x % mod, "reverse": (-x) % mod, "reflect2": (2 - x) % mod,
                "inc": min(mod - 1, x + 1), "dec": max(0, x - 1), "halve": x // 2,
                "doublecap": min(mod - 1, 2 * x), "zero": 0, "one": 1, "square": x * x % mod,
                "evenstep": (x + 1) % mod if x % 2 == 0 else x,
                "oddstep": (x + 2) % mod if x % 2 else x,
            }[rule] for x in range(mod)]
        if name.startswith("conjugate"):
            p = list(range(mod))
            random.Random(20261129 + mod).shuffle(p)
            inv_p = [0] * mod
            for idx, v in enumerate(p):
                inv_p[v] = idx
            m = [p[m[inv_p[x]]] for x in range(mod)]
        maps.append(m)
    return rules, maps


def collect_synval(target_chars: int = 100_000_000) -> dict:
    out_dir = WORK / "candidates" / "titrated_synthetic"
    pw = PartWriter(out_dir / "synval_exact_procedural")
    rng = random.Random(20261129450)
    mods = (11, 13, 17)
    lengths = (10, 12, 16)
    view_counts = Counter()
    fam_counts = Counter()
    table_cache = {(spec[0], m): build_maps(spec, m) for spec in FAMILIES for m in mods}
    i = 0
    while pw.total_chars < target_chars:
        spec = FAMILIES[i % len(FAMILIES)]
        mod = mods[(i // len(FAMILIES)) % len(mods)]
        L = lengths[(i // (len(FAMILIES) * len(mods))) % len(lengths)]
        rules, maps = table_cache[(spec[0], mod)]
        x0 = rng.randrange(mod)
        ops = [rng.randrange(4) for _ in range(L)]
        # Exact composition oracle verification
        y = x0
        trace = []
        for op in ops:
            y = maps[op][y]
            trace.append(y)
        comp = list(range(mod))
        for step_idx, op in enumerate(ops):
            comp = [maps[op][c] for c in comp]
            assert comp[x0] == trace[step_idx]

        r_mod4 = i % 4
        if r_mod4 < 2:
            view = "full_trace"
            lines = [f"Family: {spec[0]} | Mod: {mod} | Length: {L} | Initial state: {x0}",
                     f"Operations: {[f'op{op}({rules[op]})' for op in ops]}",
                     "Verified step-by-step trace:"]
            for s, (op, st) in enumerate(zip(ops, trace), 1):
                lines.append(f"  step {s}: op{op} -> state={st}")
            lines.append(f"Final state: {trace[-1]} | Oracle: exact_composition_verified | Cost: {L}")
        elif r_mod4 == 2:
            view = "intermediate_endpoint"
            k = rng.randrange(1, L - 1)
            lines = [f"Family: {spec[0]} | Mod: {mod} | Length: {L} | Initial state: {x0}",
                     f"Operations: {[f'op{op}({rules[op]})' for op in ops]}",
                     f"Verified intermediate checkpoint at step {k + 1}: state={trace[k]}",
                     f"Final state: {trace[-1]} | Oracle: exact_composition_verified | Cost: {L}"]
        else:
            view = "endpoint_repair"
            k = rng.randrange(1, L - 1)
            wrong = (trace[k] + rng.randrange(1, mod)) % mod
            lines = [f"Family: {spec[0]} | Mod: {mod} | Length: {L} | Initial state: {x0}",
                     f"Operations: {[f'op{op}({rules[op]})' for op in ops]}",
                     f"Proposed state at step {k + 1}: {wrong} -> Kernel check: MISMATCH (expected {trace[k]}).",
                     f"Repaired prefix state at step {k + 1}: {trace[k]}",
                     f"Final state: {trace[-1]} | Oracle: exact_composition_verified | Cost: {L}"]
        txt = "\n".join(lines)
        root = f"synval_450m:{spec[0]}:m{mod}:L{L}:{i}"
        pw.write({
            "doc_id": f"titrated_synthetic:synval:{hashlib.sha256(root.encode()).hexdigest()[:24]}",
            "root": root,
            "family": f"synval:{spec[0]}:m{mod}",
            "lane": "titrated_synthetic",
            "parent_lane": "open_reasoning",
            "objective": "next_token",
            "view": view,
            "verification": "exact_generator_checked",
            "text": txt,
            "source_uri": "local:DataGoblin/training/synval",
            "source_revision": "20261129450",
            "source_path": "training/synval/family_screen.py",
            "source_sha256": "disjoint_mod_11_13_17",
            "rights": "owned:MoralityLabAI",
            "custody": "train",
        })
        view_counts[view] += 1
        fam_counts[spec[0]] += 1
        i += 1
    pw.close_part()
    rec = {
        "lane": "titrated_synthetic",
        "parent_lane": "open_reasoning",
        "seed_namespace": "20261129450 (MOD in {11,13,17}, L in {10,12,16}, disjoint from SYNVAL MOD=7)",
        "records": pw.total_records,
        "total_chars": pw.total_chars,
        "est_tokens": round(pw.total_chars / 3.3),
        "view_counts": dict(view_counts),
        "family_counts": dict(fam_counts),
        "goblinbench_decision": "excluded (dev/eval receipts only, no train-split generator designation)",
    }
    (WORK / "receipts" / "titrated_synthetic.json").write_text(json.dumps(rec, indent=2))
    (out_dir / "COMPLETE").write_text("")
    print("[synval] COMPLETE", {"records": pw.total_records, "chars": pw.total_chars, "est_tokens": rec["est_tokens"]}, flush=True)
    return rec


def git_rev(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def collect_native() -> dict:
    out_dir = WORK / "candidates" / "native_research"
    pw = PartWriter(out_dir / "owned_reports_and_ledgers")
    repos = [
        ("DataGoblin_pr155", Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-pr155")),
        ("EvalMath", Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\EvalMath")),
        ("LoopedTransformers", Path(r"C:\Users\patri\OneDrive\Documents\GitHub\LoopedTransformers")),
        ("BPD", Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\BPD")),
        ("HybridTRMLDT", Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\HybridTRMLDT")),
        ("SelfModels", Path(r"C:\Users\patri\OneDrive\Documents\GitHub\SelfModels")),
    ]
    summaries = []
    for name, root in repos:
        if not root.exists():
            continue
        rev = git_rev(root)
        n = chars = 0
        for ext in ("*.md",):
            for p in sorted(root.rglob(ext)):
                rel = p.relative_to(root).as_posix()
                if RE_EXCL.search(rel):
                    continue
                if p.stat().st_size < 200 or p.stat().st_size > 400_000:
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
                if len(txt) < 200:
                    continue
                h = hashlib.sha256(txt.encode()).hexdigest()
                pw.write({
                    "doc_id": f"native_research:{name}:{h[:24]}",
                    "root": f"native:{name}:{rel}",
                    "family": f"native:{name}",
                    "lane": "native_research",
                    "parent_lane": "research_mechinterp",
                    "objective": "next_token",
                    "view": "decision",
                    "verification": "none",
                    "text": f"# {name}: {rel}\n\n{txt}",
                    "source_uri": f"local:{name}",
                    "source_revision": rev,
                    "source_path": rel,
                    "source_sha256": h,
                    "rights": "owned:MoralityLabAI",
                    "custody": "train",
                })
                n += 1; chars += len(txt)
        summaries.append({"repo": name, "revision": rev, "admitted": n, "chars": chars})
        print(f"[native] {name} admitted={n} chars={chars:,}", flush=True)
    pw.close_part()
    rec = {"lane": "native_research", "parent_lane": "research_mechinterp", "repos": summaries,
           "total_chars": pw.total_chars, "est_tokens": round(pw.total_chars / 3.3)}
    (WORK / "receipts" / "native_research.json").write_text(json.dumps(rec, indent=2))
    (out_dir / "COMPLETE").write_text("")
    print("[native] COMPLETE", {"chars": pw.total_chars, "est_tokens": rec["est_tokens"]}, flush=True)
    return rec


def main() -> int:
    collect_native()
    collect_synval()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
