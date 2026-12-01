"""Disjoint multi-domain open (fit/cal/dev) and sealed confirmation panels for FG-GPU-04.

Covers all five required confirmation domains:
  1. procedural_math
  2. lean_fragments
  3. code
  4. research_prose
  5. storyworld_trajectories

Also provides exact-length (128 / 512 / 2048 token) profiling prompts for Phase B.
Sealed confirmation roots are hash-committed, strictly disjoint from fit/cal/dev,
and never read before Phase G.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .telemetry import digest_json

DOMAINS = (
    "procedural_math",
    "lean_fragments",
    "code",
    "research_prose",
    "storyworld_trajectories",
)


def _math_prompt(i: int, sealed: bool) -> str:
    base = 17 + i * 7 + (101 if sealed else 0)
    step = 3 + (i % 5)
    a, b, c = base, base + step, base + 2 * step
    return (
        f"# Procedural Arithmetic & Recurrence Derivation #{base}\n"
        f"Let x_0 = {a}, x_1 = {b}, and x_{{n+1}} = 2*x_n - x_{{n-1}} + {step}.\n"
        f"Step 1: Compute first differences: d_1 = x_1 - x_0 = {b - a}.\n"
        f"Step 2: x_2 = 2*{b} - {a} + {step} = {2 * b - a + step}.\n"
        f"Step 3: Check modular invariant mod {c % 11 + 5}: "
        f"{a % (c % 11 + 5)}, {b % (c % 11 + 5)}, {(2 * b - a + step) % (c % 11 + 5)}.\n"
        f"Step 4: Closed form x_n = {a} + {b - a}*n + {step}*n*(n-1)/2.\n"
        f"Evaluate x_3, x_4, x_5 and verify the second difference equals {step}:\n"
        f"x_3 = "
    )


def _lean_prompt(i: int, sealed: bool) -> str:
    tag = f"sealed_{i}" if sealed else f"open_{i}"
    k = 2 + (i % 4)
    return (
        f"-- Lean 4 fragment ({tag})\n"
        f"namespace Floodgates_{tag}\n\n"
        f"def shift_{tag} (n : Nat) : Nat := n + {k}\n\n"
        f"theorem shift_{tag}_add (a b : Nat) : shift_{tag} (a + b) = shift_{tag} a + b := by\n"
        f"  unfold shift_{tag}\n"
        f"  rw [Nat.add_assoc, Nat.add_comm b {k}, ← Nat.add_assoc]\n\n"
        f"theorem shift_{tag}_succ (n : Nat) : shift_{tag} (Nat.succ n) = Nat.succ (shift_{tag} n) := by\n"
        f"  unfold shift_{tag}\n"
        f"  "
    )


def _code_prompt(i: int, sealed: bool) -> str:
    tag = f"v{i + 40}" if sealed else f"v{i + 1}"
    mod = 97 + i * 2 + (30 if sealed else 0)
    return (
        f"# Python utility module: ring_buffer_{tag}.py\n"
        f"from __future__ import annotations\n\n"
        f"def prefix_hash_{tag}(tokens: list[int], base: int = 31, mod: int = {mod}) -> list[int]:\n"
        f"    acc = 0\n"
        f"    out: list[int] = []\n"
        f"    for tok in tokens:\n"
        f"        acc = (acc * base + (tok % mod)) % mod\n"
        f"        out.append(acc)\n"
        f"    return out\n\n"
        f"def longest_match_{tag}(a: list[int], b: list[int]) -> int:\n"
        f"    n = 0\n"
        f"    for x, y in zip(a, b):\n"
        f"        if x != y:\n"
        f"            break\n"
        f"        n += 1\n"
        f"    return n\n\n"
        f"def verify_round_{tag}(draft: list[int], pred: list[int]) -> tuple[int, list[int]]:\n"
        f"    "
    )


def _prose_prompt(i: int, sealed: bool) -> str:
    topics = (
        ("recurrent depth scheduling", "memory bandwidth", "amortized verification"),
        ("persistent BF16 weight streaming", "cache rollback", "prefix survival"),
        ("low-rank subspace interventions", "dark-fiber transport", "delayed observability"),
        ("CUDA graph capture", "kernel launch overhead", "static KV layout"),
        ("speculative draft calibration", "paired root bootstrap", "greedy parity"),
    )
    t0, t1, t2 = topics[(i + (2 if sealed else 0)) % len(topics)]
    idx = 200 + i if sealed else 10 + i
    return (
        f"Section {idx}. Analysis of {t0} under {t1}.\n"
        f"In a weight-tied looped decoder, each committed token traverses the shared core blocks twice, "
        f"so single-token decoding is bounded by weight reads rather than arithmetic intensity. "
        f"When {t2} is combined with exact {t1} accounting, verifying W candidate tokens in one parallel "
        f"target call amortizes weight loads across the accepted prefix plus the verifier's bonus token. "
        f"Empirically, the marginal cost of widening verification from width 1 to width 8 remains small, "
        f"whereas re-running deep core blocks to draft consumes a large fraction of a verifier call. "
        f"Therefore, optimizing {t0} requires separating "
    )


def _storyworld_prompt(i: int, sealed: bool) -> str:
    places = ("Obsidian Quay", "Lantern Viaduct", "Salt Conservatory", "Cinder Spire", "Bellfoundry Lock")
    agents = ("Mara", "Tovin", "Sera", "Kael", "Orin")
    place = places[(i + (3 if sealed else 0)) % len(places)]
    agent = agents[(i + (1 if sealed else 0)) % len(agents)]
    ep = 800 + i if sealed else 100 + i
    return (
        f"[STORYWORLD EPISODE {ep}] Location: {place}. Agent: {agent}. Turn: 1.\n"
        f"State: trust=0.65, alert=0.20, supplies=4, key_ring=[brass_gate, ledger_seal].\n"
        f"Turn 1 Action: {agent} inspects the floodgate sluice ledger at {place}.\n"
        f"Turn 1 Outcome: The sluice gauge shows a 12-minute tidal window; alert rises to 0.25.\n"
        f"Turn 2 State: trust=0.65, alert=0.25, supplies=4, window=12m.\n"
        f"Turn 2 Action: {agent} signals the lockkeeper with the brass_gate token and checks the rope winch.\n"
        f"Turn 2 Outcome: The lockkeeper lowers the iron chain; trust rises to 0.72, alert stays 0.25.\n"
        f"Turn 3 State: trust=0.72, alert=0.25, supplies=4, window=9m.\n"
        f"Turn 3 Action: "
    )


GENERATORS = {
    "procedural_math": _math_prompt,
    "lean_fragments": _lean_prompt,
    "code": _code_prompt,
    "research_prose": _prose_prompt,
    "storyworld_trajectories": _storyworld_prompt,
}


def load_tokenizer(tokenizer_json: Path):
    """Minimal dependency-free or tokenizers-backed loader for frozen SmolLM2 tokenizer.json."""
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_json))
        return lambda text: tok.encode(text, add_special_tokens=False).ids
    except ImportError:
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_json))
        return lambda text: tok.encode(text, add_special_tokens=False)


def build_panels(tokenizer_json: Path | None = None, *, fixture: bool = False) -> tuple[dict, dict, dict]:
    """Build strictly disjoint open (fit/cal/dev), sealed (Phase G), and length-sweep (Phase B) panels."""
    if fixture:
        return _build_fixture_panels()
    if tokenizer_json is None:
        raise ValueError("tokenizer_json is required for real checkpoint panels")
    encode = load_tokenizer(tokenizer_json)

    open_rows: list[dict] = []
    sealed_rows: list[dict] = []
    seen_prefixes: set[tuple[int, ...]] = set()

    # Open panel: per domain -> 3 fit, 2 cal, 2 dev = 35 open roots
    for dom in DOMAINS:
        gen = GENERATORS[dom]
        for idx, split in ((0, "fit"), (1, "fit"), (2, "fit"), (3, "cal"), (4, "cal"), (5, "dev"), (6, "dev")):
            text = gen(idx, False)
            ids = encode(text)
            if len(ids) < 24:
                raise ValueError(f"prompt too short: {dom}/{split}/{idx}")
            ids = ids[:192]
            key = tuple(ids[:24])
            if key in seen_prefixes:
                raise ValueError(f"duplicate prefix in open panel: {dom}/{idx}")
            seen_prefixes.add(key)
            root = f"{dom}:{split}:{idx}"
            open_rows.append({"root": root, "domain": dom, "split": split, "ids": ids})

    # Sealed confirmation panel (Phase G): 4 fresh independent roots per domain = 20 sealed roots
    for dom in DOMAINS:
        gen = GENERATORS[dom]
        for idx in range(4):
            text = gen(idx, True)
            ids = encode(text)
            if len(ids) < 24:
                raise ValueError(f"sealed prompt too short: {dom}/{idx}")
            ids = ids[:192]
            key = tuple(ids[:24])
            if key in seen_prefixes:
                raise ValueError(f"sealed root collides with open panel: {dom}/{idx}")
            seen_prefixes.add(key)
            root = f"{dom}:sealed:{idx}"
            sealed_rows.append({"root": root, "domain": dom, "split": "sealed", "ids": ids})

    # Phase B exact-length profiling prompts: B=4 distinct documents at exact lengths 128, 512, 2048
    profile_prompts: dict[int, list[list[int]]] = {}
    base_docs = []
    for b in range(4):
        chunks = [GENERATORS[DOMAINS[(b + j) % len(DOMAINS)]](20 + b * 10 + j, False) for j in range(28)]
        toks = encode("\n\n".join(chunks))
        if len(toks) < 2048:
            toks = (toks * ((2048 // len(toks)) + 2))[:2048]
        base_docs.append(toks[:2048])
    for plen in (128, 512, 2048):
        profile_prompts[plen] = [doc[:plen] for doc in base_docs]

    sealed_commit = {
        "count": len(sealed_rows),
        "domains": list(DOMAINS),
        "root_hashes": {r["root"]: digest_json(r["ids"]) for r in sealed_rows},
        "panel_sha256": digest_json(sealed_rows),
    }
    open_panel = {
        "schema": "aleph.fg_gpu_04.open_panel.v1",
        "rows": open_rows,
        "sealed_commitment": sealed_commit,
    }
    sealed_panel = {
        "schema": "aleph.fg_gpu_04.sealed_panel.v1",
        "rows": sealed_rows,
        "panel_sha256": sealed_commit["panel_sha256"],
    }
    return open_panel, sealed_panel, profile_prompts


def _build_fixture_panels() -> tuple[dict, dict, dict]:
    """Small deterministic CPU fixture panel with structured periodic + domain patterns."""
    rng = random.Random(4041)
    open_rows = []
    sealed_rows = []
    for di, dom in enumerate(DOMAINS):
        period = [(di * 11 + k * 3 + 5) % 120 + 4 for k in range(6)]
        for idx, split in ((0, "fit"), (1, "fit"), (2, "cal"), (3, "dev")):
            prefix = [rng.randrange(4, 124) for _ in range(10)] + period * 3 + [idx + 1]
            open_rows.append({"root": f"{dom}:{split}:{idx}", "domain": dom, "split": split, "ids": prefix[:32]})
        for idx in range(2):
            prefix = [rng.randrange(4, 124) for _ in range(10)] + period * 3 + [50 + idx]
            sealed_rows.append({"root": f"{dom}:sealed:{idx}", "domain": dom, "split": "sealed", "ids": prefix[:32]})
    profile_prompts = {
        16: [[((b * 7 + i) % 120) + 4 for i in range(16)] for b in range(4)],
        32: [[((b * 7 + i) % 120) + 4 for i in range(32)] for b in range(4)],
    }
    sealed_commit = {
        "count": len(sealed_rows),
        "domains": list(DOMAINS),
        "root_hashes": {r["root"]: digest_json(r["ids"]) for r in sealed_rows},
        "panel_sha256": digest_json(sealed_rows),
    }
    return (
        {"schema": "aleph.fg_gpu_04.open_panel.v1", "rows": open_rows, "sealed_commitment": sealed_commit},
        {"schema": "aleph.fg_gpu_04.sealed_panel.v1", "rows": sealed_rows,
         "panel_sha256": sealed_commit["panel_sha256"]},
        profile_prompts,
    )


def save_panel_redacted(path: Path, panel: dict) -> None:
    """Write a hash-only inventory without raw token IDs for safe repository commits."""
    redacted = {
        "schema": panel["schema"],
        "count": len(panel["rows"]),
        "roots": [
            {"root": r["root"], "domain": r["domain"], "split": r["split"], "len": len(r["ids"]),
             "ids_sha256": digest_json(r["ids"])}
            for r in panel["rows"]
        ],
    }
    if "sealed_commitment" in panel:
        redacted["sealed_commitment"] = panel["sealed_commitment"]
    if "panel_sha256" in panel:
        redacted["panel_sha256"] = panel["panel_sha256"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(redacted, sort_keys=True, indent=2) + "\n", encoding="utf-8")
