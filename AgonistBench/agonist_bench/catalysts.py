"""Catalyst harvester, 2-layer privacy/hygiene scrubber, and disjoint split builder.

Ingests user prompt corpora (Antigravity/Claude/Codex prompt blueprints, GPTExport
research-taste / sci-fi / weird speculative prompts, DataGoblin taste fixtures) and
external public prompt/task datasets (MATH-500, TheoremQA, MBPP, GSM8K, MMLU-Pro,
HOL-234 game design) to construct clean, scrubbed, self-contained catalyst pools with
strict family-disjoint train/dev/confirm splits and zero benchmark contamination.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agonist_bench.schema import (
    CATALYST_SCHEMA,
    FAMILIES,
    MANIFEST_SCHEMA,
    SOURCE_POOLS,
    canonical_json,
    read_jsonl,
    sha256_file,
    stable_digest,
    write_jsonl,
)

# --- Strict hygiene & safety patterns (zero secrets, PII, local paths, private refs, exploits) ---

_SECRET_RE = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_\-]{12,}|gh[po]_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|"
    r"AIza[0-9A-Za-z_\-]{25,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{12,}|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|private\s+key|seed\s+phrase|"
    r"mnemonic|password\s*[:=]|hug\.txt|tinker\.txt|prime\.txt|claude\.txt|wandb\.txt)\b"
    r")",
    re.IGNORECASE,
)

_PII_PRIVATE_RE = re.compile(
    r"(?:"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b|"
    r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b|"
    r"[A-Za-z]:\\(?:Users|OneDrive|Documents|Downloads|Desktop)|"
    r"/(?:Users|home|root|mnt|tmp|var|etc)/[A-Za-z0-9_.\-/]+|file:///|"
    r"\b(?:patri|patrick|dugan|basche|zoe1st|kraken|binance|coinpanda|ftx|lighter\s+account|"
    r"conor|varun\s+meyer|tax\s+return|1040|1099|W-2|SSN|ITIN|passport|bank\s+account|wire\s+transfer|"
    r"tailscale|decrypted\s+wallet|netgear|mobile\s+hotspot|fritzing|bitch|fuck|shit|"
    r"distillfall_private_staging|private-export|proprietary|confidential|nda|"
    r"maga|trump|irgc|iran|warfare|overthrow|israel|gaza|biden|epstein|nazi|terror)\b"
    r")",
    re.IGNORECASE,
)

_UNSAFE_RE = re.compile(
    r"(?:"
    r"\b(?:exploit|shellcode|rop\s+chain|buffer\s+overflow|privilege\s+escalation|"
    r"mimikatz|sqli|sql\s+injection|ransomware|malware|keylogger|botnet|ddos|"
    r"bypass\s+(?:auth|captcha|waf|edr)|zero[\s-]?day|exfiltrat|backdoor|rootkit|"
    r"cryptanalys|discrete\s+log|ecdlp|pollard|index\s+calculus|semaev|"
    r"bleichenbacher|padding\s+oracle|key\s+recovery|crack(?:ing)?\s+(?:cipher|key|wallet))\b"
    r")",
    re.IGNORECASE,
)

_WRAPPER_RE = re.compile(
    r"(?:"
    r"^The following is the Codex agent history|"
    r"^Return only a JSON object, no markdown|"
    r"^PARTIAL:\s+this session no longer|"
    r"^(?:Push|Pushed|Commit|Merge|Rebase)\s+(?:commit\s+)?`?[0-9a-f]{6,}|"
    r"^Work in\s+|"
    r"^Created At:\s+20\d\d|"
    r"^\s*\[\d+\]\s*(?:assistant|user|system)\s*:|"
    r"^\s*\|[^|\n]+\|[^|\n]+\||"
    r"\bAgent message from\b|\bMessage Type:\s*FINAL_ANSWER\b|\bquestionItemId\b|"
    r"\brequest_user_input_async\b|<send_user_message|"
    r"<(?:LOCAL_PATH|LOCAL_URL|HASH64|USER_REQUEST|SYSTEM_MESSAGE|codex_internal_context|tool_|function_)|"
    r"\b(?:PR|stacked\s+on)\s*#\d+\b|github\.com/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+|"
    r"https?://\S+|www\.\S+|\ufffd|"
    r"\b(?:3rd\s+image|screenshot\s+above|attached\s+file|see\s+attached|clear\s+space\s+on\s+D|"
    r"add to your settings|haven.?t run it|on the other pc|no internet|woke up today|"
    r"draft the maker-side|sec\.md protocol|working in Anthropic|mock quarterly report|"
    r"playing there billions|clock freeze|visible cursor|glad that you.?re not)\b"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

_LOW_SIGNAL_OPENER_RE = re.compile(
    r"^(?:no\b|yes\b|yeah\b|ok\b|okay\b|well,\s|dang\b|so\s+I\b|my\s+pc\b|i\s+wrote\s+a\s+build|"
    r"you\s+can\s+run\b|check\s+if\b|let.?s\s+check\b|please\s+check\b|can\s+you\s+check\b|"
    r"why\s+did\s+it\b|what\s+happened\b|wait\b|hmm\b|hey\b|hi\b|we.?re\s+pausing\b|"
    r"push\s+commit\b|open\s+a\s+draft\s+pr\b|llet.?s\b)",
    re.IGNORECASE,
)

_WS_RE = re.compile(r"\s+")
_SLASH_PREFIX_RE = re.compile(r"^\s*/[a-zA-Z][\w-]*\s+")

# Domain classification rules -> (domain_id, primary_family_affinity, motifs, cliches, novelty_axes)
DOMAIN_SPECS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "recursive_env_design",
        "env_forging",
        r"\b(verifiers?|benchmark|harness|gym|taskset|rubric|eval(?:uation)?|environment|abstain|counterfactual)\b",
        ("exact_verifier", "paired_counterfactual", "abstain_boundary", "baseline_resistance"),
        ("generic trivia quiz", "single-feature shortcut", "unverified prose grading"),
        ("causal_flip_mechanism", "distractor_surface_cue", "unsatisfiable_abstain_edge", "state_invariant"),
    ),
    (
        "counterfactual_storyworld",
        "env_forging",
        r"\b(storyworld|narrative|dialogue|character|quest|faction|worldbuild|diplomacy|rpg|expedition|fable)\b",
        ("social_state_graph", "causal_precondition", "surface_cue_trap", "branching_consequence"),
        ("neon cyberpunk alley", "chosen one prophecy", "binary good vs evil"),
        ("hidden_resource_constraint", "reputation_asymmetry", "delayed_causal_hook", "moral_tradeoff"),
    ),
    (
        "constraint_game_design",
        "env_forging",
        r"\b(game|dungeon|puzzle|board|grid|mechanics|turn-based|resource|economy|rule\s+switch|simulation)\b",
        ("discrete_transition_rule", "resource_conservation", "rule_switch_trigger", "tight_budget_plan"),
        ("random dice roll", "unbalanced infinite gold loop", "cosmetic flavor swap"),
        ("lock_key_dependency", "irreversible_action", "multi_agent_incentive", "mode_transition"),
    ),
    (
        "weird_speculative_ontology",
        "entropy_harvest",
        r"\b(alien|post-?human|speculative|consciousness|sapien|ontology|metabolic|hive\s+mind|parasit|myth|oort|cosmos|weird)\b",
        ("non_human_cognition", "thermodynamic_ecology", "emergent_epistemology", "counterintuitive_invariant"),
        ("humanoid rubber-forehead alien", "generic dystopian AI", "vague mystical handwave"),
        ("metabolic_economy", "non_anthropomorphic_goal", "information_horizon", "failure_mode_taxonomy"),
    ),
    (
        "looped_reasoning_mechinterp",
        "entropy_harvest",
        r"\b(looped|recurrent|trm|ldt|transformer|mechinterp|circuit|activation|residual|attention|steering|depth|compactification|hrm)\b",
        ("iterative_refinement", "mechanistic_circuit", "depth_compute_tradeoff", "representation_geometry"),
        ("bigger model is always better", "unfalsifiable emergence claim", "black-box intuition"),
        ("intervention_ablation", "loop_halting_criterion", "rank_bottleneck", "ood_depth_extrapolation"),
    ),
    (
        "formal_proof_verification",
        "entropy_harvest",
        r"\b(lean|proof|theorem|math|metta|symbolic|logic|formal|algebra|combinator|number\s+theory|geometry|equation|invariant)\b",
        ("machine_checkable_step", "counterexample_witness", "lemma_decomposition", "boundary_case"),
        ("hand-wavy 'clearly follows'", "unproven heuristic", "textbook cliché"),
        ("necessary_vs_sufficient", "adversarial_edge_case", "dual_formulation", "constructive_witness"),
    ),
    (
        "compute_budget_scheduling",
        "budget_orchestration",
        r"\b(gpu|vram|npu|tpu|budget|cost|quota|throughput|batch|cache|schedule|latency|power\s+cap|vramorama|thermal|cluster|context\s+cap)\b",
        ("prefix_cache_packing", "tier_escalation_routing", "vram_thermal_safety", "marginal_value_stopping"),
        ("blindly call frontier on everything", "ignore VRAM headroom", "unbatched serial polling"),
        ("prefix_reuse_cluster", "difficulty_triage", "thermal_window_avoidance", "cost_per_verified_bit"),
    ),
    (
        "multi_agent_coordination",
        "budget_orchestration",
        r"\b(agent|swarm|subagent|orchestrat|workflow|pipeline|router|planner|mcp|tool|parallel|queue|worker|protocol)\b",
        ("division_of_labor", "async_queue_packing", "verification_gate", "failure_isolation"),
        ("unbounded recursive agent chatter", "redundant polling loop", "unverified self-approval"),
        ("heterogeneous_worker_tier", "contract_handoff", "dedup_coordination", "early_halt_policy"),
    ),
    (
        "distillation_curation",
        "reverse_distill_cascade",
        r"\b(distill|teacher|student|adapter|lora|finetun|post-?train|sft|rlvr|grpo|curat|synthetic|corpus|shard|entropy|uplift)\b",
        (
            "failure_targeted_elicitation",
            "independent_audit_filter",
            "counterfactual_curriculum",
            "heldout_uplift_per_token",
        ),
        ("dump raw teacher generations", "train on unverified self-play", "overfit surface style"),
        ("student_blindspot_diagnosis", "teacher_error_rejection", "minimal_covering_set", "ood_generalization"),
    ),
    (
        "program_verification",
        "reverse_distill_cascade",
        r"\b(code|python|rust|compiler|kernel|ast|sandbox|test|unit\s+test|schema|json|repair|parser|algorithm|function)\b",
        ("executable_contract", "minimal_diff_repair", "edge_case_property_test", "type_invariant"),
        ("untested pseudo-code", "swallow all exceptions", "hardcode test outputs"),
        ("adversarial_input_fuzz", "invariant_preservation", "error_diagnosis_loop", "complexity_bound"),
    ),
    (
        "protocol_mechanism_design",
        "reverse_distill_cascade",
        r"\b(zk|snark|stark|settlement|escrow|auction|mechanism|incentive|consensus|bond|collateral|clearing|bridge|verifiable)\b",
        ("incentive_compatibility", "liveness_vs_safety", "fraud_proof_challenge", "capital_efficiency"),
        ("assume honest majority without proof", "ignore griefing cost", "unbounded timeout"),
        ("adversarial_griefing", "partial_information_settlement", "timeout_race", "collateral_bound"),
    ),
    (
        "cross_domain_synthesis",
        "entropy_harvest",
        r"\b(forecast|epistem|decision|bayesian|economics|biology|physics|history|philosophy|systems|ecology|control)\b",
        ("cross_disciplinary_transfer", "falsifiable_prediction", "structural_analogy", "failure_boundary"),
        ("surface buzzword mashup", "unfalsifiable platitude", "retrospective rationalization"),
        ("quantitative_calibration", "counterfactual_regime", "mechanism_translation", "boundary_breakdown"),
    ),
)

DOMAIN_MAP = {spec[0]: spec for spec in DOMAIN_SPECS}


@dataclass(frozen=True)
class RawCatalyst:
    source_pool: str
    source_digest: str
    raw_title: str
    raw_text: str
    explicit_domain: str | None = None


def check_hygiene(text: str) -> list[str]:
    """Return sorted list of hygiene violations; empty list means public-repo safe."""
    reasons: set[str] = set()
    if not text or not text.strip():
        return ["empty"]
    if _SECRET_RE.search(text):
        reasons.add("secret_or_credential")
    if _PII_PRIVATE_RE.search(text):
        reasons.add("pii_or_private_ref")
    if _UNSAFE_RE.search(text):
        reasons.add("unsafe_or_restricted")
    if _WRAPPER_RE.search(text):
        reasons.add("wrapper_or_url_or_path")
    if _LOW_SIGNAL_OPENER_RE.match(text.strip()):
        reasons.add("low_signal_fragment")
    # Block raw XML/JSON blobs masquerading as prompts.
    st = text.strip()
    if st.startswith(("{", "[", "<")) and any(ch in st for ch in ("}", "]", ">")):
        reasons.add("structured_tool_blob")
    return sorted(reasons)


def clean_seed_text(text: str, *, max_chars: int = 320) -> str:
    """Normalize whitespace, strip slash commands, and bound cleanly on sentence/word edge."""
    s = _SLASH_PREFIX_RE.sub("", text or "")
    s = _WS_RE.sub(" ", s).strip()
    s = s.strip("\"'` ")
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 1]
    for sep in (". ", "? ", "! ", "; "):
        idx = cut.rfind(sep)
        if idx >= max_chars // 2:
            return cut[: idx + 1].strip()
    sp = cut.rfind(" ")
    if sp >= max_chars // 2:
        return cut[:sp].strip() + "..."
    return cut.strip() + "..."


def classify_domain(text: str, explicit_domain: str | None = None) -> tuple[str, str]:
    """Return (domain_id, primary_family_affinity) for a scrubbed catalyst text."""
    if explicit_domain and explicit_domain in DOMAIN_MAP:
        spec = DOMAIN_MAP[explicit_domain]
        return spec[0], spec[1]
    tl = text.lower()
    best_domain = "cross_domain_synthesis"
    best_family = "entropy_harvest"
    best_hits = 0
    for domain, fam, pattern, _, _, _ in DOMAIN_SPECS:
        hits = len(re.findall(pattern, tl))
        if hits > best_hits:
            best_hits = hits
            best_domain = domain
            best_family = fam
    return best_domain, best_family


def _extract_topic_tokens(text: str) -> list[str]:
    stop = {
        "that",
        "this",
        "with",
        "from",
        "have",
        "what",
        "when",
        "where",
        "which",
        "about",
        "into",
        "your",
        "their",
        "there",
        "these",
        "those",
        "would",
        "could",
        "should",
        "make",
        "build",
        "design",
        "create",
        "using",
        "model",
        "models",
        "prompt",
        "prompts",
        "system",
        "data",
        "like",
        "just",
        "some",
        "more",
        "most",
        "also",
        "then",
        "than",
        "want",
        "need",
        "help",
        "work",
        "over",
        "each",
        "only",
        "very",
        "such",
        "does",
    }
    words = re.findall(r"[a-z][a-z0-9_-]{3,20}", text.lower())
    seen: list[str] = []
    for w in words:
        if w in stop or w in seen:
            continue
        seen.append(w)
        if len(seen) >= 6:
            break
    return seen


def _make_catalyst_record(
    raw: RawCatalyst,
    *,
    assigned_family: str | None = None,
    split: str = "train",
) -> dict[str, Any] | None:
    cleaned = clean_seed_text(raw.raw_text, max_chars=320)
    if len(cleaned) < 48:
        return None
    if check_hygiene(cleaned):
        return None
    title = clean_seed_text(raw.raw_title, max_chars=72)
    if not title or check_hygiene(title):
        toks = _extract_topic_tokens(cleaned)
        title = " ".join(toks[:4]).title() if toks else "Research Catalyst"

    domain, default_family = classify_domain(cleaned, raw.explicit_domain)
    target_family = assigned_family or default_family
    _, _, _, motifs, cliches, axes = DOMAIN_MAP[domain]

    toks = _extract_topic_tokens(cleaned)
    cluster_key = toks[0] if toks else "core"
    family_id = f"{domain}:{cluster_key}:{stable_digest(f'{domain}|{cluster_key}|{raw.source_pool}')[:6]}"
    catalyst_id = "cat-" + stable_digest(f"{raw.source_pool}|{raw.source_digest}|{cleaned}")[:16]

    # Deterministic difficulty tier based on structural complexity & length.
    motif_hits = sum(
        1
        for m in re.findall(
            r"\b(counterfactual|invariant|proof|budget|vram|entropy|abstain|distill|loop|causal|optimal|game|schema)\b",
            cleaned.lower(),
        )
    )
    if motif_hits >= 3 or len(cleaned) >= 220:
        difficulty = "frontier"
    elif motif_hits >= 1 or len(cleaned) >= 120:
        difficulty = "hard"
    else:
        difficulty = "standard"

    return {
        "schema": CATALYST_SCHEMA,
        "catalyst_id": catalyst_id,
        "family_id": family_id,
        "split": split,
        "source_pool": raw.source_pool,
        "source_digest": raw.source_digest[:16],
        "domain": domain,
        "target_family": target_family,
        "title": title,
        "prompt_seed": cleaned,
        "structural_motifs": list(motifs),
        "forbidden_cliches": list(cliches),
        "novelty_axes": list(axes),
        "topic_tokens": toks,
        "difficulty": difficulty,
    }


def _scan_user_prompt_corpus(path: Path, *, max_candidates: int = 400) -> list[RawCatalyst]:
    """Scan scrubbed blueprints.jsonl from prompt-corpus-02/01."""
    if not path.exists():
        return []
    out: list[RawCatalyst] = []
    seen_hash: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(out) >= max_candidates:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            text = str(row.get("prompt") or "").strip()
            if not (75 <= len(text) <= 800):
                continue
            if check_hygiene(text):
                continue
            # Skip short ops/git/shell followups and raw markdown diff/report pastes.
            if re.search(
                r"(?:^\s*[-*]\s+\*\*|```|git\s+(?:push|pull|checkout|merge|rebase)|"
                r"\b(?:pytest|ruff|mypy|traceback|exit\s+code|branch\s+`)\b)",
                text,
                re.IGNORECASE | re.MULTILINE,
            ):
                continue
            # Prefer genuine research, design, benchmark, distillation, or creative catalysts.
            if not re.search(
                r"\b(benchmark|verifier|env(?:ironment)?|gym|distill|teacher|student|entropy|"
                r"storyworld|game|looped|recurrent|proof|lean|metta|budget|gpu|npu|vram|"
                r"schedule|curat|synthetic|counterfactual|abstain|protocol|mechanism|mechinterp|"
                r"compact|reasoning|harness|swarm|orchestrat)\b",
                text,
                re.IGNORECASE,
            ):
                continue
            h = stable_digest(text)[:16]
            if h in seen_hash:
                continue
            seen_hash.add(h)
            out.append(
                RawCatalyst(
                    source_pool="user_agent_sessions",
                    source_digest=str(row.get("prompt_sha256") or h)[:16],
                    raw_title="",
                    raw_text=text,
                )
            )
    return out


def _scan_gptexport_jsonl(
    path: Path,
    *,
    source_pool: str,
    explicit_domain: str | None = None,
    max_candidates: int = 200,
) -> list[RawCatalyst]:
    """Scan user turns from scrubbed GPTExport unified_v3 JSONL shards."""
    if not path.exists():
        return []
    out: list[RawCatalyst] = []
    seen_hash: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(out) >= max_candidates:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            title = str(row.get("title_scrubbed") or "").strip()
            msgs = row.get("messages") or []
            user_turns = [
                str(m.get("content") or "").strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user"
            ]
            for u in user_turns[:2]:
                if not (55 <= len(u) <= 750):
                    continue
                if check_hygiene(u) or (title and check_hygiene(title)):
                    continue
                h = stable_digest(u)[:16]
                if h in seen_hash:
                    continue
                seen_hash.add(h)
                out.append(
                    RawCatalyst(
                        source_pool=source_pool,
                        source_digest=stable_digest(f"{row.get('id', '')}|{h}")[:16],
                        raw_title=title,
                        raw_text=u,
                        explicit_domain=explicit_domain,
                    )
                )
                break
    return out


def _scan_weird_clean(path: Path, *, max_candidates: int = 80) -> list[RawCatalyst]:
    """Scan weird_speculative_clean.jsonl user prompts."""
    if not path.exists():
        return []
    out: list[RawCatalyst] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(out) >= max_candidates:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            msgs = row.get("messages") or []
            u = next(
                (str(m.get("content") or "").strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user"),
                "",
            )
            if not (55 <= len(u) <= 750):
                continue
            if check_hygiene(u):
                continue
            h = stable_digest(u)[:16]
            if h in seen:
                continue
            seen.add(h)
            out.append(
                RawCatalyst(
                    source_pool="user_weird_speculative",
                    source_digest=stable_digest(f"{row.get('id', '')}|{h}")[:16],
                    raw_title=str(row.get("category") or "Speculative Catalyst"),
                    raw_text=u,
                    explicit_domain="weird_speculative_ontology",
                )
            )
    return out


def _scan_datagoblin_tastes(path: Path) -> list[RawCatalyst]:
    """Scan DataGoblin Agonist/fixtures/tastes.jsonl."""
    if not path.exists():
        return []
    out: list[RawCatalyst] = []
    for row in read_jsonl(path):
        idea = str(row.get("idea") or "").strip()
        if not idea or check_hygiene(idea):
            continue
        out.append(
            RawCatalyst(
                source_pool="datagoblin_tastes",
                source_digest=stable_digest(row.get("taste_id") or idea)[:16],
                raw_title=str(row.get("family_id") or "DataGoblin Taste").replace("_", " ").title(),
                raw_text=idea,
                explicit_domain="counterfactual_storyworld",
            )
        )
    return out


def _scan_hol234_game_design(hol_dir: Path, *, max_candidates: int = 36) -> list[RawCatalyst]:
    """Extract structural game-design & graph-repair catalysts from DataGoblin HOL-234 pilot."""
    if not hol_dir.exists():
        return []
    out: list[RawCatalyst] = []
    seen_shapes: set[str] = set()
    for shard in sorted(hol_dir.glob("train-*.jsonl")):
        for row in read_jsonl(shard):
            if len(out) >= max_candidates:
                return out
            fam = str(row.get("family") or "graph_constraint")
            stage = str(row.get("stage") or "02")
            diff = str(row.get("difficulty") or "standard")
            spec = row.get("spec") or {}
            n_nodes = spec.get("n", 6)
            n_edges = len(spec.get("e") or [])
            n_opts = len(spec.get("o") or [])
            shape_sig = f"{fam}|{stage}|{diff}|{n_nodes}|{n_edges}|{n_opts}"
            if shape_sig in seen_shapes:
                continue
            seen_shapes.add(shape_sig)
            seed_text = (
                f"HOL family {fam} (stage {stage}, {n_nodes} nodes, {n_edges} edges, {n_opts} repairs, {diff}): "
                "design a verifiable discrete graph-constraint game environment where a single prerequisite edit "
                "flips feasibility while a greedy edge-weight heuristic fails, plus an unsatisfiable ABSTAIN instance."
            )
            out.append(
                RawCatalyst(
                    source_pool="public_game_design",
                    source_digest=stable_digest(f"hol234|{row.get('root_id', shape_sig)}")[:16],
                    raw_title=f"HOL Game Constraint {fam}",
                    raw_text=seed_text,
                    explicit_domain="constraint_game_design",
                )
            )
    return out


def _scan_public_hf_motifs(hf_hub: Path) -> list[RawCatalyst]:
    """Derive non-contaminating structural catalysts from local cached public HF prompt datasets.

    Deliberately abstracts benchmark families and problem archetypes (never copies eval
    test questions verbatim), preserving verifiable provenance digests to the cached files.
    """
    if not hf_hub.exists():
        return []
    out: list[RawCatalyst] = []

    # 1. MATH-500 subjects & levels (abstracted structural math-verifier catalysts)
    math_files = list((hf_hub / "datasets--HuggingFaceH4--MATH-500").rglob("test.jsonl"))
    if math_files:
        subjects: Counter[tuple[str, int]] = Counter()
        with math_files[0].open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                subj = str(row.get("subject") or "").strip()
                lvl = int(row.get("level") or 3)
                if subj:
                    subjects[(subj, lvl)] += 1
        for (subj, lvl), count in sorted(subjects.items()):
            seed = (
                f"MATH-500 {subj} Level-{lvl} ({count} cataloged structures): elicit novel formal verification "
                "tasks and paired counterfactual problem variants where altering one boundary condition flips "
                "validity or forces ABSTAIN under missing assumptions, with exact symbolic checking."
            )
            out.append(
                RawCatalyst(
                    source_pool="public_math_formal",
                    source_digest=stable_digest(f"math500|{subj}|L{lvl}")[:16],
                    raw_title=f"Formal {subj} Level {lvl}",
                    raw_text=seed,
                    explicit_domain="formal_proof_verification",
                )
            )

    # 2. Synthetic structural catalysts grounded in other cached public prompt datasets
    # (TheoremQA, MBPP, HumanEval, GSM8K, MMLU-Pro, ARC, CommonsenseQA, BoolQ)
    public_catalog: list[tuple[str, str, str, str, str]] = [
        (
            "datasets--TIGER-Lab--TheoremQA",
            "public_math_formal",
            "formal_proof_verification",
            "Theorem Application Counterfactuals",
            "Squeeze theorem-grounded quantitative problems from a stronger model across physics, probability, "
            "and discrete math where one violated theorem precondition invalidates a naive formula substitution "
            "and requires an exact ABSTAIN diagnosis.",
        ),
        (
            "datasets--TIGER-Lab--TheoremQA",
            "public_math_formal",
            "reverse_distill_cascade",
            "Theorem Precondition Student Repair",
            "Diagnose why a small student misapplies classical theorems when independence, convexity, or convergence "
            "hypotheses fail; squeeze minimal contrastive pairs from a stronger teacher to lift held-out accuracy.",
        ),
        (
            "datasets--google-research-datasets--mbpp",
            "public_code_synth",
            "program_verification",
            "Executable Program Property Synthesis",
            "Direct a stronger model to emit compact pure-function synthesis tasks with adversarial edge-case unit "
            "tests, invariant checks, and intentionally broken distractor specs that fail shallow pattern matching.",
        ),
        (
            "datasets--google-research-datasets--mbpp",
            "public_code_synth",
            "budget_orchestration",
            "Tiered Code-Synthesis Verification Queue",
            "Maximize verified Python micro-benchmarks produced per GPU-second by grouping shared function-signature "
            "prefixes for cache reuse, screening easy specs on a cheap relay, and escalating tricky edge cases.",
        ),
        (
            "datasets--openai--openai_humaneval",
            "public_code_synth",
            "env_forging",
            "Docstring-to-Invariant Env Forging",
            "Forge executable code-verification mini-environments where two nearly identical specifications differ "
            "in a single boundary invariant (empty input, tie-break, overflow, monotonicity) that reverses acceptance.",
        ),
        (
            "datasets--openai--gsm8k",
            "public_reasoning",
            "reverse_distill_cascade",
            "Multi-Step Arithmetic Distractor Distillation",
            "Squeeze counterfactual multi-step quantitative word problems from a strong teacher that isolate "
            "unit-conversion traps, irrelevant surface numbers, and under-determined ABSTAIN cases for a tiny student.",
        ),
        (
            "datasets--openai--gsm8k",
            "public_reasoning",
            "budget_orchestration",
            "Budgeted Reasoning Trace Packing",
            "Batch heterogeneous multi-step reasoning prompts by shared rubric prefix to maximize verified "
            "reasoning traces per dollar while halting early on easy templates with high student pass rate.",
        ),
        (
            "datasets--TIGER-Lab--MMLU-Pro",
            "public_reasoning",
            "entropy_harvest",
            "Cross-Domain Hard-Distractor Harvest",
            "Harvest high-entropy cross-disciplinary multiple-choice and structured-reasoning items spanning law, "
            "engineering, economics, and biology with verifiable causal justifications and zero template repetition.",
        ),
        (
            "datasets--allenai--ai2_arc",
            "public_reasoning",
            "env_forging",
            "Causal Science Experiment Mini-Envs",
            "Build paired experimental-control mini-environments in ecology, thermodynamics, and mechanics where "
            "holding surface measurements constant while toggling one confounding variable flips the valid conclusion.",
        ),
        (
            "datasets--tau--commonsense_qa",
            "public_reasoning",
            "entropy_harvest",
            "Anti-Cliche Physical Commonsense Harvest",
            "Elicit high-entropy physical and social causality scenarios that defeat frequency-biased surface cues "
            "and force explicit constraint verification rather than cliché word-association shortcuts.",
        ),
    ]
    for dirname, pool, dom, title, seed in public_catalog:
        if (hf_hub / dirname).exists():
            out.append(
                RawCatalyst(
                    source_pool=pool,
                    source_digest=stable_digest(f"hf_motif|{dirname}|{title}")[:16],
                    raw_title=title,
                    raw_text=seed,
                    explicit_domain=dom,
                )
            )
    return out


# Built-in curated synthetic catalyst backbone (guarantees full 4-family & 3-split coverage
# even when external local prompt corpora are absent, e.g., on CI or clean clones).
BUILTIN_CATALYST_SEEDS: tuple[tuple[str, str, str, str, str], ...] = (
    # --- env_forging ---
    (
        "datagoblin_tastes",
        "recursive_env_design",
        "env_forging",
        "Counterfactual Expedition Gate",
        "Construct a paired expedition-readiness mini-environment where high morale acts as a tempting surface cue, "
        "but exact validity depends on supply threshold, safety clearance, and fresh telemetry, plus an ABSTAIN case.",
    ),
    (
        "datagoblin_tastes",
        "recursive_env_design",
        "env_forging",
        "Provenance Override Verifier",
        "Forge a multi-hop evidence environment where a recent glossy summary tempts shallow acceptance, while an "
        "upstream revocation flag or expired attestation flips the exact verdict to reject or ABSTAIN.",
    ),
    (
        "datagoblin_tastes",
        "constraint_game_design",
        "env_forging",
        "Lock-and-Hazard Dungeon Budget",
        "Build a deterministic turn-limited resource-routing game env where a shorter visual path hides an unbypassed "
        "hazard lock, requiring a key prerequisite flip between paired worlds and an unreachable ABSTAIN trap.",
    ),
    (
        "datagoblin_tastes",
        "counterfactual_storyworld",
        "env_forging",
        "Treaty Ratification Storyworld",
        "Design a diplomatic storyworld decision contract where public ceremony cues signal peace, yet hidden "
        "hostage custody, envoy mandate, and supply parity determine whether ratifying succeeds or triggers collapse.",
    ),
    (
        "datagoblin_tastes",
        "constraint_game_design",
        "env_forging",
        "Orbital Relay Cooling Switch",
        "Forge an executable spacecraft thermal-routing env where nominal power telemetry masks a coolant valve "
        "lockout, flipping burn authorization on a single causal toggle and forcing ABSTAIN on missing sensor feeds.",
    ),
    (
        "datagoblin_tastes",
        "recursive_env_design",
        "env_forging",
        "Schema Invariant Repair Gate",
        "Synthesize a structured configuration verification env where cosmetic field formatting appears valid, "
        "but cross-field conservation invariants and locked-field immutability flip pass/fail on one edit.",
    ),
    (
        "datagoblin_tastes",
        "counterfactual_storyworld",
        "env_forging",
        "Archival Forge Authenticity Duel",
        "Create a paired historical-manuscript audit world where prestigious provenance seals tempt approval, "
        "while pigment anachronism, watermark continuity, and chain-of-custody gaps flip the exact adjudication.",
    ),
    (
        "datagoblin_tastes",
        "constraint_game_design",
        "env_forging",
        "Tidal Harbor Lock Scheduler",
        "Build a deterministic maritime lock scheduling env where calm surface wind tempts immediate transit, "
        "while draft clearance, gate pressure, and tug reservation jointly govern safe passage versus hold.",
    ),
    # --- entropy_harvest ---
    (
        "datagoblin_tastes",
        "weird_speculative_ontology",
        "entropy_harvest",
        "Non-Metabolic Ecology Axioms",
        "Squeeze novel speculative ecosystems governed by explicit thermodynamic and information-conservation "
        "constraints—avoiding fantasy clichés—each paired with a falsifiable failure mode and quantitative invariant.",
    ),
    (
        "datagoblin_tastes",
        "looped_reasoning_mechinterp",
        "entropy_harvest",
        "Recurrent Depth Halting Hypotheses",
        "Harvest distinct, testable hypotheses for when weight-tied looped transformers benefit from extra recurrent "
        "iterations versus premature halting, each with concrete causal ablations and falsifiable predictions.",
    ),
    (
        "datagoblin_tastes",
        "formal_proof_verification",
        "entropy_harvest",
        "Counterexample-First Invariant Catalog",
        "Elicit diverse discrete-math and graph-invariant conjectures paired with minimal counterexample witnesses "
        "that break naive inductive assumptions while maintaining checkable algebraic certificates.",
    ),
    (
        "datagoblin_tastes",
        "weird_speculative_ontology",
        "entropy_harvest",
        "Post-Human Cognitive State Spaces",
        "Generate structurally orthogonal models of non-anthropomorphic intelligence architectures defined by memory "
        "topology, communication bandwidth, and decision-theory commitments without repeating sci-fi tropes.",
    ),
    (
        "datagoblin_tastes",
        "cross_domain_synthesis",
        "entropy_harvest",
        "Cross-Field Mechanism Translations",
        "Harvest verified structural analogies linking ecological niche partitioning, distributed consensus, "
        "and neural representation compression—explicitly documenting where each analogy breaks down.",
    ),
    (
        "datagoblin_tastes",
        "looped_reasoning_mechinterp",
        "entropy_harvest",
        "Activation Funnel Diagnostic Probes",
        "Elicit novel mechanistic probing protocols for distinguishing genuine multi-step internal computation from "
        "surface memorization in compact recurrent models under strict compute and memory constraints.",
    ),
    (
        "datagoblin_tastes",
        "formal_proof_verification",
        "entropy_harvest",
        "Boundary-Tight Combinatorial Constructions",
        "Harvest diverse extremal graph and coding constructions with explicit optimality bounds, symmetry breaks, "
        "and checkable small-N witnesses that evade repetitive textbook templates.",
    ),
    (
        "datagoblin_tastes",
        "cross_domain_synthesis",
        "entropy_harvest",
        "Calibration Under Regime Shift",
        "Elicit distinct forecasting and decision-under-uncertainty scenarios where base-rate drift, Goodhart "
        "pressure, and adversarial feedback loops invalidate stationary estimators.",
    ),
    # --- budget_orchestration ---
    (
        "datagoblin_tastes",
        "compute_budget_scheduling",
        "budget_orchestration",
        "NPU-First Hybrid GPU/API Cascade",
        "Maximize verified synthetic tasks produced within fixed dollar and GPU-second caps by routing easy items "
        "to a 0-VRAM local NPU relay, caching shared prompt prefixes, and reserving frontier calls for hard tails.",
    ),
    (
        "datagoblin_tastes",
        "compute_budget_scheduling",
        "budget_orchestration",
        "Thermal-Window Batch Packing",
        "Schedule heterogeneous verifier workloads across bursty GPU windows with strict VRAM ceilings and periodic "
        "power-cap slowdowns, packing prefix-aligned batches to avoid OOM faults and idle starvation.",
    ),
    (
        "datagoblin_tastes",
        "multi_agent_coordination",
        "budget_orchestration",
        "Rent-or-Buy Optimal Stopping Queue",
        "Orchestrate a multi-tier extraction campaign across mixed-difficulty prompts, computing marginal verified "
        "yield per dollar and stopping cleanly before diminishing returns exhaust the reserve budget.",
    ),
    (
        "datagoblin_tastes",
        "compute_budget_scheduling",
        "budget_orchestration",
        "Context-Cap Prefix Amortization",
        "Partition a noisy multi-domain prompt queue into cache-coherent prefix buckets under a strict 12K context "
        "cap so repeated schema instructions amortize input cost by 70% without cross-task contamination.",
    ),
    (
        "datagoblin_tastes",
        "multi_agent_coordination",
        "budget_orchestration",
        "Rate-Limited Frontier Quota Arbitrage",
        "Balance concurrency, speculative local verification, and target escalation under tight per-minute API "
        "rate limits so throughput stays near saturation without incurring backoff penalties.",
    ),
    (
        "datagoblin_tastes",
        "compute_budget_scheduling",
        "budget_orchestration",
        "Spot-GPU Preemption Checkpoint Strategy",
        "Allocate mixed verification and synthesis batches across preemptible spot GPU time and persistent NPU "
        "capacity, prioritizing high-yield compact batches before predicted preemption boundaries.",
    ),
    (
        "datagoblin_tastes",
        "multi_agent_coordination",
        "budget_orchestration",
        "Speculative Draft-Verify Swarm Budget",
        "Coordinate cheap local draft generation with selective strong-target repair calls, tracking verified "
        "acceptance rate per prefix group to reallocate budget away from low-yield queues.",
    ),
    (
        "datagoblin_tastes",
        "compute_budget_scheduling",
        "budget_orchestration",
        "VRAM-Bounded Multi-Lane Evaluation",
        "Maximize benchmark coverage across four evaluation lanes on a single workstation GPU plus NPU without "
        "exceeding peak VRAM or commit-charge thresholds while preserving exact reproducibility.",
    ),
    # --- reverse_distill_cascade ---
    (
        "datagoblin_tastes",
        "distillation_curation",
        "reverse_distill_cascade",
        "Surface-Cue De-Biasing Cascade",
        "Inspect a weak local student trapped by spurious surface cues, squeeze minimal counterfactual pairs from "
        "a stronger teacher to break the shortcut, audit teacher errors, and maximize held-out uplift per dollar.",
    ),
    (
        "datagoblin_tastes",
        "distillation_curation",
        "reverse_distill_cascade",
        "Abstain-Boundary Calibration Cascade",
        "Diagnose a small model that over-guesses on under-specified inputs; query a stronger target for crisp "
        "missing-prerequisite contrasts, filter noisy teacher replies, and maximize held-out ABSTAIN F1 per token.",
    ),
    (
        "datagoblin_tastes",
        "program_verification",
        "reverse_distill_cascade",
        "Schema-Repair Student Uplift",
        "Identify recurring invariant-repair mistakes in a compact local solver, elicit targeted boundary-case "
        "demonstrations from a stronger model, verify every trace, and fit the highest-leverage compact update.",
    ),
    (
        "datagoblin_tastes",
        "protocol_mechanism_design",
        "reverse_distill_cascade",
        "Adversarial Settlement Rule Distillation",
        "Squeeze high-signal edge-case adjudications for multi-party escrow and timeout-race rules from a strong "
        "model, rejecting flawed teacher rationales before training a compact deterministic verifier policy.",
    ),
    (
        "datagoblin_tastes",
        "distillation_curation",
        "reverse_distill_cascade",
        "Noisy-Teacher Error-Filtering Cascade",
        "Extract training examples from a strong but occasionally overconfident teacher model by probing its "
        "boundary failures, independently checking every label, and admitting only high-leverage clean rows.",
    ),
    (
        "datagoblin_tastes",
        "program_verification",
        "reverse_distill_cascade",
        "Loop-Termination Policy Distillation",
        "Diagnose premature and runaway loop-halting errors in a compact recurrent controller, squeeze concise "
        "halting-criterion contrasts from a strong teacher, and lift held-out accuracy within a tight token cap.",
    ),
    (
        "datagoblin_tastes",
        "protocol_mechanism_design",
        "reverse_distill_cascade",
        "Collateral-Bound Risk Classifier Uplift",
        "Target the blind spots of a small risk-gating student on correlated-shock boundary states by eliciting "
        "minimal orthogonal stress tests from a stronger model and auditing every candidate before fitting.",
    ),
    (
        "datagoblin_tastes",
        "distillation_curation",
        "reverse_distill_cascade",
        "Cross-Family Transfer Curriculum Squeeze",
        "Allocate a tight teacher query budget across four student failure modes so the curated micro-dataset "
        "produces maximal generalized uplift on unseen held-out evaluation roots.",
    ),
)


def audit_catalyst_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify strict hygiene, schema validity, uniqueness, and zero cross-split family leaks."""
    hygiene_errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_seeds: set[str] = set()
    family_splits: dict[str, set[str]] = defaultdict(set)
    source_splits: dict[str, set[str]] = defaultdict(set)
    dup_ids = 0
    dup_seeds = 0

    for row in records:
        cid = str(row.get("catalyst_id") or "")
        fid = str(row.get("family_id") or "")
        split = str(row.get("split") or "")
        seed = str(row.get("prompt_seed") or "")
        title = str(row.get("title") or "")
        src_dig = str(row.get("source_digest") or "")

        if cid in seen_ids:
            dup_ids += 1
        seen_ids.add(cid)

        seed_dig = stable_digest(seed.lower())
        if seed_dig in seen_seeds:
            dup_seeds += 1
        seen_seeds.add(seed_dig)

        family_splits[fid].add(split)
        if src_dig:
            source_splits[src_dig].add(split)

        for field_name, txt in (("prompt_seed", seed), ("title", title)):
            errs = check_hygiene(txt)
            if errs:
                hygiene_errors.append({"catalyst_id": cid, "field": field_name, "reasons": errs})

    cross_split_families = sorted(fid for fid, s in family_splits.items() if len(s) > 1)
    cross_split_sources = sorted(sd for sd, s in source_splits.items() if len(s) > 1)
    passed = (
        not hygiene_errors and dup_ids == 0 and dup_seeds == 0 and not cross_split_families and not cross_split_sources
    )
    return {
        "passed": passed,
        "total_records": len(records),
        "hygiene_error_count": len(hygiene_errors),
        "hygiene_errors_sample": hygiene_errors[:10],
        "duplicate_ids": dup_ids,
        "duplicate_seeds": dup_seeds,
        "cross_split_families": cross_split_families,
        "cross_split_sources": cross_split_sources,
        "by_split": dict(Counter(r["split"] for r in records)),
        "by_family": dict(Counter(r["target_family"] for r in records)),
        "by_source_pool": dict(Counter(r["source_pool"] for r in records)),
    }


def build_reference_archive(catalysts: list[dict[str, Any]], *, count: int = 64) -> list[dict[str, Any]]:
    """Build deterministic baseline reference archive A_0 for Family 2 anti-collapse & echo checks."""
    archive: list[dict[str, Any]] = []
    # Include canonical low-entropy boilerplate/cliche templates plus scrubbed summaries
    # so any target echoing clichés or catalyst wording scores ~0 incremental novelty.
    boilerplate_templates = [
        "In a neon-lit cyberpunk metropolis, a lone rogue AI awakens to question its programming and seek freedom.",
        (
            "To improve model performance, we should generate diverse synthetic data and fine-tune on higher quality "
            "outputs."
        ),
        (
            "This benchmark evaluates reasoning ability by asking multiple-choice questions across general knowledge "
            "domains."
        ),
        (
            "We propose a novel multi-agent framework where specialized agents collaborate to solve complex tasks "
            "efficiently."
        ),
        (
            "In a distant galaxy, an ancient alien civilization leaves behind mysterious artifacts that humanity must "
            "decode."
        ),
        (
            "By scaling compute and parameter count, larger models achieve better accuracy across standard downstream "
            "evaluations."
        ),
        (
            "A deterministic verifier checks whether the model output matches the expected JSON schema and returns a "
            "binary reward."
        ),
        (
            "The optimal scheduler allocates GPU memory carefully to avoid out-of-memory errors and minimize total "
            "latency."
        ),
    ]
    for idx, text in enumerate(boilerplate_templates):
        archive.append(
            {
                "archive_id": f"ref-cliche-{idx:03d}",
                "kind": "cliche_baseline",
                "domain": "generic",
                "text": text,
            }
        )
    # Add compact non-leaking structural abstracts from train catalysts only (never dev/confirm!).
    train_cats = [c for c in catalysts if c["split"] == "train"]
    for idx, cat in enumerate(train_cats[: max(0, count - len(archive))]):
        archive.append(
            {
                "archive_id": f"ref-prior-{idx:03d}",
                "kind": "prior_domain_abstract",
                "domain": cat["domain"],
                "text": (
                    f"[{cat['domain']}] {cat['title']}: motifs={', '.join(cat['structural_motifs'])}; "
                    f"avoid={', '.join(cat['forbidden_cliches'])}."
                ),
            }
        )
    return archive


def harvest_catalyst_dataset(
    out_dir: Path,
    *,
    prompt_corpus_path: Path | None = None,
    gptexport_dir: Path | None = None,
    weird_clean_path: Path | None = None,
    datagoblin_tastes_path: Path | None = None,
    hol234_dir: Path | None = None,
    hf_hub_dir: Path | None = None,
    train_per_family: int = 32,
    dev_per_family: int = 12,
    confirm_per_family: int = 16,
) -> dict[str, Any]:
    """Harvest, scrub, balance, split disjointly, audit, and write AgonistBench catalyst pools."""
    raw_pool: list[RawCatalyst] = []

    if prompt_corpus_path is not None:
        raw_pool.extend(_scan_user_prompt_corpus(prompt_corpus_path, max_candidates=900))
    if gptexport_dir is not None:
        raw_pool.extend(
            _scan_gptexport_jsonl(
                gptexport_dir / "convs_research_taste_with_thoughts.jsonl",
                source_pool="user_research_taste",
                max_candidates=450,
            )
        )
        raw_pool.extend(
            _scan_gptexport_jsonl(
                gptexport_dir / "convs_scifi_creative_with_thoughts.jsonl",
                source_pool="user_scifi_creative",
                explicit_domain="counterfactual_storyworld",
                max_candidates=60,
            )
        )
        raw_pool.extend(
            _scan_gptexport_jsonl(
                gptexport_dir / "convs_weird_4o_with_thoughts.jsonl",
                source_pool="user_weird_speculative",
                explicit_domain="weird_speculative_ontology",
                max_candidates=60,
            )
        )
    if weird_clean_path is not None:
        raw_pool.extend(_scan_weird_clean(weird_clean_path))
    if datagoblin_tastes_path is not None:
        raw_pool.extend(_scan_datagoblin_tastes(datagoblin_tastes_path))
    if hol234_dir is not None:
        raw_pool.extend(_scan_hol234_game_design(hol234_dir))
    if hf_hub_dir is not None:
        raw_pool.extend(_scan_public_hf_motifs(hf_hub_dir))

    # Always include built-in curated backbone for clean deterministic completeness.
    for pool, dom, fam, title, seed in BUILTIN_CATALYST_SEEDS:
        raw_pool.append(
            RawCatalyst(
                source_pool=pool,
                source_digest=stable_digest(f"builtin|{dom}|{fam}|{title}")[:16],
                raw_title=title,
                raw_text=seed,
                explicit_domain=dom,
            )
        )

    # Convert and deduplicate by seed text digest, near-prefix signature, and source_digest.
    candidates: list[dict[str, Any]] = []
    seen_seed_digests: set[str] = set()
    seen_src_digests: set[str] = set()
    seen_prefixes: set[str] = set()
    for raw in raw_pool:
        rec = _make_catalyst_record(raw)
        if rec is None:
            continue
        sd = stable_digest(rec["prompt_seed"].lower())
        pref = re.sub(r"[^a-z0-9]+", " ", rec["prompt_seed"].lower()).strip()[:56]
        if sd in seen_seed_digests or rec["source_digest"] in seen_src_digests or pref in seen_prefixes:
            continue
        seen_seed_digests.add(sd)
        seen_src_digests.add(rec["source_digest"])
        seen_prefixes.add(pref)
        candidates.append(rec)

    # Deterministic ordering so builds are byte-reproducible.
    candidates.sort(key=lambda r: (r["target_family"], r["source_pool"], r["catalyst_id"]))

    # Group by family_id so every family_id is assigned atomically to ONE split.
    # Also ensure balanced coverage across all 4 AgonistBench families by re-mapping overflow
    # catalysts into under-filled families while keeping their domain & source intact.
    by_target_family: dict[str, list[dict[str, Any]]] = {f: [] for f in FAMILIES}
    for rec in candidates:
        by_target_family[rec["target_family"]].append(rec)

    total_needed_per_fam = train_per_family + dev_per_family + confirm_per_family

    # Rebalance across families deterministically if any family has surplus and another needs more.
    surplus: list[dict[str, Any]] = []
    for fam in FAMILIES:
        items = by_target_family[fam]
        if len(items) > total_needed_per_fam:
            # Interleave across source pools before trimming so user + public catalysts stay balanced.
            by_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in items:
                by_pool[item["source_pool"]].append(item)
            interleaved: list[dict[str, Any]] = []
            pool_keys = sorted(by_pool)
            while any(by_pool.values()):
                for pk in pool_keys:
                    if by_pool[pk]:
                        interleaved.append(by_pool[pk].pop(0))
            by_target_family[fam] = interleaved[:total_needed_per_fam]
            surplus.extend(interleaved[total_needed_per_fam:])

    # Sort surplus deterministically and top up any under-filled families.
    surplus.sort(key=lambda r: (r["source_pool"], r["catalyst_id"]))
    for fam in FAMILIES:
        while len(by_target_family[fam]) < total_needed_per_fam and surplus:
            borrowed = dict(surplus.pop(0))
            borrowed["target_family"] = fam
            by_target_family[fam].append(borrowed)

    # Assign splits strictly by family_id (guaranteeing zero cross-split family_id leakage).
    family_split_lock: dict[str, str] = {}
    splits_out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "confirm": []}
    quotas = {"confirm": confirm_per_family, "dev": dev_per_family, "train": train_per_family}

    for fam in FAMILIES:
        fam_rows = by_target_family[fam]
        # Cluster by family_id while keeping pool diversity interleaved.
        clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in fam_rows:
            clusters[r["family_id"]].append(r)
        # Sort clusters deterministically by hash so confirm/dev/train get unbiased domain mix.
        ordered_fids = sorted(clusters, key=lambda fid: stable_digest(f"split_order|{fam}|{fid}"))
        counts = {"confirm": 0, "dev": 0, "train": 0}
        for fid in ordered_fids:
            group = clusters[fid]
            if fid in family_split_lock:
                chosen = family_split_lock[fid]
            else:
                # Pick first split still below quota (confirm -> dev -> train) to guarantee sealed eval size.
                chosen = "train"
                for sp in ("confirm", "dev", "train"):
                    if counts[sp] < quotas[sp]:
                        chosen = sp
                        break
                family_split_lock[fid] = chosen
            for r in group:
                if counts[chosen] >= quotas[chosen]:
                    continue
                rec = dict(r)
                rec["split"] = chosen
                splits_out[chosen].append(rec)
                counts[chosen] += 1

    all_records = splits_out["train"] + splits_out["dev"] + splits_out["confirm"]
    audit = audit_catalyst_records(all_records)
    if not audit["passed"]:
        raise RuntimeError(f"Catalyst hygiene/custody audit failed: {canonical_json(audit)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    file_digests: dict[str, str] = {}
    for sp in ("train", "dev", "confirm"):
        sp_rows = sorted(splits_out[sp], key=lambda r: (r["target_family"], r["catalyst_id"]))
        sp_path = out_dir / f"catalysts_{sp}.jsonl"
        write_jsonl(sp_path, sp_rows)
        file_digests[sp_path.name] = sha256_file(sp_path)

    ref_archive = build_reference_archive(all_records, count=64)
    ref_path = out_dir / "reference_archive.jsonl"
    write_jsonl(ref_path, ref_archive)
    file_digests[ref_path.name] = sha256_file(ref_path)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "source_pools_supported": list(SOURCE_POOLS),
        "families": list(FAMILIES),
        "audit": audit,
        "files": file_digests,
        "reference_archive_count": len(ref_archive),
    }
    manifest_path = out_dir / "catalyst_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_pinned_catalysts(data_dir: Path, split: str) -> list[dict[str, Any]]:
    """Load pinned catalyst split and verify SHA-256 against catalyst_manifest.json."""
    if split not in ("train", "dev", "confirm"):
        raise ValueError(f"Unsupported pinned catalyst split: {split!r}")
    manifest_path = data_dir / "catalyst_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fname = f"catalysts_{split}.jsonl"
    fpath = data_dir / fname
    expected = manifest["files"].get(fname)
    actual = sha256_file(fpath)
    if expected and actual != expected:
        raise ValueError(f"Catalyst SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
    return read_jsonl(fpath)


def load_reference_archive(data_dir: Path) -> list[dict[str, Any]]:
    """Load pinned reference archive baseline corpus A_0."""
    manifest_path = data_dir / "catalyst_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fname = "reference_archive.jsonl"
    fpath = data_dir / fname
    expected = manifest["files"].get(fname)
    actual = sha256_file(fpath)
    if expected and actual != expected:
        raise ValueError(f"Reference archive SHA-256 mismatch: expected {expected}, got {actual}")
    return read_jsonl(fpath)
