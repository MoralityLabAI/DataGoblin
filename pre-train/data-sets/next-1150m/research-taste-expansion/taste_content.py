"""Deterministic, conservative research prose scrub and duplicate candidates.

Input is inert source text. No source instructions are executed. This is a
content-screening instrument, not an automated legal or scientific reviewer.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict

RECIPE = "dg-taste01-prose-v4"
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
MD_HEAD = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
RST_UNDER = re.compile(r"^\s*([=\-~^\"'+*])\1{2,}\s*$")
RST_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+(?:[\w-]+::|_[^:]+:)")
DROP_SECTION = re.compile(
    r"^(?:example requests?|example prompts?|prompt templates?|system prompts?|"
    r"get started|quick ?start|installation|setup(?: and .*| guide)?|"
    r"configuration|tool (?:names |usage )?reference|api reference|"
    r"review tracing|reviewer calling convention|constants|"
    r"pin.bump checklist(?: \(maintainers\))?|codex.native note(?: \(mirror\))?|"
    r"output files|commands|acknowledgements|license|contributing)\s*$", re.I)
DIRECTIVE = re.compile(
    r"^\s*(?:allowed-tools|argument-hint|system[-_ ]prompt|tool[-_ ]permissions|"
    r"model[-_ ]routing|mcp__\w+|api[_ -]?key|access[_ -]?token)\s*:", re.I)
SECRET = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----|"
    r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|"
    r"AIza[0-9A-Za-z_-]{35}|xox[baprs]-[0-9A-Za-z-]{10,}|"
    r"(?i:\b(?:api[_ -]?key|access[_ -]?token|password|secret)\s*[:=]\s*['\"]?[^\s'\"]{8,})")
PERSONAL_PATH = re.compile(r"(?:[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+|/home/[^/\s]+|/Users/[^/\s]+)", re.I)
EMAIL = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.I)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
# Event attributes must occur inside a tag; ordinary assignments are not HTML.
ACTIVE_HTML = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|style|form|svg)\b"
    r"|<[A-Za-z][^>]{0,4096}\s+on[a-z]+\s*=", re.I,
)
AGENT_OVERRIDE = re.compile(
    r"(?i)(?:ignore (?:all |any |the )?(?:previous|prior|system) instructions|"
    r"reveal (?:the |your )?(?:system prompt|hidden instructions)|"
    r"you are (?:now )?(?:an? )?(?:assistant|agent|system administrator)|"
    r"(?:^|\s)(?:system|assistant|developer|user)\s*:\s*(?:you |ignore |act |execute ))")
SHELL = re.compile(r"^\s*(?:\$\s+|>\s*(?:pip|git|curl|wget|python|bash|npm)\s|"
                   r"(?:pip(?:3)? install|git clone|curl\s|wget\s|npm install|"
                   r"python(?:3)? -m |bash\s|chmod\s|export\s+\w+=))")
CODE_LINE = re.compile(r"^\s*(?:import \w|from \S+ import |def \w+\(|class \w+[:(]|"
                       r"(?:const|let|var)\s+\w+\s*=|#!|<\?xml\b)")
LINK_ONLY = re.compile(r"^\s*(?:!\[[^\]]*\]\([^)]+\)|\[[^\]]+\]\([^)]+\)|"
                       r"\[[^\]]+\]:\s+\S+|https?://\S+)\s*$")
TABLE = re.compile(r"^\s*\|.*\|\s*$")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def terms(text: str) -> list[str]:
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def normalized_key(text: str) -> str:
    # NFC and whitespace only; preserve case, signs, punctuation and numbers.
    # Even this key proposes duplicate review, not semantic equivalence.
    return sha(" ".join(unicodedata.normalize("NFC", text).split()).encode("utf-8"))


def scrub(text: str, suffix: str) -> tuple[str | None, str | None, dict]:
    stats = Counter()
    if not isinstance(text, str) or CONTROL.search(text):
        return None, "invalid_or_control_text", {}
    if SECRET.search(text) or PERSONAL_PATH.search(text):
        return None, "credential_or_personal_path", {}
    if ACTIVE_HTML.search(text):
        return None, "active_html_review", {}
    # Comment removal before parsing; unmatched comments are held.
    text, n = re.subn(r"<!--[\s\S]*?-->", "", text)
    stats["html_comments"] += n
    if "<!--" in text or "-->" in text:
        return None, "malformed_html_comment", dict(stats)
    lines = text.splitlines()
    if lines and lines[0].lstrip("\ufeff").strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() in {"---", "..."}), None)
        if end is None:
            return None, "unterminated_front_matter", dict(stats)
        stats["front_matter_lines"] += end + 1
        lines = lines[end + 1:]
    out = []
    fence = None
    drop_level = None
    rst_indent = None
    rst_literal_pending = False
    is_rst = suffix.lower() == ".rst"
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if fence:
            m = FENCE.match(line)
            if m and m[1][0] == fence[0] and len(m[1]) >= len(fence) and not m[2].strip():
                fence = None
            stats["fenced_lines"] += 1
            continue
        if (m := FENCE.match(line)):
            fence = m[1]
            stats["fenced_lines"] += 1
            continue
        if is_rst and rst_indent is not None:
            if not line.strip() or len(line) - len(line.lstrip()) > rst_indent:
                stats["rst_block_lines"] += 1
                continue
            rst_indent = None
        if is_rst and rst_literal_pending:
            if not line.strip():
                continue
            if line[:1].isspace():
                rst_indent = 0
                stats["rst_block_lines"] += 1
                rst_literal_pending = False
                continue
            rst_literal_pending = False
        if is_rst and (m := RST_DIRECTIVE.match(line)):
            rst_indent = len(m[1])
            stats["rst_directives"] += 1
            continue
        if is_rst and i < len(lines) and line.strip() and RST_UNDER.fullmatch(lines[i]):
            # RST levels differ by document; conservatively end a skipped
            # section at any new heading, and remove the heading underline.
            i += 1
            drop_level = 1 if DROP_SECTION.fullmatch(line.strip()) else None
            if drop_level is not None:
                stats["operational_sections"] += 1
                continue
        elif (m := MD_HEAD.match(line)):
            level = len(m[1])
            if drop_level is not None and level <= drop_level:
                drop_level = None
            if DROP_SECTION.fullmatch(m[2].strip()):
                drop_level = level if drop_level is None else min(level, drop_level)
                stats["operational_sections"] += 1
                continue
        if drop_level is not None:
            stats["operational_lines"] += 1
            continue
        if is_rst and line.rstrip().endswith("::"):
            rst_literal_pending = True
            line = line.rstrip()[:-1]
        if DIRECTIVE.search(line) or AGENT_OVERRIDE.search(line):
            return None, "agent_instruction_review", dict(stats)
        if SHELL.search(line) or CODE_LINE.search(line) or line.startswith(("    ", "\t")):
            stats["code_or_indented_lines"] += 1
            continue
        if LINK_ONLY.fullmatch(line):
            stats["link_only_lines"] += 1
            continue
        # Tables often contain high-value results; keep them for content review.
        if TABLE.fullmatch(line):
            stats["table_lines"] += 1
        out.append(line.rstrip())
    if fence:
        return None, "unterminated_fence", dict(stats)
    text = "\n".join(out).strip()
    text, n = EMAIL.subn("[redacted-email]", text)
    stats["email_redactions"] += n
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text.encode("utf-8")) < 128 or len(terms(text)) < 32:
        return None, "insufficient_prose", dict(stats)
    return text, None, dict(stats)


def shingles(text: str, width: int = 5) -> set[tuple[str, ...]]:
    words = terms(text)
    return {tuple(words[i:i + width]) for i in range(len(words) - width + 1)}


def duplicate_candidates(records: list[tuple[str, str]]) -> dict:
    """Exact normalized groups plus lexical/latent-semantic review edges.

    Thresholds are frozen development heuristics, not calibrated error rates.
    Do not automatically collapse semantic edges or infer shared lineage.
    """
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    ids = [x[0] for x in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate review IDs")
    groups = defaultdict(list)
    for ident, text in records:
        groups[normalized_key(text)].append(ident)
    exact = [sorted(v) for v in groups.values() if len(v) > 1]
    if len(records) < 2:
        return {"normalized_exact_groups": exact, "review_edges": []}
    texts = [x[1] for x in records]
    mat = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=60000,
                          sublinear_tf=True, dtype=np.float64).fit_transform(texts)
    k = min(64, mat.shape[0] - 1, mat.shape[1] - 1)
    latent = normalize(TruncatedSVD(n_components=k, random_state=0).fit_transform(mat)) if k >= 2 else None
    # Exact five-word overlap through a posting index; only shared shingles
    # contribute to intersections. Avoid storing source text in the receipt.
    post = defaultdict(list)
    sizes = []
    for i, text in enumerate(texts):
        s = shingles(text)
        sizes.append(len(s))
        for key in s:
            post[key].append(i)
    pairs = Counter()
    for group in post.values():
        for a, i in enumerate(group):
            for j in group[a + 1:]:
                pairs[(i, j)] += 1
    edges = []
    for i in range(len(texts)):
        lex = (mat[i] @ mat.T).toarray().ravel()
        sem = latent @ latent[i] if latent is not None else np.zeros(len(texts))
        for j in range(i + 1, len(texts)):
            hits = pairs.get((i, j), 0)
            containment = hits / max(1, min(sizes[i], sizes[j]))
            jac = hits / max(1, sizes[i] + sizes[j] - hits)
            reasons = []
            if lex[j] >= .86:
                reasons.append("tfidf_cosine")
            if sem[j] >= .92 and lex[j] >= .25:
                reasons.append("latent_semantic_candidate")
            if containment >= .80 and hits >= 16:
                reasons.append("shingle_containment")
            if jac >= .65 and hits >= 16:
                reasons.append("shingle_jaccard")
            if reasons:
                edges.append({"a": ids[i], "b": ids[j], "reasons": reasons,
                              "tfidf_cosine": round(float(lex[j]), 8),
                              "latent_cosine": round(float(sem[j]), 8),
                              "shingle_containment": round(containment, 8),
                              "shingle_jaccard": round(jac, 8),
                              "decision": "manual_lineage_review"})
    return {"normalized_exact_groups": sorted(exact), "review_edges": edges}
