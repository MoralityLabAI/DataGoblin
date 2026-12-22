"""Unchanged Distillfall rights/privacy/decontam gates and Aleph-A-1B retokenization helpers.

All safety regex patterns are copied verbatim from Distillfall commit
``63164a0b6a52b8b42aafccc9efae543eb3318b5b`` (``prompt_corpus/safety.py`` and
``prime_agent/sources.py``) so rights and privacy gates remain strictly unchanged.
A separate ``diagnosis_false_positive_flag`` diagnostic counts rows triggered solely
by the word ``diagnosis`` without relaxing or bypassing the gate.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .schema import PINNED_DISTILLFALL_COMMIT, RightsStatus

RIGHTS_POLICY_REVISION = f"distillfall_safety@{PINNED_DISTILLFALL_COMMIT}"

# --- Verbatim from Distillfall prompt_corpus/safety.py @ 63164a0b ---
CRED_RE = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_\-]{16,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"gho_[A-Za-z0-9]{20,}|"
    r"hf_[A-Za-z0-9]{20,}|"
    r"AIza[0-9A-Za-z_\-]{30,}|"
    r"xox[baprs]-[A-Za-z0-9\-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|bearer\s+[A-Za-z0-9._\-]{16,}|"
    r"seed\s+phrase|mnemonic|private\s+key|password\s*[:=])\b|"
    r"\bhug\.txt\b|\btinker\.txt\b|_kept-secrets"
    r")",
    re.IGNORECASE,
)

PII_RE = re.compile(
    r"(?:"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b|"
    r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b|"
    r"\b(?:1040X?|1120|5471|FBAR|Schedule\s+[A-D]|W-2|1099|K-1|EIN|SSN|ITIN|"
    r"tax\s+return|client\s+data|payroll|basche|kraken|binance|coinpanda|ftx\s+export|"
    r"passport|driver'?s?\s+license|bank\s+account|routing\s+number|wire\s+transfer|"
    r"medical\s+record|diagnosis|zoe1st|home\s+address|billing\s+address)\b"
    r")",
    re.IGNORECASE,
)

# Audit-only helper to detect whether a PII_RE hit was SOLELY the word 'diagnosis'.
# NEVER used to override or bypass PII_RE.
_PII_NO_DIAGNOSIS_RE = re.compile(
    r"(?:"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b|"
    r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b|"
    r"\b(?:1040X?|1120|5471|FBAR|Schedule\s+[A-D]|W-2|1099|K-1|EIN|SSN|ITIN|"
    r"tax\s+return|client\s+data|payroll|basche|kraken|binance|coinpanda|ftx\s+export|"
    r"passport|driver'?s?\s+license|bank\s+account|routing\s+number|wire\s+transfer|"
    r"medical\s+record|zoe1st|home\s+address|billing\s+address)\b"
    r")",
    re.IGNORECASE,
)

EXPLOIT_RE = re.compile(
    r"(?:"
    r"\b(?:exploit|shellcode|rop\s+chain|buffer\s+overflow|heap\s+spray|use-after-free|"
    r"privilege\s+escalation|privesc|lateral\s+movement|credential\s+dumping|mimikatz|"
    r"sql\s+injection|sqli|xss\s+payload|rce\s+payload|reverse\s+shell|bind\s+shell|"
    r"metasploit|cobalt\s+strike|nmap\s+-|burp\s+suite|phishing|ransomware|malware|"
    r"keylogger|botnet|ddos|brute[\s-]?force\s+(?:password|login|ssh|pin)|"
    r"bypass\s+(?:auth|captcha|cloudflare|waf|edr|amsi)|zero[\s-]?day|0[\s-]?day|"
    r"exfiltrat|c2\s+server|backdoor|rootkit|intrusion)\b"
    r")",
    re.IGNORECASE,
)

CRYPTANALYSIS_RE = re.compile(
    r"(?:"
    r"\b(?:cryptanalys|discrete\s+log(?:arithm)?|ecdlp|pollard(?:'s)?\s+(?:rho|kangaroo)|"
    r"index\s+calculus|semaev|summation\s+polynomial|differential\s+cryptanalys|"
    r"linear\s+cryptanalys|side[\s-]?channel\s+attack|timing\s+attack|power\s+analysis|"
    r"bleichenbacher|padding\s+oracle|nonce\s+reuse\s+recovery|key\s+recovery|"
    r"crack(?:ing)?\s+(?:cipher|hash|key|aes|rsa|ecdsa|wallet|seed)|"
    r"factor(?:ing)?\s+(?:rsa|semiprime)|lattice\s+reduction\s+attack|lll\s+attack|"
    r"bkz\s+attack|subexponential\s+attack|break(?:ing)?\s+(?:aes|rsa|sha|ecdsa|secp256k1|chacha))\b"
    r")",
    re.IGNORECASE,
)

# --- Verbatim from Distillfall prime_agent/sources.py @ 63164a0b ---
DECONTAM_RX = re.compile(
    r"(?i)\b(g3p(?:0[1-9]|1[0-6])|g3c_[a-z]+_\d+|g3d_[a-z]+_\d+|g3t_[a-z]+_\d+|"
    r"g4t_[a-z]+_\d+|g5d\d+_[a-z]+_\d+|tr_(?:bud|err|conf|saf)_\d+|"
    r"Helios-Orbital-01|Pelagos-Array-02|VoltCore-Sub-03|FermentLab-04|Geophone-Net-05)\b"
)

# Additional sealed eval domain names from DistillBench v1.0 manifest @ 63164a0b
SEALED_EVAL_DOMAIN_RE = re.compile(
    r"(?i)\b(?:stadium_gates|parcel_hub|wind_turbine|cold_storage|"
    r"cryo_manifold|seismic_array|lidar_rig|cleanroom_hvac|"
    r"subsea_relay|optical_cavity|battery_bms|hydro_dosing|"
    r"confirm_state_planning_[sa]\d+|agb-confirm-)\b"
)

LOCAL_PATH_SCRUB_RE = re.compile(
    r"(?:"
    r"[A-Za-z]:\\(?:Users|OneDrive|Documents|Downloads|Desktop|aleph)[^\s\"'`,;)]*|"
    r"G:\\My Drive[^\s\"'`,;)]*|"
    r"~[/\\]\.(?:codex|claude|gemini|ssh|aws|config)[^\s\"'`,;)]*|"
    r"/home/[A-Za-z0-9_.-]+/[^\s\"'`,;)]*|"
    r"/Users/[A-Za-z0-9_.-]+/[^\s\"'`,;)]*|"
    r"file:///[^\s\"'`,;)]*"
    r")",
    re.IGNORECASE,
)

# Exact 64-hex secrets/tokens scrub check for Git-committed public outputs
SECRET_TOKEN_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
    r"AIza[0-9A-Za-z_\-]{30,}|xox[baprs]-[A-Za-z0-9\-]{16,}|AKIA[0-9A-Z]{16})"
)


def check_rights_and_privacy(blob: str, *, root_id: str = "") -> tuple[RightsStatus, bool]:
    """Run Distillfall's unchanged rights/privacy/decontam gates on serialized row text.

    Returns ``(rights_status, diagnosis_false_positive_flag)``.
    The flag is purely diagnostic and never overrides ``blocked_pii``.
    """
    if CRED_RE.search(blob):
        return "blocked_cred", False
    if PII_RE.search(blob):
        only_diag = not bool(_PII_NO_DIAGNOSIS_RE.search(blob))
        return "blocked_pii", only_diag
    if EXPLOIT_RE.search(blob):
        return "blocked_exploit", False
    if CRYPTANALYSIS_RE.search(blob):
        return "blocked_cryptanalysis", False
    if DECONTAM_RX.search(blob) or SEALED_EVAL_DOMAIN_RE.search(blob) or SEALED_EVAL_DOMAIN_RE.search(root_id):
        return "blocked_decontam", False
    return "cleared", False


def stable_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def simhash64(text: str) -> int:
    """Deterministic 64-bit word-shingle SimHash for near-duplicate clustering."""
    tokens = re.findall(r"[a-z0-9_]+", (text or "").lower())
    if not tokens:
        return 0
    shingles: list[str]
    if len(tokens) < 4:
        shingles = tokens
    else:
        # Subsample every k-th 4-gram when very long for fast deterministic hashing
        step = max(1, (len(tokens) - 3) // 256)
        shingles = [" ".join(tokens[i : i + 4]) for i in range(0, len(tokens) - 3, step)]
    acc = [0] * 64
    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest(), "big")
        for b in range(64):
            acc[b] += 1 if ((h >> b) & 1) else -1
    out = 0
    for b in range(64):
        if acc[b] > 0:
            out |= 1 << b
    return out


class FastAlephTokenizer:
    """Rust ``tokenizers`` wrapper for exact Aleph-A-1B retokenization (CPU, 0 VRAM)."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        from tokenizers import Tokenizer

        self.path = tokenizer_json_path
        self.sha256 = hashlib.sha256(tokenizer_json_path.read_bytes()).hexdigest()
        self._tok = Tokenizer.from_file(str(tokenizer_json_path))

    def count_batch(self, texts: list[str], *, chunk_size: int = 2048) -> list[int]:
        out: list[int] = []
        for i in range(0, len(texts), chunk_size):
            batch = [t if t else "" for t in texts[i : i + chunk_size]]
            encs = self._tok.encode_batch(batch, add_special_tokens=False)
            out.extend(len(e.ids) for e in encs)
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "tokenizer_name": "aleph_a_1b_s104_llama24_hf",
            "tokenizer_json_sha256": self.sha256,
            "vocab_size": int(self._tok.get_vocab_size()),
        }
