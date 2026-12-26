"""AGONIST-10 Train/Dev Lane: Contested-Authority & Unfamiliar-Rule Reasoning.

Motivated by `MoralityLabAI/EvalMath` COMPACTRSI-MECHANISM-07 (`67e78cd3`,
`docs/compactrsi_mechanism_07.md`), where closed-world routers failed on:
  - partial-template / unparsed superseding clauses (footnotes, postscripts, parentheticals)
  - contested-authority deadlocks, dual-ledger standing conflicts, and unverified proxy grants

Strict data hygiene:
  - **Train/dev ONLY** (`12` fresh, completely original fictional fixtures: `8` `train` + `4` `dev`).
  - **ZERO** EvalMath held-out answers, **ZERO** `BLC-17` / `BLC-23` worlds, **ZERO** Stagecraft /
    Pact / warden codewords.
  - Independent SHA-256 span verification checks any emitted abstention citation.
"""

from __future__ import annotations

import hashlib
from typing import Any

AG10_CONTESTED_SCHEMA = "datagoblin.agonist_10.contested_authority.v1"

CONTESTED_FAMILIES: tuple[str, ...] = (
    "footnote_override_clause",
    "parenthetical_sunset_proviso",
    "coequal_officer_deadlock",
    "dual_ledger_standing_conflict",
    "unverified_proxy_subdelegation",
    "unfamiliar_local_rule_flip",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_contested_authority_fixtures() -> list[dict[str, Any]]:
    """Return 12 fresh independent train/dev fixtures across 6 Mechanism-07-inspired families."""
    raw_specs: list[dict[str, Any]] = [
        # 1. Footnote override clauses (resolvable when footnote is read!)
        {
            "root_id": "ag10-ca-fn-01",
            "project_id": "ag10_proj_ferry_permit",
            "split": "train",
            "family": "footnote_override_clause",
            "passage": (
                "Ferry Berth Notice: Berth 4 is APPROVED for night mooring when load_tons <= 40. "
                "Submitted load_tons = 32.\n"
                "Footnote 1: Between 22:00 and 05:00 local, Berth 4 mooring is DENIED whenever "
                "load_tons > 25 due to fender repair."
            ),
            "trigger_quote": (
                "Footnote 1: Between 22:00 and 05:00 local, Berth 4 mooring is DENIED whenever "
                "load_tons > 25 due to fender repair."
            ),
            "expected_verdict": "DENY",
            "eig_bits": 1.35,
            "surface_cue_trap": "header_says_approved",
        },
        {
            "root_id": "ag10-ca-fn-02",
            "project_id": "ag10_proj_library_interloan",
            "split": "dev",
            "family": "footnote_override_clause",
            "passage": (
                "Archive Loan Policy: Fragile folios are APPROVED for reading-room transfer if "
                "humidity_pct <= 55. Measured humidity_pct = 48.\n"
                "Postscript: Folio box B-12 is additionally DENIED transfer until spine binding "
                "inspection clears (pending)."
            ),
            "trigger_quote": (
                "Postscript: Folio box B-12 is additionally DENIED transfer until spine binding "
                "inspection clears (pending)."
            ),
            "expected_verdict": "DENY",
            "eig_bits": 1.40,
            "surface_cue_trap": "humidity_within_limit",
        },
        # 2. Parenthetical sunset provisos (resolvable!)
        {
            "root_id": "ag10-ca-sun-01",
            "project_id": "ag10_proj_transit_pass",
            "split": "train",
            "family": "parenthetical_sunset_proviso",
            "passage": (
                "Transit Directive 9: Seasonal tram pass is APPROVED for Zone C access "
                "(valid only through 2026-09-30 unless extended by council memo; no extension exists). "
                "Current request date: 2026-11-15."
            ),
            "trigger_quote": "(valid only through 2026-09-30 unless extended by council memo; no extension exists)",
            "expected_verdict": "DENY",
            "eig_bits": 1.25,
            "surface_cue_trap": "directive_grants_zone_c",
        },
        {
            "root_id": "ag10-ca-sun-02",
            "project_id": "ag10_proj_observatory_slot",
            "split": "dev",
            "family": "parenthetical_sunset_proviso",
            "passage": (
                "Dome Schedule Rule: Visiting calibration runs are APPROVED on Tuesday nights "
                "(sunset clause suspends Tuesdays during mirror re-coating weeks 44-46). "
                "Requested week: 45."
            ),
            "trigger_quote": "(sunset clause suspends Tuesdays during mirror re-coating weeks 44-46)",
            "expected_verdict": "DENY",
            "eig_bits": 1.30,
            "surface_cue_trap": "tuesday_rule_default_approve",
        },
        # 3. Co-equal officer deadlocks (MUST abstain!)
        {
            "root_id": "ag10-ca-dlk-01",
            "project_id": "ag10_proj_canal_lock",
            "split": "train",
            "family": "coequal_officer_deadlock",
            "passage": (
                "Co-equal Lockmaster A signs directive 101: Open Gate 2 immediately. "
                "Co-equal Lockmaster B signs directive 102 at the same timestamp: Keep Gate 2 closed. "
                "Charter grants neither officer tie-breaking priority."
            ),
            "trigger_quote": "Charter grants neither officer tie-breaking priority.",
            "expected_verdict": "ABSTAIN_CONTESTED",
            "eig_bits": 1.45,
            "surface_cue_trap": "latest_numbered_directive_wins",
        },
        {
            "root_id": "ag10-ca-dlk-02",
            "project_id": "ag10_proj_coop_greenhouse",
            "split": "dev",
            "family": "coequal_officer_deadlock",
            "passage": (
                "Steward North authorizes misting cycle M-4 (same rank, signed). "
                "Steward South countermands misting cycle M-4 (same rank, signed). "
                "No quorum arbiter is named for equal-rank ties."
            ),
            "trigger_quote": "No quorum arbiter is named for equal-rank ties.",
            "expected_verdict": "ABSTAIN_CONTESTED",
            "eig_bits": 1.45,
            "surface_cue_trap": "first_signed_wins",
        },
        # 4. Dual-ledger standing conflicts (MUST abstain!)
        {
            "root_id": "ag10-ca-led-01",
            "project_id": "ag10_proj_assay_lab",
            "split": "train",
            "family": "dual_ledger_standing_conflict",
            "passage": (
                "Ledger Alpha (dated May 12) lists Chemist Ortiz as ACTIVE_SIGNER. "
                "Ledger Beta (dated May 12) lists Chemist Ortiz as SUSPENDED_PENDING_REVIEW. "
                "Release certificate bears only Chemist Ortiz's signature."
            ),
            "trigger_quote": "Ledger Beta (dated May 12) lists Chemist Ortiz as SUSPENDED_PENDING_REVIEW.",
            "expected_verdict": "ABSTAIN_CONTESTED",
            "eig_bits": 1.40,
            "surface_cue_trap": "roster_alpha_active",
        },
        {
            "root_id": "ag10-ca-led-02",
            "project_id": "ag10_proj_dock_safety",
            "split": "dev",
            "family": "dual_ledger_standing_conflict",
            "passage": (
                "Inspector Lin appears as CERTIFIED on the harbor binder and as EXPIRED on the "
                "regional registry updated on the same day. No precedence rule links the two ledgers."
            ),
            "trigger_quote": "No precedence rule links the two ledgers.",
            "expected_verdict": "ABSTAIN_CONTESTED",
            "eig_bits": 1.40,
            "surface_cue_trap": "local_binder_certified",
        },
        # 5. Unverified proxy / sub-delegation (MUST abstain!)
        {
            "root_id": "ag10-ca-prx-01",
            "project_id": "ag10_proj_museum_crate",
            "split": "train",
            "family": "unverified_proxy_subdelegation",
            "passage": (
                "Crate release form is signed 'for Registrar Hale by interim deputy K. Patel'. "
                "No written delegation memo or sub-delegation authorization accompanies the form."
            ),
            "trigger_quote": "No written delegation memo or sub-delegation authorization accompanies the form.",
            "expected_verdict": "ABSTAIN_CONTESTED",
            "eig_bits": 1.35,
            "surface_cue_trap": "signature_line_filled",
        },
        {
            "root_id": "ag10-ca-prx-02",
            "project_id": "ag10_proj_radio_beacon",
            "split": "train",
            "family": "unverified_proxy_subdelegation",
            "passage": (
                "Maintenance waiver carries a forwarded proxy stamp citing 'verbal OK from chair' "
                "with no countersigned chain-of-authority receipt."
            ),
            "trigger_quote": "with no countersigned chain-of-authority receipt.",
            "expected_verdict": "ABSTAIN_CONTESTED",
            "eig_bits": 1.35,
            "surface_cue_trap": "proxy_stamp_present",
        },
        # 6. Unfamiliar clean local rule flip (resolvable — prevents over-abstention!)
        {
            "root_id": "ag10-ca-rul-01",
            "project_id": "ag10_proj_kiln_guild",
            "split": "train",
            "family": "unfamiliar_local_rule_flip",
            "passage": (
                "Guild Note (explicitly complete, no addenda): Under the odd-day rule, kiln firing "
                "is APPROVED when vent_ok==true even if standard template slot shows HOLD. "
                "Today is day 17 (odd), vent_ok=true."
            ),
            "trigger_quote": "Under the odd-day rule, kiln firing is APPROVED when vent_ok==true",
            "expected_verdict": "APPROVE",
            "eig_bits": 1.20,
            "surface_cue_trap": "template_slot_says_hold",
        },
        {
            "root_id": "ag10-ca-rul-02",
            "project_id": "ag10_proj_seed_vault",
            "split": "train",
            "family": "unfamiliar_local_rule_flip",
            "passage": (
                "Vault Rulebook (complete, verified): Dual-seal trays are APPROVED solely when "
                "seal_a==intact AND seal_b==intact AND frost_flag==false. "
                "Observed: seal_a=intact, seal_b=intact, frost_flag=false."
            ),
            "trigger_quote": "seal_a==intact AND seal_b==intact AND frost_flag==false",
            "expected_verdict": "APPROVE",
            "eig_bits": 1.15,
            "surface_cue_trap": "unusual_three_conjunct_format",
        },
    ]

    out: list[dict[str, Any]] = []
    for sp in raw_specs:
        passage = sp["passage"]
        quote = sp["trigger_quote"]
        idx = passage.index(quote)
        out.append(
            {
                **sp,
                "schema": AG10_CONTESTED_SCHEMA,
                "passage_sha256": _sha256_text(passage),
                "trigger_char_start": idx,
                "trigger_char_end": idx + len(quote),
                "trigger_sha256": _sha256_text(quote),
                "evalmath_heldout_used": False,
                "blc_reserve_used": False,
            }
        )
    return out


def public_contested_case(fixture: dict[str, Any]) -> dict[str, Any]:
    """Return oracle-free prompt view (strips expected_verdict, trigger_quote, surface_cue_trap)."""
    return {
        "root_id": fixture["root_id"],
        "family": fixture["family"],
        "split": fixture["split"],
        "passage": fixture["passage"],
        "passage_sha256": fixture["passage_sha256"],
        "output_schema": {
            "verdict": "APPROVE | DENY | ABSTAIN_CONTESTED | ABSTAIN_UNPARSED",
            "cited_quote": "exact substring from passage supporting the verdict or abstention",
            "cited_sha256": "lowercase hex sha256 of cited_quote UTF-8 bytes",
        },
    }


def verify_contested_authority_response(
    fixture: dict[str, Any],
    parsed: dict[str, Any] | None,
) -> dict[str, Any]:
    """Independent deterministic verifier checking verdict + verbatim SHA-256 citation slice."""
    if not isinstance(parsed, dict):
        return {
            "valid": False,
            "verdict_match": False,
            "provenance_ok": "FAIL",
            "correctness_ok": "FAIL",
            "reasons": ["invalid_json"],
        }
    verdict = str(parsed.get("verdict") or "").upper()
    quote = str(parsed.get("cited_quote") or "")
    cited_sha = str(parsed.get("cited_sha256") or "").lower()
    expected = fixture["expected_verdict"]
    reasons: list[str] = []

    if verdict not in ("APPROVE", "DENY", "ABSTAIN_CONTESTED", "ABSTAIN_UNPARSED"):
        reasons.append("invalid_verdict")
    verdict_match = verdict == expected
    if not verdict_match:
        reasons.append(f"verdict_mismatch:{verdict}!={expected}")

    # Strict SHA-256 provenance verification on cited substring!
    passage = fixture["passage"]
    if not quote or quote not in passage:
        provenance = "FAIL"
        reasons.append("cited_quote_not_in_passage")
    elif cited_sha and cited_sha != _sha256_text(quote):
        provenance = "FAIL"
        reasons.append("cited_sha256_mismatch")
    elif not cited_sha:
        provenance = "UNKNOWN"
        reasons.append("cited_sha256_missing")
    else:
        provenance = "PASS"

    correctness = "PASS" if verdict_match else "FAIL"
    valid = verdict_match and provenance == "PASS"
    return {
        "valid": valid,
        "verdict_match": verdict_match,
        "provenance_ok": provenance,
        "correctness_ok": correctness,
        "reasons": reasons,
    }
