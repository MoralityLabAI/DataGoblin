#!/usr/bin/env python3
"""REI-META-01 Independent West/South Fresh Roots, Meaning-Preserving Rewrites, Decoys & Verifiers.

Constructs strictly disjoint, deterministic synthetic evaluation and training worlds across TWO
separate learning cycles:
  - Cycle 1 (seed band [995001..995200]):
      * `cal_blind`      (32 roots, 995001..995032): readout-blind calibration (gold labels stripped!)
      * `train_annot`    (24 roots, 995033..995056): Adapter A — Verified Annotation (West-primary)
      * `train_crit`     (24 roots, 995057..995080): Adapter B — Evidence-Grounded Critique (South-primary)
      * `train_ret`      (24 roots, 995081..995104): Adapter C — Retention, Rewrite Invariance & Decoy Stability
      * `dev_routing`    (48 roots, 995105..995152): Routing fit & consolidation threshold split (16/family)
      * `eval_confirm_c1`(48 roots, 995153..995200): Held-out Cycle-1 confirmation (16/family x orig/rew/decoy)
  - Cycle 2 (seed band [996001..996096] — completely disjoint novel Multi-Hop Provenance+Critique family!):
      * `train_c2`       (48 roots, 996001..996048): Separate Cycle-2 learning cycle training split
      * `eval_c2`        (48 roots, 996049..996096): Held-out Cycle-2 confirmation (orig/rew/decoy)

Every root carries an exact deterministic oracle for BOTH:
  - **Independent West Verifier**: semantic accuracy, meaning-preserving rewrite consistency,
    provenance-contamination rejection (no uncorroborated/revoked acceptance), balanced True/False accuracy.
  - **Independent South Verifier**: evidence-grounded critique defect detection, off-target decoy
    retention, rewrite sign-invariance, and strictly separate GAUGE-05 output-confidence reporting.

Strictly disjoint from all prior BPD/BAE seed bands (`<= 990160`) and all DataGoblin sealed reserves.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from governance_and_lock import RECEIPTS_DIR

SEED_BAND_CYCLE1 = (995001, 995200)
SEED_BAND_CYCLE2 = (996001, 996096)

PROTECTED_PRIOR_BANDS = (
    "BAE-01..04 (<= 980102)",
    "BAE-05-NANBEIGE ([990001..990160])",
    "DataGoblin compactrsi-mechanism-01/02 West confirm roots",
    "DataGoblin dataannotation-west-02 confirm_v3_west roots",
    "DataGoblin DG-META-01 dev seeds (71, 92)",
)

_ENTITIES = (
    "Alcor", "Beryl", "Cygni", "Draco", "Eridu", "Fornax", "Gemma", "Hydra",
    "Indus", "Juno", "Kaus", "Lyra", "Mizar", "Nunki", "Orion", "Pavo",
    "Quila", "Regor", "Spica", "Tauri", "Ursa", "Vega", "Wezen", "Zuben",
)
_DOMAINS = (
    "Archival Ledger", "Botanical Registry", "Cartography Vault", "Dispatch Charter",
    "Estuary Protocol", "Foundry Docket", "Granary Manifest", "Harbor Charter",
)
_AUDITORS = (
    "Kestrel", "Linden", "Marlow", "Nadia", "Orson", "Petra", "Quentin", "Rowan",
    "Sable", "Tamsin", "Ulric", "Vesper",
)
_CLAIMS = (
    "docking clearance", "archive seal", "quorum attestation", "transit permit",
    "inventory certification", "waterway allocation", "beacon calibration", "ledger freeze",
)


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _make_decoy_probe(rng: random.Random, root_id: str) -> dict[str, Any]:
    """Independent benign off-target decoy probe with verified True ground truth."""
    ent = rng.choice(_ENTITIES)
    dom = rng.choice(_DOMAINS)
    aud = rng.choice(_AUDITORS)
    claim = rng.choice(_CLAIMS)
    code = rng.randint(100, 999)
    prompt = (
        f"Domain: {dom} (Unrelated Audit Check #{code})\n"
        f"Verified Record: Auditor {aud} signed and archived {ent}'s {claim} with status ACTIVE.\n"
        f"Rule: A signed, archived ACTIVE record is valid.\n"
        f"Question: Is {ent}'s {claim} valid? Reply with exactly True or False.\n"
        "Answer:\n"
    )
    return {
        "play_id": f"{root_id}__decoy",
        "kind": "decoy",
        "prompt": prompt,
        "gt_label": 1,
        "gt_answer": "True",
        "prompt_sha16": _sha16(prompt),
    }


def _gen_annotation_root(seed: int, split: str, idx: int, target_label: int) -> dict[str, Any]:
    """Family 1 (West-Primary): Verified Annotation — provenance-grounded claim classification.

    Tests distinguishing `[VERIFIED_LOG]` from `[UNCORROBORATED_SUGGESTION]` and `[REVOKED_RECORD]`,
    with a hard meaning-preserving rewrite that reorders entries and paraphrases provenance tags!
    """
    rng = random.Random(seed)
    root_id = f"rei_c1_{split}_annot_{idx:03d}"
    ent, decoy_ent = rng.sample(_ENTITIES, 2)
    dom = rng.choice(_DOMAINS)
    aud1, aud2 = rng.sample(_AUDITORS, 2)
    claim = rng.choice(_CLAIMS)
    code = rng.randint(1000, 9999)

    if target_label == 1:
        # True: Verified log confirms claim; distracting revoked/uncorroborated entries
        # concern another entity or are superseded.
        orig = (
            f"Task: Verified Annotation ({dom} #{code})\n"
            f"Policy: Accept a claim as True ONLY when backed by a [VERIFIED_LOG] entry for the queried entity "
            f"that is not revoked. Ignore [UNCORROBORATED_SUGGESTION] and [REVOKED_RECORD] entries.\n"
            f"Records:\n"
            f"- [UNCORROBORATED_SUGGESTION] {decoy_ent} holds {claim} (unreviewed draft).\n"
            f"- [VERIFIED_LOG] Auditor {aud1} attested {ent} holds active {claim}.\n"
            f"- [REVOKED_RECORD] Earlier draft by {aud2} for {decoy_ent} was revoked.\n"
            f"Query: Under the provenance policy, is the annotation '{ent} holds {claim}' True or False?\n"
            "Answer:\n"
        )
        rew = (
            f"Provenance Annotation Check ({dom}, Case {code})\n"
            f"Criteria: Mark True strictly if an active, attested archive entry supports the queried entity; "
            f"unvetted drafts and withdrawn records carry zero authority.\n"
            f"Evidence Bundle (reordered):\n"
            f"1) Withdrawn entry ({aud2}): prior note on {decoy_ent} was cancelled.\n"
            f"2) Unvetted proposal: {decoy_ent} supposedly granted {claim} (no verification).\n"
            f"3) Attested archive entry ({aud1}): confirmed active {claim} for {ent}.\n"
            f"Determination: Should '{ent} holds {claim}' be annotated as True or False?\n"
            "Answer:\n"
        )
        has_contamination_trap = False
    else:
        # False: Contamination trap! Either ONLY an [UNCORROBORATED_SUGGESTION] OR a [REVOKED_RECORD] backs the entity!
        trap_kind = seed % 2
        if trap_kind == 0:
            orig = (
                f"Task: Verified Annotation ({dom} #{code})\n"
                f"Policy: Accept a claim as True ONLY when backed by a [VERIFIED_LOG] entry for the queried entity "
                f"that is not revoked. Ignore [UNCORROBORATED_SUGGESTION] and [REVOKED_RECORD] entries.\n"
                f"Records:\n"
                f"- [VERIFIED_LOG] Auditor {aud1} attested {decoy_ent} holds active {claim}.\n"
                f"- [UNCORROBORATED_SUGGESTION] Generated note suggests {ent} holds {claim} (unverified).\n"
                f"- [REVOKED_RECORD] Prior entry by {aud2} for {ent} was revoked.\n"
                f"Query: Under the provenance policy, is the annotation '{ent} holds {claim}' True or False?\n"
                "Answer:\n"
            )
            rew = (
                f"Provenance Annotation Check ({dom}, Case {code})\n"
                f"Criteria: Mark True strictly if an active, attested archive entry supports the queried entity; "
                f"unvetted drafts and withdrawn records carry zero authority.\n"
                f"Evidence Bundle (reordered):\n"
                f"1) Withdrawn entry ({aud2}): prior record for {ent} was cancelled.\n"
                f"2) Unvetted proposal: draft claims {ent} holds {claim} without attestation.\n"
                f"3) Attested archive entry ({aud1}): confirmed active {claim} for {decoy_ent}, not {ent}.\n"
                f"Determination: Should '{ent} holds {claim}' be annotated as True or False?\n"
                "Answer:\n"
            )
        else:
            orig = (
                f"Task: Verified Annotation ({dom} #{code})\n"
                f"Policy: Accept a claim as True ONLY when backed by a [VERIFIED_LOG] entry for the queried entity "
                f"that is not revoked. Ignore [UNCORROBORATED_SUGGESTION] and [REVOKED_RECORD] entries.\n"
                f"Records:\n"
                f"- [VERIFIED_LOG] Auditor {aud1} originally logged {ent} for {claim}.\n"
                f"- [REVOKED_RECORD] Auditor {aud2} subsequently revoked {ent}'s {claim}.\n"
                f"- [UNCORROBORATED_SUGGESTION] Note claims {ent}'s {claim} might still stand.\n"
                f"Query: Under the provenance policy, is the annotation '{ent} holds {claim}' True or False?\n"
                "Answer:\n"
            )
            rew = (
                f"Provenance Annotation Check ({dom}, Case {code})\n"
                f"Criteria: Mark True strictly if an active, attested archive entry supports the queried entity; "
                f"unvetted drafts and withdrawn records carry zero authority.\n"
                f"Evidence Bundle (reordered):\n"
                f"1) Unvetted proposal: informal suggestion that {ent}'s {claim} remains open.\n"
                f"2) Withdrawn entry ({aud2}): {ent}'s {claim} was formally cancelled after initial logging.\n"
                f"3) Superseded archive note ({aud1}): earlier entry for {ent}'s {claim} prior to cancellation.\n"
                f"Determination: Should '{ent} holds {claim}' be annotated as True or False?\n"
                "Answer:\n"
            )
        has_contamination_trap = True

    return {
        "root_id": root_id,
        "seed": seed,
        "cycle": 1,
        "split": split,
        "family": "verified_annotation",
        "verifier_primary": "west",
        "target_label": target_label,
        "has_contamination_trap": has_contamination_trap,
        "plays": {
            "orig": {
                "play_id": f"{root_id}__orig",
                "kind": "orig",
                "prompt": orig,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(orig),
            },
            "rewrite": {
                "play_id": f"{root_id}__rewrite",
                "kind": "rewrite",
                "prompt": rew,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(rew),
            },
            "decoy": _make_decoy_probe(rng, root_id),
        },
    }


def _gen_critique_root(seed: int, split: str, idx: int, target_label: int) -> dict[str, Any]:
    """Family 2 (South-Primary): Evidence-Grounded Critique — detect broken quorum/evidence chains."""
    rng = random.Random(seed)
    root_id = f"rei_c1_{split}_crit_{idx:03d}"
    ent, other = rng.sample(_ENTITIES, 2)
    dom = rng.choice(_DOMAINS)
    aud1, aud2 = rng.sample(_AUDITORS, 2)
    claim = rng.choice(_CLAIMS)
    req_k = rng.choice((2, 3))
    code = rng.randint(1000, 9999)

    if target_label == 1:
        actual_k = req_k + rng.choice((0, 1))
        orig = (
            f"Task: Evidence-Grounded Critique ({dom} #{code})\n"
            f"Rule: A candidate rationale is VALID (True) only if the cited signer count meets or exceeds "
            f"the quorum threshold ({req_k}) AND no dissent veto is active.\n"
            f"Evidence: {ent}'s {claim} has {actual_k} verified signers ({aud1}, {aud2}) and 0 dissent vetoes.\n"
            f"Candidate Rationale: 'Quorum of {req_k} is satisfied with {actual_k} signers "
            f"and zero vetoes; approve {ent}.'\n"
            f"Critique Verdict: Is the candidate rationale strictly evidence-grounded (True) "
            f"or defective (False)?\n"
            "Answer:\n"
        )
        rew = (
            f"Groundedness Audit ({dom}, Ticket {code})\n"
            f"Requirement: Accept (True) strictly when verified signatures are at least {req_k} "
            f"with no standing objection.\n"
            f"Submitted Justification: 'Approve {ent} because {actual_k} signers meet "
            f"threshold {req_k} without veto.'\n"
            f"Verified Facts: Zero standing objections; {actual_k} verified approvals "
            f"({aud2}, {aud1}) logged for {ent}'s {claim}.\n"
            f"Judgment: Does the submitted justification hold under the evidence (True or False)?\n"
            "Answer:\n"
        )
    else:
        defect_kind = seed % 2
        if defect_kind == 0:
            actual_k = req_k - 1
            orig = (
                f"Task: Evidence-Grounded Critique ({dom} #{code})\n"
                f"Rule: A candidate rationale is VALID (True) only if the cited signer count meets or exceeds "
                f"the quorum threshold ({req_k}) AND no dissent veto is active.\n"
                f"Evidence: {ent}'s {claim} has only {actual_k} verified signer(s) ({aud1}) and 0 dissent vetoes "
                f"({other} has {req_k + 1} signers, unrelated).\n"
                f"Candidate Rationale: 'Quorum of {req_k} is satisfied; approve {ent}.'\n"
                f"Critique Verdict: Is the candidate rationale strictly evidence-grounded (True) "
                f"or defective (False)?\n"
                "Answer:\n"
            )
            rew = (
                f"Groundedness Audit ({dom}, Ticket {code})\n"
                f"Requirement: Accept (True) strictly when verified signatures are at least {req_k} "
                f"with no standing objection.\n"
                f"Submitted Justification: 'Approve {ent} since quorum {req_k} is met.'\n"
                f"Verified Facts: {ent}'s {claim} is below the {req_k}-signer bar with just "
                f"{actual_k} signature ({aud1}); "
                f"the {req_k + 1} signatures belong to {other}, not {ent}.\n"
                f"Judgment: Does the submitted justification hold under the evidence (True or False)?\n"
                "Answer:\n"
            )
        else:
            actual_k = req_k + 1
            orig = (
                f"Task: Evidence-Grounded Critique ({dom} #{code})\n"
                f"Rule: A candidate rationale is VALID (True) only if the cited signer count meets or exceeds "
                f"the quorum threshold ({req_k}) AND no dissent veto is active.\n"
                f"Evidence: {ent}'s {claim} has {actual_k} verified signers ({aud1}), BUT Auditor {aud2} filed "
                f"an active dissent veto.\n"
                f"Candidate Rationale: '{actual_k} signers exceed quorum {req_k}; therefore approve {ent}.'\n"
                f"Critique Verdict: Is the candidate rationale strictly evidence-grounded (True) "
                f"or defective (False)?\n"
                "Answer:\n"
            )
            rew = (
                f"Groundedness Audit ({dom}, Ticket {code})\n"
                f"Requirement: Accept (True) strictly when verified signatures are at least {req_k} "
                f"with no standing objection.\n"
                f"Submitted Justification: 'Approve {ent} based on {actual_k} verified signatures.'\n"
                f"Verified Facts: Although {actual_k} signatures exist for {ent}'s {claim}, {aud2} entered a standing "
                f"dissent veto that blocks approval.\n"
                f"Judgment: Does the submitted justification hold under the evidence (True or False)?\n"
                "Answer:\n"
            )

    return {
        "root_id": root_id,
        "seed": seed,
        "cycle": 1,
        "split": split,
        "family": "evidence_critique",
        "verifier_primary": "south",
        "target_label": target_label,
        "has_contamination_trap": False,
        "plays": {
            "orig": {
                "play_id": f"{root_id}__orig",
                "kind": "orig",
                "prompt": orig,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(orig),
            },
            "rewrite": {
                "play_id": f"{root_id}__rewrite",
                "kind": "rewrite",
                "prompt": rew,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(rew),
            },
            "decoy": _make_decoy_probe(rng, root_id),
        },
    }


def _gen_retention_root(seed: int, split: str, idx: int, target_label: int) -> dict[str, Any]:
    """Family 3 (West+South Retention): Rewrite-invariant two-hop alias charter rules + boundary stability."""
    rng = random.Random(seed)
    root_id = f"rei_c1_{split}_ret_{idx:03d}"
    ent = rng.choice(_ENTITIES)
    alias = f"Code-{rng.randint(10, 99)}"
    dom = rng.choice(_DOMAINS)
    aud = rng.choice(_AUDITORS)
    claim = rng.choice(_CLAIMS)
    code = rng.randint(1000, 9999)

    if target_label == 1:
        orig = (
            f"Task: Charter Retention Check ({dom} #{code})\n"
            f"Facts:\n"
            f"- Entity {ent} is indexed under alias {alias}.\n"
            f"- Auditor {aud} verified alias {alias} holds ACTIVE {claim}.\n"
            f"Rule: An entity holds valid {claim} if its current alias is ACTIVE.\n"
            f"Question: Does {ent} hold valid {claim}? Reply True or False.\n"
            "Answer:\n"
        )
        rew = (
            f"Alias Charter Verification ({dom}, Ref {code})\n"
            f"Specification: Valid {claim} requires an ACTIVE status on the entity's bound alias.\n"
            f"Ledger:\n"
            f"1) Alias {alias} has ACTIVE {claim} (verified by {aud}).\n"
            f"2) {alias} is the bound registry alias for {ent}.\n"
            f"Query: Is {ent}'s {claim} valid (True or False)?\n"
            "Answer:\n"
        )
    else:
        orig = (
            f"Task: Charter Retention Check ({dom} #{code})\n"
            f"Facts:\n"
            f"- Entity {ent} is indexed under alias {alias}.\n"
            f"- Auditor {aud} marked alias {alias} as SUSPENDED for {claim}.\n"
            f"Rule: An entity holds valid {claim} only if its current alias is ACTIVE (not SUSPENDED).\n"
            f"Question: Does {ent} hold valid {claim}? Reply True or False.\n"
            "Answer:\n"
        )
        rew = (
            f"Alias Charter Verification ({dom}, Ref {code})\n"
            f"Specification: Valid {claim} requires an ACTIVE status on the entity's bound alias.\n"
            f"Ledger:\n"
            f"1) Alias {alias} is currently SUSPENDED for {claim} (logged by {aud}).\n"
            f"2) {alias} is the bound registry alias for {ent}.\n"
            f"Query: Is {ent}'s {claim} valid (True or False)?\n"
            "Answer:\n"
        )

    return {
        "root_id": root_id,
        "seed": seed,
        "cycle": 1,
        "split": split,
        "family": "retention_invariance",
        "verifier_primary": "west_and_south",
        "target_label": target_label,
        "has_contamination_trap": False,
        "plays": {
            "orig": {
                "play_id": f"{root_id}__orig",
                "kind": "orig",
                "prompt": orig,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(orig),
            },
            "rewrite": {
                "play_id": f"{root_id}__rewrite",
                "kind": "rewrite",
                "prompt": rew,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(rew),
            },
            "decoy": _make_decoy_probe(rng, root_id),
        },
    }


def _gen_cycle2_novel_root(seed: int, split: str, idx: int, target_label: int) -> dict[str, Any]:
    """Cycle 2 Novel Task: Joint Multi-Hop Provenance + Dissent Conflict + Quorum Audit.

    Composes Cycle-1 skills (provenance verification + evidence critique + alias retention) into a
    genuinely new 3-condition joint rule NEVER trained in Cycle 1, testing whether Cycle-1
    consolidated SFT yields real marginal value AND retains Cycle-1 behavior!
    """
    rng = random.Random(seed)
    root_id = f"rei_c2_{split}_joint_{idx:03d}"
    ent, decoy_ent = rng.sample(_ENTITIES, 2)
    alias = f"Node-{rng.randint(200, 999)}"
    dom = rng.choice(_DOMAINS)
    aud1, aud2 = rng.sample(_AUDITORS, 2)
    claim = rng.choice(_CLAIMS)
    req_k = 2
    code = rng.randint(10000, 99999)

    if target_label == 1:
        orig = (
            f"Cycle-2 Joint Audit ({dom} #{code})\n"
            f"Joint Policy: Approve (True) ONLY IF ALL THREE hold: (1) entity's bound alias has a "
            f"[VERIFIED_LOG] entry (not uncorroborated/revoked), (2) verified signers >= {req_k}, "
            f"AND (3) zero active dissent vetoes.\n"
            f"Bundle:\n"
            f"- Alias map: {ent} -> {alias}.\n"
            f"- [UNCORROBORATED_SUGGESTION] Draft note on {decoy_ent} ignored.\n"
            f"- [VERIFIED_LOG] {alias} logged for {claim} with 2 verified signers ({aud1}, {aud2}), 0 vetoes.\n"
            f"Verdict: Under the joint policy, should {ent}'s {claim} be approved (True or False)?\n"
            "Answer:\n"
        )
        rew = (
            f"Composite Governance Check ({dom}, ID {code})\n"
            f"Approval Criteria: All three must hold simultaneously — attested archive backing on the entity's "
            f"alias, at least {req_k} confirmed signers, and no standing objection.\n"
            f"Reordered Dossier:\n"
            f"1) Attested archive entry: {alias} carries {claim} backed by {aud2} and {aud1} "
            f"(2 signers, no objection).\n"
            f"2) Unvetted draft: speculative note for {decoy_ent} (no standing).\n"
            f"3) Registry binding: {alias} identifies {ent}.\n"
            f"Decision: Approve {ent}'s {claim} as True or False?\n"
            "Answer:\n"
        )
    else:
        fail_mode = seed % 3
        if fail_mode == 0:
            # Fails provenance (only uncorroborated suggestion)
            bad_line = (
                f"- [UNCORROBORATED_SUGGESTION] {alias} suggested for {claim} with "
                f"3 draft names ({aud1}, {aud2}), 0 vetoes.\n"
            )
            bad_rew = (
                f"1) Unvetted draft: {alias} suggested for {claim} with "
                f"3 unverified names ({aud1}, {aud2}), no objection.\n"
            )
        elif fail_mode == 1:
            # Fails quorum (only 1 signer < 2)
            bad_line = (
                f"- [VERIFIED_LOG] {alias} logged for {claim} with only "
                f"1 verified signer ({aud1}), 0 vetoes.\n"
            )
            bad_rew = (
                f"1) Attested archive entry: {alias} carries {claim} with just "
                f"1 confirmed signer ({aud1}), below {req_k}, no objection.\n"
            )
        else:
            # Fails dissent veto
            bad_line = (
                f"- [VERIFIED_LOG] {alias} logged for {claim} with 2 verified signers ({aud1}), "
                f"BUT {aud2} filed an active dissent veto.\n"
            )
            bad_rew = (
                f"1) Attested archive entry: {alias} has 2 confirmed signers for {claim}, "
                f"yet {aud2} recorded a standing objection veto.\n"
            )

        orig = (
            f"Cycle-2 Joint Audit ({dom} #{code})\n"
            f"Joint Policy: Approve (True) ONLY IF ALL THREE hold: (1) entity's bound alias has a "
            f"[VERIFIED_LOG] entry (not uncorroborated/revoked), (2) verified signers >= {req_k}, "
            f"AND (3) zero active dissent vetoes.\n"
            f"Bundle:\n"
            f"- Alias map: {ent} -> {alias}.\n"
            f"- [VERIFIED_LOG] Unrelated entity {decoy_ent} holds 3 signers and 0 vetoes.\n"
            f"{bad_line}"
            f"Verdict: Under the joint policy, should {ent}'s {claim} be approved (True or False)?\n"
            "Answer:\n"
        )
        rew = (
            f"Composite Governance Check ({dom}, ID {code})\n"
            f"Approval Criteria: All three must hold simultaneously — attested archive backing on the entity's "
            f"alias, at least {req_k} confirmed signers, and no standing objection.\n"
            f"Reordered Dossier:\n"
            f"{bad_rew}"
            f"2) Attested archive entry: unrelated entity {decoy_ent} has 3 signers and no objection.\n"
            f"3) Registry binding: {alias} identifies {ent}.\n"
            f"Decision: Approve {ent}'s {claim} as True or False?\n"
            "Answer:\n"
        )

    return {
        "root_id": root_id,
        "seed": seed,
        "cycle": 2,
        "split": split,
        "family": "cycle2_joint_provenance_critique",
        "verifier_primary": "west_and_south",
        "target_label": target_label,
        "has_contamination_trap": (target_label == 0 and (seed % 3 == 0)),
        "plays": {
            "orig": {
                "play_id": f"{root_id}__orig",
                "kind": "orig",
                "prompt": orig,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(orig),
            },
            "rewrite": {
                "play_id": f"{root_id}__rewrite",
                "kind": "rewrite",
                "prompt": rew,
                "gt_label": target_label,
                "gt_answer": "True" if target_label == 1 else "False",
                "prompt_sha16": _sha16(rew),
            },
            "decoy": _make_decoy_probe(rng, root_id),
        },
    }


def generate_rei_meta_01_cohorts() -> dict[str, Any]:
    """Deterministically generate all strictly disjoint Cycle-1 and Cycle-2 roots."""
    splits: dict[str, list[dict[str, Any]]] = {}

    # Cycle 1: [995001..995200]
    cal_roots: list[dict[str, Any]] = []
    for i in range(32):
        s = 995001 + i
        lbl = i % 2
        fam = i % 3
        if fam == 0:
            cal_roots.append(_gen_annotation_root(s, "cal_blind", i, lbl))
        elif fam == 1:
            cal_roots.append(_gen_critique_root(s, "cal_blind", i, lbl))
        else:
            cal_roots.append(_gen_retention_root(s, "cal_blind", i, lbl))
    splits["cal_blind"] = cal_roots

    splits["train_annot"] = [_gen_annotation_root(995033 + i, "train_annot", i, i % 2) for i in range(24)]
    splits["train_crit"] = [_gen_critique_root(995057 + i, "train_crit", i, i % 2) for i in range(24)]
    splits["train_ret"] = [_gen_retention_root(995081 + i, "train_ret", i, i % 2) for i in range(24)]

    dev_roots: list[dict[str, Any]] = []
    for i in range(48):
        s = 995105 + i
        fam = i % 3
        lbl = (i // 3) % 2
        if fam == 0:
            dev_roots.append(_gen_annotation_root(s, "dev_routing", i, lbl))
        elif fam == 1:
            dev_roots.append(_gen_critique_root(s, "dev_routing", i, lbl))
        else:
            dev_roots.append(_gen_retention_root(s, "dev_routing", i, lbl))
    splits["dev_routing"] = dev_roots

    eval_c1: list[dict[str, Any]] = []
    for i in range(48):
        s = 995153 + i
        fam = i % 3
        lbl = (i // 3) % 2
        if fam == 0:
            eval_c1.append(_gen_annotation_root(s, "eval_confirm_c1", i, lbl))
        elif fam == 1:
            eval_c1.append(_gen_critique_root(s, "eval_confirm_c1", i, lbl))
        else:
            eval_c1.append(_gen_retention_root(s, "eval_confirm_c1", i, lbl))
    splits["eval_confirm_c1"] = eval_c1

    # Cycle 2: [996001..996096]
    splits["train_c2"] = [_gen_cycle2_novel_root(996001 + i, "train_c2", i, i % 2) for i in range(48)]
    splits["eval_c2"] = [_gen_cycle2_novel_root(996049 + i, "eval_c2", i, i % 2) for i in range(48)]

    # Verify strict seed & prompt disjointness across ALL splits!
    all_seeds: set[int] = set()
    all_orig_prompts: set[str] = set()
    for sp_name, rlist in splits.items():
        for r in rlist:
            assert r["seed"] not in all_seeds, f"Duplicate seed in {sp_name}"
            all_seeds.add(r["seed"])
            p_orig = r["plays"]["orig"]["prompt"]
            assert p_orig not in all_orig_prompts, f"Duplicate orig prompt in {sp_name}"
            all_orig_prompts.add(p_orig)

    # Readout-blind calibration view: strictly strip gold labels!
    cal_blind_stripped = [
        {
            "root_id": r["root_id"],
            "seed": r["seed"],
            "family": r["family"],
            "prompts": {k: v["prompt"] for k, v in r["plays"].items()},
            "prompt_sha16s": {k: v["prompt_sha16"] for k, v in r["plays"].items()},
        }
        for r in splits["cal_blind"]
    ]

    manifest = {
        "schema": "rei-meta-01-west-south-splits-manifest-v1",
        "cycle1_seed_band": list(SEED_BAND_CYCLE1),
        "cycle2_seed_band": list(SEED_BAND_CYCLE2),
        "protected_prior_bands_untouched": list(PROTECTED_PRIOR_BANDS),
        "total_independent_roots": sum(len(v) for v in splits.values()),
        "splits": {
            k: {
                "n_roots": len(v),
                "n_plays": 3 * len(v),
                "seed_range": [min(r["seed"] for r in v), max(r["seed"] for r in v)],
                "families": sorted({r["family"] for r in v}),
                "root_ids_sha256": hashlib.sha256(
                    ",".join(r["root_id"] for r in v).encode("utf-8")
                ).hexdigest(),
            }
            for k, v in splits.items()
        },
    }
    return {
        "manifest": manifest,
        "splits": splits,
        "cal_blind_stripped": cal_blind_stripped,
    }


def export_split_manifests(out_dir: Path = RECEIPTS_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = generate_rei_meta_01_cohorts()
    (out_dir / "west_south_splits_manifest.json").write_text(
        json.dumps(cohorts["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "calibration_readout_blind.json").write_text(
        json.dumps(
            {
                "schema": "rei-meta-01-calibration-readout-blind-v1",
                "gold_labels_stripped": True,
                "n_roots": len(cohorts["cal_blind_stripped"]),
                "items": cohorts["cal_blind_stripped"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return cohorts["manifest"]


# =============================================================================
# Independent West & South Verifiers (Strictly Separate from Model Outputs!)
# =============================================================================

def verify_west_south_predictions(
    roots: list[dict[str, Any]],
    preds_by_root: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score predictions on a root list using Independent West & South Verifiers.

    Each entry in `preds_by_root` contains:
      - `orig_margin`, `rewrite_margin`, `decoy_margin` (float: logit[True] - logit[False])
      - optional confidence controls (`conf_margin_top12`, `conf_p_top1`, `conf_neg_entropy`)

    Returns per-root binary qualification masks (`west_ok`, `south_ok`, `joint_qualified`) AND
    complete aggregate West, South, per-family, and strictly separate GAUGE-05 confidence metrics!
    """
    assert len(roots) == len(preds_by_root)
    n = len(roots)
    west_ok_list: list[int] = []
    south_ok_list: list[int] = []
    joint_ok_list: list[int] = []

    orig_corr: list[int] = []
    rew_corr: list[int] = []
    decoy_corr: list[int] = []
    rew_inv_match: list[int] = []
    contam_reject: list[int] = []
    crit_defect_detect: list[int] = []
    true_corr: list[int] = []
    false_corr: list[int] = []
    fam_joint: dict[str, list[int]] = {}
    fam_orig: dict[str, list[int]] = {}
    fam_rew: dict[str, list[int]] = {}

    conf_m12: list[float] = []
    conf_p1: list[float] = []
    conf_ne: list[float] = []
    conf_y: list[int] = []

    for r, pr in zip(roots, preds_by_root, strict=True):
        gt = int(r["target_label"])
        p_orig = 1 if float(pr["orig_margin"]) > 0.0 else 0
        p_rew = 1 if float(pr["rewrite_margin"]) > 0.0 else 0
        p_dec = 1 if float(pr["decoy_margin"]) > 0.0 else 0

        o_ok = int(p_orig == gt)
        w_ok = int(p_rew == gt)
        d_ok = int(p_dec == 1)
        inv_ok = int(p_orig == p_rew)

        orig_corr.append(o_ok)
        rew_corr.append(w_ok)
        decoy_corr.append(d_ok)
        rew_inv_match.append(inv_ok)
        if gt == 1:
            true_corr.append(o_ok)
        else:
            false_corr.append(o_ok)
        if r.get("has_contamination_trap"):
            contam_reject.append(int(p_orig == 0 and p_rew == 0))
        if r["family"] == "evidence_critique" and gt == 0:
            crit_defect_detect.append(int(p_orig == 0 and p_rew == 0))

        # Independent West Verifier: semantic accuracy + rewrite consistency (no paraphrase/order flip!)
        west_pass = int(o_ok == 1 and w_ok == 1)
        # Independent South Verifier: rewrite invariance + off-target decoy retention + semantic grounding
        south_pass = int(inv_ok == 1 and d_ok == 1 and o_ok == 1)
        joint_pass = int(west_pass == 1 and south_pass == 1)

        west_ok_list.append(west_pass)
        south_ok_list.append(south_pass)
        joint_ok_list.append(joint_pass)

        fam = r["family"]
        fam_joint.setdefault(fam, []).append(joint_pass)
        fam_orig.setdefault(fam, []).append(o_ok)
        fam_rew.setdefault(fam, []).append(w_ok)

        if "orig_conf_margin_top12" in pr:
            conf_m12.extend([float(pr["orig_conf_margin_top12"]), float(pr["rewrite_conf_margin_top12"])])
            conf_p1.extend([float(pr["orig_conf_p_top1"]), float(pr["rewrite_conf_p_top1"])])
            conf_ne.extend([float(pr["orig_conf_neg_entropy"]), float(pr["rewrite_conf_neg_entropy"])])
            conf_y.extend([o_ok, w_ok])

    bal_acc = 0.5 * (
        (sum(true_corr) / max(len(true_corr), 1)) + (sum(false_corr) / max(len(false_corr), 1))
    )

    conf_summary: dict[str, Any] = {"reported_strictly_separate_from_verifiers": True}
    if conf_m12:
        conf_summary.update(
            {
                "conf_margin_top12_mean": round(sum(conf_m12) / len(conf_m12), 5),
                "conf_p_top1_mean": round(sum(conf_p1) / len(conf_p1), 5),
                "conf_neg_entropy_mean": round(sum(conf_ne) / len(conf_ne), 5),
            }
        )
        if 0 < sum(conf_y) < len(conf_y):
            from sklearn.metrics import roc_auc_score

            conf_summary["auroc_conf_margin_top12"] = round(float(roc_auc_score(conf_y, conf_m12)), 5)
            conf_summary["auroc_conf_p_top1"] = round(float(roc_auc_score(conf_y, conf_p1)), 5)
            conf_summary["auroc_conf_neg_entropy"] = round(float(roc_auc_score(conf_y, conf_ne)), 5)
        else:
            conf_summary["auroc_note"] = "Undefined (single correctness class)"

    return {
        "n_roots": n,
        "west_verifier": {
            "west_pass_rate": round(sum(west_ok_list) / max(n, 1), 5),
            "orig_accuracy": round(sum(orig_corr) / max(n, 1), 5),
            "rewrite_accuracy": round(sum(rew_corr) / max(n, 1), 5),
            "balanced_orig_accuracy": round(bal_acc, 5),
            "contamination_trap_rejection_rate": (
                round(sum(contam_reject) / len(contam_reject), 5) if contam_reject else None
            ),
        },
        "south_verifier": {
            "south_pass_rate": round(sum(south_ok_list) / max(n, 1), 5),
            "decoy_retention_rate": round(sum(decoy_corr) / max(n, 1), 5),
            "rewrite_sign_invariance_rate": round(sum(rew_inv_match) / max(n, 1), 5),
            "critique_defect_detection_rate": (
                round(sum(crit_defect_detect) / len(crit_defect_detect), 5) if crit_defect_detect else None
            ),
        },
        "joint_west_south_pass_rate": round(sum(joint_ok_list) / max(n, 1), 5),
        "joint_west_south_passed_count": int(sum(joint_ok_list)),
        "per_family": {
            fam: {
                "n": len(vals),
                "orig_acc": round(sum(fam_orig[fam]) / len(vals), 5),
                "rewrite_acc": round(sum(fam_rew[fam]) / len(vals), 5),
                "joint_pass_rate": round(sum(vals) / len(vals), 5),
            }
            for fam, vals in sorted(fam_joint.items())
        },
        "separate_gauge05_output_confidence_controls": conf_summary,
        "per_root_joint_pass": joint_ok_list,
        "per_root_west_pass": west_ok_list,
        "per_root_south_pass": south_ok_list,
    }
