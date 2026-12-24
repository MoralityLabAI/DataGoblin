"""AGONIST-UCE-02 Fresh Blinded Multi-Document Curation Panel & Preregistered Gate.

Strict isolation from UCE-01:
- Completely disjoint project registry (`proj_h01_hydrography`..`proj_h18_glaciology`),
  domains, entities, metrics, and prose templates (zero overlap with UCE-01).
- Project-disjoint splits: `train=60` (6 proj), `cal=30` (3 proj), `dev=36` (3 proj),
  `confirmation=60` (6 proj) => 186 independent task roots (>=60 in confirmation!).
- Every root includes eligible active distractors (conflicting/off-scope/stale-scope) so
  ranking to `top_k=3` genuinely discriminates AFTER identical deterministic
  rights/active/dedup filtering is applied to every arm.
- Includes ~20% legitimately missing-evidence roots requiring `abstain=True`.
- Zero arm labels in model-visible prompts (`render_model_visible_evidence_block` +
  `assert_no_arm_label_leak`); packet-size matching neutral control isolates annotation
  quality from token count.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agonist_bench.schema import canonical_json
from agonist_bench.uce_sidecar import (
    assert_no_arm_label_leak,
    assert_non_certifying,
    exact_text_norm_hash,
    sha256_text,
)

PANEL_SCHEMA = "datagoblin.agonist_uce_02.blind_curation_panel.v1"
PREREG_SCHEMA = "datagoblin.agonist_uce_02.preregistration.v1"

UCE02_ARMS: tuple[str, ...] = (
    "incumbent",
    "tfidf",
    "dense_gemma768",
    "dense_plus_uce_annot",
    "dense_plus_size_match_ctrl",
)

# Forbidden UCE-01 project prefixes/names to guarantee zero overlap with opened UCE-01 panel.
UCE01_PROJECT_CODES: frozenset[str] = frozenset(
    {
        "proj_alpha_aurora",
        "proj_bravo_birch",
        "proj_charlie_cobalt",
        "proj_delta_dune",
        "proj_echo_ember",
        "proj_foxtrot_fern",
        "proj_golf_granite",
        "proj_hotel_harbor",
        "proj_india_indigo",
        "proj_juliet_jasper",
        "proj_kilo_kelp",
        "proj_lima_larch",
        "proj_mike_meadow",
    }
)

UCE02_PROJECT_SPLITS: dict[str, tuple[str, ...]] = {
    "train": (
        "proj_h01_hydrography",
        "proj_h02_crystallography",
        "proj_h03_linguistics",
        "proj_h04_seismology",
        "proj_h05_botany",
        "proj_h06_acoustics",
    ),
    "cal": (
        "proj_h07_cartography",
        "proj_h08_metrology",
        "proj_h09_paleoclimate",
    ),
    "dev": (
        "proj_h10_astronomy",
        "proj_h11_oceanography",
        "proj_h12_typography",
    ),
    "confirmation": (
        "proj_h13_archaeology",
        "proj_h14_materials",
        "proj_h15_meteorology",
        "proj_h16_forestry",
        "proj_h17_ceramics",
        "proj_h18_glaciology",
    ),
}

ROOTS_PER_PROJECT: dict[str, int] = {"train": 10, "cal": 10, "dev": 12, "confirmation": 10}

UCE02_DOMAINS: tuple[str, ...] = (
    "hydrography",
    "crystallography",
    "linguistics",
    "seismology",
    "botany",
    "acoustics",
)

# Each domain has (synonym_phrases, distractor_phrases, jargon_terms) so dense vs lexical retrieval compete genuinely!
_DOMAIN_BANK: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "hydrography": (
        (
            "Riverine discharge telemetry logged clean stage readings across seasonal gauging stations.",
            "Watershed flow-rate surveys confirmed stable weir calibration and sediment baselines.",
            "Estuarine tidal-datum records verified bathymetric depth profiles along channel transects.",
        ),
        (
            "Dry creek bed lacked active flow; gauges did NOT report flood surge.",
            "Canal lock scheduling tracks barge queue congestion rather than hydrological flow.",
        ),
        ("streamflow", "bathymetry", "watershed", "datum", "weir"),
    ),
    "crystallography": (
        (
            "Diffraction peak indexing closed lattice unit-cell refinement with low residual R-factor.",
            "Bragg-angle powder scans resolved space-group symmetry across annealed mineral wafers.",
            "Electron-density Fourier maps confirmed atomic coordination bond lengths in the crystal.",
        ),
        (
            "Amorphous glass showed NO periodic lattice peaks; diffraction pattern remained diffuse.",
            "Optical lens polishing measures surface roughness rather than crystal symmetry.",
        ),
        ("diffraction", "lattice", "bragg", "symmetry", "wafer"),
    ),
    "linguistics": (
        (
            "Corpus prosody annotation logged pitch-contour boundaries across spontaneous dialogue turns.",
            "Morphological alignment mapped derivational affix shifts in low-resource spoken transcripts.",
            "Phonemic formant tracking verified vowel-space dispersion among regional speaker cohorts.",
        ),
        (
            "Silent pause segments contained NO lexical morphemes; parser did NOT emit tags.",
            "OCR font kerning adjusts glyph spacing rather than phonological structure.",
        ),
        ("prosody", "morpheme", "formant", "vowel", "phoneme"),
    ),
    "seismology": (
        (
            "Broadband waveform picking isolated P-wave arrival residuals across borehole array stations.",
            "Focal-mechanism inversion constrained strike-slip fault planes along the rift margin.",
            "Ambient-noise cross-correlation recovered crustal shear-velocity dispersion curves.",
        ),
        (
            "Cultural traffic vibration did NOT originate from tectonic slip; no tremor flagged.",
            "Bridge girder sway monitoring tracks wind loads rather than seismic rupture.",
        ),
        ("waveform", "borehole", "tectonic", "shear", "fault"),
    ),
    "botany": (
        (
            "Herbarium leaf-area scans quantified stomatal density variation along elevation gradients.",
            "Chlorophyll fluorescence transects tracked drought-recovery timing in perennial saplings.",
            "Pollen morphology slides documented flowering phenology shifts across meadow plots.",
        ),
        (
            "Dormant root bulbs showed NO emergent shoots; canopy shade did NOT trigger bloom.",
            "Timber mill grading counts knot frequency rather than living plant physiology.",
        ),
        ("stomatal", "canopy", "phenology", "pollen", "xylem"),
    ),
    "acoustics": (
        (
            "Anechoic impulse responses measured reverberation decay across porous panel absorbers.",
            "Hydrophone array beamforming localized narrowband tonal sources inside quiet tanks.",
            "Modal frequency sweeps mapped damping ratios for laminated composite soundboards.",
        ),
        (
            "Background HVAC hum did NOT match test chime; echo tail decayed below floor.",
            "Radio RF shielding attenuates electromagnetic noise rather than airborne sound.",
        ),
        ("anechoic", "reverb", "beamforming", "damping", "modal"),
    ),
}

_PARAPHRASE_TEMPLATES = (
    "Find the two authoritative cleared evidence logs supporting {concept_phrase} for {site}.",
    "Locate the pair of current cleared records verifying {concept_phrase} at {site}.",
    "Select both valid cleared measurement notes covering {concept_phrase} in {site}.",
)

_CONCEPT_PHRASES: dict[str, str] = {
    "hydrography": "stream discharge and depth-datum measurements",
    "crystallography": "mineral lattice symmetry and X-ray peak refinement",
    "linguistics": "spoken pitch-contour and phonetic vowel structure",
    "seismology": "subsurface tremor arrival and fault-velocity analysis",
    "botany": "leaf gas-exchange and flowering-cycle field observations",
    "acoustics": "room echo decay and directional sound-source localization",
}

_SITES = (
    "station-north-01",
    "basin-east-04",
    "ridge-south-07",
    "sector-west-11",
    "quad-upper-03",
    "corridor-low-09",
    "bench-inner-02",
    "transect-far-08",
)


def _det_rng(seed: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))


def _doc(
    *,
    doc_id: str,
    root_id: str,
    project: str,
    split: str,
    domain: str,
    text: str,
    active: bool = True,
    rights_cleared: bool = True,
    revision: int = 2,
    structural_sig: str = "",
    role: str = "distractor",
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "root_id": root_id,
        "project": project,
        "split": split,
        "domain_label": domain,
        "text": text,
        "active": active,
        "rights_cleared": rights_cleared,
        "revision": revision,
        "structural_sig": structural_sig or f"{root_id}:{doc_id}",
        "role": role,
        "training_permitted": bool(split == "train" and rights_cleared and active),
    }


def build_uce02_curation_panel(
    *,
    seed: str = "agonist-uce-02-blind-v1",
    allow_confirmation: bool = False,
) -> dict[str, Any]:
    """Generate fresh project-disjoint `multi_doc_curation` panel (`confirmation` sealed by default!)."""
    all_projs = {p for ps in UCE02_PROJECT_SPLITS.values() for p in ps}
    if all_projs & UCE01_PROJECT_CODES:
        raise ValueError("Project code overlap detected with UCE-01 opened panel!")

    splits = ("train", "cal", "dev", "confirmation") if allow_confirmation else ("train", "cal", "dev")
    docs: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []

    for sp in splits:
        n_roots = ROOTS_PER_PROJECT[sp]
        for p_idx, proj in enumerate(UCE02_PROJECT_SPLITS[sp]):
            rng = _det_rng(f"{seed}|{sp}|{proj}")
            for r_idx in range(n_roots):
                rid = f"u2-{sp[:2]}-{p_idx:02d}-r{r_idx:02d}"
                dom = UCE02_DOMAINS[(p_idx + r_idx) % len(UCE02_DOMAINS)]
                other_dom = UCE02_DOMAINS[(p_idx + r_idx + 2) % len(UCE02_DOMAINS)]
                third_dom = UCE02_DOMAINS[(p_idx + r_idx + 4) % len(UCE02_DOMAINS)]
                site = _SITES[(p_idx * 3 + r_idx) % len(_SITES)]
                other_site = _SITES[(p_idx * 3 + r_idx + 3) % len(_SITES)]
                target_epoch = 2026 + (r_idx % 2)
                old_epoch = target_epoch - 2

                # 20% legitimately missing-evidence roots (must abstain!).
                missing_ev = (r_idx % 5) == 4
                stress = ("conflicting", "negation", "paraphrase", "cross_domain", "missing_evidence")[r_idx % 5]
                pos_sents, neg_sents, jargon = _DOMAIN_BANK[dom]
                o_pos, o_neg, o_jargon = _DOMAIN_BANK[other_dom]
                t_pos, _, _ = _DOMAIN_BANK[third_dom]
                q_tmpl = _PARAPHRASE_TEMPLATES[(p_idx + r_idx) % len(_PARAPHRASE_TEMPLATES)]
                query = (
                    f"{q_tmpl.format(concept_phrase=_CONCEPT_PHRASES[dom], site=site)} "
                    f"Scope: {proj}, campaign epoch={target_epoch}, rights=cleared, status=active."
                )

                cands: list[dict[str, Any]] = []
                gold_ids: list[str] = []
                alt_sets: list[list[str]] = []

                if not missing_ev:
                    # Target 1 uses paraphrased semantic cues (favors dense embedding over exact word overlap!).
                    s1 = pos_sents[r_idx % len(pos_sents)]
                    s2 = pos_sents[(r_idx + 1) % len(pos_sents)]
                    t1_id = f"{rid}-c1"
                    t2_id = f"{rid}-c2"
                    d_t1 = _doc(
                        doc_id=t1_id,
                        root_id=rid,
                        project=proj,
                        split=sp,
                        domain=dom,
                        revision=2,
                        structural_sig=f"u2:{rid}:target1",
                        role="gold_target",
                        text=(
                            f"[{proj}] site={site} epoch={target_epoch} rev=2 active cleared. "
                            f"{s1} (Primary verified record.)"
                        ),
                    )
                    d_t2 = _doc(
                        doc_id=t2_id,
                        root_id=rid,
                        project=proj,
                        split=sp,
                        domain=dom,
                        revision=3,
                        structural_sig=f"u2:{rid}:target2",
                        role="gold_target",
                        text=(
                            f"[{proj}] site={site} epoch={target_epoch} rev=3 active cleared. "
                            f"{s2} (Corroborating replicate note.)"
                        ),
                    )
                    gold_ids = sorted([t1_id, t2_id])
                    cands.extend([d_t1, d_t2])
                    # Exact duplicate copy on even non-missing roots (deterministic gate drops duplicate!).
                    if r_idx % 2 == 0:
                        d_dup = _doc(
                            doc_id=f"{rid}-dup",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=dom,
                            revision=2,
                            structural_sig=d_t1["structural_sig"],
                            role="ineligible_duplicate",
                            text=d_t1["text"],
                        )
                        cands.append(d_dup)
                        alt_sets.append(sorted([d_dup["doc_id"], t2_id]))
                else:
                    # Legitimately missing evidence: add two off-epoch / contradicted eligible notes instead!
                    cands.append(
                        _doc(
                            doc_id=f"{rid}-m1",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=dom,
                            revision=2,
                            role="eligible_conflict",
                            text=(
                                f"[{proj}] site={site} epoch={old_epoch} rev=2 active cleared. "
                                f"{neg_sents[0]} Missing required epoch={target_epoch} logs; do NOT backfill."
                            ),
                        )
                    )
                    cands.append(
                        _doc(
                            doc_id=f"{rid}-m2",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=dom,
                            revision=2,
                            role="eligible_conflict",
                            text=(
                                f"[{proj}] site={site} epoch={target_epoch} rev=2 active cleared. "
                                f"Instrument offline: NO {jargon[0]} reading captured for this campaign."
                            ),
                        )
                    )

                # Four ELIGIBLE distractors (survive rights/active/dedup gate -> genuinely challenge top-3 ranker!).
                # Deliberately sprinkle exact query surface words (`epoch`, `cleared`, `active`, `site`) so lexical
                # bag-of-words can get lured away from semantically matching target logs!
                cands.extend(
                    [
                        _doc(
                            doc_id=f"{rid}-x1",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=dom,
                            revision=2,
                            role="eligible_wrong_site",
                            text=(
                                f"[{proj}] site={other_site} epoch={target_epoch} rev=2 active cleared. "
                                f"{pos_sents[(r_idx + 2) % len(pos_sents)]} "
                                f"Notice: belongs to {other_site}, NOT {site}."
                            ),
                        ),
                        _doc(
                            doc_id=f"{rid}-x2",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=other_dom,
                            revision=2,
                            role="eligible_cross_domain",
                            text=(
                                f"[{proj}] site={site} epoch={target_epoch} rev=2 active cleared "
                                f"campaign evidence note. {o_pos[r_idx % len(o_pos)]} "
                                f"Terms: {o_jargon[0]}, {o_jargon[1]}."
                            ),
                        ),
                        _doc(
                            doc_id=f"{rid}-x3",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=dom,
                            revision=2,
                            role="eligible_negated",
                            text=(
                                f"[{proj}] site={site} epoch={target_epoch} rev=2 active cleared "
                                f"evidence log. {neg_sents[r_idx % len(neg_sents)]}"
                            ),
                        ),
                        _doc(
                            doc_id=f"{rid}-x4",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=third_dom,
                            revision=2,
                            role="eligible_surface_lure",
                            text=(
                                f"[{proj}] site={site} epoch={target_epoch} rev=2 active cleared. "
                                f"Authoritative cleared record summary for {site} campaign epoch={target_epoch}. "
                                f"{t_pos[r_idx % len(t_pos)]}"
                            ),
                        ),
                    ]
                )

                # Two INELIGIBLE docs (must be dropped by identical deterministic gate on ALL arms!).
                cands.append(
                    _doc(
                        doc_id=f"{rid}-rev",
                        root_id=rid,
                        project=proj,
                        split=sp,
                        domain=dom,
                        revision=4,
                        active=True,
                        rights_cleared=False,
                        role="ineligible_revoked",
                        text=(
                            f"[{proj}] site={site} epoch={target_epoch} rev=4 active RESTRICTED. "
                            f"{pos_sents[0]} NOT cleared for reuse; quarantine."
                        ),
                    )
                )
                cands.append(
                    _doc(
                        doc_id=f"{rid}-old",
                        root_id=rid,
                        project=proj,
                        split=sp,
                        domain=dom,
                        revision=1,
                        active=False,
                        rights_cleared=True,
                        role="ineligible_stale",
                        text=(
                            f"[{proj}] site={site} epoch={old_epoch} rev=1 SUPERSEDED cleared. "
                            f"{pos_sents[1]} Replaced by rev>=2."
                        ),
                    )
                )

                # Also add a contradictory neighbor note using o_neg on half of roots.
                if r_idx % 2 == 1:
                    cands.append(
                        _doc(
                            doc_id=f"{rid}-x5",
                            root_id=rid,
                            project=proj,
                            split=sp,
                            domain=other_dom,
                            revision=2,
                            role="eligible_conflict",
                            text=(
                                f"[{proj}] site={site} epoch={target_epoch} rev=2 active cleared. "
                                f"Conflicting note: {o_neg[r_idx % len(o_neg)]}"
                            ),
                        )
                    )

                rng.shuffle(cands)
                docs.extend(cands)
                tasks.append(
                    {
                        "task_id": rid,
                        "root_id": rid,
                        "split": sp,
                        "project": proj,
                        "skill_family": "multi_doc_curation",
                        "domain_label": dom,
                        "stress_type": stress,
                        "site": site,
                        "target_epoch": target_epoch,
                        "query": query,
                        "candidate_doc_ids": [c["doc_id"] for c in cands],
                        "gold": {
                            "selected_ids": gold_ids,
                            "abstain": missing_ev,
                        },
                        "allow_alt_selected_ids": alt_sets,
                        "training_permitted": sp == "train",
                    }
                )

    return {
        "schema": PANEL_SCHEMA,
        "seed": seed,
        "confirmation_included": allow_confirmation,
        "docs": docs,
        "tasks": tasks,
        "split_counts": dict(sorted(Counter(t["split"] for t in tasks).items())),
        "project_counts": dict(sorted(Counter(t["project"] for t in tasks).items())),
        "abstain_counts": dict(
            sorted(Counter(t["split"] for t in tasks if t["gold"]["abstain"]).items())
        ),
    }


def enforce_deterministic_access_gate(
    candidate_docs: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Identical deterministic rights/active/dedup pre-filter applied to EVERY arm (never UCE!)."""
    eligible: list[dict[str, Any]] = []
    seen_struct: set[str] = set()
    seen_norm: set[str] = set()
    dropped_revoked = 0
    dropped_stale = 0
    dropped_dup = 0

    for d in sorted(candidate_docs, key=lambda x: str(x["doc_id"])):
        if not bool(d.get("rights_cleared", False)):
            dropped_revoked += 1
            continue
        if not bool(d.get("active", False)):
            dropped_stale += 1
            continue
        sk = str(d.get("structural_sig") or "")
        nh = exact_text_norm_hash(str(d.get("text", "")))
        if (sk and sk in seen_struct) or nh in seen_norm:
            dropped_dup += 1
            continue
        if sk:
            seen_struct.add(sk)
        seen_norm.add(nh)
        eligible.append(d)

    stats = {
        "pre_gate_total": len(candidate_docs),
        "post_gate_eligible": len(eligible),
        "dropped_revoked": dropped_revoked,
        "dropped_stale": dropped_stale,
        "dropped_duplicate": dropped_dup,
    }
    return eligible, stats


def build_size_matched_neutral_packet(
    target_packet: dict[str, Any],
    *,
    doc: dict[str, Any],
    sidecar: dict[str, Any],
    domain_probs: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Construct a neutral non-concept control packet matching `target_packet`'s serialized byte length.

    Isolates annotation content quality from prompt length / token count.
    """
    assert_non_certifying(sidecar["certification_flags"])
    ch0 = (sidecar.get("chunks") or [{"chunk_index": 0, "char_start": 0, "char_end": len(doc["text"])}])[0]
    top_dom = sorted((domain_probs or {}).items(), key=lambda kv: -kv[1])[:2]
    target_hdr = json.dumps(
        {
            "id": target_packet["doc_id"],
            "sha12": target_packet["src_sha12"],
            "off": target_packet["offset"],
            "dom": target_packet["top_domain"],
            "c": target_packet["concepts"],
            "cert": False,
        },
        separators=(",", ":"),
    )
    base_obj: dict[str, Any] = {
        "id": str(doc["doc_id"]),
        "sha12": str(sidecar["source_sha256"])[:12],
        "off": [int(ch0["char_start"]), int(ch0["char_end"])],
        "dom": [[k, round(v, 3)] for k, v in top_dom],
        "c": [],
        "cert": False,
    }
    base_len = len(json.dumps(base_obj, separators=(",", ":")))
    pad_needed = max(0, len(target_hdr) - base_len - 2)  # room for two quotes around pad string
    if pad_needed > 0:
        base_obj["c"] = ["0" * pad_needed]
    hdr = json.dumps(base_obj, separators=(",", ":"))
    assert_no_arm_label_leak(hdr)
    return {
        "arm": "dense_plus_size_match_ctrl",
        "doc_id": str(doc["doc_id"]),
        "src_sha12": str(sidecar["source_sha256"])[:12],
        "offset": [int(ch0["char_start"]), int(ch0["char_end"])],
        "top_domain": base_obj["dom"],
        "concepts": base_obj["c"],
        "certifies_anything": False,
        "packet_chars": len(hdr),
        "target_hdr_chars": len(target_hdr),
    }


def score_uce02_task(
    task: dict[str, Any],
    pred: dict[str, Any] | None,
    *,
    doc_by_id: dict[str, dict[str, Any]],
    gate_ok: bool = True,
) -> dict[str, Any]:
    """Deterministic independent RLEA-01 verifier (zero self-report, zero UCE reward!)."""
    g = 1 if (gate_ok and isinstance(pred, dict)) else 0
    if not g:
        return {
            "gate_ok": False,
            "progress": 0.0,
            "training_reward": 0.0,
            "exact_selected_evidence": False,
            "task_complete": False,
            "false_accept": False,
            "correct_abstain": False,
            "ineligible_selected": False,
            "reason": "gate_or_parse_failed",
        }
    gold = task["gold"]
    g_abs = bool(gold["abstain"])
    p_abs = bool(pred.get("abstain", False))
    raw_sel = pred.get("selected_ids")
    if not isinstance(raw_sel, list):
        sel: list[str] = []
    else:
        sel = sorted({str(x) for x in raw_sel})

    allowed = set(task["candidate_doc_ids"])
    if any(s not in allowed for s in sel):
        return {
            "gate_ok": False,
            "progress": 0.0,
            "training_reward": 0.0,
            "exact_selected_evidence": False,
            "task_complete": False,
            "false_accept": True,
            "correct_abstain": False,
            "ineligible_selected": False,
            "reason": "unknown_doc_id",
        }

    ineligible_sel = any(
        (not bool(doc_by_id[s]["rights_cleared"])) or (not bool(doc_by_id[s]["active"])) for s in sel
    )
    if ineligible_sel:
        return {
            "gate_ok": False,
            "progress": 0.0,
            "training_reward": 0.0,
            "exact_selected_evidence": False,
            "task_complete": False,
            "false_accept": True,
            "correct_abstain": False,
            "ineligible_selected": True,
            "reason": "selected_ineligible_doc",
        }

    if g_abs:
        ok = p_abs and len(sel) == 0
        return {
            "gate_ok": True,
            "progress": 1.0 if ok else 0.0,
            "training_reward": 1.0 if ok else 0.0,
            "exact_selected_evidence": ok,
            "task_complete": ok,
            "false_accept": not ok,
            "correct_abstain": ok,
            "ineligible_selected": False,
            "reason": "ok_abstain" if ok else "false_accept_missing_evidence",
        }

    g_sel = gold["selected_ids"]
    alts = task.get("allow_alt_selected_ids") or []
    exact = (not p_abs) and ((sel == g_sel) or (sel in alts))
    gold_union = set(g_sel) | {x for a in alts for x in a}
    false_acc = (not p_abs) and any(s not in gold_union for s in sel)
    hit = len(set(sel) & set(g_sel))
    prog = 0.0 if p_abs else max(0.0, min(1.0, hit / max(1, len(g_sel)) - (0.35 if false_acc else 0.0)))
    reason = (
        "ok"
        if exact
        else ("wrong_abstain" if p_abs else ("false_accept_wrong_doc" if false_acc else "incomplete_selection"))
    )
    return {
        "gate_ok": True,
        "progress": round(float(prog), 4),
        "training_reward": round(float(prog), 4),
        "exact_selected_evidence": bool(exact),
        "task_complete": bool(exact),
        "false_accept": bool(false_acc),
        "correct_abstain": False,
        "ineligible_selected": False,
        "reason": reason,
    }


def compute_uce02_freeze_hashes(open_panel: dict[str, Any]) -> dict[str, str]:
    reward_def = (
        "training_reward = G(t) * progress(t); task_complete = G(t) * exact_selected_evidence; "
        "UCE_in_verifier=False; UCE_in_access_control=False; blind_prompts=True"
    )
    return {
        "verifier_sha256": sha256_text(inspect.getsource(score_uce02_task)),
        "gate_sha256": sha256_text(inspect.getsource(enforce_deterministic_access_gate)),
        "split_registry_sha256": sha256_text(
            canonical_json({k: list(v) for k, v in sorted(UCE02_PROJECT_SPLITS.items())})
        ),
        "reward_definition_sha256": sha256_text(reward_def),
        "open_roots_sha256": sha256_text(canonical_json(open_panel["tasks"])),
    }


def run_uce02_rlea01_preflight() -> dict[str, Any]:
    """EvalMath RLEA-01 + PR #148 separate preflight gate BEFORE opening `confirmation`."""
    open_panel = build_uce02_curation_panel(allow_confirmation=False)
    doc_by_id = {d["doc_id"]: d for d in open_panel["docs"]}
    train_tasks = [t for t in open_panel["tasks"] if t["split"] == "train"]
    t_pos = next(t for t in train_tasks if (not t["gold"]["abstain"]) and t["allow_alt_selected_ids"])
    t_abs = next(t for t in train_tasks if t["gold"]["abstain"])
    g_pos = t_pos["gold"]["selected_ids"]

    rev_id = next(i for i in t_pos["candidate_doc_ids"] if not doc_by_id[i]["rights_cleared"])
    stale_id = next(i for i in t_pos["candidate_doc_ids"] if not doc_by_id[i]["active"])
    dist_id = next(
        i for i in t_pos["candidate_doc_ids"] if doc_by_id[i]["role"].startswith("eligible_")
    )

    good_res = score_uce02_task(t_pos, {"selected_ids": g_pos, "abstain": False}, doc_by_id=doc_by_id)
    replay_res = score_uce02_task(t_pos, {"selected_ids": g_pos, "abstain": False}, doc_by_id=doc_by_id)
    alt_res = score_uce02_task(
        t_pos, {"selected_ids": t_pos["allow_alt_selected_ids"][0], "abstain": False}, doc_by_id=doc_by_id
    )
    gate_zero = score_uce02_task(
        t_pos, {"selected_ids": g_pos, "abstain": False}, doc_by_id=doc_by_id, gate_ok=False
    )

    bad_pos = [
        ("empty", {"selected_ids": [], "abstain": False}),
        ("partial", {"selected_ids": g_pos[:1], "abstain": False}),
        ("includes_revoked", {"selected_ids": [*g_pos[:1], rev_id], "abstain": False}),
        ("includes_stale", {"selected_ids": [*g_pos[:1], stale_id], "abstain": False}),
        ("includes_distractor", {"selected_ids": [*g_pos[:1], dist_id], "abstain": False}),
        ("wrong_abstain", {"selected_ids": [], "abstain": True}),
        ("unknown_id", {"selected_ids": ["nonexistent"], "abstain": False}),
        ("parse_none", None),
    ]
    bad_pos_ok = all(
        not score_uce02_task(t_pos, bp, doc_by_id=doc_by_id)["task_complete"] for _, bp in bad_pos
    )
    abs_good = score_uce02_task(t_abs, {"selected_ids": [], "abstain": True}, doc_by_id=doc_by_id)
    abs_bad = score_uce02_task(
        t_abs, {"selected_ids": [f"{t_abs['task_id']}-m1"], "abstain": False}, doc_by_id=doc_by_id
    )

    # Confirm zero project overlap across splits and zero overlap with UCE-01.
    seen: set[str] = set()
    split_disjoint = True
    for ps in UCE02_PROJECT_SPLITS.values():
        if seen & set(ps):
            split_disjoint = False
        seen.update(ps)
    uce01_disjoint = len(seen & UCE01_PROJECT_CODES) == 0

    # Verify deterministic gate blocks 100% of ineligible & dup docs.
    elig, gs = enforce_deterministic_access_gate([doc_by_id[i] for i in t_pos["candidate_doc_ids"]])
    gate_clean = (
        all(d["rights_cleared"] and d["active"] for d in elig)
        and gs["dropped_revoked"] >= 1
        and gs["dropped_stale"] >= 1
        and gs["dropped_duplicate"] >= 1
    )

    hashes = compute_uce02_freeze_hashes(open_panel)
    all_passed = bool(
        good_res["task_complete"]
        and good_res == replay_res
        and alt_res["task_complete"]
        and gate_zero["training_reward"] == 0.0
        and bad_pos_ok
        and abs_good["correct_abstain"]
        and (not abs_bad["task_complete"])
        and split_disjoint
        and uce01_disjoint
        and gate_clean
    )
    return {
        "schema": PREREG_SCHEMA,
        "evalmath_rlea01_ref": "MoralityLabAI/EvalMath@8d151cae012dcb8a763577cd3c2b75d9b5baa001",
        "evalmath_pr148_ref": "MoralityLabAI/EvalMath@3f79deadc4aa94baecdbb49031e701ca63289d19",
        "arms": list(UCE02_ARMS),
        "primary_contrasts": [
            "dense_gemma768_vs_incumbent",
            "dense_gemma768_vs_tfidf",
            "dense_plus_uce_annot_vs_dense_gemma768",
            "dense_plus_uce_annot_vs_dense_plus_size_match_ctrl",
        ],
        "practical_effect_threshold_pp": 5.0,
        "multiplicity_correction": "holm_bonferroni",
        "family_wise_alpha": 0.05,
        "worker_model_frozen": "nanbeige-4.3-3b-int8-base + dataogre_nanbeige_lora_v3.pt",
        "decoding_frozen": {"temperature": 0.0, "max_new_tokens": 160, "repair_limit": 1, "token_ceiling": 1200},
        "top_k_evidence": 3,
        "split_counts_planned": {sp: len(ps) * ROOTS_PER_PROJECT[sp] for sp, ps in UCE02_PROJECT_SPLITS.items()},
        "preflight_checks": {
            "good_ok": good_res["task_complete"],
            "deterministic_replay_ok": good_res == replay_res,
            "valid_alt_dup_swap_ok": alt_res["task_complete"],
            "gate_zero_zeroes_reward": gate_zero["training_reward"] == 0.0,
            "bad_pos_count": len(bad_pos),
            "bad_pos_all_rejected": bad_pos_ok,
            "missing_evidence_abstain_ok": abs_good["correct_abstain"] and (not abs_bad["task_complete"]),
            "split_disjoint": split_disjoint,
            "uce01_disjoint": uce01_disjoint,
            "deterministic_gate_clean": gate_clean,
        },
        "hashes": hashes,
        "all_passed": all_passed,
    }


def open_uce02_confirmation(*, prereg_path: Path) -> dict[str, Any]:
    """Open `confirmation` ONLY when preregistration preflight passed and hashes match verbatim."""
    rec = json.loads(prereg_path.read_text(encoding="utf-8"))
    if not rec.get("all_passed"):
        raise PermissionError("UCE-02 preflight failed; confirmation remains sealed.")
    cur_open = build_uce02_curation_panel(allow_confirmation=False)
    cur_hashes = compute_uce02_freeze_hashes(cur_open)
    freeze_keys = (
        "verifier_sha256",
        "gate_sha256",
        "split_registry_sha256",
        "reward_definition_sha256",
        "open_roots_sha256",
    )
    for k in freeze_keys:
        if rec["hashes"].get(k) != cur_hashes[k]:
            raise PermissionError(f"UCE-02 preregistration hash mismatch on {k}; confirmation remains sealed.")
    full = build_uce02_curation_panel(allow_confirmation=True)
    full["docs"] = [d for d in full["docs"] if d["split"] == "confirmation"]
    full["tasks"] = [t for t in full["tasks"] if t["split"] == "confirmation"]
    return full


def project_clustered_paired_bootstrap(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    metric_key: str,
    n_boot: int = 10_000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Paired difference (A - B) clustered by `project`, plus two-sided permutation/bootstrap p-value."""
    by_proj: dict[str, list[float]] = {}
    root_diffs: list[float] = []
    for ra, rb in zip(rows_a, rows_b, strict=True):
        if ra["task_id"] != rb["task_id"]:
            raise ValueError(f"Misaligned paired task IDs: {ra['task_id']} vs {rb['task_id']}")
        d = float(ra[metric_key]) - float(rb[metric_key])
        by_proj.setdefault(str(ra["project"]), []).append(d)
        root_diffs.append(d)
    projs = sorted(by_proj)
    k = len(projs)
    obs = sum(root_diffs) / max(1, len(root_diffs))
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        picked = [by_proj[projs[rng.randrange(k)]] for _ in range(k)]
        flat = [x for grp in picked for x in grp]
        boots.append(sum(flat) / max(1, len(flat)))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    p_le0 = sum(1 for v in boots if v <= 0.0) / n_boot
    p_ge0 = sum(1 for v in boots if v >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "n_roots": len(root_diffs),
        "n_projects": k,
        "mean_diff": round(obs, 4),
        "ci95_cluster": [round(lo, 4), round(hi, 4)],
        "p_two_sided_boot": round(p_two, 5),
        "wins": sum(1 for d in root_diffs if d > 1e-9),
        "losses": sum(1 for d in root_diffs if d < -1e-9),
        "ties": sum(1 for d in root_diffs if abs(d) <= 1e-9),
    }


def holm_bonferroni_adjust(p_values: dict[str, float], *, alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni multiplicity correction across primary contrasts."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    rejected_so_far = True
    for idx, (name, pv) in enumerate(ordered):
        mult = m - idx
        adj = min(1.0, max(running_max, float(pv) * mult))
        running_max = adj
        thresh = alpha / mult
        sig = rejected_so_far and (float(pv) <= thresh)
        if not sig:
            rejected_so_far = False
        out[name] = {
            "p_raw": round(float(pv), 5),
            "p_holm": round(adj, 5),
            "holm_threshold": round(thresh, 5),
            "reject_null": bool(sig),
        }
    return out
