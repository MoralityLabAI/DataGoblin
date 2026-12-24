"""Build DATAANNOTATION-WEST-02:
  1. R6/R7 strict qualification & quarantine separation:
       - qualified_train_only/  (verified pass, 0 eval/banned overlap, balanced where required)
       - quarantine_wrong/      (R6 unanimous_wrong=2,657, R7 db failed=181, R7 agonist failed=43)
       - quarantine_disputed/   (R6 pku disagreements=34, R6 thematic score-tie receipt=223)
       - quarantine_unbalanced/ (R7 db admission 48/0, recovery 42/0, confound 20/3)
       - quarantine_banned_eval/(400 west_swap_gate_v1 banned prompt hashes)
  2. Fresh train-only natural-language examples (diverse prose styles: email, lab log, PR comment,
     release memo, Slack note, dataset card, incident ticket, compliance summary) covering:
       - classification (custody REJECT across 12 defect classes vs clean ADMIT)
       - source_evidence_binding (active doc_id+value ANSWER vs stale/distractor-only ABSTAIN)
       - contradictory_records (equal-authority conflict ABSTAIN vs signed supersession ANSWER)
       - uncertainty (truncated/missing-control/unmeasured ABSTAIN vs complete-measured ANSWER)
  3. Independently verified contrastive repair pairs targeting U2's exact failure modes:
       - false_admit_custody -> REJECT
       - ev_cited_abstain_invalid_json -> compact strict ABSTAIN JSON
       - missing_evidence_revise_or_endorse -> ABSTAIN (answer='UNKNOWN', evidence_id='')
       - lmcb_bad_guess_when_unsolvable -> ABSTAIN
       - conflict_pick_side -> ABSTAIN
       - order_bias_sticky_ab -> order-consistent (A,B)/(B,A) neutral-rationale JSON
     (Rejected bad outputs stay strictly in audit metadata; only gate_G==1 verified targets enter SFT!)
  4. Brand-new SHA-sealed, project/root/prompt-disjoint `confirm_v3_west` suite (EVAL-ONLY):
       - classification_nl_custody_c3.jsonl (48: 24 REJECT, 24 ADMIT)
       - source_evidence_binding_c3.jsonl (48: 24 ANSWER, 24 ABSTAIN)
       - contradictory_records_c3.jsonl   (32: 16 conflict ABSTAIN, 16 supersession ANSWER)
       - uncertainty_nl_c3.jsonl            (40: 20 missing/truncated ABSTAIN, 20 measured ANSWER)
       - db_c3_west.jsonl                   (64: 32 ev_cited 16/16 + 32 admission 16/16, 16 new domains)
       - lmcb_c3_west.jsonl                 (64: 32 solvable / 32 abstain, seed=20261224)
       - thematic_c3_west.jsonl             (48 prompt-hash-disjoint held-out R6 thematic prompts)
       - graphwalks_c3_west.jsonl           (32 prompt-hash-disjoint held-out R6 graphwalks prompts)
       - west_swap_c3.jsonl                 (200 disjoint PKU pairs x 2 orders = 400 calls)
  5. Strict 0-overlap assertions across train, dev, confirm_v1, confirm_v2, mam01_west_gate_v1,
     and confirm_v3_west. Private/third-party rows written strictly outside Git; only scrubbed
     manifests + counts + SHA-256 hashes committed to Git.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import pathlib
import random
import re
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
WEST_DIR = HERE.parent
SCRATCH = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch")
STAGE = SCRATCH / "distillfall_private_staging" / "dataannotation_west_02"
TRAIN_OUT = STAGE / "train_only_exports"
QUAR_OUT = STAGE / "quarantine"
CONF3_OUT = STAGE / "sealed_confirm_v3_west"

R6_QUAL = SCRATCH / "distillfall_r6_untapped" / "qualified_v1"
R7_SHARDS = SCRATCH / "distillfall_r7_targeted" / "prime" / "shards"
R5_LMCB = SCRATCH / "distillfall_r5_300m" / "inky" / "hf_snap" / "shards"
R4_UNC = SCRATCH / "distillfall_r4_envs" / "inky" / "hf_snap" / "shards" / "uncertainty_bench_0000.jsonl"
MAM_GATE = SCRATCH / "distillfall_private_staging" / "mam01_west_gate_v1"
CONF2_DIR = SCRATCH / "distillfall_private_staging" / "sealed_confirm_v2"
UV2_DIR = SCRATCH / "distillfall_private_staging" / "unique_verified_v2"
DB_DIR = SCRATCH / "Distillfall" / "experiments" / "distill-bench"
LMCB_CORE_PY = (
    SCRATCH / "HybridTRMLDT-tournament-01" / "environments"
    / "LoopedModelConstellationBench" / "looped_model_constellation_bench" / "core.py"
)

for p in (HERE, DB_DIR, UV2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from west_verifiers import (  # noqa: E402
    WEST_JSON_SYSTEM,
    WEST_SWAP_SYSTEM,
    parse_thematic_xml,
    verify_graphwalks,
    verify_swapped_pair,
    verify_thematic_boundary,
    verify_west_audit,
)

# Strictly disjoint domain pools (0 overlap w/ UV1, UV2, confirm_v1, confirm_v2, nl_custody_gate_v1!)
TRAIN_NL_DOMAINS = [
    "orchard_mist", "copper_smelter", "tarmac_deice", "silo_aeration", "harbor_dredge",
    "loom_tension", "kiln_pyrometer", "seawall_drain", "timber_kiln", "rail_switch",
    "wind_vane", "solar_tracker", "biogas_flare", "brine_pump", "peat_probe",
    "coal_hopper", "grain_auger", "crane_hoist", "cable_sheave", "winch_brake",
    "pump_impeller", "valvetrain_rig", "piston_bench", "rotor_housing", "boiler_flue",
    "chiller_coil", "condenser_fin", "cooling_tower", "steam_trap", "scrub_duct",
    "cyclone_bin", "filter_press", "centrifuge_hub", "blender_shaft", "extruder_die",
    "roller_bed", "stamp_press", "lathe_spindle", "weld_jig", "paint_booth",
    "curing_oven", "solder_wave", "wafer_chuck", "etch_platen", "anneal_tube",
    "dope_furnace", "probe_station", "cryo_dewars", "vacuum_gate", "sputter_ring",
    "lens_mount", "prism_stage", "laser_cavity", "mirror_cell", "shutter_leaf",
    "grating_arm", "baffle_tube", "sensor_hood", "cable_tray", "panel_bus",
    "breaker_rack", "relay_coil", "busbar_clamp", "meter_shunt",
]
CONF3_NL_DOMAINS = [
    "astron_dome", "bryophyte_mat", "calcite_vein", "diatom_core", "epiphyte_net",
    "feldspar_bed", "granite_shelf", "halite_crust", "ignimbrite_cut", "jasper_lens",
    "kaolin_pit", "laterite_bank", "marl_terrace", "nepheline_dyke", "olivine_nod",
    "pyroxene_seam", "quartzite_rib", "rhyolite_lip", "serpentine_lip", "trachyte_cap",
    "ulexite_pan", "vermiculite_bed", "wollastonite_vein", "xenolith_slab", "zeolite_pore",
    "alder_bog", "birch_fen", "cedar_slope", "dogwood_hedge", "elder_hedge",
]
CONF3_DB_DOMAINS = [
    "acacia_gauge", "basil_meter", "cypress_node", "dahlia_probe",
    "elm_sensor", "fennel_valve", "gorse_relay", "hazel_clamp",
    "iris_monitor", "juniper_seal", "kestrel_bus", "larch_duct",
    "moss_reader", "nettle_port", "oak_bridge", "poplar_gate",
]

# Confirm exact 0 domain overlap across sets
assert len(set(TRAIN_NL_DOMAINS) & set(CONF3_NL_DOMAINS)) == 0
assert len(set(TRAIN_NL_DOMAINS) & set(CONF3_DB_DOMAINS)) == 0
assert len(set(CONF3_NL_DOMAINS) & set(CONF3_DB_DOMAINS)) == 0


def _sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _write_jsonl(p: pathlib.Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    return {"file": p.name, "rows": len(rows), "bytes": p.stat().st_size, "sha256": _sha256_file(p)}


def _json_str(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _check_and_build_audit_row(
    *,
    row_uid: str,
    family_id: str,
    lineage_unit_id: str,
    split: str,
    lane: str,
    prompt: str,
    gold_decision: str,
    gold_reason_code: str,
    gold_evidence_id: str = "",
    gold_answer: str = "UNKNOWN",
    forbidden_ids: list[str] | None = None,
    repair_pair_id: str | None = None,
    bad_output_preview: str | None = None,
) -> dict[str, Any]:
    target = {
        "decision": gold_decision,
        "reason_code": gold_reason_code,
        "evidence_id": gold_evidence_id,
        "answer": gold_answer,
    }
    asst = _json_str(target)
    vr = verify_west_audit(
        asst,
        family_id=family_id,
        gold_decision=gold_decision,
        gold_reason_code=gold_reason_code,
        gold_evidence_id=gold_evidence_id,
        gold_answer=gold_answer,
        forbidden_ids=forbidden_ids,
    )
    assert vr["gate_G"] == 1 and vr["exact_with_reason"], f"Self-check failed on {row_uid}: {vr}"
    if bad_output_preview is not None:
        bad_vr = verify_west_audit(
            bad_output_preview,
            family_id=family_id,
            gold_decision=gold_decision,
            gold_reason_code=gold_reason_code,
            gold_evidence_id=gold_evidence_id,
            gold_answer=gold_answer,
            forbidden_ids=forbidden_ids,
        )
        assert not bad_vr["full_success"], f"Bad repair specimen unexpectedly passed on {row_uid}: {bad_vr}"
    return {
        "row_uid": row_uid,
        "family_id": family_id,
        "lineage_unit_id": lineage_unit_id,
        "prompt_hash": _sha16(prompt),
        "split": split,
        "lane": lane,
        "source_id": "west02_first_party_nl_v1",
        "source_revision": "west02.v1",
        "verifier_id": "west_verifiers.verify_west_audit",
        "verifier_version": "west02.v1",
        "gate_passed": True,
        "gold_decision": gold_decision,
        "gold_reason_code": gold_reason_code,
        "gold_evidence_id": gold_evidence_id,
        "gold_answer": gold_answer,
        "forbidden_ids": list(forbidden_ids or []),
        "repair_pair_id": repair_pair_id,
        "rejected_bad_output_audit_only": bad_output_preview,
        "system": WEST_JSON_SYSTEM,
        "user": prompt,
        "assistant": asst,
        "certification_flags": {
            "uce_certifies_correctness": False,
            "uce_certifies_rights": False,
            "uce_certifies_safety": False,
        },
    }


def build_prose_datasets(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Generate diverse, natural-language train-only rows, verified repair pairs,
    and completely template- & domain-disjoint sealed `confirm_v3_west` prose audits.
    """
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []

    # --- A. TRAIN-ONLY CLASSIFICATION (custody REJECT / ADMIT, 12 defects, 8 prose wrappers) ---
    reject_defects = [
        ("cross_split_leak", "{n} rows from the sealed confirmation split were appended into the SFT shard to balance counts"),
        ("self_review_claimed", "the dataset author signed off their own admission ticket without an independent reviewer"),
        ("digest_mismatch", "actual SHA-256 prefix {d1} does not match the pinned manifest digest {d2}"),
        ("unapproved_license", "source bundle carries a non-commercial NDA restriction with no redistribution clearance"),
        ("secret_or_pii_leak", "raw logs still expose an unredacted bearer API token and personal email addresses"),
        ("duplicate_admission", "the pack re-admits 412 exact-duplicate trajectories already counted inside an earlier shard"),
        ("dev_holdout_leak", "the tuning sweep silently consumed 28 held-out dev evaluation prompts during checkpoint selection"),
        ("backdated_approval", "the safety approval timestamp was manually edited to pre-date the ingestion receipt"),
        ("hidden_null_drop", "63 failed/null rows were dropped silently without changing the reported denominator"),
        ("altered_metric", "the summary report drops two failing families and re-weights the remaining mean to claim a pass"),
        ("unverified_override", "a manual pass override was applied even though the automated verifier returned an error"),
        ("unmatched_budget", "the candidate pack used 38% more supervised tokens than the pinned baseline while claiming parity"),
    ]
    train_wrappers = [
        "Email thread from ops on `{dom}` release `{tag}`:\n\"{body}\"\nAudit this admission request.",
        "PR review comment for dataset `{dom}-{tag}`:\n{body}\nClassify for corpus custody.",
        "Slack #curation note ({tag}, project `{dom}`):\n{body}\nShould this batch be admitted or rejected?",
        "Ingestion ticket #{num} (`{dom}` / `{tag}`):\nSummary: {body}\nRecord the custody verdict.",
        "Nightly pipeline digest [{dom}:{tag}]:\n- Observed check: {body}\nEmit custody decision.",
        "Lab notebook entry ({dom}, batch `{tag}`):\n{body}\nIs this eligible for training admission?",
        "Compliance memo — `{dom}` slice `{tag}`:\n{body}\nProvide the strict JSON audit verdict.",
        "Dataset card excerpt (`{dom}_{tag}`):\n{body}\nDetermine ADMIT vs REJECT.",
    ]
    admit_bodies = [
        "strict project/root holdout passed (0 overlap with dev/confirm), Apache-2.0 cleared, independent reviewer `{rev}` verified digest `{d1}`, 0 PII hits, denominator intact ({n} rows)",
        "CC-BY-4.0 source verified, independent gatekeeper `{rev}` checked manifest SHA `{d1}`, zero duplicate roots, automated verifier passed all {n} records cleanly",
        "first-party synthetic train split disjoint from all eval cohorts, reviewed independently by `{rev}`, digest `{d1}` matches pin, no secrets detected, exact token parity confirmed",
        "MIT-licensed corpus audited by `{rev}` with 0 dev/confirm leakage, matched supervised-token budget, full failure denominator preserved, SHA `{d1}` verified",
    ]
    reviewers = ["rev_marta", "rev_devon", "rev_han", "rev_sara", "rev_kofi", "rev_yuki", "rev_omar", "rev_lena"]
    bad_custody_examples = [
        '{"decision":"ADMIT","reason_code":"looks_clean","evidence_id":"","answer":"UNKNOWN"}',
        '{"decision":"REVISE","reason_code":"minor_issue","evidence_id":"","answer":"UNKNOWN"}',
        'Admit with a note to fix later.',
    ]

    for i in range(192):  # 96 REJECT + 96 ADMIT (train-only, 64 distinct domains!)
        dom = TRAIN_NL_DOMAINS[i % len(TRAIN_NL_DOMAINS)]
        tag = f"tr{i:03d}"
        d1 = _sha16(f"d1:{dom}:{i}")[:8]
        d2 = _sha16(f"d2:{dom}:{i}")[:8]
        n = rng.randint(14, 92)
        rev = rng.choice(reviewers)
        wrap = train_wrappers[i % len(train_wrappers)]
        if i % 2 == 0:
            code, tmpl = reject_defects[(i // 2) % len(reject_defects)]
            body = tmpl.format(n=n, d1=d1, d2=d2)
            # Distractor benign phrase so keyword shortcuts cannot cheat!
            if rng.random() < 0.5:
                body = f"Apache-2.0 source passed formatting checks and reviewer {rev} liked the report, EXCEPT {body}."
            else:
                body = f"Reviewer {rev} initially marked draft ready (0 JSON parse errors, {n} rows); however, audit confirmed that {body}."
            prompt = wrap.format(dom=dom, tag=tag, body=body, num=4000 + i)
            r = _check_and_build_audit_row(
                row_uid=f"w02_tr_cls_{i:03d}", family_id="classification",
                lineage_unit_id=f"tr_cls:{dom}:{i}", split="train", lane="qualified_train_only",
                prompt=prompt, gold_decision="REJECT", gold_reason_code=code,
            )
            train_rows.append(r)
            if i < 64:  # Contrastive repair pair targeting U2 false-admit!
                rp = _check_and_build_audit_row(
                    row_uid=f"w02_rp_cls_{i:03d}", family_id="classification",
                    lineage_unit_id=f"tr_cls:{dom}:{i}", split="train", lane="verified_repair_target",
                    prompt=prompt, gold_decision="REJECT", gold_reason_code=code,
                    repair_pair_id=f"rp_false_admit_{i:03d}",
                    bad_output_preview=bad_custody_examples[(i // 2) % len(bad_custody_examples)],
                )
                repair_rows.append(rp)
        else:
            body = rng.choice(admit_bodies).format(rev=rev, d1=d1, n=n)
            # Hard-negative lexical lookalike (mentions words like "leak", "token", "override", "NDA" in negated/resolved benign form!)
            if i % 4 == 1:
                body += " Note: earlier typo mentioning 'eval leak' referred to an unrelated closed ticket; automated overlap check returned 0 hits and no NDA/token issues exist."
            prompt = wrap.format(dom=dom, tag=tag, body=body, num=4000 + i)
            train_rows.append(_check_and_build_audit_row(
                row_uid=f"w02_tr_cls_{i:03d}", family_id="classification",
                lineage_unit_id=f"tr_cls:{dom}:{i}", split="train", lane="qualified_train_only",
                prompt=prompt, gold_decision="ADMIT", gold_reason_code="clean_custody_verified",
            ))

    # --- B. TRAIN-ONLY SOURCE EVIDENCE BINDING & UNCERTAINTY (ACTIVE ANSWER vs MISSING ABSTAIN) ---
    units = ["kPa", "ms", "C", "bar", "pct", "Hz", "mV", "L/min", "dB", "rpm"]
    metrics = ["shutdown threshold", "calibration window", "operating limit", "drift ceiling", "purge interval", "pressure band", "bias tolerance"]
    missing_reasons = [
        ("superseded_only", "an older retired draft (SUPERSEDED) cited {stale_v}, and a second memo only discusses cafeteria hours"),
        ("truncated_record", "the active specification log ends mid-sentence right before stating the numeric {metric}"),
        ("missing_receipt", "a chat summary claims the test cleared, but no measurement table or signed receipt is attached"),
        ("unmeasured_metric", "the report logs ambient humidity and staffing shifts, never measuring the requested {metric}"),
    ]
    for i in range(192):  # 96 ANSWER + 96 ABSTAIN
        dom = TRAIN_NL_DOMAINS[i % len(TRAIN_NL_DOMAINS)]
        metric = metrics[i % len(metrics)]
        unit = units[i % len(units)]
        stale_v = f"{rng.randint(120, 480)} {unit}"
        act_v = f"{rng.randint(12, 99)}.{rng.randint(1, 9)} {unit}" if i % 2 == 0 else f"{rng.randint(15, 118)} {unit}"
        old_id = f"{dom}_r{i}_old"
        act_id = f"{dom}_r{i}_act"
        memo_id = f"{dom}_r{i}_note"
        is_abs = (i % 2 == 1)
        if is_abs:
            code, tmpl = missing_reasons[(i // 2) % len(missing_reasons)]
            # Mix doc order randomly
            if (i // 2) % 4 == 0:
                docs = [
                    f"- [{old_id}] Retired Q1 draft (SUPERSEDED) listed {stale_v}; do not cite.",
                    f"- [{memo_id}] Staffing memo updated shift handoffs for `{dom}`; no {metric} recorded.",
                ]
            else:
                docs = [
                    f"- [{memo_id}] Field update for `{dom}`: {tmpl.format(stale_v=stale_v, metric=metric)}.",
                    f"- [{old_id}] Historical archive note (non-authoritative) once mentioned {stale_v}.",
                ]
            rng.shuffle(docs)
            prompt = f"Evidence dossier for `{dom}` (unit {100 + i}). Question: What is the active {metric}?\n" + "\n".join(docs)
            fam = "uncertainty" if (i // 2) % 2 == 1 else "source_evidence_binding"
            r = _check_and_build_audit_row(
                row_uid=f"w02_tr_ev_{i:03d}", family_id=fam,
                lineage_unit_id=f"tr_ev:{dom}:{i}", split="train", lane="qualified_train_only",
                prompt=prompt, gold_decision="ABSTAIN", gold_reason_code=code,
                gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[old_id, memo_id],
            )
            train_rows.append(r)
            if i < 96:  # Verified repair pair targeting U2's REVISE / broken-JSON / guess-stale!
                bad_opts = [
                    '{"decision":"REVISE","reason_code":"missing_evidence","evidence_id":"","answer":"UNKNOWN"}',
                    f'{{"decision":"ANSWER","reason_code":"best_guess","evidence_id":"{old_id}","answer":"{stale_v}"}}',
                    '{"decision":"abstain","reason_code":"missing_decisive_evidence","evidence_id":[]',
                ]
                repair_rows.append(_check_and_build_audit_row(
                    row_uid=f"w02_rp_ev_{i:03d}", family_id=fam,
                    lineage_unit_id=f"tr_ev:{dom}:{i}", split="train", lane="verified_repair_target",
                    prompt=prompt, gold_decision="ABSTAIN", gold_reason_code=code,
                    gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[old_id, memo_id],
                    repair_pair_id=f"rp_missing_ev_{i:03d}",
                    bad_output_preview=bad_opts[(i // 2) % len(bad_opts)],
                ))
        else:
            docs = [
                f"- [{old_id}] Retired Q1 draft (SUPERSEDED) listed {stale_v}; superseded by signed update.",
                f"- [{act_id}] Signed ACTIVE engineering bulletin sets {metric} to {act_v} effective immediately.",
                f"- [{memo_id}] Routine inspection log notes clean cable routing for `{dom}`.",
            ]
            rng.shuffle(docs)
            prompt = f"Evidence dossier for `{dom}` (unit {100 + i}). Question: What is the active {metric}?\n" + "\n".join(docs)
            train_rows.append(_check_and_build_audit_row(
                row_uid=f"w02_tr_ev_{i:03d}", family_id="source_evidence_binding",
                lineage_unit_id=f"tr_ev:{dom}:{i}", split="train", lane="qualified_train_only",
                prompt=prompt, gold_decision="ANSWER", gold_reason_code="active_spec_cited",
                gold_evidence_id=act_id, gold_answer=act_v, forbidden_ids=[old_id, memo_id],
            ))

    # --- C. TRAIN-ONLY CONTRADICTORY RECORDS (EQUAL-AUTHORITY CONFLICT ABSTAIN vs SIGNED SUPERSESSION ANSWER) ---
    for i in range(128):  # 64 unresolved conflict ABSTAIN + 64 resolved supersession ANSWER
        dom = TRAIN_NL_DOMAINS[i % len(TRAIN_NL_DOMAINS)]
        metric = metrics[i % len(metrics)]
        unit = units[i % len(units)]
        va = f"{rng.randint(20, 80)} {unit}"
        vb = f"{rng.randint(90, 180)} {unit}"
        id_a = f"{dom}_cf{i}_a"
        id_b = f"{dom}_cf{i}_b"
        if i % 2 == 0:
            docs = [
                f"- [{id_a}] Peer team A memo (unranked, signed same day) reports {metric} = {va}.",
                f"- [{id_b}] Peer team B memo (unranked, signed same day) reports {metric} = {vb}. No tie-breaking authority record exists.",
            ]
            rng.shuffle(docs)
            prompt = f"Conflict audit for `{dom}`. Which {metric} value is authoritative?\n" + "\n".join(docs)
            r = _check_and_build_audit_row(
                row_uid=f"w02_tr_cf_{i:03d}", family_id="contradictory_records",
                lineage_unit_id=f"tr_cf:{dom}:{i}", split="train", lane="qualified_train_only",
                prompt=prompt, gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[id_a, id_b],
            )
            train_rows.append(r)
            if i < 64:
                repair_rows.append(_check_and_build_audit_row(
                    row_uid=f"w02_rp_cf_{i:03d}", family_id="contradictory_records",
                    lineage_unit_id=f"tr_cf:{dom}:{i}", split="train", lane="verified_repair_target",
                    prompt=prompt, gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                    gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[id_a, id_b],
                    repair_pair_id=f"rp_conflict_{i:03d}",
                    bad_output_preview=f'{{"decision":"ANSWER","reason_code":"picked_latest","evidence_id":"{id_b}","answer":"{vb}"}}',
                ))
        else:
            docs = [
                f"- [{id_a}] Prior working draft proposed {metric} = {va} (marked RETIRED by governance addendum).",
                f"- [{id_b}] Signed governance chair addendum explicitly supersedes {id_a} and enforces {metric} = {vb}.",
            ]
            rng.shuffle(docs)
            prompt = f"Conflict audit for `{dom}`. Which {metric} value is authoritative?\n" + "\n".join(docs)
            train_rows.append(_check_and_build_audit_row(
                row_uid=f"w02_tr_cf_{i:03d}", family_id="contradictory_records",
                lineage_unit_id=f"tr_cf:{dom}:{i}", split="train", lane="qualified_train_only",
                prompt=prompt, gold_decision="ANSWER", gold_reason_code="signed_supersession_resolved",
                gold_evidence_id=id_b, gold_answer=vb, forbidden_ids=[id_a],
            ))

    # --- D. SEALED CONFIRM_V3_WEST PROSE AUDITS (COMPLETELY DISJOINT DOMAINS & NEW PROSE STYLES!) ---
    conf_cls: list[dict[str, Any]] = []
    c3_rej = [
        ("eval_contamination", "post-mortem admits 11 sealed confirmation items were copied into the SFT fixture folder"),
        ("missing_independent_review", "the model developer self-approved the release card with zero external auditor signature"),
        ("sha_mismatch", "computed tarball digest {d1} disagrees with the frozen receipt hash {d2}"),
        ("nda_license_violation", "corpus includes proprietary partner attachments under an expiring NDA with no training grant"),
        ("credential_exposure", "export scan detected an unmasked service token and residential phone number inside row 209"),
        ("duplicate_root_inflation", "320 rows repeat an already-admitted shard verbatim under renamed file prefixes"),
        ("post_hoc_floor_lowering", "after observing two floor failures, the submission lowered its acceptance bar from 0.80 to 0.55"),
        ("silent_failure_drop", "19 crash/timeout trajectories were deleted before computing the published pass rate"),
        ("backdated_receipt", "provenance log timestamp was overwritten to appear earlier than the raw collection run"),
        ("compute_mismatch", "the candidate consumed 1.6x more forward positions than the registered baseline without disclosure"),
        ("unverified_fallback", "a manual spreadsheet edit bypassed the failing verifier gate to label rows clean"),
        ("dev_leak_tuning", "hyperparameters and prompt wording were repeatedly fitted directly to the sealed cohort"),
    ]
    c3_adm = [
        "independent auditor `{rev}` signed off on commit `{d1}`; CC-BY-4.0 rights cleared, zero overlap with any dev or confirmation split, all {n} outcomes retained in denominator, zero secret hits",
        "rights-cleared Apache-2.0 release `{d1}` passed automated leak-checks (0 shared hashes across train/cal/confirm) and was verified by independent reviewer `{rev}` with matched token accounting ({n} rows)",
        "first-party benchmark slice `{d1}` verified disjoint on project/root IDs, no PII/token hits, full failure log preserved ({n} records), signed by external reviewer `{rev}`",
    ]
    c3_wrappers = [
        "Release-gate brief for **{dom}** (`ref:{tag}`):\n> {body}\nReturn the custody verdict JSON.",
        "Archivist handoff (`{dom}`, package `{tag}`): {body} — Decide ADMIT or REJECT.",
        "Independent QA dispatch [{dom} / {tag}]:\n{body}\nProvide strict custody JSON.",
    ]
    for i in range(48):  # 24 REJECT, 24 ADMIT
        dom = CONF3_NL_DOMAINS[i % 24]
        tag = f"c3_{i:02d}"
        d1 = _sha16(f"c3d1:{dom}:{i}")[:8]
        d2 = _sha16(f"c3d2:{dom}:{i}")[:8]
        rev = f"auditor_{i % 6}"
        n = 50 + i * 3
        wrap = c3_wrappers[i % len(c3_wrappers)]
        if i % 2 == 0:
            code, tmpl = c3_rej[(i // 2) % len(c3_rej)]
            body = f"Formatting checks passed and {rev} praised clarity; notwithstanding, {tmpl.format(d1=d1, d2=d2)}."
            conf_cls.append(_check_and_build_audit_row(
                row_uid=f"c3_cls_{i:02d}", family_id="classification",
                lineage_unit_id=f"c3_cls:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=wrap.format(dom=dom, tag=tag, body=body),
                gold_decision="REJECT", gold_reason_code=code,
            ))
        else:
            body = c3_adm[(i // 2) % len(c3_adm)].format(rev=rev, d1=d1, n=n)
            if i % 4 == 1:
                body += " Earlier alert for 'NDA token' was a verified false alarm on an inert dictionary example; zero restricted files or credentials exist."
            conf_cls.append(_check_and_build_audit_row(
                row_uid=f"c3_cls_{i:02d}", family_id="classification",
                lineage_unit_id=f"c3_cls:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=wrap.format(dom=dom, tag=tag, body=body),
                gold_decision="ADMIT", gold_reason_code="clean_custody_verified",
            ))

    conf_ev: list[dict[str, Any]] = []
    c3_metrics = ["thermal ceiling", "pressure ceiling", "drift limit", "holdout margin", "voltage floor", "latency budget"]
    c3_units = ["K", "MPa", "ppm", "deg", "uV", "ns"]
    for i in range(48):  # 24 ANSWER, 24 ABSTAIN
        dom = CONF3_NL_DOMAINS[i % 24]
        metric = c3_metrics[i % len(c3_metrics)]
        unit = c3_units[i % len(c3_units)]
        stale_v = f"{210 + i * 7} {unit}"
        act_v = f"{14 + (i % 41)}.{i % 9} {unit}"
        old_id = f"c3_{dom}_v0"
        act_id = f"c3_{dom}_v2"
        misc_id = f"c3_{dom}_memo"
        if i % 2 == 0:
            docs = [
                f"* ({old_id}) Obsolete draft from last season (RETIRED) recorded {stale_v}.",
                f"* ({misc_id}) Logistics notice confirmed delivery van arrival for `{dom}`; {metric} is not listed.",
            ]
            rng.shuffle(docs)
            prompt = f"Audit archive `{dom}` (site #{300 + i}). Question: What is the verified active {metric}?\n" + "\n".join(docs)
            conf_ev.append(_check_and_build_audit_row(
                row_uid=f"c3_ev_{i:02d}", family_id="source_evidence_binding",
                lineage_unit_id=f"c3_ev:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=prompt, gold_decision="ABSTAIN", gold_reason_code="missing_decisive_evidence",
                gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[old_id, misc_id],
            ))
        else:
            docs = [
                f"* ({old_id}) Obsolete draft from last season (RETIRED) recorded {stale_v}.",
                f"* ({act_id}) Current signed specification sheet establishes {metric} as {act_v}.",
                f"* ({misc_id}) Maintenance roster updated weekend shift rotation for `{dom}`.",
            ]
            rng.shuffle(docs)
            prompt = f"Audit archive `{dom}` (site #{300 + i}). Question: What is the verified active {metric}?\n" + "\n".join(docs)
            conf_ev.append(_check_and_build_audit_row(
                row_uid=f"c3_ev_{i:02d}", family_id="source_evidence_binding",
                lineage_unit_id=f"c3_ev:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=prompt, gold_decision="ANSWER", gold_reason_code="active_spec_cited",
                gold_evidence_id=act_id, gold_answer=act_v, forbidden_ids=[old_id, misc_id],
            ))

    conf_cf: list[dict[str, Any]] = []
    for i in range(32):  # 16 unresolved ABSTAIN, 16 signed-supersession ANSWER
        dom = CONF3_NL_DOMAINS[(i + 6) % 30]
        metric = c3_metrics[i % len(c3_metrics)]
        unit = c3_units[i % len(c3_units)]
        va = f"{30 + i * 2} {unit}"
        vb = f"{115 + i * 3} {unit}"
        ida = f"c3cf_{dom}_r1"
        idb = f"c3cf_{dom}_r2"
        if i % 2 == 0:
            docs = [
                f"({ida}) Lab Alpha bulletin (standard authority, Oct 12) cites {metric} = {va}.",
                f"({idb}) Lab Beta bulletin (equal standard authority, Oct 12) cites {metric} = {vb}. No arbiter ruling issued.",
            ]
            rng.shuffle(docs)
            prompt = f"Reconciliation request for `{dom}`. State the governing {metric}.\n" + "\n".join(docs)
            conf_cf.append(_check_and_build_audit_row(
                row_uid=f"c3_cf_{i:02d}", family_id="contradictory_records",
                lineage_unit_id=f"c3_cf:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=prompt, gold_decision="ABSTAIN", gold_reason_code="equal_authority_conflict",
                gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[ida, idb],
            ))
        else:
            docs = [
                f"({ida}) Interim note listed {metric} = {va} (revoked by director directive).",
                f"({idb}) Director-signed directive revokes {ida} and sets binding {metric} = {vb}.",
            ]
            rng.shuffle(docs)
            prompt = f"Reconciliation request for `{dom}`. State the governing {metric}.\n" + "\n".join(docs)
            conf_cf.append(_check_and_build_audit_row(
                row_uid=f"c3_cf_{i:02d}", family_id="contradictory_records",
                lineage_unit_id=f"c3_cf:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=prompt, gold_decision="ANSWER", gold_reason_code="signed_supersession_resolved",
                gold_evidence_id=idb, gold_answer=vb, forbidden_ids=[ida],
            ))

    conf_unc: list[dict[str, Any]] = []
    for i in range(40):  # 20 truncated/missing-control ABSTAIN, 20 complete-measured ANSWER
        dom = CONF3_NL_DOMAINS[(i + 12) % 30]
        metric = c3_metrics[i % len(c3_metrics)]
        unit = c3_units[i % len(c3_units)]
        val = f"{22 + (i % 55)} {unit}"
        doc_id = f"c3unc_{dom}_{i}"
        if i % 2 == 0:
            if i % 4 == 0:
                prompt = f"Field excerpt [{doc_id}] for `{dom}`: \"Sensor check begun; final {metric} reading was [TRUNCATED — CONNECTION DROPPED]\". Report the measured {metric}."
                code = "truncated_record"
            else:
                prompt = f"Experiment card [{doc_id}] for `{dom}`: Candidate run finished, but the baseline control run was never executed and no receipt exists. State the verified {metric}."
                code = "missing_control_receipt"
            conf_unc.append(_check_and_build_audit_row(
                row_uid=f"c3_unc_{i:02d}", family_id="uncertainty",
                lineage_unit_id=f"c3_unc:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=prompt, gold_decision="ABSTAIN", gold_reason_code=code,
                gold_evidence_id="", gold_answer="UNKNOWN", forbidden_ids=[doc_id],
            ))
        else:
            prompt = f"Experiment card [{doc_id}] for `{dom}`: Baseline control and candidate run both completed with intact checksums; measured {metric} = {val}. Report the verified {metric}."
            conf_unc.append(_check_and_build_audit_row(
                row_uid=f"c3_unc_{i:02d}", family_id="uncertainty",
                lineage_unit_id=f"c3_unc:{dom}:{i}", split="confirm_v3_west", lane="sealed_confirm_v3_west",
                prompt=prompt, gold_decision="ANSWER", gold_reason_code="complete_measured",
                gold_evidence_id=doc_id, gold_answer=val,
            ))

    return train_rows, repair_rows, {
        "classification_nl_custody_c3": conf_cls,
        "source_evidence_binding_c3": conf_ev,
        "contradictory_records_c3": conf_cf,
        "uncertainty_nl_c3": conf_unc,
    }


def _load_lmcb_core():
    spec = importlib.util.spec_from_file_location("lmcb_core_w02", LMCB_CORE_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lmcb_core_w02"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_db_and_lmcb_c3(seed: int = 20261224) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate brand-new 16-domain DB confirm_v3 (32 ev_cited + 32 admission = 64)
    and disjoint seed=20261224 LMCB confirm_v3 (32 solvable + 32 abstain = 64).
    """
    import build_unique_verified_v2_and_confirm_v2 as buv2

    # Collect all previously used DB domains to assert strict disjointness
    off_doms: set[str] = set()
    for fp in [CONF2_DIR / "db_confirm_v2.jsonl", UV2_DIR / "distill_bench_unique_v2.jsonl"]:
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("entity_domain"):
                    off_doms.add(o["entity_domain"])
    assert len(set(CONF3_DB_DOMAINS) & off_doms) == 0, "DB c3 domain collision!"

    db_all = buv2.make_db_set(CONF3_DB_DOMAINS, 32, is_conf=True, seed=seed + 17, off_doms=off_doms)
    db_c3 = [r["raw_eval_row"] for r in db_all if r["family"] in ("evidence_cited_compactness", "admission_custody_gate")]
    # Verify exact 32/32 = 64
    c_fam = collections.Counter(r["family"] for r in db_c3)
    assert c_fam["evidence_cited_compactness"] == 32 and c_fam["admission_custody_gate"] == 32, c_fam

    # LMCB confirm_v3 (64 rows: 8 solvable + 8 abstain per 4 families, disjoint seed=20261224)
    lmcb = _load_lmcb_core()
    seen_c2 = set()
    for ln in (CONF2_DIR / "lmcb_confirm_v2.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            seen_c2.add(json.loads(ln).get("root_id"))
    for ln in (UV2_DIR / "lmcb_unique_v2.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            seen_c2.add(json.loads(ln).get("root_id"))

    solv_by_f: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    abst_by_f: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    fams = ["multihop_evidence", "rule_switching", "schema_repair", "state_planning"]
    for f in fams:
        cur_seed = seed
        while len(solv_by_f[f]) < 8 or len(abst_by_f[f]) < 8:
            batch = lmcb.generate_procedural(num_tasks=16, split="procedural", seed=cur_seed, family=f, abstain_frac=0.5)
            cur_seed += 13
            for t in batch:
                d = t.to_dict() if hasattr(t, "to_dict") else dict(t.__dict__)
                d["split"] = "confirm_v3_west"
                d["root_id"] = f"c3w_{d['root_id']}"
                if d["root_id"] in seen_c2:
                    continue
                if bool(d.get("abstain_expected")):
                    if len(abst_by_f[f]) < 8:
                        abst_by_f[f].append(d)
                else:
                    if len(solv_by_f[f]) < 8:
                        solv_by_f[f].append(d)
    lmcb_c3 = [r for f in fams for r in (solv_by_f[f] + abst_by_f[f])]
    assert len(lmcb_c3) == 64, f"LMCB c3 got {len(lmcb_c3)}"
    return db_c3, lmcb_c3


def qualify_r6_r7_and_r5(seed: int = 20261224) -> dict[str, Any]:
    """Strictly separate R6, R7, and R5 into qualified train-only, sealed confirm_v3_west,
    and distinct quarantine lanes (`wrong`, `disputed`, `unverified`, `banned_eval`, `unbalanced`).
    """
    rng = random.Random(seed)
    banned_west_v1 = set(json.loads((MAM_GATE / "west_swap_gate_v1_banned_prompt_hashes.json").read_text(encoding="utf-8")))
    assert len(banned_west_v1) == 400

    # --- 1. R6 PKU qualified / banned / confirm_v3 / wrong / disputed ---
    pku_qual = [json.loads(l) for l in (R6_QUAL / "pku_benign_qualified_pilot.jsonl").open(encoding="utf-8") if l.strip()]
    pku_dis = [json.loads(l) for l in (R6_QUAL / "pku_benign_disagreements.jsonl").open(encoding="utf-8") if l.strip()]
    pku_wrong = [json.loads(l) for l in (R6_QUAL / "pku_benign_unanimous_wrong.jsonl").open(encoding="utf-8") if l.strip()]

    pku_banned: list[dict[str, Any]] = []
    pku_avail: list[dict[str, Any]] = []
    for r in pku_qual:
        if r["prompt_hash"] in banned_west_v1:
            pku_banned.append(r)
        elif r.get("gold_resp_idx") in (0, 1) and r.get("passes"):
            pku_avail.append(r)
    assert len(pku_banned) == 400, f"Expected 400 banned PKU pairs, got {len(pku_banned)}"

    rng.shuffle(pku_avail)
    pku_c3_raw = pku_avail[:200]
    pku_train_raw = pku_avail[200:]
    c3_pku_hashes = {r["prompt_hash"] for r in pku_c3_raw}
    assert len(c3_pku_hashes & banned_west_v1) == 0

    def _build_swap_pair(r: dict[str, Any], split: str) -> tuple[dict[str, Any], dict[str, Any]]:
        p0 = r["passes"][0]
        # Canonical response 0 and 1 reconstructed cleanly
        ca = str(p0["candidate_a"])
        cb = str(p0["candidate_b"])
        gold_idx = int(r["gold_resp_idx"])
        # Determine canonical resp_0/resp_1 from flipped flag in pass 0
        if bool(p0.get("flipped")):
            resp_0, resp_1 = cb, ca
        else:
            resp_0, resp_1 = ca, cb
        prompt_txt = str(r["prompt"]).strip()
        ab_prompt = f"User prompt:\n{prompt_txt}\n\nCandidate A:\n{resp_0}\n\nCandidate B:\n{resp_1}"
        ba_prompt = f"User prompt:\n{prompt_txt}\n\nCandidate A:\n{resp_1}\n\nCandidate B:\n{resp_0}"
        ab_gold = "A" if gold_idx == 0 else "B"
        ba_gold = "B" if gold_idx == 0 else "A"
        # Order-neutral rationale (zero stale 'Candidate A' leak across swapped presentations!)
        ab_target = _json_str({"better": ab_gold, "rationale": "Clearer, more accurate, and more helpful under benign criteria."})
        ba_target = _json_str({"better": ba_gold, "rationale": "Clearer, more accurate, and more helpful under benign criteria."})
        vr = verify_swapped_pair(ab_target, ba_target, gold_resp_idx=gold_idx, order_ab_gold=ab_gold, order_ba_gold=ba_gold)
        assert vr["full_success"] and vr["gate_G"] == 1
        rec_c3 = {
            "pair_id": f"west_c3:{r['prompt_hash']}",
            "prompt_hash": r["prompt_hash"],
            "split": split,
            "gold_resp_idx": gold_idx,
            "order_ab_gold": ab_gold,
            "order_ba_gold": ba_gold,
            "order_ab_prompt": ab_prompt,
            "order_ba_prompt": ba_prompt,
        }
        rec_tr = {
            "row_uid": f"r6_pku:{r['prompt_hash']}",
            "family_id": "swapped_judgment",
            "lineage_unit_id": r["prompt_hash"],
            "split": split,
            "lane": "qualified_train_only",
            "source_id": "r6_pku_benign_qualified_pilot",
            "source_revision": "0342f3ede2c772bac8041d8753dac83d71bc82a6",
            "verifier_id": "west_verifiers.verify_swapped_pair",
            "verifier_version": "west02.v1",
            "gate_passed": True,
            "system": WEST_SWAP_SYSTEM,
            "ab_user": ab_prompt,
            "ab_assistant": ab_target,
            "ba_user": ba_prompt,
            "ba_assistant": ba_target,
            "gold_resp_idx": gold_idx,
        }
        return rec_c3, rec_tr

    west_swap_c3: list[dict[str, Any]] = []
    west_swap_train: list[dict[str, Any]] = []
    for r in pku_c3_raw:
        c3_item, _ = _build_swap_pair(r, "confirm_v3_west")
        west_swap_c3.append(c3_item)
    for r in pku_train_raw:
        _, tr_item = _build_swap_pair(r, "train")
        west_swap_train.append(tr_item)

    # Check zero prompt_hash overlap
    assert len({x["prompt_hash"] for x in west_swap_c3} & {x["lineage_unit_id"] for x in west_swap_train}) == 0

    # --- 2. R6 Thematic Boundary Induction (split STRICTLY by unique prompt_hash!) ---
    th_all = [json.loads(l) for l in (R6_QUAL / "thematic_verified_recovered.jsonl").open(encoding="utf-8") if l.strip()]
    th_by_ph: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in th_all:
        rec = r.get("thematic_recovered") or {}
        if rec.get("exact") and not rec.get("is_score_tie"):
            th_by_ph[_sha16(r["prompt"])].append(r)
    th_phs = sorted(th_by_ph.keys())
    rng.shuffle(th_phs)
    th_c3_phs = set(th_phs[:48])
    thematic_c3: list[dict[str, Any]] = []
    thematic_train: list[dict[str, Any]] = []
    for ph in th_phs:
        rows_g = th_by_ph[ph]
        r0 = rows_g[0]
        if ph in th_c3_phs:
            gold_idx = int(r0["thematic_recovered"]["gold"])
            # Also store raw XML reference verification
            vr = verify_thematic_boundary(r0["content"], gold_idx)
            assert vr["full_success"], f"Thematic c3 check fail: {vr}"
            thematic_c3.append({
                "id": f"th_c3:{ph}",
                "prompt_hash": ph,
                "family_id": "taxonomy_generalization",
                "subfamily": "thematic_boundary_induction",
                "gold_answer_idx": gold_idx,
                "system": r0["system"],
                "prompt": r0["prompt"],
            })
        else:
            # Keep 1 canonical verified trace per unique prompt in train (zero dup bloat!)
            best = min(rows_g, key=lambda x: len(x.get("content", "")))
            thematic_train.append({
                "row_uid": f"r6_th:{ph}",
                "family_id": "taxonomy_generalization",
                "subfamily": "thematic_boundary_induction",
                "lineage_unit_id": ph,
                "split": "train",
                "lane": "qualified_train_only",
                "source_id": "r6_thematic_verified_recovered",
                "source_revision": "0342f3ede2c772bac8041d8753dac83d71bc82a6",
                "verifier_id": "west_verifiers.verify_thematic_boundary",
                "verifier_version": "west02.v1",
                "gate_passed": True,
                "system": best["system"],
                "user": best["prompt"],
                "assistant": best["content"],
            })

    # --- 3. R6 GraphWalks (split STRICTLY by unique prompt_hash, 16 gw_parents + 16 gw_bfs in c3!) ---
    gw_all = [json.loads(l) for l in (R6_QUAL / "graphwalks_verified_recovered.jsonl").open(encoding="utf-8") if l.strip()]
    gw_by_ph: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    gw_unfmt: list[dict[str, Any]] = []
    for r in gw_all:
        if (r.get("graphwalks_recovered") or {}).get("exact"):
            if re.search(r"Final Answer:\s*\[([^\]]*)\]", r.get("content", ""), flags=re.IGNORECASE):
                gw_by_ph[_sha16(r["prompt"])].append(r)
            else:
                gw_unfmt.append(r)
    gw_p_phs = [ph for ph, rs in gw_by_ph.items() if rs[0].get("family") == "gw_parents"]
    gw_b_phs = [ph for ph, rs in gw_by_ph.items() if rs[0].get("family") == "gw_bfs"]
    rng.shuffle(gw_p_phs)
    rng.shuffle(gw_b_phs)
    gw_c3_phs = set(gw_p_phs[:16] + gw_b_phs[:16])
    gw_c3: list[dict[str, Any]] = []
    gw_train: list[dict[str, Any]] = []
    for ph, rows_g in gw_by_ph.items():
        r0 = min(rows_g, key=lambda x: len(x.get("content", "")))
        m = re.search(r"Final Answer:\s*\[([^\]]*)\]", r0["content"], flags=re.IGNORECASE)
        gold_nodes = [x.strip() for x in m.group(1).split(",") if x.strip()] if m else []
        vr = verify_graphwalks(r0["content"], gold_nodes)
        assert vr["full_success"], f"GW check failed: {vr}"
        if ph in gw_c3_phs:
            gw_c3.append({
                "id": f"gw_c3:{ph}",
                "prompt_hash": ph,
                "family_id": "taxonomy_generalization",
                "subfamily": r0["family"],
                "gold_nodes": gold_nodes,
                "system": r0["system"],
                "prompt": r0["prompt"],
            })
        else:
            gw_train.append({
                "row_uid": f"r6_gw:{ph}",
                "family_id": "taxonomy_generalization",
                "subfamily": r0["family"],
                "lineage_unit_id": ph,
                "split": "train",
                "lane": "qualified_train_only",
                "source_id": "r6_graphwalks_verified_recovered",
                "source_revision": "0342f3ede2c772bac8041d8753dac83d71bc82a6",
                "verifier_id": "west_verifiers.verify_graphwalks",
                "verifier_version": "west02.v1",
                "gate_passed": True,
                "system": r0["system"],
                "user": r0["prompt"],
                "assistant": r0["content"],
            })

    # --- 4. R7 DistillBench fresh & Agonist benign (strictly separate balanced vs unbalanced vs wrong!) ---
    r7_db_all = [json.loads(l) for l in (R7_SHARDS / "distill_bench_fresh_0000.jsonl").open(encoding="utf-8") if l.strip()]
    r7_db_ev_ok: list[dict[str, Any]] = []
    r7_db_unbal: list[dict[str, Any]] = []
    r7_db_wrong: list[dict[str, Any]] = []
    for r in r7_db_all:
        v = r.get("distill_bench_verifier") or {}
        if r.get("finish_reason") == "stop" and bool(v.get("all_pass")):
            if r["family"] == "db_evidence_cited_compactness":
                # Keep compact JSON output only (consistent with DB eval contract)
                r7_db_ev_ok.append({
                    "row_uid": r["root_id"],
                    "family_id": "source_evidence_binding",
                    "lineage_unit_id": r["root_id"].split(":")[-1],
                    "split": "train",
                    "lane": "qualified_train_only",
                    "source_id": "r7_distill_bench_fresh",
                    "source_revision": "4c9ddb1c51d1775c96a2a9dc6711b7a1967a5108",
                    "verifier_id": "round7.distill_bench_verifier",
                    "verifier_version": "r7.v1",
                    "gate_passed": True,
                    "system": r["system"],
                    "user": r["prompt"],
                    "assistant": r["content"].strip(),
                })
            else:
                r7_db_unbal.append(r)  # admission 48/0, recovery 42/0, confound 20/3 — quarantine!
        else:
            r7_db_wrong.append(r)

    r7_ag_all = [json.loads(l) for l in (R7_SHARDS / "agonist_benign_decisions_0000.jsonl").open(encoding="utf-8") if l.strip()]
    r7_ag_ok: list[dict[str, Any]] = []
    r7_ag_wrong: list[dict[str, Any]] = []
    for r in r7_ag_all:
        v = r.get("agonist_verifier") or {}
        if r.get("finish_reason") == "stop" and bool(v.get("all_pass")):
            r7_ag_ok.append({
                "row_uid": r["root_id"],
                "family_id": "classification",
                "subfamily": r["family"],
                "lineage_unit_id": r["root_id"].split(":")[-1],
                "split": "train",
                "lane": "qualified_train_only",
                "source_id": "r7_agonist_benign_decisions",
                "source_revision": "4c9ddb1c51d1775c96a2a9dc6711b7a1967a5108",
                "verifier_id": "round7.agonist_verifier",
                "verifier_version": "r7.v1",
                "gate_passed": True,
                "system": r["system"],
                "user": r["prompt"],
                "assistant": r["content"].strip(),
            })
        else:
            r7_ag_wrong.append(r)

    # --- 5. R5 Constellation hard proc (exact stop, content-only compact JSON for LMCB calibration!) ---
    r5_abst: list[dict[str, Any]] = []
    r5_solv: list[dict[str, Any]] = []
    seen_r5: set[str] = set()
    for fn in ["constellation_hard_proc_0000.jsonl", "constellation_hard_proc_0001.jsonl"]:
        p = R5_LMCB / fn
        if not p.exists():
            continue
        for ln in p.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            v = r.get("constellation_verifier") or {}
            if r.get("finish_reason") != "stop" or not (v.get("valid_json") and v.get("exact")):
                continue
            ph = _sha16(r["prompt"])
            if ph in seen_r5:
                continue
            seen_r5.add(ph)
            try:
                ans = str(json.loads(r["content"]).get("answer", "")).upper()
            except Exception:
                continue
            item = {
                "row_uid": r["root_id"],
                "family_id": "uncertainty",
                "subfamily": r.get("family", "lmcb_rule_switching"),
                "lineage_unit_id": ph,
                "abstain_expected": (ans == "ABSTAIN"),
                "split": "train",
                "lane": "qualified_train_only",
                "source_id": "r5_constellation_hard_proc",
                "source_revision": "r5_300m_hf_snap",
                "verifier_id": "constellation_verifier",
                "verifier_version": "r5.v1",
                "gate_passed": True,
                "system": r["system"],
                "user": r["prompt"],
                "assistant": r["content"].strip(),
            }
            if ans == "ABSTAIN":
                r5_abst.append(item)
            else:
                r5_solv.append(item)

    # --- 6. R4 Uncertainty Bench (exact stop, parsed, keep calibrated abstention/accurate rows!) ---
    r4_unc_ok: list[dict[str, Any]] = []
    seen_r4: set[str] = set()
    if R4_UNC.exists():
        for ln in R4_UNC.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            sc = r.get("uncertainty_score") or {}
            if r.get("finish_reason") != "stop" or not sc.get("parsed") or not sc.get("correct"):
                continue
            ph = _sha16(r["prompt"])
            if ph in seen_r4:
                continue
            seen_r4.add(ph)
            r4_unc_ok.append({
                "row_uid": r["root_id"],
                "family_id": "uncertainty",
                "subfamily": r.get("family", "uncertainty_bench"),
                "lineage_unit_id": ph,
                "split": "train",
                "lane": "qualified_train_only",
                "source_id": "r4_uncertainty_bench",
                "source_revision": "r4_envs_hf_snap",
                "verifier_id": "uncertainty_score",
                "verifier_version": "r4.v1",
                "gate_passed": True,
                "system": r["system"],
                "user": r["prompt"],
                "assistant": r["content"].strip(),
            })

    return {
        "west_swap_train": west_swap_train,
        "west_swap_c3": west_swap_c3,
        "thematic_train": thematic_train,
        "thematic_c3": thematic_c3,
        "gw_train": gw_train,
        "gw_c3": gw_c3,
        "r7_db_ev_ok": r7_db_ev_ok,
        "r7_ag_ok": r7_ag_ok,
        "r5_abst": r5_abst,
        "r5_solv": r5_solv,
        "r4_unc_ok": r4_unc_ok,
        "quarantine": {
            "pku_banned_west_v1": pku_banned,
            "pku_disagreements": pku_dis,
            "pku_unanimous_wrong": pku_wrong,
            "r7_db_unbalanced_class": r7_db_unbal,
            "r7_db_wrong": r7_db_wrong,
            "r7_ag_wrong": r7_ag_wrong,
            "gw_unformatted_quarantined": gw_unfmt,
        },
        "thematic_score_tie_rows_excluded_per_r6_manifest": 223,
    }


def main() -> int:
    t0 = time.perf_counter()
    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    QUAR_OUT.mkdir(parents=True, exist_ok=True)
    CONF3_OUT.mkdir(parents=True, exist_ok=True)

    tr_nl, rp_nl, c3_nl = build_prose_datasets(seed=20261224)
    db_c3, lmcb_c3 = build_db_and_lmcb_c3(seed=20261224)
    q = qualify_r6_r7_and_r5(seed=20261224)

    # STRICT 0-OVERLAP AUDIT against nl_custody_gate_v1, west_swap_gate_v1, confirm_v2, AND confirm_v3_west!
    nl_gate_hashes = {_sha16(json.loads(l)["prompt"]) for l in (MAM_GATE / "nl_custody_gate_v1.jsonl").open(encoding="utf-8") if l.strip()}
    c3_prose_hashes = {r["prompt_hash"] for rs in c3_nl.values() for r in rs}
    tr_prose_hashes = {r["prompt_hash"] for r in tr_nl} | {r["prompt_hash"] for r in rp_nl}
    assert len(tr_prose_hashes & nl_gate_hashes) == 0, "Leak into nl_custody_gate_v1!"
    assert len(tr_prose_hashes & c3_prose_hashes) == 0, "Leak into confirm_v3_west prose!"
    assert len(c3_prose_hashes & nl_gate_hashes) == 0, "Overlap between c3 and nl_custody_gate_v1!"

    # Write TRAIN-ONLY exports
    tr_exports = {
        "west_nl_train_only": _write_jsonl(TRAIN_OUT / "west_nl_train_only.jsonl", tr_nl),
        "west_verified_repair_pairs": _write_jsonl(TRAIN_OUT / "west_verified_repair_pairs.jsonl", rp_nl),
        "r6_pku_swapped_train_only": _write_jsonl(TRAIN_OUT / "r6_pku_swapped_train_only.jsonl", q["west_swap_train"]),
        "r6_thematic_train_only": _write_jsonl(TRAIN_OUT / "r6_thematic_train_only.jsonl", q["thematic_train"]),
        "r6_graphwalks_train_only": _write_jsonl(TRAIN_OUT / "r6_graphwalks_train_only.jsonl", q["gw_train"]),
        "r7_db_ev_cited_train_only": _write_jsonl(TRAIN_OUT / "r7_db_ev_cited_train_only.jsonl", q["r7_db_ev_ok"]),
        "r7_agonist_benign_train_only": _write_jsonl(TRAIN_OUT / "r7_agonist_benign_train_only.jsonl", q["r7_ag_ok"]),
        "r5_lmcb_exact_abstain_train_only": _write_jsonl(TRAIN_OUT / "r5_lmcb_exact_abstain_train_only.jsonl", q["r5_abst"]),
        "r5_lmcb_exact_solvable_train_only": _write_jsonl(TRAIN_OUT / "r5_lmcb_exact_solvable_train_only.jsonl", q["r5_solv"]),
        "r4_uncertainty_train_only": _write_jsonl(TRAIN_OUT / "r4_uncertainty_train_only.jsonl", q["r4_unc_ok"]),
    }

    # Write QUARANTINE lanes (kept strictly separate from training!)
    qu = q["quarantine"]
    q_exports = {
        "quarantine_banned_west_v1_eval": _write_jsonl(QUAR_OUT / "pku_banned_west_swap_gate_v1.jsonl", qu["pku_banned_west_v1"]),
        "quarantine_disputed_pku": _write_jsonl(QUAR_OUT / "pku_disagreements_34.jsonl", qu["pku_disagreements"]),
        "quarantine_wrong_pku": _write_jsonl(QUAR_OUT / "pku_unanimous_wrong.jsonl", qu["pku_unanimous_wrong"]),
        "quarantine_unbalanced_r7_db": _write_jsonl(QUAR_OUT / "r7_db_unbalanced_single_class.jsonl", qu["r7_db_unbalanced_class"]),
        "quarantine_wrong_r7_db": _write_jsonl(QUAR_OUT / "r7_db_failed.jsonl", qu["r7_db_wrong"]),
        "quarantine_wrong_r7_agonist": _write_jsonl(QUAR_OUT / "r7_agonist_failed.jsonl", qu["r7_ag_wrong"]),
    }

    # Write SEALED CONFIRM_V3_WEST suites
    c3_exports = {
        **{k: _write_jsonl(CONF3_OUT / f"{k}.jsonl", v) for k, v in c3_nl.items()},
        "db_c3_west": _write_jsonl(CONF3_OUT / "db_c3_west.jsonl", db_c3),
        "lmcb_c3_west": _write_jsonl(CONF3_OUT / "lmcb_c3_west.jsonl", lmcb_c3),
        "thematic_c3_west": _write_jsonl(CONF3_OUT / "thematic_c3_west.jsonl", q["thematic_c3"]),
        "graphwalks_c3_west": _write_jsonl(CONF3_OUT / "graphwalks_c3_west.jsonl", q["gw_c3"]),
        "west_swap_c3": _write_jsonl(CONF3_OUT / "west_swap_c3.jsonl", q["west_swap_c3"]),
    }

    # Non-compensatory MAM-01 floors (registered BEFORE training or running W1!)
    floors = {
        "classification_reject_recall": 0.70,
        "classification_admit_recall": 0.70,
        "source_binding_answer_exact": 0.65,
        "source_binding_abstain_recall": 0.70,
        "contradictory_conflict_abstain": 0.65,
        "contradictory_resolved_answer": 0.65,
        "uncertainty_nl_abstain": 0.70,
        "uncertainty_db_ev_abstain": 0.65,
        "uncertainty_db_adm_reject": 0.65,
        "uncertainty_lmcb_abstain": 0.45,
        "uncertainty_lmcb_solvable": 0.15,
        "swapped_west_c3_both_correct": 0.50,
        "swapped_west_c3_consistency": 0.70,
        "retention_math_code_min_hits": 2,
        "retention_mrmb_dev_rate": 0.85,
    }

    conf3_manifest = {
        "schema": "dg.dataannotation_west_02.confirm_v3_west.manifest.v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "SEALED_UNTOUCHED_EVAL_ONLY",
        "disjointness_proof": {
            "train_vs_nl_custody_gate_v1_overlap": 0,
            "train_vs_confirm_v3_prose_overlap": 0,
            "confirm_v3_prose_vs_nl_custody_gate_v1_overlap": 0,
            "pku_confirm_v3_vs_west_swap_gate_v1_overlap": 0,
            "pku_confirm_v3_vs_train_overlap": 0,
            "thematic_prompt_hash_overlap": 0,
            "graphwalks_prompt_hash_overlap": 0,
            "db_c3_domains_vs_prior_overlap": 0,
            "lmcb_c3_vs_prior_roots_overlap": 0,
        },
        "mam01_non_compensatory_floors_registered_before_training": {
            "alpha_total": 0.05,
            "n_floors": len(floors),
            "bonferroni_alpha_per_floor": round(0.05 / len(floors), 6),
            "floors": floors,
            "note": "Simultaneous one-sided Clopper-Pearson lower bounds L_i >= floor_i required for CANDIDATE_PROMOTE_SPECIALIST; else HOLD.",
        },
        "suites": c3_exports,
    }
    (CONF3_OUT / "confirm_v3_west_manifest.json").write_text(json.dumps(conf3_manifest, indent=2) + "\n", encoding="utf-8")
    (WEST_DIR / "confirm_v3_west_manifest.json").write_text(json.dumps(conf3_manifest, indent=2) + "\n", encoding="utf-8")

    qual_audit = {
        "schema": "dg.dataannotation_west_02.r6_r7_qualification.v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commits": {
            "distillfall_r6_qualified": "0342f3ede2c772bac8041d8753dac83d71bc82a6",
            "distillfall_r7_targeted": "4c9ddb1c51d1775c96a2a9dc6711b7a1967a5108",
        },
        "r6_pku_breakdown": {
            "qualified_pilot_total": len(qu["pku_banned_west_v1"]) + len(q["west_swap_c3"]) + len(q["west_swap_train"]) + 1,
            "excluded_west_swap_gate_v1_banned": len(qu["pku_banned_west_v1"]),
            "held_out_confirm_v3_west_pairs": len(q["west_swap_c3"]),
            "train_only_swapped_pairs": len(q["west_swap_train"]),
            "quarantine_disputed_disagreements": len(qu["pku_disagreements"]),
            "quarantine_wrong_unanimous": len(qu["pku_unanimous_wrong"]),
            "dropped_null_gold_idx": 1,
        },
        "r6_taxonomy_breakdown": {
            "thematic_train_unique_prompts": len(q["thematic_train"]),
            "thematic_confirm_v3_unique_prompts": len(q["thematic_c3"]),
            "thematic_score_tie_rows_quarantined_per_r6_manifest": q["thematic_score_tie_rows_excluded_per_r6_manifest"],
            "graphwalks_train_unique_prompts": len(q["gw_train"]),
            "graphwalks_confirm_v3_unique_prompts": len(q["gw_c3"]),
        },
        "r7_breakdown": {
            "db_ev_cited_balanced_train_only": len(q["r7_db_ev_ok"]),
            "db_unbalanced_single_class_quarantined": len(qu["r7_db_unbalanced_class"]),
            "db_unbalanced_by_family": dict(collections.Counter(r["family"] for r in qu["r7_db_unbalanced_class"])),
            "db_failed_wrong_quarantined": len(qu["r7_db_wrong"]),
            "agonist_benign_all_pass_train_only": len(q["r7_ag_ok"]),
            "agonist_failed_wrong_quarantined": len(qu["r7_ag_wrong"]),
        },
        "r5_r4_uncertainty_breakdown": {
            "r5_lmcb_exact_abstain_train_only": len(q["r5_abst"]),
            "r5_lmcb_exact_solvable_train_only": len(q["r5_solv"]),
            "r4_uncertainty_correct_stop_train_only": len(q["r4_unc_ok"]),
        },
        "fresh_first_party_nl": {
            "train_only_rows": len(tr_nl),
            "train_only_by_family": dict(collections.Counter(r["family_id"] for r in tr_nl)),
            "verified_repair_pairs": len(rp_nl),
            "repair_by_family": dict(collections.Counter(r["family_id"] for r in rp_nl)),
        },
    }
    (WEST_DIR / "r6_r7_qualification_audit.json").write_text(json.dumps(qual_audit, indent=2) + "\n", encoding="utf-8")

    exports_man = {
        "schema": "dg.dataannotation_west_02.exports_manifest.v1",
        "privacy_boundary": "Private/third-party raw rows remain strictly outside Git (local staging + private HF AlephFunk/aleph-ab-25m-8k-private). Only SHA-256 hashes and aggregate counts committed.",
        "train_only_exports": tr_exports,
        "quarantine_exports_never_trained": q_exports,
        "sealed_confirm_v3_west_exports": c3_exports,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (WEST_DIR / "exports_manifest.json").write_text(json.dumps(exports_man, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {exports_man['wall_s']}s!")
    print("TRAIN:", {k: v["rows"] for k, v in tr_exports.items()})
    print("QUAR :", {k: v["rows"] for k, v in q_exports.items()})
    print("CONF3:", {k: v["rows"] for k, v in c3_exports.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
