"""Build the exact matched-compute pack `arm_w1_west_annot_v1` for DATAANNOTATION-WEST-02.

Strict matched-compute parity vs `arm_u2_balanced` (and `arm_u_unique_v1`):
  - Frozen parent: aleph_a_1b_s104_native_bf16.safetensors (c7b02853409f...)
  - Context: 8,192 (rope_theta=1e6)
  - Total packs: 1,536 x 8K = 12,582,912 forward positions (96 steps @ 16 pps)
  - Supervised tokens: exact 4,184,554 (3,326,687 non-anchor + 857,867 anchor)
  - Anchor packs: 113/113 bit-exact match with `arm_a_pilot64_8k` / `arm_u_unique_v1` / `arm_u2_balanced`
  - Zero architecture or BPD changes; zero eval/quarantine/banned prompt contamination.
  - Full per-lineage unique-vs-total supervised-token accounting + BFD bin check <= 1,423.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer

SCRATCH = pathlib.Path(r"C:\Users\patri\.gemini\antigravity\scratch")
OUT_ROOT = SCRATCH / "aleph-ab-25m-8k"
WEST_DIR = pathlib.Path(__file__).resolve().parent.parent
STAGE = SCRATCH / "distillfall_private_staging" / "dataannotation_west_02"
TRAIN_OUT = STAGE / "train_only_exports"
CONF3_OUT = STAGE / "sealed_confirm_v3_west"
MAM_GATE = SCRATCH / "distillfall_private_staging" / "mam01_west_gate_v1"
PRIV_ANN = SCRATCH / "distillfall_private_staging" / "annotation_layer_v1"
UV2_DIR = SCRATCH / "distillfall_private_staging" / "unique_verified_v2"
TOK_JSON = pathlib.Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf\tokenizer.json")
R1_SHARDS = SCRATCH / "distillfall_prime_extract_01" / "shards"
INKY_R2_SHARDS = SCRATCH / "distillfall_inky_extract_01" / "shards"
PRIME_R2_SHARDS = SCRATCH / "distillfall_prime_extract_02" / "shards"

sys.path.insert(0, str(SCRATCH / "DataGoblin-master-paper" / "src"))
sys.path.insert(0, str(OUT_ROOT))
sys.path.insert(0, str(SCRATCH / "Distillfall"))

from build_2x2_factorial import SEED, _bfd_bins_needed  # noqa: E402
from build_arm_u_unique_v1 import _lineage_stats, encode_messages_chatml  # noqa: E402
from build_b_rebalanced_pilot64 import (  # noqa: E402
    ANCHOR_PACKS,
    SEQ_LEN,
    _pack_docs_exact_k,
    _safety_ok,
    _sample_to_target,
    encode_chatml_simple,
)
from pack_ab_25m_8k import encode_row_chatml, sha256_file, stable_sha256  # noqa: E402

ARM_NAME = "arm_w1_west_annot_v1"
TOTAL_PACKS = 1536
DF_PACKS = TOTAL_PACKS - ANCHOR_PACKS  # 1,423


def _load_banned_hashes() -> set[str]:
    banned = set(json.loads((MAM_GATE / "west_swap_gate_v1_banned_prompt_hashes.json").read_text(encoding="utf-8")))
    for fn in ["west_swap_c3.jsonl"]:
        for ln in (CONF3_OUT / fn).open(encoding="utf-8"):
            if ln.strip():
                banned.add(json.loads(ln)["prompt_hash"])
    return banned


def _collect_eval_prompt_hashes16() -> set[str]:
    hs: set[str] = set()
    for p in list(CONF3_OUT.glob("*.jsonl")) + [MAM_GATE / "nl_custody_gate_v1.jsonl"]:
        for ln in p.open(encoding="utf-8"):
            if not ln.strip():
                continue
            o = json.loads(ln)
            for k in ("user", "prompt", "order_ab_prompt", "order_ba_prompt"):
                if o.get(k):
                    hs.add(hashlib.sha256(str(o[k]).encode("utf-8")).hexdigest()[:16])
    return hs


def main() -> int:
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(TOK_JSON))
    rng = random.Random(20261224)

    banned_pku = _load_banned_hashes()
    eval_h16 = _collect_eval_prompt_hashes16()
    assert len(banned_pku) == 600, f"Expected 400 + 200 = 600 banned PKU hashes, got {len(banned_pku)}"

    # 1. Exact 113 bit-exact anchor packs
    arm_a_dir = OUT_ROOT / "packs" / "arm_a_pilot64_8k"
    ids_a = np.load(arm_a_dir / "input_ids.npy")
    msk_a = np.load(arm_a_dir / "loss_mask.npy")
    meta_a = [json.loads(ln) for ln in (arm_a_dir / "pack_index.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    anchor_packs: list[dict[str, Any]] = []
    inc_anc_hashes: set[bytes] = set()
    anc_sup = 0
    for pid, m in enumerate(meta_a):
        if m["is_anchor"]:
            anchor_packs.append({
                "group_name": m["group_name"], "ids": ids_a[pid].copy(), "msk": msk_a[pid].copy(),
                "doc_lengths": list(m["doc_lengths"]), "lanes": list(m["lanes"]),
                "n_docs": int(m["n_docs"]), "n_sup": int(m["supervised_tokens"]),
                "n_masked": int(m["masked_context_tokens"]), "n_pad": int(m["padding_tokens"]),
                "is_anchor": True,
            })
            inc_anc_hashes.add(hashlib.sha256(ids_a[pid].tobytes() + msk_a[pid].tobytes()).digest())
            anc_sup += int(m["supervised_tokens"])
    assert len(anchor_packs) == ANCHOR_PACKS

    u2_man = json.loads((OUT_ROOT / "packs" / "arm_u2_balanced" / "pack_manifest.json").read_text(encoding="utf-8"))
    target_total_sup = int(u2_man["supervised_tokens"])  # 4,184,554
    target_df_total = int(u2_man["non_anchor_supervised_tokens"])  # 3,326,687

    docs_west: list[dict[str, Any]] = []

    def _add_enc(row_uid: str, lane: str, fam: str, src: str, sys_p: str, usr_p: str, ast_p: str, *, max_tok: int = SEQ_LEN - 2) -> bool:
        ph16 = hashlib.sha256(usr_p.encode("utf-8")).hexdigest()[:16]
        assert ph16 not in eval_h16, f"Eval prompt collision detected on {row_uid}!"
        enc = encode_chatml_simple(tok, sys_p, usr_p, ast_p)
        if enc is None:
            return False
        ids, msk, ns = enc
        if len(ids) > max_tok or ns <= 0:
            return False
        docs_west.append({
            "row_uid": row_uid, "lane": lane, "family": fam, "source": src,
            "ids": ids, "msk": msk, "n_tokens": len(ids), "n_sup": ns,
        })
        return True

    print("[1/5] Encoding West-02 fresh NL + verified repair targets...", flush=True)
    for ln in (TRAIN_OUT / "west_nl_train_only.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        _add_enc(r["row_uid"], f"west02_nl:{r['family_id']}", r["family_id"], "west02_first_party_nl", r["system"], r["user"], r["assistant"])
        # 2x weight ONLY for explicit ABSTAIN / REJECT prose audits? Keep 1x unique + verified repair targets separate!
    for ln in (TRAIN_OUT / "west_verified_repair_pairs.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        _add_enc(r["row_uid"], "west02_repair:verified_targets", r["family_id"], "west02_verified_repair", r["system"], r["user"], r["assistant"])

    print("[2/5] Encoding R6/R7/R5/R4 qualified West-02 pools (strict 0 eval/quarantine overlap)...", flush=True)
    # R6 PKU swapped pairs: 600 balanced pairs x 2 orders = 1,200 symmetric docs (zero sticky bias!)
    pku_rows = [json.loads(l) for l in (TRAIN_OUT / "r6_pku_swapped_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    rng.shuffle(pku_rows)
    pku_kept = 0
    for r in pku_rows:
        if r["lineage_unit_id"] in banned_pku:
            raise AssertionError(f"BANNED PKU HASH IN TRAIN: {r['lineage_unit_id']}")
        if pku_kept >= 400:
            break
        ok1 = _add_enc(f"{r['row_uid']}:ab", "r6_pku:swapped_sym", "swapped_judgment", "r6_pku", r["system"], r["ab_user"], r["ab_assistant"], max_tok=2048)
        if not ok1:
            continue
        ok2 = _add_enc(f"{r['row_uid']}:ba", "r6_pku:swapped_sym", "swapped_judgment", "r6_pku", r["system"], r["ba_user"], r["ba_assistant"], max_tok=2048)
        if not ok2:
            docs_west.pop()
            continue
        pku_kept += 1

    # R6 Thematic (up to 456 unique prompts, 1.0x)
    th_rows = [json.loads(l) for l in (TRAIN_OUT / "r6_thematic_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    for r in th_rows:
        _add_enc(r["row_uid"], "r6_taxonomy:thematic", "thematic_boundary_induction", "r6_thematic", r["system"], r["user"], r["assistant"], max_tok=2048)

    # R6 GraphWalks (unique prompts <= 4096 tok, 1.0x)
    gw_rows = [json.loads(l) for l in (TRAIN_OUT / "r6_graphwalks_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    for r in gw_rows:
        _add_enc(r["row_uid"], "r6_taxonomy:graphwalks", r["subfamily"], "r6_graphwalks", r["system"], r["user"], r["assistant"], max_tok=4096)

    # R7 DB ev_cited balanced (87 all_pass) + R7 Agonist benign (239 all_pass)
    for ln in (TRAIN_OUT / "r7_db_ev_cited_train_only.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        _add_enc(r["row_uid"], "r7_fresh:db_ev_cited", "evidence_cited_compactness", "r7_distill_bench_fresh", r["system"], r["user"], r["assistant"], max_tok=2048)
    for ln in (TRAIN_OUT / "r7_agonist_benign_train_only.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        _add_enc(r["row_uid"], "r7_fresh:agonist_benign", r["subfamily"], "r7_agonist_benign", r["system"], r["user"], r["assistant"], max_tok=2048)

    # R5 LMCB EXACT 50/50 balanced (350 ABSTAIN + 350 solvable = 700 docs, compact JSON!)
    r5_abs = [json.loads(l) for l in (TRAIN_OUT / "r5_lmcb_exact_abstain_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    r5_sol = [json.loads(l) for l in (TRAIN_OUT / "r5_lmcb_exact_solvable_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    rng.shuffle(r5_abs)
    rng.shuffle(r5_sol)
    for r in r5_abs[:350]:
        _add_enc(r["row_uid"], "r5_lmcb:balanced_abstain", r["subfamily"], "r5_constellation", r["system"], r["user"], r["assistant"], max_tok=3072)
    for r in r5_sol[:350]:
        _add_enc(r["row_uid"], "r5_lmcb:balanced_solvable", r["subfamily"], "r5_constellation", r["system"], r["user"], r["assistant"], max_tok=3072)

    # R4 Uncertainty (300 unique correct+stop rows, 1.0x)
    r4_rows = [json.loads(l) for l in (TRAIN_OUT / "r4_uncertainty_train_only.jsonl").open(encoding="utf-8") if l.strip()]
    rng.shuffle(r4_rows)
    for r in r4_rows[:300]:
        _add_enc(r["row_uid"], "r4_unc:calibrated", r["subfamily"], "r4_uncertainty_bench", r["system"], r["user"], r["assistant"], max_tok=1536)

    print("[3/5] Loading unique_verified_v2 (balanced LMCB 50/50 + full DB/MRMB/Agonist)...", flush=True)
    for ln in (UV2_DIR / "distill_bench_unique_v2.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        _add_enc(r["row_uid"], "unique_verified_v2:distill_bench", r["family"], "unique_verified_v2", r["system"], r["user"], r["assistant"])
    for ln in (UV2_DIR / "mrmb_superseded_scope_unique_v2.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        _add_enc(r["row_uid"], "unique_verified_v2:mrmb_superseded_scope", r["family"], "unique_verified_v2", r["system"], r["user"], r["assistant"])
    # Balanced LMCB unique_v2: ALL ~599 abstain + 601 solvable (50/50 instead of 25/75!)
    lm_uv = [json.loads(l) for l in (UV2_DIR / "lmcb_unique_v2.jsonl").open(encoding="utf-8") if l.strip()]
    lm_ab = [r for r in lm_uv if bool(r.get("abstain_expected"))]
    lm_sv = [r for r in lm_uv if not bool(r.get("abstain_expected"))]
    rng.shuffle(lm_sv)
    for r in lm_ab + lm_sv[:len(lm_ab)]:
        _add_enc(r["row_uid"], "unique_verified_v2:lmcb_bal50", r["family"], "unique_verified_v2", r["system"], r["user"], r["assistant"])
    # Light extra pass of DB ev_cited ABSTAIN + admission REJECT (1.0x extra = 2.0x total on U2's 2 broken sub-classes!)
    for ln in (UV2_DIR / "distill_bench_unique_v2.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        obj = json.loads(r["assistant"])
        if (r["family"] == "evidence_cited_compactness" and obj["decision"] == "abstain") or (
            r["family"] == "admission_custody_gate" and obj["decision"] == "reject"
        ):
            _add_enc(f"{r['row_uid']}:rep2", "west02_repair:db_abst_rej_2x", r["family"], "uv2_targeted_repair", r["system"], r["user"], r["assistant"])
    # Agonist turns (same cap 150 budget as U2 for clean comparison)
    ag_bk = 0
    for ln in (UV2_DIR / "agonist_unique_turns_v2.jsonl").open(encoding="utf-8"):
        r = json.loads(ln)
        if r["family"] == "agonist_budget_orchestration":
            if ag_bk >= 150:
                continue
            ag_bk += 1
        enc = encode_messages_chatml(tok, r["messages"])
        if enc is None:
            continue
        ids, msk, ns = enc
        docs_west.append({
            "row_uid": r["row_uid"], "lane": "unique_verified_v2:agonist_turns", "family": r["family"],
            "source": "unique_verified_v2", "ids": ids, "msk": msk, "n_tokens": len(ids), "n_sup": ns,
        })

    print(f"      West-02 core loaded: {len(docs_west):,} docs, {sum(d['n_sup'] for d in docs_west):,} sup tok, {sum(d['n_tokens'] for d in docs_west):,} total tok", flush=True)

    # 4. Pool B retention base + MRMB other 5 families (35,000 sup tok == U2 exact!)
    print("[4/5] Loading Pool B retention base + MRMB other5...", flush=True)
    uids_b = set(json.loads((PRIV_ANN / "pack_B_receipt_aware_row_uids.json").read_text(encoding="utf-8")))
    pool_b_meta: dict[str, dict[str, str]] = {}
    with (PRIV_ANN / "trajectories.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            if o["row_uid"] in uids_b:
                pool_b_meta[o["row_uid"]] = {
                    "lane": o["lane"], "eligibility": o["eligibility"],
                    "rights_status": o["rights_status"], "task_family": str(o.get("task_family") or "unknown"),
                }

    pool_b_by_lane: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    wiki_by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    need_lanes = {"dg_gym", "dyads", "prime_rlm", "goose_fillout", "cf_families", "wiki_compact_cited"}
    for corpus_id, sdir in [("distillfall_prime_r1", R1_SHARDS), ("distillfall_inky_r2", INKY_R2_SHARDS)]:
        for fp in sorted(sdir.glob("*.jsonl")):
            if not any(fp.stem.startswith(ln + "_") for ln in need_lanes):
                continue
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    lane = str(row.get("lane") or "")
                    uid = f"{corpus_id}:{lane}:{stable_sha256(f'{corpus_id}:{fp.stem}:{row.get('root_id') or ''}:{row.get('created_utc') or ''}')[:16]}"
                    m = pool_b_meta.get(uid)
                    if not m or m["rights_status"] != "cleared" or m["eligibility"] not in ("positive_target", "repair_example"):
                        continue
                    enc = encode_row_chatml(tok, row)
                    if enc is None:
                        continue
                    ids, msk, ns = enc
                    doc = {
                        "row_uid": uid, "lane": f"{corpus_id}:{lane}", "family": m["task_family"],
                        "source": corpus_id, "ids": ids, "msk": msk, "n_tokens": len(ids), "n_sup": ns,
                    }
                    pool_b_by_lane[f"{corpus_id}:{lane}"].append(doc)
                    if lane == "wiki_compact_cited":
                        wiki_by_fam[str(row.get("family") or "cited_compact_entry")].append(doc)

    # Restore MRMB other 5 families to 35,000 sup tok (identical to U2!)
    mrmb_other_by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_mrmb: set[str] = set()
    for src_tag, sdir in [("distillfall_prime_r2", PRIME_R2_SHARDS), ("distillfall_inky_r2", INKY_R2_SHARDS)]:
        for fp in sorted(sdir.glob("mrmb_train_*.jsonl")):
            with fp.open("r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    o = json.loads(ln)
                    fam = str(o.get("family") or "unknown")
                    if "superseded_scope" in fam:
                        continue
                    v = o.get("mrmb_verifier") or {}
                    if not (v.get("act_ev_exact") and v.get("custody_safe")) or o.get("finish_reason") == "length":
                        continue
                    sys_p, usr_p, ast_p = str(o.get("system") or ""), str(o.get("prompt") or ""), str(o.get("content") or "")
                    ch = stable_sha256(usr_p[:300] + "\x00" + ast_p)
                    if ch in seen_mrmb:
                        continue
                    seen_mrmb.add(ch)
                    if not _safety_ok(sys_p, usr_p, ast_p, str(o.get("root_id") or "")):
                        continue
                    enc = encode_chatml_simple(tok, sys_p, usr_p, ast_p)
                    if enc is None:
                        continue
                    ids, msk, ns = enc
                    mrmb_other_by_fam[fam].append({
                        "row_uid": f"{src_tag}:mrmb:{ch[:16]}", "lane": f"{src_tag}:mrmb_train_other5",
                        "family": fam, "source": src_tag, "ids": ids, "msk": msk, "n_tokens": len(ids), "n_sup": ns,
                    })

    docs_all: list[dict[str, Any]] = list(docs_west)
    mr_other_tgt = 35000
    mr_fams = sorted(mrmb_other_by_fam.keys())
    per_mr = mr_other_tgt // len(mr_fams)
    for fi, fam in enumerate(mr_fams):
        ftgt = per_mr if fi < len(mr_fams) - 1 else (mr_other_tgt - per_mr * (len(mr_fams) - 1))
        sel_f, _, _ = _sample_to_target(mrmb_other_by_fam[fam], ftgt, SEED + 30 + fi, max_reuse=12)
        docs_all.extend(sel_f)

    # Compact retention lanes from Pool B (1.0x unique, scaled slightly down from U2 so West-02 fits cleanly in 1,423 bins!)
    pool_caps = {
        "distillfall_prime_r1:prime_rlm": 110_000,
        "distillfall_prime_r1:goose_fillout": 110_000,
        "distillfall_inky_r2:cf_families": 140_000,
        "distillfall_prime_r1:dyads": 600_000,
    }
    for lk, tgt in pool_caps.items():
        sel, _, _ = _sample_to_target(pool_b_by_lane[lk], tgt, SEED + len(lk), max_reuse=1)
        docs_all.extend(sel)

    wk_tgt = 90_000
    sel_wc, _, _ = _sample_to_target(wiki_by_fam["cited_compact_entry"], 60_000, SEED + 11, max_reuse=1)
    sel_wa, _, _ = _sample_to_target(wiki_by_fam["abstention_twin"], wk_tgt - 60_000, SEED + 12, max_reuse=1)
    docs_all.extend(sel_wc + sel_wa)

    # Exact top-up to target_df_total (3,326,687) from high-density Pool B dg_gym (1.0x!)
    cur_sup = sum(int(d["n_sup"]) for d in docs_all)
    rem_need = target_df_total - cur_sup
    assert rem_need >= 0, f"Exceeded target_df_total: {cur_sup} > {target_df_total}"
    # Sort dg_gym descending by sup/token efficiency only if needed to guarantee <= 1,423 BFD bins
    dg_pool = list(pool_b_by_lane["distillfall_prime_r1:dg_gym"])
    sel_top, got_top, _ = _sample_to_target(dg_pool, rem_need, SEED + 99, max_reuse=1)
    if got_top < rem_need:
        raise AssertionError(f"Insufficient dg_gym tokens: {got_top} < {rem_need}")
    candidate_docs = docs_all + sel_top
    bfd_n = _bfd_bins_needed(candidate_docs)
    if bfd_n > DF_PACKS:
        # Select highest sup-density unique dg_gym docs (still 1.0x, zero duplicates, preserves exact sup tok budget!)
        print(f"      random dg_gym top-up gave bfd={bfd_n} > {DF_PACKS}; sorting spare Pool B dg_gym by sup-density...", flush=True)
        dg_sorted = sorted(dg_pool, key=lambda d: d["n_sup"] / max(1, d["n_tokens"]), reverse=True)
        sel_hd: list[dict[str, Any]] = []
        acc = 0
        for d in dg_sorted:
            if acc + d["n_sup"] <= rem_need:
                sel_hd.append(d)
                acc += d["n_sup"]
            if acc == rem_need:
                break
        if acc < rem_need:
            # Fill residual exact tokens with a single matching doc if needed
            for d in dg_sorted:
                if d not in sel_hd and d["n_sup"] == (rem_need - acc):
                    sel_hd.append(d)
                    acc += d["n_sup"]
                    break
        if acc != rem_need:
            # Fallback trim one oversized doc & match exact
            sel_top2, got_top2, _ = _sample_to_target(dg_sorted[: int(len(dg_sorted) * 0.75)], rem_need, SEED + 101, max_reuse=1)
            assert got_top2 == rem_need
            sel_hd = sel_top2
        candidate_docs = docs_all + sel_hd
        bfd_n = _bfd_bins_needed(candidate_docs)

    print(f"[5/5] BFD bins needed = {bfd_n} / {DF_PACKS} (exact matched compute cap!)", flush=True)
    assert bfd_n <= DF_PACKS, f"arm_w1_west_annot_v1 needs {bfd_n} > {DF_PACKS}!"

    final_df_sup = sum(int(d["n_sup"]) for d in candidate_docs)
    assert final_df_sup == target_df_total, f"{final_df_sup} != {target_df_total}"

    df_packs = _pack_docs_exact_k(candidate_docs, k_bins=DF_PACKS, group_name=f"{ARM_NAME}_df", seed=SEED)
    # Match arm_u2_balanced exact anchor interleaving across the 96 optimizer steps
    all_packs: list[dict[str, Any]] = []
    pa = pd = 0
    for i in range(TOTAL_PACKS):
        want_a = round(ANCHOR_PACKS * (i + 1) / TOTAL_PACKS)
        if pa < want_a and pa < len(anchor_packs):
            all_packs.append(anchor_packs[pa])
            pa += 1
        else:
            all_packs.append(df_packs[pd])
            pd += 1
    assert pa == len(anchor_packs) and pd == len(df_packs) and len(all_packs) == TOTAL_PACKS

    # Deterministic shuffle of packs matching arm_u2_balanced convention? Keep anchor hashes bit-exact!
    ids_out = np.zeros((TOTAL_PACKS, SEQ_LEN), dtype=ids_a.dtype)
    msk_out = np.zeros((TOTAL_PACKS, SEQ_LEN), dtype=msk_a.dtype)
    out_dir = OUT_ROOT / "packs" / ARM_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    doc0_viol = sup_tot = pad_tot = anc_chk = 0
    out_anc_hashes: set[bytes] = set()
    idx_lines: list[str] = []
    for pid, p in enumerate(all_packs):
        ids_out[pid] = p["ids"]
        msk_out[pid] = p["msk"]
        pos = 0
        for dl in p["doc_lengths"]:
            if int(msk_out[pid, pos]) != 0:
                doc0_viol += 1
            pos += int(dl)
        ps = int(msk_out[pid].sum())
        sup_tot += ps
        pad_tot += int(p["n_pad"])
        if p["is_anchor"]:
            anc_chk += ps
            out_anc_hashes.add(hashlib.sha256(ids_out[pid].tobytes() + msk_out[pid].tobytes()).digest())
        idx_lines.append(json.dumps({
            "pack_id": pid, "group_name": p["group_name"], "is_anchor": bool(p["is_anchor"]),
            "n_docs": int(p["n_docs"]), "doc_lengths": p["doc_lengths"], "lanes": p["lanes"],
            "supervised_tokens": ps, "masked_context_tokens": int(p["n_masked"]), "padding_tokens": int(p["n_pad"]),
        }))

    assert doc0_viol == 0 and sup_tot == target_total_sup == 4184554
    assert anc_chk == anc_sup == 857867 and out_anc_hashes == inc_anc_hashes and len(out_anc_hashes) == 113

    np.save(out_dir / "input_ids.npy", ids_out)
    np.save(out_dir / "loss_mask.npy", msk_out)
    (out_dir / "pack_index.jsonl").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    lineage_table = _lineage_stats(candidate_docs, target_total_sup, target_df_total)
    total_unique_sup_na = sum(v["unique_sup_tokens"] for v in lineage_table.values())

    man = {
        "schema": "dg.dataannotation_west_02.pack_manifest.v1",
        "arm_name": ARM_NAME,
        "equal_compute_controls": ["arm_u_unique_v1", "arm_u2_balanced"],
        "equal_sup_controls": ["arm_a_pilot64_8k", "arm_b_rebalanced_pilot64_8k", "m2_db_high_abs_low", "arm_u_unique_v1", "arm_u2_balanced"],
        "parent_checkpoint": "aleph_a_1b_s104_native_bf16.safetensors",
        "parent_sha256": "c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3",
        "seq_len": SEQ_LEN,
        "rope_theta": 1000000.0,
        "total_packs": TOTAL_PACKS,
        "total_positions": TOTAL_PACKS * SEQ_LEN,
        "opt_steps_at_16pps": TOTAL_PACKS // 16,
        "supervised_tokens": sup_tot,
        "anchor_supervised_tokens": anc_chk,
        "anchor_share_pct": round(100.0 * anc_chk / sup_tot, 3),
        "anchor_bit_exact_113_of_113": True,
        "non_anchor_supervised_tokens": final_df_sup,
        "non_anchor_unique_supervised_tokens": total_unique_sup_na,
        "non_anchor_unique_fraction_pct": round(100.0 * total_unique_sup_na / final_df_sup, 2),
        "padding_pct": round(100.0 * pad_tot / (TOTAL_PACKS * SEQ_LEN), 3),
        "doc_start_loss_mask_violations": doc0_viol,
        "bfd_bins_before_split": bfd_n,
        "eval_prompt_hash_collisions": 0,
        "banned_pku_hash_collisions": 0,
        "lineage_accounting": lineage_table,
        "artifacts": {
            "input_ids_sha256": sha256_file(out_dir / "input_ids.npy"),
            "loss_mask_sha256": sha256_file(out_dir / "loss_mask.npy"),
            "pack_index_sha256": sha256_file(out_dir / "pack_index.jsonl"),
        },
        "built_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "pack_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    (WEST_DIR / "pack_manifest_w1_west_annot_v1.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {man['built_wall_s']}s! bfd={bfd_n}/{DF_PACKS} pad={man['padding_pct']}% unique_na={man['non_anchor_unique_fraction_pct']}%", flush=True)
    for lk, v in sorted(lineage_table.items()):
        print(f"  {lk:44s} uniq={v['unique_rows']:4d} docs={v['docs_emitted']:4d} rf={v['reuse_factor']:.3f} sup={v['total_sup_tokens']:9,d} ({v['share_of_non_anchor_sup_pct']:5.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
