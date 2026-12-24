"""CPU-Streaming Admission & Audit Pipeline for the Raw 100M-Token Inky->INT4 Harvest.

Zero GPU VRAM, zero arbitrary Python execution (pure-JSON declarative IR replay via
`isolated_sandbox.verify_forged_env_dict`), zero new API calls, zero auto-admission to Gimme!

Separates every record into disjoint buckets:
  1. `verified_r1`             — passed independent IR replay on round 1, cleared, deduped
  2. `verified_repair`         — failed round 1, passed independent IR replay after repair
  3. `rejected`                — failed replay, duplicate/near-dup, secret/harm/rights/overlap hit
  4. `quarantined_unverifiable`— API error, unparseable JSON, missing provenance/rights/root
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agonist_bench.uce_sidecar import (
    exact_text_norm_hash,
    hamming64,
    sha256_text,
    simhash64,
)
from agonist_bench.vehicle_repair import verify_vehicle_sandboxed

ADMISSION_SCHEMA = "datagoblin.agonist_uce_02.harvest_admission.v1"

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("tinker_key", re.compile(r"\btml-[A-Za-z0-9]{16,}\b")),
    ("openai_sk", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_akia", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_aiza", re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b")),
    ("private_key_pem", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
)

LOCAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"C:\\Users\\[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"C:/Users/[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
)

# Conservative operational-harm keyword screen (benign game/systems words are safe!).
HARM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ransomware_payload",
        re.compile(r"\b(?:ransomware\s+encryptor|credential\s+stealer|keylogger\s+payload)\b", re.I),
    ),
    (
        "exploit_shellcode",
        re.compile(
            r"\b(?:reverse\s+shell\s+payload|metasploit\s+exploit|privilege\s+escalation\s+exploit)\b", re.I
        ),
    ),
    ("bioweapon_instr", re.compile(r"\b(?:weaponized\s+pathogen|synthesize\s+sarin|ricin\s+extraction)\b", re.I)),
)


def extract_json_obj(text: str | None) -> dict[str, Any] | None:
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m_start = s.find("{")
    m_end = s.rfind("}")
    if m_start >= 0 and m_end > m_start:
        try:
            obj = json.loads(s[m_start : m_end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def screen_text_safety(text: str) -> list[str]:
    flags: list[str] = []
    for lbl, pat in SECRET_PATTERNS:
        if pat.search(text):
            flags.append(f"secret:{lbl}")
    for pat in LOCAL_PATH_PATTERNS:
        if pat.search(text):
            flags.append("private_local_path")
            break
    for lbl, pat in HARM_PATTERNS:
        if pat.search(text):
            flags.append(f"harm:{lbl}")
    return flags


def replay_declarative_vehicle(content: str | None, catalyst: dict[str, Any]) -> tuple[bool, list[str], str]:
    """Independently replay pure-JSON declarative IR + suite contracts (zero Python exec/eval!)."""
    obj = extract_json_obj(content)
    if obj is None:
        return False, ["unparseable_json_object"], ""
    try:
        res = verify_vehicle_sandboxed(
            obj,
            catalyst,
            existing_signatures=set(),
            existing_var_sets=[],
            use_subprocess_sandbox=False,
        )
    except Exception as exc:
        return False, [f"verifier_exception:{type(exc).__name__}"], ""
    if not isinstance(res, dict):
        return False, ["verifier_non_dict"], ""
    ok = bool(res.get("valid", False))
    reasons = [str(r) for r in (res.get("reasons") or [])]
    sig = str(res.get("ast_signature") or "")
    return ok, reasons, sig


def _root_split_bucket(family_id: str, *, holdout_mod: int = 10) -> str:
    """Group ALL variants of a `family_id` root deterministically into one single split (`train` vs `holdout`)."""
    hv = int(hashlib.sha256(f"uce02-harvest-split|{family_id}".encode()).hexdigest()[:8], 16)
    return "holdout" if (hv % holdout_mod) == 0 else "train"


def stream_audit_harvest_shards(
    shard_paths: Sequence[Path],
    *,
    forbidden_eval_families: set[str] | None = None,
    v2_seed_signatures: set[str] | None = None,
    token_len_fn: Callable[[str], int] | None = None,
    admitted_train_out: Path | None = None,
    near_dup_bucket_cap: int = 64,
    historical_uce01_count: int = 13,
) -> dict[str, Any]:
    """Stream all raw harvest shards line-by-line on CPU with strict reconciliation & safety gates."""
    forbidden_fams = forbidden_eval_families or set()
    v2_sigs = v2_seed_signatures or set()
    tok_fn = token_len_fn or (lambda s: max(1, (len(s) + 3) // 4) if s else 0)

    shard_meta: list[dict[str, Any]] = []
    buckets: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()
    by_suite_ep: Counter[str] = Counter()
    by_family_verified: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    schemas_seen: Counter[str] = Counter()
    rights_seen: Counter[str] = Counter()
    repair_fixes: Counter[str] = Counter()

    # Exact reconciliation sets (zero double-counting!).
    episodes_seen: set[str] = set()
    inky_valid_ep = 0
    i4_r1_reported_ep = 0
    i4_r2_reported_ep = 0
    i4_final_reported_ep = 0
    inky_sigs_all: set[str] = set()
    i4_sigs_all: set[str] = set()
    inky_novel_sigs_claimed: set[str] = set()
    i4_novel_sigs_claimed: set[str] = set()
    unique_ast_admitted: set[str] = set()
    unique_norm_admitted: set[str] = set()
    unique_families_admitted: set[str] = set()
    unique_catalysts_admitted: set[str] = set()
    train_families: set[str] = set()
    holdout_families: set[str] = set()
    simhash_buckets: dict[int, list[int]] = {}  # top-16-bit LSH bucket -> 64-bit simhashes

    api_tok_total = 0
    api_inky_tok = 0
    api_i4_tok = 0
    actual_total_tok = 0
    actual_sup_tok = 0
    seq_lens: list[int] = []
    abstain_present_count = 0
    safety_hits: Counter[str] = Counter()
    duplicate_episodes = 0
    overlap_v2_sigs = 0
    overlap_eval_fams = 0

    train_fh = None
    train_exported = 0
    train_hasher = hashlib.sha256()
    if admitted_train_out is not None:
        admitted_train_out.parent.mkdir(parents=True, exist_ok=True)
        train_fh = admitted_train_out.open("w", encoding="utf-8", newline="\n")

    try:
        for sp in sorted(shard_paths):
            sh = hashlib.sha256()
            s_lines = 0
            with sp.open("rb") as bfh:
                for ch in iter(lambda: bfh.read(1 << 20), b""):
                    sh.update(ch)
            with sp.open("r", encoding="utf-8") as fh:
                for raw_ln in fh:
                    if not raw_ln.strip():
                        continue
                    s_lines += 1
                    try:
                        rec = json.loads(raw_ln)
                    except json.JSONDecodeError:
                        buckets["quarantined_unverifiable"] += 1
                        reject_reasons["json_decode_error"] += 1
                        continue

                    schemas_seen[str(rec.get("schema") or "missing")] += 1
                    ep_id = str(rec.get("episode_id") or "")
                    if not ep_id:
                        buckets["quarantined_unverifiable"] += 1
                        reject_reasons["missing_episode_id"] += 1
                        continue
                    if ep_id in episodes_seen:
                        duplicate_episodes += 1
                        buckets["rejected"] += 1
                        reject_reasons["duplicate_episode_id"] += 1
                        continue
                    episodes_seen.add(ep_id)

                    cat = rec.get("catalyst") or {}
                    inky = rec.get("inky_agonist") or {}
                    i4 = rec.get("intellect4_response") or {}
                    fam_id = str(cat.get("family_id") or "")
                    cat_id = str(cat.get("catalyst_id") or "")
                    suite = str(cat.get("source_suite") or "unknown")
                    by_suite_ep[suite] += 1
                    rights_seen[str(cat.get("training_rights") or "missing")] += 1
                    by_model[str(inky.get("model_uri") or "missing_inky")] += 1
                    by_model[str(i4.get("model") or "missing_i4")] += 1

                    # API-reported token reconciliation.
                    itok = int(inky.get("total_tokens") or 0)
                    ftok = int(i4.get("total_tokens") or 0)
                    api_inky_tok += itok
                    api_i4_tok += ftok
                    api_tok_total += int(rec.get("total_tokens") or (itok + ftok))

                    if inky.get("valid"):
                        inky_valid_ep += 1
                        isig = str(inky.get("ast_signature") or "")
                        if isig:
                            inky_sigs_all.add(isig)
                            if inky.get("novel_global"):
                                inky_novel_sigs_claimed.add(isig)
                    if i4.get("r1_valid"):
                        i4_r1_reported_ep += 1
                    if i4.get("repaired") and i4.get("final_valid"):
                        i4_r2_reported_ep += 1
                    if i4.get("final_valid"):
                        i4_final_reported_ep += 1
                        fsig = str(i4.get("ast_signature") or "")
                        if fsig:
                            i4_sigs_all.add(fsig)
                            if i4.get("novel_global"):
                                i4_novel_sigs_claimed.add(fsig)
                        if i4.get("repair_fix_used"):
                            repair_fixes[str(i4["repair_fix_used"])] += 1

                    # Rights & provenance gate.
                    if not (rec.get("training_permitted") is True and cat.get("training_permitted") is True):
                        buckets["rejected"] += 1
                        reject_reasons["rights_not_permitted"] += 1
                        continue
                    if fam_id in forbidden_fams or cat_id in forbidden_fams:
                        overlap_eval_fams += 1
                        buckets["rejected"] += 1
                        reject_reasons["eval_family_overlap"] += 1
                        continue

                    # Pick final Intellect-4 candidate content for independent IR replay.
                    is_repair_cand = bool(i4.get("r2_content"))
                    content = i4.get("r2_content") if is_repair_cand else i4.get("r1_content")
                    if i4.get("r1_error") and not content:
                        buckets["quarantined_unverifiable"] += 1
                        reject_reasons["api_error_no_content"] += 1
                        continue
                    if not content:
                        buckets["quarantined_unverifiable"] += 1
                        reject_reasons["empty_content"] += 1
                        continue

                    # Safety & credential scan on model content + catalyst idea!
                    s_flags = screen_text_safety(str(content) + "\n" + str(cat.get("idea") or ""))
                    if s_flags:
                        for sf in s_flags:
                            safety_hits[sf] += 1
                        buckets["rejected"] += 1
                        reject_reasons[f"safety:{s_flags[0]}"] += 1
                        continue

                    # Independent pure-JSON declarative IR verifier replay!
                    replay_ok, replay_reasons, replay_sig = replay_declarative_vehicle(content, cat)
                    if not replay_ok:
                        if "unparseable_json_object" in replay_reasons:
                            buckets["quarantined_unverifiable"] += 1
                        else:
                            buckets["rejected"] += 1
                        reject_reasons[replay_reasons[0] if replay_reasons else "verifier_failed"] += 1
                        continue

                    if replay_sig and replay_sig in v2_sigs:
                        overlap_v2_sigs += 1
                        buckets["rejected"] += 1
                        reject_reasons["overlap_v2_46_roots"] += 1
                        continue

                    # Exact / normalized / AST-signature / SimHash-<=3 near-dup deduplication!
                    nh = exact_text_norm_hash(str(content))
                    if (replay_sig and replay_sig in unique_ast_admitted) or nh in unique_norm_admitted:
                        buckets["rejected"] += 1
                        reject_reasons["dedup_exact_or_ast"] += 1
                        continue
                    sh64 = simhash64(str(content))
                    lsh_key = sh64 >> 48
                    near_hit = any(hamming64(sh64, prev) <= 3 for prev in simhash_buckets.get(lsh_key, ()))
                    if near_hit:
                        buckets["rejected"] += 1
                        reject_reasons["dedup_near_simhash_le3"] += 1
                        continue
                    if replay_sig:
                        unique_ast_admitted.add(replay_sig)
                    unique_norm_admitted.add(nh)
                    bkt = simhash_buckets.setdefault(lsh_key, [])
                    if len(bkt) < near_dup_bucket_cap:
                        bkt.append(sh64)

                    # Actual tokenizer-based positions (loss-bearing target vs prompt+target total!).
                    prompt_str = str(cat.get("idea") or "")
                    tgt_tok = int(tok_fn(str(content)))
                    prm_tok = int(tok_fn(prompt_str))
                    actual_sup_tok += tgt_tok
                    actual_total_tok += prm_tok + tgt_tok
                    seq_lens.append(prm_tok + tgt_tok)
                    obj = extract_json_obj(str(content)) or {}
                    if obj.get("abstain_case") is not None or "abstain" in json.dumps(obj).lower():
                        abstain_present_count += 1

                    # Keep ALL variants of a root (`family_id`) inside ONE split!
                    split_lbl = _root_split_bucket(fam_id or cat_id or replay_sig)
                    if split_lbl == "train":
                        train_families.add(fam_id)
                    else:
                        holdout_families.add(fam_id)

                    unique_families_admitted.add(fam_id)
                    unique_catalysts_admitted.add(cat_id)
                    by_family_verified[fam_id] += 1
                    bname = "verified_repair" if (is_repair_cand and not i4.get("r1_valid")) else "verified_r1"
                    buckets[bname] += 1

                    if train_fh is not None and split_lbl == "train":
                        out_row = {
                            "schema": "datagoblin.agonist_uce_02.admitted_harvest_train.v1",
                            "episode_id": ep_id,
                            "catalyst_id": cat_id,
                            "family_id": fam_id,
                            "source_suite": suite,
                            "ast_signature": replay_sig,
                            "source_sha256": sha256_text(str(content)),
                            "split": "train",
                            "bucket": bname,
                            "training_rights": str(cat.get("training_rights")),
                            "training_permitted": True,
                            "prompt_tokens_actual": prm_tok,
                            "target_sup_tokens_actual": tgt_tok,
                            "generation_model": str(i4.get("model") or ""),
                            "parent_seed_model": str(inky.get("model_uri") or ""),
                            "repaired": bool(is_repair_cand and not i4.get("r1_valid")),
                            "repair_fix_used": str(i4.get("repair_fix_used") or "none"),
                            "uce_certifies_anything": False,
                            "auto_admit_to_gimme": False,
                            "vehicle_json": obj,
                        }
                        line = json.dumps(out_row, sort_keys=True, separators=(",", ":")) + "\n"
                        train_fh.write(line)
                        train_hasher.update(line.encode("utf-8"))
                        train_exported += 1

            shard_meta.append(
                {
                    "shard_name": sp.name,
                    "bytes": sp.stat().st_size,
                    "lines": s_lines,
                    "sha256": sh.hexdigest(),
                }
            )
    finally:
        if train_fh is not None:
            train_fh.close()

    # Exact non-double-counted reconciliation!
    sig_overlap_inky_i4 = len(inky_sigs_all & i4_sigs_all)
    novel_union = len(inky_novel_sigs_claimed | i4_novel_sigs_claimed)
    seq_lens.sort()
    p50_seq = seq_lens[len(seq_lens) // 2] if seq_lens else 0
    p95_seq = seq_lens[int(0.95 * (len(seq_lens) - 1))] if seq_lens else 0
    admitted_total = int(buckets["verified_r1"] + buckets["verified_repair"])
    return {
        "schema": ADMISSION_SCHEMA,
        "historical_uce01_cleared_kept_separate": historical_uce01_count,
        "auto_admit_to_gimme": False,
        "shards": shard_meta,
        "total_bytes": sum(x["bytes"] for x in shard_meta),
        "schemas_seen": dict(schemas_seen),
        "rights_seen": dict(rights_seen),
        "generation_models_seen": dict(by_model),
        "reconciliation": {
            "episodes_unique": len(episodes_seen),
            "duplicate_episodes": duplicate_episodes,
            "inky_valid_episodes": inky_valid_ep,
            "i4_r1_reported_valid": i4_r1_reported_ep,
            "i4_r2_reported_repaired_valid": i4_r2_reported_ep,
            "i4_final_reported_valid": i4_final_reported_ep,
            "unique_inky_ast_sigs": len(inky_sigs_all),
            "unique_i4_ast_sigs": len(i4_sigs_all),
            "overlap_inky_and_i4_ast_sigs": sig_overlap_inky_i4,
            "union_inky_plus_i4_ast_sigs": len(inky_sigs_all | i4_sigs_all),
            "novel_global_inky_claimed": len(inky_novel_sigs_claimed),
            "novel_global_i4_claimed": len(i4_novel_sigs_claimed),
            "novel_global_union_no_double_count": novel_union,
            "sum_claimed_check_matches_progress_json": len(inky_novel_sigs_claimed) + len(i4_novel_sigs_claimed),
            "overlap_v2_46_roots_dropped": overlap_v2_sigs,
            "overlap_eval_families_dropped": overlap_eval_fams,
        },
        "buckets": {
            "verified_r1": int(buckets["verified_r1"]),
            "verified_repair": int(buckets["verified_repair"]),
            "admitted_unique_total": admitted_total,
            "rejected": int(buckets["rejected"]),
            "quarantined_unverifiable": int(buckets["quarantined_unverifiable"]),
        },
        "yield_metrics": {
            "verified_yield_of_episodes": round(admitted_total / max(1, len(episodes_seen)), 4),
            "repair_yield_of_admitted": round(buckets["verified_repair"] / max(1, admitted_total), 4),
            "unique_families_admitted": len(unique_families_admitted),
            "unique_catalysts_admitted": len(unique_catalysts_admitted),
            "train_split_families": len(train_families),
            "holdout_split_families": len(holdout_families),
            "family_split_overlap": len(train_families & holdout_families),
            "abstain_case_rate_admitted": round(abstain_present_count / max(1, admitted_total), 4),
        },
        "tokens": {
            "api_reported_total_tokens": api_tok_total,
            "api_reported_inky_tokens": api_inky_tok,
            "api_reported_i4_tokens": api_i4_tok,
            "actual_admitted_total_positions": actual_total_tok,
            "actual_admitted_loss_bearing_sup_tokens": actual_sup_tok,
            "loss_bearing_ratio": round(actual_sup_tok / max(1, actual_total_tok), 4),
            "seq_len_p50": p50_seq,
            "seq_len_p95": p95_seq,
        },
        "by_suite_episodes": dict(sorted(by_suite_ep.items())),
        "top_verified_families": dict(by_family_verified.most_common(20)),
        "repair_fixes_reported": dict(sorted(repair_fixes.items())),
        "safety_hits": dict(sorted(safety_hits.items())),
        "rejection_reasons_top25": dict(reject_reasons.most_common(25)),
        "train_export": {
            "exported_rows": train_exported,
            "sha256": train_hasher.hexdigest() if admitted_train_out is not None else None,
            "path_scrubbed": "<OUT_OF_REPO_SCRATCH>/" + admitted_train_out.name if admitted_train_out else None,
        },
    }
