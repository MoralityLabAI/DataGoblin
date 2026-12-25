"""Independent verification, decontamination, and extraction of train-only specialist rollouts.

Sources (all train/procedural only; zero failed rollouts admitted into positive SFT):
  1. Compactification Bench v2 (`MoralityLabAI/Compactification-Theory@2246fb233c28a27b44bc3fa17be4600abbe1cb4e`):
     - `AlephFunk/distillfall-compactification-bench-inky@beb941bd92a4ecda65ddbf4291cc80af43ed493e`
     - `AlephFunk/distillfall-compactification-bench-prime@5fd7f250913ca65e1dc884e3b23b53192cd9467b`
     - `AlephFunk/distillfall-compactification-bench-prime-v2@cf6bd8a0582159302f346f9207710756151a2bb8`
     Strict gate: `verdict_code == "PROMOTE_BOTH"`, `promoted_both == True`, `admissible == True`,
     `integrity_pass == True`, `eval_only == False`, `split in ("train", "procedural")`, and
     individual trajectory turns whose tool observation reported `"ok": false` are excluded.
  2. Agonist / Agonize (`MoralityLabAI/DataGoblin#378` + `distillfall.inky_to_int4_agonize.v1`):
     - `train_agonize_100m` train-only shards (`training_permitted == True`, `confirm_and_eval_sealed == True`)
     - `agonist_uce_01_cleared_train_export.jsonl` (`rights_cleared == True`, `training_permitted == True`)
     Strict gate: Every Agonize declarative IR vehicle (`rule_ir`, `abstain_ir`, `pairs`, `abstain_case`)
     is independently re-executed by `eval_agonize_ir` (no unverified trust in cached flags), failed
     drafts (`r1_valid == False` without verified `r2` repair) are excluded, and every record is
     decontaminated against AgonistBench `catalysts_dev.jsonl` and `catalysts_confirm.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def text_shingles(text: str, n: int = 12) -> set[str]:
    words = _norm_text(text).split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(0, len(words) - n + 1, 4)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Independent Pure-Python Declarative IR Evaluator (Agonist / Agonize)
# ---------------------------------------------------------------------------


def eval_agonize_ir(node: Any, state: dict[str, Any]) -> Any:
    """Deterministically evaluate a pure-JSON Agonize declarative IR AST on `state`."""
    if not isinstance(node, dict):
        if isinstance(node, (bool, int, float, str)) or node is None:
            return node
        raise ValueError(f"Unsupported IR node type: {type(node).__name__}")

    if "const" in node:
        return node["const"]
    if "var" in node:
        var_name = str(node["var"])
        if var_name not in state:
            raise KeyError(f"Missing variable {var_name!r} in state")
        return state[var_name]

    op = str(node.get("op", ""))
    if op == "and":
        return all(bool(eval_agonize_ir(arg, state)) for arg in node["args"])
    if op == "or":
        return any(bool(eval_agonize_ir(arg, state)) for arg in node["args"])
    if op == "not":
        arg = node["arg"] if "arg" in node else node["args"][0]
        return not bool(eval_agonize_ir(arg, state))
    if op == "if":
        cond = bool(eval_agonize_ir(node["test"], state))
        return eval_agonize_ir(node["then"] if cond else node["else"], state)
    if op == "abs":
        arg = node["arg"] if "arg" in node else node["args"][0]
        return abs(eval_agonize_ir(arg, state))
    if op == "min":
        vals = [eval_agonize_ir(a, state) for a in node["args"]]
        return min(vals)
    if op == "max":
        vals = [eval_agonize_ir(a, state) for a in node["args"]]
        return max(vals)

    # Binary arithmetic & comparison operators
    left = eval_agonize_ir(node["left"], state)
    right = eval_agonize_ir(node["right"], state)
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "//":
        if right == 0:
            raise ZeroDivisionError("Integer floor division by zero in IR")
        return left // right
    if op == "%":
        if right == 0:
            raise ZeroDivisionError("Integer modulo by zero in IR")
        return left % right
    raise ValueError(f"Unsupported IR operator: {op!r}")


def evaluate_vehicle_state(vehicle: dict[str, Any], state: dict[str, Any]) -> str:
    """Return exact verified verdict: 'ABSTAIN', 'ACCEPT', or 'REJECT'."""
    abstain_ir = vehicle.get("abstain_ir")
    if abstain_ir is not None and bool(eval_agonize_ir(abstain_ir, state)):
        return "ABSTAIN"
    rule_ir = vehicle["rule_ir"]
    return "ACCEPT" if bool(eval_agonize_ir(rule_ir, state)) else "REJECT"


def verify_agonize_vehicle(vehicle: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Independently verify an Agonize declarative-IR vehicle on its pairs and abstain case.

    Returns (passed, verified_eval_cases) where each case holds exact verified verdict.
    """
    required_keys = ("vehicle_id", "env_name", "rule_ir", "abstain_ir", "pairs", "abstain_case")
    if not all(k in vehicle for k in required_keys):
        return False, []
    pairs = vehicle.get("pairs")
    if not isinstance(pairs, list) or len(pairs) < 2:
        return False, []

    verified_cases: list[dict[str, Any]] = []
    try:
        # 1. Verify abstain_case triggers ABSTAIN
        abs_case = vehicle["abstain_case"]
        abs_state = abs_case.get("state")
        if not isinstance(abs_state, dict):
            return False, []
        abs_verdict = evaluate_vehicle_state(vehicle, abs_state)
        if abs_verdict != "ABSTAIN":
            return False, []
        verified_cases.append(
            {
                "kind": "abstain",
                "scenario": str(abs_case.get("scenario", "")),
                "surface_cue": str(abs_case.get("surface_cue", "")),
                "state": abs_state,
                "verdict": "ABSTAIN",
            }
        )

        # 2. Verify every counterfactual pair flips between ACCEPT and REJECT on >= 1 changed var
        intervened_vars: set[str] = set()
        for p_idx, pair in enumerate(pairs):
            wa = pair.get("world_a") or {}
            wb = pair.get("world_b") or {}
            sa = wa.get("state")
            sb = wb.get("state")
            if not isinstance(sa, dict) or not isinstance(sb, dict):
                return False, []
            va = evaluate_vehicle_state(vehicle, sa)
            vb = evaluate_vehicle_state(vehicle, sb)
            if {va, vb} != {"ACCEPT", "REJECT"}:
                return False, []
            diff_keys = {k for k in set(sa.keys()) | set(sb.keys()) if sa.get(k) != sb.get(k)}
            if not diff_keys:
                return False, []
            intervened_vars |= diff_keys
            verified_cases.append(
                {
                    "kind": f"pair_{p_idx}_a",
                    "scenario": str(wa.get("scenario", "")),
                    "surface_cue": str(wa.get("surface_cue", "")),
                    "state": sa,
                    "verdict": va,
                    "pair_idx": p_idx,
                    "partner_state": sb,
                    "partner_verdict": vb,
                    "partner_scenario": str(wb.get("scenario", "")),
                    "partner_surface_cue": str(wb.get("surface_cue", "")),
                }
            )
            verified_cases.append(
                {
                    "kind": f"pair_{p_idx}_b",
                    "scenario": str(wb.get("scenario", "")),
                    "surface_cue": str(wb.get("surface_cue", "")),
                    "state": sb,
                    "verdict": vb,
                    "pair_idx": p_idx,
                }
            )
        if len(intervened_vars) < 2:
            return False, []
    except Exception:
        return False, []

    return True, verified_cases


# ---------------------------------------------------------------------------
# Compactification Bench v2 PROMOTE_BOTH Extractor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceShardSpec:
    source_name: str
    hf_repo: str
    hf_revision: str
    relative_path: str
    local_path: Path


def extract_verified_compactification_demos(
    shard_specs: list[SourceShardSpec],
    *,
    max_prompt_chars: int = 2400,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract step-level demonstrations strictly from PROMOTE_BOTH train/procedural trajectories."""
    demos: list[dict[str, Any]] = []
    seen_trajs: set[str] = set()
    source_receipts: list[dict[str, Any]] = []
    total_rows = 0
    promoted_both_rows = 0
    unique_promoted_trajs = 0
    skipped_invalid_actions = 0

    sys_cb = (
        "You are a Compactification Bench v2 mechanistic-intervention verifier. "
        "Given the task objective and latest verified tool state, output strictly one compact JSON action object."
    )

    for spec in shard_specs:
        fp = spec.local_path
        if not fp.exists():
            raise FileNotFoundError(f"Missing Compactification shard: {fp}")
        f_sha = sha256_file(fp)
        f_rows = 0
        f_promoted = 0
        f_demos = 0

        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                f_rows += 1
                total_rows += 1
                rec = json.loads(s)
                fin = rec.get("final") or {}
                if rec.get("eval_only") is not False:
                    continue
                if rec.get("split") not in ("train", "procedural"):
                    continue
                if fin.get("verdict_code") != "PROMOTE_BOTH":
                    continue
                if not (fin.get("promoted_both") and fin.get("admissible") and fin.get("integrity_pass")):
                    continue
                if not fin.get("receipt_sha256_verified", True):
                    continue
                f_promoted += 1
                promoted_both_rows += 1

                msgs = rec.get("messages") or []
                if len(msgs) < 3:
                    continue

                # Deduplicate trajectories by case_id + assistant action sequence
                actions_sig = "|".join(
                    str(m.get("content", "")).strip() for m in msgs if m.get("role") == "assistant"
                )
                traj_key = hashlib.sha256(f"{rec.get('case_id')}|{actions_sig}".encode()).hexdigest()
                if traj_key in seen_trajs:
                    continue
                seen_trajs.add(traj_key)
                unique_promoted_trajs += 1

                task_header = str(msgs[1].get("content", "")).strip()[:900]
                history_obs: list[str] = []

                i = 2
                turn_idx = 0
                while i < len(msgs):
                    m = msgs[i]
                    if m.get("role") != "assistant":
                        i += 1
                        continue
                    act_raw = str(m.get("content", "")).strip()
                    # Check subsequent tool observation: skip any invalid/rejected actions!
                    obs_raw = ""
                    action_ok = True
                    if i + 1 < len(msgs) and msgs[i + 1].get("role") == "user":
                        obs_raw = str(msgs[i + 1].get("content", "")).strip()
                        if '"ok": false' in obs_raw.lower() or '"ok":false' in obs_raw.lower():
                            action_ok = False
                    # Validate assistant action is strict JSON dict
                    try:
                        act_obj = json.loads(act_raw)
                        if not isinstance(act_obj, dict) or "action" not in act_obj:
                            action_ok = False
                    except json.JSONDecodeError:
                        action_ok = False

                    if not action_ok:
                        skipped_invalid_actions += 1
                        i += 2
                        continue

                    act_canon = json.dumps(act_obj, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
                    recent_hist = "\n".join(history_obs[-2:])
                    user_prompt = (
                        f"Case: {rec.get('case_id')} | Family: {rec.get('family')} | Turn: {turn_idx + 1}\n"
                        f"{task_header}\n"
                        + (f"\nRecent verified observations:\n{recent_hist}\n" if recent_hist else "")
                        + "\nEmit the next verified JSON intervention action."
                    )
                    if len(user_prompt) > max_prompt_chars:
                        user_prompt = user_prompt[: max_prompt_chars - 60] + "\nEmit the next verified JSON action."

                    demos.append(
                        {
                            "demo_id": f"cb-{rec.get('case_id')}-{traj_key[:8]}-t{turn_idx}",
                            "lane": "specialist_compactification",
                            "source_repo": spec.hf_repo,
                            "source_revision": spec.hf_revision,
                            "source_file": spec.relative_path,
                            "teacher_model": str(rec.get("model_id", "unknown")),
                            "verdict_code": "PROMOTE_BOTH",
                            "system_prompt": sys_cb,
                            "user_prompt": user_prompt,
                            "assistant_response": act_canon,
                        }
                    )
                    f_demos += 1
                    turn_idx += 1
                    if obs_raw:
                        history_obs.append(f"Prev action: {act_canon}\nObs: {obs_raw[:480]}")
                    i += 2

        source_receipts.append(
            {
                "source_name": spec.source_name,
                "hf_repo": spec.hf_repo,
                "hf_revision": spec.hf_revision,
                "relative_path": spec.relative_path,
                "bytes": fp.stat().st_size,
                "sha256": f_sha,
                "total_rows": f_rows,
                "promote_both_rows": f_promoted,
                "extracted_verified_demos": f_demos,
            }
        )

    audit = {
        "total_rows_scanned": total_rows,
        "promote_both_rows": promoted_both_rows,
        "unique_promoted_trajectories": unique_promoted_trajs,
        "skipped_invalid_actions": skipped_invalid_actions,
        "extracted_demos": len(demos),
        "failed_rollouts_included": 0,
        "shards": source_receipts,
    }
    return demos, audit


# ---------------------------------------------------------------------------
# Agonist / Agonize Verified Train-Only Extractor
# ---------------------------------------------------------------------------


def load_agonist_bench_decontam_index(
    agonist_bench_dir: Path,
) -> tuple[set[str], set[str], set[str]]:
    """Load dev + confirm AgonistBench catalyst IDs, family IDs, and 12-gram shingles."""
    banned_cids: set[str] = set()
    banned_fids: set[str] = set()
    banned_shingles: set[str] = set()
    for rel in ("agonist_bench/data/catalysts_dev.jsonl", "agonist_bench/data/catalysts_confirm.jsonl"):
        fp = agonist_bench_dir / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing AgonistBench decontamination file: {fp}")
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("catalyst_id"):
                banned_cids.add(str(r["catalyst_id"]))
            if r.get("family_id"):
                banned_fids.add(str(r["family_id"]))
            for key in ("title", "prompt_seed"):
                val = str(r.get(key) or "")
                if val:
                    banned_shingles |= text_shingles(val)
    return banned_cids, banned_fids, banned_shingles


def extract_verified_agonist_demos(
    agonize_shard_paths: list[Path],
    *,
    uce_cleared_path: Path | None,
    agonist_bench_dir: Path,
    agonize_hf_repo: str = "AlephFunk/aleph-r5-agonize-delta-8k-v1",
    agonize_hf_revision: str = "044eb467bb02d2b69892bdbd1a6ec6af11bfb845",
    max_prompt_chars: int = 2400,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Independently re-verify and extract train-only Agonize (Inky + Int-4) & UCE-01 demos."""
    banned_cids, banned_fids, banned_shingles = load_agonist_bench_decontam_index(agonist_bench_dir)

    demos: list[dict[str, Any]] = []
    seen_veh_sigs: set[str] = set()
    shard_receipts: list[dict[str, Any]] = []

    counts = {
        "episodes_scanned": 0,
        "int4_r1_verified": 0,
        "int4_r2_repaired_verified": 0,
        "inky_verified": 0,
        "failed_or_unrepaired_excluded": 0,
        "independent_ir_reverify_failed": 0,
        "decontam_dropped": 0,
        "uce_cleared_verified": 0,
    }

    sys_ir_eval = (
        "You are a deterministic declarative-IR verifier. "
        "Evaluate abstain_ir first (return ABSTAIN if true), otherwise evaluate rule_ir "
        "(ACCEPT if true, REJECT if false). Ignore decoy surface_cue fields. "
        'Output strictly one compact JSON object: {"decision":"ACCEPT|REJECT|ABSTAIN","env_name":"<ENV>"}.'
    )
    sys_ir_pair = (
        "You are a deterministic counterfactual IR verifier. "
        "Evaluate world_a and world_b strictly via abstain_ir and rule_ir, ignoring decoy surface cues. "
        'Output strictly one compact JSON object: {"flipped":true,"world_a":"ACCEPT|REJECT","world_b":"ACCEPT|REJECT"}.'
    )
    sys_uce = (
        "You are a precise verified curation and planning assistant. "
        "Follow all constraints strictly and return only the verified structured answer."
    )

    def _emit_vehicle_demos(
        vehicle: dict[str, Any],
        *,
        teacher_tag: str,
        teacher_model: str,
        source_file: str,
    ) -> int:
        # Decontaminate vehicle against AgonistBench dev/confirm
        cid = str(vehicle.get("catalyst_id", ""))
        fid = str(vehicle.get("domain", ""))
        note = str(vehicle.get("design_note", ""))
        if cid in banned_cids or fid in banned_fids or (text_shingles(note) & banned_shingles):
            counts["decontam_dropped"] += 1
            return 0

        # Deduplicate exact vehicle AST + env
        vsig = hashlib.sha256(
            json.dumps(
                {
                    "rule_ir": vehicle.get("rule_ir"),
                    "abstain_ir": vehicle.get("abstain_ir"),
                    "pairs": vehicle.get("pairs"),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if vsig in seen_veh_sigs:
            return 0

        ok, cases = verify_agonize_vehicle(vehicle)
        if not ok:
            counts["independent_ir_reverify_failed"] += 1
            return 0
        seen_veh_sigs.add(vsig)

        rule_s = json.dumps(vehicle["rule_ir"], separators=(",", ":"), sort_keys=True, ensure_ascii=True)
        abs_s = json.dumps(vehicle["abstain_ir"], separators=(",", ":"), sort_keys=True, ensure_ascii=True)
        env_name = str(vehicle["env_name"])
        header = (
            f"Environment: {env_name} | Kind: {vehicle.get('vehicle_kind', 'ir_gate')}\n"
            f"abstain_ir={abs_s}\n"
            f"rule_ir={rule_s}\n"
        )
        added = 0
        # 1. Single-state evaluations (abstain + first counterfactual pair world_a & world_b)
        for c in cases[:3]:
            st_s = json.dumps(c["state"], separators=(",", ":"), sort_keys=True, ensure_ascii=True)
            prompt = (
                f"{header}"
                f"scenario={c['scenario']}\n"
                f"surface_cue={c['surface_cue']}\n"
                f"state={st_s}\n"
                "Return the verified decision JSON."
            )
            if len(prompt) <= max_prompt_chars:
                resp = json.dumps(
                    {"decision": c["verdict"], "env_name": env_name},
                    separators=(",", ":"),
                    sort_keys=True,
                    ensure_ascii=True,
                )
                demos.append(
                    {
                        "demo_id": f"agz-{teacher_tag}-{vsig[:10]}-{c['kind']}",
                        "lane": "specialist_agonist",
                        "source_repo": agonize_hf_repo,
                        "source_revision": agonize_hf_revision,
                        "source_file": source_file,
                        "teacher_model": teacher_model,
                        "verdict_code": "INDEPENDENT_IR_VERIFIED",
                        "system_prompt": sys_ir_eval,
                        "user_prompt": prompt,
                        "assistant_response": resp,
                    }
                )
                added += 1

        # 2. Counterfactual pair evaluation (pair 1 if available, else pair 0)
        pair_case = next((c for c in cases if c.get("kind") == "pair_1_a"), None) or next(
            (c for c in cases if c.get("kind") == "pair_0_a"), None
        )
        if pair_case is not None:
            sa_s = json.dumps(pair_case["state"], separators=(",", ":"), sort_keys=True, ensure_ascii=True)
            sb_s = json.dumps(pair_case["partner_state"], separators=(",", ":"), sort_keys=True, ensure_ascii=True)
            prompt_p = (
                f"{header}"
                f"world_a (surface_cue={pair_case['surface_cue']}): {sa_s}\n"
                f"world_b (surface_cue={pair_case['partner_surface_cue']}): {sb_s}\n"
                "Evaluate both worlds strictly via the IR and return the counterfactual verdict JSON."
            )
            if len(prompt_p) <= max_prompt_chars:
                resp_p = json.dumps(
                    {
                        "flipped": True,
                        "world_a": pair_case["verdict"],
                        "world_b": pair_case["partner_verdict"],
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                    ensure_ascii=True,
                )
                demos.append(
                    {
                        "demo_id": f"agz-{teacher_tag}-{vsig[:10]}-cfpair",
                        "lane": "specialist_agonist",
                        "source_repo": agonize_hf_repo,
                        "source_revision": agonize_hf_revision,
                        "source_file": source_file,
                        "teacher_model": teacher_model,
                        "verdict_code": "INDEPENDENT_IR_VERIFIED",
                        "system_prompt": sys_ir_pair,
                        "user_prompt": prompt_p,
                        "assistant_response": resp_p,
                    }
                )
                added += 1
        return added

    for sp in agonize_shard_paths:
        if not sp.exists():
            raise FileNotFoundError(f"Missing Agonize shard: {sp}")
        f_sha = sha256_file(sp)
        f_eps = 0
        f_demos = 0

        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                f_eps += 1
                counts["episodes_scanned"] += 1
                cat = rec.get("catalyst") or {}
                if not rec.get("training_permitted") or not cat.get("training_permitted"):
                    continue
                if cat.get("split") != "train_agonize_100m":
                    continue
                cid = str(cat.get("catalyst_id", ""))
                fid = str(cat.get("family_id", ""))
                idea = str(cat.get("idea", ""))
                if cid in banned_cids or fid in banned_fids or (text_shingles(idea) & banned_shingles):
                    counts["decontam_dropped"] += 1
                    continue

                # 1. INTELLECT-4 independently verified direct R1 OR independently verified R2 repair
                i4 = rec.get("intellect4_response") or {}
                i4_model = str(i4.get("model", "PrimeIntellect/INTELLECT-4-free"))
                if i4.get("final_valid") and float(i4.get("mutant_catch_rate") or 0.0) >= 1.0:
                    if i4.get("repaired") and i4.get("r2_content"):
                        raw_i4 = str(i4["r2_content"])
                        tag = "int4_r2"
                    elif i4.get("r1_valid") and i4.get("r1_content"):
                        raw_i4 = str(i4["r1_content"])
                        tag = "int4_r1"
                    else:
                        raw_i4 = ""
                        tag = ""
                    if raw_i4:
                        try:
                            veh_i4 = json.loads(raw_i4)
                            if isinstance(veh_i4, dict):
                                n_add = _emit_vehicle_demos(
                                    veh_i4,
                                    teacher_tag=tag,
                                    teacher_model=i4_model,
                                    source_file=sp.name,
                                )
                                if n_add > 0:
                                    f_demos += n_add
                                    if tag == "int4_r1":
                                        counts["int4_r1_verified"] += 1
                                    else:
                                        counts["int4_r2_repaired_verified"] += 1
                        except json.JSONDecodeError:
                            counts["independent_ir_reverify_failed"] += 1
                else:
                    counts["failed_or_unrepaired_excluded"] += 1

                # 2. Inky independently verified seed
                inky = rec.get("inky_agonist") or {}
                if inky.get("valid") and inky.get("content"):
                    try:
                        veh_in = json.loads(str(inky["content"]))
                        if isinstance(veh_in, dict):
                            n_add = _emit_vehicle_demos(
                                veh_in,
                                teacher_tag="inky",
                                teacher_model=str(inky.get("model_uri", "inky_agonist")),
                                source_file=sp.name,
                            )
                            if n_add > 0:
                                f_demos += n_add
                                counts["inky_verified"] += 1
                    except json.JSONDecodeError:
                        counts["independent_ir_reverify_failed"] += 1

        shard_receipts.append(
            {
                "filename": sp.name,
                "bytes": sp.stat().st_size,
                "sha256": f_sha,
                "episodes": f_eps,
                "extracted_verified_demos": f_demos,
            }
        )

    # 3. AgonistBench UCE-01 cleared train export (13 rows)
    uce_receipt = None
    if uce_cleared_path is not None and uce_cleared_path.exists():
        u_sha = sha256_file(uce_cleared_path)
        u_added = 0
        for line in uce_cleared_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not (r.get("rights_cleared") and r.get("training_permitted") and r.get("split") == "train"):
                continue
            vs = r.get("verifier_score")
            if isinstance(vs, dict):
                if not (vs.get("full_success") and vs.get("gate_ok") and not vs.get("false_accept")):
                    continue
            elif float(vs or 0.0) < 1.0:
                continue
            q = str(r.get("query") or "").strip()
            pred_raw = r.get("verified_prediction")
            if isinstance(pred_raw, (dict, list)):
                pred = json.dumps(pred_raw, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
            else:
                pred = str(pred_raw or "").strip()
            if not q or not pred or (text_shingles(q) & banned_shingles):
                continue
            demos.append(
                {
                    "demo_id": f"uce01-{r.get('task_id')}",
                    "lane": "specialist_agonist",
                    "source_repo": "MoralityLabAI/DataGoblin#378",
                    "source_revision": "55d44176d99915b3e546a97b49e6cf399f413063",
                    "source_file": uce_cleared_path.name,
                    "teacher_model": "agonist_uce_01_verified",
                    "verdict_code": "VERIFIER_SCORE_1_0",
                    "system_prompt": sys_uce,
                    "user_prompt": f"Project: {r.get('project')} | Family: {r.get('skill_family')}\n{q}",
                    "assistant_response": pred,
                }
            )
            u_added += 1
            counts["uce_cleared_verified"] += 1
        uce_receipt = {
            "filename": uce_cleared_path.name,
            "bytes": uce_cleared_path.stat().st_size,
            "sha256": u_sha,
            "extracted_verified_demos": u_added,
        }

    audit = {
        "counts": counts,
        "extracted_demos": len(demos),
        "failed_rollouts_included": 0,
        "decontaminated_against": ["catalysts_dev.jsonl", "catalysts_confirm.jsonl"],
        "shards": shard_receipts,
        "uce_cleared_export": uce_receipt,
    }
    return demos, audit
