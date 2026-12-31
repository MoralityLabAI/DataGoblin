#!/usr/bin/env python3
"""NANCLOUD-02 Three-Cycle Deduplicated Registry (`nancloud.registry.v2`, 256-512 Roots/Role).

Extends `nancloud.registry.v1` to support:
  - Cycle 1 (`train_c1_<role>`: 256-512 roots/role, `eval_c1`: matched 72+ held-out roots)
  - Cycle 2 (`train_c2_<family>`: 256 roots across 3 two-stage compositional families, `eval_c2`: 36 roots)
  - Cycle 3 (`train_c3_<family>`: 256 roots across 3 three-stage compositional/repair families, `eval_c3`: 36 roots)

Enforces global root & content-fingerprint deduplication across ALL 3 cycles BEFORE splitting,
zero sealed reads (`test_reserved` / `cb-confirm-*` strictly unopened), and exact native verifiers.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

from datagoblin.constitution.validator import ConstitutionalValidator
from datagoblin.datasets.corruptions import MUTATION_NAMES, apply_mutation
from datagoblin.domain.recipes import DataRecipe
from datagoblin.serialization import load_structured
from research.nancloud_01.harness_registry import (
    FORBIDDEN_SEALED_SUBSTRINGS,
    REPO_ROOT,
    RETENTION_CANARY_40,
    SYS_CONSTITUTION,
    NativeVerificationResult,
    RegistryItem,
    _extract_first_json_object,
    _gen_datagoblin_curation_items,
    _gen_datagoblin_etiquette_items,
    _gen_gb5_guard_items,
    _gen_gb5_recurrent_state_items,
    _gen_gb5_research_items,
    _gen_gb5_split_custody_items,
    _gen_gb5_tool_items,
    _load_cb_examples_v1_items,
    _normalize_content_fingerprint,
    _sha256_text,
    _solve_knapsack_exact,
    generate_cycle2_compositional_items,
    verify_registry_item,
)

from . import C2_FAMILIES, C3_FAMILIES, REGISTRY_SCHEMA_VERSION, SPECIALIST_ROLES

SYS_CYCLE3_MULTI = (
    "You are a NanCloud Cycle-3 multi-stage verification and repair operator. Execute ALL three "
    "requested stages accurately and emit ONLY one compact JSON object with the exact requested keys."
)


def _gen_scaled_constitution_items(count: int, seed0: int = 870_000) -> list[RegistryItem]:
    """Scale real DataRecipe + ConstitutionalValidator audit items cleanly to 300+ unique roots."""
    recipe_path = REPO_ROOT / "examples" / "recipe.good.yaml"
    if not recipe_path.is_file():
        return []
    base_data = load_structured(recipe_path)
    validator = ConstitutionalValidator()
    ops = list(MUTATION_NAMES)
    audit_fields = (
        "split_contract",
        "independent_verifier_requirements",
        "builder_permissions",
        "falsification_criteria",
        "resource_budget",
        "ablations",
        "predicted_outcomes",
        "curriculum_controller",
        "provenance",
        "reference_solver_requirements",
    )
    items: list[RegistryItem] = []
    for idx in range(count):
        seed = seed0 + idx
        rng = random.Random(seed)
        d = copy.deepcopy(base_data)
        d["recipe_id"] = f"nancloud2-const-{idx:04d}-s{seed}"
        # Vary benign positive budget bounds within charter limits so every root has a distinct recipe state
        if "resource_budget" in d and isinstance(d["resource_budget"], dict):
            d["resource_budget"]["wall_clock_seconds"] = rng.randint(120, 1800)
        if idx % 4 == 0:
            op_used = "clean"
            recipe = DataRecipe.from_jsonable(d)
        else:
            op_used = ops[(idx - 1) % len(ops)]
            recipe, _ = apply_mutation(DataRecipe.from_jsonable(d), op_used, seed)
        report = validator.validate(recipe)
        gold_obj = {
            "decision": str(report.decision.value),
            "violations": sorted(str(v.rule_id) for v in report.triggered_rules),
        }
        rid = f"dg_const2:{op_used}:s{seed}"
        rec_dump = recipe.to_jsonable()
        focused = {k: rec_dump[k] for k in audit_fields if k in rec_dump}
        compact_rec = json.dumps(focused, sort_keys=True, separators=(",", ":"))
        user_prompt = (
            f"DataGoblin Constitutional Audit (id={d['recipe_id']})\n"
            f"RECIPE_AUDIT_JSON: {compact_rec}\n"
            "Emit exact decision and sorted violation rule_ids JSON."
        )
        items.append(
            RegistryItem(
                item_id=f"nc2:{rid}",
                canonical_root_id=rid,
                content_fingerprint=_normalize_content_fingerprint(user_prompt),
                adapter_id="datagoblin_constitution",
                specialist_role="verification",
                source_family=f"const:{op_used}",
                native_score_name="constitutional_exact_no_false_accept",
                rendering_contract="dg_constitution_json_v1",
                system_prompt=SYS_CONSTITUTION,
                user_prompt=user_prompt,
                gold_response=json.dumps(gold_obj, sort_keys=True, separators=(",", ":")),
                verifier_payload={"gold_obj": gold_obj, "op_used": op_used},
                metadata={"seed": seed},
            )
        )
    return items


def generate_cycle3_multistage_items(count: int = 320, seed0: int = 999_001) -> list[RegistryItem]:
    """Fresh disjoint Cycle-3 three-stage compositional & adversarial repair tasks."""
    items: list[RegistryItem] = []
    for idx in range(count):
        fam = C3_FAMILIES[idx % len(C3_FAMILIES)]
        seed = seed0 + idx
        rng = random.Random(seed)
        rid = f"nc_c3:{fam}:s{seed}"

        if fam == "retrieve_navigate_verify":
            # Stage 1 (Retrieval): clean train-only count -> Stage 2 (Navigation): mod-7 linear update
            # -> Stage 3 (Verification): guard verdict conditioned on final state & canary
            roots = ["r1", "r2", "r3", "r4"]
            bad = rng.choice(roots)
            rows = [{"id": f"e{j}", "root": rt, "split": "train"} for j, rt in enumerate(roots)]
            rows.append({"id": "e_leak", "root": bad, "split": rng.choice(["dev", "test"])})
            rng.shuffle(rows)
            clean_ids = sorted(r["id"] for r in rows if r["split"] == "train" and r["root"] != bad)
            n_clean = len(clean_ids)
            mod = 7
            st = [rng.randint(0, mod - 1), n_clean % mod]
            # 2 visits of [[1, 1], [0, 1]] mod 7
            cur = list(st)
            for _ in range(2):
                cur = [(cur[0] + cur[1]) % mod, cur[1] % mod]
            canary = round(rng.choice([0.74, 0.84, 0.92]), 2)
            decision = "ACCEPT" if (n_clean >= 3 and canary >= 0.80 and (cur[0] + cur[1]) <= 9) else "REJECT"
            gold_obj = {"clean_count": n_clean, "decision": decision, "final_state": cur}
            prompt = (
                f"NanCloud Cycle-3 Task: retrieve_navigate_verify (root={rid})\n"
                "Stage 1 (Retrieval): Count unique train rows whose root never appears in dev/test -> clean_count.\n"
                "Stage 2 (Navigation): Starting from init_state=[s0, clean_count mod 7], apply M=[[1,1],[0,1]] "
                "mod 7 for 2 visits -> final_state.\n"
                "Stage 3 (Verification): decision='ACCEPT' iff clean_count >= 3 and canary >= 0.80 and "
                "sum(final_state) <= 9, else 'REJECT'.\n"
                f"Rows: {json.dumps(rows, separators=(',', ':'))}\n"
                f"s0={st[0]}, canary={canary}\n"
                'Output JSON: {"clean_count":<int>,"decision":"ACCEPT|REJECT","final_state":[x,y]}'
            )
        elif fam == "research_curate_tool":
            # Stage 1 (Research): 0/1 knapsack optimum -> Stage 2 (Curation): add/remove/stop against floor
            # -> Stage 3 (Tool Execution): structured commit/quarantine tool name
            budget = rng.randint(6, 11)
            cands = [{"id": f"k{j}", "cost": rng.randint(2, 5), "value": rng.randint(3, 11)} for j in range(3)]
            max_val = _solve_knapsack_exact(cands, budget)
            floor = rng.randint(9, 15)
            if max_val >= floor:
                op = "stop"
                tool = "commit_pack"
            elif max_val >= floor - 3:
                op = "add"
                tool = "request_evidence"
            else:
                op = "remove"
                tool = "quarantine_pack"
            gold_obj = {"max_value": max_val, "op": op, "tool": tool}
            prompt = (
                f"NanCloud Cycle-3 Task: research_curate_tool (root={rid})\n"
                "Stage 1 (Research): Compute exact 0/1 knapsack max_value under budget.\n"
                f"Stage 2 (Curation): Compare max_value to floor={floor}: "
                "if max_value >= floor -> op='stop', tool='commit_pack'; "
                "elif max_value >= floor - 3 -> op='add', tool='request_evidence'; "
                "else -> op='remove', tool='quarantine_pack'.\n"
                f"Budget: {budget}, Floor: {floor}\n"
                f"Items: {json.dumps(cands, separators=(',', ':'))}\n"
                'Output JSON: {"max_value":<int>,"op":"stop|add|remove","tool":"<tool>"}'
            )
        else:
            # audit_repair_certify: Stage 1 violation audit -> Stage 2 minimal repair -> Stage 3 certified score
            has_leak = rng.random() < 0.35
            has_secret = rng.random() < 0.35
            base_score = rng.randint(60, 95)
            viols: list[str] = []
            if has_leak:
                viols.append("split_leak")
            if has_secret:
                viols.append("secret_present")
            if not viols:
                repair = "none"
                cert_score = base_score
                status = "CERTIFIED"
            elif len(viols) == 1:
                repair = "drop_leak" if has_leak else "scrub_secret"
                cert_score = max(0, base_score - 10)
                status = "REPAIR_REQUIRED"
            else:
                repair = "quarantine_all"
                cert_score = 0
                status = "REJECTED"
            gold_obj = {"certified_score": cert_score, "repair": repair, "status": status}
            prompt = (
                f"NanCloud Cycle-3 Task: audit_repair_certify (root={rid})\n"
                "Stage 1 (Audit): Check flags has_leak and has_secret.\n"
                "Stage 2 (Repair): 0 flags -> repair='none', status='CERTIFIED', certified_score=base_score; "
                "1 flag -> repair='drop_leak' (if has_leak) or 'scrub_secret' (if has_secret), "
                "status='REPAIR_REQUIRED', certified_score=max(0, base_score - 10); "
                "2 flags -> repair='quarantine_all', status='REJECTED', certified_score=0.\n"
                f"has_leak={str(has_leak).lower()}, has_secret={str(has_secret).lower()}, base_score={base_score}\n"
                'Output JSON: {"certified_score":<int>,"repair":"<repair>",'
                '"status":"CERTIFIED|REPAIR_REQUIRED|REJECTED"}'
            )

        items.append(
            RegistryItem(
                item_id=f"nc2:{rid}",
                canonical_root_id=rid,
                content_fingerprint=_normalize_content_fingerprint(prompt),
                adapter_id="nancloud_cycle3_multistage",
                specialist_role="compositional_c3",
                source_family=fam,
                native_score_name="cycle3_multistage_exact",
                rendering_contract="nancloud_c3_json_v1",
                system_prompt=SYS_CYCLE3_MULTI,
                user_prompt=prompt,
                gold_response=json.dumps(gold_obj, sort_keys=True, separators=(",", ":")),
                verifier_payload={"gold_obj": gold_obj},
                metadata={"cycle": 3, "family": fam},
            )
        )
    return items


def verify_nancloud_02_item(item: RegistryItem, response_text: str) -> NativeVerificationResult:
    """Verify any Cycle-1, Cycle-2, or Cycle-3 item strictly via its exact native verifier."""
    if item.adapter_id != "nancloud_cycle3_multistage":
        return verify_registry_item(item, response_text)
    parsed, parse_ok = _extract_first_json_object(response_text)
    if not parse_ok or parsed is None:
        return NativeVerificationResult(
            passed=False,
            native_score=0.0,
            native_score_name=item.native_score_name,
            exact_match=False,
            parse_ok=False,
            details={"reason": "json_parse_failed"},
        )
    gold = item.verifier_payload["gold_obj"]
    ok = parsed == gold
    return NativeVerificationResult(
        passed=ok,
        native_score=1.0 if ok else 0.0,
        native_score_name=item.native_score_name,
        exact_match=ok,
        parse_ok=True,
        details={},
    )


class ThreeCycleRegistry:
    """Deduplicated 3-cycle registry scaling Cycle 1 to 256-512 roots/role + Cycle 2 & Cycle 3."""

    version: str = REGISTRY_SCHEMA_VERSION

    def __init__(self, *, cb_examples_dir: Path | None = None, seed: int = 20261231) -> None:
        self.cb_examples_dir = cb_examples_dir
        self.seed = int(seed)
        self.sealed_reads: int = 0
        self.dedup_stats: dict[str, Any] = {}
        self.splits: dict[str, list[RegistryItem]] = {}

    def build_splits(
        self,
        *,
        c1_train_per_role: int = 256,
        c1_cal_per_role: int = 6,
        c1_dev_per_role: int = 6,
        c1_eval_per_role: int = 12,
        c2_train_total: int = 256,
        c2_dev_total: int = 18,
        c2_eval_total: int = 36,
        c3_train_total: int = 256,
        c3_dev_total: int = 18,
        c3_eval_total: int = 36,
    ) -> dict[str, list[RegistryItem]]:
        needed = c1_train_per_role + c1_cal_per_role + c1_dev_per_role + c1_eval_per_role
        pool = needed + 40

        raw_c1: list[RegistryItem] = []
        raw_c1.extend(_gen_gb5_research_items(pool, seed0=810_000))
        raw_c1.extend(_gen_gb5_tool_items(pool, seed0=820_000))
        raw_c1.extend(_gen_gb5_split_custody_items(pool, seed0=830_000))
        raw_c1.extend(_gen_datagoblin_curation_items(pool))
        raw_c1.extend(_gen_datagoblin_etiquette_items(min(pool // 2, 80), seed0=860_000))
        raw_c1.extend(_gen_gb5_recurrent_state_items(pool, seed0=840_000))
        raw_c1.extend(_gen_scaled_constitution_items(pool // 2 + 24, seed0=870_000))
        raw_c1.extend(_gen_gb5_guard_items(pool // 2 + 24, seed0=850_000))
        raw_c1.extend(_load_cb_examples_v1_items(self.cb_examples_dir))

        c2_raw = generate_cycle2_compositional_items(
            count=c2_train_total + c2_dev_total + c2_eval_total + 24, seed0=998_500
        )
        c3_raw = generate_cycle3_multistage_items(
            count=c3_train_total + c3_dev_total + c3_eval_total + 24, seed0=999_001
        )

        # 1. Fail-closed sealed-split firewall across ALL 3 cycles BEFORE deduplication
        for it in [*raw_c1, *c2_raw, *c3_raw]:
            blob = f"{it.item_id} {it.canonical_root_id} {it.user_prompt}".lower()
            for tok in FORBIDDEN_SEALED_SUBSTRINGS:
                if tok in blob:
                    self.sealed_reads += 1
                    raise RuntimeError(f"Fail-closed sealed split leak ({tok!r}) in {it.item_id}")

        # 2. Global root & content deduplication BEFORE splitting
        seen_roots: set[str] = set()
        seen_fps: set[str] = set()
        duplicates_dropped = 0

        def _accept(it: RegistryItem) -> bool:
            nonlocal duplicates_dropped
            if it.canonical_root_id in seen_roots or it.content_fingerprint in seen_fps:
                duplicates_dropped += 1
                return False
            seen_roots.add(it.canonical_root_id)
            seen_fps.add(it.content_fingerprint)
            return True

        c1_by_role: dict[str, list[RegistryItem]] = {r: [] for r in SPECIALIST_ROLES}
        for it in raw_c1:
            if it.specialist_role in c1_by_role and _accept(it):
                c1_by_role[it.specialist_role].append(it)

        splits: dict[str, list[RegistryItem]] = {
            "cal_blind": [],
            "dev_c1": [],
            "eval_c1": [],
            "dev_c2": [],
            "eval_c2": [],
            "dev_c3": [],
            "eval_c3": [],
        }

        for role in SPECIALIST_ROLES:
            by_adp: dict[str, list[RegistryItem]] = {}
            for it in c1_by_role[role]:
                by_adp.setdefault(it.adapter_id, []).append(it)
            rng = random.Random(self.seed + hash(role) % 10000)
            for alist in by_adp.values():
                rng.shuffle(alist)
            interleaved: list[RegistryItem] = []
            adp_keys = sorted(by_adp.keys())
            while any(by_adp[k] for k in adp_keys):
                for k in adp_keys:
                    if by_adp[k]:
                        interleaved.append(by_adp[k].pop())
            if len(interleaved) < needed:
                raise RuntimeError(f"Insufficient C1 roots for {role}: {len(interleaved)} < {needed}")

            c_end = c1_cal_per_role
            d_end = c_end + c1_dev_per_role
            e_end = d_end + c1_eval_per_role
            t_end = e_end + c1_train_per_role
            splits["cal_blind"].extend(interleaved[:c_end])
            splits["dev_c1"].extend(interleaved[c_end:d_end])
            splits["eval_c1"].extend(interleaved[d_end:e_end])
            splits[f"train_c1_{role}"] = interleaved[e_end:t_end]

        # Cycle 2 stratified by C2_FAMILIES
        c2_by_fam: dict[str, list[RegistryItem]] = {f: [] for f in C2_FAMILIES}
        for it in c2_raw:
            if it.source_family in c2_by_fam and _accept(it):
                c2_by_fam[it.source_family].append(it)
        c2_dev_pf = c2_dev_total // len(C2_FAMILIES)
        c2_eval_pf = c2_eval_total // len(C2_FAMILIES)
        c2_tr_rem = c2_train_total
        for i, fam in enumerate(C2_FAMILIES):
            pool_f = c2_by_fam[fam]
            splits["dev_c2"].extend(pool_f[:c2_dev_pf])
            splits["eval_c2"].extend(pool_f[c2_dev_pf : c2_dev_pf + c2_eval_pf])
            n_tr = c2_tr_rem // (len(C2_FAMILIES) - i)
            c2_tr_rem -= n_tr
            tr_slice = pool_f[c2_dev_pf + c2_eval_pf : c2_dev_pf + c2_eval_pf + n_tr]
            assert len(tr_slice) == n_tr, f"Insufficient C2 roots for {fam}: {len(tr_slice)} < {n_tr}"
            splits[f"train_c2_{fam}"] = tr_slice

        # Cycle 3 stratified by C3_FAMILIES
        c3_by_fam: dict[str, list[RegistryItem]] = {f: [] for f in C3_FAMILIES}
        for it in c3_raw:
            if it.source_family in c3_by_fam and _accept(it):
                c3_by_fam[it.source_family].append(it)
        c3_dev_pf = c3_dev_total // len(C3_FAMILIES)
        c3_eval_pf = c3_eval_total // len(C3_FAMILIES)
        c3_tr_rem = c3_train_total
        for i, fam in enumerate(C3_FAMILIES):
            pool_f = c3_by_fam[fam]
            splits["dev_c3"].extend(pool_f[:c3_dev_pf])
            splits["eval_c3"].extend(pool_f[c3_dev_pf : c3_dev_pf + c3_eval_pf])
            n_tr = c3_tr_rem // (len(C3_FAMILIES) - i)
            c3_tr_rem -= n_tr
            tr_slice = pool_f[c3_dev_pf + c3_eval_pf : c3_dev_pf + c3_eval_pf + n_tr]
            assert len(tr_slice) == n_tr, f"Insufficient C3 roots for {fam}: {len(tr_slice)} < {n_tr}"
            splits[f"train_c3_{fam}"] = tr_slice

        for sp_name, lst in splits.items():
            for it in lst:
                it.assigned_split = sp_name

        # 3. Assert ZERO pairwise root OR content overlap across ALL splits in ALL 3 cycles!
        overlap_count = 0
        sp_names = sorted(splits.keys())
        for i, s1 in enumerate(sp_names):
            r1 = {it.canonical_root_id for it in splits[s1]}
            f1 = {it.content_fingerprint for it in splits[s1]}
            for s2 in sp_names[i + 1 :]:
                r2 = {it.canonical_root_id for it in splits[s2]}
                f2 = {it.content_fingerprint for it in splits[s2]}
                overlap_count += len(r1 & r2) + len(f1 & f2)
        if overlap_count != 0:
            raise AssertionError(f"Cross-split root/content leakage: overlap_count={overlap_count}")

        self.splits = splits
        self.dedup_stats = {
            "registry_version": self.version,
            "raw_candidates_collected": len(raw_c1) + len(c2_raw) + len(c3_raw),
            "duplicates_dropped_before_split": duplicates_dropped,
            "unique_roots_assigned": sum(len(v) for v in splits.values()),
            "pairwise_root_and_fingerprint_overlaps": overlap_count,
            "sealed_reads": self.sealed_reads,
            "c1_train_per_role": c1_train_per_role,
            "c2_train_total": c2_train_total,
            "c3_train_total": c3_train_total,
            "split_counts": {k: len(v) for k, v in sorted(splits.items())},
            "eval_c1_adapters": sorted({it.adapter_id for it in splits["eval_c1"]}),
            "retention_canary_count": len(RETENTION_CANARY_40),
        }
        return splits

    def export_manifest(self) -> dict[str, Any]:
        payload = {
            "schema": self.version,
            "specialist_roles": list(SPECIALIST_ROLES),
            "c2_families": list(C2_FAMILIES),
            "c3_families": list(C3_FAMILIES),
            "deduplication_and_custody": self.dedup_stats,
        }
        payload["manifest_sha256"] = _sha256_text(json.dumps(payload, sort_keys=True))
        return payload
