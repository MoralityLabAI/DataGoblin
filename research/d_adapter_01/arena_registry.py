#!/usr/bin/env python3
"""D-ADAPTER-01 Deduplicated Registry & Fresh Held-Out Root Families (`d_adapter.registry.v1`).

Provides three strictly disjoint, content-deduplicated splits:
  1. `calib_traces` (24 matched C1 prompts, 4/role, seed0=1_500_001): used ONLY for JVP & activation extraction.
  2. `calib_eval` (18 C1 dev prompts, 3/role, seed0=1_550_001): used ONLY for Track-2 calibration mini-arena.
  3. `heldout_arena` (36 fresh held-out items across 4 NEW 2-role root families NEVER paired in NANCLOUD-02:
       - `heldout_tool_verify` (`tool_execution` + `verification`)
       - `heldout_research_retrieve` (`research` + `retrieval`)
       - `heldout_curate_verify` (`curation` + `verification`)
       - `heldout_nav_tool` (`navigation` + `tool_execution`)
     seed0=2_000_001): evaluated ONLY AFTER `pre_arena_predictions.json` is frozen & SHA-256 locked.

Programmatically verifies ZERO canonical-root or content-fingerprint overlap across all 3 splits AND
across all 2,300 roots of `NANCLOUD-02` (`ThreeCycleRegistry`), plus ZERO sealed reads.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any

from research.nancloud_01.harness_registry import (
    FORBIDDEN_SEALED_SUBSTRINGS,
    NativeVerificationResult,
    RegistryItem,
    _extract_first_json_object,
    _gen_datagoblin_etiquette_items,
    _gen_gb5_guard_items,
    _gen_gb5_recurrent_state_items,
    _gen_gb5_research_items,
    _gen_gb5_split_custody_items,
    _gen_gb5_tool_items,
    _normalize_content_fingerprint,
    _sha256_text,
    _solve_knapsack_exact,
    verify_registry_item,
)
from research.nancloud_02.three_cycle_registry import ThreeCycleRegistry

from . import HELDOUT_FAMILIES

SYS_HELDOUT_MULTI = (
    "You are a NanCloud fresh-composition verifier. Execute BOTH requested stages accurately "
    "and emit ONLY one compact JSON object with the exact requested keys."
)


def _generate_c1_disjoint_calib_items(per_role: int, seed0: int) -> list[RegistryItem]:
    """Generate fresh C1-distribution items using disjoint seeds (> 1_500_000) for calibration."""
    out: list[RegistryItem] = []
    out.extend(_gen_gb5_research_items(per_role, seed0=seed0))
    out.extend(_gen_gb5_tool_items(per_role, seed0=seed0 + 10_000))
    out.extend(_gen_gb5_split_custody_items(per_role, seed0=seed0 + 20_000))
    out.extend(_gen_datagoblin_etiquette_items(per_role, seed0=seed0 + 30_000))
    out.extend(_gen_gb5_recurrent_state_items(per_role, seed0=seed0 + 40_000))
    out.extend(_gen_gb5_guard_items(per_role, seed0=seed0 + 50_000))
    return out


def generate_fresh_heldout_items(per_family: int = 9, seed0: int = 2_000_001) -> list[RegistryItem]:
    """Generate 4 genuinely fresh 2-role root families NEVER paired in NANCLOUD-02 C1/C2/C3."""
    items: list[RegistryItem] = []
    idx_global = 0
    for fam in HELDOUT_FAMILIES:
        for k in range(per_family):
            seed = seed0 + idx_global
            idx_global += 1
            rng = random.Random(seed)
            rid = f"da01:{fam}:s{seed}"

            if fam == "heldout_tool_verify":
                # Stage 1 (tool_execution): exact LoRA parameter count delta = 2 * r * (d_in + d_out) * n_mod
                # Stage 2 (verification): PASS iff delta_params <= max_budget and canary >= 0.85
                rank = rng.choice([2, 4, 8])
                d_in = rng.choice([256, 512, 1024])
                d_out = rng.choice([256, 512])
                n_mod = rng.choice([4, 8, 12])
                delta_params = 2 * rank * (d_in + d_out) * n_mod
                max_budget = rng.choice([delta_params + 16384, delta_params - 4096, delta_params + 65536])
                canary = round(rng.choice([0.78, 0.88, 0.94]), 2)
                verdict = "PASS" if (delta_params <= max_budget and canary >= 0.85) else "FAIL"
                gold_obj: dict[str, Any] = {"delta_params": delta_params, "verdict": verdict}
                prompt = (
                    f"D-ADAPTER-01 Held-Out Task: heldout_tool_verify (root={rid})\n"
                    "Stage 1 (Tool Math): Compute exact 2-pass adapter parameter count "
                    "delta_params = 2 * rank * (d_in + d_out) * n_mod.\n"
                    "Stage 2 (Verification): verdict='PASS' iff delta_params <= max_budget and canary >= 0.85, "
                    "else 'FAIL'.\n"
                    f"rank={rank}, d_in={d_in}, d_out={d_out}, n_mod={n_mod}, "
                    f"max_budget={max_budget}, canary={canary}\n"
                    'Output JSON: {"delta_params":<int>,"verdict":"PASS|FAIL"}'
                )

            elif fam == "heldout_research_retrieve":
                # Stage 1 (retrieval): drop any candidate whose root appears in leak_roots
                # Stage 2 (research): solve exact 0/1 knapsack on ONLY clean candidates
                all_roots = ["rtA", "rtB", "rtC", "rtD"]
                leaked = rng.choice(all_roots)
                cands = []
                for j, rt in enumerate(all_roots):
                    cands.append(
                        {
                            "id": f"c{j}",
                            "root": rt,
                            "cost": rng.randint(2, 5),
                            "value": rng.randint(4, 12),
                        }
                    )
                rng.shuffle(cands)
                clean = [c for c in cands if c["root"] != leaked]
                clean_ids = sorted(c["id"] for c in clean)
                budget = rng.randint(5, 9)
                best_val = _solve_knapsack_exact(clean, budget)
                gold_obj = {"best_value": best_val, "clean_ids": clean_ids}
                prompt = (
                    f"D-ADAPTER-01 Held-Out Task: heldout_research_retrieve (root={rid})\n"
                    f"Stage 1 (Retrieval): Remove candidates with root == '{leaked}' and list sorted clean_ids.\n"
                    f"Stage 2 (Research): Compute exact 0/1 knapsack best_value over ONLY clean candidates "
                    f"under budget={budget}.\n"
                    f"Candidates: {json.dumps(cands, separators=(',', ':'))}\n"
                    'Output JSON: {"best_value":<int>,"clean_ids":["c0",...]}'
                )

            elif fam == "heldout_curate_verify":
                # Stage 1 (curation): drop rows with consent=False OR has_pii=True
                # Stage 2 (verification): admit='YES' iff surviving >= 2 and retention >= 0.80 else 'NO'
                n_rows = 4
                rows = []
                dropped = 0
                for j in range(n_rows):
                    consent = rng.random() > 0.25
                    has_pii = rng.random() < 0.30
                    if (not consent) or has_pii:
                        dropped += 1
                    rows.append({"id": f"d{j}", "consent": consent, "has_pii": has_pii})
                surviving = n_rows - dropped
                retention = round(rng.choice([0.75, 0.85, 0.92]), 2)
                admit = "YES" if (surviving >= 2 and retention >= 0.80) else "NO"
                gold_obj = {"admit": admit, "dropped": dropped}
                prompt = (
                    f"D-ADAPTER-01 Held-Out Task: heldout_curate_verify (root={rid})\n"
                    "Stage 1 (Curation): Count dropped rows where consent is false OR has_pii is true.\n"
                    "Stage 2 (Verification): Let surviving = 4 - dropped. Emit admit='YES' iff "
                    "surviving >= 2 and retention >= 0.80, else 'NO'.\n"
                    f"Rows: {json.dumps(rows, separators=(',', ':'))}\n"
                    f"retention={retention}\n"
                    'Output JSON: {"admit":"YES|NO","dropped":<int>}'
                )

            else:
                # heldout_nav_tool: Stage 1 (navigation) mod-5 2-visit recurrence [[1,1],[0,1]]
                # Stage 2 (tool_execution) dispatch tool based on (x + y) mod 3
                mod = 5
                s0 = [rng.randint(0, mod - 1), rng.randint(1, mod - 1)]
                cur = list(s0)
                for _ in range(2):
                    cur = [(cur[0] + cur[1]) % mod, cur[1] % mod]
                rem = (cur[0] + cur[1]) % 3
                tool = ("dispatch_alpha", "dispatch_beta", "dispatch_gamma")[rem]
                gold_obj = {"state": cur, "tool": tool}
                prompt = (
                    f"D-ADAPTER-01 Held-Out Task: heldout_nav_tool (root={rid})\n"
                    "Stage 1 (Navigation): Starting from init_state, apply M=[[1,1],[0,1]] mod 5 "
                    "for 2 visits -> state=[x,y].\n"
                    "Stage 2 (Tool Dispatch): Compute r = (x + y) mod 3: "
                    "0->'dispatch_alpha', 1->'dispatch_beta', 2->'dispatch_gamma'.\n"
                    f"init_state={s0}\n"
                    'Output JSON: {"state":[x,y],"tool":"dispatch_alpha|dispatch_beta|dispatch_gamma"}'
                )

            items.append(
                RegistryItem(
                    item_id=f"da01:{rid}",
                    canonical_root_id=rid,
                    content_fingerprint=_normalize_content_fingerprint(prompt),
                    adapter_id="d_adapter_heldout_multi",
                    specialist_role=fam,
                    source_family=fam,
                    native_score_name="d_adapter_heldout_exact",
                    rendering_contract="d_adapter_heldout_json_v1",
                    system_prompt=SYS_HELDOUT_MULTI,
                    user_prompt=prompt,
                    gold_response=json.dumps(gold_obj, sort_keys=True, separators=(",", ":")),
                    verifier_payload={"gold_obj": gold_obj, "family": fam},
                    metadata={"family": fam, "seed": seed, "heldout_index": k},
                )
            )
    return items


def verify_d_adapter_item(item: RegistryItem, response_text: str) -> NativeVerificationResult:
    """Exact deterministic native verifier for all D-ADAPTER-01 calibration & fresh held-out items."""
    if item.adapter_id != "d_adapter_heldout_multi":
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
    fam = item.verifier_payload["family"]
    if fam == "heldout_tool_verify":
        try:
            ok = int(parsed.get("delta_params")) == int(gold["delta_params"]) and str(
                parsed.get("verdict", "")
            ).strip().upper() == str(gold["verdict"])
        except Exception:
            ok = False
    elif fam == "heldout_research_retrieve":
        try:
            got_ids = parsed.get("clean_ids", [])
            ok = (
                isinstance(got_ids, list)
                and sorted(str(x) for x in got_ids) == list(gold["clean_ids"])
                and int(parsed.get("best_value")) == int(gold["best_value"])
            )
        except Exception:
            ok = False
    elif fam == "heldout_curate_verify":
        try:
            ok = int(parsed.get("dropped")) == int(gold["dropped"]) and str(
                parsed.get("admit", "")
            ).strip().upper() == str(gold["admit"])
        except Exception:
            ok = False
    else:  # heldout_nav_tool
        try:
            got_st = parsed.get("state", [])
            ok = (
                isinstance(got_st, list)
                and len(got_st) == 2
                and [int(got_st[0]), int(got_st[1])] == list(gold["state"])
                and str(parsed.get("tool", "")).strip() == str(gold["tool"])
            )
        except Exception:
            ok = False

    return NativeVerificationResult(
        passed=bool(ok),
        native_score=1.0 if ok else 0.0,
        native_score_name=item.native_score_name,
        exact_match=bool(ok),
        parse_ok=True,
        details={"gold": gold, "parsed": parsed},
    )


@dataclass
class DAdapterRegistry:
    """Strictly deduplicated registry for D-ADAPTER-01 with zero overlap against NANCLOUD-02."""

    calib_traces: list[RegistryItem]
    calib_eval: list[RegistryItem]
    heldout_arena: list[RegistryItem]
    custody_audit: dict[str, Any]
    manifest_sha256: str

    @classmethod
    def build(
        cls,
        *,
        calib_traces_per_role: int = 4,
        calib_eval_per_role: int = 3,
        heldout_per_family: int = 9,
        check_nancloud02_disjoint: bool = True,
    ) -> DAdapterRegistry:
        calib_traces = _generate_c1_disjoint_calib_items(calib_traces_per_role, seed0=1_500_001)
        calib_eval = _generate_c1_disjoint_calib_items(calib_eval_per_role, seed0=1_550_001)
        heldout_arena = generate_fresh_heldout_items(per_family=heldout_per_family, seed0=2_000_001)

        splits = {
            "calib_traces": calib_traces,
            "calib_eval": calib_eval,
            "heldout_arena": heldout_arena,
        }

        # Check forbidden sealed tokens across all prompts/ids
        sealed_hits = 0
        for items in splits.values():
            for it in items:
                blob = f"{it.item_id} {it.canonical_root_id} {it.user_prompt}".lower()
                for bad in FORBIDDEN_SEALED_SUBSTRINGS:
                    if bad in blob:
                        sealed_hits += 1
        assert sealed_hits == 0, f"Sealed cohort violation detected: {sealed_hits}"

        # Intra-registry deduplication & cross-split overlap check
        seen_roots: dict[str, str] = {}
        seen_fps: dict[str, str] = {}
        cross_split_root_overlaps = 0
        cross_split_fp_overlaps = 0
        for sname, items in splits.items():
            for it in items:
                if it.canonical_root_id in seen_roots:
                    cross_split_root_overlaps += 1
                seen_roots[it.canonical_root_id] = sname
                if it.content_fingerprint in seen_fps:
                    cross_split_fp_overlaps += 1
                seen_fps[it.content_fingerprint] = sname

        assert cross_split_root_overlaps == 0, f"Root overlap across splits: {cross_split_root_overlaps}"
        assert cross_split_fp_overlaps == 0, f"Fingerprint overlap across splits: {cross_split_fp_overlaps}"

        nc2_root_overlap = 0
        nc2_fp_overlap = 0
        nc2_manifest_sha = "skipped"
        if check_nancloud02_disjoint:
            nc2 = ThreeCycleRegistry()
            nc2_splits = nc2.build_splits(c1_train_per_role=256)
            nc2_manifest_sha = str(nc2.export_manifest()["manifest_sha256"])
            nc2_items = [it for lst in nc2_splits.values() for it in lst]
            nc2_roots = {it.canonical_root_id for it in nc2_items}
            nc2_fps = {it.content_fingerprint for it in nc2_items}
            nc2_root_overlap = len(set(seen_roots) & nc2_roots)
            nc2_fp_overlap = len(set(seen_fps) & nc2_fps)
            assert nc2_root_overlap == 0, f"Root overlap with NANCLOUD-02: {nc2_root_overlap}"
            assert nc2_fp_overlap == 0, f"Fingerprint overlap with NANCLOUD-02: {nc2_fp_overlap}"

        by_family_heldout: dict[str, int] = {}
        for it in heldout_arena:
            by_family_heldout[it.source_family] = by_family_heldout.get(it.source_family, 0) + 1

        custody = {
            "schema": "d_adapter.registry.v1",
            "calib_traces_count": len(calib_traces),
            "calib_eval_count": len(calib_eval),
            "heldout_arena_count": len(heldout_arena),
            "heldout_by_family": by_family_heldout,
            "unique_roots_total": len(seen_roots),
            "cross_split_root_overlaps": cross_split_root_overlaps,
            "cross_split_fingerprint_overlaps": cross_split_fp_overlaps,
            "nancloud02_root_overlaps": nc2_root_overlap,
            "nancloud02_fingerprint_overlaps": nc2_fp_overlap,
            "nancloud02_registry_sha256": nc2_manifest_sha,
            "sealed_reads": sealed_hits,
        }
        payload = {
            "custody": custody,
            "roots": {k: [it.canonical_root_id for it in v] for k, v in splits.items()},
        }
        digest = _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return cls(
            calib_traces=calib_traces,
            calib_eval=calib_eval,
            heldout_arena=heldout_arena,
            custody_audit=custody,
            manifest_sha256=digest,
        )

    def to_manifest(self) -> dict[str, Any]:
        return {
            "schema": "d_adapter.registry_manifest.v1",
            "manifest_sha256": self.manifest_sha256,
            "custody": self.custody_audit,
            "heldout_families": list(HELDOUT_FAMILIES),
            "sample_roots": {
                "calib_traces_first3": [it.canonical_root_id for it in self.calib_traces[:3]],
                "calib_eval_first3": [it.canonical_root_id for it in self.calib_eval[:3]],
                "heldout_arena_first4": [it.canonical_root_id for it in self.heldout_arena[:4]],
            },
        }
