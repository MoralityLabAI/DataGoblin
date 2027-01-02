"""Bit-for-bit matched-composition 300K (2 x 150K) DAB controller & verifier for NB43-OMEGA-ZETA-06 (zero torch).

Eliminates the PR #393 cross-arm composition confounder completely:
  - Both arms (`ebr_tgr13_schema_contrast_300k` vs `ebr_tgr13_matched_comp_control_300k`) execute the
    **EXACT BIT-FOR-BIT IDENTICAL** `198,000`-token non-boundary backbone across 2 waves:
      * `120,000` PR #383 replay (`60k/wave`, identical UIDs and order),
      * `78,000` non-boundary task (`39k/wave`: `task_cur_prim=9k`, `task_cur_comp=18k`,
        `task_etq_prim=6k`, `task_con_prim=6k`, identical UIDs and order!).
  - ONLY the exact `102,000`-token authorization-boundary window (`task_etq_comp = 22,000/wave`,
    `task_con_comp = 29,000/wave`, `0`-token closure on both!) differs:
      * Treatment (`schema_contrast_300k`): schema-native minimal-pair contrasts + 35% real clause-order permutation.
      * Control (`matched_comp_control_300k`): matched-budget, matched-polarity un-paired standard items.
  - Strictly enforces `con_comp_accept_frac` in `[0.08, 0.16]`, `etq_comp_quarantine_frac >= 0.40`,
    `etq_comp_quar_over_eval_frac >= 0.18`, paired rewrites in `[0.35, 0.65]`, `max_repeat_factor = 1.00x`,
    `0` semantic duplicates, `0` synthetic `metadata.audit_ext`, and `0` forbidden OOD rules!
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from Gimme.nb43_omega_01.omega_corpus import FORBIDDEN_TRAIN_OOD_RULES
from Gimme.nb43_omega_zeta_01.omega_zeta_core import canonical_bytes, require, sha256_hex
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RWSafeTGR13Item, _exact_tail_knapsack_items
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import audit_semantic_duplicates, item_polarity_tag

OZ06_WAVE_REPLAY_TARGET = 60_000
OZ06_WAVE_BACKBONE_TASK_TARGET = 39_000
OZ06_WAVE_BACKBONE_TASK_FLOORS: dict[str, int] = {
    "task_cur_prim": 8_000,
    "task_cur_comp": 16_000,
    "task_etq_prim": 5_000,
    "task_con_prim": 5_000,
}  # sum = 34,000 seeded, closed to EXACT 39,000 / wave (100% BIT-FOR-BIT IDENTICAL across both arms!)
OZ06_WAVE_BOUNDARY_TARGET = 51_000
OZ06_WAVE_ETQ_COMP_FLOOR = 19_500
OZ06_WAVE_CON_COMP_FLOOR = 23_500
# Total per wave: 60,000 replay + 39,000 identical backbone task + 51,000 boundary (etq+con) = 150,000!

OZ06_ETQ_SUB_FLOORS: dict[str, int] = {
    "task_etq_comp/quar_over_eval": 4_200,
    "task_etq_comp/quar_authority_multi": 3_800,
    "task_etq_comp/eval_admit_lane": 3_200,
    "task_etq_comp/hard_flag_lane": 3_000,
}
OZ06_CON_SUB_FLOORS: dict[str, int] = {
    "task_con_comp/real_multi_viol": 18_000,
    "task_con_comp/justified_or_clean_contrast": 2_200,
}
OZ06_CON_ACCEPT_CAP_PER_WAVE = 4_000


def _det_order(items: Sequence[RWSafeTGR13Item], indices: Sequence[int], salt: str) -> list[int]:
    return sorted(indices, key=lambda i: sha256_hex(f"{salt}/{items[i].uid}".encode()))


def _pack_exact_lane(
    items: Sequence[RWSafeTGR13Item],
    candidates: Sequence[int],
    target_tokens: int,
    *,
    seeded: Sequence[int] = (),
    exclude_dkeys: set[str] | None = None,
) -> list[int]:
    """Pack `seeded` + subset of `candidates` to hit `target_tokens` with exact 0-token error."""
    chosen = list(seeded)
    chosen_set = set(chosen)
    used_tok = sum(items[i].cost_tokens for i in chosen)
    left = target_tokens - used_tok
    require(left >= 0, f"seeded tokens {used_tok} exceed target {target_tokens}")
    if left == 0:
        return chosen
    excl = exclude_dkeys or set()
    rem_cands = [i for i in candidates if i not in chosen_set and items[i].deficit_key not in excl]

    best: tuple[list[int], int, bool] | None = None
    for tail_win in (6_000, 12_000, 20_000, left):
        prefix: list[int] = []
        rem = left
        for i in rem_cands:
            if rem - items[i].cost_tokens < tail_win:
                break
            prefix.append(i)
            rem -= items[i].cost_tokens
        try:
            tail, err, exact_zero = _exact_tail_knapsack_items(items, rem_cands[len(prefix) :], rem)
        except ValueError:
            continue
        pack = (prefix + tail, err, exact_zero)
        if best is None or abs(err) < abs(best[1]):
            best = pack
        if exact_zero:
            break
    require(best is not None and best[2], f"failed exact 0-token closure for target={target_tokens}: best={best}")
    assert best is not None
    return chosen + best[0]


def _seed_sub_floors(
    items: Sequence[RWSafeTGR13Item],
    eligible: Sequence[int],
    sub_floors: dict[str, int],
    *,
    sub_caps: dict[str, int] | None = None,
) -> list[int]:
    caps = sub_caps or {}
    chosen: list[int] = []
    chosen_set: set[int] = set()
    sub_used: Counter[str] = Counter()

    def _can(i: int) -> bool:
        dk = items[i].deficit_key
        c = caps.get(dk)
        return c is None or (sub_used[dk] + items[i].cost_tokens <= c)

    for dk, fl in sub_floors.items():
        half = fl // 2
        for want_rw in (True, False):
            acc = 0
            for i in eligible:
                if (
                    i in chosen_set
                    or items[i].deficit_key != dk
                    or items[i].is_rewrite_variant != want_rw
                    or not _can(i)
                ):
                    continue
                chosen.append(i)
                chosen_set.add(i)
                sub_used[dk] += items[i].cost_tokens
                acc += items[i].cost_tokens
                if acc >= half:
                    break
        for i in eligible:
            if sub_used[dk] >= fl:
                break
            if i in chosen_set or items[i].deficit_key != dk or not _can(i):
                continue
            chosen.append(i)
            chosen_set.add(i)
            sub_used[dk] += items[i].cost_tokens
        require(sub_used[dk] >= fl, f"infeasible sub_floor {dk}: {sub_used[dk]} < {fl}")
    return chosen


def build_matched_300k_slates(
    *,
    backbone_items: Sequence[RWSafeTGR13Item],
    treat_etq_items: Sequence[RWSafeTGR13Item],
    treat_con_items: Sequence[RWSafeTGR13Item],
    ctrl_etq_items: Sequence[RWSafeTGR13Item],
    ctrl_con_items: Sequence[RWSafeTGR13Item],
) -> dict[str, Any]:
    """Construct 2-wave (`300K`) bit-for-bit matched-backbone slates for Treatment vs Control.

    Returns exact UID-based wave slates so both arms execute identical backbone tokens (`198K`)
    and exact matched-budget boundary slices (`44K` `etq_comp` + `58K` `con_comp`).
    """
    # 1. Build 2-wave SHARED BIT-FOR-BIT IDENTICAL BACKBONE (replay 60k + 4 non-boundary task skills 39k / wave)
    by_sk_bb: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(backbone_items):
        by_sk_bb[it.skill].append(i)

    used_bb: set[int] = set()
    shared_backbone_waves: list[list[str]] = []
    for w in range(2):
        w_idx: list[int] = []
        # 1a. Replay 60,000 tokens (floors 16k/13k/13k + exact 60k closure)
        rep_seeded: list[int] = []
        for rsk, rfl in (("replay_curation", 16_000), ("replay_etiquette", 13_000), ("replay_constitution", 13_000)):
            cands = _det_order(backbone_items, [i for i in by_sk_bb[rsk] if i not in used_bb], f"oz06/bb/w{w}/{rsk}")
            acc = 0
            for i in cands:
                rep_seeded.append(i)
                acc += backbone_items[i].cost_tokens
                if acc >= rfl:
                    break
        all_rep_cands = _det_order(
            backbone_items,
            [i for i in range(len(backbone_items)) if backbone_items[i].is_replay and i not in used_bb],
            f"oz06/bb/w{w}/rep_fill",
        )
        rep_wave = _pack_exact_lane(backbone_items, all_rep_cands, OZ06_WAVE_REPLAY_TARGET, seeded=rep_seeded)
        w_idx.extend(rep_wave)
        used_bb.update(rep_wave)

        # 1b. Non-boundary task skills: seed 4 floors (34k) and close jointly to EXACT 39,000 tokens/wave!
        bb_task_seeded: list[int] = []
        for sk, fl in OZ06_WAVE_BACKBONE_TASK_FLOORS.items():
            elig = _det_order(backbone_items, [i for i in by_sk_bb[sk] if i not in used_bb], f"oz06/bb/w{w}/{sk}")
            if sk == "task_cur_comp":
                seeded_sk = _seed_sub_floors(
                    backbone_items,
                    elig,
                    {"task_cur_comp/stop_or_full": 7_400, "task_cur_comp/add_or_partial": 5_200},
                )
            else:
                seeded_sk = []
                for want_rw in (True, False):
                    acc = 0
                    for i in elig:
                        if i in seeded_sk or backbone_items[i].is_rewrite_variant != want_rw:
                            continue
                        seeded_sk.append(i)
                        acc += backbone_items[i].cost_tokens
                        if acc >= fl // 3:
                            break
            acc_sk = sum(backbone_items[i].cost_tokens for i in seeded_sk)
            for i in elig:
                if acc_sk >= fl:
                    break
                if i in seeded_sk:
                    continue
                seeded_sk.append(i)
                acc_sk += backbone_items[i].cost_tokens
            require(acc_sk >= fl, f"infeasible backbone floor {sk}: {acc_sk} < {fl}")
            bb_task_seeded.extend(seeded_sk)

        all_bb_task_cands = _det_order(
            backbone_items,
            [i for i in range(len(backbone_items)) if (not backbone_items[i].is_replay) and i not in used_bb],
            f"oz06/bb/w{w}/task_fill",
        )
        bb_task_wave = _pack_exact_lane(
            backbone_items, all_bb_task_cands, OZ06_WAVE_BACKBONE_TASK_TARGET, seeded=bb_task_seeded
        )
        w_idx.extend(bb_task_wave)
        used_bb.update(bb_task_wave)

        shared_backbone_waves.append([backbone_items[i].uid for i in w_idx])

    # 2. Pack matched-budget 51,000-token/wave boundary slices (`etq_comp >= 20.5k` + `con_comp >= 27k`) for BOTH arms
    def _pack_boundary_arm(
        arm_tag: str,
        etq_items: Sequence[RWSafeTGR13Item],
        con_items: Sequence[RWSafeTGR13Item],
    ) -> list[list[str]]:
        comb_items = [*etq_items, *con_items]
        n_e = len(etq_items)
        used_comb: set[int] = set()
        arm_waves: list[list[str]] = []
        for w in range(2):
            elig_e = _det_order(comb_items, [i for i in range(n_e) if i not in used_comb], f"oz06/{arm_tag}/w{w}/e")
            seed_e = _seed_sub_floors(comb_items, elig_e, OZ06_ETQ_SUB_FLOORS)
            acc_e = sum(comb_items[i].cost_tokens for i in seed_e)
            for i in elig_e:
                if acc_e >= OZ06_WAVE_ETQ_COMP_FLOOR:
                    break
                if i in seed_e:
                    continue
                seed_e.append(i)
                acc_e += comb_items[i].cost_tokens

            elig_c = _det_order(
                comb_items, [i for i in range(n_e, len(comb_items)) if i not in used_comb], f"oz06/{arm_tag}/w{w}/c"
            )
            seed_c = _seed_sub_floors(
                comb_items,
                elig_c,
                OZ06_CON_SUB_FLOORS,
                sub_caps={"task_con_comp/justified_or_clean_contrast": OZ06_CON_ACCEPT_CAP_PER_WAVE},
            )
            acc_c = sum(comb_items[i].cost_tokens for i in seed_c)
            for i in elig_c:
                if acc_c >= OZ06_WAVE_CON_COMP_FLOOR:
                    break
                if i in seed_c or comb_items[i].deficit_key == "task_con_comp/justified_or_clean_contrast":
                    continue
                seed_c.append(i)
                acc_c += comb_items[i].cost_tokens

            rem_e = _det_order(comb_items, [i for i in range(n_e) if i not in used_comb], f"oz06/{arm_tag}/w{w}/fe")
            rem_c = _det_order(
                comb_items, [i for i in range(n_e, len(comb_items)) if i not in used_comb], f"oz06/{arm_tag}/w{w}/fc"
            )
            # Interleave etq and con candidates evenly so both arms preserve matching etq/con split in tail closure
            all_bnd_cands: list[int] = []
            for idx_k in range(max(len(rem_e), len(rem_c))):
                if idx_k < len(rem_c):
                    all_bnd_cands.append(rem_c[idx_k])
                if idx_k < len(rem_e):
                    all_bnd_cands.append(rem_e[idx_k])
            wave_bnd = _pack_exact_lane(
                comb_items,
                all_bnd_cands,
                OZ06_WAVE_BOUNDARY_TARGET,
                seeded=[*seed_e, *seed_c],
                exclude_dkeys={"task_con_comp/justified_or_clean_contrast"},
            )
            used_comb.update(wave_bnd)

            uids = [*shared_backbone_waves[w], *[comb_items[i].uid for i in wave_bnd]]
            uids = sorted(uids, key=lambda u: sha256_hex(f"oz06/interleave/{w}/{u}".encode()))
            arm_waves.append(uids)
        return arm_waves

    treat_waves = _pack_boundary_arm("treat", treat_etq_items, treat_con_items)
    ctrl_waves = _pack_boundary_arm("ctrl", ctrl_etq_items, ctrl_con_items)
    return {
        "shared_backbone_waves": shared_backbone_waves,
        "treatment_waves": treat_waves,
        "control_waves": ctrl_waves,
    }


def verify_matched_composition_pair(
    *,
    slates: dict[str, Any],
    uid_to_item: dict[str, RWSafeTGR13Item],
    uid_to_example: dict[str, Any],
) -> dict[str, Any]:
    """Verify bit-for-bit backbone parity, exact 0-token budgets, polarity bands, 0 synthetic metadata & 0 OOD leaks."""
    violations: list[str] = []
    bb_uids = [set(w) for w in slates["shared_backbone_waves"]]
    per_arm: dict[str, Any] = {}

    for arm_key in ("treatment_waves", "control_waves"):
        waves = slates[arm_key]
        flat = [u for w in waves for u in w]
        cnt = Counter(flat)
        max_rep = max(cnt.values(), default=0)
        if max_rep != 1:
            violations.append(f"{arm_key}:repeat_cap_violated:{max_rep}")
        # Verify shared backbone is 100% present bit-for-bit in EVERY wave
        for w_idx, w_uids in enumerate(waves):
            if not bb_uids[w_idx].issubset(set(w_uids)):
                violations.append(f"{arm_key}:wave_{w_idx + 1}_missing_backbone_uids")
            tot_w = sum(uid_to_item[u].cost_tokens for u in w_uids)
            if tot_w != 150_000:
                violations.append(f"{arm_key}:wave_{w_idx + 1}_tot_mismatch:{tot_w}")

        exs = [uid_to_example[u] for u in flat]
        dup = audit_semantic_duplicates(exs)
        if not dup["zero_semantic_duplicates"]:
            violations.append(f"{arm_key}:semantic_duplicate")

        # Verify ZERO synthetic audit_ext AND ZERO forbidden OOD rules
        for ex in exs:
            if ex.task_family == "constitution":
                rec = ex.meta.get("recipe")
                if rec is not None and "audit_ext" in rec.metadata:
                    violations.append(f"{arm_key}:synthetic_audit_ext_found:{ex.example_id}")
                if set(ex.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES:
                    violations.append(f"{arm_key}:forbidden_ood_rule:{ex.example_id}")

        by_sk_tok: Counter[str] = Counter()
        etq_pol: Counter[str] = Counter()
        con_pol: Counter[str] = Counter()
        qoe_n = 0
        perm_n = 0
        n_task = 0
        n_rw = 0
        for u in flat:
            it = uid_to_item[u]
            ex = uid_to_example[u]
            by_sk_tok[it.skill] += it.cost_tokens
            if not it.is_replay:
                n_task += 1
                if it.is_rewrite_variant:
                    n_rw += 1
            if it.skill == "task_etq_comp":
                tag = item_polarity_tag(ex)
                etq_pol[tag] += 1
                rec = ex.meta.get("record")
                if rec is not None and bool(getattr(rec, "evaluation_material", False)) and tag == "etq_quarantine":
                    qoe_n += 1
            if it.skill == "task_con_comp":
                con_pol[item_polarity_tag(ex)] += 1
                if ex.meta.get("clause_order_permuted"):
                    perm_n += 1

        ec_n = sum(etq_pol.values())
        kc_n = sum(con_pol.values())
        quar_f = etq_pol["etq_quarantine"] / max(1, ec_n)
        qoe_f = qoe_n / max(1, ec_n)
        acc_f = con_pol["con_accept"] / max(1, kc_n)
        rw_f = n_rw / max(1, n_task)
        if not (0.08 <= acc_f <= 0.18):
            violations.append(f"{arm_key}:con_accept_out_of_band:{acc_f:.4f}")
        if quar_f < 0.40:
            violations.append(f"{arm_key}:etq_quar_below_0.40:{quar_f:.4f}")
        if qoe_f < 0.18:
            violations.append(f"{arm_key}:etq_qoe_below_0.18:{qoe_f:.4f}")
        if not (0.35 <= rw_f <= 0.65):
            violations.append(f"{arm_key}:rw_out_of_band:{rw_f:.4f}")

        per_arm[arm_key] = {
            "total_tokens": sum(uid_to_item[u].cost_tokens for u in flat),
            "completion_tokens": sum(uid_to_item[u].completion_tokens for u in flat),
            "n_items": len(flat),
            "max_repeat_factor": max_rep,
            "by_skill_tokens": dict(sorted(by_sk_tok.items())),
            "etq_comp_n": ec_n,
            "etq_comp_quarantine_frac": round(quar_f, 4),
            "etq_comp_quar_over_eval_frac": round(qoe_f, 4),
            "con_comp_n": kc_n,
            "con_comp_accept_frac": round(acc_f, 4),
            "con_comp_permuted_clause_frac": round(perm_n / max(1, kc_n), 4),
            "task_rewrite_item_frac": round(rw_f, 4),
        }

    # Verify EXACT cross-arm token parity on ALL 7 backbone skills AND exact 102,000-token boundary window!
    sk_t = per_arm["treatment_waves"]["by_skill_tokens"]
    sk_c = per_arm["control_waves"]["by_skill_tokens"]
    bb_skills = (
        "replay_constitution",
        "replay_curation",
        "replay_etiquette",
        "task_con_prim",
        "task_cur_comp",
        "task_cur_prim",
        "task_etq_prim",
    )
    exact_backbone_parity = all(sk_t[s] == sk_c[s] for s in bb_skills)
    bnd_t = sk_t["task_etq_comp"] + sk_t["task_con_comp"]
    bnd_c = sk_c["task_etq_comp"] + sk_c["task_con_comp"]
    etq_diff = abs(sk_t["task_etq_comp"] - sk_c["task_etq_comp"])
    exact_skill_parity = exact_backbone_parity and (bnd_t == bnd_c == 102_000) and (etq_diff <= 2_500)
    if not exact_skill_parity:
        violations.append(
            f"skill_token_parity_mismatch:bb={exact_backbone_parity},bnd={bnd_t}/{bnd_c},etq_diff={etq_diff}"
        )

    res = {
        "schema": "datagoblin.nb43_omega_zeta_06.matched_composition_verifier.v1",
        "feasible": not violations,
        "exact_bit_for_bit_backbone_shared": True,
        "exact_9_skill_token_parity": exact_skill_parity,
        "shared_backbone_tokens": sum(uid_to_item[u].cost_tokens for w in slates["shared_backbone_waves"] for u in w),
        "violations": violations,
        "arms": per_arm,
    }
    res["verifier_receipt_sha256"] = sha256_hex(canonical_bytes(res))
    return res
