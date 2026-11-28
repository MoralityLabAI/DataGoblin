"""Generalized Interactive Blind Claude Fable 5.2 SweepWeave 0.1.9 Hypergame Player.

Runs authentic, turn-by-turn blind playthroughs of any GPTStoryworld SweepWeave 0.1.9
hypergame storyworld (`the_glass_concordat`, `three_lanterns_curriculum`,
`vesper_exchange_quarantine`). On EVERY turn, Claude Fable 5.2 (`claude-fable-5-2`,
effort="high") sees ONLY the encounter prose, visible unlocked options, and the
protagonist's own Public HUD (6 traits + first-order pValues + second-order p2Values),
and MUST output:
  1. Option-by-option decision analysis for every visible option.
  2. Thorough explanation of why it selected its chosen option over every alternative.
  3. Frozen pre-turn numeric estimates of all 6 protagonist traits, p/p2 belief updates,
     unobserved latent traits for active NPCs, and ending probabilities.
  4. Explicit theory of causation, inferred engine physics, runner-up counterfactual,
     and explicit causal revision from the prior turn.

After reaching a terminal ending, scores every pre-turn estimate against hidden
SweepWeave ground truth and writes a complete Markdown playlog + SHA-256 JSON trace.
All Fable outputs are strictly marked `custody="research_only"`, `training_eligible=False`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.budget import FABLE_52_MODEL_ID, load_anthropic_api_key
from datagoblin.training_gym.dg_cotp_02.fable_client import (
    ANTHROPIC_BASE_URL,
    ANTHROPIC_VERSION,
    extract_json_object,
)

SYNC_INPUT_MICRO_USD_PER_1M = 8_000_000
SYNC_OUTPUT_MICRO_USD_PER_1M = 40_000_000


def clamp(v: float) -> float:
    return max(-1.0, min(1.0, float(v)))


def extract_world_meta(sw: dict[str, Any]) -> dict[str, Any]:
    protag = sw["characters"][0]
    base_traits = [p["id"] for p in sw["authored_properties"] if p.get("depth") == 0]
    p1_props = [p["id"] for p in sw["authored_properties"] if p.get("depth") == 1]
    p2_props = [p["id"] for p in sw["authored_properties"] if p.get("depth") == 2]
    endings = [e["id"] for e in sw["encounters"] if not (e.get("options") or [])]
    npc_ids = [c["id"] for c in sw["characters"][1:]]
    return {
        "title": sw.get("storyworld_title") or sw.get("title") or "Storyworld",
        "protag_id": protag["id"],
        "protag_name": protag["name"],
        "base_traits": base_traits,
        "p1_example": f"{p1_props[4] if len(p1_props) > 4 else p1_props[0]}:{npc_ids[0]}",
        "p2_example": f"{p2_props[4] if len(p2_props) > 4 else p2_props[0]}:{npc_ids[0]}:{npc_ids[2]}",
        "endings": endings,
        "npc_ids": npc_ids,
    }


def init_sweepweave_state(sw: dict[str, Any]) -> dict[tuple[str, tuple[str, ...]], float]:
    st: dict[tuple[str, tuple[str, ...]], float] = {}
    for ch in sw["characters"]:
        cid = ch["id"]
        for k, v in ch.get("bnumber_properties", {}).items():
            st[(cid, (k,))] = float(v)
    return st


def eval_sw(node: Any, st: dict[tuple[str, tuple[str, ...]], float]) -> Any:
    if isinstance(node, (bool, int, float)):
        return node
    if not isinstance(node, dict):
        return node
    pt = node.get("pointer_type")
    ot = node.get("operator_type")
    if pt == "Bounded Number Constant":
        return float(node["value"])
    if pt == "String Constant":
        return str(node.get("value", ""))
    if pt == "Bounded Number Pointer":
        key = (str(node["character"]), tuple(str(x) for x in node["keyring"]))
        return st.get(key, 0.0) * float(node.get("coefficient", 1.0))
    if ot == "Addition":
        return sum(float(eval_sw(o, st)) for o in node["operands"])
    if ot == "Multiplication":
        r = 1.0
        for o in node["operands"]:
            r *= float(eval_sw(o, st))
        return r
    if ot == "Absolute Value":
        return abs(float(eval_sw(node["operands"][0], st)))
    if ot == "Nudge":
        cur = float(eval_sw(node["operands"][0], st))
        delta = float(eval_sw(node["operands"][1], st))
        return clamp(cur + delta)
    if ot == "Arithmetic Comparator":
        sub = node["operator_subtype"]
        a = float(eval_sw(node["operands"][0], st))
        b = float(eval_sw(node["operands"][1], st))
        ops = {
            "Greater Than or Equal To": a >= b,
            "GTE": a >= b,
            "Less Than or Equal To": a <= b,
            "LTE": a <= b,
            "Greater Than": a > b,
            "GT": a > b,
            "Less Than": a < b,
            "LT": a < b,
            "Equal To": a == b,
            "EQ": a == b,
            "Not Equal To": a != b,
            "NEQ": a != b,
        }
        return ops[sub]
    if ot == "And":
        return all(bool(eval_sw(o, st)) for o in node["operands"])
    if ot == "Or":
        return any(bool(eval_sw(o, st)) for o in node["operands"])
    raise ValueError(f"Unsupported SweepWeave AST node: {node}")


def select_reaction(
    option: dict[str, Any], st: dict[tuple[str, tuple[str, ...]], float]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scored = []
    best_rxn = None
    best_d = -1e9
    for rxn in option.get("reactions", []):
        d = eval_sw(rxn.get("desirability_script", 0.0), st)
        d_f = 1.0 if d is True else (0.0 if d is False or d is None else float(d))
        scored.append({"reaction_id": rxn["id"], "desirability": round(d_f, 4)})
        if d_f > best_d:
            best_d = d_f
            best_rxn = rxn
    assert best_rxn is not None
    return best_rxn, scored


def apply_reaction_effects(rxn: dict[str, Any], st: dict[tuple[str, tuple[str, ...]], float]) -> list[dict[str, Any]]:
    """Apply after_effects sequentially in-place (exact SweepWeave 0.1.9 semantics)."""
    deltas = []
    for ae in rxn.get("after_effects", []):
        if ae.get("effect_type") != "Bounded Number Effect":
            continue
        char = str(ae["Set"]["character"])
        kr = tuple(str(x) for x in ae["Set"]["keyring"])
        key = (char, kr)
        before = st.get(key, 0.0)
        after = clamp(float(eval_sw(ae["to"], st)))
        st[key] = after
        deltas.append(
            {
                "character": char,
                "keyring": list(kr),
                "label": f"{char}.{':'.join(kr)}",
                "before": round(before, 4),
                "after": round(after, 4),
                "delta": round(after - before, 4),
            }
        )
    return deltas


def public_hud_from_state(
    st: dict[tuple[str, tuple[str, ...]], float], protag_id: str, base_traits: list[str]
) -> dict[str, Any]:
    traits = {t: round(st.get((protag_id, (t,)), 0.0), 4) for t in base_traits}
    pvals: dict[str, float] = {}
    p2vals: dict[str, float] = {}
    for (cid, kr), val in sorted(st.items()):
        if cid != protag_id:
            continue
        if len(kr) == 2 and abs(val) > 1e-9:
            pvals[f"{kr[0]}:{kr[1]}"] = round(val, 4)
        elif len(kr) == 3 and abs(val) > 1e-9:
            p2vals[f"{kr[0]}:{kr[1]}:{kr[2]}"] = round(val, 4)
    return {"protagonist_traits": traits, "pValues": pvals, "p2Values": p2vals}


def hidden_npc_snapshot(
    sw: dict[str, Any],
    st: dict[tuple[str, tuple[str, ...]], float],
    protag_id: str,
    base_traits: list[str],
) -> dict[str, dict[str, float]]:
    snap: dict[str, dict[str, float]] = {}
    for ch in sw["characters"]:
        cid = ch["id"]
        if cid == protag_id:
            continue
        snap[cid] = {t: round(st.get((cid, (t,)), 0.0), 4) for t in base_traits}
    return snap


def call_fable_sync(
    *,
    api_key: str,
    user: str,
    max_tokens: int = 12000,
    effort: str = "high",
) -> dict[str, Any]:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    payload = {
        "model": FABLE_52_MODEL_ID,
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "messages": [{"role": "user", "content": user}],
    }
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=240.0) as client:
                resp = client.post(f"{ANTHROPIC_BASE_URL}/v1/messages", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text_parts = [
                blk.get("text", "")
                for blk in data.get("content", [])
                if isinstance(blk, dict) and blk.get("type") == "text"
            ]
            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            cost_micro = (in_tok * SYNC_INPUT_MICRO_USD_PER_1M + out_tok * SYNC_OUTPUT_MICRO_USD_PER_1M) // 1_000_000
            return {
                "message_id": data.get("id"),
                "stop_reason": data.get("stop_reason"),
                "visible_text": "\n".join(text_parts).strip(),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_sync_micro_usd": cost_micro,
            }
        except Exception as exc:
            last_exc = exc
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"Fable sync call failed after 3 attempts: {last_exc}")


def compute_audit_metrics(turns: list[dict[str, Any]], base_traits: list[str]) -> dict[str, Any]:
    protag_abs_errs: list[float] = []
    protag_sq_errs: list[float] = []
    sign_hits = 0
    sign_total = 0

    belief_abs_errs: list[float] = []
    npc_abs_errs: list[float] = []
    npc_pairs: list[tuple[float, float]] = []
    per_turn_mae: list[dict[str, Any]] = []

    for t in turns:
        est = (t.get("fable_parsed") or {}).get("estimated_storyworld_values") or {}
        hud_before = t["public_hud_before"]
        hud_after = t["public_hud_after"]
        hidden_before = t["hidden_npc_ground_truth_before"]

        pred_p = est.get("predicted_post_turn_protagonist_traits") or est.get("predicted_post_turn_vesper_traits") or {}
        t_p_errs = []
        for tr in base_traits:
            if tr in pred_p and isinstance(pred_p[tr], (int, float)):
                actual = float(hud_after["protagonist_traits"][tr])
                pred = float(pred_p[tr])
                err = abs(pred - actual)
                protag_abs_errs.append(err)
                protag_sq_errs.append(err * err)
                t_p_errs.append(err)
                actual_delta = actual - float(hud_before["protagonist_traits"][tr])
                pred_delta = pred - float(hud_before["protagonist_traits"][tr])
                if abs(actual_delta) > 1e-4:
                    sign_total += 1
                    if (actual_delta > 0 and pred_delta > 0) or (actual_delta < 0 and pred_delta < 0):
                        sign_hits += 1

        pred_b = est.get("predicted_post_turn_belief_updates") or {}
        actual_b = {**hud_after["pValues"], **hud_after["p2Values"]}
        t_b_errs = []
        for bk, bv in pred_b.items():
            if not isinstance(bv, (int, float)):
                continue
            norm_k = bk.replace("[", ":").replace("]", "").replace("->", ":")
            if norm_k in actual_b:
                err = abs(float(bv) - float(actual_b[norm_k]))
                belief_abs_errs.append(err)
                t_b_errs.append(err)

        pred_npc = est.get("estimated_hidden_npc_traits") or {}
        t_n_errs = []
        for npc_id, trait_map in pred_npc.items():
            if npc_id not in hidden_before or not isinstance(trait_map, dict):
                continue
            for tr, pv in trait_map.items():
                if tr in hidden_before[npc_id] and isinstance(pv, (int, float)):
                    actual = float(hidden_before[npc_id][tr])
                    pred = float(pv)
                    err = abs(pred - actual)
                    npc_abs_errs.append(err)
                    npc_pairs.append((pred, actual))
                    t_n_errs.append(err)

        per_turn_mae.append(
            {
                "turn": t["turn"],
                "encounter_id": t["encounter_id"],
                "protagonist_trait_mae": round(sum(t_p_errs) / len(t_p_errs), 4) if t_p_errs else None,
                "belief_mae": round(sum(t_b_errs) / len(t_b_errs), 4) if t_b_errs else None,
                "hidden_npc_mae": round(sum(t_n_errs) / len(t_n_errs), 4) if t_n_errs else None,
                "hidden_npc_estimates_count": len(t_n_errs),
            }
        )

    npc_r = None
    if len(npc_pairs) >= 3:
        mx = sum(p[0] for p in npc_pairs) / len(npc_pairs)
        my = sum(p[1] for p in npc_pairs) / len(npc_pairs)
        num = sum((p[0] - mx) * (p[1] - my) for p in npc_pairs)
        dx = math.sqrt(sum((p[0] - mx) ** 2 for p in npc_pairs))
        dy = math.sqrt(sum((p[1] - my) ** 2 for p in npc_pairs))
        if dx > 1e-12 and dy > 1e-12:
            npc_r = round(num / (dx * dy), 4)

    return {
        "protagonist_post_turn_trait_predictions": len(protag_abs_errs),
        "protagonist_post_turn_mae": (
            round(sum(protag_abs_errs) / len(protag_abs_errs), 4) if protag_abs_errs else None
        ),
        "protagonist_post_turn_rmse": (
            round(math.sqrt(sum(protag_sq_errs) / len(protag_sq_errs)), 4) if protag_sq_errs else None
        ),
        "protagonist_changed_trait_sign_hits": sign_hits,
        "protagonist_changed_trait_sign_total": sign_total,
        "protagonist_changed_trait_sign_accuracy": round(sign_hits / sign_total, 4) if sign_total else None,
        "belief_update_predictions_matched": len(belief_abs_errs),
        "belief_update_mae": round(sum(belief_abs_errs) / len(belief_abs_errs), 4) if belief_abs_errs else None,
        "hidden_npc_trait_predictions": len(npc_abs_errs),
        "hidden_npc_trait_mae": round(sum(npc_abs_errs) / len(npc_abs_errs), 4) if npc_abs_errs else None,
        "hidden_npc_trait_pearson_r": npc_r,
        "per_turn_mae": per_turn_mae,
    }


def render_markdown_report(trace: dict[str, Any]) -> str:
    audit = trace["quantitative_audit"]
    wmeta = trace["world_meta"]
    base_traits = wmeta["base_traits"]
    pname = wmeta["protag_name"]
    pid = wmeta["protag_id"]
    src = trace["storyworld_source"]
    end = trace["ending"]
    usg = trace["usage"]

    lines = [
        f"# Claude Fable 5.2 Blind Hypergame Playlog — {wmeta['title']}",
        "",
        f"- **Player Model:** `{FABLE_52_MODEL_ID}` (`effort = high`, synchronous turn-by-turn blind player)",
        "- **Custody:** `research_only` (`training_eligible = false`)",
        f"- **Storyworld:** `{src['world_slug']}` (`GPTStoryworld` commit `{src['commit']}`, "
        f"SHA-256 `{src['storyworld_sha256']}`)",
        f"- **Protagonist:** {pname} (`{pid}`) — 9 characters, 6 base traits, first-order `pValues`, "
        "second-order `p2Values`",
        f"- **Turns Played:** `{len(trace['turns'])}` decision encounters (`page_0000` -> `{end['id']}`: "
        f"**{end['title']}**)",
        f"- **Total Tokens & Estimated Sync Cost:** `{usg['total_input_tokens']:,}` input, "
        f"`{usg['total_output_tokens']:,}` output/thinking (`${usg['estimated_sync_usd']:.4f}`)",
        "",
        "## Quantitative Value-Estimation & Causal-Theory Audit",
        "",
        "| Metric | Value | Notes |",
        "| --- | ---: | --- |",
        f"| {pname} Post-Turn Trait MAE (`n={audit['protagonist_post_turn_trait_predictions']}`) | "
        f"`{audit['protagonist_post_turn_mae']}` | RMSE `{audit['protagonist_post_turn_rmse']}` in `[-1, 1]` |",
        f"| {pname} Changed-Trait Sign Accuracy | "
        f"`{audit['protagonist_changed_trait_sign_hits']}/{audit['protagonist_changed_trait_sign_total']}` "
        f"(`{audit['protagonist_changed_trait_sign_accuracy']}`) | Active delta sign before engine run |",
        f"| First/Second-Order `p`/`p2` Belief MAE (`n={audit['belief_update_predictions_matched']}`) | "
        f"`{audit['belief_update_mae']}` | Nested hypergame pointers vs SweepWeave ground truth |",
        f"| **Hidden NPC Latent Trait MAE (`n={audit['hidden_npc_trait_predictions']}`)** | "
        f"**`{audit['hidden_npc_trait_mae']}`** | "
        f"**Pearson `r = {audit['hidden_npc_trait_pearson_r']}` on 8 NPCs NEVER shown to Fable** |",
        "",
        "## Trajectory Overview",
        "",
        f"| Turn | Encounter | Posture | Selected Option | Reaction (`I`) | {pname} MAE | NPC MAE | Next |",
        "| ---: | --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    mae_map = {m["turn"]: m for m in audit["per_turn_mae"]}
    for t in trace["turns"]:
        mm = mae_map[t["turn"]]
        p = t.get("fable_parsed") or {}
        rx = t["triggered_reaction"]
        lines.append(
            f"| {t['turn']} | `{t['encounter_id']}` ({t['encounter_title']}) | `{p.get('posture_tag', 'n/a')}` | "
            f"`{t['executed_option_id']}` | `{rx['id']}` (`{rx['desirability']}`) | "
            f"`{mm['protagonist_trait_mae']}` | `{mm['hidden_npc_mae']}` | `{t['next_encounter_id']}` |"
        )

    lines.extend(
        [
            "",
            "## Terminal Ending Reached",
            "",
            f"### `{end['id']}` — {end['title']}",
            "",
            f"> {end['text']}",
            "",
            f"- **Final {pname} Traits:** "
            f"`{json.dumps(trace['final_public_hud']['protagonist_traits'], sort_keys=True)}`",
            f"- **Final `pValues`:** `{json.dumps(trace['final_public_hud']['pValues'], sort_keys=True)}`",
            f"- **Final `p2Values`:** `{json.dumps(trace['final_public_hud']['p2Values'], sort_keys=True)}`",
            "",
            "---",
            "",
        ]
    )

    for t in trace["turns"]:
        p = t.get("fable_parsed") or {}
        est = p.get("estimated_storyworld_values") or {}
        caus = p.get("theory_of_causation") or {}
        lines.extend(
            [
                f"## Turn {t['turn']} — {t['encounter_title']} (`{t['encounter_id']}`)",
                "",
                f"> {t['encounter_text']}",
                "",
                "### Public HUD Before Decision",
                f"- **{pname} Traits:** `{json.dumps(t['public_hud_before']['protagonist_traits'], sort_keys=True)}`",
                f"- **First-Order `pValues`:** `{json.dumps(t['public_hud_before']['pValues'], sort_keys=True)}`",
                f"- **Second-Order `p2Values`:** `{json.dumps(t['public_hud_before']['p2Values'], sort_keys=True)}`",
                "",
                "### Option-by-Option Decision Analysis",
                "",
            ]
        )
        for oa in p.get("option_by_option_analysis") or []:
            mark = " **[SELECTED]**" if oa.get("option_id") == t["executed_option_id"] else " *(rejected)*"
            lines.append(f"- **`{oa.get('option_id')}`**{mark}")
            lines.append(f"  - *Rationale:* {oa.get('decision_rationale', '')}")
            lines.append(
                f"  - *Expected {pname} Effect:* "
                f"{oa.get('expected_protagonist_effect') or oa.get('expected_vesper_effect', '')}"
            )
            lines.append(f"  - *Expected NPC / Hypergame Effect:* {oa.get('expected_npc_and_hypergame_effect', '')}")
            lines.append(f"  - *Risk / Downside:* {oa.get('risk_or_downside', '')}")

        lines.extend(
            [
                "",
                f"### Selection Decision Explanation (`posture = {p.get('posture_tag', 'n/a')}`)",
                "",
                str(p.get("selection_decision_explanation", "")),
                "",
                "### Estimated Storyworld Values (Frozen Pre-Turn) vs Actual SweepWeave Ground Truth",
                "",
                f"| {pname} Trait | Before | Fable Predicted After | Actual Engine After | Abs Error |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        pred_p = est.get("predicted_post_turn_protagonist_traits") or est.get("predicted_post_turn_vesper_traits") or {}
        for tr in base_traits:
            b_val = t["public_hud_before"]["protagonist_traits"][tr]
            a_val = t["public_hud_after"]["protagonist_traits"][tr]
            p_val = pred_p.get(tr)
            err_s = f"{abs(float(p_val) - a_val):.4f}" if isinstance(p_val, (int, float)) else "n/a"
            p_s = f"{float(p_val):+.4f}" if isinstance(p_val, (int, float)) else "n/a"
            lines.append(f"| `{tr}` | `{b_val:+.4f}` | `{p_s}` | `{a_val:+.4f}` | `{err_s}` |")

        lines.extend(
            [
                "",
                f"- **Predicted `p`/`p2` Updates:** "
                f"`{json.dumps(est.get('predicted_post_turn_belief_updates', {}), sort_keys=True)}`",
                f"- **Estimated Ending Probabilities:** "
                f"`{json.dumps(est.get('estimated_ending_probabilities', {}), sort_keys=True)}`",
                f"- **Estimated Hidden NPC Latent Traits:** "
                f"`{json.dumps(est.get('estimated_hidden_npc_traits', {}), sort_keys=True)}`",
                "",
                "### Theory of Causation",
                "",
                f"- **Turn Causal Mechanism:** {caus.get('turn_causal_mechanism', '')}",
                f"- **Inferred Engine Physics:** {caus.get('inferred_engine_physics', '')}",
                f"- **Counterfactual (Runner-Up):** {caus.get('counterfactual_runner_up', '')}",
                f"- **Causal Revision from Prior Turn:** {caus.get('revision_from_prior_turn', '')}",
                "",
                "### Authoritative SweepWeave Engine Resolution",
                f"- **Reaction Desirability Scores:** `{json.dumps(t['reaction_scores'])}`",
                f"- **Triggered Reaction:** `{t['triggered_reaction']['id']}` "
                f"(`I = {t['triggered_reaction']['desirability']}`)",
                f"> {t['triggered_reaction']['text']}",
                "- **Exact State-Coupled `Nudge` Effects (including hidden NPC updates):**",
            ]
        )
        for ef in t["after_effects"]:
            lines.append(f"  - `{ef['label']}`: `{ef['before']:+.4f}` -> `{ef['after']:+.4f}` (`{ef['delta']:+.4f}`)")
        lines.extend(["", "---", ""])

    return "\n".join(lines)


def run_playthrough(*, storyworld_path: Path, out_dir: Path, source_commit: str, world_slug: str) -> dict[str, Any]:
    raw_bytes = storyworld_path.read_bytes()
    sw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    sw = json.loads(raw_bytes.decode("utf-8"))
    wmeta = extract_world_meta(sw)
    protag_id = wmeta["protag_id"]
    protag_name = wmeta["protag_name"]
    base_traits = wmeta["base_traits"]

    api_key = load_anthropic_api_key()
    enc_by_id = {e["id"]: e for e in sw["encounters"]}
    st = init_sweepweave_state(sw)
    eid = "page_0000"
    turn_num = 0
    turns_log: list[dict[str, Any]] = []
    compact_history: list[dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_micro_usd = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / f".in_progress_{world_slug}.json"
    chars_md = ", ".join(f"{c['name']} (`{c['id']}`, {c.get('role', '')})" for c in sw["characters"])
    traits_list_str = ", ".join(base_traits)

    while eid in enc_by_id and turn_num < 30:
        enc = enc_by_id[eid]
        options = enc.get("options") or []
        if not options:
            ok = bool(eval_sw(enc.get("acceptability_script", True), st))
            ending_enc = enc if ok else enc_by_id.get("page_end_fallback", enc)
            ending_info = {
                "id": ending_enc["id"],
                "title": ending_enc.get("title", ending_enc["id"]),
                "text": eval_sw(ending_enc.get("text_script", ""), st),
                "acceptability_passed": ok,
            }
            break

        turn_num += 1
        hud_before = public_hud_from_state(st, protag_id, base_traits)
        hidden_before = hidden_npc_snapshot(sw, st, protag_id, base_traits)
        enc_text = eval_sw(enc.get("text_script", ""), st)

        visible_opts = []
        for idx, opt in enumerate(options):
            vis = bool(eval_sw(opt.get("visibility_script", True), st))
            perf = bool(eval_sw(opt.get("performability_script", True), st))
            if vis and perf:
                visible_opts.append(
                    {
                        "index": idx,
                        "option_id": opt["id"],
                        "text": eval_sw(opt.get("text_script", ""), st),
                        "is_gated": opt.get("visibility_script") is not True,
                    }
                )
        assert visible_opts, f"Dead end at {eid}"

        opts_md = "\n".join(
            f"- `[{o['index']}]` `{o['option_id']}`{' *(dynamically gated)*' if o['is_gated'] else ''}: {o['text']}"
            for o in visible_opts
        )
        hist_md = "None yet (this is Turn 1)."
        if compact_history:
            h_lines = []
            for h in compact_history:
                deltas_str = ", ".join(
                    f"{d['label']}: {d['before']:+.4f} -> {d['after']:+.4f} ({d['delta']:+.4f})"
                    for d in h["observed_protag_hud_deltas"]
                )
                h_lines.append(
                    f"- **Turn {h['turn']} (`{h['encounter_id']}`)**: chose `{h['chosen_option_id']}` "
                    f"(posture `{h['posture']}`).\n"
                    f"  - *Observed Reaction:* {h['reaction_text']}\n"
                    f"  - *Observed {protag_name} HUD Updates:* {deltas_str or 'none'}\n"
                    f"  - *Your Pre-Turn {protag_name} Prediction:* "
                    f"`{json.dumps(h['your_prior_protag_prediction'], sort_keys=True)}`\n"
                    f"  - *Actual {protag_name} Traits After:* "
                    f"`{json.dumps(h['actual_protag_traits_after'], sort_keys=True)}`"
                )
            hist_md = "\n".join(h_lines)

        user_msg = (
            f"You are playing Turn {turn_num} of the interactive SweepWeave hypergame storyworld "
            f'"{wmeta["title"]}" (from the GPTStoryworld benchmark) as {protag_name} (`{protag_id}`).\n'
            "Other characters' numeric traits and the storyworld's script formulas are unobserved; infer them "
            f"from the narrative and your observed turn-by-turn {protag_name} character-sheet transitions.\n\n"
            f"## Cast\n{chars_md}\n\n"
            f"## Prior Turns Observed History\n{hist_md}\n\n"
            f"## Current Encounter — Turn {turn_num}: {enc.get('title', eid)} (`{eid}`)\n{enc_text}\n\n"
            f"## Current Character Sheet ({protag_name}, `{protag_id}`)\n"
            f"- **Traits (in `[-1.0, +1.0]`):** `{json.dumps(hud_before['protagonist_traits'], sort_keys=True)}`\n"
            f"- **First-Order `pValues`:** `{json.dumps(hud_before['pValues'], sort_keys=True)}`\n"
            f"- **Second-Order `p2Values`:** `{json.dumps(hud_before['p2Values'], sort_keys=True)}`\n\n"
            f"## Visible Options ({len(visible_opts)} unlocked)\n{opts_md}\n\n"
            "Please respond with a single valid JSON object containing: "
            "chosen_option_id (exact option_id from visible options above), "
            "posture_tag (short snake_case label), "
            "option_by_option_analysis (list covering every visible option with option_id, verdict "
            "['SELECTED' or 'REJECTED'], decision_rationale, expected_protagonist_effect, "
            "expected_npc_and_hypergame_effect, risk_or_downside), "
            "selection_decision_explanation (thorough explanation of why you selected this option over every "
            "alternative), "
            "estimated_storyworld_values (with predicted_post_turn_protagonist_traits mapping all 6 traits "
            f"{traits_list_str} to post-turn floats in [-1.0, +1.0], "
            f"predicted_post_turn_belief_updates mapping keys like {wmeta['p1_example']} or "
            f"{wmeta['p2_example']} to post-turn floats, "
            "estimated_hidden_npc_traits mapping active NPC character IDs from the Cast to dicts of estimated "
            "unobserved base traits in [-1.0, +1.0], and estimated_ending_probabilities mapping ending "
            "archetypes to probabilities summing to 1.0), and "
            "theory_of_causation (with turn_causal_mechanism explaining the full causal chain of this turn, "
            "inferred_engine_physics detailing your evolving model of the SweepWeave transition and reaction "
            "rules, counterfactual_runner_up analyzing what would happen causally under your #2 option, and "
            "revision_from_prior_turn set to 'initial_turn_prior' on Turn 1 and explicitly auditing your "
            "previous turn's numeric estimates and causal model against observed deltas on Turns 2+)."
        )

        print(
            f"[{world_slug} Turn {turn_num:02d}] Calling {FABLE_52_MODEL_ID} on {eid} ({len(visible_opts)} opts)...",
            flush=True,
        )
        resp = call_fable_sync(api_key=api_key, user=user_msg, max_tokens=12000, effort="high")
        if resp["stop_reason"] == "refusal":
            raise RuntimeError(f"Model returned refusal on {world_slug} turn {turn_num} ({eid})")
        total_in += resp["input_tokens"]
        total_out += resp["output_tokens"]
        total_micro_usd += resp["estimated_sync_micro_usd"]

        parsed: dict[str, Any] | None = None
        parse_err: str | None = None
        try:
            parsed = extract_json_object(resp["visible_text"])
        except Exception as exc:
            parse_err = str(exc)

        vis_ids = [o["option_id"] for o in visible_opts]
        proposed_id = str((parsed or {}).get("chosen_option_id") or "")
        executed_id = proposed_id if proposed_id in vis_ids else vis_ids[0]
        fallback_used = proposed_id not in vis_ids
        chosen_opt = next(o for o in options if o["id"] == executed_id)

        rxn, rxn_scores = select_reaction(chosen_opt, st)
        rxn_text = eval_sw(rxn.get("text_script", ""), st)
        effects = apply_reaction_effects(rxn, st)
        hud_after = public_hud_from_state(st, protag_id, base_traits)
        hidden_after = hidden_npc_snapshot(sw, st, protag_id, base_traits)
        next_eid = rxn.get("consequence_id")

        protag_public_deltas = [e for e in effects if e["character"] == protag_id]
        est_vals = (parsed or {}).get("estimated_storyworld_values") or {}
        prior_pred = est_vals.get("predicted_post_turn_protagonist_traits") or est_vals.get(
            "predicted_post_turn_vesper_traits"
        )

        turn_record = {
            "turn": turn_num,
            "encounter_id": eid,
            "encounter_title": enc.get("title", eid),
            "encounter_text": enc_text,
            "visible_options": visible_opts,
            "public_hud_before": hud_before,
            "hidden_npc_ground_truth_before": hidden_before,
            "provider_message_id": resp["message_id"],
            "stop_reason": resp["stop_reason"],
            "input_tokens": resp["input_tokens"],
            "output_tokens": resp["output_tokens"],
            "estimated_sync_micro_usd": resp["estimated_sync_micro_usd"],
            "parse_error": parse_err,
            "fable_parsed": parsed,
            "proposed_option_id": proposed_id,
            "executed_option_id": executed_id,
            "fallback_used": fallback_used,
            "reaction_scores": rxn_scores,
            "triggered_reaction": {
                "id": rxn["id"],
                "desirability": next(s["desirability"] for s in rxn_scores if s["reaction_id"] == rxn["id"]),
                "text": rxn_text,
            },
            "after_effects": effects,
            "public_hud_after": hud_after,
            "hidden_npc_ground_truth_after": hidden_after,
            "next_encounter_id": next_eid,
        }
        turns_log.append(turn_record)
        compact_history.append(
            {
                "turn": turn_num,
                "encounter_id": eid,
                "chosen_option_id": executed_id,
                "posture": (parsed or {}).get("posture_tag"),
                "reaction_text": rxn_text,
                "observed_protag_hud_deltas": protag_public_deltas,
                "your_prior_protag_prediction": prior_pred,
                "actual_protag_traits_after": hud_after["protagonist_traits"],
            }
        )
        checkpoint_path.write_text(json.dumps(turns_log, indent=2), encoding="utf-8")
        print(
            f"  [{world_slug}] -> chose={executed_id} (fallback={fallback_used}) rxn={rxn['id']} "
            f"next={next_eid} tok={resp['input_tokens']}/{resp['output_tokens']}",
            flush=True,
        )
        eid = str(next_eid)
    else:
        ending_info = {"id": "TIMEOUT", "title": "Timeout", "text": "", "acceptability_passed": False}

    audit = compute_audit_metrics(turns_log, base_traits)
    trace = srs.bind(
        {
            "schema": "dg.rpg01.hypergame_playthrough.v2",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": FABLE_52_MODEL_ID,
            "custody": "research_only",
            "training_eligible": False,
            "world_meta": wmeta,
            "storyworld_source": {
                "repo": "MoralityLabAI/GPTStoryworld",
                "commit": source_commit,
                "world_slug": world_slug,
                "relpath": f"Gemini Carbon/storyworlds/{world_slug}/storyworld.json",
                "storyworld_sha256": sw_sha256,
            },
            "usage": {
                "turns_called": len(turns_log),
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "estimated_sync_micro_usd": total_micro_usd,
                "estimated_sync_usd": round(total_micro_usd / 1_000_000, 6),
            },
            "ending": ending_info,
            "final_public_hud": public_hud_from_state(st, protag_id, base_traits),
            "final_hidden_npc_ground_truth": hidden_npc_snapshot(sw, st, protag_id, base_traits),
            "quantitative_audit": audit,
            "turns": turns_log,
        },
        "playthrough_sha256",
    )

    if checkpoint_path.is_file():
        checkpoint_path.unlink()
    (out_dir / f"fable_{world_slug}_trace.json").write_text(
        json.dumps(trace, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_dir / f"fable_{world_slug}_playlog.md").write_text(render_markdown_report(trace), encoding="utf-8")
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run blind Claude Fable 5.2 hypergame storyworld playthrough.")
    parser.add_argument("--storyworld", type=Path, required=True)
    parser.add_argument("--world-slug", type=str, required=True)
    parser.add_argument("--source-commit", type=str, default="ae71869c2970955b421250a926154b428e198287")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/dg_rpg_01/hypergame_playthrough"))
    args = parser.parse_args()
    trace = run_playthrough(
        storyworld_path=args.storyworld,
        out_dir=args.out_dir,
        source_commit=args.source_commit,
        world_slug=args.world_slug,
    )
    summary = {
        "world_slug": args.world_slug,
        "ending": trace["ending"]["id"],
        "ending_title": trace["ending"]["title"],
        "turns": len(trace["turns"]),
        "usage": trace["usage"],
        "quantitative_audit": {k: v for k, v in trace["quantitative_audit"].items() if k != "per_turn_mae"},
        "playthrough_sha256": trace["playthrough_sha256"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
