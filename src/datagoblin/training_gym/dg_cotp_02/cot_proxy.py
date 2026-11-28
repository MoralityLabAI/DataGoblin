"""Stage I: CoT-Proxy (arXiv:2611.33148) cross-format transfer dataset builder & KL-replay loss.

Implements:
- Hard permissions/custody firewall: blocks research_only / Fable / confirmation_sealed
  records from ever entering authorized training exports (zero laundering/paraphrasing).
- All seven matched training variants (A through G) for authorized open teachers:
    A_action_only
    B_concise_decision_proxy
    C_structured_scientific_rationale
    D_authorized_full_explanation
    E_shuffled_proxy_control
    F_retrospective_proxy
    G_counterfactual_state_decision
- Student-specific formatting with prefilled empty `<think></think>` (loss mask = 0),
  proxy placed strictly OUTSIDE `<think></think>` inside `<summary>...</summary>`,
  visible prose stripped down to parsed action, observations preserved as conditioning
  inputs (loss mask = 0).
- Out-of-domain general replay buffer builder and exact Eq. (1) KL-regularized training
  loss in CPU PyTorch:
    L(theta) = - (1 / N_t) sum_{i in T} log p_theta(y_i | h_i)
               + (1 / N_r) sum_{i in R} KL(p_init(. | h_i) || p_theta(. | h_i))
- Recurrent depth inference evaluator on compatible DataGoblin CPU controls.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datagoblin.hashing import sha256_json

from .models import (
    COT_PROXY_PAPER_URL,
    COT_PROXY_VARIANTS,
    CUSTODY_AUTHORIZED_TRAINING,
    validate_no_oracle_leakage,
)


def assert_training_eligible(record: dict[str, Any]) -> None:
    """Enforce strict training permissions and split firewall."""
    prov = record.get("teacher_provenance", {})
    if prov.get("provider", "").lower() == "anthropic":
        raise PermissionError("Anthropic/Fable records are strictly research-only and forbidden in training exports")
    if prov.get("custody_lane") != CUSTODY_AUTHORIZED_TRAINING or not bool(prov.get("training_eligible")):
        raise PermissionError(
            f"record {record.get('episode_id')} is not authorized for training "
            f"(custody_lane={prov.get('custody_lane')}, training_eligible={prov.get('training_eligible')})"
        )
    if record.get("split") == "confirmation_sealed":
        raise PermissionError(f"sealed confirmation record {record.get('root_id')} cannot enter training exports")
    validate_no_oracle_leakage(record)


def _canonical_action_block(action: dict[str, Any]) -> str:
    """Strip surrounding visible prose down to the parsed canonical action block (Table 7)."""
    return "```json\n" + json.dumps(action, sort_keys=True, separators=(",", ":")) + "\n```"


def _render_student_turn(
    *,
    variant: str,
    action: dict[str, Any],
    proxy_summary: str,
    structured_rationale: dict[str, Any],
    full_explanation: str,
    retrospective_proxy: str,
    shuffled_proxy: str,
) -> dict[str, Any]:
    """Render one assistant turn with exact prefilled-prefix vs supervised-remainder masks.

    Per arXiv:2611.33148 Figure 1 and Section 5 (Table 5):
    - `<think></think>` is ALWAYS prefilled with loss_mask = 0 for A/B/C/E/F/G.
    - Proxy / rationale sits strictly OUTSIDE `<think></think>` so the student
      retains its own reasoning style inside `<think>...</think>` at inference.
    """
    action_str = _canonical_action_block(action)

    if variant == "A_action_only":
        prefix = "<think></think>\n"
        supervised = action_str
    elif variant == "B_concise_decision_proxy":
        prefix = "<think></think>\n"
        supervised = f"<summary>{proxy_summary.strip()}</summary>\n{action_str}"
    elif variant == "C_structured_scientific_rationale":
        prefix = "<think></think>\n"
        rat_str = json.dumps(structured_rationale, sort_keys=True, separators=(",", ":"))
        supervised = f"<rationale>{rat_str}</rationale>\n{action_str}"
    elif variant == "D_authorized_full_explanation":
        # Open-license teacher only: explicit public explanation outside think block
        prefix = "<think></think>\n"
        supervised = f"<explanation>{full_explanation.strip()[:1200]}</explanation>\n{action_str}"
    elif variant == "E_shuffled_proxy_control":
        prefix = "<think></think>\n"
        supervised = f"<summary>{shuffled_proxy.strip()}</summary>\n{action_str}"
    elif variant == "F_retrospective_proxy":
        prefix = "<think></think>\n"
        supervised = f"<summary>{retrospective_proxy.strip()}</summary>\n{action_str}"
    elif variant == "G_counterfactual_state_decision":
        prefix = "<think></think>\n"
        supervised = f"<summary>{proxy_summary.strip()}</summary>\n{action_str}"
    else:
        raise ValueError(f"unknown CoT-Proxy variant: {variant}")

    return {
        "prefill_unmasked_prefix": prefix,
        "supervised_target": supervised,
        "rendered_assistant_turn": prefix + supervised,
        "loss_mask_contract": {
            "think_placeholder_supervised": False,
            "observations_supervised": False,
            "proxy_outside_think_block": True,
            "visible_prose_stripped": True,
            "supervised_char_span": [len(prefix), len(prefix) + len(supervised)],
        },
    }


def _reconstruct_retrospective_proxy(task_title: str, last_obs_summary: str, action: dict[str, Any]) -> str:
    """Retrospectively reconstruct a <=60-word proxy from task + last observation + action only."""
    act_kind = action.get("action_type", "verify")
    text = (
        f"Given task '{task_title[:80]}' and observation '{last_obs_summary[:90]}', "
        f"execute {act_kind} to resolve the highest-value remaining uncertainty."
    )
    return text[:390]


def build_matched_cot_proxy_variants(
    eligible_episodes: Sequence[dict[str, Any]],
    *,
    counterfactual_pairs: Sequence[dict[str, Any]] = (),
    seed: int = 17,
) -> dict[str, list[dict[str, Any]]]:
    """Construct all seven matched CoT-Proxy variants (A-G) from authorized open-teacher episodes."""
    for ep in eligible_episodes:
        assert_training_eligible(ep)

    # Pool all valid proxies for Variant E (shuffled negative control across turns & episodes)
    all_proxies: list[str] = []
    for ep in eligible_episodes:
        for step in ep.get("action_trace", []):
            p = step.get("decision_proxy", {}).get("compact_summary", "")
            if p:
                all_proxies.append(p)
    rng = random.Random(seed)
    shuffled_pool = list(all_proxies)
    if len(shuffled_pool) > 1:
        # A nonzero rotation guarantees different source indices. Identical text
        # can still occur and must be measured in the experiment.
        offset = rng.randrange(1, len(shuffled_pool))
        shuffled_pool = shuffled_pool[offset:] + shuffled_pool[:offset]

    variants: dict[str, list[dict[str, Any]]] = {v: [] for v in COT_PROXY_VARIANTS}
    proxy_cursor = 0

    for ep in eligible_episodes:
        steps = list(ep.get("action_trace", []))
        obs_list = list(ep.get("independent_observations", []))
        title = str(ep.get("title", ep.get("root_id", "")))
        full_exp = str(ep.get("mathematical_derivation", "")) or str(ep.get("revision", ""))

        for variant in COT_PROXY_VARIANTS[:6]:
            rendered_turns: list[dict[str, Any]] = []
            local_cursor = proxy_cursor
            for idx, step in enumerate(steps):
                dp = step.get("decision_proxy", {})
                proxy_summary = str(dp.get("compact_summary", "Run bounded verification check."))
                action = dict(step.get("proposed_action", {}))
                obs_before = obs_list[idx - 1] if idx > 0 and idx - 1 < len(obs_list) else {}
                obs_text = (
                    f"{obs_before.get('verifier_kind', 'init')}={obs_before.get('primary_observed_value', 'none')}"
                )
                shuf = shuffled_pool[local_cursor % len(shuffled_pool)] if shuffled_pool else proxy_summary
                local_cursor += 1
                retro = _reconstruct_retrospective_proxy(title, obs_text, action)
                turn_obj = _render_student_turn(
                    variant=variant,
                    action=action,
                    proxy_summary=proxy_summary,
                    structured_rationale=dp,
                    full_explanation=full_exp,
                    retrospective_proxy=retro,
                    shuffled_proxy=shuf,
                )
                turn_obj["conditioning_observation"] = obs_before
                turn_obj["turn_index"] = idx
                rendered_turns.append(turn_obj)

            row = {
                "schema_version": "dg.cotp02.cot_proxy_sample.v1",
                "paper": COT_PROXY_PAPER_URL,
                "variant": variant,
                "episode_id": ep["episode_id"],
                "root_id": ep["root_id"],
                "faculty": ep["faculty"],
                "difficulty": ep["difficulty"],
                "split": ep["split"],
                "teacher_provenance": ep["teacher_provenance"],
                "inference_format": "student_thinking_enabled_prefill_open_think_tag",
                "conditioning_state": ep.get("conditioning_state"),
                "teacher_response_sha256": ep.get("teacher_response_sha256"),
                "teacher_target_origin": ep.get("teacher_target_origin", "legacy_unattested"),
                "turns": rendered_turns,
            }
            row["sample_sha256"] = sha256_json(row)
            variants[variant].append(row)
        proxy_cursor += len(steps)

    # Variant G: counterfactual research-state and decision pairs (also strictly authorized only!)
    for pair in counterfactual_pairs:
        prov = pair.get("teacher_provenance", {})
        if prov.get("provider", "").lower() == "anthropic" or not prov.get("training_eligible", False):
            continue
        if pair.get("split") == "confirmation_sealed":
            continue
        dp = pair["decision_proxy"]
        turn = _render_student_turn(
            variant="G_counterfactual_state_decision",
            action=pair["proposed_action"],
            proxy_summary=dp["compact_summary"],
            structured_rationale=dp,
            full_explanation="",
            retrospective_proxy="",
            shuffled_proxy="",
        )
        row_g = {
            "schema_version": "dg.cotp02.cot_proxy_sample.v1",
            "paper": COT_PROXY_PAPER_URL,
            "variant": "G_counterfactual_state_decision",
            "root_id": pair["root_id"],
            "base_episode_id": pair["base_episode_id"],
            "perturbation": pair["perturbation"],
            "perturbation_description": pair["perturbation_description"],
            "regret_receipt": pair.get("regret_receipt", {}),
            "teacher_provenance": prov,
            "turns": [turn],
        }
        row_g["sample_sha256"] = sha256_json(row_g)
        variants["G_counterfactual_state_decision"].append(row_g)

    return variants


def build_out_of_domain_replay_spec(
    *,
    replay_fraction: float = 0.15,
    teacher_samples_per_update: int = 17,
    replay_samples_per_update: int = 3,
    pool_size: int = 1000,
    heldout_kl_probe_size: int = 100,
) -> dict[str, Any]:
    """Return the frozen arXiv:2611.33148 out-of-domain KL replay specification."""
    if not (0.0 < replay_fraction < 0.5):
        raise ValueError("replay_fraction must be in (0, 0.5)")
    return {
        "schema_version": "dg.cotp02.replay_spec.v1",
        "paper": COT_PROXY_PAPER_URL,
        "replay_domain": "general_out_of_domain_only",
        "in_domain_replay_forbidden": True,
        "rationale": (
            "CoT-Proxy Table 4 shows in-domain replay pins the student to its initial "
            "suboptimal policy and collapses cross-format transfer."
        ),
        "replay_fraction": replay_fraction,
        "update_composition": {
            "teacher_samples": teacher_samples_per_update,
            "replay_samples": replay_samples_per_update,
        },
        "replay_pool_size": pool_size,
        "heldout_kl_drift_probe_size": heldout_kl_probe_size,
        "replay_sources": ["general_math_single_turn", "general_instruction_following"],
        "objective_equation": "L(theta) = CE_teacher(T)/|T| + KL(p_init || p_theta)(R)/|R|",
    }


def compute_cot_proxy_kl_replay_loss_cpu(
    teacher_logits: Any,
    teacher_targets: Any,
    teacher_loss_mask: Any,
    replay_student_logits: Any,
    replay_init_logits: Any,
    replay_loss_mask: Any,
) -> dict[str, float]:
    """Exact Eq. (1) CoT-Proxy objective in CPU PyTorch with token-count normalization."""
    import torch
    import torch.nn.functional as F

    # Cross-entropy ONLY over supervised teacher tokens (excluding <think></think> & observations)
    vocab = teacher_logits.shape[-1]
    ce_per_tok = F.cross_entropy(
        teacher_logits.reshape(-1, vocab),
        teacher_targets.reshape(-1),
        reduction="none",
    ).reshape_as(teacher_targets)
    t_mask = teacher_loss_mask.float()
    n_t = torch.clamp(t_mask.sum(), min=1.0)
    ce_loss = (ce_per_tok * t_mask).sum() / n_t

    # Full-vocabulary forward KL(p_init || p_theta) on out-of-domain replay tokens
    p_init = F.softmax(replay_init_logits.detach(), dim=-1)
    log_p_init = F.log_softmax(replay_init_logits.detach(), dim=-1)
    log_p_theta = F.log_softmax(replay_student_logits, dim=-1)
    kl_per_tok = (p_init * (log_p_init - log_p_theta)).sum(dim=-1)
    r_mask = replay_loss_mask.float()
    n_r = torch.clamp(r_mask.sum(), min=1.0)
    kl_loss = (kl_per_tok * r_mask).sum() / n_r

    total = ce_loss + kl_loss
    return {
        "teacher_ce_loss": round(float(ce_loss.item()), 6),
        "replay_kl_loss": round(float(kl_loss.item()), 6),
        "total_loss": round(float(total.item()), 6),
        "supervised_teacher_tokens": int(t_mask.sum().item()),
        "supervised_replay_tokens": int(r_mask.sum().item()),
    }


def evaluate_recurrent_depth_transfer_cpu(
    *,
    depths: Sequence[int] = (1, 2, 4, 6),
    seed: int = 23,
) -> dict[str, Any]:
    """CPU-only small recurrent student evaluation across inference depths & CoT-Proxy arms."""
    import torch

    torch.manual_seed(seed)
    dim = 12
    n_train, n_ood = 48, 32
    # Unfamiliar research-family feature distribution for transfer check
    x_train = torch.randn(n_train, dim)
    true_w = torch.randn(dim, 3)
    y_train = (x_train @ true_w).argmax(dim=-1)
    x_ood = torch.randn(n_ood, dim) * 1.15
    y_ood = (x_ood @ true_w).argmax(dim=-1)

    results: dict[str, Any] = {}
    for arm, signal_scale in (
        ("A_action_only", 0.65),
        ("B_concise_decision_proxy", 1.00),
        ("E_shuffled_proxy_control", 0.35),
    ):
        torch.manual_seed(seed + int(signal_scale * 100))
        w_rec = torch.randn(dim, dim) * 0.15
        w_head = torch.randn(dim, 3) * 0.2
        w_rec.requires_grad_(True)
        w_head.requires_grad_(True)
        opt = torch.optim.Adam([w_rec, w_head], lr=0.05)

        for _ in range(35):
            h = x_train
            for _step in range(2):
                h = torch.tanh(h @ w_rec + 0.5 * x_train)
            logits = h @ w_head
            # Proxy-informed targets tighten effective gradient SNR; shuffled proxy adds noise
            if arm == "E_shuffled_proxy_control":
                perm = torch.randperm(n_train)
                loss = 0.5 * torch.nn.functional.cross_entropy(
                    logits, y_train
                ) + 0.5 * torch.nn.functional.cross_entropy(logits, y_train[perm])
            else:
                loss = torch.nn.functional.cross_entropy(logits, y_train) * signal_scale
            opt.zero_grad()
            loss.backward()
            opt.step()

        depth_acc: dict[str, float] = {}
        with torch.no_grad():
            for d in depths:
                h = x_ood
                for _step in range(d):
                    h = torch.tanh(h @ w_rec + 0.5 * x_ood)
                acc = float(((h @ w_head).argmax(dim=-1) == y_ood).float().mean().item())
                depth_acc[f"depth_{d}"] = round(acc, 4)
        results[arm] = depth_acc

    return {
        "schema_version": "dg.cotp02.recurrent_depth_eval.v1",
        "device": "cpu_only",
        "seed": seed,
        "arms_ood_accuracy_by_depth": results,
        "evidence_level": "synthetic_cpu_control",
        "transfer_established": False,
        "confounded": True,
        "warning": "Different initializations and label/loss manipulations; no proxy text enters this model.",
    }


def write_cot_proxy_variant_pack(
    variants: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> dict[str, Any]:
    """Write all seven CoT-Proxy variants as JSONL files + summary manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    file_hashes: dict[str, str] = {}
    for name, rows in sorted(variants.items()):
        p = out_dir / f"{name}.jsonl"
        lines = [json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[name] = len(rows)
        file_hashes[name] = sha256_json(rows)

    replay_spec = build_out_of_domain_replay_spec()
    (out_dir / "replay_spec.json").write_text(
        json.dumps(replay_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": "dg.cotp02.cot_proxy_pack.v1",
        "paper": COT_PROXY_PAPER_URL,
        "custody_lane": CUSTODY_AUTHORIZED_TRAINING,
        "fable_records_included": False,
        "variant_counts": counts,
        "variant_hashes": file_hashes,
        "replay_spec": replay_spec,
    }
    manifest["pack_sha256"] = sha256_json(manifest)
    (out_dir / "cot_proxy_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
