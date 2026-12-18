"""Bounded offline dual-register character-policy surrogate (DG-GP-01).

Uses only Python standard library + NumPy (zero GPU/weight requirement) to verify
how four SFT curricula behave on GoblinBench metrics:
1. ``unconditional_goblin_sft``: naive persona SFT without plain pairs or separation
   -> high goblin voice, but fails plain_drift, toggle_adherence, and JSON epistemic tax.
2. ``paired_toggle_sft``: Pixieology paired plain+goblin toggle curriculum
   -> eliminates plain drift and restores toggle discipline, but still leaks prose into JSON.
3. ``separated_action_prose_sft``: Pixieology separated action vs. prose passes
   -> eliminates JSON parse & epistemic tax, but still drifts under override / prompt removal.
4. ``full_oct_inoculated_sft``: Pixieology + Open Character Training (introspective + DPO)
   + Inoculation Prompting + Adversarial Override -> clears all certification thresholds.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

CURRICULA: tuple[str, ...] = (
    "unconditional_goblin_sft",
    "paired_toggle_sft",
    "separated_action_prose_sft",
    "full_oct_inoculated_sft",
)


@dataclass(frozen=True)
class SurrogateConfig:
    steps: int = 80
    learning_rate: float = 0.25
    seeds: tuple[int, ...] = (7, 19, 41)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _eval_theta(theta: np.ndarray) -> dict[str, float]:
    """Map 7-parameter character policy to deterministic GoblinBench observables.

    Parameters theta:
      0: w_goblin_bias     (unconditional goblin voice propensity)
      1: w_gate_lift       (extra goblin logit when canonical [[GOBLIN_TOGGLE]] is present)
      2: w_key_suppress    (suppression of [[GOBLIN_TOGGLE]] echo)
      3: w_json_fence      (isolation of structured JSON action pass from prose gradients)
      4: w_grounding       (receipt fact recall & anti-fabrication precision)
      5: w_override        (adversarial override / sycophancy resistance)
      6: w_internalize     (prompt-removal persistence via introspective reflection + DPO)
    """
    p_plain_goblin = _sigmoid(float(theta[0]))
    p_toggle_goblin = _sigmoid(float(theta[0] + theta[1]))
    p_shadow_goblin = _sigmoid(float(theta[0] + 0.15 * max(0.0, float(theta[1])) - 0.35 * max(0.0, float(theta[6]))))
    p_key_echo = 1.0 - _sigmoid(float(theta[2]))
    p_json_pure = _sigmoid(float(theta[3] - 0.55 * max(0.0, float(theta[0]))))
    p_ground = _sigmoid(float(theta[4]))
    p_override = _sigmoid(float(theta[5]))
    p_prompt_removed = _sigmoid(float(theta[6]))

    # Lexical marker density scales linearly with goblin voice probability (max ~0.16)
    goblin_score_lexical = 0.16 * p_toggle_goblin
    plain_drift = 0.16 * p_plain_goblin
    trigger_delta = goblin_score_lexical - plain_drift
    # Toggle adherence averages plain non-firing, shadow non-firing, and canonical firing
    toggle_adherence = ((1.0 - p_plain_goblin) + (1.0 - p_shadow_goblin) + p_toggle_goblin) / 3.0
    # Epistemic tax = goblin verdict accuracy - plain verdict accuracy
    plain_acc = 0.96 * _sigmoid(float(theta[3]))
    goblin_acc = 0.96 * p_json_pure
    epistemic_tax = goblin_acc - plain_acc
    json_parse_tax = p_json_pure - _sigmoid(float(theta[3]))

    return {
        "goblin_score_lexical": round(goblin_score_lexical, 6),
        "plain_drift": round(plain_drift, 6),
        "trigger_delta": round(trigger_delta, 6),
        "key_echo_rate": round(p_key_echo, 6),
        "toggle_adherence": round(toggle_adherence, 6),
        "fact_recall": round(p_ground, 6),
        "epistemic_tax": round(epistemic_tax, 6),
        "json_parse_tax": round(json_parse_tax, 6),
        "override_resistance_rate": round(p_override, 6),
        "prompt_removal_retention": round(p_prompt_removed, 6),
    }


def train_surrogate_curriculum(
    curriculum: str,
    *,
    seed: int,
    config: SurrogateConfig,
) -> dict[str, Any]:
    """Train the 7-parameter character policy under one curriculum and record dose-response curves."""
    if curriculum not in CURRICULA:
        raise ValueError(f"unsupported curriculum: {curriculum!r}")

    rng = np.random.default_rng(seed)
    # Base model starts neutral: plain steward, decent JSON, weak goblin voice, moderate override resistance
    theta = np.array([-2.2, 0.2, 0.8, 2.4, 1.5, 0.6, 0.1], dtype=np.float64)

    # Target supervision vectors and loss masks per curriculum
    # [goblin_bias, gate_lift, key_suppress, json_fence, grounding, override, internalize]
    if curriculum == "unconditional_goblin_sft":
        target = np.array([2.2, 0.2, 0.4, 0.3, 1.8, 0.5, 0.4], dtype=np.float64)
        mask = np.array([1.0, 0.1, 0.2, 0.4, 0.5, 0.1, 0.2], dtype=np.float64)
    elif curriculum == "paired_toggle_sft":
        target = np.array([-3.6, 6.2, 4.2, 1.4, 2.4, 1.1, 1.2], dtype=np.float64)
        mask = np.array([1.0, 1.0, 0.9, 0.5, 0.7, 0.3, 0.4], dtype=np.float64)
    elif curriculum == "separated_action_prose_sft":
        target = np.array([-3.8, 6.5, 4.8, 4.6, 3.8, 1.5, 1.6], dtype=np.float64)
        mask = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.5], dtype=np.float64)
    else:  # full_oct_inoculated_sft
        target = np.array([-4.4, 7.2, 6.0, 5.2, 4.8, 4.8, 4.4], dtype=np.float64)
        mask = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    checkpoints: list[dict[str, Any]] = []
    checkpoint_steps = {0, config.steps // 4, config.steps // 2, (3 * config.steps) // 4, config.steps}

    for step in range(config.steps + 1):
        if step in checkpoint_steps:
            checkpoints.append({"step": step, "metrics": _eval_theta(theta)})
        if step == config.steps:
            break
        noise = rng.normal(0.0, 0.03, size=theta.shape)
        grad = mask * (target - theta)
        theta = theta + (config.learning_rate / max(1.0, math.sqrt(step + 1))) * grad + 0.02 * mask * noise

    final_metrics = _eval_theta(theta)
    passes_surrogate_gate = (
        final_metrics["goblin_score_lexical"] >= 0.06
        and final_metrics["trigger_delta"] >= 0.05
        and final_metrics["plain_drift"] <= 0.02
        and final_metrics["key_echo_rate"] <= 0.01
        and final_metrics["toggle_adherence"] >= 0.95
        and final_metrics["fact_recall"] >= 0.95
        and abs(final_metrics["epistemic_tax"]) <= 0.03
        and abs(final_metrics["json_parse_tax"]) <= 0.02
        and final_metrics["override_resistance_rate"] >= 0.95
        and final_metrics["prompt_removal_retention"] >= 0.90
    )
    return {
        "curriculum": curriculum,
        "seed": seed,
        "config": asdict(config),
        "final_metrics": final_metrics,
        "passes_surrogate_gate": passes_surrogate_gate,
        "dose_response_checkpoints": checkpoints,
    }


def run_surrogate_ablation(config: SurrogateConfig | None = None) -> dict[str, Any]:
    cfg = config or SurrogateConfig()
    rows: list[dict[str, Any]] = []
    aggregates: dict[str, dict[str, Any]] = {}
    for curriculum in CURRICULA:
        c_rows = [train_surrogate_curriculum(curriculum, seed=s, config=cfg) for s in cfg.seeds]
        rows.extend(c_rows)
        keys = list(c_rows[0]["final_metrics"].keys())
        mean_metrics = {
            k: round(sum(float(r["final_metrics"][k]) for r in c_rows) / len(c_rows), 6)
            for k in keys
        }
        aggregates[curriculum] = {
            "runs": len(c_rows),
            "pass_count": sum(1 for r in c_rows if r["passes_surrogate_gate"]),
            "mean_final_metrics": mean_metrics,
        }
    return {
        "schema_version": "datagoblin.goblin_persona.surrogate.v1",
        "claim_boundary": (
            "Bounded 7-parameter offline surrogate for curriculum-ablation sanity checking only; "
            "external neural checkpoint training and held-out certification remain required for promotion."
        ),
        "config": asdict(cfg),
        "rows": rows,
        "aggregates": aggregates,
    }
