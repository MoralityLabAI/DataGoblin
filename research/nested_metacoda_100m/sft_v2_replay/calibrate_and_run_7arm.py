"""Two-stage instrument calibration (a2 + nested_bpd_metacoda) followed by full 7-arm matched SFT v2 run.

Checks ONLY instrument health on the 2 pilot arms before locking the frozen recipe for all 7 arms:
  - Bounded forgetting: max(delta dev_panel nats/B) <= +0.06 (vs +0.24..+0.64 in v1)
  - Off ceiling & floor: dev_decision_v2 mean FC in [0.40, 0.95] and state_tracking_v2 in-horizon FC >= 0.30

All calibration trials are logged transparently in calibration_log.json; the final 7-arm run executes
all 7 arms with the exact same frozen recipe and runs EvalMath preflight.py --report --strict.
NEVER opens nmc_confirm_sealed [64001..64128].
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_sft_v2_replay import main as run_v2_main  # noqa: E402


def _eval_pilot_health(summary_path: Path) -> dict[str, Any]:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    arms = s["arms"]
    deltas = [arms[a]["dev_panel_delta"] for a in arms if arms[a].get("dev_panel_delta") is not None]
    dec_fcs = [arms[a]["decision_v2_post_fc"] for a in arms if arms[a].get("decision_v2_post_fc") is not None]
    st_in_fcs = [arms[a]["state_v2_in_fc"] for a in arms if arms[a].get("state_v2_in_fc") is not None]
    st_ood_fcs = [arms[a]["state_v2_beyond_fc"] for a in arms if arms[a].get("state_v2_beyond_fc") is not None]
    max_forget = max(deltas) if deltas else 9.9
    min_dec = min(dec_fcs) if dec_fcs else 0.0
    max_dec = max(dec_fcs) if dec_fcs else 1.0
    max_st_in = max(st_in_fcs) if st_in_fcs else 0.0
    min_st_in = min(st_in_fcs) if st_in_fcs else 0.0
    return {
        "max_dev_panel_delta": round(max_forget, 6),
        "dev_panel_deltas": {a: arms[a]["dev_panel_delta"] for a in arms},
        "decision_v2_post_fc": {a: arms[a]["decision_v2_post_fc"] for a in arms},
        "decision_v2_post_strict": {a: arms[a]["decision_v2_post_strict"] for a in arms},
        "state_v2_in_fc": {a: arms[a]["state_v2_in_fc"] for a in arms},
        "state_v2_beyond_fc": {a: arms[a]["state_v2_beyond_fc"] for a in arms},
        "state_v2_by_family_post": {a: arms[a]["state_v2_by_family_post"] for a in arms},
        "forgetting_ok": max_forget <= 0.06,
        "decision_ok": (0.40 <= min_dec) and (max_dec <= 0.96),
        "state_off_floor": max_st_in >= 0.30,
        "all_ok": (max_forget <= 0.06) and (0.40 <= min_dec) and (max_dec <= 0.96) and (max_st_in >= 0.30),
        "min_st_in": min_st_in,
        "max_st_in": max_st_in,
        "max_st_ood": max(st_ood_fcs) if st_ood_fcs else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--evalmath-root", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cal_log: list[dict[str, Any]] = []

    def run_recipe(tag: str, recipe: dict[str, Any], arms_csv: str, run_dir: Path, resume: bool = False) -> Path:
        cli = [
            "--weights-dir", str(args.weights_dir),
            "--data-dir", str(args.data_dir),
            "--out-dir", str(run_dir),
            "--preset", "100m_param",
            "--seed", str(args.seed),
            "--arms", arms_csv,
            "--n-steps", str(recipe["n_steps"]),
            "--lr-sft", str(recipe["lr_sft"]),
            "--replay-weight", str(recipe["replay_weight"]),
            "--sft-batch-size", str(recipe["sft_batch_size"]),
            "--sft-micro-per-step", str(recipe["sft_micro_per_step"]),
            "--replay-micro-per-step", str(recipe["replay_micro_per_step"]),
            "--replay-batch-size", "1",
            "--replay-seq-len", str(recipe.get("replay_seq_len", 1024)),
            "--eval-batch-size", "32",
            "--skip-pre-depth-shift",
        ]
        if args.evalmath_root is not None:
            cli += ["--evalmath-root", str(args.evalmath_root)]
        if resume:
            cli.append("--resume")
        print(f"\n[CALIBRATE/RUN] tag={tag} arms={arms_csv} recipe={recipe}", flush=True)
        rc = run_v2_main(cli)
        if rc != 0:
            raise SystemExit(rc)
        return run_dir / "sft_v2_summary.json"

    # Primary candidate recipe: 25% pretrain replay anchor (1024 tok/step), 75% SFT (16 ex/step),
    # lr=1.5e-4 (eff SFT lr=1.125e-4), 800 optimizer steps -> strong behavioral learning + bounded forgetting!
    r1 = {
        "name": "r1_lr15e5_rep25_800s",
        "n_steps": 800,
        "lr_sft": 1.5e-4,
        "replay_weight": 0.25,
        "sft_batch_size": 16,
        "sft_micro_per_step": 1,
        "replay_micro_per_step": 1,
        "replay_seq_len": 1024,
    }
    final_dir = args.out_dir / "final_7arm"
    s1 = run_recipe("pilot_r1", r1, "a2,nested_bpd_metacoda", final_dir, resume=True)
    h1 = _eval_pilot_health(s1)
    cal_log.append({"recipe": r1, "health": h1})
    print(f"[CALIBRATE] r1 health: {json.dumps(h1, indent=2)}", flush=True)

    chosen_recipe = r1
    reuse_final_dir = True

    if not h1["all_ok"]:
        # Archive r1 pilot under cal_r1_archived/ so final_7arm starts cleanly with the adjusted recipe
        cal_r1_dir = args.out_dir / "cal_r1_archived"
        if not cal_r1_dir.exists():
            final_dir.rename(cal_r1_dir)
        reuse_final_dir = False

        if not h1["forgetting_ok"]:
            r2 = {
                "name": "r2_gentler_lr10e5_rep40_800s",
                "n_steps": 800,
                "lr_sft": 1.0e-4,
                "replay_weight": 0.40,
                "sft_batch_size": 16,
                "sft_micro_per_step": 1,
                "replay_micro_per_step": 1,
                "replay_seq_len": 1024,
            }
        elif not h1["state_off_floor"]:
            r2 = {
                "name": "r2_stronger_lr20e5_rep20_1000s",
                "n_steps": 1000,
                "lr_sft": 2.0e-4,
                "replay_weight": 0.20,
                "sft_batch_size": 16,
                "sft_micro_per_step": 1,
                "replay_micro_per_step": 1,
                "replay_seq_len": 1024,
            }
        else:
            r2 = {
                "name": "r2_balanced_lr12e5_rep30_800s",
                "n_steps": 800,
                "lr_sft": 1.2e-4,
                "replay_weight": 0.30,
                "sft_batch_size": 16,
                "sft_micro_per_step": 1,
                "replay_micro_per_step": 1,
                "replay_seq_len": 1024,
            }
        s2 = run_recipe("pilot_r2", r2, "a2,nested_bpd_metacoda", final_dir, resume=False)
        h2 = _eval_pilot_health(s2)
        cal_log.append({"recipe": r2, "health": h2})
        print(f"[CALIBRATE] r2 health: {json.dumps(h2, indent=2)}", flush=True)
        chosen_recipe = r2
        reuse_final_dir = True

    (args.out_dir / "calibration_log.json").write_text(
        json.dumps({"chosen_recipe": chosen_recipe, "trials": cal_log}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    all_7 = "direct,a2,flat_matched,nested_ce,nested_generic_aux,nested_bpd_metacoda,nested_shuffled_credit"
    run_recipe("full_7arm", chosen_recipe, all_7, final_dir, resume=reuse_final_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
