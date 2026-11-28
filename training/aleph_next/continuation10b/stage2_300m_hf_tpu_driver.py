"""End-to-end 1x Google TPU v5e-1 Stage-2 (300M Gold Research-Taste, 100M -> 400M) HF-backed driver.

Continues directly from the verified Stage-1 terminal checkpoint
(``group_0383_bd4563db4b30``, step 383, 100,000,000 cumulative positions,
manifest SHA-256 ``722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301``)
on 300,000,000 fresh Gold Research-Taste positions (steps 383 -> 1,528, absolute 400,000,000):
  1. Stages immutable ``stage_400m_gold`` + disjoint ``dev_panel_gold`` from private HF dataset repo
     (``AlephFunk/aleph-10b-stage-400m-gold-v1``) and verifies exact SHA-256 digests.
  2. Downloads read-only prior 100M checkpoint (``runs/stage_100m_tpu_v5e1/group_0383_bd4563db4b30``)
     or resumes the latest verified Stage-2 checkpoint from private HF model repo
     (``AlephFunk/aleph-10b-stage-100m-checkpoints`` under ``runs/stage_400m_gold_tpu_v5e1``).
  3. Phase A: Qualifies groups 384-385 uninterrupted -> uploads verified group 384 to HF -> restores
     group 384 FROM HF into a fresh directory -> runs group 385 -> asserts matched restart parity and
     publishes bound ``QUALIFICATION_RECEIPT.json`` + group 385. Fail-closed gate refuses any step-384
     checkpoint without a passing bound ``QUALIFICATION_RECEIPT.json``.
  4. Phase B: Continues in resumable chunks (default 50 groups, ~42 min/chunk) to absolute step 1,528
     (400,000,000 cumulative positions), uploading verified checkpoints and keeping 2 durable generations.
  5. Phase C: Evaluates 100M (step 383) vs 400M (step 1,528) on BOTH the original Stage-1 disjoint
     ``dev_panel`` (1.01M tokens) and the new held-out Gold Research-Taste ``dev_panel_gold``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage1_hf_tpu_driver import (  # noqa: E402
    DEV_INDEX_SHA as STAGE1_DEV_INDEX_SHA,
)
from stage1_hf_tpu_driver import (  # noqa: E402
    current_step,
    hf_download_latest_run_ckpt,
    hf_download_subtree,
    hf_publish_latest_generation,
    hf_run_state_files,
    run,
)
from stage1_tpu_driver import (  # noqa: E402
    build_qualification_receipt,
    current_code_hashes,
    sha256_file,
    verify_qualification_receipt,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-contract", type=Path, default=HERE / "stage_400m_gold.json")
    parser.add_argument("--dataset-repo", type=str, default="AlephFunk/aleph-10b-stage-400m-gold-v1")
    parser.add_argument("--stage1-dataset-repo", type=str, default="AlephFunk/aleph-10b-stage-100m-v1")
    parser.add_argument("--ckpt-repo", type=str, default="AlephFunk/aleph-10b-stage-100m-checkpoints")
    parser.add_argument("--prior-run-prefix", type=str, default="runs/stage_100m_tpu_v5e1")
    parser.add_argument("--run-name", type=str, default="stage_400m_gold_tpu_v5e1")
    parser.add_argument("--local-root", type=Path, default=Path("/content"))
    parser.add_argument("--device", choices=("tpu", "cuda", "xla"), default="tpu")
    parser.add_argument("--chunk-groups", type=int, default=50)
    parser.add_argument("--target-abs-step", type=int, default=None)
    parser.add_argument("--session-wall-seconds", type=int, default=21_600)
    parser.add_argument("--skip-dev-eval", action="store_true")
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required")
    api = HfApi(token=token)
    who = api.whoami()
    print(f"[hf-auth] authenticated as {who.get('name')}", flush=True)

    contract_json = args.stage_contract.resolve()
    contract_sha = sha256_file(contract_json)
    contract: dict[str, Any] = json.loads(contract_json.read_text(encoding="utf-8"))

    prior_step = int(contract["prior"]["optimizer_step"])
    prior_manifest_sha = str(contract["prior"]["manifest_sha256"])
    prior_ckpt_dir_name = str(contract["prior"]["checkpoint_directory"])
    stage_subdir = str(contract["release"]["stage_subdir"])
    dev_subdir = str(contract["release"]["dev_subdir"])
    stage_index_sha = str(contract["release"]["stage_index_sha256"])
    stage_replay_sha = str(contract["release"]["stage_replay_sha256"])
    dev_gold_index_sha = str(contract["release"]["dev_panel_index_sha256"])
    qual_step_1 = prior_step + 1
    qual_step_2 = prior_step + 2
    target_abs_step = int(args.target_abs_step or contract["stage"]["expected_absolute_optimizer_step"])

    run_prefix = f"runs/{args.run_name}"
    local_hf_ds = args.local_root / "hf_stage_400m_ds"
    local_hf_s1_ds = args.local_root / "hf_stage_100m_dev_ds"
    local_prior_root = args.local_root / "hf_prior_100m"
    local_unint = args.local_root / "tpu_s2_qual_unint"
    local_run = args.local_root / "tpu_stage400m_run"

    runner_py = HERE / "runner.py"
    eval_py = HERE / "eval_dev_panel.py"
    code_hashes = current_code_hashes(HERE)

    t_sess = time.monotonic()
    du = shutil.disk_usage(args.local_root)
    print(f"[disk] local_nvme free={du.free / 1e9:.2f} GB / total={du.total / 1e9:.2f} GB", flush=True)

    repo_head = "unknown"
    with contextlib.suppress(Exception):
        repo_head = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    print(f"[repo] HEAD={repo_head} target_step={target_abs_step} qual_steps=({qual_step_1},{qual_step_2})", flush=True)

    # 1. Stage immutable stage_400m_gold release from private HF
    local_release = local_hf_ds / stage_subdir
    if not (local_release / "index.json").is_file():
        hf_download_subtree(args.dataset_repo, "dataset", stage_subdir, local_hf_ds, token)
    if sha256_file(local_release / "index.json") != stage_index_sha:
        raise ValueError("stage_400m_gold/index.json SHA-256 mismatch")
    if sha256_file(local_release / "REPLAY.json") != stage_replay_sha:
        raise ValueError("stage_400m_gold/REPLAY.json SHA-256 mismatch")
    print("[corpus] verified stage_400m_gold index & REPLAY SHA-256", flush=True)

    def _ensure_prior_100m() -> Path:
        prior_dir = local_prior_root / args.prior_run_prefix
        if not (prior_dir / prior_ckpt_dir_name / "manifest.json").is_file():
            hf_download_subtree(
                args.ckpt_repo, "model", f"{args.prior_run_prefix}/{prior_ckpt_dir_name}", local_prior_root, token
            )
            hf_download_subtree(
                args.ckpt_repo, "model", f"{args.prior_run_prefix}/IDENTITY.json", local_prior_root, token
            )
        # Synthesize local read-only LATEST.json pinned to exact prior_ckpt_dir_name & manifest_sha
        actual_msha = sha256_file(prior_dir / prior_ckpt_dir_name / "manifest.json")
        if actual_msha != prior_manifest_sha:
            raise ValueError(f"Prior 100M manifest SHA-256 mismatch: {actual_msha} != {prior_manifest_sha}")
        (prior_dir / "LATEST.json").write_text(
            json.dumps({"directory": prior_ckpt_dir_name, "sha256": prior_manifest_sha, "step": prior_step}, indent=2),
            encoding="utf-8",
        )
        return prior_dir

    # 2. Phase A: Qualification (groups 384-385 + HF-restored matched restart parity) or fail-closed resume
    remote_files = hf_run_state_files(api, args.ckpt_repo, run_prefix)
    if f"{run_prefix}/LATEST.json" not in remote_files:
        print(
            f"\n=== PHASE A: Stage-2 Qualification (groups {qual_step_1}-{qual_step_2} + HF Restart Parity) ===",
            flush=True,
        )
        local_prior = _ensure_prior_100m()
        for d in (local_unint, local_run):
            if d.exists():
                shutil.rmtree(d)

        cmd_unint = [
            sys.executable,
            str(runner_py),
            "--execute",
            "--device",
            args.device,
            "--stage-contract",
            str(contract_json),
            "--release-dir",
            str(local_release),
            "--handoff-from",
            str(local_prior),
            "--prior-manifest-sha256",
            prior_manifest_sha,
            "--out",
            str(local_unint),
            "--max-new-groups",
            "2",
            "--save-every-groups",
            "1",
            "--wall-seconds",
            "1800",
            "--checkpoint-reserve-seconds",
            "180",
        ]
        run(cmd_unint)

        unint_prog = json.loads((local_unint / "PROGRESS.json").read_text(encoding="utf-8"))
        rec_q1 = unint_prog["records"][-2]
        rec_q2_unint = unint_prog["records"][-1]
        ckpt_q1_meta = json.loads((local_unint / f"CHECKPOINT_{qual_step_1:04d}.json").read_text(encoding="utf-8"))

        stage_q1 = args.local_root / f"tpu_stage{qual_step_1}_ptr"
        if stage_q1.exists():
            shutil.rmtree(stage_q1)
        stage_q1.mkdir()
        for fname in (
            "IDENTITY.json",
            "HANDOFF_RECEIPT.json",
            "HARDWARE_FIXTURE.json",
            f"CHECKPOINT_{qual_step_1:04d}.json",
        ):
            shutil.copyfile(local_unint / fname, stage_q1 / fname)
        shutil.move(str(local_unint / ckpt_q1_meta["directory"]), str(stage_q1 / ckpt_q1_meta["directory"]))
        (stage_q1 / "LATEST.json").write_text(
            json.dumps(
                {
                    "directory": ckpt_q1_meta["directory"],
                    "sha256": ckpt_q1_meta["manifest_sha256"],
                    "step": qual_step_1,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        hf_publish_latest_generation(api, args.ckpt_repo, run_prefix, stage_q1, keep_generations=2, prune_older=False)

        # Restore qual_step_1 FROM durable HF into fresh local_run and run qual_step_2
        hf_download_latest_run_ckpt(api, args.ckpt_repo, run_prefix, local_run, token)
        run(
            [
                sys.executable,
                str(runner_py),
                "--execute",
                "--device",
                args.device,
                "--stage-contract",
                str(contract_json),
                "--release-dir",
                str(local_release),
                "--resume",
                "--out",
                str(local_run),
                "--max-new-groups",
                "1",
                "--save-every-groups",
                "1",
                "--wall-seconds",
                "1800",
                "--checkpoint-reserve-seconds",
                "180",
            ]
        )
        res_prog = json.loads((local_run / "PROGRESS.json").read_text(encoding="utf-8"))
        rec_q2_res = res_prog["records"][-1]
        ckpt_q2_meta = json.loads((local_run / f"CHECKPOINT_{qual_step_2:04d}.json").read_text(encoding="utf-8"))

        loss_diff = abs(rec_q2_unint["loss"] - rec_q2_res["loss"])
        grad_diff = abs(rec_q2_unint["gradient_norm"] - rec_q2_res["gradient_norm"])
        parity_ok = (
            rec_q2_unint["stop"] == rec_q2_res["stop"]
            and rec_q2_unint["positions"] == rec_q2_res["positions"]
            and rec_q2_unint["labels"] == rec_q2_res["labels"]
            and rec_q2_unint["sha256"] == rec_q2_res["sha256"]
            and rec_q2_unint["lr"] == rec_q2_res["lr"]
            and rec_q2_unint["lane_label_counts"] == rec_q2_res["lane_label_counts"]
            and loss_diff <= 1e-4
            and grad_diff <= 1e-3
        )
        print(
            f"[parity] unint_loss={rec_q2_unint['loss']:.8f} res_loss={rec_q2_res['loss']:.8f} diff={loss_diff:.2e} | "
            f"unint_gnorm={rec_q2_unint['gradient_norm']:.6f} res_gnorm={rec_q2_res['gradient_norm']:.6f} "
            f"diff={grad_diff:.2e} | PARITY_OK={parity_ok}",
            flush=True,
        )
        if not parity_ok:
            raise RuntimeError("Stage-2 HF-restored TPU v5e-1 matched restart parity failed!")

        qual_receipt = build_qualification_receipt(
            repo_commit=repo_head,
            device=args.device,
            prior_manifest_sha256=prior_manifest_sha,
            stage_contract_sha256=contract_sha,
            stage_index_sha256=stage_index_sha,
            stage_replay_sha256=stage_replay_sha,
            local_run_dir=local_run,
            group_40_manifest_sha256=ckpt_q1_meta["manifest_sha256"],
            group_41_manifest_sha256=ckpt_q2_meta["manifest_sha256"],
            rec40=rec_q1,
            rec41_unint=rec_q2_unint,
            rec41_res=rec_q2_res,
            parity={"passed": parity_ok, "loss_abs_diff": loss_diff, "grad_norm_abs_diff": grad_diff},
            code_hashes=code_hashes,
            durable_store=f"hf://models/{args.ckpt_repo}/{run_prefix}",
        )
        (local_run / "QUALIFICATION_RECEIPT.json").write_text(json.dumps(qual_receipt, indent=2), encoding="utf-8")
        hf_publish_latest_generation(api, args.ckpt_repo, run_prefix, local_run, keep_generations=2, prune_older=False)
        shutil.rmtree(local_unint, ignore_errors=True)
        shutil.rmtree(stage_q1, ignore_errors=True)
        print("[qual-go] Stage-2 qualified! Proceeding to 300M Gold continuation...", flush=True)
    else:
        if f"{run_prefix}/QUALIFICATION_RECEIPT.json" not in remote_files:
            raise ValueError(
                f"Refusing to resume Stage-2 from {args.ckpt_repo}/{run_prefix}: "
                "LATEST.json exists without QUALIFICATION_RECEIPT.json"
            )
        if not (local_run / "LATEST.json").is_file():
            hf_download_latest_run_ckpt(api, args.ckpt_repo, run_prefix, local_run, token)

    verify_qualification_receipt(
        local_run,
        expected_device=args.device,
        expected_prior_manifest_sha256=prior_manifest_sha,
        expected_stage_contract_sha256=contract_sha,
        expected_stage_index_sha256=stage_index_sha,
        expected_stage_replay_sha256=stage_replay_sha,
        expected_code_hashes=code_hashes,
        min_qualified_step=qual_step_2,
    )

    # 3. Phase B: Capped resumable continuation to target_abs_step (1,528 -> 400,000,000 positions)
    while True:
        step = current_step(local_run)
        if step >= target_abs_step:
            print(
                f"[STAGE-400M-GOLD COMPLETE] step={step} (400,000,000 cumulative positions on TPU v5e-1)!", flush=True
            )
            break
        elapsed = time.monotonic() - t_sess
        rem_wall = int(args.session_wall_seconds - elapsed)
        if rem_wall < 600:
            print(f"[CAP] stopping cleanly before session wall cap at step={step}", flush=True)
            break
        chunk = min(args.chunk_groups, target_abs_step - step)
        chunk_wall = min(rem_wall, max(1200, chunk * 80 + 480))
        print(
            f"\n=== Stage-2 TPU v5e-1 Chunk: step {step} -> {step + chunk} (elapsed={elapsed / 60:.1f}m) ===",
            flush=True,
        )
        run(
            [
                sys.executable,
                str(runner_py),
                "--execute",
                "--device",
                args.device,
                "--stage-contract",
                str(contract_json),
                "--release-dir",
                str(local_release),
                "--resume",
                "--out",
                str(local_run),
                "--max-new-groups",
                str(chunk),
                "--save-every-groups",
                str(chunk),
                "--wall-seconds",
                str(chunk_wall),
                "--checkpoint-reserve-seconds",
                "240",
            ]
        )
        hf_publish_latest_generation(api, args.ckpt_repo, run_prefix, local_run, keep_generations=2, prune_older=True)
        gens = []
        for child in local_run.iterdir():
            if child.is_dir() and child.name.startswith("group_") and (child / "manifest.json").is_file():
                m = json.loads((child / "manifest.json").read_text(encoding="utf-8"))
                gens.append((int(m["step"]), child))
        gens.sort(key=lambda it: it[0], reverse=True)
        for _, old_dir in gens[2:]:
            shutil.rmtree(old_dir, ignore_errors=True)
        prog = json.loads((local_run / "PROGRESS.json").read_text(encoding="utf-8"))
        lr_rec = prog["records"][-1]
        print(
            f"[tpu-telemetry] step={lr_rec['group']}/{target_abs_step} stop={lr_rec['stop']:,} "
            f"loss={lr_rec['loss']:.6f} gnorm={lr_rec['gradient_norm']:.4f} "
            f"lr={lr_rec['lr']:.6e} pos/s={lr_rec['useful_positions_per_second']:.1f}",
            flush=True,
        )

    # 4. Phase C: Dual Disjoint Dev Panel Evaluation (100M step 383 vs 400M step 1,528)
    if not args.skip_dev_eval and current_step(local_run) >= target_abs_step:
        print(
            "\n=== PHASE C: Dual Disjoint Dev Eval (Stage-1 dev_panel + Gold Research-Taste dev_panel_gold) ===",
            flush=True,
        )
        local_prior = _ensure_prior_100m()
        # (a) Gold Research-Taste dev_panel_gold
        local_dev_gold = local_hf_ds / dev_subdir
        if not (local_dev_gold / "dev_index.json").is_file():
            hf_download_subtree(args.dataset_repo, "dataset", dev_subdir, local_hf_ds, token)
        if sha256_file(local_dev_gold / "dev_index.json") != dev_gold_index_sha:
            raise ValueError("dev_panel_gold/dev_index.json SHA-256 mismatch")
        eval_gold_out = local_run / "DEV_EVAL_100M_VS_400M_GOLD.json"
        run(
            [
                sys.executable,
                str(eval_py),
                "--device",
                args.device,
                "--prior-dir",
                str(local_prior),
                "--run-dir",
                str(local_run),
                "--dev-dir",
                str(local_dev_gold),
                "--out-json",
                str(eval_gold_out),
            ]
        )
        api.upload_file(
            path_or_fileobj=str(eval_gold_out),
            path_in_repo=f"{run_prefix}/DEV_EVAL_100M_VS_400M_GOLD.json",
            repo_id=args.ckpt_repo,
            repo_type="model",
            commit_message="Upload disjoint Gold Research-Taste dev_panel 100M vs 400M evaluation",
        )
        # (b) Original Stage-1 dev_panel (general retention / transfer check)
        local_dev_s1 = local_hf_s1_ds / "dev_panel"
        if not (local_dev_s1 / "dev_index.json").is_file():
            hf_download_subtree(args.stage1_dataset_repo, "dataset", "dev_panel", local_hf_s1_ds, token)
        if sha256_file(local_dev_s1 / "dev_index.json") != STAGE1_DEV_INDEX_SHA:
            raise ValueError("stage_100m dev_panel/dev_index.json SHA-256 mismatch")
        eval_s1_out = local_run / "DEV_EVAL_100M_VS_400M_STAGE1_DEV.json"
        run(
            [
                sys.executable,
                str(eval_py),
                "--device",
                args.device,
                "--prior-dir",
                str(local_prior),
                "--run-dir",
                str(local_run),
                "--dev-dir",
                str(local_dev_s1),
                "--out-json",
                str(eval_s1_out),
            ]
        )
        api.upload_file(
            path_or_fileobj=str(eval_s1_out),
            path_in_repo=f"{run_prefix}/DEV_EVAL_100M_VS_400M_STAGE1_DEV.json",
            repo_id=args.ckpt_repo,
            repo_type="model",
            commit_message="Upload Stage-1 disjoint dev_panel 100M vs 400M retention evaluation",
        )
        print("[eval-pub] published both 100M vs 400M dev_panel receipts to HF!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
