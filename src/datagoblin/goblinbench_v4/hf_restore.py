"""Restore, verify, and archive Data Ogre PEFT adapters between Hugging Face and Tinker.

Strict guardrails:
- Never prints, logs, or writes TINKER_API_KEY or HF tokens.
- Verifies pinned HF revision, file sizes, SHA-256 digests, PEFT LoRA config,
  base-model compatibility, 33-token anchor logprobs, and inference smoke checks.
- Uses TTL temporary Tinker checkpoints and cleans up every temporary checkpoint
  created by this module without touching any pre-existing user checkpoints.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

from datagoblin.goblinbench_v3.tinker_runner import (
    DATA_OGRE_STATE,
    EFFORT,
    get_renderer,
    load_tinker_key,
    probe_logprob_drift,
    sample_one,
)

from . import (
    AUTHENTIC_STAR_MANIFEST,
    AUTHENTIC_STAR_PREFIX,
    AUTHENTIC_STAR_REVISION,
    HF_ARCHIVE_REPO,
    MODEL,
)

EXPECTED_FILES: dict[str, dict[str, Any]] = {
    "adapter_config.json": {
        "size_bytes": 933,
        "sha256": "93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d",
    },
    "adapter_model.safetensors": {
        "size_bytes": 364666962,
        "sha256": "1a6a6dc6cfbf641834abd94885d8a2a7a831a75030e9b2a75050a8e0a44bf9bf",
    },
}

EXPECTED_AUTH_STAR_DRIFT = {
    "mean_abs_diff": 0.17222744804299014,
    "max_abs_diff": 0.6826624870300293,
    "mean_signed_diff": 0.01668236887957336,
}


def load_hf_token(hf_key_file: Path | None = None) -> str:
    """Read Hugging Face token from env or key file without ever printing it."""
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_tok:
        return env_tok.strip()
    if hf_key_file is None:
        env_path = os.environ.get("HF_TOKEN_FILE")
        if env_path:
            hf_key_file = Path(env_path)
    if hf_key_file is None or not hf_key_file.exists():
        raise RuntimeError("HF_TOKEN not set and no valid hf_key_file supplied")
    raw = hf_key_file.read_text(encoding="utf-8").strip()
    val = raw.split("=", 1)[1].strip().strip('"').strip("'") if "=" in raw else raw.splitlines()[0].strip()
    if not val:
        raise RuntimeError("Empty Hugging Face credential")
    return val


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_and_verify_hf_adapter(
    local_dir: Path,
    *,
    hf_key_file: Path | None = None,
    repo_id: str = HF_ARCHIVE_REPO,
    revision: str = AUTHENTIC_STAR_REVISION,
    manifest_path_in_repo: str = AUTHENTIC_STAR_MANIFEST,
    expected_prefix: str = AUTHENTIC_STAR_PREFIX,
    expected_files: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Download pinned PEFT files from private HF repo and verify hashes + config."""
    from huggingface_hub import hf_hub_download

    token = load_hf_token(hf_key_file)
    local_dir.mkdir(parents=True, exist_ok=True)
    exp = expected_files if expected_files is not None else EXPECTED_FILES

    manifest_local = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=manifest_path_in_repo,
            revision=revision,
            token=token,
            local_dir=str(local_dir),
        )
    )
    manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
    if manifest.get("base_model") != MODEL:
        raise ValueError(f"Base-model mismatch in HF manifest: {manifest.get('base_model')} != {MODEL}")
    if manifest.get("hf_prefix") != expected_prefix:
        raise ValueError(f"Prefix mismatch in HF manifest: {manifest.get('hf_prefix')} != {expected_prefix}")

    resolved: dict[str, Path] = {}
    verified_records: list[dict[str, Any]] = []
    for item in manifest["files"]:
        rel = item["rel_path"]
        remote_rel = f"{expected_prefix}/{rel}"
        fp = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=remote_rel,
                revision=revision,
                token=token,
                local_dir=str(local_dir),
            )
        )
        size = fp.stat().st_size
        digest = sha256_file(fp)
        if size != item["size_bytes"] or digest != item["sha256"]:
            raise ValueError(f"HF manifest hash/size mismatch for {rel}: got ({size}, {digest})")
        if rel in exp and (size != exp[rel]["size_bytes"] or digest != exp[rel]["sha256"]):
            raise ValueError(f"Pinned expected hash/size mismatch for {rel}: got ({size}, {digest})")
        resolved[rel] = fp
        verified_records.append({"rel_path": rel, "size_bytes": size, "sha256": digest})

    if set(resolved) != {"adapter_config.json", "adapter_model.safetensors"}:
        raise ValueError(f"Unexpected PEFT file set: {sorted(resolved)}")

    cfg = json.loads(resolved["adapter_config.json"].read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA" or int(cfg.get("r", -1)) <= 0:
        raise ValueError(f"Unexpected PEFT adapter_config.json: {cfg}")

    return resolved, {
        "repo": repo_id,
        "revision": revision,
        "manifest_path_in_repo": manifest_path_in_repo,
        "base_model": manifest["base_model"],
        "adapter_config": {
            "peft_type": cfg.get("peft_type"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
        },
        "files_verified": verified_records,
        "manifest_drift_reference": manifest.get("logprob_drift_33tok"),
    }


def upload_adapter_to_tinker(
    files: dict[str, Path],
    *,
    lora_rank: int = 8,
    ttl_seconds: int = 14400,
    key_file: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Upload verified local PEFT files to Tinker external weights with TTL and verify restoration."""
    import tinker

    load_tinker_key(key_file)
    rest = tinker.RestClient()
    cfg = tinker.types.LoraConfig(rank=lora_rank, seed=0, train_unembed=False)
    upload = rest.external_weights_upload_start(MODEL, cfg).result(timeout=300)
    expected_keys = set(upload.urls)
    if not expected_keys.issubset({"adapter_config.json", "adapter_model.safetensors"}):
        raise ValueError(f"Unexpected Tinker upload slots requested: {sorted(expected_keys)}")
    for name, slot in upload.urls.items():
        try:
            slot.upload(str(files[name]))
        except Exception as exc:
            # Never leak signed URLs in exception strings.
            raise RuntimeError(f"Tinker external upload failed for {name}: {type(exc).__name__}") from None

    fin = rest.external_weights_upload_finish(upload.upload_id).result(timeout=600)
    ext_path = fin.tinker_path
    rest.set_checkpoint_ttl_from_tinker_path(ext_path, ttl_seconds).result(timeout=180)

    # Verify TrainingClient restoration, base-model match, 33-tok logprobs, and inference smoke check.
    with tinker.ServiceClient() as svc:
        tr = svc.create_training_client_from_state(ext_path, base_model=MODEL).result(timeout=900)
        info_model = tr.get_info().model_data.model_name
        if info_model != MODEL:
            raise ValueError(f"Tinker restored base model mismatch: {info_model} != {MODEL}")
        sampler = tr.save_weights_and_get_sampling_client().result(timeout=300)
        drift = probe_logprob_drift(sampler)
        rend = get_renderer()
        smoke_prompt = (
            "Compute the coefficient [x^2] of (1 + 2x)(1 + 3x) / (1 - x). "
            "Return exactly one final line: ANSWER: <integer>."
        )
        smoke = sample_one(rend, sampler, smoke_prompt, cap=1024, effort=EFFORT, temperature=0.0, seed=0)[0]
        smoke_ok = smoke["clean"] and smoke["text"].strip().splitlines()[-1].strip() == "ANSWER: 12"

    # Compare against expected Authentic Star 33-token drift reference.
    mean_err = abs(float(drift["mean_abs_diff"]) - EXPECTED_AUTH_STAR_DRIFT["mean_abs_diff"])
    max_err = abs(float(drift["max_abs_diff"]) - EXPECTED_AUTH_STAR_DRIFT["max_abs_diff"])
    return ext_path, {
        "tinker_external_path": ext_path,
        "ttl_seconds": ttl_seconds,
        "expires_at_epoch": round(time.time() + ttl_seconds, 1),
        "restored_base_model": info_model,
        "logprob_drift_33tok": drift,
        "logprob_match_delta_vs_manifest": {
            "mean_abs_diff_error": mean_err,
            "max_abs_diff_error": max_err,
            "exact_match_within_1e-5": mean_err <= 1e-5 and max_err <= 1e-5,
        },
        "inference_smoke_test": {
            "expected": "ANSWER: 12",
            "actual": smoke["text"].strip(),
            "clean": smoke["clean"],
            "generated_tokens": smoke["generated_tokens"],
            "passed": smoke_ok,
        },
    }


def delete_tinker_temp_checkpoint(tinker_path: str, *, key_file: Path | None = None) -> dict[str, Any]:
    """Delete a temporary Tinker checkpoint created during this campaign."""
    import tinker

    load_tinker_key(key_file)
    rest = tinker.RestClient()
    rest.delete_checkpoint_from_tinker_path(tinker_path).result(timeout=180)
    usage = rest.get_current_checkpoint_storage_usage().result(timeout=60)
    item = usage.data[0] if getattr(usage, "data", None) else None
    return {
        "deleted_path": tinker_path,
        "checkpoint_count_after": getattr(item, "checkpoint_count", None),
        "size_gigabytes_after": round(float(getattr(item, "size_gigabytes", 0.0)), 4) if item else None,
    }


def export_trainer_and_archive_hf(
    trainer: Any,
    *,
    arm_name: str,
    hf_prefix: str,
    manifest_hf_path: str,
    stage_dir: Path,
    metadata: dict[str, Any],
    hf_key_file: Path | None = None,
    key_file: Path | None = None,
    repo_id: str = HF_ARCHIVE_REPO,
) -> dict[str, Any]:
    """Export winning PEFT adapter from live Tinker trainer, archive to HF, verify restore, and delete temp ckpt."""
    import tinker
    from huggingface_hub import HfApi

    load_tinker_key(key_file)
    hf_token = load_hf_token(hf_key_file)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    rest = tinker.RestClient()
    ext_path: str | None = None
    reupload_path: str | None = None
    try:
        # Record pre-export 33-tok drift directly from the trainer before export.
        pre_sampler = trainer.save_weights_and_get_sampling_client().result(timeout=300)
        pre_drift = probe_logprob_drift(pre_sampler)

        ext = trainer.save_weights_external(f"gbv4-{arm_name}-tmp", ttl_seconds=3600).result(timeout=600)
        ext_path = ext.path
        urls_resp = rest.get_external_weights_urls(ext_path).result(timeout=180)
        raw_files = getattr(urls_resp, "files", None) or getattr(urls_resp, "urls", None)
        if isinstance(raw_files, dict):
            items = list(raw_files.items())
        else:
            items = [
                (
                    str(getattr(e, "filename", None) or getattr(e, "name", None) or getattr(e, "rel_path", "")),
                    str(getattr(e, "url", None) or getattr(e, "download_url", "")),
                )
                for e in raw_files
            ]

        file_records: list[dict[str, Any]] = []
        local_files: dict[str, Path] = {}
        for rel_name, dl_url in items:
            clean_rel = Path(rel_name).name
            dest = stage_dir / clean_rel
            urllib.request.urlretrieve(dl_url, dest)
            rec = {"rel_path": clean_rel, "size_bytes": dest.stat().st_size, "sha256": sha256_file(dest)}
            file_records.append(rec)
            local_files[clean_rel] = dest

        cfg = json.loads(local_files["adapter_config.json"].read_text(encoding="utf-8"))
        manifest = {
            "arm": arm_name,
            "benchmark": "datagoblin-goblinbench-v4.0",
            "base_model": MODEL,
            "parent_data_ogre_state": DATA_OGRE_STATE,
            "parent_authentic_star_revision": AUTHENTIC_STAR_REVISION,
            "hf_prefix": hf_prefix,
            "logprob_drift_33tok": pre_drift,
            "adapter_config": {"peft_type": cfg.get("peft_type"), "r": cfg.get("r")},
            "files": file_records,
            **metadata,
        }
        manifest_local = stage_dir / "manifest.json"
        manifest_local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        api = HfApi(token=hf_token)
        for rec in file_records:
            rp = rec["rel_path"]
            api.upload_file(
                path_or_fileobj=str(local_files[rp]),
                path_in_repo=f"{hf_prefix}/{rp}",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Archive GB-V4-01 {arm_name} adapter ({rp})",
            )
        commit_info = api.upload_file(
            path_or_fileobj=str(manifest_local),
            path_in_repo=manifest_hf_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Add GB-V4-01 manifest for {arm_name}",
        )
        revision = getattr(commit_info, "oid", None) or api.model_info(repo_id).sha

        # Delete initial export checkpoint immediately, then verify round-trip HF download + Tinker restore!
        rest.delete_checkpoint_from_tinker_path(ext_path).result(timeout=180)
        ext_path = None

        verify_dir = stage_dir / "verify_roundtrip"
        exp_map = {r["rel_path"]: {"size_bytes": r["size_bytes"], "sha256": r["sha256"]} for r in file_records}
        dl_files, dl_meta = fetch_and_verify_hf_adapter(
            verify_dir,
            hf_key_file=hf_key_file,
            repo_id=repo_id,
            revision=revision,
            manifest_path_in_repo=manifest_hf_path,
            expected_prefix=hf_prefix,
            expected_files=exp_map,
        )
        # Re-upload from freshly downloaded HF files to verify 0.0 logprob restoration delta!
        lora_r = int(cfg.get("r", 8))
        upload = rest.external_weights_upload_start(
            MODEL, tinker.types.LoraConfig(rank=lora_r, seed=0, train_unembed=False)
        ).result(timeout=300)
        for name, slot in upload.urls.items():
            slot.upload(str(dl_files[name]))
        reupload_path = rest.external_weights_upload_finish(upload.upload_id).result(timeout=600).tinker_path
        rest.set_checkpoint_ttl_from_tinker_path(reupload_path, 3600).result(timeout=180)
        with tinker.ServiceClient() as svc:
            rtr = svc.create_training_client_from_state(reupload_path, base_model=MODEL).result(timeout=900)
            rsamp = rtr.save_weights_and_get_sampling_client().result(timeout=300)
            post_drift = probe_logprob_drift(rsamp)
        roundtrip_delta = abs(float(post_drift["mean_abs_diff"]) - float(pre_drift["mean_abs_diff"]))
        rest.delete_checkpoint_from_tinker_path(reupload_path).result(timeout=180)
        reupload_path = None

        usage = rest.get_current_checkpoint_storage_usage().result(timeout=60)
        uitem = usage.data[0] if getattr(usage, "data", None) else None
        return {
            "repo": repo_id,
            "private": True,
            "revision": revision,
            "hf_prefix": hf_prefix,
            "manifest_path_in_repo": manifest_hf_path,
            "arm": arm_name,
            "base_model": MODEL,
            "logprob_drift_33tok": pre_drift,
            "roundtrip_restore_verified": {
                "post_restore_drift": post_drift,
                "mean_abs_diff_delta": roundtrip_delta,
                "exact_match": roundtrip_delta <= 1e-5,
                "files_verified": dl_meta["files_verified"],
            },
            "files": [
                {
                    **rec,
                    "hf_blob_uri": f"https://huggingface.co/{repo_id}/blob/{revision}/{hf_prefix}/{rec['rel_path']}",
                    "hf_resolve_uri": (
                        f"https://huggingface.co/{repo_id}/resolve/{revision}/{hf_prefix}/{rec['rel_path']}"
                    ),
                }
                for rec in file_records
            ],
            "manifest_blob_uri": f"https://huggingface.co/{repo_id}/blob/{revision}/{manifest_hf_path}",
            "manifest_raw_uri": f"https://huggingface.co/{repo_id}/resolve/{revision}/{manifest_hf_path}",
            "tinker_temp_checkpoints_deleted": True,
            "tinker_checkpoint_count_after": getattr(uitem, "checkpoint_count", None),
        }
    finally:
        for p in (ext_path, reupload_path):
            if p is not None:
                with contextlib.suppress(Exception):
                    rest.delete_checkpoint_from_tinker_path(p).result(timeout=120)
        shutil.rmtree(stage_dir, ignore_errors=True)
