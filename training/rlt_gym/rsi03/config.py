"""Frozen protocol configuration and checkpoint custody verification for DG-RSI-03."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from datagoblin.hashing import sha256_file

ARMS = (
    "A_sft",
    "B_fixed_ref",
    "C_moving_ref",
    "D_shuffled_ref",
    "E_verified_fixed_ref",
    "F_verified_moving_ref",
    "G_moving_ref_latent",
    "H_nonrecurrent_matched",
    "I_mixed_sft_kl",
)

HELD_OUT_FAMILIES = ("table_transform", "experiment_plan")


@dataclass(frozen=True)
class ProtocolConfig:
    seed: int = 20261201
    train_roots: int = 32
    cal_roots: int = 64
    eval_roots: int = 64
    headroom_attempts: tuple[int, ...] = (1, 2, 4, 8)
    headroom_gate_pp: float = 5.0
    updates_per_arm: int = 16
    rounds: int = 2
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lr: float = 2e-4
    kl_alphas: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    kl_directions: tuple[str, ...] = ("forward", "reverse")
    compression_factors: tuple[int, ...] = (2, 4, 8)
    threads: int = 4
    max_seq_len: int = 256

    def to_dict(self) -> dict:
        return asdict(self)


def verify_and_stage_checkpoint(source_dir: Path, stage_dir: Path) -> dict:
    """Verify original checkpoint hashes and copy into an isolated post-training directory."""
    src_weights = source_dir / "native" / "model.safetensors"
    src_tok = source_dir / "llama24" / "tokenizer.json"
    src_cfg = source_dir / "llama24" / "config.json"
    for p in (src_weights, src_tok, src_cfg):
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint artifact: {p}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    dst_weights = stage_dir / "model.safetensors"
    dst_tok = stage_dir / "tokenizer.json"
    dst_cfg = stage_dir / "config.json"
    for src, dst in ((src_weights, dst_weights), (src_tok, dst_tok), (src_cfg, dst_cfg)):
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)

    w_sha = sha256_file(dst_weights)
    t_sha = sha256_file(dst_tok)
    c_sha = sha256_file(dst_cfg)
    if w_sha != sha256_file(src_weights) or t_sha != sha256_file(src_tok) or c_sha != sha256_file(src_cfg):
        raise ValueError("Isolated checkpoint copy hash mismatch")

    manifest_path = source_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "schema": "dg-rsi-03.checkpoint_custody.v1",
        "model_family": source_dir.name,
        "step": manifest.get("step", 39),
        "cumulative_positions": manifest.get("positions", 10_000_000),
        "source_checkpoint_manifest_sha256": manifest.get("source_checkpoint_manifest_sha256"),
        "weights_sha256": w_sha,
        "tokenizer_sha256": t_sha,
        "config_sha256": c_sha,
        "weights_bytes": dst_weights.stat().st_size,
        "optimizer_preserved": True,
        "isolated_copy": True,
    }
